//! Center-of-mass in-in FRG regulators on the continuous-momentum scalar fibre.
//!
//! The Callan-Symanzik regulator adds the polynomial term
//! `Delta h = (kappa^2 / 2) phi^2 = (kappa^2 / 2) width_phi^2 q_0^2`
//! directly inside `ScalarMomCont`'s inner Hamiltonian.
//!
//! The Gaussian regulator is `Delta h = (kappa^2 / 2) phi^2
//! prod_{r=1..3} exp(-alpha q_r^2)` with `alpha = width_k^2 / kappa^2`.
//! Its 1D Mehler-Hermite matrix elements come from the closed-form
//! generating function
//!
//! ```text
//! sum_{m,n} s^m t^n / sqrt(m! n!) <m| exp(-alpha q^2) |n>
//!     = sqrt(rho) exp(-alpha rho (s^2 + t^2) + rho s t),
//! rho = 1 / (1 + 2 alpha).
//! ```
//!
//! No momentum grid and no quadrature are used: the matrix is a finite sum of
//! factorials and powers of `rho`.

use crate::exact_inner::{ActionError, ActionLimits, InnerExpr, InnerVector};
use crate::phi4_momentum::{MOMENTUM_MODES, PHI_MODE, ScalarMomCont, hermite_gram, occupations_of};
use num_complex::Complex64;

/// Closed-form 1D Mehler matrix element `<m| exp(-alpha q^2) |n>`.
pub fn gaussian_mehler_element(alpha: f64, m: u32, n: u32) -> f64 {
    assert!(alpha >= 0.0, "alpha must be nonnegative");
    let rho = 1.0 / (1.0 + 2.0 * alpha);
    let sqrt_rho = rho.sqrt();
    let mut total = 0.0;
    let mut factorial_l = 1.0;
    for l in 0..=m.min(n) {
        if l > 0 {
            factorial_l *= l as f64;
        }
        let dm = m - l;
        let dn = n - l;
        if dm % 2 != 0 || dn % 2 != 0 {
            continue;
        }
        let pm = dm / 2;
        let pn = dn / 2;
        let term = rho.powi(l as i32) / factorial_l * (-alpha * rho).powi(pm as i32)
            / hermite_gram(pm)
            * (-alpha * rho).powi(pn as i32)
            / hermite_gram(pn);
        total += term;
    }
    sqrt_rho * (hermite_gram(m) * hermite_gram(n)).sqrt() * total
}

/// Matrix `[m][n]` of `exp(-alpha q^2)` on Hermite occupations `0..=max_degree`.
pub fn gaussian_mehler_matrix(alpha: f64, max_degree: u32) -> Vec<Vec<f64>> {
    let size = max_degree as usize + 1;
    (0..size)
        .map(|m| {
            (0..size)
                .map(|n| gaussian_mehler_element(alpha, m as u32, n as u32))
                .collect()
        })
        .collect()
}

/// Gaussian-regulated inner Hamiltonian `h_kappa^G = h_cont + Delta h_kappa^G`.
#[derive(Clone, Copy, Debug)]
pub struct GaussianRegulatedHamiltonian {
    pub model: ScalarMomCont,
    pub kappa: f64,
}

impl ScalarMomCont {
    /// `h_kappa^CS = h_cont + (kappa^2 / 2) phi^2` as an exact inner polynomial.
    pub fn hamiltonian_with_cs_regulator(&self, kappa: f64) -> InnerExpr {
        let base = self.hamiltonian();
        let q0 = InnerExpr::coordinate(PHI_MODE);
        let mass = InnerExpr::Product(vec![
            InnerExpr::Scalar(Complex64::new(
                0.5 * kappa * kappa * self.width_phi * self.width_phi,
                0.0,
            )),
            q0.clone(),
            q0,
        ]);
        InnerExpr::Sum(vec![base, mass])
    }

    /// Gaussian-regulated Hamiltonian on its finite Mehler window.
    pub fn hamiltonian_with_gaussian_regulator(&self, kappa: f64) -> GaussianRegulatedHamiltonian {
        assert!(kappa >= 0.0, "kappa must be nonnegative");
        GaussianRegulatedHamiltonian {
            model: *self,
            kappa,
        }
    }
}

impl GaussianRegulatedHamiltonian {
    /// Apply `h_kappa^G` to an inner state, truncating momentum occupations so
    /// that every output label has total degree at most `max_degree`.
    pub fn apply(
        &self,
        input: &InnerVector,
        max_degree: u32,
        limits: ActionLimits,
    ) -> Result<InnerVector, ActionError> {
        let base = self.model.hamiltonian().apply(input, limits)?;
        if self.kappa == 0.0 {
            return Ok(base);
        }
        let q0 = InnerExpr::coordinate(PHI_MODE);
        let q0_squared = InnerExpr::Product(vec![q0.clone(), q0]);
        let phi_image = q0_squared.apply(input, limits)?;
        let alpha = self.model.width_k * self.model.width_k / (self.kappa * self.kappa);
        let matrix = gaussian_mehler_matrix(alpha, max_degree);
        let mut dressed = phi_image;
        for mode in MOMENTUM_MODES {
            let mut next = InnerVector::new();
            for (basis, amplitude) in dressed {
                let occupations = occupations_of(&basis);
                let n = occupations[mode as usize];
                for m in 0..=max_degree {
                    let mut output_occupations = occupations;
                    output_occupations[mode as usize] = m;
                    let coefficient = matrix[m as usize][n as usize];
                    if coefficient == 0.0 {
                        continue;
                    }
                    let output_basis = self.model.inner_basis(output_occupations)?;
                    let contribution = amplitude * Complex64::new(coefficient, 0.0);
                    let previous = next.get(&output_basis).copied().unwrap_or_default();
                    let sum = previous + contribution;
                    if sum == Complex64::new(0.0, 0.0) {
                        next.remove(&output_basis);
                    } else {
                        next.insert(output_basis, sum);
                    }
                }
            }
            dressed = next;
        }
        let scale = 0.5 * self.kappa * self.kappa * self.model.width_phi * self.model.width_phi;
        let mut output = base;
        for (basis, amplitude) in dressed {
            let output_occupations = occupations_of(&basis);
            let total_degree: u32 = output_occupations.iter().sum();
            if total_degree > max_degree {
                continue;
            }
            let contribution = amplitude * Complex64::new(scale, 0.0);
            let previous = output.get(&basis).copied().unwrap_or_default();
            let sum = previous + contribution;
            if sum == Complex64::new(0.0, 0.0) {
                output.remove(&basis);
            } else {
                output.insert(basis, sum);
            }
        }
        Ok(output)
    }

    /// Apply to a single unnormalized Hermite monomial `He_occupations`,
    /// returning the unnormalized Hermite coefficients of the image.
    pub fn hermite_apply(
        &self,
        occupations: [u32; 4],
        max_degree: u32,
    ) -> Result<std::collections::BTreeMap<[u32; 4], f64>, ActionError> {
        let norm = crate::phi4_momentum::hermite_gram(occupations[0])
            * crate::phi4_momentum::hermite_gram(occupations[1])
            * crate::phi4_momentum::hermite_gram(occupations[2])
            * crate::phi4_momentum::hermite_gram(occupations[3]);
        let mut input = InnerVector::new();
        input.insert(
            self.model.inner_basis(occupations)?,
            Complex64::new(norm.sqrt(), 0.0),
        );
        let image = self.apply(&input, max_degree, ActionLimits::default())?;
        let mut column = std::collections::BTreeMap::new();
        for (basis, amplitude) in image {
            let output_occupations = occupations_of(&basis);
            let output_norm = crate::phi4_momentum::hermite_gram(output_occupations[0])
                * crate::phi4_momentum::hermite_gram(output_occupations[1])
                * crate::phi4_momentum::hermite_gram(output_occupations[2])
                * crate::phi4_momentum::hermite_gram(output_occupations[3]);
            let coefficient = amplitude.re / output_norm.sqrt();
            if coefficient != 0.0 {
                let previous = column.get(&output_occupations).copied().unwrap_or(0.0);
                column.insert(output_occupations, previous + coefficient);
            }
        }
        Ok(column)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 1e-12
    }

    #[test]
    fn gaussian_mehler_elements_match_the_analytic_table() {
        let alpha = 0.7_f64;
        let rho = 1.0 / (1.0 + 2.0 * alpha);
        assert!(close(gaussian_mehler_element(alpha, 0, 0), rho.sqrt()));
        assert!(close(gaussian_mehler_element(alpha, 1, 1), rho.powf(1.5)));
        assert!(close(
            gaussian_mehler_element(alpha, 0, 2),
            -std::f64::consts::SQRT_2 * alpha * rho.powf(1.5)
        ));
        assert!(close(
            gaussian_mehler_element(alpha, 2, 2),
            (2.0 * alpha * alpha + 1.0) * rho.powf(2.5)
        ));
        assert_eq!(gaussian_mehler_element(alpha, 0, 1), 0.0);
        assert_eq!(gaussian_mehler_element(alpha, 1, 2), 0.0);
        for m in 0..=4 {
            for n in 0..=4 {
                assert_eq!(
                    gaussian_mehler_element(alpha, m, n),
                    gaussian_mehler_element(alpha, n, m)
                );
                if alpha == 0.0 {
                    assert_eq!(
                        gaussian_mehler_element(0.0, m, n),
                        if m == n { 1.0 } else { 0.0 }
                    );
                }
            }
        }
    }

    #[test]
    fn cs_regulator_adds_half_kappa_squared_phi_squared() {
        let model = ScalarMomCont::unit();
        let kappa = 1.3_f64;
        let vacuum = model.hermite_state(&[([0, 0, 0, 0], 1.0)]);
        let base = model
            .hamiltonian()
            .apply(&vacuum, ActionLimits::default())
            .unwrap();
        let regulated = model
            .hamiltonian_with_cs_regulator(kappa)
            .apply(&vacuum, ActionLimits::default())
            .unwrap();
        let vacuum_basis = model.inner_basis([0, 0, 0, 0]).unwrap();
        let difference = regulated[&vacuum_basis].re - base[&vacuum_basis].re;
        assert!(
            close(
                difference,
                0.5 * kappa * kappa * model.width_phi * model.width_phi
            ),
            "{difference}"
        );
    }

    #[test]
    fn gaussian_regulator_has_the_closed_form_vacuum_shift() {
        let model = ScalarMomCont::unit();
        let kappa = 1.7_f64;
        let alpha = model.width_k * model.width_k / (kappa * kappa);
        let rho = 1.0 / (1.0 + 2.0 * alpha);
        let vacuum_basis = model.inner_basis([0, 0, 0, 0]).unwrap();
        let mut vacuum = InnerVector::new();
        vacuum.insert(vacuum_basis.clone(), Complex64::new(1.0, 0.0));
        let base = model
            .hamiltonian()
            .apply(&vacuum, ActionLimits::default())
            .unwrap();
        let regulated = model
            .hamiltonian_with_gaussian_regulator(kappa)
            .apply(&vacuum, 6, ActionLimits::default())
            .unwrap();
        let shift = regulated[&vacuum_basis].re - base[&vacuum_basis].re;
        let expected = 0.5 * kappa * kappa * model.width_phi * model.width_phi * rho.powf(1.5);
        assert!(close(shift, expected), "{shift} vs {expected}");
        // At kappa -> 0 the regulated Hamiltonian reduces to the base one.
        let at_zero = model
            .hamiltonian_with_gaussian_regulator(0.0)
            .apply(&vacuum, 6, ActionLimits::default())
            .unwrap();
        assert_eq!(at_zero, base);
    }

    #[test]
    fn regulator_second_moments_match_the_ia2_fixture() {
        let model = ScalarMomCont::unit();
        let kappa = 1.4_f64;
        let alpha = model.width_k * model.width_k / (kappa * kappa);
        let vacuum_basis = model.inner_basis([0, 0, 0, 0]).unwrap();
        let mut vacuum = InnerVector::new();
        vacuum.insert(vacuum_basis.clone(), Complex64::new(1.0, 0.0));
        let base = model
            .hamiltonian()
            .apply(&vacuum, ActionLimits::default())
            .unwrap();
        let cs = model
            .hamiltonian_with_cs_regulator(kappa)
            .apply(&vacuum, ActionLimits::default())
            .unwrap();
        let cs_delta: Vec<Complex64> = cs
            .iter()
            .map(|(basis, amp)| *amp - base.get(basis).copied().unwrap_or_default())
            .collect();
        let cs_second = cs_delta.iter().map(|amp| amp.norm_sqr()).sum::<f64>();
        let cs_mean = (cs[&vacuum_basis] - base[&vacuum_basis]).re;
        assert!(close(cs_second, 0.75 * kappa.powi(4)), "{cs_second}");
        assert!(close(cs_second - cs_mean * cs_mean, 0.5 * kappa.powi(4)));
        let gauss = model
            .hamiltonian_with_gaussian_regulator(kappa)
            .apply(&vacuum, 16, ActionLimits::default())
            .unwrap();
        let mut gauss_second = 0.0;
        for (basis, amplitude) in &gauss {
            let delta = *amplitude - base.get(basis).copied().unwrap_or_default();
            gauss_second += delta.norm_sqr();
        }
        for (basis, amplitude) in &base {
            if !gauss.contains_key(basis) {
                gauss_second += amplitude.norm_sqr();
            }
        }
        let expected = 0.75 * kappa.powi(4) * (1.0 + 4.0 * alpha).powf(-1.5);
        // The degree-16 window leaves a 2e-5 tail from momentum occupations > 16.
        assert!(
            (gauss_second - expected).abs() < 1e-4,
            "{gauss_second} vs {expected}"
        );
        let gauss_mean = (gauss[&vacuum_basis] - base[&vacuum_basis]).re;
        let expected_mean = 0.5
            * kappa
            * kappa
            * model.width_phi
            * model.width_phi
            * (1.0 + 2.0 * alpha).powf(-1.5);
        assert!(
            close(gauss_mean, expected_mean),
            "{gauss_mean} vs {expected_mean}"
        );
    }

    #[test]
    fn gaussian_regulator_is_so3_invariant() {
        let model = ScalarMomCont::unit();
        let kappa = 1.1_f64;
        let ham = model.hamiltonian_with_gaussian_regulator(kappa);
        // States with one momentum-mode excitation in mode 1 and mode 2.
        let mut state_1 = InnerVector::new();
        state_1.insert(
            model.inner_basis([0, 2, 0, 0]).unwrap(),
            Complex64::new(1.0, 0.0),
        );
        let mut state_2 = InnerVector::new();
        state_2.insert(
            model.inner_basis([0, 0, 2, 0]).unwrap(),
            Complex64::new(1.0, 0.0),
        );
        let out_1 = ham.apply(&state_1, 6, ActionLimits::default()).unwrap();
        let out_2 = ham.apply(&state_2, 6, ActionLimits::default()).unwrap();
        // Apply the swap of momentum modes 1 <-> 2 to the output labels.
        let swap = |occupations: [u32; 4]| {
            [
                occupations[0],
                occupations[2],
                occupations[1],
                occupations[3],
            ]
        };
        let mut swapped = std::collections::BTreeMap::new();
        for (basis, amplitude) in &out_1 {
            let occupations = occupations_of(basis);
            let target = model.inner_basis(swap(occupations)).unwrap();
            swapped.insert(target, *amplitude);
        }
        assert_eq!(swapped.len(), out_2.len());
        for (basis, amplitude) in &swapped {
            let other = out_2.get(basis).expect("swapped basis present");
            assert!(
                (amplitude.re - other.re).abs() < 1e-12 && (amplitude.im - other.im).abs() < 1e-12,
                "{basis:?}: {amplitude:?} vs {other:?}"
            );
        }
    }
}
