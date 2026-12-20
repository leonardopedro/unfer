//! Continuous-momentum QED Maxwell fibre on `L²(ℝ³_k × ℝ³_A)`.
//!
//! Modes `0..=2` carry the continuous momentum multipliers `k = (k₀,k₁,k₂)`;
//! modes `3..=5` carry the gauge-field amplitudes `A = (A₀,A₁,A₂)`.  The
//! one-particle fibre operator is
//!
//! ```text
//!   h_QED^cont(k, A) = ½ Σ_j π_{A_j}²
//!                    + ½ (|k|² |A|² - (k · A)²)
//!                    = ½ Σ_j π_{A_j}² + ½ |k × A|².
//! ```
//!
//! The Hamiltonian is a real, Hermitian quadratic inner operator.  It commutes
//! with the continuous Gauss generator `G(k) = k · π_A`, and the magnetic
//! potential depends only on the transverse field projection
//! `A_⊥ = A − k (k·A)/|k|²`.
//!
//! In the Mehler–Hermite occupation basis every term carries even total `k`
//! degree and even total `A` degree.  More precisely, the cross term
//! `k_i A_i k_j A_j` flips the four coordinate parities in pairs, so the three
//! pair parities `(n_{k_i} + n_{A_i}) mod 2` and the total `k` parity are exact
//! conserved Z₂ charges.  [`QedMomCont::window_labels`] builds the even
//! invariant sector (`pair parities = 0`, total `k` parity `= 0`).
//! [`QedMomCont::window_labels_of_parity`] builds arbitrary exact
//! coordinate-parity windows, and
//! [`QedMomCont::window_labels_with_axial_source`] builds the window invariant
//! under an `A_axis` linear source coupling (`k` parity and the two other pair
//! parities conserved).
//!
//! This is a finite-window continuous-momentum fibre model.  It is not a
//! photon mass-gap claim and does not include charged-matter renormalization.

use crate::exact_inner::{
    ActionError, InnerExpr, InnerLadder, JointInnerBasis, JointOuterBasis, NestedVector,
};
use num_complex::Complex64;
use std::collections::BTreeSet;

/// Number of continuous momentum coordinates.
pub const SPATIAL: u32 = 3;
/// Total number of continuous coordinates (`3 k` + `3 A`).
pub const QED_COORDINATES: usize = 6;
/// Number of Dirac/Majorana spinor components in `ℂ⁴`.
pub const DIRAC_SPINORS: u32 = 4;

/// Mode index of the momentum multiplier `k_i`.
pub fn k_mode(i: u32) -> u32 {
    assert!(i < SPATIAL, "momentum index is 0, 1, or 2");
    i
}

/// Mode index of the field amplitude `A_i`.
pub fn field_mode(i: u32) -> u32 {
    assert!(i < SPATIAL, "field index is 0, 1, or 2");
    SPATIAL + i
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

/// A continuous-momentum QED Maxwell fibre with Mehler widths `width_k` and
/// `width_a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QedMomCont {
    /// Physical width of the Mehler reference Gaussian in each `k_i`.
    pub width_k: f64,
    /// Physical width of the Mehler reference Gaussian in each `A_i`.
    pub width_a: f64,
}

impl QedMomCont {
    /// Unit-width QED continuous-momentum fibre.
    pub fn unit() -> Self {
        Self {
            width_k: 1.0,
            width_a: 1.0,
        }
    }

    /// QED fibre with the given Mehler widths.
    pub fn with_widths(width_k: f64, width_a: f64) -> Self {
        assert!(width_k > 0.0 && width_a > 0.0, "widths must be positive");
        Self { width_k, width_a }
    }

    /// QED fibre with only `width_k` changed.
    pub fn with_width_k(width_k: f64) -> Self {
        Self::with_widths(width_k, 1.0)
    }

    /// Number of continuous coordinates (always `6`).
    pub fn num_coordinates(&self) -> usize {
        QED_COORDINATES
    }

    /// The exact ordered inner Hamiltonian `½|π_A|² + ½|k×A|²`.
    pub fn hamiltonian(&self) -> InnerExpr {
        let k_q: [InnerExpr; 3] = std::array::from_fn(|i| InnerExpr::coordinate(k_mode(i as u32)));
        let a_q: [InnerExpr; 3] =
            std::array::from_fn(|i| InnerExpr::coordinate(field_mode(i as u32)));
        let a_p: [InnerExpr; 3] =
            std::array::from_fn(|i| InnerExpr::momentum(field_mode(i as u32)));
        self.hamiltonian_with_operators(&k_q, &a_q, &a_p)
    }

    /// The same Hamiltonian with explicit coordinate/momentum expressions.
    ///
    /// This is used by canonical change-of-basis controls: substituting
    /// `q ↦ c q + 2 s p`, `p ↦ c p − (s/2) q` is a vacuum-preserving diagonal
    /// phase rotation, so the exact return probability is unchanged while the
    /// compressed matrix differs.
    pub fn hamiltonian_with_operators(
        &self,
        k_q: &[InnerExpr; 3],
        a_q: &[InnerExpr; 3],
        a_p: &[InnerExpr; 3],
    ) -> InnerExpr {
        let wk = self.width_k;
        let wa = self.width_a;
        let mut terms = Vec::new();

        // ½ Σ_j (p_{A_j} / width_a)².
        for p in a_p {
            terms.push(scaled(product(vec![p.clone(), p.clone()]), 0.5 / (wa * wa)));
        }

        // ½ (width_k width_a)² [ (Σ_i q_{k_i}²)(Σ_j q_{A_j}²) - (Σ_i q_{k_i} q_{A_i})² ].
        let mut k_sq = Vec::new();
        let mut a_sq = Vec::new();
        for i in 0..SPATIAL {
            let k = k_q[i as usize].clone();
            let a = a_q[i as usize].clone();
            k_sq.push(product(vec![k.clone(), k]));
            a_sq.push(product(vec![a.clone(), a]));
        }
        let mut k_dot_a = Vec::new();
        for i in 0..SPATIAL {
            k_dot_a.push(product(vec![
                k_q[i as usize].clone(),
                a_q[i as usize].clone(),
            ]));
        }
        let dispersion = sum(vec![
            product(vec![sum(k_sq), sum(a_sq)]),
            scaled(product(vec![sum(k_dot_a.clone()), sum(k_dot_a)]), -1.0),
        ]);
        terms.push(scaled(dispersion, 0.5 * wk * wk * wa * wa));
        sum(terms)
    }

    /// The continuous Gauss generator `G = k · π_A = Σ_i k_i π_{A_i}`.
    pub fn gauss_generator(&self) -> InnerExpr {
        let mut terms = Vec::new();
        for i in 0..SPATIAL {
            terms.push(product(vec![
                InnerExpr::coordinate(k_mode(i)),
                InnerExpr::momentum(field_mode(i)),
            ]));
        }
        scaled(sum(terms), self.width_k / self.width_a)
    }

    /// Displaced static-charge inner Hamiltonian `h_QED^cont + e A · J`.
    ///
    /// `source` is the static current vector `J = (J₀,J₁,J₂)` and `coupling`
    /// is the electric charge `e`.
    pub fn static_charge_hamiltonian(&self, source: [f64; 3], coupling: f64) -> InnerExpr {
        let mut terms = vec![self.hamiltonian()];
        for i in 0..SPATIAL {
            if source[i as usize] != 0.0 {
                terms.push(scaled(
                    InnerExpr::coordinate(field_mode(i)),
                    coupling * self.width_a * source[i as usize],
                ));
            }
        }
        sum(terms)
    }

    /// The one-particle inner basis label of a coordinate occupation vector.
    pub fn inner_basis(&self, occupations: &[u32]) -> Result<JointInnerBasis, ActionError> {
        assert_eq!(
            occupations.len(),
            QED_COORDINATES,
            "occupation vector must cover all six coordinates"
        );
        JointInnerBasis::new(
            occupations
                .iter()
                .enumerate()
                .map(|(mode, &n)| (mode as u32, n)),
            [],
        )
    }

    /// One outer excitation of a unit inner basis label.
    pub fn one_particle_basis(&self, occupations: &[u32]) -> JointOuterBasis {
        let inner = self
            .inner_basis(occupations)
            .expect("occupation vector is a valid inner label");
        JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label")
    }

    /// One outer excitation of a normalized inner superposition.
    pub fn one_particle(&self, support: &[(&[u32], f64)]) -> NestedVector {
        let norm_sq: f64 = support
            .iter()
            .map(|(_, amplitude)| amplitude * amplitude)
            .sum();
        assert!(norm_sq > 0.0, "state must be nonzero");
        let norm = norm_sq.sqrt();
        let mut state = NestedVector::new();
        for (occupations, amplitude) in support {
            let inner = self
                .inner_basis(occupations)
                .expect("occupation vector is a valid inner label");
            let outer = JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label");
            let previous = state.get(&outer).copied().unwrap_or_default();
            state.insert(outer, previous + Complex64::new(amplitude / norm, 0.0));
        }
        state
    }

    /// The invariant even-pair-parity, even-total-`k`-parity window with total
    /// Hermite degree at most `max_degree`.
    pub fn window_labels(max_degree: u32) -> BTreeSet<JointOuterBasis> {
        let mut labels = BTreeSet::new();
        let mut occupations = [0u32; QED_COORDINATES];
        fn recurse(
            cursor: usize,
            remaining: u32,
            occupations: &mut [u32; QED_COORDINATES],
            labels: &mut BTreeSet<JointOuterBasis>,
        ) {
            if cursor == QED_COORDINATES {
                if conserved_sector(occupations) {
                    let inner = JointInnerBasis::new(
                        occupations
                            .iter()
                            .enumerate()
                            .map(|(mode, &n)| (mode as u32, n)),
                        [],
                    )
                    .expect("valid occupations");
                    labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
                }
                return;
            }
            for n in 0..=remaining {
                occupations[cursor] = n;
                recurse(cursor + 1, remaining - n, occupations, labels);
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, &mut occupations, &mut labels);
        labels
    }

    /// Exact per-coordinate parity window: bit `m` of `parity_mask` is the
    /// occupation parity of coordinate `m` (`0..6`: `k₀,k₁,k₂,A₀,A₁,A₂`).
    pub fn window_labels_of_parity(max_degree: u32, parity_mask: u32) -> BTreeSet<JointOuterBasis> {
        let parities: Vec<u32> = (0..QED_COORDINATES)
            .map(|mode| (parity_mask >> mode) & 1)
            .collect();
        let mut labels = BTreeSet::new();
        let mut occupations = [0u32; QED_COORDINATES];
        fn recurse(
            cursor: usize,
            remaining: u32,
            parities: &[u32],
            occupations: &mut [u32; QED_COORDINATES],
            labels: &mut BTreeSet<JointOuterBasis>,
        ) {
            if cursor == parities.len() {
                let inner = JointInnerBasis::new(
                    occupations
                        .iter()
                        .enumerate()
                        .map(|(mode, &n)| (mode as u32, n)),
                    [],
                )
                .expect("valid occupations");
                labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
                return;
            }
            let mut n = parities[cursor];
            while n <= remaining {
                occupations[cursor] = n;
                recurse(cursor + 1, remaining - n, parities, occupations, labels);
                n += 2;
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, &parities, &mut occupations, &mut labels);
        labels
    }

    /// The window invariant under a linear `A_axis` static-charge source:
    /// total `k` parity is even, pair parities of the two other axes are even,
    /// and the source-axis pair parity is unrestricted.
    pub fn window_labels_with_axial_source(
        max_degree: u32,
        axis: u32,
    ) -> BTreeSet<JointOuterBasis> {
        assert!(axis < SPATIAL, "source axis is 0, 1, or 2");
        let mut labels = BTreeSet::new();
        let mut occupations = [0u32; QED_COORDINATES];
        fn recurse(
            cursor: usize,
            remaining: u32,
            axis: u32,
            occupations: &mut [u32; QED_COORDINATES],
            labels: &mut BTreeSet<JointOuterBasis>,
        ) {
            if cursor == QED_COORDINATES {
                let k_parity: u32 = (0..3).map(|i| occupations[i]).sum::<u32>() & 1;
                let keeps = k_parity == 0
                    && (0..3).all(|i| {
                        i == axis
                            || ((occupations[i as usize] + occupations[3 + i as usize]) & 1) == 0
                    });
                if keeps {
                    let inner = JointInnerBasis::new(
                        occupations
                            .iter()
                            .enumerate()
                            .map(|(mode, &n)| (mode as u32, n)),
                        [],
                    )
                    .expect("valid occupations");
                    labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
                }
                return;
            }
            for n in 0..=remaining {
                occupations[cursor] = n;
                recurse(cursor + 1, remaining - n, axis, occupations, labels);
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, axis, &mut occupations, &mut labels);
        labels
    }

    /// Per-coordinate parity bitmask of a one-particle outer label.
    pub fn coordinate_parity(&self, label: &JointOuterBasis) -> Option<u32> {
        let occupation = occupation_vector(label)?;
        Some(
            occupation
                .iter()
                .enumerate()
                .map(|(mode, &n)| (n & 1) << mode)
                .sum(),
        )
    }

    /// The three pair parities `(n_{k_i}+n_{A_i}) mod 2` and total `k` parity.
    pub fn conserved_parities(&self, label: &JointOuterBasis) -> Option<([u32; 3], u32)> {
        let occ = occupation_vector(label)?;
        let pairs = [
            (occ[0] + occ[3]) & 1,
            (occ[1] + occ[4]) & 1,
            (occ[2] + occ[5]) & 1,
        ];
        let k_parity = (occ[0] + occ[1] + occ[2]) & 1;
        Some((pairs, k_parity))
    }
}

fn occupation_vector(label: &JointOuterBasis) -> Option<[u32; QED_COORDINATES]> {
    let occupied = label.inner_occupations();
    let (inner, _) = occupied.first()?;
    if occupied.len() != 1 {
        return None;
    }
    let mut occupation = [0u32; QED_COORDINATES];
    for (mode, n) in inner.bosons() {
        if (*mode as usize) >= QED_COORDINATES {
            return None;
        }
        occupation[*mode as usize] = *n;
    }
    Some(occupation)
}

fn conserved_sector(occupation: &[u32; QED_COORDINATES]) -> bool {
    let pair_ok = (0..3).all(|i| ((occupation[i] + occupation[3 + i]) & 1) == 0);
    let k_parity: u32 = (occupation[0] + occupation[1] + occupation[2]) & 1;
    pair_ok && k_parity == 0
}

fn mat4_zero() -> [[Complex64; 4]; 4] {
    [[Complex64::new(0.0, 0.0); 4]; 4]
}

fn mat4_mul(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for r in 0..4 {
        for c in 0..4 {
            let mut value = Complex64::new(0.0, 0.0);
            for k in 0..4 {
                value += a[r][k] * b[k][c];
            }
            out[r][c] = value;
        }
    }
    out
}

fn mat4_add(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][c] + b[r][c];
        }
    }
    out
}

fn mat4_scale(a: &[[Complex64; 4]; 4], factor: Complex64) -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][c] * factor;
        }
    }
    out
}

fn mat4_norm(a: &[[Complex64; 4]; 4]) -> f64 {
    let mut total = 0.0;
    for r in 0..4 {
        for c in 0..4 {
            total += a[r][c].norm_sqr();
        }
    }
    total.sqrt()
}

fn c(x: f64) -> Complex64 {
    Complex64::new(x, 0.0)
}

fn mat4_from_real(rows: [[f64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for r in 0..4 {
        for col in 0..4 {
            out[r][col] = c(rows[r][col]);
        }
    }
    out
}

/// The four real Majorana matrices `iγ^μ` printed in `book.tex` lines
/// 5274–5300 in the given Majorana basis.  They satisfy
/// `(iγ^μ)(iγ^ν) + (iγ^ν)(iγ^μ) = -2 η^{μν}` with
/// `η = diag(1, -1, -1, -1)`.
pub fn majorana_matrices() -> [[[Complex64; 4]; 4]; 4] {
    [
        mat4_from_real([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ]),
        mat4_from_real([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]),
        mat4_from_real([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]),
        mat4_from_real([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0, 0.0],
        ]),
    ]
}

/// The three Hermitian Dirac velocity matrices `α^r = (iγ^0)(iγ^r)`.
pub fn dirac_alpha() -> [[[Complex64; 4]; 4]; 3] {
    let g = majorana_matrices();
    std::array::from_fn(|i| mat4_mul(&g[0], &g[i + 1]))
}

/// The Hermitian Dirac mass matrix `β = i(iγ^0)` with `β² = I₄`.
pub fn dirac_beta() -> [[Complex64; 4]; 4] {
    let g = majorana_matrices();
    mat4_scale(&g[0], Complex64::new(0.0, 1.0))
}

/// Check the Majorana Clifford algebra, `α`/`β` Hermiticity and the squared
/// commuting Dirac symbol identity.
pub fn verify_dirac_clifford() -> Result<(), String> {
    let g = majorana_matrices();
    for mu in 0..4 {
        for nu in 0..4 {
            let anticommutator = mat4_add(&mat4_mul(&g[mu], &g[nu]), &mat4_mul(&g[nu], &g[mu]));
            let expected = if mu == nu {
                if mu == 0 { -2.0 } else { 2.0 }
            } else {
                0.0
            };
            let diff = mat4_add(
                &anticommutator,
                &mat4_scale(&mat4_identity(), c(-expected)),
            );
            if mat4_norm(&diff) > 1e-12 {
                return Err(format!(
                    "Majorana Clifford relation failed at ({mu},{nu}): {}",
                    mat4_norm(&diff)
                ));
            }
        }
    }
    let alpha = dirac_alpha();
    let beta = dirac_beta();
    let eye = mat4_identity();
    for r in 0..3 {
        if mat4_norm(&mat4_add(
            &alpha[r],
            &mat4_scale(&mat4_adjoint(&alpha[r]), c(-1.0)),
        )) > 1e-12
        {
            return Err(format!("alpha[{r}] is not Hermitian"));
        }
        if mat4_norm(&mat4_add(&mat4_mul(&alpha[r], &alpha[r]), &mat4_scale(&eye, c(-1.0)))) > 1e-12 {
            return Err(format!("alpha[{r}]^2 != I"));
        }
        for s in 0..3 {
            let anti = mat4_add(
                &mat4_mul(&alpha[r], &alpha[s]),
                &mat4_mul(&alpha[s], &alpha[r]),
            );
            let target = if r == s {
                mat4_scale(&eye, c(2.0))
            } else {
                mat4_zero()
            };
            if mat4_norm(&mat4_add(&anti, &mat4_scale(&target, c(-1.0)))) > 1e-12 {
                return Err(format!("alpha anticommutator failed at ({r},{s})"));
            }
            let mix = mat4_add(
                &mat4_mul(&beta, &alpha[r]),
                &mat4_mul(&alpha[r], &beta),
            );
            if mat4_norm(&mix) > 1e-12 {
                return Err(format!("beta must anticommute with alpha[{r}]"));
            }
        }
    }
    if mat4_norm(&mat4_add(
        &beta,
        &mat4_scale(&mat4_adjoint(&beta), c(-1.0)),
    )) > 1e-12
    {
        return Err("beta is not Hermitian".into());
    }
    if mat4_norm(&mat4_add(&mat4_mul(&beta, &beta), &mat4_scale(&eye, c(-1.0)))) > 1e-12 {
        return Err("beta^2 != I".into());
    }
    // Squared commuting minimal-coupling symbol for a sample vector.
    let v = [0.7, -1.3, 2.1];
    let m = 1.7;
    let mut d = mat4_scale(&beta, c(m));
    for r in 0..3 {
        d = mat4_add(&d, &mat4_scale(&alpha[r], c(v[r])));
    }
    let square = mat4_mul(&d, &d);
    let scalar = v.iter().map(|x| x * x).sum::<f64>() + m * m;
    if mat4_norm(&mat4_add(&square, &mat4_scale(&eye, c(-scalar)))) > 1e-11 {
        return Err("commuting Dirac symbol square != (|v|^2 + m^2) I".into());
    }
    Ok(())
}

fn mat4_identity() -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for i in 0..4 {
        out[i][i] = c(1.0);
    }
    out
}

fn mat4_adjoint(a: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = mat4_zero();
    for r in 0..4 {
        for col in 0..4 {
            out[r][col] = a[col][r].conj();
        }
    }
    out
}

fn spinor_bilinear(matrix: &[[Complex64; 4]; 4]) -> InnerExpr {
    let mut terms = Vec::new();
    for r in 0..4 {
        for col in 0..4 {
            let coefficient = matrix[r][col];
            if coefficient.norm_sqr() == 0.0 {
                continue;
            }
            let bilinear = InnerExpr::Product(vec![
                InnerExpr::Ladder(InnerLadder::FermionCreate(r as u32)),
                InnerExpr::Ladder(InnerLadder::FermionAnnihilate(col as u32)),
            ]);
            terms.push(bilinear.scaled(coefficient));
        }
    }
    InnerExpr::Sum(terms)
}

/// Continuous-momentum Dirac–Maxwell inner operator on
/// `L²(ℝ³_k × ℝ³_A) ⊗ ℂ⁴` (`book.tex` lines 5274–5300).
///
/// The spinor components `0..4` are encoded as four inner fermionic modes;
/// only the one-spinor sector is used by [`Self::window_labels`].  The inner
/// operator is
///
/// ```text
///   h_Dirac-Max(k, A) = ½|π_A|² + ½|k × A|²
///                     + α · (k − e A) + β m,
/// ```
/// with `α^r = (iγ^0)(iγ^r)` and `β = i(iγ^0)`.  The whole expression is one
/// inner operator, lifted once by `dΓ`; no outer cubic vertex is used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QedDiracMomCont {
    /// Electric charge `e`.
    pub coupling: f64,
    /// Physical Dirac mass `m`.
    pub mass: f64,
    /// Physical Mehler width of each `k_i`.
    pub width_k: f64,
    /// Physical Mehler width of each `A_i`.
    pub width_a: f64,
}

impl QedDiracMomCont {
    /// Unit coupling, unit mass and unit Mehler widths.
    pub fn unit() -> Self {
        Self {
            coupling: 1.0,
            mass: 1.0,
            width_k: 1.0,
            width_a: 1.0,
        }
    }

    /// Unit widths with the given coupling and mass.
    pub fn new(coupling: f64, mass: f64) -> Self {
        Self {
            coupling,
            mass,
            width_k: 1.0,
            width_a: 1.0,
        }
    }

    /// Free Maxwell fibre underlying this Dirac–Maxwell operator.
    pub fn maxwell_model(&self) -> QedMomCont {
        QedMomCont::with_widths(self.width_k, self.width_a)
    }

    /// The Maxwell part `½|π_A|² + ½|k × A|²` alone.
    pub fn maxwell_hamiltonian(&self) -> InnerExpr {
        self.maxwell_model().hamiltonian()
    }

    /// The derivative of the Hamiltonian with respect to `e`:
    /// `∂h/∂e = −Σ_r α^r A_r` (in physical `A` units).
    pub fn coupling_operator(&self) -> InnerExpr {
        let alpha = dirac_alpha();
        let mut terms = Vec::new();
        for r in 0..3 {
            let a = InnerExpr::coordinate(field_mode(r as u32)).scaled(c(self.width_a));
            let term = InnerExpr::Product(vec![spinor_bilinear(&alpha[r]), a]).scaled(c(-1.0));
            terms.push(term);
        }
        InnerExpr::Sum(terms)
    }

    /// The minimal-coupling Dirac part `α · (k − e A) + β m` on the
    /// one-spinor sector.
    pub fn dirac_hamiltonian(&self) -> InnerExpr {
        let alpha = dirac_alpha();
        let beta = dirac_beta();
        let mut terms = Vec::new();
        for r in 0..3 {
            let k = InnerExpr::coordinate(k_mode(r as u32)).scaled(c(self.width_k));
            let a = InnerExpr::coordinate(field_mode(r as u32))
                .scaled(c(-self.coupling * self.width_a));
            let velocity = InnerExpr::Sum(vec![k, a]);
            terms.push(InnerExpr::Product(vec![spinor_bilinear(&alpha[r]), velocity]));
        }
        terms.push(spinor_bilinear(&beta).scaled(c(self.mass)));
        InnerExpr::Sum(terms)
    }

    /// The complete inner Dirac–Maxwell Hamiltonian
    /// `h_Maxwell + α·(k − e A) + β m`.
    pub fn hamiltonian(&self) -> InnerExpr {
        InnerExpr::Sum(vec![self.maxwell_hamiltonian(), self.dirac_hamiltonian()])
    }

    /// One-spinor inner basis label with the given bosonic occupations.
    pub fn inner_basis(
        &self,
        occupations: &[u32],
        spinor: u32,
    ) -> Result<JointInnerBasis, ActionError> {
        assert_eq!(
            occupations.len(),
            QED_COORDINATES,
            "occupation vector must cover all six bosonic coordinates"
        );
        assert!(spinor < DIRAC_SPINORS, "spinor index is 0..3");
        JointInnerBasis::new(
            occupations
                .iter()
                .enumerate()
                .map(|(mode, &n)| (mode as u32, n)),
            [spinor],
        )
    }

    /// One outer excitation of a unit inner spinor label.
    pub fn one_particle_basis(&self, occupations: &[u32], spinor: u32) -> JointOuterBasis {
        let inner = self
            .inner_basis(occupations, spinor)
            .expect("valid Dirac inner label");
        JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label")
    }

    /// One outer excitation of a normalized inner spinor superposition.
    pub fn one_particle(
        &self,
        support: &[(&[u32], u32, f64)],
    ) -> NestedVector {
        let norm_sq: f64 = support
            .iter()
            .map(|(_, _, amplitude)| amplitude * amplitude)
            .sum();
        assert!(norm_sq > 0.0, "state must be nonzero");
        let norm = norm_sq.sqrt();
        let mut state = NestedVector::new();
        for (occupations, spinor, amplitude) in support {
            let inner = self
                .inner_basis(occupations, *spinor)
                .expect("valid Dirac inner label");
            let outer = JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label");
            let previous = state.get(&outer).copied().unwrap_or_default();
            state.insert(outer, previous + Complex64::new(amplitude / norm, 0.0));
        }
        state
    }

    /// All one-spinor outer labels with bosonic Hermite degree at most
    /// `max_degree` (all six coordinate occupations, all four spinors).
    pub fn window_labels(max_degree: u32) -> BTreeSet<JointOuterBasis> {
        let model = QedDiracMomCont::unit();
        let mut labels = BTreeSet::new();
        let mut occupations = [0u32; QED_COORDINATES];
        fn recurse(
            cursor: usize,
            remaining: u32,
            occupations: &mut [u32; QED_COORDINATES],
            model: &QedDiracMomCont,
            labels: &mut BTreeSet<JointOuterBasis>,
        ) {
            if cursor == QED_COORDINATES {
                for spinor in 0..DIRAC_SPINORS {
                    labels.insert(model.one_particle_basis(occupations, spinor));
                }
                return;
            }
            for n in 0..=remaining {
                occupations[cursor] = n;
                recurse(cursor + 1, remaining - n, occupations, model, labels);
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, &mut occupations, &model, &mut labels);
        labels
    }

    /// Extract `(bosonic occupations, spinor)` from a one-spinor outer label.
    pub fn label_data(
        &self,
        label: &JointOuterBasis,
    ) -> Option<([u32; QED_COORDINATES], u32)> {
        let occupied = label.inner_occupations();
        if occupied.len() != 1 {
            return None;
        }
        let inner = &occupied[0].0;
        let fermions = inner.fermions();
        if fermions.len() != 1 {
            return None;
        }
        let spinor = *fermions.iter().next()?;
        if spinor >= DIRAC_SPINORS {
            return None;
        }
        let mut occupation = [0u32; QED_COORDINATES];
        for (mode, n) in inner.bosons() {
            if (*mode as usize) >= QED_COORDINATES {
                return None;
            }
            occupation[*mode as usize] = *n;
        }
        Some((occupation, spinor))
    }
}

/// The abelian magnetic potential `½ |k × A|² = ½(|k|²|A|² - (k·A)²)`.
pub fn magnetic_potential(k: [f64; 3], a: [f64; 3]) -> f64 {
    let k_sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    let a_sq = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    let k_dot_a = k[0] * a[0] + k[1] * a[1] + k[2] * a[2];
    0.5 * (k_sq * a_sq - k_dot_a * k_dot_a)
}

/// The transverse projector `P_⊥ = I - k kᵀ / |k|²`.
pub fn transverse_projector(k: [f64; 3]) -> [[f64; 3]; 3] {
    let k_sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    assert!(k_sq > 0.0, "k must be nonzero");
    let mut p = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            p[i][j] = if i == j { 1.0 } else { 0.0 } - k[i] * k[j] / k_sq;
        }
    }
    p
}

/// The longitudinal projector `P_∥ = k kᵀ / |k|²`.
pub fn longitudinal_projector(k: [f64; 3]) -> [[f64; 3]; 3] {
    let k_sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    assert!(k_sq > 0.0, "k must be nonzero");
    let mut p = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            p[i][j] = k[i] * k[j] / k_sq;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_inner::{ActionLimits, NestedVector};
    use num_complex::Complex64 as C;

    fn delta() -> NestedVector {
        let occ = [0u32; QED_COORDINATES];
        let label = QedMomCont::unit().one_particle_basis(&occ);
        NestedVector::from([(label, C::new(1.0, 0.0))])
    }

    fn label(occ: [u32; QED_COORDINATES]) -> JointOuterBasis {
        QedMomCont::unit().one_particle_basis(&occ)
    }

    #[test]
    fn window_sizes_and_exact_parities() {
        assert_eq!(QedMomCont::unit().num_coordinates(), 6);
        let all_even = QedMomCont::window_labels_of_parity(2, 0);
        assert_eq!(all_even.len(), 7, "vacuum + six degree-2 even labels");
        for lbl in &all_even {
            assert_eq!(QedMomCont::unit().coordinate_parity(lbl), Some(0));
        }
        let odd_k0 = QedMomCont::window_labels_of_parity(2, 1);
        assert_eq!(odd_k0.len(), 1, "only k_0 = 1 fits degree two");
        for lbl in &odd_k0 {
            assert_eq!(QedMomCont::unit().coordinate_parity(lbl), Some(1));
        }

        assert_eq!(QedMomCont::window_labels(2).len(), 7);
        assert_eq!(QedMomCont::window_labels(4).len(), 31);
        assert_eq!(QedMomCont::window_labels(6).len(), 105);
        assert_eq!(QedMomCont::window_labels(8).len(), 294);
        for lbl in &QedMomCont::window_labels(4) {
            let (pairs, k_parity) = QedMomCont::unit().conserved_parities(lbl).unwrap();
            assert_eq!(pairs, [0, 0, 0]);
            assert_eq!(k_parity, 0);
            // Every label is at most degree four.
            let occ = occupation_vector(lbl).unwrap();
            assert!(occ.iter().sum::<u32>() <= 4);
        }
        assert_eq!(QedMomCont::window_labels_with_axial_source(8, 0).len(), 441);
    }

    #[test]
    fn hamiltonian_is_hermitian_even_and_gauss_commutes() {
        let model = QedMomCont::unit();
        let h = model.hamiltonian();
        let gauss = model.gauss_generator();
        let limits = ActionLimits::default();
        let window = QedMomCont::window_labels(2);
        let labels: Vec<_> = window.iter().cloned().collect();
        let seed = |lbl: &JointOuterBasis| NestedVector::from([(lbl.clone(), C::new(1.0, 0.0))]);

        // Matrix is real and Hermitian on the invariant window.
        let mut mat = vec![vec![C::new(0.0, 0.0); labels.len()]; labels.len()];
        for (j, lbl) in labels.iter().enumerate() {
            let image = h.d_gamma(&seed(lbl), limits).unwrap();
            for (i, tgt) in labels.iter().enumerate() {
                mat[i][j] = image.get(tgt).copied().unwrap_or_default();
            }
        }
        for (i, row) in mat.iter().enumerate() {
            for (j, z) in row.iter().enumerate() {
                assert!(z.im.abs() < 1e-12);
                assert!((z.re - mat[j][i].re).abs() < 1e-10);
            }
        }

        // Every action image stays in the conserved parity sector.
        for lbl in &labels {
            let image = h.d_gamma(&seed(lbl), limits).unwrap();
            for tgt in image.keys() {
                let (pairs, k_parity) = model.conserved_parities(tgt).unwrap();
                assert_eq!(pairs, [0, 0, 0]);
                assert_eq!(k_parity, 0);
            }
        }

        // Exact continuous Gauss commutation [G, H] = 0 on Fock states.
        let gh = product(vec![gauss.clone(), h.clone()]);
        let hg = product(vec![h.clone(), gauss.clone()]);
        let comm = sum(vec![gh, scaled(hg, -1.0)]);
        let states: Vec<NestedVector> = vec![
            delta(),
            NestedVector::from([(label([1, 0, 0, 0, 0, 0]), C::new(1.0, 0.0))]),
            NestedVector::from([(label([0, 1, 0, 1, 0, 0]), C::new(1.0, 0.0))]),
            NestedVector::from([(label([1, 1, 0, 1, 1, 0]), C::new(1.0, 0.0))]),
        ];
        for state in &states {
            let image = comm.d_gamma(state, limits).unwrap();
            let norm: f64 = image.values().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            assert!(norm < 1e-12, "Gauss commutator norm {norm}");
        }
    }

    #[test]
    fn transverse_longitudinal_split_and_free_limit() {
        let k = [1.2, -0.7, 0.4];
        let a = [0.3, 0.9, -0.5];
        let p_perp = transverse_projector(k);
        let p_par = longitudinal_projector(k);
        // Idempotent, complementary and orthogonal.
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (p_perp[i][j] + p_par[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14
                );
            }
        }
        let mut p2 = [[0.0; 3]; 3];
        let mut cross = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for l in 0..3 {
                    p2[i][j] += p_perp[i][l] * p_perp[l][j];
                    cross[i][j] += p_perp[i][l] * p_par[l][j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!((p2[i][j] - p_perp[i][j]).abs() < 1e-14);
                assert!(cross[i][j].abs() < 1e-14);
            }
        }
        let a_perp: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| p_perp[i][j] * a[j]).sum());
        let k_sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        let a_perp_sq: f64 = a_perp.iter().map(|v| v * v).sum();
        assert!(
            (magnetic_potential(k, a) - 0.5 * k_sq * a_perp_sq).abs() < 1e-13,
            "magnetic potential must depend only on the transverse projection"
        );
        // Longitudinal field has zero magnetic potential.
        let a_par: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| p_par[i][j] * a[j]).sum());
        assert!(magnetic_potential(k, a_par).abs() < 1e-14);
        // The empty-vacuum action is nonzero (zero-point kinetic energy).
        let h_img = QedMomCont::unit()
            .hamiltonian()
            .d_gamma(&delta(), ActionLimits::default())
            .unwrap();
        assert!(!h_img.is_empty());
    }

    #[test]
    fn static_charge_window_preserves_source_invariants() {
        let model = QedMomCont::unit();
        let h = model.static_charge_hamiltonian([1.0, 0.0, 0.0], 0.3);
        let window = QedMomCont::window_labels_with_axial_source(4, 0);
        let limits = ActionLimits::default();
        for lbl in &window {
            let state = NestedVector::from([(lbl.clone(), C::new(1.0, 0.0))]);
            let image = h.d_gamma(&state, limits).unwrap();
            for tgt in image.keys() {
                let (pairs, k_parity) = model.conserved_parities(tgt).unwrap();
                assert_eq!(k_parity, 0);
                assert_eq!(pairs[1], 0);
                assert_eq!(pairs[2], 0);
            }
        }
    }

    #[test]
    fn unit_vacuum_column_is_exact_untruncated_mehler() {
        let model = QedMomCont::unit();
        let h = model.hamiltonian();
        let vac_occ = [0u32; QED_COORDINATES];
        let vac = model.one_particle_basis(&vac_occ);
        let seed = NestedVector::from([(vac.clone(), C::new(1.0, 0.0))]);
        let image = h.d_gamma(&seed, ActionLimits::default()).unwrap();
        assert_eq!(image.len(), 16, "h_QED^cont |0> must have 16 nonzero components");
        let mut mean = C::new(0.0, 0.0);
        let mut norm_sq = 0.0_f64;
        let mut tail = 0.0_f64;
        for (tgt, amplitude) in &image {
            let occ = occupation_vector(tgt).expect("one-particle inner label");
            assert!(amplitude.im.abs() < 1e-12, "vacuum column must be real");
            let a = amplitude.re;
            if occ == vac_occ {
                mean = *amplitude;
                assert!((a - 27.0 / 8.0).abs() < 1e-12, "mean {a}");
            }
            let degree: u32 = occ.iter().sum();
            if degree > 2 {
                tail += a * a;
            }
            norm_sq += a * a;
            let expected = match occ {
                _ if occ == vac_occ => 27.0 / 8.0,
                _ if occ == [0, 0, 0, 2, 0, 0]
                    || occ == [0, 0, 0, 0, 2, 0]
                    || occ == [0, 0, 0, 0, 0, 2] =>
                {
                    7.0 * std::f64::consts::SQRT_2 / 8.0
                }
                _ if occ == [2, 0, 0, 0, 0, 0]
                    || occ == [0, 2, 0, 0, 0, 0]
                    || occ == [0, 0, 2, 0, 0, 0] =>
                {
                    std::f64::consts::SQRT_2
                }
                _ if degree == 4 => {
                    let mixed = occ[0] == 1 && occ[1] == 1 && occ[2] == 0
                        || occ[0] == 1 && occ[2] == 1 && occ[1] == 0
                        || occ[1] == 1 && occ[2] == 1 && occ[0] == 0;
                    if mixed {
                        -1.0
                    } else {
                        1.0
                    }
                }
                _ => 0.0,
            };
            assert!(
                (a - expected).abs() < 1e-12,
                "vacuum column entry {occ:?}: got {a}, expected {expected}"
            );
        }
        assert!((norm_sq - 1983.0 / 64.0).abs() < 1e-11, "norm^2 {norm_sq}");
        let variance = norm_sq - mean.re * mean.re;
        assert!((variance - 627.0 / 32.0).abs() < 1e-11, "variance {variance}");
        assert!((tail - 9.0).abs() < 1e-11, "degree-4 tail {tail}");
    }

    #[test]
    fn dirac_majorana_clifford_and_inner_hamiltonian_hermitian() {
        verify_dirac_clifford().expect("Dirac/Majorana Clifford identities");

        let model = QedDiracMomCont::new(0.3, 1.0);
        assert_eq!(QedDiracMomCont::window_labels(1).len(), 28);
        assert_eq!(QedDiracMomCont::window_labels(2).len(), 112);

        let h = model.hamiltonian();
        let limits = ActionLimits::default();
        let labels: Vec<_> = QedDiracMomCont::window_labels(1).into_iter().collect();
        for lbl in &labels {
            let (_, spinor) = model.label_data(lbl).expect("one-spinor label");
            assert!(spinor < DIRAC_SPINORS);
            let seed = NestedVector::from([(lbl.clone(), C::new(1.0, 0.0))]);
            let image = h.d_gamma(&seed, limits).expect("finite Dirac action");
            for target in image.keys() {
                let (_, target_spinor) = model
                    .label_data(target)
                    .expect("Dirac action stays in the one-spinor sector");
                assert!(target_spinor < DIRAC_SPINORS);
            }
        }

        // Compressed matrix on the degree-one window must be Hermitian.
        let n = labels.len();
        let mut mat = vec![vec![C::new(0.0, 0.0); n]; n];
        for (j, lbl) in labels.iter().enumerate() {
            let seed = NestedVector::from([(lbl.clone(), C::new(1.0, 0.0))]);
            let image = h.d_gamma(&seed, limits).expect("finite Dirac action");
            for (i, target) in labels.iter().enumerate() {
                mat[i][j] = image.get(target).copied().unwrap_or_default();
            }
        }
        for (i, row) in mat.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert!(
                    (value.re - mat[j][i].re).abs() < 1e-10
                        && (value.im + mat[j][i].im).abs() < 1e-10,
                    "h must be Hermitian at ({i},{j})"
                );
            }
        }

        // h(e) = h_0 + e * (∂h/∂e) on a non-vacuum spinor state.
        let h0 = InnerExpr::Sum(vec![
            model.maxwell_hamiltonian(),
            QedDiracMomCont::new(0.0, model.mass).dirac_hamiltonian(),
        ]);
        let v = model.coupling_operator();
        let probe = model.one_particle_basis(&[0, 0, 0, 1, 0, 0], 1);
        let psi = NestedVector::from([(probe, C::new(1.0, 0.0))]);
        let direct = h.d_gamma(&psi, limits).expect("h image");
        let zero = h0.d_gamma(&psi, limits).expect("h0 image");
        let derivative = v.d_gamma(&psi, limits).expect("V image");
        let mut linear = zero.clone();
        for (target, amp) in derivative {
            *linear.entry(target).or_default() += amp * C::new(model.coupling, 0.0);
        }
        let mut diff = direct;
        for (target, amp) in linear {
            *diff.entry(target).or_default() -= amp;
        }
        let norm = diff.values().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!(norm < 1e-12, "h(e) = h0 + e V mismatch {norm}");
    }
}
