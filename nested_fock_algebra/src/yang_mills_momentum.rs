//! Continuous-momentum parity-even QYM fibre (SU(2) 12-coordinate benchmark).
//!
//! The fibre lives on `L²(ℝ³_k × ℝ^{3 N_c}_A)` with the three continuous
//! momentum multipliers `k = (k₀, k₁, k₂)` in modes `0..=2` and the gauge-field
//! amplitudes `A_{j a}` in modes `3 + 3 j + a` (`j` spatial, `a` colour).  For
//! the SU(2) benchmark `N_c = 3` this is the twelve-coordinate operator
//!
//! ```text
//!   h_QYM^cont(k, A) = ½ Σ_{j,a} π_{j a}²
//!                    + ½ Σ_a |k × A_a|²
//!                    + g²/8 Σ_{i,a} (ε_{ijk} f_{abc} A_{j b} A_{k c})²,
//! ```
//!
//! where `f_{abc} = ε_{abc}` for SU(2).  It is the continuous-momentum peer of
//! [`crate::phi4_momentum::ScalarMomCont`]: `k` and `A` stay continuous
//! multiplication coordinates; only the Mehler–Hermite occupation window and
//! the Krylov rank are discrete.
//!
//! Every term carries an even total degree in the three `k` coordinates and an
//! even total degree in the nine `A` coordinates, so the total `k`-parity and
//! total `A`-parity sectors decouple exactly.  Individual coordinate parity bits
//! are not all conserved: the cross terms of `|k × A_a|²` flip them in pairs.
//! [`YangMillsMomCont::window_labels`] builds the all-even-occupation window;
//! [`YangMillsMomCont::window_labels_of_parity`] accepts a per-coordinate parity
//! bitmask for building arbitrary finite windows.
//!
//! This is the fibre model of `docs/QYM_ANALYTIC_PLAN.md` object 2.  It omits
//! the cubic gradient vertex `-g(∇×A)·(A×A)` of the full 3D jet model by
//! construction; the pure-imaginary cross term of `||i(k×A) - (g/2)(A×A)||²`
//! vanishes on the parity-even real Hermite fibre.  No continuum gap is claimed.

use crate::exact_inner::{ActionError, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector};
use num_complex::Complex64;
use std::collections::BTreeSet;

/// Modes `0..=2` carry the continuous momentum multipliers `k`.
pub const K_MODES: [u32; 3] = [0, 1, 2];
/// Number of spatial directions.
pub const SPATIAL: u32 = 3;
/// SU(2) colour count; the benchmark has `3 + 3 * 3 = 12` coordinates.
pub const SU2_COLORS: u32 = 3;

/// Mode index of the continuous momentum multiplier `k_i`.
pub fn k_mode(i: u32) -> u32 {
    assert!(i < SPATIAL, "momentum index is 0, 1, or 2");
    K_MODES[i as usize]
}

/// Mode index of the gauge-field amplitude `A_{j a}`.
pub fn field_mode(j: u32, a: u32, n_color: u32) -> u32 {
    assert!(j < SPATIAL, "spatial index is 0, 1, or 2");
    assert!(a < n_color, "colour index is in range");
    3 + SPATIAL * j + a
}

fn eps3(a: u32, b: u32, c: u32) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

/// A continuous-momentum QYM fibre with coupling `g` and `n_color` colours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YangMillsMomCont {
    /// Nonabelian coupling `g`; `g = 0` is the free-Maxwell limit.
    pub g: f64,
    /// Number of colours (`3` for the SU(2) 12-coordinate benchmark).
    pub n_color: u32,
    /// Physical width of the Mehler reference Gaussian in each `k_i`.
    pub width_k: f64,
    /// Physical width of the Mehler reference Gaussian in each `A_{j a}`.
    pub width_a: f64,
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

impl YangMillsMomCont {
    /// The SU(2) fixture point: `g = 1`, three colours, unit Mehler widths.
    pub fn unit() -> Self {
        Self {
            g: 1.0,
            n_color: SU2_COLORS,
            width_k: 1.0,
            width_a: 1.0,
        }
    }

    /// The SU(2) benchmark at coupling `g` and unit widths.
    pub fn with_coupling(g: f64) -> Self {
        Self {
            g,
            n_color: SU2_COLORS,
            width_k: 1.0,
            width_a: 1.0,
        }
    }

    /// The free-Maxwell (`g = 0`) limit of the SU(2) benchmark.
    pub fn free_maxwell() -> Self {
        Self::with_coupling(0.0)
    }

    /// General fibre parameters.
    pub fn with_parameters(g: f64, n_color: u32, width_k: f64, width_a: f64) -> Self {
        assert!(n_color > 0, "at least one colour is required");
        assert!(width_k > 0.0 && width_a > 0.0, "widths must be positive");
        Self {
            g,
            n_color,
            width_k,
            width_a,
        }
    }

    /// Number of continuous coordinates: `3 + 3 * n_color`.
    pub fn num_coordinates(&self) -> usize {
        3 + 3 * self.n_color as usize
    }

    /// The ordered inner Hamiltonian `h_QYM^cont` (see the module docs).
    ///
    /// The tree is built directly — never through `Expression::expand()` — and
    /// every product is formed inside `h` before the single `dΓ` lift.
    pub fn hamiltonian(&self) -> InnerExpr {
        let wk2 = self.width_k * self.width_k;
        let wa2 = self.width_a * self.width_a;
        let mut terms = Vec::new();

        // ½ Σ π_{j a}² with π = p / width_a in the scaled coordinate.
        for j in 0..SPATIAL {
            for a in 0..self.n_color {
                let p = InnerExpr::momentum(field_mode(j, a, self.n_color));
                terms.push(scaled(
                    product(vec![p.clone(), p]),
                    0.5 / wa2,
                ));
            }
        }

        // ½ Σ_a |k × A_a|² = ½ Σ_{i,a} (ε_{ijk} k_j A_{k a})².
        let dispersion_prefactor = 0.5 * wk2 * wa2;
        for i in 0..SPATIAL {
            for a in 0..self.n_color {
                let mut parts = Vec::new();
                for j in 0..SPATIAL {
                    for k in 0..SPATIAL {
                        let e = eps3(i, j, k);
                        if e == 0.0 {
                            continue;
                        }
                        let kj = InnerExpr::coordinate(k_mode(j));
                        let ak = InnerExpr::coordinate(field_mode(k, a, self.n_color));
                        parts.push(scaled(product(vec![kj, ak]), e));
                    }
                }
                let b_i_a = sum(parts);
                terms.push(scaled(product(vec![b_i_a.clone(), b_i_a]), dispersion_prefactor));
            }
        }

        // quartic (g²/8) Σ_{i,a} (ε_{ijk} f_{abc} A_{j b} A_{k c})².
        if self.g != 0.0 {
            let prefactor = self.g * self.g * wa2 * wa2 / 8.0;
            for i in 0..SPATIAL {
                for a in 0..self.n_color {
                    let b = unit_parts_to_expr(i, a, self.n_color);
                    terms.push(scaled(product(vec![b.clone(), b]), prefactor));
                }
            }
        }

        sum(terms)
    }

    /// The one-particle inner basis label of a coordinate occupation vector.
    pub fn inner_basis(&self, occupations: &[u32]) -> Result<JointInnerBasis, ActionError> {
        assert_eq!(
            occupations.len(),
            self.num_coordinates(),
            "occupation vector must cover all coordinates"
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

    /// The parity-even SU(2) window: every coordinate even, total degree ≤ `max_degree`.
    pub fn window_labels(max_degree: u32) -> BTreeSet<JointOuterBasis> {
        Self::window_labels_of_parity(max_degree, 0)
    }

    /// SU(2) window with one occupation-parity bit per coordinate.
    ///
    /// Bit `m` (0..12) selects the occupation parity of coordinate `m`.
    /// Coordinates are `k_0,k_1,k_2` then `A_{0,0},A_{0,1},A_{0,2},A_{1,0},…`.
    pub fn window_labels_of_parity(max_degree: u32, parity_mask: u32) -> BTreeSet<JointOuterBasis> {
        Self::window_labels_for(max_degree, SU2_COLORS, parity_mask)
    }

    /// Window for an arbitrary colour count and parity bitmask.
    pub fn window_labels_for(
        max_degree: u32,
        n_color: u32,
        parity_mask: u32,
    ) -> BTreeSet<JointOuterBasis> {
        let coordinates = 3 + 3 * n_color as usize;
        assert!(
            coordinates <= 32,
            "parity bitmask supports at most 32 coordinates"
        );
        let parities: Vec<u32> = (0..coordinates)
            .map(|mode| (parity_mask >> mode) & 1)
            .collect();
        let mut labels = BTreeSet::new();
        let mut occupations = vec![0u32; coordinates];
        fn recurse(
            cursor: usize,
            remaining: u32,
            parities: &[u32],
            occupations: &mut [u32],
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
                recurse(
                    cursor + 1,
                    remaining - n,
                    parities,
                    occupations,
                    labels,
                );
                n += 2;
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, &parities, &mut occupations, &mut labels);
        labels
    }

    /// The per-coordinate parity bitmask of a one-particle outer label.
    pub fn coordinate_parity(&self, label: &JointOuterBasis) -> Option<u32> {
        let mut occupation = vec![0u32; self.num_coordinates()];
        let occupied = label.inner_occupations();
        let (inner, _) = occupied.first()?;
        for (mode, n) in inner.bosons() {
            if (*mode as usize) >= occupation.len() {
                return None;
            }
            occupation[*mode as usize] = *n;
        }
        Some(
            occupation
                .iter()
                .enumerate()
                .map(|(mode, &n)| (n & 1) << mode)
                .sum(),
        )
    }
}

fn su2_f(a: u32, b: u32, c: u32, n_color: u32) -> f64 {
    if n_color == 3 {
        eps3(a, b, c)
    } else {
        // The benchmark is SU(2); other colour counts use the same epsilon
        // structure only where indices lie inside the SU(2) block.
        if a < 3 && b < 3 && c < 3 {
            eps3(a, b, c)
        } else {
            0.0
        }
    }
}

fn unit_parts_to_expr(i: u32, a: u32, n_color: u32) -> InnerExpr {
    let mut terms = Vec::new();
    for j in 0..SPATIAL {
        for k in 0..SPATIAL {
            let spatial_eps = eps3(i, j, k);
            if spatial_eps == 0.0 {
                continue;
            }
            for b in 0..n_color {
                for c in 0..n_color {
                    let color_eps = su2_f(a, b, c, n_color);
                    let e = spatial_eps * color_eps;
                    if e == 0.0 {
                        continue;
                    }
                    let ajb = InnerExpr::coordinate(field_mode(j, b, n_color));
                    let akc = InnerExpr::coordinate(field_mode(k, c, n_color));
                    terms.push(scaled(product(vec![ajb, akc]), e));
                }
            }
        }
    }
    sum(terms)
}

/// Even magnetic potential on the diagonal SU(2) amplitude
/// `A = diag(a, b, c)` at continuous momentum `k`:
///
/// ```text
///   ½ [a²(k₁²+k₂²) + b²(k₀²+k₂²) + c²(k₀²+k₁²)]
///     + (g²/2)(a²b² + a²c² + b²c²).
/// ```
///
/// This is the closed form certified in `docs/qym_magnetic_packet.cdb`
/// (`qym-fibre-diagonal-valley-completion`).
pub fn su2_diagonal_valley_potential(g: f64, k: [f64; 3], diagonal: [f64; 3]) -> f64 {
    let [a, b, c] = diagonal;
    let [k0, k1, k2] = k;
    let dispersion = 0.5
        * (a * a * (k1 * k1 + k2 * k2)
            + b * b * (k0 * k0 + k2 * k2)
            + c * c * (k0 * k0 + k1 * k1));
    let quartic = 0.5 * g * g * (a * a * b * b + a * a * c * c + b * b * c * c);
    dispersion + quartic
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_inner::{ActionLimits, InnerVector};

    #[test]
    fn parity_even_window_and_global_parity_conservation() {
        assert_eq!(YangMillsMomCont::unit().num_coordinates(), 12);
        let window = YangMillsMomCont::window_labels(2);
        assert_eq!(window.len(), 13, "1 + 12 single-even-excitation labels");
        let global_parity = |label: &JointOuterBasis| {
            let bits = YangMillsMomCont::unit()
                .coordinate_parity(label)
                .expect("one-particle label");
            let k_parity = (bits & 0b111).count_ones() & 1;
            let a_parity = (bits >> 3).count_ones() & 1;
            (k_parity, a_parity)
        };
        let h = YangMillsMomCont::unit().hamiltonian();
        for label in &window {
            let parity = YangMillsMomCont::unit()
                .coordinate_parity(label)
                .expect("one-particle label");
            assert_eq!(parity, 0, "all coordinates even");
            let image = h
                .d_gamma(
                    &NestedVector::from([(label.clone(), Complex64::new(1.0, 0.0))]),
                    ActionLimits::default(),
                )
                .expect("finite action");
            for target in image.keys() {
                assert_eq!(
                    global_parity(target),
                    global_parity(label),
                    "action preserves total k-parity and total A-parity"
                );
            }
        }
        // A per-coordinate odd parity bit selects odd occupations in that coordinate.
        let odd_k0 = YangMillsMomCont::window_labels_of_parity(2, 1);
        assert_eq!(odd_k0.len(), 1, "only k_0 = 1 fits the degree-two window");
        for label in &odd_k0 {
            let parity = YangMillsMomCont::unit()
                .coordinate_parity(label)
                .expect("one-particle label");
            assert_eq!(parity & 1, 1);
            assert_eq!(parity & !1, 0);
        }
    }

    #[test]
    fn hamiltonian_is_even_real_and_valley_completes() {
        let model = YangMillsMomCont::unit();
        let window = YangMillsMomCont::window_labels(2);
        let labels: Vec<_> = window.iter().cloned().collect();
        let h = model.hamiltonian();
        let limits = ActionLimits::default();
        let mut matrix = vec![vec![Complex64::new(0.0, 0.0); labels.len()]; labels.len()];
        for (j, label) in labels.iter().enumerate() {
            let image = h
                .d_gamma(
                    &NestedVector::from([(label.clone(), Complex64::new(1.0, 0.0))]),
                    limits,
                )
                .expect("finite action");
            for (i, target) in labels.iter().enumerate() {
                matrix[i][j] = image.get(target).copied().unwrap_or_default();
            }
        }
        for i in 0..labels.len() {
            for j in 0..labels.len() {
                let z = matrix[i][j];
                assert!(z.im.abs() < 1e-12, "fibre must be real, got {z}");
                assert!(
                    (z.re - matrix[j][i].re).abs() < 1e-10,
                    "fibre must be Hermitian"
                );
            }
        }
        // Vacuum expectation is the kinetic zero-point plus any constant-free
        // quadratic terms; the quartic has no vacuum-to-vacuum diagonal here.
        let vacuum = model.one_particle_basis(&vec![0; 12]);
        let mut seed = InnerVector::new();
        let _ = &mut seed;
        let image = h
            .d_gamma(
                &NestedVector::from([(vacuum, Complex64::new(1.0, 0.0))]),
                limits,
            )
            .expect("finite action");
        assert!(!image.is_empty());

        // Closed diagonal valley completion: g = 0 is pure dispersion, and the
        // nonabelian quartic adds a positive b²c²-type wall for g > 0.
        let k = [1.0, 0.5, -0.25];
        let diag = [0.7, 0.3, -0.2];
        let free = su2_diagonal_valley_potential(0.0, k, diag);
        let interacting = su2_diagonal_valley_potential(2.0, k, diag);
        let wall = 0.5 * 4.0
            * (diag[0] * diag[0] * diag[1] * diag[1]
                + diag[0] * diag[0] * diag[2] * diag[2]
                + diag[1] * diag[1] * diag[2] * diag[2]);
        assert!(wall > 0.0);
        assert!((interacting - free - wall).abs() < 1e-14);
        // The Cartan ray b = c = 0 with k along the 0-axis stays flat.
        assert_eq!(su2_diagonal_valley_potential(2.0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.0);
    }

    #[test]
    fn free_maxwell_limit_is_continuous_in_g() {
        let h0_window = YangMillsMomCont::window_labels(2);
        let free = YangMillsMomCont::free_maxwell().hamiltonian();
        let small = YangMillsMomCont::with_coupling(0.01).hamiltonian();
        let strong = YangMillsMomCont::with_coupling(1.0).hamiltonian();
        let limits = ActionLimits::default();
        let label = YangMillsMomCont::unit().one_particle_basis(&vec![0; 12]);
        let image = |h: &InnerExpr| {
            h.d_gamma(
                &NestedVector::from([(label.clone(), Complex64::new(1.0, 0.0))]),
                limits,
            )
            .expect("finite action")
        };
        let free_img = image(&free);
        let small_img = image(&small);
        let strong_img = image(&strong);
        assert!(!h0_window.is_empty());
        let diff_small: f64 = small_img
            .iter()
            .map(|(k, v)| {
                let base = free_img.get(k).copied().unwrap_or_default();
                (*v - base).norm_sqr()
            })
            .sum::<f64>()
            .sqrt();
        let diff_strong: f64 = strong_img
            .iter()
            .map(|(k, v)| {
                let base = free_img.get(k).copied().unwrap_or_default();
                (*v - base).norm_sqr()
            })
            .sum::<f64>()
            .sqrt();
        assert!(diff_small > 0.0);
        assert!(
            (diff_small / diff_strong - 1e-4).abs() < 1e-7,
            "quartic difference must scale as g²"
        );
    }
}
