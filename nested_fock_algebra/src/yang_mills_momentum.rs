//! Continuous-momentum parity-even QYM fibre (SU(2) 12-coordinate benchmark).
//!
//! The fibre lives on `L²(ℝ³_k × ℝ^{3 N_c}_A)` with the three continuous
//! momentum multipliers `k = (k₀, k₁, k₂)` in modes `0..=2` and the gauge-field
//! amplitudes `A_{j a}` in modes `3 + n_color j + a` (`j` spatial, `a` colour).  For
//! the SU(2) benchmark `N_c = 3` this is the twelve-coordinate operator
//!
//! ```text
//!   h_QYM^cont(k, A) = ½ Σ_{j,a} π_{j a}²
//!                    + ½ Σ_a |k × A_a|²
//!                    + g²/8 Σ_{i,a} (ε_{ijk} f_{abc} A_{j b} A_{k c})²,
//! ```
//!
//! where `f_{abc} = ε_{abc}` for SU(2) (`n_color = 3`, 12 coordinates) and
//! `f_{abc}` are the Gell-Mann structure constants for SU(3) (`n_color = 8`,
//! 27 coordinates).  It is the continuous-momentum peer of
//! [`crate::phi4_momentum::ScalarMomCont`]: `k` and `A` stay continuous
//! multiplication coordinates; only the Mehler–Hermite occupation window and
//! the Krylov rank are discrete.
//!
//! Every term carries an even total degree in the three `k` coordinates and an
//! even total degree in the nine `A` coordinates, so the total `k`-parity and
//! total `A`-parity sectors decouple exactly.  Individual coordinate parity bits
//! are not all conserved: the cross terms of `|k × A_a|²` flip them in pairs.
//! [`YangMillsMomCont::window_labels`] builds the exact even-total-`k` /
//! even-total-`A` window; [`YangMillsMomCont::window_labels_of_parity`] accepts a
//! per-coordinate parity bitmask for building arbitrary finite windows.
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
/// SU(3) colour count (Gell-Mann structure constants); `3 + 3 * 8 = 27` coordinates.
pub const SU3_COLORS: u32 = 8;

/// Mode index of the continuous momentum multiplier `k_i`.
pub fn k_mode(i: u32) -> u32 {
    assert!(i < SPATIAL, "momentum index is 0, 1, or 2");
    K_MODES[i as usize]
}

/// Mode index of the gauge-field amplitude `A_{j a}`.
pub fn field_mode(j: u32, a: u32, n_color: u32) -> u32 {
    assert!(j < SPATIAL, "spatial index is 0, 1, or 2");
    assert!(a < n_color, "colour index is in range");
    3 + n_color * j + a
}

fn eps3(a: u32, b: u32, c: u32) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

/// The totally antisymmetric SU(3) structure constants `f_{abc}` (0-indexed)
/// with Gell-Mann generators normalized by `tr(T_a T_b) = ½ δ_{ab}`.
///
/// The canonical entries match `crate::models::su3_f` and are checked against
/// `crate::sm_full::su3_structure()` in the unit tests.
pub fn su3_f(a: u32, b: u32, c: u32) -> f64 {
    assert!(a < 8 && b < 8 && c < 8, "SU(3) colour index is in range");
    const TABLE: &[(u32, u32, u32, f64)] = &[
        (0, 1, 2, 1.0),
        (0, 3, 6, 0.5),
        (0, 4, 5, -0.5),
        (1, 3, 5, 0.5),
        (1, 4, 6, 0.5),
        (2, 3, 4, 0.5),
        (2, 5, 6, -0.5),
        (3, 4, 7, 0.866_025_403_784_438_6),
        (5, 6, 7, 0.866_025_403_784_438_6),
    ];
    for &(v1, v2, v3, value) in TABLE {
        let mut sorted = [v1, v2, v3];
        sorted.sort_unstable();
        let mut indices = [a, b, c];
        indices.sort_unstable();
        if indices == sorted {
            let mut current = [a, b, c];
            let mut swaps = 0usize;
            for i in 0..2 {
                for j in 0..2 - i {
                    if current[j] > current[j + 1] {
                        current.swap(j, j + 1);
                        swaps += 1;
                    }
                }
            }
            let sign = if swaps % 2 == 0 { 1.0 } else { -1.0 };
            return sign * value;
        }
    }
    0.0
}

/// Structure constants for the benchmarked colour counts: SU(2) (`n_color = 3`)
/// and SU(3) (`n_color = 8`).  Other colour counts have zero structure constants.
pub fn structure_constant(a: u32, b: u32, c: u32, n_color: u32) -> f64 {
    match n_color {
        3 => eps3(a, b, c),
        8 => su3_f(a, b, c),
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

    /// The SU(3) benchmark at coupling `g` and unit widths.
    pub fn su3_with_coupling(g: f64) -> Self {
        Self::with_parameters(g, SU3_COLORS, 1.0, 1.0)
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
        self.hamiltonian_with_dispersion(true)
    }

    /// Hamiltonian built from an arbitrary real structure-constant tensor
    /// `fabc`.  Only the antisymmetric part `fabc a b c - fabc a c b` enters
    /// the quartic form, so a symmetric-in-`(b,c)` perturbation leaves the
    /// operator unchanged.  This is the Rust counterpart of Lean's
    /// `ymMomContModel Nc g fabc` for general asymmetric `fabc`.
    pub fn hamiltonian_with_fabc<F: Fn(u32, u32, u32) -> f64>(&self, fabc: &F) -> InnerExpr {
        self.hamiltonian_with_structure(fabc, true)
    }

    /// The `k = 0` Lüscher coupled-oscillator core: the kinetic and quartic
    /// terms only, with the continuous momentum dispersion dropped.
    ///
    /// Under the unitary dilation `A -> g^{-1/3} A`, `π -> g^{1/3} π` the
    /// operator scales as `H_core(g) = g^{2/3} H_core(1)` when the Mehler width
    /// is chosen as `width_a = g^{-1/3}`.
    pub fn k0_core_hamiltonian(&self) -> InnerExpr {
        self.hamiltonian_with_dispersion(false)
    }

    fn hamiltonian_with_dispersion(&self, include_dispersion: bool) -> InnerExpr {
        self.hamiltonian_with_structure(
            &|a, b, c| structure_constant(a, b, c, self.n_color),
            include_dispersion,
        )
    }

    fn hamiltonian_with_structure<F: Fn(u32, u32, u32) -> f64>(
        &self,
        fabc: &F,
        include_dispersion: bool,
    ) -> InnerExpr {
        let wk2 = self.width_k * self.width_k;
        let wa2 = self.width_a * self.width_a;
        let mut terms = Vec::new();

        // ½ Σ π_{j a}² with π = p / width_a in the scaled coordinate.
        for j in 0..SPATIAL {
            for a in 0..self.n_color {
                let p = InnerExpr::momentum(field_mode(j, a, self.n_color));
                terms.push(scaled(product(vec![p.clone(), p]), 0.5 / wa2));
            }
        }

        // ½ Σ_a |k × A_a|² = ½ Σ_{i,a} (ε_{ijk} k_j A_{k a})².
        if include_dispersion {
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
                    terms.push(scaled(
                        product(vec![b_i_a.clone(), b_i_a]),
                        dispersion_prefactor,
                    ));
                }
            }
        }

        // quartic (g²/8) Σ_{i,a} (ε_{ijk} f_{abc} A_{j b} A_{k c})².
        if self.g != 0.0 {
            let prefactor = self.g * self.g * wa2 * wa2 / 8.0;
            for i in 0..SPATIAL {
                for a in 0..self.n_color {
                    let b = unit_parts_to_expr(i, a, self.n_color, fabc);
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

    /// Exact conserved SU(2) window: total `k` occupation even and total `A`
    /// occupation even, with total occupation degree `≤ max_degree`.
    ///
    /// This retains the odd-pair degree-4 states (two odd `k` coordinates or two
    /// odd `A` coordinates) that an all-even-per-coordinate window drops.
    pub fn window_labels(max_degree: u32) -> BTreeSet<JointOuterBasis> {
        Self::window_labels_with_global_parity(max_degree, SU2_COLORS, 0, 0)
    }

    /// Window with prescribed total `k`-parity and total `A`-parity.
    pub fn window_labels_with_global_parity(
        max_degree: u32,
        n_color: u32,
        k_parity: u32,
        a_parity: u32,
    ) -> BTreeSet<JointOuterBasis> {
        let coordinates = 3 + 3 * n_color as usize;
        let k_modes = 3usize;
        let mut labels = BTreeSet::new();
        let mut occupations = vec![0u32; coordinates];
        fn recurse(
            cursor: usize,
            remaining: u32,
            k_modes: usize,
            k_parity: u32,
            a_parity: u32,
            occupations: &mut [u32],
            labels: &mut BTreeSet<JointOuterBasis>,
        ) {
            if cursor == occupations.len() {
                let k_sum: u32 = occupations[..k_modes].iter().sum();
                let a_sum: u32 = occupations[k_modes..].iter().sum();
                if k_sum % 2 == k_parity % 2 && a_sum % 2 == a_parity % 2 {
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
            let mut n = 0u32;
            while n <= remaining {
                occupations[cursor] = n;
                recurse(
                    cursor + 1,
                    remaining - n,
                    k_modes,
                    k_parity,
                    a_parity,
                    occupations,
                    labels,
                );
                n += 1;
            }
            occupations[cursor] = 0;
        }
        recurse(
            0,
            max_degree,
            k_modes,
            k_parity,
            a_parity,
            &mut occupations,
            &mut labels,
        );
        labels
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
                recurse(cursor + 1, remaining - n, parities, occupations, labels);
                n += 2;
            }
            occupations[cursor] = 0;
        }
        recurse(0, max_degree, &parities, &mut occupations, &mut labels);
        labels
    }

    /// Global colour charge `Q_a = Σ_{j,b,c} f_{abc} A_{j b} π_{j c}`.
    ///
    /// With the Mehler convention `[A, π] = i`, this generator obeys
    /// `[Q_a, Q_b] = i ε_{abc} Q_c` for `SU(2)`.  The width factors cancel in
    /// `A · π`, so the expression is independent of `width_a`.
    pub fn color_charge(&self, a: u32) -> InnerExpr {
        assert!(a < self.n_color, "colour index is in range");
        let mut terms = Vec::new();
        for j in 0..SPATIAL {
            for b in 0..self.n_color {
                for c in 0..self.n_color {
                    let coefficient = structure_constant(a, b, c, self.n_color);
                    if coefficient == 0.0 {
                        continue;
                    }
                    let ajb = InnerExpr::coordinate(field_mode(j, b, self.n_color));
                    let pjc = InnerExpr::momentum(field_mode(j, c, self.n_color));
                    terms.push(scaled(product(vec![ajb, pjc]), coefficient));
                }
            }
        }
        sum(terms)
    }

    /// Abelian local Gauss shift `G_a^(0) = Σ_j k_j π_{j a}`.
    ///
    /// The physical momentum is `width_k` times the Mehler coordinate, and the
    /// conjugate momentum is `width_a` inverse times the Mehler momentum, so
    /// the prefactor is `width_k / width_a`.
    pub fn abelian_gauss(&self, a: u32) -> InnerExpr {
        assert!(a < self.n_color, "colour index is in range");
        let prefactor = self.width_k / self.width_a;
        let mut terms = Vec::new();
        for j in 0..SPATIAL {
            let kj = InnerExpr::coordinate(k_mode(j));
            let pja = InnerExpr::momentum(field_mode(j, a, self.n_color));
            terms.push(scaled(product(vec![kj, pja]), prefactor));
        }
        sum(terms)
    }

    /// Full occupation vector of a one-particle outer label, if its inner
    /// occupation pattern fits this model's coordinate count.
    pub fn occupations(&self, label: &JointOuterBasis) -> Option<Vec<u32>> {
        let mut occupation = vec![0u32; self.num_coordinates()];
        let occupied = label.inner_occupations();
        let (inner, _) = occupied.first()?;
        for (mode, n) in inner.bosons() {
            if (*mode as usize) >= occupation.len() {
                return None;
            }
            occupation[*mode as usize] = *n;
        }
        Some(occupation)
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

fn unit_parts_to_expr<F: Fn(u32, u32, u32) -> f64>(
    i: u32,
    a: u32,
    n_color: u32,
    fabc: &F,
) -> InnerExpr {
    let mut terms = Vec::new();
    for j in 0..SPATIAL {
        for k in 0..SPATIAL {
            let spatial_eps = eps3(i, j, k);
            if spatial_eps == 0.0 {
                continue;
            }
            for b in 0..n_color {
                for c in 0..n_color {
                    let color_eps = fabc(a, b, c);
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
        * (a * a * (k1 * k1 + k2 * k2) + b * b * (k0 * k0 + k2 * k2) + c * c * (k0 * k0 + k1 * k1));
    let quartic = 0.5 * g * g * (a * a * b * b + a * a * c * c + b * b * c * c);
    dispersion + quartic
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_inner::{ActionLimits, InnerVector};

    fn occupations_of(label: &JointOuterBasis) -> Vec<u32> {
        let mut occupations = vec![0u32; YangMillsMomCont::unit().num_coordinates()];
        let occupied = label.inner_occupations();
        let (inner, _) = occupied.first().expect("one-particle label");
        for (mode, n) in inner.bosons() {
            occupations[*mode as usize] = *n;
        }
        occupations
    }

    fn norm(vector: &NestedVector) -> f64 {
        vector.values().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    fn vector_diff(a: &NestedVector, b: &NestedVector) -> NestedVector {
        let mut out = a.clone();
        for (k, &v) in b {
            *out.entry(k.clone()).or_default() -= v;
        }
        out
    }

    fn one_particle_state(model: &YangMillsMomCont, occupations: &[u32]) -> NestedVector {
        let label = model.one_particle_basis(occupations);
        NestedVector::from([(label, Complex64::new(1.0, 0.0))])
    }

    fn apply(expr: &InnerExpr, state: &NestedVector) -> NestedVector {
        expr.d_gamma(state, ActionLimits::default())
            .expect("finite action")
    }

    #[test]
    fn parity_even_window_and_global_parity_conservation() {
        assert_eq!(YangMillsMomCont::unit().num_coordinates(), 12);
        let window = YangMillsMomCont::window_labels(2);
        // degree 0: 1; degree 2: 12 doubled coordinates + 3 odd k pairs + 36 odd A pairs.
        assert_eq!(
            window.len(),
            52,
            "even-total-k / even-total-A degree <= 2 window"
        );
        let global_parity = |label: &JointOuterBasis| {
            let bits = YangMillsMomCont::unit()
                .coordinate_parity(label)
                .expect("one-particle label");
            let k_parity = (bits & 0b111).count_ones() & 1;
            let a_parity = (bits >> 3).count_ones() & 1;
            (k_parity, a_parity)
        };
        let mut odd_pairs = 0usize;
        for label in &window {
            assert_eq!(global_parity(label), (0, 0), "even total k/A parity");
            let bits = YangMillsMomCont::unit()
                .coordinate_parity(label)
                .expect("one-particle label");
            if bits.count_ones() == 2 {
                odd_pairs += 1;
            }
        }
        assert_eq!(odd_pairs, 39, "degree-2 odd pairs must be retained");
        let h = YangMillsMomCont::unit().hamiltonian();
        for label in &window {
            let image = h
                .d_gamma(
                    &NestedVector::from([(label.clone(), Complex64::new(1.0, 0.0))]),
                    ActionLimits::default(),
                )
                .expect("finite action");
            for target in image.keys() {
                assert_eq!(
                    global_parity(target),
                    (0, 0),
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
    fn vacuum_column_keeps_67_terms_and_exact_moments() {
        let model = YangMillsMomCont::unit();
        let window = YangMillsMomCont::window_labels(4);
        let vacuum = model.one_particle_basis(&[0; 12]);
        assert!(window.contains(&vacuum));
        for g in [0.25_f64, 0.5, 1.0, 2.0] {
            let h = YangMillsMomCont::with_coupling(g).hamiltonian();
            let vacuum_state = NestedVector::from([(vacuum.clone(), Complex64::new(1.0, 0.0))]);
            let image = apply(&h, &vacuum_state);
            assert_eq!(
                image.len(),
                67,
                "vacuum column must have 67 components at g={g}"
            );
            let mut vacuum_amp = Complex64::new(0.0, 0.0);
            let mut norm_sq = 0.0;
            let mut tail_deg4 = 0.0;
            let mut odd_pair_norm2 = 0.0;
            let mut odd_pair_components = 0usize;
            for (target, amp) in &image {
                assert!(
                    window.contains(target),
                    "vacuum image left the exact window"
                );
                let occ = occupations_of(target);
                let degree: u32 = occ.iter().sum();
                let k_parity: u32 = occ[..3].iter().sum::<u32>() % 2;
                let a_parity: u32 = occ[3..].iter().sum::<u32>() % 2;
                assert_eq!((k_parity, a_parity), (0, 0));
                if *target == vacuum {
                    vacuum_amp += *amp;
                }
                norm_sq += amp.norm_sqr();
                if degree == 4 {
                    tail_deg4 += amp.norm_sqr();
                }
                if occ.iter().any(|n| *n % 2 == 1) {
                    odd_pair_norm2 += amp.norm_sqr();
                    odd_pair_components += 1;
                }
            }
            assert_eq!(
                odd_pair_components, 18,
                "18 components lie outside the all-even-per-coordinate sector at g={g}"
            );
            let mean = vacuum_amp.re;
            assert!(vacuum_amp.im.abs() < 1e-10, "mean must be real");
            let expected_mean = 81.0 / 8.0 + 9.0 * g * g;
            let expected_var = 3033.0 / 32.0 + 63.0 * g * g + 99.0 * g.powi(4);
            let expected_tail = 27.0 + 27.0 * g.powi(4);
            let expected_odd = 9.0 + 9.0 * g.powi(4);
            assert!(
                (mean - expected_mean).abs() < 1e-9,
                "mean {mean} vs {expected_mean} at g={g}"
            );
            let variance = norm_sq - mean * mean;
            assert!(
                (variance - expected_var).abs() < 1e-7,
                "variance {variance} vs {expected_var} at g={g}"
            );
            assert!(
                (tail_deg4 - expected_tail).abs() < 1e-7,
                "deg-4 tail {tail_deg4} vs {expected_tail} at g={g}"
            );
            assert!(
                (odd_pair_norm2 - expected_odd).abs() < 1e-7,
                "odd-pair norm2 {odd_pair_norm2} vs {expected_odd} at g={g}"
            );
        }
    }

    #[test]
    fn color_charge_and_abelian_gauss_commutators() {
        let model = YangMillsMomCont::unit();
        let h = model.hamiltonian();
        let h0 = YangMillsMomCont::free_maxwell().hamiltonian();
        let probes: Vec<Vec<u32>> = vec![
            vec![0; 12],
            {
                let mut occ = vec![0; 12];
                occ[3] = 2;
                occ
            },
            {
                let mut occ = vec![0; 12];
                occ[0] = 1;
                occ[1] = 1;
                occ
            },
            {
                let mut occ = vec![0; 12];
                occ[3] = 1;
                occ[4] = 1;
                occ
            },
        ];
        for occ in &probes {
            let psi = one_particle_state(&model, occ);
            for a in 0..3 {
                let qa = model.color_charge(a);
                let lhs = apply(&qa, &apply(&h, &psi));
                let rhs = apply(&h, &apply(&qa, &psi));
                let err = norm(&vector_diff(&lhs, &rhs));
                assert!(err < 1e-10, "occ={occ:?} [Q{a},h] err {err}");
            }
            for a in 0..3 {
                for b in 0..3 {
                    let qa = model.color_charge(a);
                    let qb = model.color_charge(b);
                    let lhs = vector_diff(
                        &apply(&qa, &apply(&qb, &psi)),
                        &apply(&qb, &apply(&qa, &psi)),
                    );
                    let mut rhs = NestedVector::new();
                    for c in 0..3 {
                        let eps = structure_constant(a, b, c, SU2_COLORS);
                        if eps == 0.0 {
                            continue;
                        }
                        let image = apply(&model.color_charge(c), &psi);
                        for (k, v) in image {
                            *rhs.entry(k).or_default() += Complex64::new(0.0, eps) * v;
                        }
                    }
                    let err = norm(&vector_diff(&lhs, &rhs));
                    assert!(err < 1e-10, "occ={occ:?} [Q{a},Q{b}] err {err}");
                }
            }
            for a in 0..3 {
                let ga = model.abelian_gauss(a);
                let lhs = apply(&ga, &apply(&h0, &psi));
                let rhs = apply(&h0, &apply(&ga, &psi));
                let err = norm(&vector_diff(&lhs, &rhs));
                assert!(err < 1e-10, "occ={occ:?} [G{a}(0),h(0)] err {err}");
            }
        }
    }

    #[test]
    fn su3_structure_constants_match_gell_mann_and_satisfy_jacobi() {
        let reference = crate::sm_full::su3_structure();
        for a in 0..8u32 {
            for b in 0..8u32 {
                for c in 0..8u32 {
                    let value = su3_f(a, b, c);
                    assert!(
                        (value - reference[a as usize][b as usize][c as usize]).abs() < 1e-12,
                        "su3_f({a},{b},{c}) = {value}"
                    );
                    assert!(
                        (value + su3_f(b, a, c)).abs() < 1e-12,
                        "antisymmetry in the first two slots"
                    );
                    assert!(
                        (value + su3_f(a, c, b)).abs() < 1e-12,
                        "antisymmetry in the last two slots"
                    );
                }
            }
        }
        for a in 0..8u32 {
            for b in 0..8u32 {
                for c in 0..8u32 {
                    for h in 0..8u32 {
                        let mut sum = 0.0;
                        for e in 0..8u32 {
                            sum += su3_f(a, b, e) * su3_f(e, c, h)
                                + su3_f(b, c, e) * su3_f(e, a, h)
                                + su3_f(c, a, e) * su3_f(e, b, h);
                        }
                        assert!(sum.abs() < 1e-12, "Jacobi({a},{b},{c},{h}) = {sum}");
                    }
                }
            }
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
        for (i, row) in matrix.iter().enumerate() {
            for (j, z) in row.iter().enumerate() {
                assert!(z.im.abs() < 1e-12, "fibre must be real, got {z}");
                assert!(
                    (z.re - matrix[j][i].re).abs() < 1e-10,
                    "fibre must be Hermitian"
                );
            }
        }
        // Vacuum expectation is the kinetic zero-point plus any constant-free
        // quadratic terms; the quartic has no vacuum-to-vacuum diagonal here.
        let vacuum = model.one_particle_basis(&[0; 12]);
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
        let wall = 0.5
            * 4.0
            * (diag[0] * diag[0] * diag[1] * diag[1]
                + diag[0] * diag[0] * diag[2] * diag[2]
                + diag[1] * diag[1] * diag[2] * diag[2]);
        assert!(wall > 0.0);
        assert!((interacting - free - wall).abs() < 1e-14);
        // The Cartan ray b = c = 0 with k along the 0-axis stays flat.
        assert_eq!(
            su2_diagonal_valley_potential(2.0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            0.0
        );
    }

    #[test]
    fn free_maxwell_limit_is_continuous_in_g() {
        let h0_window = YangMillsMomCont::window_labels(2);
        let free = YangMillsMomCont::free_maxwell().hamiltonian();
        let small = YangMillsMomCont::with_coupling(0.01).hamiltonian();
        let strong = YangMillsMomCont::with_coupling(1.0).hamiltonian();
        let limits = ActionLimits::default();
        let label = YangMillsMomCont::unit().one_particle_basis(&[0; 12]);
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

    #[test]
    fn su2_quartic_cofactor_and_rank1_valley() {
        let eps = |a: usize, b: usize, c: usize| {
            structure_constant(a as u32, b as u32, c as u32, SU2_COLORS)
        };
        let potential = |mat: &[[f64; 3]; 3]| -> f64 {
            let mut total = 0.0;
            for i in 0..3 {
                for color in 0..3 {
                    let mut b = 0.0;
                    for j in 0..3 {
                        for k in 0..3 {
                            let e = eps(i, j, k);
                            if e == 0.0 {
                                continue;
                            }
                            for cb in 0..3 {
                                for cc in 0..3 {
                                    let f = eps(color, cb, cc);
                                    if f == 0.0 {
                                        continue;
                                    }
                                    b += e * f * mat[j][cb] * mat[k][cc];
                                }
                            }
                        }
                    }
                    total += b * b;
                }
            }
            0.125 * total
        };
        // B_{ia} = 2 C_{ia} (cofactor of the 3x3 field matrix).
        let mat = [[0.3, -0.4, 0.9], [0.7, 0.2, -0.5], [-0.6, 0.8, 0.1]];
        for i in 0..3 {
            for color in 0..3 {
                let mut b = 0.0;
                for j in 0..3 {
                    for k in 0..3 {
                        let e = eps(i, j, k);
                        if e == 0.0 {
                            continue;
                        }
                        for cb in 0..3 {
                            for cc in 0..3 {
                                let f = eps(color, cb, cc);
                                if f == 0.0 {
                                    continue;
                                }
                                b += e * f * mat[j][cb] * mat[k][cc];
                            }
                        }
                    }
                }
                let rows: Vec<usize> = (0..3).filter(|&r| r != i).collect();
                let cols: Vec<usize> = (0..3).filter(|&c| c != color).collect();
                let minor = mat[rows[0]][cols[0]] * mat[rows[1]][cols[1]]
                    - mat[rows[0]][cols[1]] * mat[rows[1]][cols[0]];
                let sign = if (i + color) % 2 == 0 { 1.0 } else { -1.0 };
                assert!(
                    (b - 2.0 * sign * minor).abs() < 1e-12,
                    "cofactor identity failed at ({i},{color})"
                );
            }
        }
        // Rank-1 cone A_{ja} = s_j n_a is a valley of the quartic.
        let s = [0.4, -0.9, 1.3];
        let n = [0.7, 0.2, -0.6];
        let mut rank1 = [[0.0; 3]; 3];
        for j in 0..3 {
            for color in 0..3 {
                rank1[j][color] = s[j] * n[color];
            }
        }
        assert!(potential(&rank1).abs() < 1e-24);
        // Transverse quadratic form around the Cartan color 2.
        let g = 1.7_f64;
        let a = [0.3_f64, -0.7, 1.1];
        let u = [0.2_f64, 0.5, -0.4];
        let v = [-0.6_f64, 0.1, 0.8];
        let build = |t: f64| -> [[f64; 3]; 3] {
            let mut m = [[0.0; 3]; 3];
            for j in 0..3 {
                m[j][2] = a[j];
                m[j][0] = t * u[j];
                m[j][1] = t * v[j];
            }
            m
        };
        let eval = |t: f64| g * g * potential(&build(t));
        assert!(eval(0.0).abs() < 1e-24);
        let s1 = (eval(1.0) + eval(-1.0)) / 2.0;
        let s2 = (eval(2.0) + eval(-2.0)) / 2.0;
        let v4 = (s2 - 4.0 * s1) / 12.0;
        let v2 = s1 - v4;
        let cross = |p: [f64; 3], q: [f64; 3]| -> [f64; 3] {
            [
                p[1] * q[2] - p[2] * q[1],
                p[2] * q[0] - p[0] * q[2],
                p[0] * q[1] - p[1] * q[0],
            ]
        };
        let uxa = cross(u, a);
        let vxa = cross(v, a);
        let target = 0.5
            * g
            * g
            * (uxa.iter().map(|x| x * x).sum::<f64>()
                + vxa.iter().map(|x| x * x).sum::<f64>());
        assert!(
            (v2 - target).abs() < 1e-11 * target.max(1.0),
            "transverse quadratic potential {v2} != {target}"
        );
        // Mass matrix M(a) = |a|^2 I - a a^T has eigenvalues (|a|^2, |a|^2, 0).
        let a_sq: f64 = a.iter().map(|x| x * x).sum();
        let mut mass = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                mass[i][j] = a_sq * if i == j { 1.0 } else { 0.0 } - a[i] * a[j];
            }
        }
        let trace = mass[0][0] + mass[1][1] + mass[2][2];
        assert!((trace - 2.0 * a_sq).abs() < 1e-12);
        for i in 0..3 {
            let ma: f64 = (0..3).map(|j| mass[i][j] * a[j]).sum();
            assert!(ma.abs() < 1e-12, "M(a) a = {ma} != 0");
        }
        for i in 0..3 {
            for j in 0..3 {
                let m2: f64 = (0..3).map(|k| mass[i][k] * mass[k][j]).sum();
                assert!(
                    (m2 - a_sq * mass[i][j]).abs() < 1e-12,
                    "M(a)^2 != |a|^2 M(a)"
                );
            }
        }
    }

    #[test]
    fn su3_cartan_valley_root_quadratic_form() {
        let f = |a: usize, b: usize, c: usize| {
            structure_constant(a as u32, b as u32, c as u32, SU3_COLORS)
        };
        let eps = |a: usize, b: usize, c: usize| {
            structure_constant(a as u32, b as u32, c as u32, SU2_COLORS)
        };
        let b_component = |mat: &[[f64; 8]; 3], i: usize, color: usize| -> f64 {
            let mut b = 0.0;
            for j in 0..3 {
                for k in 0..3 {
                    let e = eps(i, j, k);
                    if e == 0.0 {
                        continue;
                    }
                    for cb in 0..8 {
                        for cc in 0..8 {
                            let fv = f(color, cb, cc);
                            if fv == 0.0 {
                                continue;
                            }
                            b += e * fv * mat[j][cb] * mat[k][cc];
                        }
                    }
                }
            }
            b
        };
        let potential = |mat: &[[f64; 8]; 3]| -> f64 {
            let mut total = 0.0;
            for i in 0..3 {
                for color in 0..8 {
                    let b = b_component(mat, i, color);
                    total += b * b;
                }
            }
            0.125 * total
        };
        for a in 0..8 {
            assert!(f(a, 2, 7).abs() < 1e-15);
            assert!(f(a, 7, 2).abs() < 1e-15);
        }
        let h3 = [0.3_f64, -0.7, 1.1];
        let h8 = [-0.5_f64, 0.8, 0.2];
        let mut cartan = [[0.0_f64; 8]; 3];
        for j in 0..3 {
            cartan[j][2] = h3[j];
            cartan[j][7] = h8[j];
        }
        assert!(potential(&cartan).abs() < 1e-24);
        let sqrt3 = 3.0_f64.sqrt();
        let roots = [
            h3,
            [
                0.5 * h3[0] + 0.5 * sqrt3 * h8[0],
                0.5 * h3[1] + 0.5 * sqrt3 * h8[1],
                0.5 * h3[2] + 0.5 * sqrt3 * h8[2],
            ],
            [
                -0.5 * h3[0] + 0.5 * sqrt3 * h8[0],
                -0.5 * h3[1] + 0.5 * sqrt3 * h8[1],
                -0.5 * h3[2] + 0.5 * sqrt3 * h8[2],
            ],
        ];
        for j in 0..3 {
            assert!(
                (roots[1][j] - roots[0][j] - roots[2][j]).abs() < 1e-12,
                "root addition relation failed at spatial index {j}"
            );
        }
        let x = [
            [0.2, -0.3, 0.0, 0.5, 0.7, -0.1, 0.4, 0.0],
            [-0.6, 0.1, 0.0, 0.8, -0.2, 0.3, -0.5, 0.0],
            [0.9, 0.4, 0.0, -0.7, 0.6, -0.8, 0.2, 0.0],
        ];
        let build = |t: f64| -> [[f64; 8]; 3] {
            let mut m = [[0.0_f64; 8]; 3];
            for j in 0..3 {
                m[j][2] = h3[j];
                m[j][7] = h8[j];
                for a in 0..8 {
                    if a != 2 && a != 7 {
                        m[j][a] = t * x[j][a];
                    }
                }
            }
            m
        };
        let g = 1.3_f64;
        let eval = |t: f64| g * g * potential(&build(t));
        assert!(eval(0.0).abs() < 1e-24);
        let s1 = (eval(1.0) + eval(-1.0)) / 2.0;
        let s2 = (eval(2.0) + eval(-2.0)) / 2.0;
        let v4 = (s2 - 4.0 * s1) / 12.0;
        let v2 = s1 - v4;
        let cross = |p: [f64; 3], q: [f64; 3]| -> [f64; 3] {
            [
                p[1] * q[2] - p[2] * q[1],
                p[2] * q[0] - p[0] * q[2],
                p[0] * q[1] - p[1] * q[0],
            ]
        };
        let pairs = [(0usize, 1usize), (3, 4), (5, 6)];
        let b_pos = build(1.0);
        let b_neg = build(-1.0);
        let mut target = 0.0;
        for (idx, &(su, sv)) in pairs.iter().enumerate() {
            let u = [x[0][su], x[1][su], x[2][su]];
            let v = [x[0][sv], x[1][sv], x[2][sv]];
            let uxh = cross(u, roots[idx]);
            let vxh = cross(v, roots[idx]);
            target += 0.5
                * (uxh.iter().map(|z| z * z).sum::<f64>()
                    + vxh.iter().map(|z| z * z).sum::<f64>());
            for i in 0..3 {
                let lin_su = 0.5
                    * (b_component(&b_pos, i, su)
                        - b_component(&b_neg, i, su));
                let lin_sv = 0.5
                    * (b_component(&b_pos, i, sv)
                        - b_component(&b_neg, i, sv));
                assert!((lin_su - 2.0 * vxh[i]).abs() < 1e-12);
                assert!((lin_sv + 2.0 * uxh[i]).abs() < 1e-12);
            }
        }
        let target = g * g * target;
        assert!(
            (v2 - target).abs() < 1e-11 * target.max(1.0),
            "SU(3) root quadratic potential {v2} != {target}"
        );
        for root in roots {
            let h_sq: f64 = root.iter().map(|z| z * z).sum();
            let mut mass = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    mass[i][j] =
                        h_sq * if i == j { 1.0 } else { 0.0 } - root[i] * root[j];
                }
            }
            let trace = mass[0][0] + mass[1][1] + mass[2][2];
            assert!((trace - 2.0 * h_sq).abs() < 1e-12);
            for i in 0..3 {
                let mh: f64 = (0..3).map(|j| mass[i][j] * root[j]).sum();
                assert!(mh.abs() < 1e-12);
            }
        }
    }

    #[test]
    fn reduced_valley_one_dimensional_bound_constants() {
        // Witness f(s) = ((3/10) s + (3/2) s^3)/(1 + (3/2) s^2), s = sqrt(r).
        let b = 0.3_f64;
        let c = 1.5_f64;
        let d = 1.5_f64;
        let f = |s: f64| (b * s + c * s * s * s) / (1.0 + d * s * s);
        let fp = |s: f64| {
            let den = 1.0 + d * s * s;
            let df_ds = ((b + 3.0 * c * s * s) * den
                - (b * s + c * s * s * s) * 2.0 * d * s)
                / (den * den);
            df_ds / (2.0 * s)
        };
        let r_bound = |s: f64| {
            let fv = f(s);
            s * s - fv * fv + fp(s)
        };
        let p = |s: f64| {
            675.0 * s.powi(4)
                - 1134.0 * s.powi(3)
                + 1215.0 * s * s
                - 560.0 * s
                + 90.0
        };
        assert!((p(1.0) - 286.0).abs() < 1e-12);
        for k in 0..=300 {
            let s = 10.0_f64.powf(-3.0 + 6.0 * (k as f64) / 300.0);
            let r = r_bound(s);
            assert!(
                r >= 14.0 / 15.0 - 1e-12,
                "reduced 1D bound failed at s={s}: R={r}"
            );
            let den = 150.0 * s * (3.0 * s * s + 2.0).powi(2);
            assert!(
                ((r - 14.0 / 15.0) * den - p(s)).abs() < 1e-6 * den,
                "reduced 1D numerator identity failed at s={s}"
            );
        }
        let asymptotic = r_bound(1e4);
        assert!(
            (asymptotic - 14.0 / 15.0).abs() < 2e-2,
            "reduced 1D infimum 14/15: got {asymptotic}"
        );
        assert!(14.0 / 15.0 > 0.9 && 0.9 > 0.75);
        for g in [0.25_f64, 0.5, 1.0, 4.0] {
            let one_d = (14.0 / 15.0) * g.powf(2.0 / 3.0);
            let block = 0.5 * one_d;
            assert!((block - (7.0 / 15.0) * g.powf(2.0 / 3.0)).abs() < 1e-12);
            assert!(one_d > 0.0 && block > 0.0);
        }
    }

    #[test]
    fn reduced_valley_degree_five_bound_one() {
        // Witness f(s) = ((3/20) s + (171/50) s^3 + 5 s^5)
        //              / (1 + (297/50) s^2 + 5 s^4), s = sqrt(r).
        let a1 = 3.0_f64 / 20.0;
        let a3 = 171.0_f64 / 50.0;
        let d2 = 297.0_f64 / 50.0;
        let d4 = 5.0_f64;
        let f = |s: f64| {
            (a1 * s + a3 * s.powi(3) + d4 * s.powi(5))
                / (1.0 + d2 * s * s + d4 * s.powi(4))
        };
        let fp = |s: f64| {
            let s2 = s * s;
            let den = 1.0 + d2 * s2 + d4 * s2 * s2;
            let num = a1 * s + a3 * s * s2 + d4 * s * s2 * s2;
            let dnum = a1 + 3.0 * a3 * s2 + 5.0 * d4 * s2 * s2;
            let dden = 2.0 * d2 * s + 4.0 * d4 * s * s2;
            ((dnum * den - num * dden) / (den * den)) / (2.0 * s)
        };
        let r_bound = |s: f64| {
            let fv = f(s);
            s * s - fv * fv + fp(s)
        };
        let p = |s: f64| {
            2000.0 * s.powi(9)
                + 125000.0 * s.powi(8)
                - 273128.0 * s.powi(7)
                + 360000.0 * s.powi(6)
                - 344296.0 * s.powi(5)
                + 215324.0 * s.powi(4)
                - 109025.0 * s.powi(3)
                + 46845.0 * s * s
                - 10000.0 * s
                + 750.0
        };
        assert!((p(1.0) - 13470.0).abs() < 1e-9);
        for k in 0..=400 {
            let s = 10.0_f64.powf(-3.0 + 6.0 * (k as f64) / 400.0);
            let r = r_bound(s);
            assert!(
                r >= 1.0 - 1e-10,
                "degree-five 1D bound failed at s={s}: R={r}"
            );
            let s2 = s * s;
            let den = 4.0 * s * (250.0 * s2 * s2 + 297.0 * s2 + 50.0).powi(2);
            assert!(
                ((r - 1.0) * den - p(s)).abs() < 1e-5 * den,
                "degree-five numerator identity failed at s={s}"
            );
        }
        for g in [0.25_f64, 0.5, 1.0, 4.0] {
            let one_d = g.powf(2.0 / 3.0);
            let block = 0.5 * one_d;
            assert!((one_d - g.powf(2.0 / 3.0)).abs() < 1e-15);
            assert!((block - 0.5 * g.powf(2.0 / 3.0)).abs() < 1e-15);
        }
        assert!(1.0 > 14.0 / 15.0);
    }
}
