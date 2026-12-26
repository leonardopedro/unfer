//! Gated low-coupling QYM perturbation-vs-SIRK test suite (`YN14`, `YA10(c)`).
//!
//! Promotes `examples/qym_perturbation_sirk.rs` into regression tests and adds
//! the four gaps recorded in `docs/QYM_NUMERICAL_PLAN.md` §4 (2026-12-25):
//!
//! 1. `[dΓ(h0), dΓ(V4)] = dΓ([h0, V4])` and the multi-particle product
//!    mismatch `dΓ(h0)dΓ(V4) ≠ dΓ(h0 V4)` on 1p/2p/3p continuous
//!    `YangMillsMomCont` states.
//! 2. Continuous `YangMillsMomCont` 2-particle `Sym²` factorization
//!    `‖A2 − Γ(U1)‖_F < 1e-12` and 2-particle Dyson-vs-SIRK amplitudes.
//! 3. `deg ≤ 4` quartic channels: the `0 → odd-pair deg=4` transition and the
//!    colour-singlet `0++ → 0++ / 2++` transitions.
//! 4. Two-seed off-diagonal transition certificates on `0 → k0²` and
//!    `0 → A00²`, using `transition_amplitude_interval_terms` (`.T` bilinear
//!    pairing, full untruncated defect action).
//!
//! Only the Krylov rank and the Hermite window are discrete; the coordinates
//! `k ∈ ℝ³` and `A ∈ ℝ⁹` stay continuous.  No continuum gap is claimed.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use fock_sirk::sm_defect::{amplitude_interval_terms, transition_amplitude_interval_terms};
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::yang_mills_momentum::{YangMillsMomCont, field_mode};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn limits() -> ActionLimits {
    ActionLimits {
        max_components: 20_000_000,
        max_work: 2_000_000_000,
    }
}

fn c_re(x: f64) -> C {
    C::new(x, 0.0)
}

fn scaled(expr: InnerExpr, coefficient: f64) -> InnerExpr {
    expr.scaled(c_re(coefficient))
}

fn product(factors: Vec<InnerExpr>) -> InnerExpr {
    InnerExpr::Product(factors)
}

fn sum(terms: Vec<InnerExpr>) -> InnerExpr {
    InnerExpr::Sum(terms)
}

fn expr_diff(a: InnerExpr, b: InnerExpr) -> InnerExpr {
    sum(vec![a, scaled(b, -1.0)])
}

fn inner_commutator(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    sum(vec![
        product(vec![a.clone(), b.clone()]),
        scaled(product(vec![b.clone(), a.clone()]), -1.0),
    ])
}

fn vector_diff(a: &NestedVector, b: &NestedVector) -> NestedVector {
    let mut out = a.clone();
    for (k, &v) in b {
        *out.entry(k.clone()).or_default() -= v;
    }
    out
}

fn norm(state: &NestedVector) -> f64 {
    joint_inner_product(state, state).re.max(0.0).sqrt()
}

fn apply(expr: &InnerExpr, state: &NestedVector) -> NestedVector {
    expr.d_gamma(state, limits()).expect("finite dΓ action")
}

fn vacuum_state(model: &YangMillsMomCont) -> NestedVector {
    let occ = vec![0u32; model.num_coordinates()];
    NestedVector::from([(model.one_particle_basis(&occ), c_re(1.0))])
}

fn one_particle_state(model: &YangMillsMomCont, occ: &[u32]) -> NestedVector {
    NestedVector::from([(model.one_particle_basis(occ), c_re(1.0))])
}

fn two_particle_state(model: &YangMillsMomCont, left: &[u32], right: &[u32]) -> NestedVector {
    let inner_left = model.inner_basis(left).expect("valid inner label");
    let inner_right = model.inner_basis(right).expect("valid inner label");
    let label = JointOuterBasis::bosonic([(inner_left, 1), (inner_right, 1)])
        .expect("bosonic two-particle label");
    NestedVector::from([(label, c_re(1.0))])
}

fn three_particle_state(model: &YangMillsMomCont, occ: &[u32]) -> NestedVector {
    let inner = model.inner_basis(occ).expect("valid inner label");
    let label = JointOuterBasis::bosonic([(inner, 3)]).expect("bosonic three-particle label");
    NestedVector::from([(label, c_re(1.0))])
}

fn inner_product(a: &NestedVector, b: &NestedVector) -> C {
    joint_inner_product(a, b)
}

/// Dense matrix of `expr` on a declared one-particle label window.
struct WindowData {
    index: BTreeMap<JointOuterBasis, usize>,
    matrix: DMatrix<C>,
}

impl WindowData {
    fn build(expr: &InnerExpr, labels: &[JointOuterBasis]) -> Self {
        let index: BTreeMap<JointOuterBasis, usize> = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect();
        let n = labels.len();
        let mut matrix = DMatrix::<C>::zeros(n, n);
        for (j, basis) in labels.iter().enumerate() {
            let seed = NestedVector::from([(basis.clone(), c_re(1.0))]);
            let image = apply(expr, &seed);
            for (target, amp) in image {
                if let Some(&i) = index.get(&target) {
                    matrix[(i, j)] += amp;
                }
            }
        }
        Self { index, matrix }
    }

    fn idx_of_state(&self, state: &NestedVector) -> Option<usize> {
        if state.len() != 1 {
            return None;
        }
        let (label, amp) = state.iter().next().unwrap();
        if (amp - c_re(1.0)).norm() > 1e-12 {
            return None;
        }
        self.index.get(label).copied()
    }
}

fn state_in_window(window: &BTreeSet<JointOuterBasis>, state: &NestedVector) -> bool {
    state.keys().all(|label| window.contains(label))
}

// ---------------------------------------------------------------------------
// 1. YangMillsMomCont commutator homomorphism and product mismatch.
// ---------------------------------------------------------------------------

#[test]
fn yang_mills_commutator_homomorphism_and_product_mismatch_1p2p3p() {
    let model = YangMillsMomCont::unit();
    let h = model.hamiltonian();
    let h0 = YangMillsMomCont::free_maxwell().hamiltonian();
    let v4 = expr_diff(h.clone(), h0.clone());
    let comm = inner_commutator(&h0, &v4);
    let h0_v4 = product(vec![h0.clone(), v4.clone()]);

    let vac = vec![0u32; 12];
    let mut kpair = vac.clone();
    kpair[0] = 1;
    kpair[1] = 1;
    let mut apair = vac.clone();
    apair[3] = 1;
    apair[7] = 1;

    let states: Vec<(&str, NestedVector)> = vec![
        ("1p |0>", one_particle_state(&model, &vac)),
        ("1p k0k1", one_particle_state(&model, &kpair)),
        ("1p A00A11", one_particle_state(&model, &apair)),
        ("2p |0>^2", two_particle_state(&model, &vac, &vac)),
        ("2p |0>,k0k1", two_particle_state(&model, &vac, &kpair)),
        ("2p A00A11^2", two_particle_state(&model, &apair, &apair)),
        ("3p |0>^3", three_particle_state(&model, &vac)),
    ];

    let mut max_comm = 0.0_f64;
    let mut min_multi_prod = f64::INFINITY;
    for (name, psi) in &states {
        let g0 = apply(&h0, psi);
        let gv = apply(&v4, psi);
        let product_lhs = vector_diff(&apply(&h0, &gv), &apply(&v4, &g0));
        let comm_rhs = apply(&comm, psi);
        let comm_err = norm(&vector_diff(&product_lhs, &comm_rhs));
        max_comm = max_comm.max(comm_err);
        assert!(comm_err < 1e-12, "{name}: [dΓ(h0), dΓ(V4)] err {comm_err}");

        let prod_rhs = apply(&h0_v4, psi);
        let prod_err = norm(&vector_diff(&apply(&h0, &gv), &prod_rhs));
        if name.starts_with("1p") {
            assert!(prod_err < 1e-12, "{name}: 1p product err {prod_err}");
        } else {
            min_multi_prod = min_multi_prod.min(prod_err);
        }
    }
    assert!(
        min_multi_prod > 1e-3,
        "multi-particle dΓ(h0)dΓ(V4) ≠ dΓ(h0 V4) mismatch too small: {min_multi_prod:e}"
    );
    eprintln!(
        "YN14 commutators: max [dΓ(h0),dΓ(V4)] err={max_comm:.2e}, \
         min multi-particle product mismatch={min_multi_prod:.3e}"
    );
}

// ---------------------------------------------------------------------------
// 2. Continuous YangMillsMomCont 2-particle Sym² factorization and Dyson.
// ---------------------------------------------------------------------------

fn symmetric_two_particle_labels(
    one_labels: &[JointOuterBasis],
) -> (Vec<JointOuterBasis>, Vec<JointInnerBasis>) {
    let mut singles = Vec::new();
    for lbl in one_labels {
        let occ = lbl.inner_occupations();
        assert_eq!(occ.len(), 1);
        singles.push(occ[0].0.clone());
    }
    let mut labels = Vec::new();
    for i in 0..singles.len() {
        for j in i..singles.len() {
            let outer = if i == j {
                JointOuterBasis::bosonic([(singles[i].clone(), 2)]).expect("pair")
            } else {
                JointOuterBasis::bosonic([(singles[i].clone(), 1), (singles[j].clone(), 1)])
                    .expect("pair")
            };
            labels.push(outer);
        }
    }
    (labels, singles)
}

fn gamma_sym2(u: &DMatrix<C>, pairs: &[(usize, usize)]) -> DMatrix<C> {
    let n = pairs.len();
    let mut out = DMatrix::<C>::zeros(n, n);
    for (col, &(i, j)) in pairs.iter().enumerate() {
        for (row, &(k, l)) in pairs.iter().enumerate() {
            out[(row, col)] = if i == j && k == l {
                u[(k, i)] * u[(k, i)]
            } else if i == j && k < l {
                c_re(std::f64::consts::SQRT_2) * u[(k, i)] * u[(l, i)]
            } else if i < j && k == l {
                c_re(std::f64::consts::SQRT_2) * u[(k, i)] * u[(k, j)]
            } else {
                u[(k, i)] * u[(l, j)] + u[(k, j)] * u[(l, i)]
            };
        }
    }
    out
}

fn pair_indices(
    sym_labels: &[JointOuterBasis],
    single_index: &BTreeMap<JointInnerBasis, usize>,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for lbl in sym_labels {
        let occ = lbl.inner_occupations();
        match occ.as_slice() {
            [(one, _)] => {
                let idx = single_index[one];
                pairs.push((idx, idx));
            }
            [(left, _), (right, _)] => {
                let a = single_index[left];
                let b = single_index[right];
                pairs.push((a.min(b), a.max(b)));
            }
            _ => panic!("symmetric two-particle label must have one or two inner entries"),
        }
    }
    pairs
}

fn sirk_state(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    time: f64,
    rank: usize,
    budget: f64,
    spacing: f64,
) -> (JointSirkResult, NestedVector) {
    let options = JointSirkOptions {
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 120,
        },
        basis_window: Some(window.clone()),
        action_limits: limits(),
        gram_relative_tolerance: 1e-15,
        ..JointSirkOptions::default()
    };
    let shifts =
        hashimoto_unitary_shifts(time, budget * time, spacing * time, rank).expect("valid shifts");
    let result = solve_joint_sirk(h, initial, &shifts, &options).expect("SIRK solve");
    let state = result
        .reconstruct(&result.time_evolve(time).expect("time_evolve"))
        .expect("reconstruct");
    (result, state)
}

#[test]
fn continuous_yang_mills_sym2_factorization_and_two_particle_dyson_vs_sirk() {
    let model = YangMillsMomCont::with_coupling(0.5);
    let h = model.hamiltonian();
    let window = YangMillsMomCont::window_labels(2);

    // Ten one-particle labels (all inside the 52-state degree-2 even sector).
    let mut occs: Vec<Vec<u32>> = vec![vec![0u32; 12]];
    for coord in [0usize, 1, 2, 3, 4, 5, 7, 9, 10] {
        let mut occ = vec![0u32; 12];
        occ[coord] = 2;
        occs.push(occ);
    }
    let one_labels: Vec<JointOuterBasis> = occs
        .iter()
        .map(|occ| model.one_particle_basis(occ))
        .collect();
    for label in &one_labels {
        assert!(window.contains(label), "one-particle label must be in window");
    }
    let (sym_labels, singles) = symmetric_two_particle_labels(&one_labels);
    assert_eq!(one_labels.len(), 10);
    assert_eq!(sym_labels.len(), 55);
    let sym_window: BTreeSet<JointOuterBasis> = sym_labels.iter().cloned().collect();

    let t = 0.05;
    let w1 = WindowData::build(&h, &one_labels);
    let w2 = WindowData::build(&h, &sym_labels);
    let u1 = (&w1.matrix * C::new(0.0, -t)).exp();
    let u2 = (&w2.matrix * C::new(0.0, -t)).exp();
    let single_index: BTreeMap<JointInnerBasis, usize> = singles
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let pairs = pair_indices(&sym_labels, &single_index);
    let gamma = gamma_sym2(&u1, &pairs);
    let factor_err = (&u2 - &gamma).norm();
    eprintln!(
        "YN14 Sym² factorization: ||A2 - Γ(U1)||_F = {factor_err:.3e} \
         (1p dim {}, sym2 dim {})",
        one_labels.len(),
        sym_labels.len()
    );
    assert!(
        factor_err < 1e-12,
        "continuous YangMills sym² factorization error {factor_err:e}"
    );

    // 2-particle Dyson (quadratic in g²) vs dense window evolution and SIRK.
    let h0 = YangMillsMomCont::free_maxwell().hamiltonian();
    let v4 = expr_diff(h.clone(), h0.clone());
    let w2_h0 = WindowData::build(&h0, &sym_labels);
    let w2_v4 = WindowData::build(&v4, &sym_labels);
    let n = sym_labels.len();
    // Van Loan block exponential for exp(-it [H0 V4; 0 H0]) gives the
    // first-order coefficient in λ = g² of exp(-it(H0 + λ V4)).
    let mut block = DMatrix::<C>::zeros(2 * n, 2 * n);
    for r in 0..n {
        for c in 0..n {
            block[(r, c)] = C::new(0.0, -t) * w2_h0.matrix[(r, c)];
            block[(n + r, n + c)] = block[(r, c)];
            block[(r, n + c)] = C::new(0.0, -t) * w2_v4.matrix[(r, c)];
        }
    }
    let exp_block = block.exp();
    let u0 = exp_block.view((0, 0), (n, n)).into_owned();
    let u0_v4 = exp_block.view((0, n), (n, n)).into_owned();

    let vac_pair_label = sym_labels
        .iter()
        .find(|lbl| {
            let occ = lbl.inner_occupations();
            occ.len() == 1 && *occ[0].0 == model.inner_basis(&vec![0u32; 12]).unwrap()
        })
        .expect("pair |0,0> label")
        .clone();
    let seed = NestedVector::from([(vac_pair_label.clone(), c_re(1.0))]);
    let seed_idx = w2.idx_of_state(&seed).expect("seed index");

    // Dense reference at g = 0.5, and 2-particle SIRK.
    let exact = (u2.clone())[(seed_idx, seed_idx)];
    let (result, sirk) = sirk_state(&h, &seed, &sym_window, t, 4, 60.0, 5.0);
    let sim = inner_product(&seed, &sirk);
    let sirk_err = (exact - sim).norm();
    let amp_terms = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &seed,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    assert!(
        sirk_err <= amp_terms.amplitude_bound.hi + 1e-13,
        "2p SIRK gap {sirk_err:e} exceeds enclosure {:e}",
        amp_terms.amplitude_bound.hi
    );
    assert!(sirk_err < 1e-5, "2p SIRK amplitude error {sirk_err:e}");

    // Perturbation-to-exact gap scales as g⁴ (quadratic vertex); the SIRK
    // error must stay far below the large-g PT2 break-down.
    let pt2_gap = |g: f64| -> f64 {
        let pt2 = u0[(seed_idx, seed_idx)] + c_re(g * g) * u0_v4[(seed_idx, seed_idx)];
        let matrix = &w2_h0.matrix + &w2_v4.matrix * c_re(g * g);
        let exact_g = (&matrix * C::new(0.0, -t)).exp()[(seed_idx, seed_idx)];
        (exact_g - pt2).norm()
    };
    let gap_small = pt2_gap(0.01);
    let gap_large = pt2_gap(0.1);
    let ratio = gap_large / gap_small.max(1e-30);
    assert!(
        (9000.0..11000.0).contains(&ratio),
        "2p Dyson PT2 error must scale as g⁴ (~1e4): {ratio}×"
    );
    eprintln!(
        "YN14 2p Dyson-vs-SIRK: sirk_err={sirk_err:.3e} pt2_gap(0.01)={gap_small:.3e} \
         pt2_gap(0.1)={gap_large:.3e} ratio={ratio:.1}×"
    );
}

// ---------------------------------------------------------------------------
// 3. Colour-singlet 0++ -> 0++ / 2++ channels and deg=4 odd-pair channel.
// ---------------------------------------------------------------------------

fn coordinate(i: u32, a: u32, n_color: u32) -> InnerExpr {
    InnerExpr::coordinate(field_mode(i, a, n_color))
}

fn seed0pp_expr(n_color: u32) -> InnerExpr {
    let mut terms = Vec::new();
    for i in 0..3 {
        for a in 0..n_color {
            let q = coordinate(i, a, n_color);
            terms.push(product(vec![q.clone(), q]));
        }
    }
    sum(terms)
}

fn seed2pp_expr(n_color: u32, i: u32, j: u32) -> InnerExpr {
    let mut terms = Vec::new();
    for a in 0..n_color {
        let qi = coordinate(i, a, n_color);
        let qj = coordinate(j, a, n_color);
        terms.push(product(vec![qi, qj]));
    }
    sum(terms)
}

fn colour_singlet_channels() {
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let window = YangMillsMomCont::window_labels(2);
    let vac = vacuum_state(&model);
    let seed0 = apply(&seed0pp_expr(model.n_color), &vac);
    let seed2 = apply(&seed2pp_expr(model.n_color, 0, 1), &vac);
    assert!(state_in_window(&window, &seed0));
    assert!(state_in_window(&window, &seed2));
    assert!(norm(&seed0) > 0.0 && norm(&seed2) > 0.0);

    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let w = WindowData::build(&h, &labels);
    let t = 0.05;
    let u = (&w.matrix * C::new(0.0, -t)).exp();

    // Dense amplitudes <seed_f | e^{-it h} | seed_i>.
    let dense_amp = |f: &NestedVector, i: &NestedVector| -> C {
        let mut acc = C::new(0.0, 0.0);
        for (fl, fi) in f {
            let Some(&row) = w.index.get(fl) else {
                continue;
            };
            for (il, ii) in i {
                let Some(&col) = w.index.get(il) else {
                    continue;
                };
                acc += fi.conj() * u[(row, col)] * ii;
            }
        }
        acc
    };
    let amp_00 = dense_amp(&seed0, &seed0);
    let amp_22 = dense_amp(&seed2, &seed2);
    let amp_20 = dense_amp(&seed2, &seed0);
    assert!(amp_00.norm() > 0.5, "0++ -> 0++ amplitude must be nonzero");
    assert!(amp_22.norm() > 0.5, "2++ -> 2++ amplitude must be nonzero");
    assert!(
        amp_20.norm() < 1e-10,
        "0++ -> 2++ must vanish in the rotationally invariant k=0 core: {amp_20}"
    );

    // Same amplitudes from Shift-Invert SIRK on the continuous Hamiltonian.
    let normalized = |state: &NestedVector| -> NestedVector {
        let n = norm(state);
        state.iter().map(|(k, v)| (k.clone(), *v / n)).collect()
    };
    let s0 = normalized(&seed0);
    let s2 = normalized(&seed2);
    let (_r0, st0) = sirk_state(&h, &s0, &window, t, 4, 60.0, 5.0);
    let (_r2, st2) = sirk_state(&h, &s2, &window, t, 4, 60.0, 5.0);
    let sirk_00 = inner_product(&s0, &st0);
    let sirk_22 = inner_product(&s2, &st2);
    let dense_00_norm = dense_amp(&s0, &s0);
    let dense_22_norm = dense_amp(&s2, &s2);
    assert!((sirk_00 - dense_00_norm).norm() < 1e-7);
    assert!(
        (sirk_22 - dense_22_norm).norm() < 1e-7,
        "2++ return SIRK mismatch {} vs {}",
        sirk_22,
        dense_22_norm
    );
    eprintln!(
        "YN14 colour-singlet channels: |0++->0++|={:.6} |2++->2++|={:.6} |0++->2++|={:.3e}",
        amp_00.norm(),
        amp_22.norm(),
        amp_20.norm()
    );
}

#[test]
fn colour_singlet_and_deg4_odd_pair_channels() {
    colour_singlet_channels();

    // deg = 4 odd-pair channel created by the quartic vertex V4 alone: pick an
    // odd-pair deg=4 state that the free magnetic dispersion does not populate
    // (so its leading amplitude is O(g²)).  The vacuum column has 18 odd-pair
    // deg=4 states; 9 are free magnetic cross terms and 9 are quartic.
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let vac = vacuum_state(&model);
    let v4_image = apply(&h, &vac);
    let free = YangMillsMomCont::free_maxwell().hamiltonian();
    let free_image = apply(&free, &vac);
    let mut chosen: Option<(JointOuterBasis, C)> = None;
    for (label, amp) in &v4_image {
        if amp.norm() <= 1e-9 {
            continue;
        }
        let occ = model.occupations(label).expect("one-particle occupations");
        let degree: u32 = occ.iter().sum();
        let odd_coords = occ.iter().filter(|&&n| n % 2 == 1).count();
        if degree != 4 || odd_coords == 0 {
            continue;
        }
        let free_entry = free_image.get(label).copied().unwrap_or_default();
        if free_entry.norm() < 1e-12 {
            chosen = Some((label.clone(), *amp));
            break;
        }
    }
    let (target_label, first_order) = chosen.expect("quartic-only odd-pair deg=4 vacuum entry");
    let target = NestedVector::from([(target_label.clone(), c_re(1.0))]);

    let window = YangMillsMomCont::window_labels(4);
    assert!(window.contains(&target_label));
    let t = 1e-4;
    let amp_at = |g: f64| -> C {
        let hg = YangMillsMomCont::with_coupling(g).hamiltonian();
        let (res, state) = sirk_state(&hg, &vac, &window, t, 6, 60.0, 5.0);
        let terms = amplitude_interval_terms(
            &res.orthonormal_basis,
            &res.orthonormal_images,
            &res.function_generator,
            &vac,
            t,
            &res.shift_solve_error_bounds,
            res.neumann_shift_margin,
        );
        let amp = inner_product(&target, &state);
        assert!(
            amp.norm() >= 0.0 && terms.amplitude_bound.hi >= 0.0,
            "g={g}: finite amplitude enclosure"
        );
        amp
    };
    let g_small = 0.05_f64;
    let amp_small = amp_at(g_small);
    let amp_half = amp_at(0.5 * g_small);
    // At leading order amplitude ~ -i t g² <f|V4|0>, so halving g divides by 4.
    let ratio = amp_small.norm() / amp_half.norm().max(1e-300);
    assert!(
        (3.5..4.5).contains(&ratio),
        "odd-pair deg=4 amplitude must scale as g²: ratio {ratio}"
    );
    let leading = -C::new(0.0, t * g_small * g_small) * first_order;
    let rel = (amp_small - leading).norm() / amp_small.norm().max(1e-300);
    assert!(
        rel < 0.15,
        "small-t odd-pair amplitude must match -i t g² <f|V4|0>: rel err {rel}"
    );
    eprintln!(
        "YN14 deg=4 odd-pair: <f|V4|0>={:.6} amp(g={g_small})={:.3e} ratio={ratio:.4} rel_lead={rel:.3e}",
        first_order, amp_small
    );
}

// ---------------------------------------------------------------------------
// 4. Two-seed off-diagonal transition certificates (0 -> k0², 0 -> A00²).
// ---------------------------------------------------------------------------

#[test]
fn two_seed_transition_certificates_on_off_diagonal_channels() {
    let t = 0.05;
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let window = YangMillsMomCont::window_labels(2);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let dense = WindowData::build(&h, &labels);
    let u = (&dense.matrix * C::new(0.0, -t)).exp();

    let vac_occ = vec![0u32; 12];
    let mut kpair_occ = vac_occ.clone();
    kpair_occ[0] = 2;
    let mut apair_occ = vac_occ.clone();
    apair_occ[3] = 2;
    let initial = one_particle_state(&model, &vac_occ);
    let channels = [
        ("0->k0^2", one_particle_state(&model, &kpair_occ)),
        ("0->A00^2", one_particle_state(&model, &apair_occ)),
    ];

    let (res_i, _state_i) = sirk_state(&h, &initial, &window, t, 6, 60.0, 5.0);
    let i_idx = dense.index[initial.keys().next().unwrap()];

    for (name, final_ket) in &channels {
        let (res_f, _state_f) = sirk_state(&h, final_ket, &window, t, 6, 60.0, 5.0);
        let terms = transition_amplitude_interval_terms(
            &res_i.orthonormal_basis,
            &res_i.orthonormal_images,
            &res_i.function_generator,
            &initial,
            &res_f.orthonormal_basis,
            &res_f.orthonormal_images,
            &res_f.function_generator,
            final_ket,
            t,
            &res_i.shift_solve_error_bounds,
            res_i.neumann_shift_margin,
            &res_f.shift_solve_error_bounds,
            res_f.neumann_shift_margin,
        );
        let f_idx = dense.index[final_ket.keys().next().unwrap()];
        let exact = u[(f_idx, i_idx)];
        let sirk_amp = {
            let evolved = res_i
                .reconstruct(&res_i.time_evolve(t).expect("time_evolve"))
                .expect("reconstruct");
            inner_product(final_ket, &evolved)
        };
        let gap = (exact - sirk_amp).norm();
        assert!(
            terms.amplitude_bound.hi.is_finite() && terms.amplitude_bound.hi >= 0.0,
            "{name}: transition bound must be finite nonnegative"
        );
        assert!(
            gap <= terms.amplitude_bound.hi + 1e-13,
            "{name}: gap {gap:e} exceeds transition enclosure {:e}",
            terms.amplitude_bound.hi
        );
        assert!(
            terms.amplitude_bound.hi < 1.0,
            "{name}: transition enclosure {:e} must be informative (< 1)",
            terms.amplitude_bound.hi
        );
        eprintln!(
            "YN14 transition {name}: |A_exact|={:.4e} gap={gap:.3e} hi={:.3e}",
            exact.norm(),
            terms.amplitude_bound.hi
        );
    }
}
