//! NS Lagrangian perturbation-vs-ShiftInvert SIRK regression (`NSN-4`).
//!
//! Uses the canonical one-parcel free operator `h0` and the weak-compressibility
//! perturbation `V = h_force_penalty − h0`.  Checks:
//!
//! 1. `[dΓ(h0), dΓ(V)] = dΓ([h0, V])` and the multi-particle product
//!    mismatch `dΓ(h0)dΓ(V) ≠ dΓ(h0 V)` on 1p/2p/3p outer states.
//! 2. Two-parcel `Sym²` factorization `exp(−it dΓ(h)) = Γ(exp(−it h))` on a
//!    declared finite one-parcel window.
//! 3. First-order Dyson perturbation vs the dense window evolution, and a
//!    non-perturbative two-parcel `ShiftInvert` SIRK amplitude checked against
//!    its Duhamel enclosure at small and larger perturbation strength.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, joint_inner_product,
    solve_joint_sirk,
};
use fock_sirk::sm_defect::amplitude_interval_terms;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::ns_lagrangian::{
    d_gamma_enclosure, one_parcel_expression, penalty_family_expression,
};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

const NU: f64 = 0.5;
const FORCE: [f64; 3] = [0.125, -0.0625, 0.0625];
const KAPPA: f64 = 0.25;

fn limits() -> ActionLimits {
    ActionLimits {
        max_components: 20_000_000,
        max_work: 2_000_000_000,
    }
}

fn scaled(expr: InnerExpr, coefficient: f64) -> InnerExpr {
    expr.scaled(C::new(coefficient, 0.0))
}

fn sum(terms: Vec<InnerExpr>) -> InnerExpr {
    InnerExpr::Sum(terms)
}

fn expr_diff(a: InnerExpr, b: InnerExpr) -> InnerExpr {
    sum(vec![a, scaled(b, -1.0)])
}

fn inner_commutator(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    sum(vec![
        InnerExpr::Product(vec![a.clone(), b.clone()]),
        scaled(InnerExpr::Product(vec![b.clone(), a.clone()]), -1.0),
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
    d_gamma_enclosure(expr, state, limits()).expect("finite dGamma action")
}

fn inner_level(occ: [u32; 3]) -> JointInnerBasis {
    JointInnerBasis::new([(0, occ[0]), (1, occ[1]), (2, occ[2])], [])
        .expect("valid three-mode inner level")
}

fn one_state(occ: [u32; 3]) -> NestedVector {
    let label = JointOuterBasis::bosonic([(inner_level(occ), 1)]).expect("one-particle label");
    NestedVector::from([(label, C::new(1.0, 0.0))])
}

fn two_state(left: [u32; 3], right: [u32; 3]) -> NestedVector {
    let a = inner_level(left);
    let b = inner_level(right);
    let label = if left == right {
        JointOuterBasis::bosonic([(a, 2)]).expect("two-particle label")
    } else {
        JointOuterBasis::bosonic([(a, 1), (b, 1)]).expect("two-particle label")
    };
    NestedVector::from([(label, C::new(1.0, 0.0))])
}

fn three_state(occ: [u32; 3]) -> NestedVector {
    let label = JointOuterBasis::bosonic([(inner_level(occ), 3)]).expect("three-particle label");
    NestedVector::from([(label, C::new(1.0, 0.0))])
}

struct WindowData {
    matrix: DMatrix<C>,
}

impl WindowData {
    fn build(expr: &InnerExpr, labels: &[JointOuterBasis]) -> Self {
        let n = labels.len();
        let mut matrix = DMatrix::<C>::zeros(n, n);
        for (col, label) in labels.iter().enumerate() {
            let seed = NestedVector::from([(label.clone(), C::new(1.0, 0.0))]);
            let image = apply(expr, &seed);
            for (row, row_label) in labels.iter().enumerate() {
                if let Some(&value) = image.get(row_label) {
                    matrix[(row, col)] = value;
                }
            }
        }
        Self { matrix }
    }
}

fn one_levels() -> Vec<[u32; 3]> {
    let mut levels = Vec::new();
    for total in 0..=2u32 {
        for a in 0..=total {
            for b in 0..=total - a {
                let c = total - a - b;
                levels.push([a, b, c]);
            }
        }
    }
    levels
}

fn symmetric_two_labels(
    one_labels: &[JointOuterBasis],
) -> (Vec<JointOuterBasis>, Vec<JointInnerBasis>) {
    let singles: Vec<JointInnerBasis> = one_labels
        .iter()
        .map(|label| {
            let occ = label.inner_occupations();
            assert_eq!(occ.len(), 1);
            occ[0].0.clone()
        })
        .collect();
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

fn pair_indices(
    sym_labels: &[JointOuterBasis],
    single_index: &BTreeMap<JointInnerBasis, usize>,
) -> Vec<(usize, usize)> {
    sym_labels
        .iter()
        .map(|label| {
            let occ = label.inner_occupations();
            match occ.as_slice() {
                [(one, _)] => {
                    let i = single_index[one];
                    (i, i)
                }
                [(left, _), (right, _)] => {
                    let a = single_index[left];
                    let b = single_index[right];
                    (a.min(b), a.max(b))
                }
                _ => panic!("invalid symmetric two-particle label"),
            }
        })
        .collect()
}

fn gamma_sym2(u: &DMatrix<C>, pairs: &[(usize, usize)]) -> DMatrix<C> {
    let n = pairs.len();
    let mut out = DMatrix::<C>::zeros(n, n);
    for (col, &(i, j)) in pairs.iter().enumerate() {
        for (row, &(k, l)) in pairs.iter().enumerate() {
            out[(row, col)] = if i == j && k == l {
                u[(k, i)] * u[(k, i)]
            } else if i == j && k < l {
                C::new(std::f64::consts::SQRT_2, 0.0) * u[(k, i)] * u[(l, i)]
            } else if i < j && k == l {
                C::new(std::f64::consts::SQRT_2, 0.0) * u[(k, i)] * u[(k, j)]
            } else {
                u[(k, i)] * u[(l, j)] + u[(k, j)] * u[(l, i)]
            };
        }
    }
    out
}

fn sirk_state(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    time: f64,
    rank: usize,
) -> (fock_sirk::joint_sirk::JointSirkResult, NestedVector) {
    let options = JointSirkOptions {
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-12,
            max_iterations: 120,
        },
        basis_window: Some(window.clone()),
        action_limits: limits(),
        gram_relative_tolerance: 1e-15,
        ..JointSirkOptions::default()
    };
    let shifts = hashimoto_unitary_shifts(time, 60.0 * time, 5.0 * time, rank)
        .expect("valid shifts");
    let result = solve_joint_sirk(h, initial, &shifts, &options).expect("SIRK solve");
    let state = result
        .reconstruct(&result.time_evolve(time).expect("time_evolve"))
        .expect("reconstruct");
    (result, state)
}

#[test]
fn ns_commutator_homomorphism_and_product_mismatch() {
    let h0 = one_parcel_expression(NU, [0.0; 3]);
    let v = expr_diff(penalty_family_expression(NU, FORCE, KAPPA), h0.clone());
    let comm = inner_commutator(&h0, &v);
    let h0_v = InnerExpr::Product(vec![h0.clone(), v.clone()]);
    let vac = [0, 0, 0];
    let pair = [0, 0, 2];
    let mixed = [1, 1, 0];

    let states = [
        ("1p |0>", one_state(vac)),
        ("1p mode2", one_state(pair)),
        ("1p mixed", one_state(mixed)),
        ("2p |0>^2", two_state(vac, vac)),
        ("2p |0>,mode2", two_state(vac, pair)),
        ("3p |0>^3", three_state(vac)),
    ];

    let mut max_comm = 0.0_f64;
    let mut min_multi_prod = f64::INFINITY;
    for (name, psi) in &states {
        let g0 = apply(&h0, psi);
        let gv = apply(&v, psi);
        let lhs = vector_diff(&apply(&h0, &gv), &apply(&v, &g0));
        let rhs = apply(&comm, psi);
        let comm_err = norm(&vector_diff(&lhs, &rhs));
        max_comm = max_comm.max(comm_err);
        assert!(comm_err < 1e-10, "{name}: commutator identity error {comm_err}");

        let product_rhs = apply(&h0_v, psi);
        let product_err = norm(&vector_diff(&apply(&h0, &gv), &product_rhs));
        if name.starts_with("1p") {
            assert!(product_err < 1e-10, "{name}: one-particle product error {product_err}");
        } else {
            min_multi_prod = min_multi_prod.min(product_err);
        }
    }
    assert!(
        min_multi_prod > 1e-4,
        "multi-particle product mismatch too small: {min_multi_prod:e}"
    );
    eprintln!(
        "NSN-4 commutator max err={max_comm:.2e}, min multi-product mismatch={min_multi_prod:.3e}"
    );
}

#[test]
fn ns_two_parcel_sym2_factorization_and_dyson_vs_shiftinvert() {
    let h0 = one_parcel_expression(NU, [0.0; 3]);
    let v = expr_diff(penalty_family_expression(NU, FORCE, KAPPA), h0.clone());

    let levels = one_levels();
    assert_eq!(levels.len(), 10);
    let one_labels: Vec<JointOuterBasis> = levels
        .iter()
        .map(|occ| JointOuterBasis::bosonic([(inner_level(*occ), 1)]).expect("one-particle label"))
        .collect();
    let (sym_labels, singles) = symmetric_two_labels(&one_labels);
    assert_eq!(sym_labels.len(), 55);
    let single_index: BTreeMap<JointInnerBasis, usize> =
        singles.into_iter().enumerate().map(|(i, b)| (b, i)).collect();
    let pairs = pair_indices(&sym_labels, &single_index);

    let w1_h0 = WindowData::build(&h0, &one_labels);
    let w1_v = WindowData::build(&v, &one_labels);
    let w2_h0 = WindowData::build(&h0, &sym_labels);
    let w2_v = WindowData::build(&v, &sym_labels);

    let t = 0.02;
    let g = 0.1;
    let h1 = &w1_h0.matrix + &w1_v.matrix * C::new(g, 0.0);
    let h2 = &w2_h0.matrix + &w2_v.matrix * C::new(g, 0.0);
    let u1 = (&h1 * C::new(0.0, -t)).exp();
    let u2 = (&h2 * C::new(0.0, -t)).exp();
    let gamma = gamma_sym2(&u1, &pairs);
    let factor_err = (&u2 - &gamma).norm();
    assert!(
        factor_err < 1e-10,
        "two-parcel Sym^2 factorization error {factor_err:e}"
    );

    // Dyson PT1 via Van Loan block exponential on the one-parcel window.
    let w1_h0_only = &w1_h0.matrix;
    let w1_v_only = &w1_v.matrix;
    // PT1 error scaling on the one-parcel projected window (linear in g).
    let pt1_gap = |g: f64| -> f64 {
        let n1 = one_labels.len();
        let mut block = DMatrix::<C>::zeros(2 * n1, 2 * n1);
        for r in 0..n1 {
            for c in 0..n1 {
                block[(r, c)] = C::new(0.0, -t) * w1_h0_only[(r, c)];
                block[(n1 + r, n1 + c)] = block[(r, c)];
                block[(r, n1 + c)] = C::new(0.0, -t) * w1_v_only[(r, c)];
            }
        }
        let exp_block = block.exp();
        let u0 = exp_block.view((0, 0), (n1, n1)).into_owned();
        let du = exp_block.view((0, n1), (n1, n1)).into_owned();
        let exact = ((w1_h0_only + w1_v_only * C::new(g, 0.0)) * C::new(0.0, -t)).exp();
        (exact - (&u0 + &du * C::new(g, 0.0))).norm()
    };
    let gap_small = pt1_gap(0.01);
    let gap_large = pt1_gap(0.1);
    let ratio = gap_large / gap_small.max(1e-30);
    assert!(
        (80.0..130.0).contains(&ratio),
        "first-order Dyson error must scale as g^2 (~100): {ratio}"
    );

    // Non-perturbative two-parcel ShiftInvert solve at g = 0.1.
    let perturbed = sum(vec![h0.clone(), scaled(v.clone(), g)]);
    let vacuum_occ = [0, 0, 0];
    let seed_label = JointOuterBasis::bosonic([(inner_level(vacuum_occ), 2)]).expect("pair");
    let seed = NestedVector::from([(seed_label, C::new(1.0, 0.0))]);
    let seed_idx = sym_labels
        .iter()
        .position(|label| {
            let occ = label.inner_occupations();
            occ.len() == 1 && *occ[0].0 == inner_level(vacuum_occ)
        })
        .expect("seed in symmetric window");
    let exact_2p = u2[(seed_idx, seed_idx)];
    let sym_window: BTreeSet<JointOuterBasis> = sym_labels.iter().cloned().collect();
    let (result, state) = sirk_state(&perturbed, &seed, &sym_window, t, 5);
    let sim = joint_inner_product(&seed, &state);
    let sirk_err = (exact_2p - sim).norm();
    let amp = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &seed,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    assert!(
        sirk_err <= amp.amplitude_bound.hi + 1e-12,
        "two-parcel SIRK error {sirk_err:e} exceeds Duhamel enclosure {:e}",
        amp.amplitude_bound.hi
    );
    assert!(sirk_err < 1e-4, "two-parcel SIRK error too large: {sirk_err:e}");
    assert!(gap_large > sirk_err, "SIRK must beat PT1 at g=0.1");

    eprintln!(
        "NSN-4 sym2 factor err={factor_err:.2e}, PT1 gaps ({gap_small:.2e}, {gap_large:.2e}), \
         sirk_err={sirk_err:.2e}, duhamel={:.2e}",
        amp.amplitude_bound.hi
    );
}
