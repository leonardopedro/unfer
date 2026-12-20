//! Low-charge perturbation theory vs non-perturbative Hashimoto–SIRK for the
//! continuous-momentum QED benchmarks, plus commutator and factorization checks.
//!
//! Run with:
//!   cargo run --release -p fock_sirk --example qed_perturbation_sirk

#![allow(clippy::type_complexity)]

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkResult, hashimoto_unitary_shifts, joint_norm, solve_joint_sirk,
};
use fock_sirk::sm_defect::amplitude_interval_terms;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, InnerLadder, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::qed_momentum::{QedDiracMomCont, QedMomCont};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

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

fn inner_basis(occ: &[u32]) -> JointInnerBasis {
    JointInnerBasis::new(
        occ.iter().enumerate().map(|(mode, &n)| (mode as u32, n)),
        [],
    )
    .expect("valid bosonic inner basis")
}

fn one_particle_ket(occ: &[u32]) -> NestedVector {
    let outer = JointOuterBasis::bosonic([(inner_basis(occ), 1)]).expect("bosonic label");
    NestedVector::from([(outer, c_re(1.0))])
}

fn multi_particle_ket(terms: &[(&[u32], u32)]) -> NestedVector {
    let outer = JointOuterBasis::bosonic(terms.iter().map(|(occ, mult)| (inner_basis(occ), *mult)))
        .expect("bosonic multi-particle label");
    NestedVector::from([(outer, c_re(1.0))])
}

fn vector_diff(a: &NestedVector, b: &NestedVector) -> NestedVector {
    let mut out = a.clone();
    for (k, &v) in b {
        *out.entry(k.clone()).or_default() -= v;
    }
    out
}

fn inner_commutator(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    sum(vec![
        product(vec![a.clone(), b.clone()]),
        scaled(product(vec![b.clone(), a.clone()]), -1.0),
    ])
}

/// DN8: outer two-photon Gauss invariance `[dΓ(h_QED^cont), dΓ(k·π_A)] = 0`.
fn run_two_photon_gauss_invariance() {
    let limits = ActionLimits::default();
    let model = QedMomCont::unit();
    let h = model.hamiltonian();
    let gauss = model.gauss_generator();
    let states: Vec<(&str, NestedVector)> = vec![
        (
            "2p |000000,100000>",
            multi_particle_ket(&[(&[0, 0, 0, 0, 0, 0], 1), (&[1, 0, 0, 0, 0, 0], 1)]),
        ),
        (
            "2p |000100,010010>",
            multi_particle_ket(&[(&[0, 0, 0, 1, 0, 0], 1), (&[0, 1, 0, 0, 1, 0], 1)]),
        ),
        (
            "2p |100100,001001>",
            multi_particle_ket(&[(&[1, 0, 0, 1, 0, 0], 1), (&[0, 0, 1, 0, 0, 1], 1)]),
        ),
    ];
    let mut max_err = 0.0_f64;
    for (name, psi) in &states {
        let hpsi = h.d_gamma(psi, limits).expect("finite dΓ(h) on 2-photon state");
        let gpsi = gauss.d_gamma(psi, limits).expect("finite dΓ(G) on 2-photon state");
        let gh = gauss.d_gamma(&hpsi, limits).expect("finite dΓ(G)dΓ(h)");
        let hg = h.d_gamma(&gpsi, limits).expect("finite dΓ(h)dΓ(G)");
        let err = joint_norm(&vector_diff(&gh, &hg));
        max_err = max_err.max(err);
        assert!(err < 1e-12, "{name}: outer 2-photon Gauss error {err}");
    }
    println!("QedMomCont outer 2-photon Gauss commutator: max err={max_err:.2e}");
    assert!(max_err < 1e-12);
    println!();
}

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
            let image = expr
                .d_gamma(
                    &NestedVector::from([(basis.clone(), c_re(1.0))]),
                    ActionLimits::default(),
                )
                .expect("finite d_gamma image");
            for (target, amp) in image {
                if let Some(&i) = index.get(&target) {
                    matrix[(i, j)] += amp;
                }
            }
        }
        Self { index, matrix }
    }

    fn eval(&self, ket: &NestedVector) -> nalgebra::DVector<C> {
        let mut out = nalgebra::DVector::zeros(self.index.len());
        for (lbl, amp) in ket {
            if let Some(&i) = self.index.get(lbl) {
                out[i] = *amp;
            }
        }
        out
    }
}

/// Exact quadratic-in-e Van Loan blocks via the 3n×3n block exponential:
/// `exp(-it [H0 V 0; 0 H0 V; 0 0 H0])`.
fn van_loan_quadratic(
    h0: &DMatrix<C>,
    v: &DMatrix<C>,
    t: f64,
) -> (DMatrix<C>, DMatrix<C>, DMatrix<C>) {
    let n = h0.nrows();
    assert_eq!(h0.ncols(), n);
    assert_eq!(v.nrows(), n);
    assert_eq!(v.ncols(), n);
    let mut big = DMatrix::<C>::zeros(3 * n, 3 * n);
    let factor = C::new(0.0, -t);
    for r in 0..n {
        for c in 0..n {
            let a = factor * h0[(r, c)];
            let b = factor * v[(r, c)];
            big[(r, c)] = a;
            big[(n + r, n + c)] = a;
            big[(2 * n + r, 2 * n + c)] = a;
            big[(r, n + c)] = b;
            big[(n + r, 2 * n + c)] = b;
        }
    }
    let exp_big = big.exp();
    let u0 = exp_big.view((0, 0), (n, n)).into_owned();
    let u1 = exp_big.view((0, n), (n, n)).into_owned();
    let u2 = exp_big.view((0, 2 * n), (n, n)).into_owned();
    (u0, u1, u2)
}

fn sirk_solve_window(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &[JointOuterBasis],
    t: f64,
    budget: f64,
    spacing: f64,
) -> (JointSirkResult, NestedVector, f64) {
    let set: BTreeSet<JointOuterBasis> = window.iter().cloned().collect();
    let shifts = hashimoto_unitary_shifts(t, budget * t, spacing * t, 6).expect("valid shifts");
    let opts = fock_sirk::joint_sirk::JointSirkOptions {
        basis_window: Some(set),
        gram_relative_tolerance: 1e-14,
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 256,
        },
        ..Default::default()
    };
    let res = solve_joint_sirk(h, initial, &shifts, &opts).expect("SIRK solve");
    let state = res
        .reconstruct(&res.time_evolve(t).expect("time_evolve"))
        .expect("reconstruct");
    let amp_terms = amplitude_interval_terms(
        &res.orthonormal_basis,
        &res.orthonormal_images,
        &res.function_generator,
        initial,
        t,
        &res.shift_solve_error_bounds,
        res.neumann_shift_margin,
    );
    (res, state, amp_terms.amplitude_bound.hi)
}

fn qed_window(cutoff: u32) -> Vec<JointOuterBasis> {
    QedMomCont::window_labels(cutoff).into_iter().collect()
}

fn static_charge_window(cutoff: u32) -> Vec<JointOuterBasis> {
    QedMomCont::window_labels_with_axial_source(cutoff, 0)
        .into_iter()
        .collect()
}

/// Legacy discrete 4-mode comparison control only.  This is not the
/// `book.tex` continuous `QedDiracMomCont` theory; it is kept solely as a
/// frozen mainstream comparison benchmark.
struct PairModel {
    photons: Vec<f64>,
    electrons: Vec<f64>,
    positrons: Vec<f64>,
    vertices: Vec<f64>,
    labels: Vec<JointOuterBasis>,
}

impl PairModel {
    fn new() -> Self {
        let photons = vec![1.0, 1.4, 1.9, 2.5];
        let electrons = vec![0.7, 0.9, 1.1, 1.3];
        let positrons = vec![0.6, 0.8, 1.0, 1.2];
        let vertices = vec![0.8, 1.0, 1.2, 0.9];
        let vacuum = JointOuterBasis::bosonic([]).unwrap();
        let mut labels = vec![vacuum];
        for (j, &w) in photons.iter().enumerate() {
            let inner = JointInnerBasis::new([(j as u32, 1)], []).unwrap();
            labels.push(JointOuterBasis::bosonic([(inner, 1)]).unwrap());
            let inner = JointInnerBasis::new([], [j as u32, (4 + j) as u32]).unwrap();
            labels.push(JointOuterBasis::bosonic([(inner, 1)]).unwrap());
            let _ = w;
        }
        Self {
            photons,
            electrons,
            positrons,
            vertices,
            labels,
        }
    }

    fn photon_label(&self, j: usize) -> JointOuterBasis {
        let inner = JointInnerBasis::new([(j as u32, 1)], []).unwrap();
        JointOuterBasis::bosonic([(inner, 1)]).unwrap()
    }

    fn pair_label(&self, j: usize) -> JointOuterBasis {
        let inner = JointInnerBasis::new([], [j as u32, (4 + j) as u32]).unwrap();
        JointOuterBasis::bosonic([(inner, 1)]).unwrap()
    }

    fn h0(&self) -> InnerExpr {
        let mut terms = Vec::new();
        for j in 0..4 {
            let b = InnerExpr::Ladder(InnerLadder::BosonCreate(j as u32));
            let ba = InnerExpr::Ladder(InnerLadder::BosonAnnihilate(j as u32));
            terms.push(scaled(product(vec![b, ba]), self.photons[j]));
            let e_c = InnerExpr::Ladder(InnerLadder::FermionCreate(j as u32));
            let e_a = InnerExpr::Ladder(InnerLadder::FermionAnnihilate(j as u32));
            terms.push(scaled(product(vec![e_c, e_a]), self.electrons[j]));
            let p_c = InnerExpr::Ladder(InnerLadder::FermionCreate((4 + j) as u32));
            let p_a = InnerExpr::Ladder(InnerLadder::FermionAnnihilate((4 + j) as u32));
            terms.push(scaled(product(vec![p_c, p_a]), self.positrons[j]));
        }
        sum(terms)
    }

    fn v(&self) -> InnerExpr {
        let mut terms = Vec::new();
        for j in 0..4 {
            let g = self.vertices[j];
            let ad = product(vec![
                InnerExpr::Ladder(InnerLadder::FermionCreate(j as u32)),
                InnerExpr::Ladder(InnerLadder::FermionCreate((4 + j) as u32)),
                InnerExpr::Ladder(InnerLadder::BosonAnnihilate(j as u32)),
            ]);
            let cr = product(vec![
                InnerExpr::Ladder(InnerLadder::BosonCreate(j as u32)),
                InnerExpr::Ladder(InnerLadder::FermionAnnihilate((4 + j) as u32)),
                InnerExpr::Ladder(InnerLadder::FermionAnnihilate(j as u32)),
            ]);
            terms.push(scaled(sum(vec![ad, cr]), g));
        }
        sum(terms)
    }

    fn initial(&self) -> NestedVector {
        let norm = (self.photons.len() as f64).sqrt();
        let mut state = NestedVector::new();
        for j in 0..4 {
            state.insert(self.photon_label(j), c_re(1.0 / norm));
        }
        state
    }
}

fn run_commutator_and_factorization() {
    println!("=== SECTION A: QED Commutator, 2-Particle Outer Factorization, and 2-Photon Gauss Invariance ===");
    let limits = ActionLimits::default();
    let model = QedMomCont::unit();
    let h0 = model.hamiltonian();
    let v = InnerExpr::coordinate(3); // A_0 · J with J = (1,0,0)
    let states: Vec<(&str, NestedVector)> = vec![
        ("1p |000000>", one_particle_ket(&[0, 0, 0, 0, 0, 0])),
        ("1p |100000>", one_particle_ket(&[1, 0, 0, 0, 0, 0])),
        (
            "2p |000000>^2",
            multi_particle_ket(&[(&[0, 0, 0, 0, 0, 0], 2)]),
        ),
        (
            "2p |100000,000000>",
            multi_particle_ket(&[(&[1, 0, 0, 0, 0, 0], 1), (&[0, 0, 0, 0, 0, 0], 1)]),
        ),
        (
            "2p |100000,010000>",
            multi_particle_ket(&[(&[1, 0, 0, 0, 0, 0], 1), (&[0, 1, 0, 0, 0, 0], 1)]),
        ),
    ];
    let comm = inner_commutator(&h0, &v);
    let product_expr = product(vec![h0.clone(), v.clone()]);
    let mut max_comm = 0.0_f64;
    let mut max_product = 0.0_f64;
    let mut min_two_photon_product = f64::INFINITY;
    for (name, psi) in &states {
        let gv = v.d_gamma(psi, limits).expect("finite dΓ(V)");
        let g0 = h0.d_gamma(psi, limits).expect("finite dΓ(h0)");
        let g0gv = h0.d_gamma(&gv, limits).expect("finite dΓ(h0)dΓ(V)");
        let gvg0 = v.d_gamma(&g0, limits).expect("finite dΓ(V)dΓ(h0)");
        let lhs = vector_diff(&g0gv, &gvg0);
        let rhs = comm.d_gamma(psi, limits).expect("finite dΓ([h0,V])");
        let err = joint_norm(&vector_diff(&lhs, &rhs));
        max_comm = max_comm.max(err);
        assert!(err < 1e-12, "{name}: commutator err {err}");

        let product_rhs = product_expr.d_gamma(psi, limits).expect("finite dΓ(h0 V)");
        let product_err = joint_norm(&vector_diff(&g0gv, &product_rhs));
        max_product = max_product.max(product_err);
        if name.starts_with("2p") {
            min_two_photon_product = min_two_photon_product.min(product_err);
        }
    }
    println!(
        "QedMomCont [h0, A0·J]: max comm err={max_comm:.2e}, max product mismatch={max_product:.3e}, min 2p product mismatch={min_two_photon_product:.3e}"
    );
    assert!(max_comm < 1e-12);
    assert!(min_two_photon_product > 1e-3);

    // 2-particle outer factorization on the C = 2 window.
    let t = 0.05;
    let one_labels = qed_window(2);
    let mut singles = Vec::new();
    for lbl in &one_labels {
        let occ = lbl.inner_occupations();
        singles.push(occ[0].0.clone());
    }
    let mut sym_labels = Vec::new();
    for i in 0..singles.len() {
        for j in i..singles.len() {
            let outer = if i == j {
                JointOuterBasis::bosonic([(singles[i].clone(), 2)]).unwrap()
            } else {
                JointOuterBasis::bosonic([(singles[i].clone(), 1), (singles[j].clone(), 1)])
                    .unwrap()
            };
            sym_labels.push(outer);
        }
    }
    let w1 = WindowData::build(&h0, &one_labels);
    let w2 = WindowData::build(&h0, &sym_labels);
    let u1 = (&w1.matrix * C::new(0.0, -t)).exp();
    let u2 = (&w2.matrix * C::new(0.0, -t)).exp();
    let single_index: BTreeMap<JointInnerBasis, usize> = singles
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let mut pairs = Vec::new();
    for lbl in &sym_labels {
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
            _ => panic!("unexpected symmetric label"),
        }
    }
    let n = pairs.len();
    let mut gamma = DMatrix::<C>::zeros(n, n);
    for (col, &(i, j)) in pairs.iter().enumerate() {
        for (row, &(k, l)) in pairs.iter().enumerate() {
            gamma[(row, col)] = if i == j && k == l {
                u1[(k, i)] * u1[(k, i)]
            } else if i == j && k < l {
                c_re(std::f64::consts::SQRT_2) * u1[(k, i)] * u1[(l, i)]
            } else if i < j && k == l {
                c_re(std::f64::consts::SQRT_2) * u1[(k, i)] * u1[(k, j)]
            } else {
                u1[(k, i)] * u1[(l, j)] + u1[(k, j)] * u1[(l, i)]
            };
        }
    }
    let factor_err = (&u2 - &gamma).norm();
    println!(
        "2-particle factorization QedMomCont: ||A2 - Γ(U1)||_F = {factor_err:.3e} (1p dim {}, sym2 dim {})",
        one_labels.len(),
        sym_labels.len()
    );
    assert!(factor_err < 1e-13, "factorization error {factor_err}");
    println!();
    run_two_photon_gauss_invariance();
}

#[allow(clippy::too_many_arguments)]
fn run_perturbation(
    name: &str,
    h0: &InnerExpr,
    v: &InnerExpr,
    full_h: impl Fn(f64) -> InnerExpr,
    initial: &NestedVector,
    window: &[JointOuterBasis],
    channels: &[(&str, NestedVector)],
    scaling_channel: usize,
    budget: f64,
    spacing: f64,
) {
    println!("=== SECTION B: {name} Dyson Perturbation vs Hashimoto–SIRK (m = 6) ===");
    let t = 0.1;
    let lambdas = [0.001, 0.01, 0.1, 0.30282212088, 1.0];
    let w_h0 = WindowData::build(h0, window);
    let w_v = WindowData::build(v, window);
    let initial_vec = w_h0.eval(initial);
    let channel_vecs: Vec<_> = channels.iter().map(|(_, ket)| w_h0.eval(ket)).collect();
    let (u0, u1, u2) = van_loan_quadratic(&w_h0.matrix, &w_v.matrix, t);

    println!(
        "{:<18} {:<9} {:>11} {:>11} {:>11} {:>11} {:>11} {:>9}",
        "Channel", "e", "|A_exact|", "err_PT0", "err_PT1", "err_PT2", "err_SIRK", "Cert_hi"
    );
    let mut matrix_errors = Vec::new();
    for &e in &lambdas {
        let h = full_h(e);
        let h_mat = &w_h0.matrix + &w_v.matrix * c_re(e);
        let u_exact = (&h_mat * C::new(0.0, -t)).exp();
        matrix_errors.push((
            (&u_exact - &u0).norm(),
            (&u_exact - (&u0 + &u1 * c_re(e))).norm(),
            (&u_exact - (&u0 + &u1 * c_re(e) + &u2 * c_re(e * e))).norm(),
        ));
        let (res, sirk_state, cert_hi) = sirk_solve_window(&h, initial, window, t, budget, spacing);
        let exact_state = u_exact * &initial_vec;
        let sirk_vec = w_h0.eval(&sirk_state);
        for (idx, (ch_name, ket)) in channels.iter().enumerate() {
            let denom = channel_vecs[idx].dotc(&channel_vecs[idx]).re;
            let a_ex = channel_vecs[idx].dotc(&exact_state) / denom;
            let a_pt0 = channel_vecs[idx].dotc(&(&u0 * &initial_vec)) / denom;
            let a_pt1 = channel_vecs[idx].dotc(&(&(&u0 + &u1 * c_re(e)) * &initial_vec)) / denom;
            let a_pt2 = channel_vecs[idx]
                .dotc(&(&(&u0 + &u1 * c_re(e) + &u2 * c_re(e * e)) * &initial_vec))
                / denom;
            let _ = ket;
            let a_sirk = channel_vecs[idx].dotc(&sirk_vec) / denom;
            let e0 = (a_ex - a_pt0).norm();
            let e1 = (a_ex - a_pt1).norm();
            let e2 = (a_ex - a_pt2).norm();
            let es = (a_ex - a_sirk).norm();
            if idx == 0 {
                assert!(
                    es <= cert_hi + 1e-13,
                    "{name} e={e}: SIRK error {es} > cert_hi {cert_hi}"
                );
            }
            let cert_str = if idx == 0 {
                format!("{cert_hi:.3e}")
            } else {
                "-".to_string()
            };
            println!(
                "{:<18} {:<9.5} {:>11.4e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>9}",
                ch_name,
                e,
                a_ex.norm(),
                e0,
                e1,
                e2,
                es,
                cert_str
            );
        }
        let _ = res;
    }
    let _ = scaling_channel;
    let (e0_lo, e1_lo, e2_lo) = matrix_errors[0];
    let (e0_hi, e1_hi, e2_hi) = matrix_errors[1];
    let r0 = e0_hi / e0_lo;
    let r1 = e1_hi / e1_lo;
    let r2 = e2_hi / e2_lo;
    println!(
        "  Matrix Frobenius scaling (e 0.01/0.001): PT0={r0:.2}x (exp 10), PT1={r1:.2}x (exp 100), PT2={r2:.2}x (exp 1000)"
    );
    assert!((r0 - 10.0).abs() < 1.5, "{name} PT0 ratio {r0}");
    assert!((r1 - 100.0).abs() < 20.0, "{name} PT1 ratio {r1}");
    assert!((r2 - 1000.0).abs() < 300.0, "{name} PT2 ratio {r2}");
    println!();
}

fn main() {
    run_commutator_and_factorization();

    // (a) Displaced static-charge h0 + e A_0 · J on QedMomCont.
    let model = QedMomCont::unit();
    let h0 = model.hamiltonian();
    let v = InnerExpr::coordinate(3);
    let static_window = static_charge_window(4);
    let vacuum = one_particle_ket(&[0, 0, 0, 0, 0, 0]);
    let excited = one_particle_ket(&[0, 0, 0, 1, 0, 0]);
    run_perturbation(
        "displaced static charge",
        &h0,
        &v,
        |e| model.static_charge_hamiltonian([1.0, 0.0, 0.0], e),
        &vacuum,
        &static_window,
        &[("0 (return)", vacuum.clone()), ("A0=1", excited)],
        1,
        40.0,
        4.0,
    );

    // (b) Continuous Dirac–Maxwell on L²(R³_k × R³_A) ⊗ ℂ⁴ (DN7/DN8).
    let dirac = QedDiracMomCont::new(1.0, 1.0);
    let dirac_h0 = sum(vec![
        dirac.maxwell_hamiltonian(),
        QedDiracMomCont::new(0.0, 1.0).dirac_hamiltonian(),
    ]);
    let dirac_v = dirac.coupling_operator();
    let dirac_window: Vec<JointOuterBasis> =
        QedDiracMomCont::window_labels(2).into_iter().collect();
    let dirac_initial = NestedVector::from([(
        dirac.one_particle_basis(&[0, 0, 0, 0, 0, 0], 0),
        c_re(1.0),
    )]);
    let dirac_a0 = NestedVector::from([(
        dirac.one_particle_basis(&[0, 0, 0, 1, 0, 0], 2),
        c_re(1.0),
    )]);
    run_perturbation(
        "continuous Dirac-Maxwell",
        &dirac_h0,
        &dirac_v,
        |e| QedDiracMomCont::new(e, 1.0).hamiltonian(),
        &dirac_initial,
        &dirac_window,
        &[("0 (return)", dirac_initial.clone()), ("A0=1,s=2", dirac_a0)],
        1,
        80.0,
        5.0,
    );

    // LEGACY COMPARISON CONTROL ONLY: discrete 4-mode cubic PairModel.
    println!("=== SECTION C: LEGACY COMPARISON CONTROL — discrete 4-mode PairModel ===");
    let pair = PairModel::new();
    let pair_h0 = pair.h0();
    let pair_v = pair.v();
    let initial = pair.initial();
    let pair0 = NestedVector::from([(pair.pair_label(0), c_re(1.0))]);
    let photon0 = NestedVector::from([(pair.photon_label(0), c_re(1.0))]);
    run_perturbation(
        "LEGACY discrete pair",
        &pair_h0,
        &pair_v,
        |e| sum(vec![pair_h0.clone(), scaled(pair_v.clone(), e)]),
        &initial,
        &pair.labels,
        &[
            ("initial", initial.clone()),
            ("e0p0", pair0),
            ("gamma0", photon0),
        ],
        0,
        40.0,
        4.0,
    );
    let _ = one_particle_ket;
}
