//! Low-λ perturbation theory vs non-perturbative Hashimoto–SIRK and
//! inner-to-outer commutator reproduction `[dΓ(A), dΓ(B)] = dΓ([A, B])`
//! for the continuous-momentum λφ⁴ scalar model (`book.tex` decoupling).
//!
//! Run with:
//!   cargo run --release -p fock_sirk --example phi4_perturbation_sirk

#![allow(clippy::type_complexity)]

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkResult, hashimoto_unitary_shifts, joint_inner_product, joint_norm,
    solve_joint_sirk,
};
use fock_sirk::sm_defect::{
    amplitude_interval_terms, transition_amplitude_interval_terms,
};
use nalgebra::{DMatrix, SymmetricEigen};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::phi4_momentum::{PHI_MODE, ScalarMomCont};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn c_re(x: f64) -> C {
    C::new(x, 0.0)
}

/// Non-derivative quartic interaction V = ¼(φ² − v²)² = ¼ φ⁴ − ½ v² φ² + ¼ v⁴.
fn quartic_perturbation(v: f64) -> InnerExpr {
    let q0 = InnerExpr::coordinate(PHI_MODE);
    InnerExpr::Sum(vec![
        InnerExpr::Product(vec![q0.clone(), q0.clone(), q0.clone(), q0.clone()]).scaled(c_re(0.25)),
        InnerExpr::Product(vec![q0.clone(), q0]).scaled(c_re(-0.5 * v * v)),
        InnerExpr::Scalar(c_re(0.25 * v.powi(4))),
    ])
}

/// Build [A, B] = A B - B A directly as an `InnerExpr`.
fn inner_commutator(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    InnerExpr::Sum(vec![
        InnerExpr::Product(vec![a.clone(), b.clone()]),
        InnerExpr::Product(vec![b.clone(), a.clone()]).scaled(c_re(-1.0)),
    ])
}

fn basis_ket(occ: [u32; 4]) -> JointInnerBasis {
    ScalarMomCont::unit()
        .inner_basis(occ)
        .expect("valid inner basis")
}

fn one_particle_ket(occ: [u32; 4]) -> NestedVector {
    let outer = JointOuterBasis::bosonic([(basis_ket(occ), 1)]).expect("bosonic label");
    NestedVector::from([(outer, c_re(1.0))])
}

fn multi_particle_ket(terms: &[([u32; 4], u32)]) -> NestedVector {
    let outer = JointOuterBasis::bosonic(terms.iter().map(|&(occ, mult)| (basis_ket(occ), mult)))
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

fn even_inner_labels(max_degree: u32) -> Vec<JointInnerBasis> {
    let mut out = Vec::new();
    for n0 in (0..=max_degree).step_by(2) {
        let r0 = max_degree - n0;
        for n1 in (0..=r0).step_by(2) {
            for n2 in (0..=(r0 - n1)).step_by(2) {
                for n3 in (0..=(r0 - n1 - n2)).step_by(2) {
                    out.push(basis_ket([n0, n1, n2, n3]));
                }
            }
        }
    }
    out
}

fn two_particle_symmetric_window(one_particle_degree: u32) -> BTreeSet<JointOuterBasis> {
    let singles = even_inner_labels(one_particle_degree);
    let mut labels = BTreeSet::new();
    for (i, left) in singles.iter().enumerate() {
        for right in &singles[i..] {
            labels.insert(
                JointOuterBasis::bosonic([(left.clone(), 1), (right.clone(), 1)])
                    .expect("bosonic pair"),
            );
        }
    }
    labels
}

struct WindowData {
    index: BTreeMap<JointOuterBasis, usize>,
    matrix: DMatrix<C>,
}

impl WindowData {
    fn build(expr: &InnerExpr, window: &BTreeSet<JointOuterBasis>) -> Self {
        let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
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

    fn idx(&self, ket: &NestedVector) -> usize {
        assert_eq!(ket.len(), 1);
        let (lbl, amp) = ket.iter().next().unwrap();
        assert!((amp - c_re(1.0)).norm() < 1e-14);
        self.index[lbl]
    }
}

/// Exact Dyson perturbation matrices U(λ,t) = U^(0) + λ U^(1) + λ² U^(2) + O(λ³)
/// via Van Loan's 3n×3n block-upper-triangular exponential.
fn van_loan_dyson(h0: &DMatrix<C>, v: &DMatrix<C>, t: f64) -> (DMatrix<C>, DMatrix<C>, DMatrix<C>) {
    let n = h0.nrows();
    assert_eq!(h0.ncols(), n);
    assert_eq!(v.nrows(), n);
    assert_eq!(v.ncols(), n);
    let mut big = DMatrix::<C>::zeros(3 * n, 3 * n);
    let factor = C::new(0.0, -t);
    for r in 0..n {
        for c in 0..n {
            let h0_rc = factor * h0[(r, c)];
            let v_rc = factor * v[(r, c)];
            big[(r, c)] = h0_rc;
            big[(n + r, n + c)] = h0_rc;
            big[(2 * n + r, 2 * n + c)] = h0_rc;
            big[(r, n + c)] = v_rc;
            big[(n + r, 2 * n + c)] = v_rc;
        }
    }
    let exp_big = big.exp();
    let u0 = exp_big.view((0, 0), (n, n)).into_owned();
    let u1 = exp_big.view((0, n), (n, n)).into_owned();
    let u2 = exp_big.view((0, 2 * n), (n, n)).into_owned();
    (u0, u1, u2)
}

/// Independent cross-check of U^(1)(t) via exact spectral integration in H₀'s eigenbasis.
fn spectral_first_order_dyson(h0: &DMatrix<C>, v: &DMatrix<C>, t: f64) -> DMatrix<C> {
    let n = h0.nrows();
    let h0_real = DMatrix::<f64>::from_fn(n, n, |i, j| {
        assert!(h0[(i, j)].im.abs() < 1e-13);
        h0[(i, j)].re
    });
    let eig = SymmetricEigen::new(h0_real);
    let q = DMatrix::<C>::from_fn(n, n, |i, j| c_re(eig.eigenvectors[(i, j)]));
    let v_eig = q.adjoint() * v * &q;
    let mut u1_eig = DMatrix::<C>::zeros(n, n);
    for a in 0..n {
        let ea = eig.eigenvalues[a];
        for b in 0..n {
            let eb = eig.eigenvalues[b];
            let de = (eb - ea) * t;
            // ∫_0^t e^{-i (t-s) ea} (-i V_ab) e^{-i s eb} ds
            //   = -i V_ab e^{-i ea t} ∫_0^t e^{-i (eb - ea) s} ds
            let phase = C::new(0.0, -ea * t).exp();
            let factor = if de.abs() < 1e-8 {
                let x = C::new(0.0, -de);
                c_re(t) * (c_re(1.0) + x / 2.0 + x * x / 6.0 + x * x * x / 24.0)
            } else {
                (C::new(0.0, -de).exp() - c_re(1.0)) / C::new(0.0, -(eb - ea))
            };
            u1_eig[(a, b)] = C::new(0.0, -1.0) * v_eig[(a, b)] * phase * factor;
        }
    }
    &q * u1_eig * q.adjoint()
}

fn sirk_solve_window(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    t: f64,
    m: usize,
) -> (JointSirkResult, NestedVector, f64) {
    let shifts = hashimoto_unitary_shifts(t, 600.0 * t, 50.0 * t, m).expect("valid shifts");
    let opts = fock_sirk::joint_sirk::JointSirkOptions {
        basis_window: Some(window.clone()),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 64,
        },
        ..Default::default()
    };
    let res = solve_joint_sirk(h, initial, &shifts, &opts).expect("SIRK solve");
    let coeffs = res.time_evolve(t).expect("time_evolve");
    let state = res.reconstruct(&coeffs).expect("reconstruct");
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

fn transition_sirk_certificate(
    h: &InnerExpr,
    initial: &NestedVector,
    final_ket: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    t: f64,
    m: usize,
) -> f64 {
    let shifts = hashimoto_unitary_shifts(t, 600.0 * t, 50.0 * t, m).expect("valid shifts");
    let opts = fock_sirk::joint_sirk::JointSirkOptions {
        basis_window: Some(window.clone()),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 64,
        },
        ..Default::default()
    };
    let res_i = solve_joint_sirk(h, initial, &shifts, &opts).expect("initial SIRK solve");
    let res_f = solve_joint_sirk(h, final_ket, &shifts, &opts).expect("final SIRK solve");
    let terms = transition_amplitude_interval_terms(
        &res_i.orthonormal_basis,
        &res_i.orthonormal_images,
        &res_i.function_generator,
        initial,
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
    assert!(
        terms.amplitude_bound.hi.is_finite() && terms.amplitude_bound.hi >= 0.0,
        "transition enclosure must be finite nonnegative: {}",
        terms.amplitude_bound.hi
    );
    terms.amplitude_bound.hi
}

fn run_commutator_section() {
    println!(
        "=== SECTION A: Inner-to-Outer Commutator Reproduction [dΓ(A), dΓ(B)] = dΓ([A, B]) ==="
    );
    let limits = ActionLimits::default();
    let v_val = 1.0;
    let h0 = ScalarMomCont::with_parameters(0.0, v_val, 1.0, 1.0).hamiltonian();
    let v_op = quartic_perturbation(v_val);
    let comm1 = inner_commutator(&h0, &v_op);
    let comm2 = inner_commutator(&h0, &comm1);
    let prod_h0_v = InnerExpr::Product(vec![h0.clone(), v_op.clone()]);

    let states: Vec<(&str, NestedVector)> = vec![
        ("1p |0,0,0,0>", one_particle_ket([0, 0, 0, 0])),
        ("1p |1,0,0,0>", one_particle_ket([1, 0, 0, 0])),
        ("2p |0000>^2", multi_particle_ket(&[([0, 0, 0, 0], 2)])),
        (
            "2p sym|0000;2000>",
            multi_particle_ket(&[([0, 0, 0, 0], 1), ([2, 0, 0, 0], 1)]),
        ),
        ("2p |1000>^2", multi_particle_ket(&[([1, 0, 0, 0], 2)])),
        ("3p |0000>^3", multi_particle_ket(&[([0, 0, 0, 0], 3)])),
    ];

    println!(
        "{:<20} {:>14} {:>14} {:>16}",
        "State", "||[dG0,dGV]-dG[0,V]||", "||[dG0,[dG0,dGV]]-..||", "||dG0*dGV - dG(h0*V)||"
    );
    for (name, psi) in &states {
        let gv = v_op.d_gamma(psi, limits).expect("finite dΓ(V)");
        let g0 = h0.d_gamma(psi, limits).expect("finite dΓ(h0)");
        let g0_gv = h0.d_gamma(&gv, limits).expect("finite dΓ(h0)dΓ(V)");
        let gv_g0 = v_op.d_gamma(&g0, limits).expect("finite dΓ(V)dΓ(h0)");
        let comm_lhs = vector_diff(&g0_gv, &gv_g0);
        let comm_rhs = comm1.d_gamma(psi, limits).expect("finite dΓ([h0,V])");
        let comm1_err = joint_norm(&vector_diff(&comm_lhs, &comm_rhs));

        let g0_comm_lhs = h0.d_gamma(&comm_lhs, limits).expect("finite");
        let gcomm_g0 = comm1.d_gamma(&g0, limits).expect("finite");
        let comm2_lhs = vector_diff(&g0_comm_lhs, &gcomm_g0);
        let comm2_rhs = comm2.d_gamma(psi, limits).expect("finite");
        let comm2_err = joint_norm(&vector_diff(&comm2_lhs, &comm2_rhs));

        let prod_rhs = prod_h0_v.d_gamma(psi, limits).expect("finite dΓ(h0 V)");
        let prod_err = joint_norm(&vector_diff(&g0_gv, &prod_rhs));

        println!(
            "{:<20} {:>14.3e} {:>14.3e} {:>16.6e}",
            name, comm1_err, comm2_err, prod_err
        );
        assert!(comm1_err < 1e-12, "{name}: commutator defect {comm1_err}");
        assert!(
            comm2_err < 1e-11,
            "{name}: nested commutator defect {comm2_err}"
        );
        if name.starts_with("2p") || name.starts_with("3p") {
            assert!(
                prod_err > 1.0,
                "{name}: product dΓ(h0)dΓ(V) must differ from dΓ(h0 V): {prod_err}"
            );
        } else {
            assert!(prod_err < 1e-12, "{name}: 1p product must match");
        }
    }

    // Verify interaction-picture lift e^{is dΓ(h0)} dΓ(V) e^{-is dΓ(h0)} = dΓ(e^{is h0} V e^{-is h0})
    // on the 120-state 2-particle tensor-product window Sym^2(V_4).
    let s = 0.035_f64;
    let win1_set = ScalarMomCont::window_labels(4);
    let win2_set = two_particle_symmetric_window(4);
    assert_eq!(win1_set.len(), 15);
    assert_eq!(win2_set.len(), 120);
    let h0_1 = WindowData::build(&h0, &win1_set);
    let v_1 = WindowData::build(&v_op, &win1_set);
    let u0_1 = (&h0_1.matrix * C::new(0.0, -s)).exp();
    let v_int_1 = u0_1.adjoint() * &v_1.matrix * &u0_1;

    // Extract single-particle labels ordered identically to h0_1 / v_1 matrix indices!
    let mut singles_ordered: Vec<Option<JointInnerBasis>> = vec![None; win1_set.len()];
    for (outer, &idx) in &h0_1.index {
        let occs = outer.inner_occupations();
        assert_eq!(occs.len(), 1);
        singles_ordered[idx] = Some(occs[0].0.clone());
    }
    let singles: Vec<JointInnerBasis> = singles_ordered
        .into_iter()
        .map(|o| o.expect("single-particle label"))
        .collect();

    // Lift an arbitrary single-particle matrix M_1 on V_4 (15 states) to Sym^2(V_4) (120 states).
    let lift_to_sym2 = |m1: &DMatrix<C>, win2: &WindowData| -> DMatrix<C> {
        let single_idx: BTreeMap<JointInnerBasis, usize> = singles
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect();
        // |a, b>_sym = (|a>|b> + |b>|a>) / norm2(a, b) with norm2(a,a)=2, norm2(a!=b)=sqrt(2).
        let norm2 = |a: usize, b: usize| -> f64 {
            if a == b {
                2.0
            } else {
                std::f64::consts::SQRT_2
            }
        };
        let n2 = win2.matrix.nrows();
        let mut out = DMatrix::<C>::zeros(n2, n2);
        for (col_lbl, &col) in &win2.index {
            let occs = col_lbl.inner_occupations();
            let (i, j) = if occs.len() == 1 {
                let idx = single_idx[occs[0].0];
                (idx, idx)
            } else {
                let ia = single_idx[occs[0].0];
                let ib = single_idx[occs[1].0];
                (ia.min(ib), ia.max(ib))
            };
            let denom = norm2(i, j);
            let mut add_term = |p: usize, q: usize, val: C| {
                let (lo, hi) = (p.min(q), p.max(q));
                let basis =
                    JointOuterBasis::bosonic([(singles[lo].clone(), 1), (singles[hi].clone(), 1)])
                        .expect("bosonic");
                let row = win2.index[&basis];
                out[(row, col)] += val * c_re(norm2(p, q) / denom);
            };
            for p in 0..singles.len() {
                let mp_i = m1[(p, i)];
                if mp_i.norm() > 0.0 {
                    add_term(p, j, mp_i);
                }
                let mp_j = m1[(p, j)];
                if mp_j.norm() > 0.0 {
                    add_term(i, p, mp_j);
                }
            }
        }
        out
    };

    let d0_2 = WindowData::build(&h0, &win2_set);
    let dv_2 = WindowData::build(&v_op, &win2_set);
    let u0_2 = (&d0_2.matrix * C::new(0.0, -s)).exp();
    let lhs_int = u0_2.adjoint() * &dv_2.matrix * &u0_2;
    let rhs_int = lift_to_sym2(&v_int_1, &d0_2);
    let int_err = (&lhs_int - &rhs_int).norm();
    println!(
        "2p interaction-picture lift ||e^(is dG0) dGV e^(-is dG0) - dG(V_I(s))||_F (s={s}): {int_err:.3e}"
    );
    assert!(int_err < 1e-12);
    println!();
}

struct InnerCase {
    name: &'static str,
    v: f64,
    cutoff: u32,
    parity: u32,
    t: f64,
    init_occ: [u32; 4],
    channels: Vec<(&'static str, [u32; 4])>,
    exact_v04: f64,
}

fn run_inner_perturbation_vs_sirk() {
    println!(
        "=== SECTION B: 1-Particle Low-λ Dyson Perturbation vs Non-Perturbative Hashimoto–SIRK ==="
    );
    let lambdas = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0];
    let cases = vec![
        InnerCase {
            name: "Even sector (v = 1.0, double-well, C = 8, 70 states, t = 0.05)",
            v: 1.0,
            cutoff: 8,
            parity: 0,
            t: 0.05,
            init_occ: [0, 0, 0, 0],
            channels: vec![
                ("0->0 (ret)", [0, 0, 0, 0]),
                ("0->2 (phi2)", [2, 0, 0, 0]),
                ("0->4 (phi4)", [4, 0, 0, 0]),
                ("0->2200", [2, 2, 0, 0]),
            ],
            exact_v04: 6.0_f64.sqrt() / 2.0,
        },
        InnerCase {
            name: "Odd sector  (v = 1.0, double-well, C = 9, 70 states, t = 0.05)",
            v: 1.0,
            cutoff: 9,
            parity: 1,
            t: 0.05,
            init_occ: [1, 0, 0, 0],
            channels: vec![
                ("1->1 (ret)", [1, 0, 0, 0]),
                ("1->3 (phi2)", [3, 0, 0, 0]),
                ("1->5 (phi4)", [5, 0, 0, 0]),
            ],
            exact_v04: 30.0_f64.sqrt() / 2.0,
        },
        InnerCase {
            name: "Even sector (v = 0.0, pure quartic, C = 8, 70 states, t = 0.05)",
            v: 0.0,
            cutoff: 8,
            parity: 0,
            t: 0.05,
            init_occ: [0, 0, 0, 0],
            channels: vec![
                ("0->0 (ret)", [0, 0, 0, 0]),
                ("0->2 (phi2)", [2, 0, 0, 0]),
                ("0->4 (phi4)", [4, 0, 0, 0]),
            ],
            exact_v04: 6.0_f64.sqrt() / 2.0,
        },
    ];

    for case in &cases {
        let win = ScalarMomCont::window_labels_of_parity(case.cutoff, case.parity);
        assert_eq!(win.len(), 70);
        let h0 = ScalarMomCont::with_parameters(0.0, case.v, 1.0, 1.0).hamiltonian();
        let v_op = quartic_perturbation(case.v);
        let w_h0 = WindowData::build(&h0, &win);
        let w_v = WindowData::build(&v_op, &win);

        // Verify H(0) + λ H(V) == H(λ) exactly
        let h_test = ScalarMomCont::with_parameters(0.1, case.v, 1.0, 1.0).hamiltonian();
        let w_test = WindowData::build(&h_test, &win);
        let split_err = (&w_test.matrix - (&w_h0.matrix + &w_v.matrix * c_re(0.1))).norm();
        assert!(split_err < 1e-13, "h_cont split error {split_err}");

        let (u0, u1, u2) = van_loan_dyson(&w_h0.matrix, &w_v.matrix, case.t);
        let u1_spec = spectral_first_order_dyson(&w_h0.matrix, &w_v.matrix, case.t);
        let spec_diff = (&u1 - &u1_spec).norm();
        assert!(
            spec_diff < 1e-12,
            "Van Loan vs spectral U^(1) diff {spec_diff}"
        );

        let init_ket = one_particle_ket(case.init_occ);
        let j0 = w_h0.idx(&init_ket);
        let final_idx_4 = w_h0.idx(&one_particle_ket(case.channels[2].1));
        let v_mat_04 = w_v.matrix[(final_idx_4, j0)];
        assert!(
            (v_mat_04.re - case.exact_v04).abs() < 1e-13 && v_mat_04.im.abs() < 1e-13,
            "<f|V|i> mismatch: {} vs {}",
            v_mat_04,
            case.exact_v04
        );

        println!(
            "-- {} (VanLoan vs Spectral ||U1||_F={:.2e}, <f4|V|i>={:.8}) --",
            case.name, spec_diff, v_mat_04.re
        );
        println!(
            "{:<11} {:<7} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>10}",
            "Channel",
            "lambda",
            "|A_exact|",
            "|err_PT0|",
            "|err_PT1|",
            "|err_PT2|",
            "|err_SIRK|",
            "|P_ex-P_PT1|",
            "Cert_hi"
        );

        let mut errs_by_lam: Vec<(f64, Vec<(f64, f64, f64)>)> = Vec::new();
        for &lam in &lambdas {
            let h_lam = ScalarMomCont::with_parameters(lam, case.v, 1.0, 1.0).hamiltonian();
            let h_mat = &w_h0.matrix + &w_v.matrix * c_re(lam);
            let u_exact = (&h_mat * C::new(0.0, -case.t)).exp();
            let (_res, sirk_state, cert_hi) = sirk_solve_window(&h_lam, &init_ket, &win, case.t, 6);

            let ret_exact = u_exact[(j0, j0)];
            let ret_sirk = joint_inner_product(&init_ket, &sirk_state);
            let ret_sirk_err = (ret_exact - ret_sirk).norm();
            assert!(
                ret_sirk_err <= cert_hi + 1e-14,
                "{} lam={lam}: exact SIRK amp err {ret_sirk_err} > cert_hi {cert_hi}",
                case.name
            );

            let mut row_errs = Vec::new();
            for &(ch_name, f_occ) in &case.channels {
                let f_ket = one_particle_ket(f_occ);
                let i_f = w_h0.idx(&f_ket);
                let a_ex = u_exact[(i_f, j0)];
                let a_pt0 = u0[(i_f, j0)];
                let a_pt1 = a_pt0 + u1[(i_f, j0)] * c_re(lam);
                let a_pt2 = a_pt1 + u2[(i_f, j0)] * c_re(lam * lam);
                let a_sirk = joint_inner_product(&f_ket, &sirk_state);

                let e0 = (a_ex - a_pt0).norm();
                let e1 = (a_ex - a_pt1).norm();
                let e2 = (a_ex - a_pt2).norm();
                let e_sirk = (a_ex - a_sirk).norm();
                let dp1 = (a_ex.norm_sqr() - a_pt1.norm_sqr()).abs();
                let cert_str = if i_f == j0 {
                    format!("{cert_hi:.3e}")
                } else if lam == 1.0 {
                    let cert = transition_sirk_certificate(
                        &h_lam,
                        &init_ket,
                        &f_ket,
                        &win,
                        case.t,
                        10,
                    );
                    assert!(
                        e_sirk <= cert + 1e-14,
                        "{} lam={lam} {ch_name}: transition SIRK err {e_sirk} > cert {cert}",
                        case.name
                    );
                    format!("{cert:.3e}")
                } else {
                    "-".to_string()
                };
                println!(
                    "{:<11} {:<7.3} {:>11.4e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>10}",
                    ch_name,
                    lam,
                    a_ex.norm(),
                    e0,
                    e1,
                    e2,
                    e_sirk,
                    dp1,
                    cert_str
                );
                row_errs.push((e0, e1, e2));
            }
            errs_by_lam.push((lam, row_errs));
        }

        // Check O(λ), O(λ²), O(λ³) scaling between λ=0.01 (idx 1) and λ=0.001 (idx 0) on return channel (ch 0)
        // and O(λ²), O(λ³) on the direct quartic vertex channel (ch 2, where PT0 = 0 and A_ex = O(λ)):
        for ch_idx in [0usize, 2usize] {
            let (e0_001, e1_001, e2_001) = errs_by_lam[0].1[ch_idx];
            let (e0_010, e1_010, e2_010) = errs_by_lam[1].1[ch_idx];
            let r0 = e0_010 / e0_001;
            let r1 = e1_010 / e1_001;
            let r2 = e2_010 / e2_001;
            println!(
                "  Scaling (lam 0.01/0.001) on {}: PT0={r0:.2}x (exp ~10), PT1={r1:.2}x (exp ~100), PT2={r2:.2}x (exp ~1000)",
                case.channels[ch_idx].0
            );
            assert!((r0 - 10.0).abs() < 0.5, "PT0 ratio {r0}");
            assert!((r1 - 100.0).abs() < 5.0, "PT1 ratio {r1}");
            assert!((r2 - 1000.0).abs() < 150.0, "PT2 ratio {r2}");
        }
        println!();
    }
}

fn run_outer_two_particle_section() {
    println!(
        "=== SECTION C: Outer 2-Particle Fock Space Perturbation vs Non-Perturbative Hashimoto–SIRK ==="
    );
    let v_val = 1.0;
    let t = 0.05;
    let win1 = ScalarMomCont::window_labels(4);
    let win2 = two_particle_symmetric_window(4);
    assert_eq!(win1.len(), 15);
    assert_eq!(win2.len(), 120);

    let h0 = ScalarMomCont::with_parameters(0.0, v_val, 1.0, 1.0).hamiltonian();
    let v_op = quartic_perturbation(v_val);
    let w1_h0 = WindowData::build(&h0, &win1);
    let w1_v = WindowData::build(&v_op, &win1);
    let w2_h0 = WindowData::build(&h0, &win2);
    let w2_v = WindowData::build(&v_op, &win2);

    let (u1_0, u1_1, u1_2) = van_loan_dyson(&w1_h0.matrix, &w1_v.matrix, t);
    let (u2_0, u2_1, u2_2) = van_loan_dyson(&w2_h0.matrix, &w2_v.matrix, t);

    let ket0 = one_particle_ket([0, 0, 0, 0]);
    let ket4 = one_particle_ket([4, 0, 0, 0]);
    let i1_0 = w1_h0.idx(&ket0);
    let i1_4 = w1_h0.idx(&ket4);

    let pair_00 = multi_particle_ket(&[([0, 0, 0, 0], 2)]);
    let pair_04 = multi_particle_ket(&[([0, 0, 0, 0], 1), ([4, 0, 0, 0], 1)]);
    let pair_44 = multi_particle_ket(&[([4, 0, 0, 0], 2)]);
    let j2_00 = w2_h0.idx(&pair_00);
    let i2_04 = w2_h0.idx(&pair_04);
    let i2_44 = w2_h0.idx(&pair_44);

    // At the generator level, the bare single-vertex matrix element <4,4| dΓ(V) |0,0> = 0,
    // while <0,4| dΓ(V) |0,0> = sqrt(2) * <4| V |0> = sqrt(3). At finite time t = 0.05,
    // U2^(1)(|0,0> -> |4,4>) is nonzero because one leg propagates freely via H0 (U1^(0))
    // while the other takes the single V vertex (U1^(1)): 2 * A1^(0)_{0->4} * A1^(1)_{0->4}.
    let dv_04 = w2_v.matrix[(i2_04, j2_00)];
    let dv_44 = w2_v.matrix[(i2_44, j2_00)];
    assert!(
        (dv_04.re - 3.0_f64.sqrt()).abs() < 1e-13 && dv_04.im.abs() < 1e-13,
        "2p vertex <0,4|dΓ(V)|0,0> must equal sqrt(3), got {dv_04}"
    );
    assert!(
        dv_44.norm() < 1e-14,
        "2p bare vertex <4,4|dΓ(V)|0,0> must vanish, got {dv_44}"
    );
    let u2_1_44_expected = c_re(2.0) * u1_0[(i1_4, i1_0)] * u1_1[(i1_4, i1_0)];
    let u2_2_44_expected = c_re(2.0) * u1_0[(i1_4, i1_0)] * u1_2[(i1_4, i1_0)]
        + u1_1[(i1_4, i1_0)] * u1_1[(i1_4, i1_0)];
    assert!((u2_1[(i2_44, j2_00)] - u2_1_44_expected).norm() < 1e-13);
    assert!((u2_2[(i2_44, j2_00)] - u2_2_44_expected).norm() < 1e-13);
    println!(
        "2p vertices: <0,4|dG(V)|0,0>={:.8} (sqrt(3)), <4,4|dG(V)|0,0>={:.2e}; finite-t Dyson U2^(1)_{{44,00}} = 2 A1^(0)A1^(1) (err {:.2e})",
        dv_04.re,
        dv_44.norm(),
        (u2_1[(i2_44, j2_00)] - u2_1_44_expected).norm()
    );

    println!(
        "{:<18} {:<7} {:>12} {:>12} {:>11} {:>11} {:>11} {:>11}",
        "2p Channel",
        "lambda",
        "|A_ex(2p)|",
        "|Factorized|",
        "|err_PT1|",
        "|err_PT2|",
        "|err_SIRK|",
        "Cert_hi"
    );
    for &lam in &[0.001, 0.01, 0.05, 0.1, 0.5, 1.0] {
        let h_lam = ScalarMomCont::with_parameters(lam, v_val, 1.0, 1.0).hamiltonian();
        let u1_ex = ((&w1_h0.matrix + &w1_v.matrix * c_re(lam)) * C::new(0.0, -t)).exp();
        let u2_ex = ((&w2_h0.matrix + &w2_v.matrix * c_re(lam)) * C::new(0.0, -t)).exp();
        let (_res, sirk2_state, cert_hi) = sirk_solve_window(&h_lam, &pair_00, &win2, t, 6);

        let a1_00 = u1_ex[(i1_0, i1_0)];
        let a1_04 = u1_ex[(i1_4, i1_0)];

        let channels = [
            ("|0,0> -> |0,0>", j2_00, &pair_00, a1_00 * a1_00),
            (
                "|0,0> -> sym|0,4>",
                i2_04,
                &pair_04,
                c_re(std::f64::consts::SQRT_2) * a1_00 * a1_04,
            ),
            ("|0,0> -> |4,4>", i2_44, &pair_44, a1_04 * a1_04),
        ];

        for (label, row, f_ket, a_fac) in channels {
            let a_ex = u2_ex[(row, j2_00)];
            assert!(
                (a_ex - a_fac).norm() < 1e-13,
                "2p factorization failed on {label} lam={lam}: {a_ex} vs {a_fac}"
            );
            let a_pt1 = u2_0[(row, j2_00)] + u2_1[(row, j2_00)] * c_re(lam);
            let a_pt2 = a_pt1 + u2_2[(row, j2_00)] * c_re(lam * lam);
            let a_sirk = joint_inner_product(f_ket, &sirk2_state);
            let e1 = (a_ex - a_pt1).norm();
            let e2 = (a_ex - a_pt2).norm();
            let e_sirk = (a_ex - a_sirk).norm();
            if row == j2_00 {
                assert!(e_sirk <= cert_hi + 1e-14);
            }
            let cert_str = if row == j2_00 {
                format!("{cert_hi:.3e}")
            } else if lam == 1.0 {
                let cert = transition_sirk_certificate(
                    &h_lam,
                    &pair_00,
                    f_ket,
                    &win2,
                    t,
                    10,
                );
                assert!(
                    e_sirk <= cert + 1e-14,
                    "2p {label} lam={lam}: transition SIRK err {e_sirk} > cert {cert}"
                );
                format!("{cert:.3e}")
            } else {
                "-".to_string()
            };
            println!(
                "{:<18} {:<7.3} {:>12.5e} {:>12.5e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11}",
                label,
                lam,
                a_ex.norm(),
                a_fac.norm(),
                e1,
                e2,
                e_sirk,
                cert_str
            );
        }
    }
}

fn run_outer_three_particle_section() {
    println!("=== SECTION D: Outer 3-Particle Dyson Transition Check ===");
    let v_val = 1.0;
    let t = 0.05;
    let win1 = ScalarMomCont::window_labels(4);
    let h0 = ScalarMomCont::with_parameters(0.0, v_val, 1.0, 1.0).hamiltonian();
    let v_op = quartic_perturbation(v_val);
    let w1_h0 = WindowData::build(&h0, &win1);
    let w1_v = WindowData::build(&v_op, &win1);
    assert_eq!(win1.len(), 15);
    let (u1_0, u1_1, u1_2) = van_loan_dyson(&w1_h0.matrix, &w1_v.matrix, t);

    let ket0 = one_particle_ket([0, 0, 0, 0]);
    let ket4 = one_particle_ket([4, 0, 0, 0]);
    let i0 = w1_h0.idx(&ket0);
    let i4 = w1_h0.idx(&ket4);
    let v40 = w1_v.matrix[(i4, i0)];

    let triple_000 = multi_particle_ket(&[([0, 0, 0, 0], 3)]);
    let triple_004 = multi_particle_ket(&[([0, 0, 0, 0], 2), ([4, 0, 0, 0], 1)]);
    let triple_444 = multi_particle_ket(&[([4, 0, 0, 0], 3)]);
    let dv = v_op
        .d_gamma(&triple_000, ActionLimits::default())
        .expect("finite 3p dGamma(V)");
    let amp004 = joint_inner_product(&triple_004, &dv);
    let amp444 = joint_inner_product(&triple_444, &dv);
    let expected004 = c_re(3.0_f64.sqrt()) * v40;
    assert!(
        (amp004 - expected004).norm() < 1e-13,
        "3p vertex <0,0,4|dG(V)|0,0,0> = {amp004}, expected {expected004}"
    );
    assert!(
        amp444.norm() < 1e-13,
        "3p bare vertex <4,4,4|dG(V)|0,0,0> must vanish, got {amp444}"
    );
    println!(
        "3p bare vertices: <0,0,4|dG(V)|0,0,0>={:.8} (sqrt(3)*V40), <4,4,4|dG(V)|0,0,0>={:.2e}",
        amp004.re,
        amp444.norm()
    );

    let a0 = u1_0[(i4, i0)];
    let a1 = u1_1[(i4, i0)];
    let a2 = u1_2[(i4, i0)];
    let c0 = a0 * a0 * a0;
    let c1 = c_re(3.0) * a0 * a0 * a1;
    let c2 = c_re(3.0) * a0 * a0 * a2 + c_re(3.0) * a0 * a1 * a1;
    println!(
        "3p Dyson coefficients |0,0,0> -> |4,4,4>: U3^(0)={:.8}, U3^(1)=3 A0^2 A1={:.8e}, U3^(2)=3 A0^2 A2+3 A0 A1^2={:.8e}",
        c0.norm(),
        c1.norm(),
        c2.norm()
    );
    assert!(c1.norm() > 1e-12, "3p first-order Dyson coefficient vanished");
    assert!(c2.norm() > 1e-12, "3p second-order Dyson coefficient vanished");
    for &lam in &[0.001, 0.01, 0.1, 1.0] {
        let h = &w1_h0.matrix + &w1_v.matrix * c_re(lam);
        let u = (h * C::new(0.0, -t)).exp();
        let a_ex = u[(i4, i0)];
        let exact3 = a_ex * a_ex * a_ex;
        let series = c0 + c_re(lam) * c1 + c_re(lam * lam) * c2;
        let gap = (exact3 - series).norm();
        println!(
            "3p exact=(A1(lam))^3 lam={lam:<6}: |A3_exact|={:.8e} |A3_PT2|={:.8e} gap={:.3e}",
            exact3.norm(),
            series.norm(),
            gap
        );
        if lam == 0.001 {
            assert!(
                gap < 1e-10,
                "3p PT2 must be accurate at lam=0.001: gap {gap:e}"
            );
        }
    }
    println!();
}

fn main() {
    run_commutator_section();
    run_inner_perturbation_vs_sirk();
    run_outer_two_particle_section();
    run_outer_three_particle_section();
}
