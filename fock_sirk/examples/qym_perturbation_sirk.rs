//! Low-`g` perturbation theory vs non-perturbative Hashimoto–SIRK for the
//! finite Weyl-gauge Yang–Mills cell `weyl_expression(g)` (`YN1`).
//!
//! Run with:
//!   cargo run --release -p fock_sirk --example qym_perturbation_sirk

#![allow(clippy::type_complexity)]

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, joint_inner_product,
    joint_norm, solve_joint_sirk,
};
use fock_sirk::qym_certificate::weyl_expression;
use fock_sirk::sm_defect::amplitude_interval_terms;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, InnerLadder, JointInnerBasis, JointOuterBasis, NestedVector,
};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn c_re(x: f64) -> C {
    C::new(x, 0.0)
}

fn coord(mode: u32) -> InnerExpr {
    let inv = C::from(1.0 / 2.0_f64.sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(inv),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(inv),
    ])
}

fn mom(mode: u32) -> InnerExpr {
    let inv = C::new(0.0, 1.0 / 2.0_f64.sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(inv),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(-inv),
    ])
}

fn product(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    InnerExpr::Product(vec![a.clone(), b.clone()])
}

fn inner_commutator(a: &InnerExpr, b: &InnerExpr) -> InnerExpr {
    InnerExpr::Sum(vec![
        product(a, b),
        product(b, a).scaled(c_re(-1.0)),
    ])
}

/// Exact split `weyl_expression(g) = h0 + g V3 + g² V4`.
fn weyl_parts() -> (InnerExpr, InnerExpr, InnerExpr) {
    let a0 = coord(0);
    let a1 = coord(1);
    let p0 = mom(0);
    let p1 = mom(1);
    let d = InnerExpr::Sum(vec![a0.clone(), a1.clone().scaled(c_re(-1.0))]);
    let p = product(&a0, &a1);
    let half = c_re(0.5);
    let h0 = InnerExpr::Sum(vec![
        product(&p0, &p0).scaled(half),
        product(&p1, &p1).scaled(half),
        product(&d, &d).scaled(half),
    ]);
    let v3 = product(&d, &p).scaled(half);
    let v4 = product(&p, &p).scaled(c_re(0.125));
    (h0, v3, v4)
}

fn inner_label(n0: u32, n1: u32) -> JointInnerBasis {
    JointInnerBasis::new([(0, n0), (1, n1)], []).expect("valid bosonic inner basis")
}

fn inner_label3(n0: u32, n1: u32, n2: u32) -> JointInnerBasis {
    JointInnerBasis::new([(0, n0), (1, n1), (2, n2)], []).expect("valid 3-mode basis")
}

fn outer_label(inner: JointInnerBasis) -> JointOuterBasis {
    JointOuterBasis::bosonic([(inner, 1)]).expect("valid outer one-particle label")
}

fn outer_first(n0: u32, n1: u32) -> JointOuterBasis {
    outer_label(inner_label(n0, n1))
}

fn one_particle(n0: u32, n1: u32) -> NestedVector {
    NestedVector::from([(outer_first(n0, n1), c_re(1.0))])
}

fn multi_particle_terms(terms: &[(JointInnerBasis, u32)]) -> NestedVector {
    let outer = JointOuterBasis::bosonic(terms.iter().map(|(b, m)| (b.clone(), *m)))
        .expect("valid bosonic multi-particle label");
    NestedVector::from([(outer, c_re(1.0))])
}

fn vector_diff(a: &NestedVector, b: &NestedVector) -> NestedVector {
    let mut out = a.clone();
    for (k, &v) in b {
        *out.entry(k.clone()).or_default() -= v;
    }
    out
}

fn window(cutoff: u32) -> BTreeSet<JointOuterBasis> {
    let mut out = BTreeSet::new();
    for n0 in 0..=cutoff {
        for n1 in 0..=cutoff - n0 {
            out.insert(outer_first(n0, n1));
        }
    }
    out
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
        let limits = ActionLimits::default();
        for (j, basis) in labels.iter().enumerate() {
            let image = expr
                .d_gamma(&NestedVector::from([(basis.clone(), c_re(1.0))]), limits)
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

/// Van Loan 3n×3n block exponential for `h0 + g V3 + g² V4`, returning the
/// coefficients `U0, U1, U2` of `g^0, g^1, g^2` in `exp(-it H(g))`.
fn van_loan_dyson_quadratic(
    h0: &DMatrix<C>,
    v3: &DMatrix<C>,
    v4: &DMatrix<C>,
    t: f64,
) -> (DMatrix<C>, DMatrix<C>, DMatrix<C>) {
    let n = h0.nrows();
    assert_eq!(h0.ncols(), n);
    assert_eq!(v3.shape(), (n, n));
    assert_eq!(v4.shape(), (n, n));
    let mut big = DMatrix::<C>::zeros(3 * n, 3 * n);
    let factor = C::new(0.0, -t);
    for r in 0..n {
        for c in 0..n {
            let h0_rc = factor * h0[(r, c)];
            for block in 0..3 {
                big[(block * n + r, block * n + c)] = h0_rc;
            }
            let v3_rc = factor * v3[(r, c)];
            big[(r, n + c)] += v3_rc;
            big[(n + r, 2 * n + c)] += v3_rc;
            big[(r, 2 * n + c)] += factor * v4[(r, c)];
        }
    }
    let exp_big = big.exp();
    let u0 = exp_big.view((0, 0), (n, n)).into_owned();
    let u1 = exp_big.view((0, n), (n, n)).into_owned();
    let u2 = exp_big.view((0, 2 * n), (n, n)).into_owned();
    (u0, u1, u2)
}

fn run_commutator_section() {
    println!("=== SECTION A: Inner-to-Outer Commutators and Product Mismatch ===");
    let limits = ActionLimits::default();
    let (h0, v3, v4) = weyl_parts();
    let states: Vec<(&str, NestedVector)> = vec![
        ("1p |0,0>", one_particle(0, 0)),
        ("1p |1,0>", one_particle(1, 0)),
        (
            "2p |0,0>^2",
            multi_particle_terms(&[(inner_label(0, 0), 2)]),
        ),
        (
            "2p sym|0,0;2,0>",
            multi_particle_terms(&[(inner_label(0, 0), 1), (inner_label(2, 0), 1)]),
        ),
        (
            "2p |1,0>^2",
            multi_particle_terms(&[(inner_label(1, 0), 2)]),
        ),
        (
            "3p |0,0>^3",
            multi_particle_terms(&[(inner_label(0, 0), 3)]),
        ),
    ];
    let products = [
        ("V3", v3.clone(), inner_commutator(&h0, &v3)),
        ("V4", v4.clone(), inner_commutator(&h0, &v4)),
    ];
    for (name, psi) in &states {
        let g0 = h0.d_gamma(psi, limits).expect("dGamma(h0)");
        for (vname, v_op, comm) in &products {
            let gv = v_op.d_gamma(psi, limits).expect("dGamma(V)");
            let g0_gv = h0.d_gamma(&gv, limits).expect("dGamma(h0)dGamma(V)");
            let gv_g0 = v_op.d_gamma(&g0, limits).expect("dGamma(V)dGamma(h0)");
            let comm_lhs = vector_diff(&g0_gv, &gv_g0);
            let comm_rhs = comm.d_gamma(psi, limits).expect("dGamma([h0,V])");
            let comm_err = joint_norm(&vector_diff(&comm_lhs, &comm_rhs));
            let prod_expr = product(&h0, v_op);
            let prod_rhs = prod_expr.d_gamma(psi, limits).expect("dGamma(h0 V)");
            let prod_err = joint_norm(&vector_diff(&g0_gv, &prod_rhs));
            println!(
                "{name:<20} {vname}: comm={comm_err:.3e} product_mismatch={prod_err:.6e}"
            );
            assert!(comm_err < 1e-12, "{name}/{vname}: commutator defect {comm_err}");
            if name.starts_with("1p") {
                assert!(prod_err < 1e-12, "{name}/{vname}: 1p product must factor");
            } else {
                assert!(
                    prod_err > 1e-3,
                    "{name}/{vname}: dGamma product must differ on multiparticle states"
                );
            }
        }
    }

    // Three-mode angular-momentum toy gauge algebra:
    // L_a = ε_{abc} q_b p_c, [L_a, L_b] = i ε_{abc} L_c.
    let q = |m| coord(m);
    let p = |m| mom(m);
    let l_gen = |b: u32, c: u32, cb: u32, cc: u32| {
        InnerExpr::Sum(vec![
            product(&q(b), &p(c)),
            product(&q(cb), &p(cc)).scaled(c_re(-1.0)),
        ])
    };
    let l = [
        l_gen(1, 2, 2, 1),
        l_gen(2, 0, 0, 2),
        l_gen(0, 1, 1, 0),
    ];
    let eps = |a: usize, b: usize| -> (usize, i8) {
        match (a, b) {
            (0, 1) => (2, 1),
            (1, 0) => (2, -1),
            (1, 2) => (0, 1),
            (2, 1) => (0, -1),
            (2, 0) => (1, 1),
            (0, 2) => (1, -1),
            _ => panic!("distinct generators required"),
        }
    };
    let three_states: Vec<(&str, NestedVector)> = vec![
        ("3p1 |0,0,0>", {
            let outer = outer_label(inner_label3(0, 0, 0));
            NestedVector::from([(outer, c_re(1.0))])
        }),
        ("3p1 |2,0,0>", {
            let outer = outer_label(inner_label3(2, 0, 0));
            NestedVector::from([(outer, c_re(1.0))])
        }),
        ("3p2 |0;2,0,0>", {
            let outer = JointOuterBasis::bosonic([
                (inner_label3(0, 0, 0), 1),
                (inner_label3(2, 0, 0), 1),
            ])
            .unwrap();
            NestedVector::from([(outer, c_re(1.0))])
        }),
        ("3p2 |2,0,0>^2", {
            let outer = JointOuterBasis::bosonic([(inner_label3(2, 0, 0), 2)]).unwrap();
            NestedVector::from([(outer, c_re(1.0))])
        }),
    ];
    for (sname, psi) in &three_states {
        for a in 0..3 {
            for b in 0..3 {
                if a == b {
                    continue;
                }
                let (c, sign) = eps(a, b);
                let la = l[a].d_gamma(psi, limits).expect("L_a psi");
                let lb = l[b].d_gamma(psi, limits).expect("L_b psi");
                let la_lb = l[a].d_gamma(&lb, limits).expect("L_a L_b psi");
                let lb_la = l[b].d_gamma(&la, limits).expect("L_b L_a psi");
                let lhs = vector_diff(&la_lb, &lb_la);
                let lc = l[c].d_gamma(psi, limits).expect("L_c psi");
                let factor = if sign > 0 { C::i() } else { -C::i() };
                let mut rhs = NestedVector::new();
                for (key, value) in &lc {
                    rhs.insert(key.clone(), factor * value);
                }
                let diff = vector_diff(&lhs, &rhs);
                let err = joint_norm(&diff);
                println!("{sname:<14} [L{a},L{b}]={err:.3e}");
                assert!(err < 1e-12, "{sname}: [L{a},L{b}] defect {err}");
            }
        }
    }
    println!();
}

fn run_perturbation_vs_sirk() {
    println!("=== SECTION B: Van Loan PT0/PT1/PT2 Scaling and SIRK Crossover ===");
    let t = 0.05_f64;
    let cutoff = 4_u32;
    let win = window(cutoff);
    let labels: Vec<_> = win.iter().cloned().collect();
    let (h0, v3, v4) = weyl_parts();
    let w0 = WindowData::build(&h0, &win);
    let w3 = WindowData::build(&v3, &win);
    let w4 = WindowData::build(&v4, &win);

    // Verify exact split h0 + g V3 + g² V4 = weyl_expression(g).
    for g in [0.0, 0.001, 0.1, 1.0, 2.0] {
        let test = WindowData::build(&weyl_expression(g), &win);
        let split = &w0.matrix
            + &w3.matrix * c_re(g)
            + &w4.matrix * c_re(g * g);
        let err = (&test.matrix - split).norm();
        assert!(err < 1e-13, "weyl split error at g={g}: {err}");
    }

    let (u0, u1, u2) = van_loan_dyson_quadratic(&w0.matrix, &w3.matrix, &w4.matrix, t);
    let mut errs = Vec::new();
    for g in [0.001_f64, 0.01] {
        let h_mat = &w0.matrix
            + &w3.matrix * c_re(g)
            + &w4.matrix * c_re(g * g);
        let exact = (&h_mat * C::new(0.0, -t)).exp();
        let pt0 = u0.clone();
        let pt1 = &u0 + &u1 * c_re(g);
        let pt2 = &pt1 + &u2 * c_re(g * g);
        let e0 = (&exact - &pt0).norm();
        let e1 = (&exact - &pt1).norm();
        let e2 = (&exact - &pt2).norm();
        println!("g={g:<7} PT0={e0:.3e} PT1={e1:.3e} PT2={e2:.3e}");
        errs.push((e0, e1, e2));
    }
    let r0 = errs[1].0 / errs[0].0;
    let r1 = errs[1].1 / errs[0].1;
    let r2 = errs[1].2 / errs[0].2;
    println!("Scaling 0.01/0.001: PT0={r0:.2}x PT1={r1:.2}x PT2={r2:.2}x");
    assert!((r0 - 10.0).abs() < 1.0, "PT0 ratio {r0}");
    assert!((r1 - 100.0).abs() < 10.0, "PT1 ratio {r1}");
    assert!((r2 - 1000.0).abs() < 150.0, "PT2 ratio {r2}");

    let initial = one_particle(0, 0);
    let j0 = w0.idx(&initial);
    let shifts = hashimoto_unitary_shifts(t, 600.0 * t, 50.0 * t, 6).expect("valid shifts");
    let mut last_pair = (0.0_f64, 0.0_f64);
    for g in [0.001_f64, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0] {
        let h_mat = &w0.matrix
            + &w3.matrix * c_re(g)
            + &w4.matrix * c_re(g * g);
        let exact = (&h_mat * C::new(0.0, -t)).exp();
        let a_exact = exact[(j0, j0)];
        let pt1 = (&u0 + &u1 * c_re(g))[(j0, j0)];
        let pt2 = (&u0 + &u1 * c_re(g) + &u2 * c_re(g * g))[(j0, j0)];
        let e_pt1 = (a_exact - pt1).norm();
        let e_pt2 = (a_exact - pt2).norm();

        let h = weyl_expression(g);
        let opts = JointSirkOptions {
            basis_window: Some(win.clone()),
            method: JointKrylovMethod::ShiftInvert {
                relative_tolerance: 1e-13,
                max_iterations: 64,
            },
            ..Default::default()
        };
        let res = solve_joint_sirk(&h, &initial, &shifts, &opts).expect("SIRK solve");
        let coeffs = res.time_evolve(t).expect("time_evolve");
        let state = res.reconstruct(&coeffs).expect("reconstruct");
        let a_sirk = joint_inner_product(&initial, &state);
        let e_sirk = (a_exact - a_sirk).norm();
        let terms = amplitude_interval_terms(
            &res.orthonormal_basis,
            &res.orthonormal_images,
            &res.function_generator,
            &initial,
            t,
            &res.shift_solve_error_bounds,
            res.neumann_shift_margin,
        );
        let cert_hi = terms.amplitude_bound.hi;
        assert!(
            e_sirk <= cert_hi + 1e-13,
            "g={g}: SIRK amplitude error {e_sirk} exceeds cert_hi {cert_hi}"
        );
        println!(
            "g={g:<7} |A_ex|={:.6e} err_PT1={e_pt1:.3e} err_PT2={e_pt2:.3e} err_SIRK={e_sirk:.3e} cert_hi={cert_hi:.3e}",
            a_exact.norm()
        );
        last_pair = (e_sirk, e_pt2);
    }
    assert!(
        last_pair.0 < last_pair.1,
        "at g=2 SIRK ({:.3e}) should beat PT2 ({:.3e})",
        last_pair.0,
        last_pair.1
    );
    let _ = labels;
    println!();
}

fn run_two_particle_factorization() {
    println!("=== SECTION C: Two-Particle Outer Factorization U2 = Sym²(U1) ===");
    let t = 0.05_f64;
    let cutoff = 2_u32;
    let g = 0.7_f64;
    let win1 = window(cutoff);
    let singles: Vec<JointInnerBasis> = {
        let mut out = Vec::new();
        for n0 in 0..=cutoff {
            for n1 in 0..=cutoff - n0 {
                out.push(inner_label(n0, n1));
            }
        }
        out
    };
    let single_outer: Vec<JointOuterBasis> =
        singles.iter().cloned().map(outer_label).collect();
    let h = weyl_expression(g);
    let limits = ActionLimits::default();
    let n1 = single_outer.len();
    let mut u1_mat = DMatrix::<C>::zeros(n1, n1);
    for (j, basis) in single_outer.iter().enumerate() {
        let image = h
            .d_gamma(&NestedVector::from([(basis.clone(), c_re(1.0))]), limits)
            .expect("finite d_gamma");
        for (i, target) in single_outer.iter().enumerate() {
            u1_mat[(i, j)] = image.get(target).copied().unwrap_or_default();
        }
    }
    let u1 = (&u1_mat * C::new(0.0, -t)).exp();

    // Symmetric two-particle window labels indexed by pairs `a <= b`.
    let mut pair_index: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut pair_labels: Vec<JointOuterBasis> = Vec::new();
    for a in 0..n1 {
        for b in a..n1 {
            let label = if a == b {
                JointOuterBasis::bosonic([(singles[a].clone(), 2)]).unwrap()
            } else {
                JointOuterBasis::bosonic([
                    (singles[a].clone(), 1),
                    (singles[b].clone(), 1),
                ])
                .unwrap()
            };
            pair_index.insert((a, b), pair_labels.len());
            pair_labels.push(label);
        }
    }
    let win2: BTreeSet<JointOuterBasis> = pair_labels.iter().cloned().collect();
    let w2 = WindowData::build(&h, &win2);
    let u2 = (&w2.matrix * C::new(0.0, -t)).exp();

    let norm2 = |a: usize, b: usize| -> f64 {
        if a == b { 2.0 } else { std::f64::consts::SQRT_2 }
    };
    let mut lifted = DMatrix::<C>::zeros(pair_labels.len(), pair_labels.len());
    for (&(i, j), &col_pair) in &pair_index {
        let col = w2.index[&pair_labels[col_pair]];
        for p in 0..n1 {
            for q in p..n1 {
                let row_pair = pair_index[&(p, q)];
                let row = w2.index[&pair_labels[row_pair]];
                let sum = u1[(p, i)] * u1[(q, j)] + u1[(p, j)] * u1[(q, i)];
                let scale = 2.0 / (norm2(i, j) * norm2(p, q));
                lifted[(row, col)] += sum * c_re(scale);
            }
        }
    }
    let err = (&u2 - &lifted).norm();
    let scale = u2.norm().max(1.0);
    println!("||U2 - Sym²(U1)||_F = {err:.3e} (relative {:.3e})", err / scale);
    assert!(err < 1e-12, "two-particle factorization defect {err}");
    let _ = win1;
    println!();
}

fn main() {
    run_commutator_section();
    run_perturbation_vs_sirk();
    run_two_particle_factorization();
}
