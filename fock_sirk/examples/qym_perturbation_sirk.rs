//! Low-coupling perturbation theory vs non-perturbative Hashimoto–SIRK for the
//! continuous-momentum QYM benchmarks (`weyl_expression` and the three-profile
//! `qym_magnetic_packet`), plus inner-to-outer commutator checks.
//!
//! Run with:
//!   cargo run --release -p fock_sirk --example qym_perturbation_sirk

#![allow(clippy::type_complexity)]

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkResult, hashimoto_unitary_shifts, joint_inner_product, joint_norm,
    solve_joint_sirk,
};
use fock_sirk::qym_certificate::weyl_expression;
use fock_sirk::sm_defect::amplitude_interval_terms;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::yang_mills_momentum::YangMillsMomCont;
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
    .expect("valid inner basis")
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

fn expr_diff(a: InnerExpr, b: InnerExpr) -> InnerExpr {
    sum(vec![a, scaled(b, -1.0)])
}

fn eps3(a: usize, b: usize, c: usize) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// Packet model (same fixture as tests/qym_magnetic_packet.rs).
// ---------------------------------------------------------------------------
struct Packet {
    entry: f64,
    profile_metric: [f64; 3],
    curl_norm_squared: [f64; 3],
    wall_12_13: [f64; 2],
}

impl Packet {
    fn reference() -> Self {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../docs/fixtures/qym_magnetic_packet.json"))
                .expect("packet fixture");
        let coeff = &fixture["packet_action"];
        Self {
            entry: fixture["entry_decimal"]
                .as_str()
                .expect("entry_decimal")
                .parse()
                .expect("entry"),
            profile_metric: serde_json::from_value(coeff["profile_metric"].clone()).unwrap(),
            curl_norm_squared: serde_json::from_value(coeff["curl_norm_squared"].clone()).unwrap(),
            wall_12_13: serde_json::from_value(coeff["wall_12_13"].clone()).unwrap(),
        }
    }

    fn h0(&self) -> InnerExpr {
        let mut terms = Vec::new();
        for mode in 0..3usize {
            let q = InnerExpr::coordinate(mode as u32);
            let p = InnerExpr::momentum(mode as u32);
            terms.push(scaled(
                product(vec![p.clone(), p]),
                0.5 / self.profile_metric[mode],
            ));
            terms.push(scaled(
                product(vec![q.clone(), q]),
                0.5 * self.curl_norm_squared[mode],
            ));
        }
        sum(terms)
    }

    fn v3(&self) -> InnerExpr {
        let words = [0u32, 1, 2].map(InnerExpr::coordinate);
        scaled(product(words.to_vec()), self.entry)
    }

    fn v4(&self) -> InnerExpr {
        let mut terms = Vec::new();
        for (index, &wall) in self.wall_12_13.iter().enumerate() {
            let other = (index + 1) as u32;
            let q0 = InnerExpr::coordinate(0);
            let qo = InnerExpr::coordinate(other);
            terms.push(scaled(
                product(vec![q0.clone(), q0, qo.clone(), qo]),
                0.5 * wall,
            ));
        }
        sum(terms)
    }

    fn hamiltonian(&self, g: f64) -> InnerExpr {
        sum(vec![
            self.h0(),
            scaled(self.v3(), g),
            scaled(self.v4(), g * g),
        ])
    }
}

/// Normalized Weyl-gauge field `A = (a†+a)/√2`.
fn normalized_a(mode: u32) -> InnerExpr {
    scaled(InnerExpr::coordinate(mode), 1.0 / 2.0_f64.sqrt())
}

/// Weyl `h(g) = h0 + g V3 + g² V4` with `B = (A0−A1) + (g/2)A0A1`.
fn weyl_split() -> (InnerExpr, InnerExpr, InnerExpr) {
    let h0 = weyl_expression(0.0);
    let a0 = normalized_a(0);
    let a1 = normalized_a(1);
    let difference = sum(vec![a0.clone(), scaled(a1.clone(), -1.0)]);
    let v3 = scaled(product(vec![difference, a0.clone(), a1.clone()]), 0.5);
    let v4 = scaled(
        product(vec![a0.clone(), a0.clone(), a1.clone(), a1.clone()]),
        0.125,
    );
    (h0, v3, v4)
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

    fn idx(&self, ket: &NestedVector) -> usize {
        assert_eq!(ket.len(), 1);
        let (lbl, amp) = ket.iter().next().unwrap();
        assert!((amp - c_re(1.0)).norm() < 1e-14);
        self.index[lbl]
    }
}

fn weyl_window(cutoff: u32) -> Vec<JointOuterBasis> {
    let mut labels = Vec::new();
    for n0 in 0..=cutoff {
        for n1 in 0..=cutoff - n0 {
            labels.push(one_particle_ket(&[n0, n1, 0]));
        }
    }
    labels
        .into_iter()
        .map(|ket| ket.keys().next().unwrap().clone())
        .collect()
}

fn packet_window(cutoff: u32) -> Vec<JointOuterBasis> {
    let mut labels = Vec::new();
    for x in 0..=cutoff {
        for y in 0..=cutoff - x {
            for z in 0..=cutoff - x - y {
                labels.push(one_particle_ket(&[x, y, z]));
            }
        }
    }
    labels
        .into_iter()
        .map(|ket| ket.keys().next().unwrap().clone())
        .collect()
}

/// Exact quadratic-in-g Dyson blocks via Van Loan's 3n×3n block exponential:
/// `exp(-it [H0 V3 V4; 0 H0 V3; 0 0 H0])`.
fn van_loan_quadratic(
    h0: &DMatrix<C>,
    v3: &DMatrix<C>,
    v4: &DMatrix<C>,
    t: f64,
) -> (DMatrix<C>, DMatrix<C>, DMatrix<C>) {
    let n = h0.nrows();
    assert_eq!(h0.ncols(), n);
    assert_eq!(v3.nrows(), n);
    assert_eq!(v3.ncols(), n);
    assert_eq!(v4.nrows(), n);
    assert_eq!(v4.ncols(), n);
    let mut big = DMatrix::<C>::zeros(3 * n, 3 * n);
    let factor = C::new(0.0, -t);
    for r in 0..n {
        for c in 0..n {
            let a = factor * h0[(r, c)];
            let b = factor * v3[(r, c)];
            let q = factor * v4[(r, c)];
            big[(r, c)] = a;
            big[(n + r, n + c)] = a;
            big[(2 * n + r, 2 * n + c)] = a;
            big[(r, n + c)] = b;
            big[(n + r, 2 * n + c)] = b;
            big[(r, 2 * n + c)] = q;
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
    m: usize,
    budget: f64,
    spacing: f64,
) -> (JointSirkResult, NestedVector, f64) {
    let set: BTreeSet<JointOuterBasis> = window.iter().cloned().collect();
    let shifts = hashimoto_unitary_shifts(t, budget * t, spacing * t, m).expect("valid shifts");
    let opts = fock_sirk::joint_sirk::JointSirkOptions {
        basis_window: Some(set),
        gram_relative_tolerance: 1e-15,
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 256,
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

fn fock_test_states() -> Vec<(&'static str, NestedVector)> {
    vec![
        ("1p |000>", one_particle_ket(&[0, 0, 0])),
        ("1p |100>", one_particle_ket(&[1, 0, 0])),
        ("2p |000>^2", multi_particle_ket(&[(&[0, 0, 0], 2)])),
        (
            "2p |100,010>",
            multi_particle_ket(&[(&[1, 0, 0], 1), (&[0, 1, 0], 1)]),
        ),
        ("2p |100>^2", multi_particle_ket(&[(&[1, 0, 0], 2)])),
        ("3p |000>^3", multi_particle_ket(&[(&[0, 0, 0], 3)])),
        (
            "3p |100^2,000>",
            multi_particle_ket(&[(&[1, 0, 0], 2), (&[0, 0, 0], 1)]),
        ),
    ]
}

fn run_commutator_section() {
    println!("=== SECTION A: QYM Inner-to-Outer Commutators and Product Mismatch ===");
    let limits = ActionLimits::default();
    let (weyl_h0, weyl_v3, weyl_v4) = weyl_split();
    let packet = Packet::reference();
    let packet_h0 = packet.h0();
    let packet_v3 = packet.v3();
    let packet_v4 = packet.v4();
    let g = 0.5;
    let weyl_full = weyl_expression(g);
    let weyl_window = weyl_window(4);
    let w_h0 = WindowData::build(&weyl_h0, &weyl_window);
    let w_v3 = WindowData::build(&weyl_v3, &weyl_window);
    let w_v4 = WindowData::build(&weyl_v4, &weyl_window);
    let w_full = WindowData::build(&weyl_full, &weyl_window);
    let split_err = (&w_full.matrix
        - (&w_h0.matrix + &w_v3.matrix * c_re(g) + &w_v4.matrix * c_re(g * g)))
    .norm();
    assert!(
        split_err < 1e-12,
        "weyl split h0 + g V3 + g² V4 error {split_err}"
    );
    let p_window = packet_window(3);
    let p_h0 = WindowData::build(&packet_h0, &p_window);
    let p_v3 = WindowData::build(&packet_v3, &p_window);
    let p_v4 = WindowData::build(&packet_v4, &p_window);
    let p_full = WindowData::build(&packet.hamiltonian(g), &p_window);
    let p_split_err = (&p_full.matrix
        - (&p_h0.matrix + &p_v3.matrix * c_re(g) + &p_v4.matrix * c_re(g * g)))
    .norm();
    assert!(p_split_err < 1e-12, "packet split error {p_split_err}");
    let ym_model = YangMillsMomCont::unit();
    let ym_window: Vec<JointOuterBasis> = YangMillsMomCont::window_labels(2).into_iter().collect();
    let ym_h0 = YangMillsMomCont::free_maxwell().hamiltonian();
    let ym_v4 = expr_diff(ym_model.hamiltonian(), ym_h0.clone());
    let ym_probe = WindowData::build(&ym_h0, &ym_window);
    let ym_probe_v4 = WindowData::build(&ym_v4, &ym_window);
    let ym_full = WindowData::build(
        &YangMillsMomCont::with_coupling(g).hamiltonian(),
        &ym_window,
    );
    let ym_split_err =
        (&ym_full.matrix - (&ym_probe.matrix + &ym_probe_v4.matrix * c_re(g * g))).norm();
    assert!(ym_split_err < 1e-11, "YangMills split error {ym_split_err}");
    println!(
        "split checks: ||weyl(g)-(h0+gV3+g²V4)||={split_err:.2e}, packet={p_split_err:.2e}, yang_mills={ym_split_err:.2e}"
    );

    let models: [(&str, &InnerExpr, &InnerExpr, &InnerExpr); 2] = [
        ("weyl_expression", &weyl_h0, &weyl_v3, &weyl_v4),
        ("qym_magnetic_packet", &packet_h0, &packet_v3, &packet_v4),
    ];
    let states = fock_test_states();
    for (name, h0, v3, v4) in models {
        for (vname, v) in [("V3", v3), ("V4", v4)] {
            let comm = inner_commutator(h0, v);
            let prod_h0_v = product(vec![h0.clone(), v.clone()]);
            let mut max_comm = 0.0_f64;
            let mut max_nested = 0.0_f64;
            let mut max_prod = 0.0_f64;
            let mut multi_prod_min = f64::INFINITY;
            for (sname, psi) in &states {
                let gv = v.d_gamma(psi, limits).expect("finite dΓ(V)");
                let g0 = h0.d_gamma(psi, limits).expect("finite dΓ(h0)");
                let g0_gv = h0.d_gamma(&gv, limits).expect("finite dΓ(h0)dΓ(V)");
                let gv_g0 = v.d_gamma(&g0, limits).expect("finite dΓ(V)dΓ(h0)");
                let lhs = vector_diff(&g0_gv, &gv_g0);
                let rhs = comm.d_gamma(psi, limits).expect("finite dΓ([h0,V])");
                let err = joint_norm(&vector_diff(&lhs, &rhs));
                max_comm = max_comm.max(err);
                assert!(err < 1e-12, "{name} [h0,{vname}] {sname}: {err}");

                let prod_rhs = prod_h0_v.d_gamma(psi, limits).expect("finite dΓ(h0 V)");
                let prod_err = joint_norm(&vector_diff(&g0_gv, &prod_rhs));
                max_prod = max_prod.max(prod_err);
                if sname.starts_with("2p") || sname.starts_with("3p") {
                    multi_prod_min = multi_prod_min.min(prod_err);
                } else {
                    assert!(
                        prod_err < 1e-12,
                        "{name} {sname} 1p product mismatch {prod_err}"
                    );
                }

                let comm_lhs = h0.d_gamma(&lhs, limits).expect("finite");
                let comm_rhs = comm.d_gamma(&g0, limits).expect("finite");
                let nested_comm = vector_diff(&comm_lhs, &comm_rhs);
                let nested_err = joint_norm(&vector_diff(
                    &nested_comm,
                    &inner_commutator(h0, &comm)
                        .d_gamma(psi, limits)
                        .expect("finite"),
                ));
                max_nested = max_nested.max(nested_err);
            }
            println!(
                "{name} [h0,{vname}]: max comm err={max_comm:.2e}, nested={max_nested:.2e}, max product mismatch={max_prod:.3e}, min multi product mismatch={multi_prod_min:.3e}"
            );
            assert!(max_comm < 1e-12, "{name} [h0,{vname}] comm err {max_comm}");
            assert!(
                multi_prod_min > 1e-3,
                "{name} [h0,{vname}] product mismatch too small: {multi_prod_min}"
            );
        }
    }

    // Physical continuous YangMillsMomCont generators on 1-/2-particle states.
    run_physical_generator_section();
    println!();
}

fn run_physical_generator_section() {
    println!("=== SECTION A2: Continuous YangMillsMomCont Physical Generators ===");
    let limits = ActionLimits::default();
    let apply = |expr: &InnerExpr, state: &NestedVector| -> NestedVector {
        expr.d_gamma(state, limits).expect("finite dΓ action")
    };
    let model = YangMillsMomCont::unit();
    let h = model.hamiltonian();
    let h0 = YangMillsMomCont::free_maxwell().hamiltonian();

    let vacuum = vec![0u32; 12];
    let mut k_pair = vacuum.clone();
    k_pair[0] = 1;
    k_pair[1] = 1;
    let mut a_pair = vacuum.clone();
    a_pair[3] = 1;
    a_pair[7] = 1;

    let one_particle = |occ: &[u32]| -> NestedVector {
        NestedVector::from([(model.one_particle_basis(occ), c_re(1.0))])
    };
    let two_particle = |left: &[u32], right: &[u32]| -> NestedVector {
        let inner_left = model.inner_basis(left).expect("valid inner label");
        let inner_right = model.inner_basis(right).expect("valid inner label");
        let label = JointOuterBasis::bosonic([(inner_left, 1), (inner_right, 1)])
            .expect("bosonic two-particle label");
        NestedVector::from([(label, c_re(1.0))])
    };

    let probes: Vec<(&str, NestedVector)> = vec![
        ("1p |0>", one_particle(&vacuum)),
        ("1p k0k1", one_particle(&k_pair)),
        ("1p A00 A11", one_particle(&a_pair)),
        ("2p |0> k0k1", two_particle(&vacuum, &k_pair)),
        ("2p |0> A00 A11", two_particle(&vacuum, &a_pair)),
        ("2p A00A11^2", two_particle(&a_pair, &a_pair)),
    ];

    let mut max_qh = 0.0_f64;
    let mut max_qh0 = 0.0_f64;
    let mut max_qq = 0.0_f64;
    let mut max_gh0 = 0.0_f64;
    for (sname, psi) in &probes {
        for a in 0..3 {
            let qa = model.color_charge(a);

            let qh_lhs = vector_diff(&apply(&qa, &apply(&h, psi)), &apply(&h, &apply(&qa, psi)));
            let qh_err = joint_norm(&qh_lhs);
            max_qh = max_qh.max(qh_err);
            assert!(qh_err < 1e-9, "{sname} [Q{a}, h_QYM^cont] err {qh_err}");

            let qh0_lhs = vector_diff(&apply(&qa, &apply(&h0, psi)), &apply(&h0, &apply(&qa, psi)));
            let qh0_err = joint_norm(&qh0_lhs);
            max_qh0 = max_qh0.max(qh0_err);
            assert!(qh0_err < 1e-9, "{sname} [Q{a}, h0] err {qh0_err}");

            let ga = model.abelian_gauss(a);
            let gh0_lhs = vector_diff(&apply(&ga, &apply(&h0, psi)), &apply(&h0, &apply(&ga, psi)));
            let gh0_err = joint_norm(&gh0_lhs);
            max_gh0 = max_gh0.max(gh0_err);
            assert!(gh0_err < 1e-9, "{sname} [G{a}^(0), h0] err {gh0_err}");
        }
        for a in 0..3 {
            for b in 0..3 {
                let qa = model.color_charge(a);
                let qb = model.color_charge(b);
                let comm_lhs =
                    vector_diff(&apply(&qa, &apply(&qb, psi)), &apply(&qb, &apply(&qa, psi)));
                let mut rhs = NestedVector::new();
                for c in 0..3u32 {
                    let eps = eps3(a as usize, b as usize, c as usize);
                    if eps == 0.0 {
                        continue;
                    }
                    let image = apply(&model.color_charge(c), psi);
                    for (k, v) in image {
                        *rhs.entry(k).or_default() += C::new(0.0, eps) * v;
                    }
                }
                let err = joint_norm(&vector_diff(&comm_lhs, &rhs));
                max_qq = max_qq.max(err);
                assert!(err < 1e-9, "{sname} [Q{a},Q{b}] err {err}");
            }
        }
    }
    println!(
        "physical generators on 1p/2p states: max [Q,h]={max_qh:.2e}, [Q,h0]={max_qh0:.2e}, [Q,Q]={max_qq:.2e}, [G0,h0]={max_gh0:.2e}"
    );
    assert!(max_qh < 1e-9);
    assert!(max_qh0 < 1e-9);
    assert!(max_qq < 1e-9);
    assert!(max_gh0 < 1e-9);
}

#[allow(clippy::too_many_arguments)]
fn run_perturbation_model(
    name: &str,
    h0: &InnerExpr,
    v3: &InnerExpr,
    v4: &InnerExpr,
    full_h: impl Fn(f64) -> InnerExpr,
    initial: &NestedVector,
    window: &[JointOuterBasis],
    channels: &[(&str, &[u32])],
    scaling_channel: usize,
    expected_ratios: (f64, f64, f64),
    budget: f64,
    spacing: f64,
) {
    println!("=== SECTION B: {name} Dyson Perturbation vs Hashimoto–SIRK (m = 6) ===");
    let t = 0.1;
    let lambdas = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0];
    let w_h0 = WindowData::build(h0, window);
    let w_v3 = WindowData::build(v3, window);
    let w_v4 = WindowData::build(v4, window);
    let j0 = w_h0.idx(initial);
    let channel_idx: Vec<usize> = channels
        .iter()
        .map(|(_, occ)| {
            let ket = one_particle_ket(occ);
            w_h0.idx(&ket)
        })
        .collect();

    let (u0, u1, u2) = van_loan_quadratic(&w_h0.matrix, &w_v3.matrix, &w_v4.matrix, t);

    println!(
        "{:<16} {:<7} {:>11} {:>11} {:>11} {:>11} {:>11} {:>9}",
        "Channel", "g", "|A_exact|", "err_PT0", "err_PT1", "err_PT2", "err_SIRK", "Cert_hi"
    );
    let mut matrix_errors: Vec<(f64, f64, f64)> = Vec::new();
    for &g in &lambdas {
        let h = full_h(g);
        let h_mat = &w_h0.matrix + &w_v3.matrix * c_re(g) + &w_v4.matrix * c_re(g * g);
        let u_exact = (&h_mat * C::new(0.0, -t)).exp();
        let u_pt0 = u0.clone();
        let u_pt1 = &u0 + &u1 * c_re(g);
        let u_pt2 = &u_pt1 + &u2 * c_re(g * g);
        matrix_errors.push((
            (&u_exact - &u_pt0).norm(),
            (&u_exact - &u_pt1).norm(),
            (&u_exact - &u_pt2).norm(),
        ));
        let (_res, sirk_state, cert_hi) =
            sirk_solve_window(&h, initial, window, t, 6, budget, spacing);
        for (ch_idx, (ch_name, occ)) in channels.iter().enumerate() {
            let i_f = channel_idx[ch_idx];
            let f_ket = one_particle_ket(occ);
            let a_ex = u_exact[(i_f, j0)];
            let a_pt0 = u0[(i_f, j0)];
            let a_pt1 = a_pt0 + u1[(i_f, j0)] * c_re(g);
            let a_pt2 = a_pt1 + u2[(i_f, j0)] * c_re(g * g);
            let a_sirk = joint_inner_product(&f_ket, &sirk_state);
            let e0 = (a_ex - a_pt0).norm();
            let e1 = (a_ex - a_pt1).norm();
            let e2 = (a_ex - a_pt2).norm();
            let es = (a_ex - a_sirk).norm();
            if i_f == j0 {
                assert!(
                    es <= cert_hi + 1e-13,
                    "{name} g={g}: SIRK return error {es} > cert_hi {cert_hi}"
                );
            }
            let cert_str = if i_f == j0 {
                format!("{cert_hi:.3e}")
            } else {
                "-".to_string()
            };
            println!(
                "{:<16} {:<7.3} {:>11.4e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} {:>9}",
                ch_name,
                g,
                a_ex.norm(),
                e0,
                e1,
                e2,
                es,
                cert_str
            );
            let _ = (ch_idx, e0, e1, e2);
        }
    }
    let (e0_lo, e1_lo, e2_lo) = matrix_errors[0];
    let (e0_hi, e1_hi, e2_hi) = matrix_errors[1];
    let r0 = e0_hi / e0_lo;
    let r1 = e1_hi / e1_lo;
    let r2 = e2_hi / e2_lo;
    let (exp0, exp1, exp2) = expected_ratios;
    println!(
        "  Matrix Frobenius scaling (g 0.01/0.001): PT0={r0:.2}x (exp {exp0}), PT1={r1:.2}x (exp {exp1}), PT2={r2:.2}x (exp {exp2}); channel {} shown above",
        channels[scaling_channel].0
    );
    assert!(
        (r0 - exp0).abs() < 1.5_f64.max(0.05 * exp0),
        "{name} PT0 ratio {r0}"
    );
    assert!(
        (r1 - exp1).abs() < 20.0_f64.max(0.05 * exp1),
        "{name} PT1 ratio {r1}"
    );
    assert!(
        (r2 - exp2).abs() < 300.0_f64.max(0.05 * exp2),
        "{name} PT2 ratio {r2}"
    );
    println!();
}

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

/// `Γ(U)` = `U ⊗ U` restricted to the symmetric two-particle basis.
fn gamma_sym2(u: &DMatrix<C>, pairs: &[(usize, usize)]) -> DMatrix<C> {
    let n = pairs.len();
    let mut out = DMatrix::<C>::zeros(n, n);
    for (col, &(i, j)) in pairs.iter().enumerate() {
        for (row, &(k, l)) in pairs.iter().enumerate() {
            out[(row, col)] = if i == j && k == l {
                // <k,k| U⊗U |i,i> = U_ki U_ki
                u[(k, i)] * u[(k, i)]
            } else if i == j && k < l {
                // <k,l|_sym U⊗U |i,i> = √2 U_ki U_li
                c_re(std::f64::consts::SQRT_2) * u[(k, i)] * u[(l, i)]
            } else if i < j && k == l {
                // <k,k| U⊗U |i,j>_sym = √2 U_ki U_kj
                c_re(std::f64::consts::SQRT_2) * u[(k, i)] * u[(k, j)]
            } else {
                // <k,l|_sym U⊗U |i,j>_sym = U_ki U_lj + U_kj U_li
                u[(k, i)] * u[(l, j)] + u[(k, j)] * u[(l, i)]
            };
        }
    }
    out
}

fn run_factorization_model(name: &str, h: &InnerExpr, one_labels: &[JointOuterBasis], t: f64) {
    let (sym_labels, singles) = symmetric_two_particle_labels(one_labels);
    let w1 = WindowData::build(h, one_labels);
    let w2 = WindowData::build(h, &sym_labels);
    let u1 = (&w1.matrix * C::new(0.0, -t)).exp();
    let u2 = (&w2.matrix * C::new(0.0, -t)).exp();

    let single_index: BTreeMap<JointInnerBasis, usize> = singles
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let mut pairs = Vec::new();
    // Reconstruct pair indices in the same (i, j) order as `sym_labels`.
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
            _ => panic!("symmetric two-particle label must have one or two inner entries"),
        }
    }
    let gamma = gamma_sym2(&u1, &pairs);
    let err = (&u2 - &gamma).norm();
    println!(
        "2-particle factorization {name}: ||A2 - Γ(U1)||_F = {err:.3e} (1p dim {}, sym2 dim {})",
        one_labels.len(),
        sym_labels.len()
    );
    assert!(err < 1e-12, "{name} factorization error {err}");
}

fn run_factorization_section() {
    println!("=== SECTION C: 2-Particle Outer Factorization ||A2 - Γ(U1)|| ===");
    let t = 0.05;
    let g = 0.5;
    let weyl_one = weyl_window(2);
    run_factorization_model("weyl_expression(g=0.5)", &weyl_expression(g), &weyl_one, t);
    let packet = Packet::reference();
    let packet_one = packet_window(2);
    run_factorization_model(
        "qym_magnetic_packet(g=0.5)",
        &packet.hamiltonian(g),
        &packet_one,
        t,
    );
    println!();
}

fn main() {
    run_commutator_section();

    // Primary continuous benchmark: direct-Fourier 12-coordinate YangMillsMomCont.
    let ym_model = YangMillsMomCont::unit();
    let ym_h0 = YangMillsMomCont::free_maxwell().hamiltonian();
    let ym_v4 = expr_diff(ym_model.hamiltonian(), ym_h0.clone());
    let ym_zero = sum(vec![]);
    let ym_vacuum = vec![0u32; 12];
    let ym_initial = one_particle_ket(&ym_vacuum);
    let mut ym_kpair = ym_vacuum.clone();
    ym_kpair[0] = 2;
    let mut ym_apair = ym_vacuum.clone();
    ym_apair[3] = 2;
    let ym_channels: [(&str, &[u32]); 3] = [
        ("0->0 (ret)", ym_vacuum.as_slice()),
        ("0->k0^2", ym_kpair.as_slice()),
        ("0->A00^2", ym_apair.as_slice()),
    ];
    let ym_window: Vec<JointOuterBasis> = YangMillsMomCont::window_labels(2).into_iter().collect();
    run_perturbation_model(
        "YangMillsMomCont (12-coord direct Fourier; h0 + g² V4)",
        &ym_h0,
        &ym_zero,
        &ym_v4,
        |g| YangMillsMomCont::with_coupling(g).hamiltonian(),
        &ym_initial,
        &ym_window,
        &ym_channels,
        2,
        (100.0, 100.0, 10000.0),
        40.0,
        4.0,
    );

    // Classical-pullback convolution contrast: 3-profile qym_magnetic_packet.
    let packet = Packet::reference();
    let packet_initial = one_particle_ket(&[0, 0, 0]);
    let packet_channels: [(&str, &[u32]); 3] = [
        ("0->0 (ret)", &[0, 0, 0]),
        ("0->111 (V3)", &[1, 1, 1]),
        ("0->200", &[2, 0, 0]),
    ];
    run_perturbation_model(
        "qym_magnetic_packet (classical-pullback convolution contrast)",
        &packet.h0(),
        &packet.v3(),
        &packet.v4(),
        |g| packet.hamiltonian(g),
        &packet_initial,
        &packet_window(3),
        &packet_channels,
        1,
        (10.0, 100.0, 1000.0),
        40.0,
        4.0,
    );

    // 2-mode comparison cell.
    let (weyl_h0, weyl_v3, weyl_v4) = weyl_split();
    let weyl_initial = one_particle_ket(&[0, 0, 0]);
    let weyl_channels: [(&str, &[u32]); 4] = [
        ("0->0 (ret)", &[0, 0, 0]),
        ("0->20", &[2, 0, 0]),
        ("0->21 (V3)", &[2, 1, 0]),
        ("0->22 (V4)", &[2, 2, 0]),
    ];
    run_perturbation_model(
        "weyl_expression (2-mode comparison cell)",
        &weyl_h0,
        &weyl_v3,
        &weyl_v4,
        weyl_expression,
        &weyl_initial,
        &weyl_window(6),
        &weyl_channels,
        2,
        (10.0, 100.0, 1000.0),
        40.0,
        4.0,
    );

    run_factorization_section();
}
