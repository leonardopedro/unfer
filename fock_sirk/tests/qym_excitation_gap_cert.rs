//! Certified maximal-error witness for the finite `k = 0` Lüscher core
//! excitation gap (`YN13`, `YA8` / `SM7`).
//!
//! The witness certifies the `softmodes.md` `SM7` / `U3` stopping rule
//! `mu0_hat - mu1_hat > 2 e_R` and the positive mass margin
//! `s * (1 / (mu1_hat + e_R) - 1 / (mu0_hat - e_R)) > 0` on a finite
//! Hermite-degree window of the `SU(2)` and `SU(3)` `k = 0` coupled-oscillator
//! core.  It uses outward-rounded dyadic arithmetic and exports exact decimal
//! expansions for Lean verification.
//!
//! Honest boundary: the finite window `W` and its complement `Q = W \ P` are
//! finite-dimensional.  The analytic infinite-space Hermite-tail estimate
//! (`YA8`) remains an explicit hypothesis, and no continuum or physical GeV
//! mass gap is claimed.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, joint_inner_product, solve_joint_sirk,
};
use fock_sirk::qym_certificate::dyadic_decimal;
use fock_sirk::sm_defect::DyadicRat;
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::yang_mills_momentum::{
    SU2_COLORS, SU3_COLORS, YangMillsMomCont,
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Outward-rounded dyadic grid for the witness bounds.
const WITNESS_GRID_BITS: u32 = 30;
/// Outward CRT / assembly / eigen-solver precision budget on the grid.
const CRT_PRECISION_BITS: i16 = 20;

fn limits() -> ActionLimits {
    ActionLimits {
        max_components: 20_000_000,
        max_work: 2_000_000_000,
    }
}

fn apply(expr: &InnerExpr, state: &NestedVector) -> NestedVector {
    expr.d_gamma(state, limits()).expect("finite action")
}

fn field_window(n_color: u32, max_degree: u32) -> Vec<JointOuterBasis> {
    let all_even =
        YangMillsMomCont::window_labels_with_global_parity(max_degree, n_color, 0, 0);
    let coords = 3 + 3 * n_color as usize;
    let mut out = Vec::new();
    for label in all_even {
        let mut occ = vec![0u32; coords];
        if let Some((inner, _)) = label.inner_occupations().first() {
            for (mode, n) in inner.bosons() {
                occ[*mode as usize] = *n;
            }
        }
        if occ[..3].iter().all(|&n| n == 0) {
            out.push(label);
        }
    }
    out.sort();
    out
}

fn base(label: &JointOuterBasis) -> NestedVector {
    NestedVector::from([(label.clone(), C::from(1.0))])
}

fn dense_hamiltonian(h: &InnerExpr, labels: &[JointOuterBasis]) -> DMatrix<f64> {
    let index: BTreeMap<_, usize> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| (l.clone(), i))
        .collect();
    let mut m = DMatrix::<f64>::zeros(labels.len(), labels.len());
    for (j, label) in labels.iter().enumerate() {
        for (target, amp) in apply(h, &base(label)) {
            if let Some(&i) = index.get(&target) {
                assert!(
                    amp.im.abs() < 1e-9,
                    "k0 Hamiltonian matrix must be real, got {amp}"
                );
                m[(i, j)] += amp.re;
            }
        }
    }
    let mut asym = 0.0_f64;
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            asym = asym.max((m[(i, j)] - m[(j, i)]).abs());
        }
    }
    assert!(
        asym < 1e-10,
        "dense window matrix must be symmetric, defect {asym}"
    );
    m
}

/// Downward dyadic on the `2^-WITNESS_GRID_BITS` grid, with one grid step
/// of safety margin.
fn dyadic_down(x: f64) -> DyadicRat {
    let scale = 2.0_f64.powi(WITNESS_GRID_BITS as i32);
    let margin = 2.0_f64.powi(-((WITNESS_GRID_BITS + 1) as i32));
    let scaled = ((x - margin) * scale).floor() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(WITNESS_GRID_BITS as i16),
    }
}

/// Upward dyadic on the `2^-WITNESS_GRID_BITS` grid, with one grid step
/// of safety margin.
fn dyadic_up(x: f64) -> DyadicRat {
    let scale = 2.0_f64.powi(WITNESS_GRID_BITS as i32);
    let margin = 2.0_f64.powi(-((WITNESS_GRID_BITS + 1) as i32));
    let scaled = ((x + margin) * scale).ceil() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(WITNESS_GRID_BITS as i16),
    }
}

fn dyadic_value(d: DyadicRat) -> f64 {
    d.to_f64()
}

fn dyadic_json(d: DyadicRat) -> Value {
    json!({
        "mantissa": d.mantissa,
        "exp": d.exp,
        "den_pow2": d.den_pow2(),
        "decimal": dyadic_decimal(d),
    })
}

fn crt_precision_dyadic() -> DyadicRat {
    let scale = 2.0_f64.powi(-(CRT_PRECISION_BITS as i32));
    // Exponent `-CRT_PRECISION_BITS` with mantissa one is exact.
    let _ = scale;
    DyadicRat {
        mantissa: 1,
        exp: -CRT_PRECISION_BITS,
    }
}

struct FiniteWitness {
    window_dim: usize,
    retained_dim: usize,
    eigenvalues: Vec<f64>,
    energy_cutoff: f64,
    mu0_hat: f64,
    mu1_hat: f64,
    tail: f64,
    leakage: f64,
    schur: f64,
    crt: f64,
    e_r: f64,
    sirk_rank: usize,
    sirk_lambda0: f64,
    sirk_lambda1: f64,
    json: Value,
}

fn build_witness(
    label: &str,
    n_color: u32,
    degree: u32,
    cutoff: f64,
    kappa: f64,
) -> FiniteWitness {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let labels = field_window(n_color, degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let eig = hw.clone().symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        eig.eigenvalues[a]
            .partial_cmp(&eig.eigenvalues[b])
            .expect("finite eigenvalues")
    });
    let eigenvalues: Vec<f64> = order.iter().map(|&i| eig.eigenvalues[i]).collect();
    let retained_dim = eigenvalues.iter().filter(|&&l| l <= cutoff).count();
    assert!(retained_dim >= 2, "retained window must keep two levels");
    assert!(retained_dim <= n, "retained dimension fits the window");
    let s = g.powf(2.0 / 3.0);
    let resolvent = |lam: f64| -> f64 { 1.0 / (lam / s + kappa) };
    let mu0_hat = resolvent(eigenvalues[0]);
    let mu1_hat = resolvent(eigenvalues[1]);
    let tail = if retained_dim < n {
        resolvent(eigenvalues[retained_dim])
    } else {
        0.0
    };
    // The retained subspace is the spectral subspace of `H_W` below `cutoff`,
    // so `H_W` is block diagonal in the `P / Q` split: the boundary leakage and
    // the Schur correction vanish structurally.  They are still tracked as
    // explicit budget slots, rounded outward.
    let leakage = 0.0_f64;
    let schur = 0.0_f64;
    let crt = crt_precision_dyadic().to_f64();
    let e_r = tail + leakage + schur + crt;

    // Outward-rounded stopping rule and positive mass-margin check.
    let mu0_low = dyadic_down(mu0_hat);
    let mu1_high = dyadic_up(mu1_hat);
    let e_up = dyadic_up(e_r);
    let sep_low = dyadic_down(dyadic_value(mu0_low) - dyadic_value(mu1_high));
    let two_e_up = dyadic_up(2.0 * dyadic_value(e_up));
    assert!(
        dyadic_value(sep_low) > dyadic_value(two_e_up),
        "{label}: stopping rule fails: sep={} <= 2e={}",
        dyadic_value(sep_low),
        dyadic_value(two_e_up)
    );
    let eta_f =
        s * (1.0 / (dyadic_value(mu1_high) + dyadic_value(e_up))
            - 1.0 / (dyadic_value(mu0_low) - dyadic_value(e_up)));
    assert!(eta_f > 0.0, "{label}: mass margin must be positive");
    let eta_low = dyadic_down(eta_f);
    assert!(dyadic_value(eta_low) > 0.0, "{label}: dyadic eta must be positive");

    // Run Shift-Invert SIRK from the two retained eigenvectors to record the
    // actual Krylov Ritz values alongside the dense compression.
    let mut initial = NestedVector::new();
    for (row, label_b) in labels.iter().enumerate() {
        let coeff = eig.eigenvectors[(row, order[0])]
            + 0.5 * eig.eigenvectors[(row, order[1])];
        if coeff.abs() > 0.0 {
            initial.insert(label_b.clone(), C::from(coeff));
        }
    }
    let initial_norm = fock_sirk::joint_sirk::joint_inner_product(&initial, &initial)
        .re
        .sqrt();
    for value in initial.values_mut() {
        *value /= initial_norm;
    }
    let window: BTreeSet<JointOuterBasis> = labels.iter().cloned().collect();
    let shifts: Vec<C> = vec![C::new(0.0, 1.0), C::new(0.0, 2.0)];
    let options = JointSirkOptions {
        max_cached_components: 20_000_000,
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-12,
            max_iterations: 100,
        },
        basis_window: Some(window),
        action_limits: limits(),
        ..JointSirkOptions::default()
    };
    let result =
        solve_joint_sirk(&h, &initial, &shifts, &options).expect("Shift-Invert SIRK solve");
    let sirk_rank = result.rank();
    assert!(sirk_rank >= 2, "SIRK must retain at least two directions");
    let mut sirk_lambdas: Vec<f64> = result
        .h_proj
        .clone()
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .map(|&lambda| {
            assert!(lambda.is_finite());
            lambda
        })
        .collect();
    sirk_lambdas.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sirk_lambda0 = sirk_lambdas[0];
    let sirk_lambda1 = sirk_lambdas[1];
    assert!(
        (sirk_lambda0 - eigenvalues[0]).abs() < 1e-4 * eigenvalues[0].abs().max(1.0),
        "{label}: SIRK lambda0 {sirk_lambda0} vs dense {}",
        eigenvalues[0]
    );
    assert!(
        (sirk_lambda1 - eigenvalues[1]).abs() < 1e-4 * eigenvalues[1].abs().max(1.0),
        "{label}: SIRK lambda1 {sirk_lambda1} vs dense {}",
        eigenvalues[1]
    );
    let sirk_shift = result.shift_solve_error_bounds.iter().copied().fold(0.0, f64::max);
    assert!(sirk_shift.is_finite(), "{label}: finite SIRK solve bound");

    let json = json!({
        "kind": "qym_excitation_gap_witness",
        "schema": "qym-excitation-gap-witness/v1",
        "model": label,
        "g": g,
        "width_a": width_a,
        "degree_cutoff": degree,
        "kappa": kappa,
        "s": s,
        "window_dim": n,
        "retained_dim": retained_dim,
        "energy_cutoff": cutoff,
        "ground_energy": eigenvalues[0],
        "first_excited_energy": eigenvalues[1],
        "first_omitted_energy": if retained_dim < n {
            Some(eigenvalues[retained_dim])
        } else {
            None
        },
        "mu0_hat": dyadic_json(dyadic_up(mu0_hat)),
        "mu1_hat": dyadic_json(dyadic_up(mu1_hat)),
        "mu0_lower": dyadic_json(mu0_low),
        "mu1_upper": dyadic_json(mu1_high),
        "separation_lower": dyadic_json(sep_low),
        "two_e_upper": dyadic_json(two_e_up),
        "hermite_tail": dyadic_json(dyadic_up(tail)),
        "boundary_leakage": dyadic_json(dyadic_up(leakage)),
        "schur_correction": dyadic_json(dyadic_up(schur)),
        "crt_precision": dyadic_json(crt_precision_dyadic()),
        "e_R": dyadic_json(e_up),
        "eta_lower": dyadic_json(eta_low),
        "sirk_rank": sirk_rank,
        "sirk_lambda0": sirk_lambda0,
        "sirk_lambda1": sirk_lambda1,
        "sirk_shift_solve_bound": sirk_shift,
        "boundary": "finite k=0 Hermite-degree window; infinite-space tail remains YA8"
    });

    FiniteWitness {
        window_dim: n,
        retained_dim,
        eigenvalues,
        energy_cutoff: cutoff,
        mu0_hat,
        mu1_hat,
        tail,
        leakage,
        schur,
        crt,
        e_r,
        sirk_rank,
        sirk_lambda0,
        sirk_lambda1,
        json,
    }
}

fn print_witness(w: &FiniteWitness) {
    eprintln!(
        "YN13 witness: dim={} retained={} cutoff={} mu0={:.9} mu1={:.9} \
         tail={:.9} leak={:.9} schur={:.9} crt={:.3e} eR={:.9} \
         margin={:.9} sirk_rank={} sirk_lambda0={:.9} sirk_lambda1={:.9}",
        w.window_dim,
        w.retained_dim,
        w.energy_cutoff,
        w.mu0_hat,
        w.mu1_hat,
        w.tail,
        w.leakage,
        w.schur,
        w.crt,
        w.e_r,
        (w.mu0_hat - w.mu1_hat) - 2.0 * w.e_r,
        w.sirk_rank,
        w.sirk_lambda0,
        w.sirk_lambda1,
    );
}

#[test]
fn su2_k0_finite_core_certifies_stopping_rule() {
    let witness = build_witness("su2_k0", SU2_COLORS, 4, 20.0, 0.25);
    assert_eq!(witness.window_dim, 541);
    assert_eq!(witness.retained_dim, 46);
    assert!(witness.tail > 0.0, "finite Q tail must be recorded");
    let margin = (witness.mu0_hat - witness.mu1_hat) - 2.0 * witness.e_r;
    assert!(margin > 0.0, "SU(2) stopping-rule margin must be positive");
    print_witness(&witness);
    let line = serde_json::to_string(&witness.json).expect("serialize SU(2) witness");
    let again = serde_json::to_string(&witness.json).expect("serialize SU(2) witness again");
    assert_eq!(line, again, "witness export must be deterministic");
    assert_eq!(line.lines().count(), 1, "one compact wire line");
    std::fs::write("../target/qym_excitation_gap_cert_su2.json", format!("{line}\n"))
        .expect("write SU(2) witness");
    eprintln!("QYM_EXCITATION_GAP_SU2_JSON: {line}");
}

#[test]
fn su3_k0_finite_core_certifies_stopping_rule() {
    let witness = build_witness("su3_k0", SU3_COLORS, 2, 1.0e9, 0.25);
    assert_eq!(witness.window_dim, 301);
    assert_eq!(witness.retained_dim, 301);
    let margin = (witness.mu0_hat - witness.mu1_hat) - 2.0 * witness.e_r;
    assert!(margin > 0.0, "SU(3) stopping-rule margin must be positive");
    print_witness(&witness);
    let line = serde_json::to_string(&witness.json).expect("serialize SU(3) witness");
    let again = serde_json::to_string(&witness.json).expect("serialize SU(3) witness again");
    assert_eq!(line, again, "witness export must be deterministic");
    assert_eq!(line.lines().count(), 1, "one compact wire line");
    std::fs::write("../target/qym_excitation_gap_cert_su3.json", format!("{line}\n"))
        .expect("write SU(3) witness");
    eprintln!("QYM_EXCITATION_GAP_SU3_JSON: {line}");
}

// ---------------------------------------------------------------------------
// YN16 (`YA8(a)-(b)` / `Y16b` diagnostics): empirical Hermite-tail norm,
// non-diagonal Hermite-window leakage and uniform-in-time weighted moments.
// ---------------------------------------------------------------------------

fn label_degree(label: &JointOuterBasis) -> u32 {
    let occupied = label.inner_occupations();
    if let Some((inner, _)) = occupied.first() {
        inner.bosons().values().copied().sum()
    } else {
        0
    }
}

fn cap_state(state: &NestedVector, max_degree: u32) -> NestedVector {
    state
        .iter()
        .filter(|(label, _)| label_degree(label) <= max_degree)
        .map(|(label, value)| (label.clone(), *value))
        .collect()
}

fn state_l2(state: &NestedVector) -> f64 {
    state
        .values()
        .map(|value| value.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn add_scaled(acc: &mut NestedVector, source: &NestedVector, scale: C) {
    if scale == C::new(0.0, 0.0) {
        return;
    }
    for (label, value) in source {
        *acc.entry(label.clone()).or_default() += *value * scale;
    }
}

fn apply_capped(expr: &InnerExpr, state: &NestedVector, max_degree: u32) -> NestedVector {
    let image = expr.d_gamma(state, limits()).expect("finite capped action");
    cap_state(&image, max_degree)
}

fn probe_label(model: &YangMillsMomCont, mode: usize, occupation: u32) -> JointOuterBasis {
    let mut occ = vec![0u32; model.num_coordinates()];
    occ[mode] = occupation;
    model.one_particle_basis(&occ)
}

fn krylov_basis(
    h: &InnerExpr,
    probe: &NestedVector,
    max_degree: u32,
    dim: usize,
) -> Vec<NestedVector> {
    let norm = state_l2(probe);
    assert!(norm > 0.0, "probe must be nonzero");
    let mut basis: Vec<NestedVector> = vec![probe
        .iter()
        .map(|(label, value)| (label.clone(), *value / norm))
        .collect()];
    while basis.len() < dim {
        let last = basis.last().unwrap().clone();
        let mut candidate = apply_capped(h, &last, max_degree);
        for q in &basis {
            let overlap = joint_inner_product(q, &candidate);
            add_scaled(&mut candidate, q, -overlap);
        }
        let norm = state_l2(&candidate);
        if norm < 1e-12 {
            break;
        }
        basis.push(
            candidate
                .into_iter()
                .map(|(label, value)| (label, value / norm))
                .collect(),
        );
    }
    basis
}

fn projected_matrix(
    h: &InnerExpr,
    basis: &[NestedVector],
    max_degree: u32,
) -> DMatrix<C> {
    let d = basis.len();
    let images: Vec<NestedVector> = basis
        .iter()
        .map(|q| apply_capped(h, q, max_degree))
        .collect();
    let mut matrix = DMatrix::<C>::zeros(d, d);
    for (col, image) in images.iter().enumerate() {
        for (row, q) in basis.iter().enumerate() {
            matrix[(row, col)] = joint_inner_product(q, image);
        }
    }
    matrix
}

fn coefficients_in_basis(basis: &[NestedVector], state: &NestedVector) -> DVector<C> {
    DVector::from_iterator(
        basis.len(),
        basis.iter().map(|q| joint_inner_product(q, state)),
    )
}

fn reconstruct(basis: &[NestedVector], coefficients: &DVector<C>) -> NestedVector {
    let mut out = NestedVector::new();
    for (q, &coefficient) in basis.iter().zip(coefficients.iter()) {
        add_scaled(&mut out, q, coefficient);
    }
    out
}

fn resolvent_on_krylov(
    h: &InnerExpr,
    probe: &NestedVector,
    max_degree: u32,
    dim: usize,
    s: f64,
    kappa: f64,
) -> NestedVector {
    let basis = krylov_basis(h, probe, max_degree, dim);
    let hmat = projected_matrix(h, &basis, max_degree);
    let d = basis.len();
    let mut shifted = hmat.map(|z| z / s);
    for i in 0..d {
        shifted[(i, i)] += C::from(kappa);
    }
    let c = coefficients_in_basis(&basis, probe);
    let x = shifted
        .lu()
        .solve(&c)
        .expect("Krylov resolvent system must be nonsingular");
    reconstruct(&basis, &x)
}

fn unitary_on_krylov(
    h: &InnerExpr,
    probe: &NestedVector,
    max_degree: u32,
    dim: usize,
    time: f64,
) -> NestedVector {
    let basis = krylov_basis(h, probe, max_degree, dim);
    let hmat = projected_matrix(h, &basis, max_degree);
    let c = coefficients_in_basis(&basis, probe);
    let evolved = (hmat * C::new(0.0, -time)).exp() * c;
    reconstruct(&basis, &evolved)
}

fn weighted_moment(state: &NestedVector, power: u32) -> f64 {
    state
        .iter()
        .map(|(label, value)| {
            let degree = label_degree(label) as f64 + 1.0;
            value.norm_sqr() * degree.powi(2 * power as i32)
        })
        .sum::<f64>()
        .sqrt()
}

fn q_part(state: &NestedVector, cutoff: u32) -> NestedVector {
    state
        .iter()
        .filter(|(label, _)| label_degree(label) > cutoff)
        .map(|(label, value)| (label.clone(), *value))
        .collect()
}

struct HermiteDiagnostic {
    label: String,
    cutoff: u32,
    reference_degree: u32,
    qrq: f64,
    qrp: f64,
    moment1: f64,
    moment2: f64,
}

fn measure_hermite_diagnostic(
    label: &str,
    n_color: u32,
    cutoff: u32,
    dim: usize,
) -> HermiteDiagnostic {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    // The even Hermite parity sector makes degree `C = 3` see the same even
    // boundary as `C = 2`, so its reference is degree 4 (Q = degree 4 > 3).
    let reference_degree = if n_color == SU3_COLORS && cutoff == 3 {
        4
    } else {
        cutoff + 2
    };
    // P probe: the highest even Hermite degree <= cutoff; Q probe: two
    // Hermite degrees above it (same total-parity sector, so leakage is
    // genuinely non-diagonal and not a parity selection rule).
    let p_degree = cutoff - (cutoff % 2);
    let q_degree = p_degree + 2;
    assert!(q_degree <= reference_degree);
    let field_mode = 3usize;
    let p_probe = if p_degree == 0 {
        NestedVector::from([(model.one_particle_basis(&vec![0u32; model.num_coordinates()]), C::from(1.0))])
    } else {
        NestedVector::from([(probe_label(&model, field_mode, p_degree), C::from(1.0))])
    };
    let q_probe =
        NestedVector::from([(probe_label(&model, field_mode, q_degree), C::from(1.0))]);
    let r_p = resolvent_on_krylov(&h, &p_probe, reference_degree, dim, s, kappa);
    let r_q = resolvent_on_krylov(&h, &q_probe, reference_degree, dim, s, kappa);
    let qrp = state_l2(&q_part(&r_p, cutoff)) / state_l2(&p_probe);
    let qrq = state_l2(&q_part(&r_q, cutoff)) / state_l2(&q_probe);

    // Uniform-in-time weighted Hermite moments at two probe times.
    let mut moment1 = 0.0_f64;
    let mut moment2 = 0.0_f64;
    for time in [0.01_f64, 0.05] {
        let evolved = unitary_on_krylov(&h, &p_probe, reference_degree, dim, time);
        moment1 = moment1.max(weighted_moment(&evolved, 1));
        moment2 = moment2.max(weighted_moment(&evolved, 2));
    }
    let diag = HermiteDiagnostic {
        label: label.to_string(),
        cutoff,
        reference_degree,
        qrq,
        qrp,
        moment1,
        moment2,
    };
    eprintln!(
        "YN16 {label} C={cutoff} ref={reference_degree}: ||Q R Q||~{:.4e} \
         ||Q R P||~{:.4e} max||(N+1)U(s)psi||={:.4e} \
         max||(N+1)^2 U(s)psi||={:.4e}",
        diag.qrq, diag.qrp, diag.moment1, diag.moment2
    );
    assert!(diag.qrq.is_finite() && diag.qrp.is_finite());
    assert!(diag.qrq >= 0.0 && diag.qrp >= 0.0);
    assert!(diag.moment1.is_finite() && diag.moment2.is_finite());
    assert!(diag.moment2 >= diag.moment1, "moment order must grow");
    diag
}

#[test]
fn hermite_tail_leakage_and_moment_diagnostics() {
    let mut diags = Vec::new();
    for (cutoff, dim) in [(2u32, 10usize), (4, 6), (6, 4)] {
        diags.push(measure_hermite_diagnostic("su2_k0", SU2_COLORS, cutoff, dim));
    }
    for (cutoff, dim) in [(2u32, 6usize), (3, 3), (4, 2)] {
        diags.push(measure_hermite_diagnostic("su3_k0", SU3_COLORS, cutoff, dim));
    }
    for diag in &diags {
        assert!(diag.reference_degree > diag.cutoff);
        assert!(diag.label.starts_with("su2") || diag.label.starts_with("su3"));
    }
    let json = json!({
        "kind": "qym_hermite_tail_diagnostics",
        "schema": "qym-hermite-tail-diagnostics/v1",
        "diagnostics": diags.iter().map(|d| json!({
            "model": d.label,
            "cutoff": d.cutoff,
            "reference_degree": d.reference_degree,
            "Q_R_Q_estimate": d.qrq,
            "Q_R_P_estimate": d.qrp,
            "moment_N1": d.moment1,
            "moment_N2": d.moment2,
        })).collect::<Vec<_>>(),
        "boundary": "Krylov-probe empirical estimates on finite degree cutoff; not an infinite-space proof"
    });
    let line = serde_json::to_string(&json).expect("serialize YN16 diagnostics");
    std::fs::write("../target/qym_hermite_tail_diagnostics.json", format!("{line}\n"))
        .expect("write YN16 diagnostics");
    eprintln!("QYM_HERMITE_DIAGNOSTICS_JSON: {line}");
}

// ---------------------------------------------------------------------------
// Y16b / YA8(a): finite-window verification of the Hermite number-operator
// commutator band, Lagrange shift projectors and the resolvent commutator
// identity on the actual k = 0 core window (matrices are N-invariant because
// the window is a Hermite-degree truncation).  Finite window only.
// ---------------------------------------------------------------------------

fn shift_part(h: &DMatrix<f64>, degrees: &[f64], k: f64) -> DMatrix<f64> {
    let n = h.nrows();
    let mut out = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if (degrees[i] - degrees[j] - k).abs() < 1e-12 {
                out[(i, j)] = h[(i, j)];
            }
        }
    }
    out
}

fn max_abs(m: &DMatrix<f64>) -> f64 {
    m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

fn hermite_projector(h: &DMatrix<f64>, degrees: &[f64], k: f64, nodes: &[f64]) -> DMatrix<f64> {
    let n = h.nrows();
    let mut out = DMatrix::<f64>::zeros(n, n);
    let mut den = 1.0_f64;
    for &j in nodes {
        if (j - k).abs() > 0.0 {
            den *= k - j;
        }
    }
    for i in 0..n {
        for jj in 0..n {
            let d = degrees[i] - degrees[jj];
            let mut num = 1.0_f64;
            for &j in nodes {
                if (j - k).abs() > 0.0 {
                    num *= d - j;
                }
            }
            let factor = num / den;
            if factor.abs() > 1e-14 && h[(i, jj)].abs() > 0.0 {
                out[(i, jj)] = factor * h[(i, jj)];
            }
        }
    }
    out
}

fn verify_hermite_commutator_window(name: &str, n_color: u32, degree: u32) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let labels = field_window(n_color, degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let degrees: Vec<f64> = labels
        .iter()
        .map(|label| label_degree(label) as f64)
        .collect();
    let n_diag = DMatrix::<f64>::from_diagonal(&nalgebra::DVector::from_vec(degrees.clone()));

    // [N, h] = sum_k k h_k and [N, [N, h]] = sum_k k^2 h_k on the window.
    let nodes = [-4.0_f64, -2.0, 0.0, 2.0, 4.0];
    let comm = &n_diag * &hw - &hw * &n_diag;
    let comm2 = &n_diag * &comm - &comm * &n_diag;
    let mut band_sum = DMatrix::<f64>::zeros(n, n);
    let mut double_sum = DMatrix::<f64>::zeros(n, n);
    for &k in &nodes {
        let part = shift_part(&hw, &degrees, k);
        band_sum += part.clone() * k;
        double_sum += part * (k * k);
    }
    let scale = max_abs(&hw).max(1.0);
    let comm_err = max_abs(&(&comm - &band_sum));
    let double_err = max_abs(&(&comm2 - &double_sum));
    assert!(
        comm_err < 1e-9 * scale,
        "{name}: [N,h] shift decomposition error {comm_err}"
    );
    assert!(
        double_err < 1e-9 * scale,
        "{name}: [N,[N,h]] shift decomposition error {double_err}"
    );

    // Sharp band constants: max |shift| = 4 and max shift^2 = 16.
    let mut max_shift = 0.0_f64;
    for &k in &nodes {
        if max_abs(&shift_part(&hw, &degrees, k)) > 1e-12 * scale {
            max_shift = max_shift.max(k.abs());
        }
    }
    let expected_max_shift = if degree >= 4 { 4.0 } else { 2.0 };
    assert_eq!(
        max_shift, expected_max_shift,
        "{name}: window band reaches shift {expected_max_shift}"
    );

    // Lagrange shift projectors reconstruct each graded part exactly.
    for &k in &nodes {
        let proj = hermite_projector(&hw, &degrees, k, &nodes);
        let part = shift_part(&hw, &degrees, k);
        let err = max_abs(&(&proj - &part));
        assert!(
            err < 1e-9 * scale,
            "{name}: projector k={k} error {err}"
        );
    }

    // Resolvent commutator identity [N, R] = -R [N, A] R for A = h/s + kappa.
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let mut a = hw.clone() / s;
    for i in 0..n {
        a[(i, i)] += kappa;
    }
    let ident = DMatrix::<f64>::identity(n, n);
    let r = a.clone().lu().solve(&ident).expect("A must be nonsingular");
    let comm_a = &n_diag * &a - &a * &n_diag;
    let lhs = &n_diag * &r - &r * &n_diag;
    let rhs = -&r * &comm_a * &r;
    let r_scale = max_abs(&r).max(1.0);
    let res_err = max_abs(&(&lhs - &rhs));
    assert!(
        res_err < 1e-8 * r_scale / s,
        "{name}: resolvent commutator error {res_err}"
    );
    // Diagonal of [N, R] vanishes; off-diagonal graded extraction matches.
    for i in 0..n {
        assert!(
            lhs[(i, i)].abs() < 1e-10 * r_scale,
            "{name}: diagonal [N,R] nonzero at {i}"
        );
        for j in 0..n {
            let graded = (degrees[i] - degrees[j]) * r[(i, j)];
            let diff = (graded - rhs[(i, j)]).abs();
            assert!(
                diff < 1e-8 * r_scale / s,
                "{name}: graded extraction ({i},{j}) error {diff}"
            );
        }
    }
    eprintln!(
        "Y16b finite window {name} deg={} dim={} comm_err={:.3e} double_err={:.3e} \
         res_err={:.3e} A_sym_err={:.3e}",
        degree,
        n,
        comm_err,
        double_err,
        res_err,
        max_abs(&(&a - a.transpose()))
    );
}

#[test]
fn finite_core_hermite_commutator_identities() {
    verify_hermite_commutator_window("SU2", SU2_COLORS, 4);
    verify_hermite_commutator_window("SU3", SU3_COLORS, 2);
}

/// Y16b / YA8(a): dynamical check of the weighted-moment identity used by
/// the uniform-in-time moment bound.  For `M = (N + 1)^{2p}`, `U(s) = e^{-i s h}`
/// and `ψ(s) = U(s) ψ0`,
/// `d/ds <ψ, M ψ> = -i <ψ, [M, h] ψ>`, hence
/// `|<ψ(s), M ψ(s)> - <ψ0, M ψ0>| <= ∫_0^s ||[M, h] ψ(τ)|| dτ`.
/// Midpoint quadrature on the dense window of either the real `k = 0` core
/// matrix or the full continuous Hamiltonian (dispersion included).
/// Finite window only.
fn verify_weighted_moment_bound(name: &str, n_color: u32, degree: u32, core: bool) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = if core {
        model.k0_core_hamiltonian()
    } else {
        model.hamiltonian()
    };
    let labels = field_window(n_color, degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let degrees: Vec<f64> = labels
        .iter()
        .map(|label| label_degree(label) as f64)
        .collect();
    let p = 1u32;
    let f = |d: f64| (d + 1.0).powi(2 * p as i32);
    let m_diag = DMatrix::<f64>::from_diagonal(&DVector::from_fn(n, |i, _| f(degrees[i])));
    let comm_m = &m_diag * &hw - &hw * &m_diag;
    let comm_scale = max_abs(&comm_m);
    assert!(comm_scale > 0.0, "{name}: [M,h] must be nonzero");

    // Vacuum probe: the unique zero-degree basis state of the window.
    let zero_index = labels
        .iter()
        .position(|label| label_degree(label) == 0)
        .expect("zero-degree basis state");
    let mut psi0 = DVector::<f64>::zeros(n);
    psi0[zero_index] = 1.0;
    let eig = hw.clone().symmetric_eigen();
    let lambda = eig.eigenvalues.clone();
    let v = eig.eigenvectors.clone();
    let c0: DVector<f64> = (&v.transpose() * &psi0).into();
    let complex_v = v.map(C::from);
    let wave = |tau: f64| -> DVector<C> {
        let evolved = DVector::<C>::from_fn(n, |j, _| {
            let phase = C::new((lambda[j] * tau).cos(), -(lambda[j] * tau).sin());
            phase * c0[j]
        });
        &complex_v * evolved
    };
    let moment2 = |psi: &DVector<C>| -> f64 {
        psi.iter()
            .enumerate()
            .map(|(i, value)| value.norm_sqr() * f(degrees[i]))
            .sum()
    };
    let m2_zero = moment2(&DVector::<C>::from_fn(n, |i, _| C::from(psi0[i])));
    let s = 0.02_f64;
    let intervals = 2048usize;
    let dtau = s / intervals as f64;
    let m2_s = moment2(&wave(s));
    let comm_complex = comm_m.map(C::from);
    let mut integral_delta = 0.0_f64;
    let mut integral_norm = 0.0_f64;
    for q in 0..intervals {
        let tau = (q as f64 + 0.5) * dtau;
        let psi = wave(tau);
        let comm_psi = &comm_complex * &psi;
        let inner: C = psi
            .iter()
            .zip(comm_psi.iter())
            .map(|(a, b)| a.conj() * b)
            .sum();
        let norm: f64 = comm_psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        integral_delta += inner.im * dtau;
        integral_norm += norm * dtau;
    }
    let delta = m2_s - m2_zero;
    let quad_err = (delta - integral_delta).abs();
    let scale = m2_s.abs().max(1.0);
    assert!(
        quad_err < 1e-7 * scale,
        "{name}: d/ds moment identity error {quad_err}"
    );
    assert!(
        delta.abs() <= integral_norm + 1e-7 * scale,
        "{name}: moment bound fails: |delta|={} > integral={}",
        delta.abs(),
        integral_norm
    );
    assert!(
        delta.abs() > 0.0 && integral_norm > 0.0,
        "{name}: moment change must be nonzero"
    );
    eprintln!(
        "Y16b weighted moment {name} {} deg={} dim={} m2(0)={:.6e} m2(s)={:.6e} \
         delta={:.6e} integral_delta={:.6e} quad_err={:.3e} integral_bound={:.6e}",
        if core { "core" } else { "full" },
        degree,
        n,
        m2_zero,
        m2_s,
        delta,
        integral_delta,
        quad_err,
        integral_norm
    );
}

#[test]
fn finite_core_weighted_moment_dynamical_bound() {
    verify_weighted_moment_bound("SU2", SU2_COLORS, 4, true);
    verify_weighted_moment_bound("SU3", SU3_COLORS, 2, true);
    verify_weighted_moment_bound("SU2", SU2_COLORS, 4, false);
    verify_weighted_moment_bound("SU3", SU3_COLORS, 2, false);
}

/// Y16b / YA8(b): block factorization and coarse leakage bound on the real
/// `k = 0` core window.  With `P` = Hermite degrees `<= C`, `Q` = degrees
/// `> C`, `A = h/s + kappa`, `R = A^(-1)` and `r_pp = R_PP`, the block
/// inverse gives the exact identity `R_QP = -A_QQ^(-1) A_QP R_PP`.  Since
/// `||A_QQ^(-1)|| <= s/(mu + kappa s)`, `||R_PP|| <= s/(mu + kappa s)`
/// (`mu` a lower bound of `h`) and `A_QP = h_QP / s`, this yields
/// `||Q R P|| <= ||Q h P|| * s / (mu + kappa s)^2`.
/// Finite window only.
fn verify_leakage_factorization(name: &str, n_color: u32, degree: u32, cutoff: u32) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let labels = field_window(n_color, degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let degrees: Vec<f64> = labels
        .iter()
        .map(|label| label_degree(label) as f64)
        .collect();
    let p_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] <= cutoff as f64)
        .collect();
    let q_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] > cutoff as f64)
        .collect();
    assert!(
        !p_idx.is_empty() && !q_idx.is_empty(),
        "{name}: both P and Q must be nonempty"
    );
    let block = |m: &DMatrix<f64>, rows: &[usize], cols: &[usize]| -> DMatrix<f64> {
        DMatrix::from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])])
    };
    let h_qq = block(&hw, &q_idx, &q_idx);
    let h_qp = block(&hw, &q_idx, &p_idx);
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let shift = |m: &DMatrix<f64>| -> DMatrix<f64> {
        let mut out = m.clone() / s;
        for i in 0..out.nrows() {
            out[(i, i)] += kappa;
        }
        out
    };
    let a_qq = shift(&h_qq);
    let a_qp = &h_qp / s;
    let a = shift(&hw);
    let full_inv = a
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(n, n))
        .expect("A must be nonsingular");
    let r_qp = block(&full_inv, &q_idx, &p_idx);
    let r_pp = block(&full_inv, &p_idx, &p_idx);
    let a_qq_inv = a_qq
        .lu()
        .solve(&DMatrix::<f64>::identity(q_idx.len(), q_idx.len()))
        .expect("A_QQ must be nonsingular");
    let identity_rhs = -&a_qq_inv * &a_qp * &r_pp;
    let r_scale = max_abs(&r_qp).max(1.0);
    let id_err = max_abs(&(&r_qp - &identity_rhs));
    assert!(
        id_err < 1e-9 * r_scale,
        "{name}: factorized block identity error {id_err}"
    );
    let spec_norm = |m: &DMatrix<f64>| -> f64 {
        if m.nrows() == 0 || m.ncols() == 0 {
            return 0.0;
        }
        m.clone()
            .svd(false, false)
            .singular_values
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
    };
    let mu = hw
        .clone()
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(mu + kappa * s > 0.0, "{name}: resolvent denominator must be positive");
    let qhp = spec_norm(&h_qp);
    let qrp = spec_norm(&r_qp);
    let bound = qhp * s / (mu + kappa * s).powi(2);
    assert!(
        qrp <= bound * (1.0 + 1e-9) + 1e-12,
        "{name}: leakage bound fails: ||Q R P||={qrp} > bound={bound}"
    );
    assert!(qhp > 0.0 && qrp > 0.0, "{name}: leakage must be nonzero");
    eprintln!(
        "Y16b leakage {name} deg={} C={} P={} Q={} ||Q h P||={:.6e} ||Q R P||={:.6e} \
         bound={:.6e} ratio={:.4} id_err={:.3e} mu={:.6e}",
        degree,
        cutoff,
        p_idx.len(),
        q_idx.len(),
        qhp,
        qrp,
        bound,
        qrp / bound,
        id_err,
        mu
    );
}

#[test]
fn finite_core_leakage_factorized_bound() {
    verify_leakage_factorization("SU2", SU2_COLORS, 4, 0);
    verify_leakage_factorization("SU2", SU2_COLORS, 4, 2);
    verify_leakage_factorization("SU3", SU3_COLORS, 2, 0);
}

/// Y16b / YA8(b): sharp infinite-space Hermite-boundary leakage numerator
/// `||Q h P||` on the `k = 0` core.  The operator `h` has degree `<= 4` in the
/// Mehler ladders (`h_0` degree 2, `V_4` degree 4) and the window `P` is the
/// field-degree `<= C` sector (finite-dimensional).  Hence `Q h P` is
/// supported on the finitely many degree shells `{C + 2, C + 4}` (even `C`),
/// so its exact norm is the largest eigenvalue of a finite Gram matrix of the
/// untruncated action on `P` -- no Fock-space cutoff enters.  The test also
/// computes the truncated-window value and the rigorous infinite-space
/// leakage bound `||Q R P|| <= ||Q h P|| / (s kappa^2)` obtained from
/// `h >= 0` (`mu = 0`).
fn q_projection_norm(
    h: &InnerExpr,
    p_labels: &[JointOuterBasis],
    cutoff: u32,
    max_degree: Option<u32>,
) -> f64 {
    let mut images: Vec<NestedVector> = Vec::with_capacity(p_labels.len());
    for label in p_labels {
        let image = apply(h, &base(label));
        let mut qimg = NestedVector::new();
        for (target, amp) in image {
            let d = label_degree(&target);
            if d <= cutoff {
                continue;
            }
            if let Some(cap) = max_degree {
                if d > cap {
                    continue;
                }
            }
            // Even parity sector: positive degree outputs above an even cutoff
            // must sit in the two shells C + 2 and C + 4.
            assert!(
                d == cutoff + 2 || d == cutoff + 4,
                "unexpected Q h P output degree {d} for cutoff {cutoff}"
            );
            qimg.insert(target, amp);
        }
        images.push(qimg);
    }
    let m = images.len();
    let mut gram = DMatrix::<f64>::zeros(m, m);
    for a in 0..m {
        for b in a..m {
            let inner = joint_inner_product(&images[a], &images[b]);
            assert!(
                inner.im.abs() < 1e-9,
                "Q h P Gram matrix must be real, got {inner}"
            );
            gram[(a, b)] = inner.re;
            gram[(b, a)] = inner.re;
        }
    }
    let lambda_max = gram
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    lambda_max.max(0.0).sqrt()
}

fn verify_infinite_space_leakage_numerator(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let p_labels = field_window(n_color, cutoff);
    let norm_inf = q_projection_norm(&h, &p_labels, cutoff, None);
    let norm_finite = q_projection_norm(&h, &p_labels, cutoff, Some(finite_degree));
    assert!(norm_inf > 0.0, "{name}: infinite-space numerator must be nonzero");
    assert!(
        norm_inf + 1e-9 >= norm_finite,
        "{name}: infinite-space norm {norm_inf} below truncated-window {norm_finite}"
    );
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let bound_zero_mu = norm_inf / (s * kappa * kappa);
    eprintln!(
        "Y16b infinite numerator {name} C={cutoff} P={} ||Q h P||_inf={:.6e} \
         window_deg{finite_degree}={:.6e} increase={:.4}x mu0_leak_bound={:.6e}",
        p_labels.len(),
        norm_inf,
        norm_finite,
        norm_inf / norm_finite.max(f64::MIN_POSITIVE),
        bound_zero_mu
    );
}

#[test]
fn infinite_space_leakage_numerator() {
    verify_infinite_space_leakage_numerator("SU2", SU2_COLORS, 0, 4);
    verify_infinite_space_leakage_numerator("SU2", SU2_COLORS, 2, 4);
    verify_infinite_space_leakage_numerator("SU3", SU3_COLORS, 0, 2);
}

/// YA8(b) / Y16b: sharp infinite-space boundary numerator `||Q h P||` for the
/// full continuous Hamiltonian `h = h_0 + g^2 V_4` (dispersion included) on
/// the `k`-free field window `P` of field degree `<= C`.  `Q h P` is still
/// supported on the finite shells `{C + 2, C + 4}`, so the Gram-matrix norm
/// uses no Fock cutoff.  The full `h` has the proved `U4` ground-energy floor
/// `mu = (g^2/32)^{1/3}`, which sharpens the infinite-space bounds to
/// `||Q R Q|| <= s/(mu + kappa s)` and
/// `||Q R P|| <= ||Q h P|| * s/(mu + kappa s)^2` (`s = g^{2/3}`).
/// The `k = 0` core has no positive infinite-space floor proved, so its own
/// bound stays at `mu = 0`.
fn verify_full_operator_infinite_space_bound(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
    exact_c0: Option<(f64, f64)>,
) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h_core = model.k0_core_hamiltonian();
    let h_full = model.hamiltonian();
    let p_labels = field_window(n_color, cutoff);
    let core_inf = q_projection_norm(&h_core, &p_labels, cutoff, None);
    let full_inf = q_projection_norm(&h_full, &p_labels, cutoff, None);
    let full_finite = q_projection_norm(&h_full, &p_labels, cutoff, Some(finite_degree));
    if let Some((squared, _)) = exact_c0 {
        assert!(
            (full_inf * full_inf - squared).abs() < 1e-8 * squared,
            "{name}: full C={cutoff} numerator squared {:.9} != exact {squared}",
            full_inf * full_inf
        );
    }
    assert!(
        full_inf + 1e-9 >= core_inf,
        "{name}: full numerator {full_inf} below k = 0 core numerator {core_inf}"
    );
    assert!(
        full_inf + 1e-9 >= full_finite,
        "{name}: infinite-space numerator {full_inf} below truncated-window {full_finite}"
    );
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let mu = (g * g / 32.0).powf(1.0 / 3.0);
    let denom = mu + kappa * s;
    let tail_bound = s / denom;
    let leak_bound = full_inf * s / (denom * denom);
    let leak_coarse = full_inf / (s * kappa * kappa);
    let tail_coarse = 1.0 / kappa;
    assert!(
        tail_bound < tail_coarse && leak_bound < leak_coarse,
        "{name}: U4 floor must sharpen the mu = 0 bounds"
    );
    // Finite compression P h P on the field window P.  Its smallest
    // eigenvalue alpha bounds ||A_PP^{-1}|| <= s/(alpha + kappa s) sharper
    // than the global floor mu used for the Q block, giving the C-dependent
    // infinite-space leakage bound
    //   ||Q R P|| <= ||Q h P|| * s / ((mu + kappa s)(alpha + kappa s)).
    let compression = dense_hamiltonian(&h_full, &p_labels);
    let alpha = compression
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        alpha >= mu - 1e-9,
        "{name}: compression floor {alpha} below global U4 floor {mu}"
    );
    if let Some((_, alpha_exact)) = exact_c0 {
        assert!(
            (alpha - alpha_exact).abs() < 1e-8 * alpha_exact,
            "{name}: full C={cutoff} compression floor {alpha} != exact {alpha_exact}"
        );
    }
    let leak_sharp = full_inf * s / (denom * (alpha + kappa * s));
    assert!(
        leak_sharp <= leak_bound * (1.0 + 1e-9) && leak_sharp < leak_bound,
        "{name}: compression floor must sharpen the U4 leakage bound"
    );
    // Exact sharpening structure: the U4 gain is (alpha + kappa s)/(mu + kappa s),
    // and leak_sharp^2 = s * schur_sharp / (mu + kappa s) with the sharp Schur
    // bound schur_sharp = ||Q h P||^2 s / ((mu + kappa s)(alpha + kappa s)^2).
    let gain = (alpha + kappa * s) / denom;
    assert!(
        (leak_bound / leak_sharp - gain).abs() < 1e-8 * gain,
        "{name}: leakage sharpening ratio mismatch"
    );
    let schur_sharp =
        full_inf * full_inf * s / (denom * (alpha + kappa * s).powi(2));
    let leak_sq_rel = leak_sharp * leak_sharp;
    let expected = s * schur_sharp / denom;
    assert!(
        (leak_sq_rel - expected).abs() < 1e-8 * expected,
        "{name}: leak_sharp squared relation mismatch"
    );
    eprintln!(
        "Y16b full infinite bound {name} C={cutoff} P={} ||Q h_core P||_inf={:.6e} \
         ||Q h P||_inf={:.6e} window_deg{finite_degree}={:.6e} mu={:.6e} \
         tail_bound={:.6e} (mu0 {:.6e}) leak_bound={:.6e} (mu0 {:.6e}) \
         alpha_P={:.6e} leak_sharp={:.6e}",
        p_labels.len(),
        core_inf,
        full_inf,
        full_finite,
        mu,
        tail_bound,
        tail_coarse,
        leak_bound,
        leak_coarse,
        alpha,
        leak_sharp
    );
}

#[test]
fn full_operator_infinite_space_tail_bound() {
    let exact_su2_c0 = (8217.0_f64 / 32.0, 153.0_f64 / 8.0);
    verify_full_operator_infinite_space_bound("SU2", SU2_COLORS, 0, 4, Some(exact_su2_c0));
    verify_full_operator_infinite_space_bound("SU2", SU2_COLORS, 2, 4, None);
    verify_full_operator_infinite_space_bound(
        "SU3",
        SU3_COLORS,
        0,
        2,
        Some((5355.0 / 4.0, 63.0)),
    );
}

/// YA8(b) / Y16b: general-`g` check of the exact `C = 0` vacuum column
/// polynomials for the full continuous `h = h_0 + g^2 V_4` and the `k = 0`
/// core, on the vacuum window `P = {|0>}` for `SU(2)` and `SU(3)`.  The exact
/// formulas (from `docs/qym_magnetic_packet.cdb`) are
///   SU(2) core:  mean = 9/8 + 9 g^2,  ||Q h_core P||^2 = 9/32 - 9 g^2 + 99 g^4;
///   SU(2) full:  mean = 81/8 + 9 g^2, ||Q h P||^2 = 3033/32 + 63 g^2 + 99 g^4;
///   SU(3) core:  mean = 3 + 36 g^2,   ||Q h_core P||^2 = 3/4 - 36 g^2 + 594 g^4;
///   SU(3) full:  mean = 27 + 36 g^2,  ||Q h P||^2 = 1971/4 + 252 g^2 + 594 g^4.
/// With the proved `U4` floor `mu = (g^2/32)^{1/3}` and `s = g^{2/3}`, the
/// sharpened/old Schur ratio is `1 + mu/(kappa s)` with
/// `(ratio - 1)^3 = 1/(32 kappa^3)`, independent of `g`.  Finite-window and
/// exact-`C = 0` checks only; the sharp `C`-dependent infinite-space tail
/// floor remains open.
fn verify_general_g_generator_bound(
    name: &str,
    n_color: u32,
    core_mean: &dyn Fn(f64) -> f64,
    core_num2: &dyn Fn(f64) -> f64,
    full_mean: &dyn Fn(f64) -> f64,
    full_num2: &dyn Fn(f64) -> f64,
) {
    let p_labels = field_window(n_color, 0);
    assert_eq!(p_labels.len(), 1, "{name}: C = 0 window must be the vacuum");
    let kappa = 0.25_f64;
    for g in [0.25_f64, 0.5, 1.0, 2.0] {
        // Fixed unit widths keep the Mehler ladder convention of the exact
        // `C = 0` vacuum-column polynomials.
        let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, 1.0);
        let h_core = model.k0_core_hamiltonian();
        let h_full = model.hamiltonian();
        let core_norm = q_projection_norm(&h_core, &p_labels, 0, None);
        let full_norm = q_projection_norm(&h_full, &p_labels, 0, None);
        let core_alpha = dense_hamiltonian(&h_core, &p_labels)[(0, 0)];
        let full_alpha = dense_hamiltonian(&h_full, &p_labels)[(0, 0)];
        let checks = [
            ("core-num2", core_norm * core_norm, core_num2(g)),
            ("full-num2", full_norm * full_norm, full_num2(g)),
            ("core-mean", core_alpha, core_mean(g)),
            ("full-mean", full_alpha, full_mean(g)),
        ];
        for (label, got, want) in checks {
            assert!(
                (got - want).abs() < 1e-8 * want.abs().max(1.0),
                "{name} g={g}: {label} live value {got} != exact {want}"
            );
        }
        let s = g.powf(2.0 / 3.0);
        let mu = (g * g / 32.0).powf(1.0 / 3.0);
        let old = full_norm * full_norm / (kappa * (full_alpha + kappa * s).powi(2));
        let sharp = full_norm * full_norm * s
            / ((mu + kappa * s) * (full_alpha + kappa * s).powi(2));
        let ratio = old / sharp;
        let cube = (ratio - 1.0).powi(3);
        let want = 1.0 / (32.0 * kappa.powi(3));
        assert!(
            (ratio - (1.0 + mu / (kappa * s))).abs() < 1e-9,
            "{name} g={g}: sharp ratio {ratio} != 1 + mu/(kappa s)"
        );
        assert!(
            (cube - want).abs() < 1e-7 * want,
            "{name} g={g}: (old/sharp - 1)^3 = {cube} != {want}"
        );
        let tail = s / (mu + kappa * s);
        let tail_cube = (1.0 / tail - kappa).powi(3);
        assert!(
            (tail_cube - 1.0 / 32.0).abs() < 1e-7,
            "{name} g={g}: (1/tail - kappa)^3 = {tail_cube} != 1/32"
        );
        eprintln!(
            "Y16b general-g {name} g={g}: core_q2={:.6e} full_q2={:.6e} \
             core_alpha={:.6e} full_alpha={:.6e} old/sharp={:.6e} tail={:.6e}",
            core_norm * core_norm,
            full_norm * full_norm,
            core_alpha,
            full_alpha,
            ratio,
            tail
        );
    }
}

#[test]
fn full_operator_general_g_exact_c0_polynomials() {
    verify_general_g_generator_bound(
        "SU2",
        SU2_COLORS,
        &|g| 9.0 / 8.0 + 9.0 * g * g,
        &|g| 9.0 / 32.0 - 9.0 * g * g + 99.0 * g.powi(4),
        &|g| 81.0 / 8.0 + 9.0 * g * g,
        &|g| 3033.0 / 32.0 + 63.0 * g * g + 99.0 * g.powi(4),
    );
    verify_general_g_generator_bound(
        "SU3",
        SU3_COLORS,
        &|g| 3.0 + 36.0 * g * g,
        &|g| 3.0 / 4.0 - 36.0 * g * g + 594.0 * g.powi(4),
        &|g| 27.0 + 36.0 * g * g,
        &|g| 1971.0 / 4.0 + 252.0 * g * g + 594.0 * g.powi(4),
    );
}

/// YA8(c): quantitative Schur-complement correction between the compressed
/// resolvent `R_PP = P (h/s + kappa I)^(-1) P` and the naive compression
/// inverse `K^(-1) = (P h P / s + kappa I)^(-1)` on the full window.
/// With `A = h/s + kappa I`, blocks `A_PP = K`, `A_QQ`, `B = A_PQ` and
/// `S2 = A_QQ - B^T K^(-1) B`, the exact identity is
/// `R_PP - K^(-1) = K^(-1) B S2^(-1) B^T K^(-1)`.
/// Since `h >= 0`, `S2 >= kappa I`; since `alpha_C = lambda_min(P h P)`,
/// `||K^(-1)|| <= s/(alpha_C + kappa s)`; and `||B|| = ||P h Q||/s =
/// ||Q h P||/s`.  Hence
/// `||R_PP - K^(-1)|| <= ||Q h P||^2 / (kappa (alpha_C + kappa s)^2)`.
/// The test checks the exact identity and the bound on the finite window; the
/// bound itself uses the infinite-space numerator and the exact window floor.
fn verify_schur_compression_correction(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
    exact_c0_old: Option<f64>,
) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.hamiltonian();
    let p_labels = field_window(n_color, cutoff);
    let full_inf = q_projection_norm(&h, &p_labels, cutoff, None);
    let labels = field_window(n_color, finite_degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let degrees: Vec<f64> = labels
        .iter()
        .map(|label| label_degree(label) as f64)
        .collect();
    let p_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] <= cutoff as f64)
        .collect();
    let q_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] > cutoff as f64)
        .collect();
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let block = |m: &DMatrix<f64>, rows: &[usize], cols: &[usize]| -> DMatrix<f64> {
        DMatrix::from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])])
    };
    let mut a = hw.clone() / s;
    for i in 0..n {
        a[(i, i)] += kappa;
    }
    let r_full = a
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(n, n))
        .expect("A must be nonsingular");
    let r_pp = block(&r_full, &p_idx, &p_idx);
    let k_pp = block(&a, &p_idx, &p_idx);
    let a_qq = block(&a, &q_idx, &q_idx);
    let b_pq = block(&a, &p_idx, &q_idx);
    let k_inv = k_pp
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(p_idx.len(), p_idx.len()))
        .expect("K must be nonsingular");
    let s2 = &a_qq - &b_pq.transpose() * &k_inv * &b_pq;
    let s2_inv = s2
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(q_idx.len(), q_idx.len()))
        .expect("S2 must be nonsingular");
    let correction = &k_inv * &b_pq * &s2_inv * &b_pq.transpose() * &k_inv;
    let lhs = &r_pp - &k_inv;
    let r_scale = max_abs(&lhs).max(1.0);
    let identity_err = max_abs(&(&lhs - &correction));
    assert!(
        identity_err < 1e-9 * r_scale,
        "{name} C={cutoff}: Schur correction identity error {identity_err}"
    );
    let spec_norm = |m: &DMatrix<f64>| -> f64 {
        m.clone()
            .svd(false, false)
            .singular_values
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
    };
    let corr_norm = spec_norm(&correction);
    let compression = dense_hamiltonian(&h, &p_labels);
    let alpha = compression
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let bound = full_inf * full_inf / (kappa * (alpha + kappa * s).powi(2));
    assert!(
        corr_norm <= bound * (1.0 + 1e-9) + 1e-12,
        "{name} C={cutoff}: Schur correction {corr_norm} exceeds bound {bound}"
    );
    assert!(
        corr_norm > 0.0,
        "{name} C={cutoff}: Schur correction must be nonzero"
    );
    // Sharper YA8(c) bound using the proved U4 floor mu on the full h:
    // ||R_QQ|| <= s/(mu + kappa s), so
    // ||R_PP - K^-1|| <= ||Q h P||^2 * s / ((mu + kappa s)(alpha + kappa s)^2).
    // This equals the old bound times `kappa s/(mu + kappa s) < 1` for mu > 0.
    let mu = (g * g / 32.0).powf(1.0 / 3.0);
    let bound_sharp =
        full_inf * full_inf * s / ((mu + kappa * s) * (alpha + kappa * s).powi(2));
    let ratio = kappa * s / (mu + kappa * s);
    assert!(
        (bound_sharp - bound * ratio).abs() < 1e-9 * bound,
        "{name} C={cutoff}: sharp Schur bound factorization mismatch"
    );
    if let Some(old_exact) = exact_c0_old {
        assert!(
            (bound - old_exact).abs() < 1e-9 * old_exact,
            "{name} C={cutoff}: exact C=0 old Schur bound {bound} != {old_exact}"
        );
        // Algebraic U4 relation at g = 1: old/sharp = 1 + 4 mu = 1 + 2^(1/3),
        // so (old/sharp - 1)^3 = 64 mu^3 = 2 exactly.
        let old_to_sharp = bound / bound_sharp;
        let one_plus_cbrt2 = 1.0 + 2.0_f64.cbrt();
        assert!(
            (old_to_sharp - one_plus_cbrt2).abs() < 1e-8 * one_plus_cbrt2,
            "{name} C={cutoff}: old/sharp {old_to_sharp} != 1 + 2^(1/3)"
        );
        assert!(
            ((old_to_sharp - 1.0).powi(3) - 2.0).abs() < 1e-8 * 2.0,
            "{name} C={cutoff}: (old/sharp - 1)^3 != 2"
        );
    }
    assert!(
        bound_sharp < bound,
        "{name} C={cutoff}: U4 floor must sharpen the Schur correction bound"
    );
    assert!(
        corr_norm <= bound_sharp * (1.0 + 1e-9) + 1e-12,
        "{name} C={cutoff}: Schur correction {corr_norm} exceeds sharp bound {bound_sharp}"
    );
    eprintln!(
        "Y8c schur correction {name} C={cutoff} P={} Q={} ||R_PP - K^-1||={:.6e} \
         bound={:.6e} sharp_bound={:.6e} ratio={:.4} id_err={:.3e} \
         alpha_P={:.6e} ||QhP||_inf={:.6e} mu={:.6e}",
        p_idx.len(),
        q_idx.len(),
        corr_norm,
        bound,
        bound_sharp,
        corr_norm / bound,
        identity_err,
        alpha,
        full_inf,
        mu
    );
}

/// YA8(c) exact `k = 0` core Schur bound.  The `k = 0` core has no proved
/// positive infinite-space floor, so `mu = 0` and the sharpened U4 bound
/// reduces to the `kappa`-floor bound
/// `||R_PP - K^(-1)|| <= ||Q h_core P||^2 / (kappa (alpha + kappa s)^2)`.
/// At `C = 0` the window is the single vacuum state; for `SU(2)`, at
/// `g = 1`, `alpha_0^core = <0|h_core|0> = 81/8` and
/// `||Q h_core P||^2 = 2889/32` exactly, so the bound is `23112/6889`.
/// `SU(2)` `C = 2` (dim `46`) and `SU(3)` `C = 0` (dim `1`) extend the
/// table with measured infinite-space numerators and exact window floors.
fn verify_core_schur_bound(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
    exact: Option<(f64, f64, f64)>,
) {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let h = model.k0_core_hamiltonian();
    let p_labels = field_window(n_color, cutoff);
    let core_inf = q_projection_norm(&h, &p_labels, cutoff, None);
    let num2 = core_inf * core_inf;
    if let Some((num2_exact, _, _)) = exact {
        assert!(
            (num2 - num2_exact).abs() < 1e-8 * num2_exact,
            "{name}: core C={cutoff} numerator squared {num2} != exact {num2_exact}"
        );
    }
    let labels = field_window(n_color, finite_degree);
    let hw = dense_hamiltonian(&h, &labels);
    let n = labels.len();
    let degrees: Vec<f64> = labels
        .iter()
        .map(|label| label_degree(label) as f64)
        .collect();
    let p_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] <= cutoff as f64)
        .collect();
    let q_idx: Vec<usize> = (0..n)
        .filter(|&i| degrees[i] > cutoff as f64)
        .collect();
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let block = |m: &DMatrix<f64>, rows: &[usize], cols: &[usize]| -> DMatrix<f64> {
        DMatrix::from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])])
    };
    let mut a = hw.clone() / s;
    for i in 0..n {
        a[(i, i)] += kappa;
    }
    let r_full = a
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(n, n))
        .expect("A must be nonsingular");
    let r_pp = block(&r_full, &p_idx, &p_idx);
    let k_pp = block(&a, &p_idx, &p_idx);
    let a_qq = block(&a, &q_idx, &q_idx);
    let b_pq = block(&a, &p_idx, &q_idx);
    let k_inv = k_pp
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(p_idx.len(), p_idx.len()))
        .expect("K must be nonsingular");
    let s2 = &a_qq - &b_pq.transpose() * &k_inv * &b_pq;
    let s2_inv = s2
        .clone()
        .lu()
        .solve(&DMatrix::<f64>::identity(q_idx.len(), q_idx.len()))
        .expect("S2 must be nonsingular");
    let correction = &k_inv * &b_pq * &s2_inv * &b_pq.transpose() * &k_inv;
    let lhs = &r_pp - &k_inv;
    let identity_err = max_abs(&(&lhs - &correction));
    assert!(
        identity_err < 1e-9 * max_abs(&lhs).max(1.0),
        "{name}: core C={cutoff} Schur correction identity error {identity_err}"
    );
    let corr_norm = correction
        .clone()
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let compression = dense_hamiltonian(&h, &p_labels);
    let alpha = compression
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if let Some((_, alpha_exact, _)) = exact {
        assert!(
            (alpha - alpha_exact).abs() < 1e-8 * alpha_exact,
            "{name}: core C={cutoff} compression floor {alpha} != exact {alpha_exact}"
        );
    }
    let bound = num2 / (kappa * (alpha + kappa * s).powi(2));
    if let Some((_, _, bound_exact)) = exact {
        assert!(
            (bound - bound_exact).abs() < 1e-8 * bound_exact,
            "{name}: core C={cutoff} Schur bound {bound} != exact {bound_exact}"
        );
    }
    assert!(
        corr_norm <= bound * (1.0 + 1e-9) + 1e-12,
        "{name}: core C={cutoff} Schur correction {corr_norm} exceeds bound {bound}"
    );
    assert!(
        corr_norm > 0.0,
        "{name}: core C={cutoff} Schur correction must be nonzero"
    );
    eprintln!(
        "Y8c core schur {name} C={cutoff} finite_deg={finite_degree} P={} Q={} \
         ||R_PP - K^-1||={:.6e} bound={:.6e} ratio={:.4} id_err={:.3e} \
         alpha_core={:.6e} ||QhP||^2={:.6e}",
        p_idx.len(),
        q_idx.len(),
        corr_norm,
        bound,
        corr_norm / bound,
        identity_err,
        alpha,
        num2
    );
}

/// YN16 / YA8(a): empirical finite-window complement-tail floor.  For the
/// field window `degree <= finite_degree` and cutoff `C`, measure the
/// smallest eigenvalue of the compressed complement block `Q h Q` on the
/// states with field degree `> C`.  This is a finite-window diagnostic for
/// the still-open sharp `C`-dependent infinite-space tail floor: it shows
/// how far a proved complement floor could exceed the `C`-independent `U4`
/// floor `mu = (g^2/32)^{1/3}` as `C` grows.  The measured eigenvalue is
/// not an infinite-space bound; only the `U4` floor `mu` is proved for the
/// full operator, and the `k = 0` core has no proved positive floor.
fn verify_complement_tail_floor(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
) -> (f64, f64) {
    verify_complement_tail_floor_at_g(name, n_color, cutoff, finite_degree, 1.0)
}

fn verify_complement_tail_floor_at_g(
    name: &str,
    n_color: u32,
    cutoff: u32,
    finite_degree: u32,
    g: f64,
) -> (f64, f64) {
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, n_color, 1.0, width_a);
    let operators = [
        ("core", model.k0_core_hamiltonian()),
        ("full", model.hamiltonian()),
    ];
    let s = g.powf(2.0 / 3.0);
    let kappa = 0.25_f64;
    let mu = (g * g / 32.0).powf(1.0 / 3.0);
    let mut measured = [0.0_f64; 2];
    for (slot, (kind, h)) in operators.into_iter().enumerate() {
        let labels = field_window(n_color, finite_degree);
        let hw = dense_hamiltonian(&h, &labels);
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert!(
            !q_idx.is_empty(),
            "{name} {kind} C={cutoff}: empty complement in degree {finite_degree} window"
        );
        let h_qq = DMatrix::from_fn(q_idx.len(), q_idx.len(), |i, j| {
            hw[(q_idx[i], q_idx[j])]
        });
        let lambda_min = h_qq
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if kind == "full" {
            assert!(
                lambda_min >= mu - 1e-8,
                "{name} full C={cutoff}: complement floor {lambda_min} below U4 floor {mu}"
            );
        } else {
            assert!(
                lambda_min >= -1e-8,
                "{name} core C={cutoff}: complement floor {lambda_min} must be nonnegative"
            );
        }
        // Heuristic tail norm using the finite-window complement floor.  Only
        // the `U4` column is an infinite-space bound.
        let floor_tail = s / (lambda_min.max(0.0) + kappa * s);
        let u4_tail = s / (mu + kappa * s);
        eprintln!(
            "Y16b complement floor {name} {kind} g={g} C={cutoff} D={finite_degree} \
             Q={} lambda_min(Q h Q)={:.6e} mu={:.6e} ratio_mu={:.4} \
             window_tail={:.6e} u4_tail={:.6e}",
            q_idx.len(),
            lambda_min,
            mu,
            lambda_min / mu,
            floor_tail,
            u4_tail
        );
        measured[slot] = lambda_min;
    }
    (measured[0], measured[1])
}

#[test]
fn finite_window_complement_tail_floor() {
    // Window-degree trend at `C = 0`: compare `D = 2` with `D = 4` for SU(2).
    // `Q_D` is a subspace of the infinite-space complement `Q`, so the
    // finite-window minimum is an *upper* bound on `lambda_min(Q h Q)`, and
    // it cannot increase as `D` grows.
    let (core2, full2) = verify_complement_tail_floor("SU2", SU2_COLORS, 0, 2);
    assert!((core2 - 133.0 / 8.0).abs() < 1e-9, "SU2 C=0 D=2 core floor {core2}");
    assert!((full2 - 237.0 / 8.0).abs() < 1e-9, "SU2 C=0 D=2 full floor {full2}");
    let (core4, full4) = verify_complement_tail_floor("SU2", SU2_COLORS, 0, 4);
    assert!(
        core4 <= core2 + 1e-9 && full4 <= full2 + 1e-9,
        "finite-window complement floor must not increase with D: \
         core {core2} -> {core4}, full {full2} -> {full4}"
    );
    // Cutoff trend at fixed window `D = 4` for SU(2).  `Q` shrinks as `C`
    // grows (`P_C` embeds in `P_{C'}` for `C <= C'`), so the compressed
    // complement minimum cannot decrease with `C`.
    let mut prev_core = core4;
    let mut prev_full = full4;
    for cutoff in 1..=3 {
        let (corec, fullc) = verify_complement_tail_floor("SU2", SU2_COLORS, cutoff, 4);
        assert!(
            corec >= prev_core - 1e-9 && fullc >= prev_full - 1e-9,
            "finite-window complement floor must not decrease with C: \
             core {prev_core} -> {corec}, full {prev_full} -> {fullc} at C={cutoff}"
        );
        prev_core = corec;
        prev_full = fullc;
    }
    // At `C = 2`, `D = 4` the SU(2) complement is exactly the degree-4
    // shell, so the floor equals the exact degree-4 diagonal minimum.
    assert!(
        (prev_core - 185.0 / 8.0).abs() < 1e-9,
        "SU2 C=2 D=4 core floor {prev_core} must equal degree-4 shell minimum 185/8"
    );
    assert!(
        (prev_full - 321.0 / 8.0).abs() < 1e-9,
        "SU2 C=2 D=4 full floor {prev_full} must equal degree-4 shell minimum 321/8"
    );
    let (core3, full3) = verify_complement_tail_floor("SU3", SU3_COLORS, 0, 2);
    assert!((core3 - 97.0 / 2.0).abs() < 1e-9, "SU3 C=0 D=2 core floor {core3}");
    assert!((full3 - 153.0 / 2.0).abs() < 1e-9, "SU3 C=0 D=2 full floor {full3}");
}

/// Lanczos smallest eigenvalue of a symmetric matrix with full
/// reorthogonalization.  Returns `(lambda_min, residual_estimate)`.
fn lanczos_smallest(a: &DMatrix<f64>, steps: usize) -> (f64, f64) {
    let n = a.nrows();
    let mut q = DVector::<f64>::from_iterator(
        n,
        (0..n).map(|i| ((i as f64) * 0.618_033_988_749_895).sin() + 1.0),
    );
    q /= q.norm();
    let mut qs: Vec<DVector<f64>> = Vec::with_capacity(steps);
    let mut q_prev = DVector::<f64>::zeros(n);
    let mut beta_prev = 0.0_f64;
    let mut alphas = Vec::with_capacity(steps);
    let mut betas = Vec::with_capacity(steps);
    for k in 0..steps {
        qs.push(q.clone());
        let mut w = a * &q;
        let alpha = q.dot(&w);
        w -= &q * alpha;
        if k > 0 {
            w -= &q_prev * beta_prev;
        }
        for _ in 0..2 {
            for v in &qs {
                let c = v.dot(&w);
                w -= v * c;
            }
        }
        let beta = w.norm();
        alphas.push(alpha);
        betas.push(beta);
        if beta < 1e-12 || k + 1 == steps {
            break;
        }
        q_prev = q;
        q = w / beta;
        beta_prev = beta;
    }
    let m = alphas.len();
    let mut t = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        t[(i, i)] = alphas[i];
        if i + 1 < m {
            t[(i, i + 1)] = betas[i];
            t[(i + 1, i)] = betas[i];
        }
    }
    let eig = t.symmetric_eigen();
    let mut idx = 0usize;
    for i in 1..m {
        if eig.eigenvalues[i] < eig.eigenvalues[idx] {
            idx = i;
        }
    }
    let lambda = eig.eigenvalues[idx];
    let residual = betas[m - 1].abs() * eig.eigenvectors[(m - 1, idx)].abs();
    (lambda, residual)
}

/// Sparse column-major Hamiltonian on a finite window, built by applying
/// the operator to each basis label.  Used for windows too large for a
/// dense matrix (the `D = 8` SU(2) core window has `16414` states).
fn sparse_hamiltonian(h: &InnerExpr, labels: &[JointOuterBasis]) -> Vec<Vec<(usize, f64)>> {
    let index: BTreeMap<_, usize> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| (l.clone(), i))
        .collect();
    let mut cols = vec![Vec::<(usize, f64)>::new(); labels.len()];
    for (j, label) in labels.iter().enumerate() {
        for (target, amp) in apply(h, &base(label)) {
            if let Some(&i) = index.get(&target) {
                assert!(
                    amp.im.abs() < 1e-9,
                    "k0 Hamiltonian matrix must be real, got {amp}"
                );
                cols[j].push((i, amp.re));
            }
        }
    }
    cols
}

/// Sparse matrix-vector product `y = A x` from column lists.
fn sparse_matvec(cols: &[Vec<(usize, f64)>], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; cols.len()];
    for (j, col) in cols.iter().enumerate() {
        let xj = x[j];
        if xj == 0.0 {
            continue;
        }
        for &(i, v) in col {
            y[i] += v * xj;
        }
    }
    y
}

/// Lanczos smallest eigenvalue for a sparse symmetric matrix with full
/// reorthogonalization.  Returns `(lambda_min, residual_estimate)`.
fn lanczos_smallest_sparse(cols: &[Vec<(usize, f64)>], steps: usize) -> (f64, f64) {
    let n = cols.len();
    let mut q = DVector::<f64>::from_iterator(
        n,
        (0..n).map(|i| ((i as f64) * 0.618_033_988_749_895).sin() + 1.0),
    );
    q /= q.norm();
    let mut qs: Vec<DVector<f64>> = Vec::with_capacity(steps);
    let mut q_prev = DVector::<f64>::zeros(n);
    let mut beta_prev = 0.0_f64;
    let mut alphas = Vec::with_capacity(steps);
    let mut betas = Vec::with_capacity(steps);
    for k in 0..steps {
        qs.push(q.clone());
        let y = sparse_matvec(cols, q.as_slice());
        let mut w = DVector::<f64>::from_column_slice(&y);
        let alpha = q.dot(&w);
        w -= &q * alpha;
        if k > 0 {
            w -= &q_prev * beta_prev;
        }
        for _ in 0..2 {
            for v in &qs {
                let c = v.dot(&w);
                w -= v * c;
            }
        }
        let beta = w.norm();
        alphas.push(alpha);
        betas.push(beta);
        if beta < 1e-12 || k + 1 == steps {
            break;
        }
        q_prev = q;
        q = w / beta;
        beta_prev = beta;
    }
    let m = alphas.len();
    let mut t = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        t[(i, i)] = alphas[i];
        if i + 1 < m {
            t[(i, i + 1)] = betas[i];
            t[(i + 1, i)] = betas[i];
        }
    }
    let eig = t.symmetric_eigen();
    let mut idx = 0usize;
    for i in 1..m {
        if eig.eigenvalues[i] < eig.eigenvalues[idx] {
            idx = i;
        }
    }
    let lambda = eig.eigenvalues[idx];
    let residual = betas[m - 1].abs() * eig.eigenvectors[(m - 1, idx)].abs();
    (lambda, residual)
}

/// Finite-window diagnostic at `D = 6`: extend the SU(2) `k = 0` core
/// complement trend `D = 2 -> 4 -> 6` at `C = 0`.  The `D = 6` window has
/// `3544` states, so the smallest eigenvalue is computed by Lanczos.
/// Only the finite-window value is reported; the sharp `C`-dependent
/// infinite-space core tail floor remains open.
#[test]
fn finite_window_core_tail_floor_d6() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
    let labels = field_window(SU2_COLORS, 6);
    assert_eq!(labels.len(), 3544, "SU2 D=6 field window dimension");
    let h_core = model.k0_core_hamiltonian();
    let hw = dense_hamiltonian(&h_core, &labels);
    let mut prev = -1.0_f64;
    for (cutoff, expected_q, expected_lambda) in [
        (0_u32, 3543_usize, 7.724383_f64),
        (2, 3498, 14.50356),
        (4, 3003, 29.625),
    ] {
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            q_idx.len(),
            expected_q,
            "SU2 D=6 C={cutoff} complement dimension"
        );
        let h_qq = DMatrix::from_fn(q_idx.len(), q_idx.len(), |i, j| {
            hw[(q_idx[i], q_idx[j])]
        });
        let (lambda_min, residual) = lanczos_smallest(&h_qq, 300);
        eprintln!(
            "Y16b complement floor SU2 core g={g} C={cutoff} D=6 Q={} \
             lambda_min={:.6e} lanczos_residual={:.3e}",
            q_idx.len(),
            lambda_min,
            residual
        );
        assert!(
            residual < 1e-5,
            "SU2 D=6 C={cutoff} core Lanczos did not converge: residual {residual:.3e}"
        );
        assert!(
            lambda_min >= -1e-8,
            "SU2 D=6 C={cutoff} core complement floor {lambda_min} must be nonnegative"
        );
        assert!(
            (lambda_min - expected_lambda).abs() < 1e-4,
            "SU2 D=6 C={cutoff} core complement floor {lambda_min} \
             differs from expected {expected_lambda}"
        );
        if cutoff > 0 {
            assert!(
                lambda_min >= prev - 1e-6,
                "SU2 D=6 core complement floor must not decrease with C: \
                 {prev} -> {lambda_min} at C={cutoff}"
            );
        }
        if cutoff == 0 {
            assert!(
                lambda_min <= 10.450399914 + 1e-6,
                "SU2 D=6 C=0 core complement floor {lambda_min} must not exceed D=4 floor"
            );
        }
        if cutoff == 2 {
            assert!(
                lambda_min <= 185.0 / 8.0 + 1e-6,
                "SU2 D=6 C=2 core complement floor {lambda_min} must not exceed D=4 floor"
            );
        }
        prev = lambda_min;
    }
}

/// YN16 / YA8(a): rigorous infinite-space quadratic lower bound on the
/// k-vacuum block of the full Hamiltonian.  On the k-free subspace
/// `P_k h(g) P_k = h_core(g) + g^{-2/3} sum_m Q_m^2`, and
/// `h_core >= (1/(2 wa^2)) sum_m p_m^2`.  With `A = 1/(8 wa^2) + wa^2`,
/// `B = wa^2 - 1/(8 wa^2)` and `wa = g^{-1/3}`, the single-mode quadratic
/// part is `A (2N + 1) + B (a^dag^2 + a^2)`.  Positivity of `Q^2` and
/// `4 p^2` gives `|(a^dag^2 + a^2)| <= 2N + 1`, so the quadratic part is
/// bounded below by `(A - |B|)(2N + M)` with
/// `A - |B| = min(g^{2/3}/4, 2 g^{-2/3})`.  In the even A-parity sector
/// the tail degree `> C` starts at `N_min = 2 (C/2 + 1)`, giving
/// `floor_kvac = min(g^{2/3}/4, 2 g^{-2/3})(2 N_min + M)`.  This is a
/// rigorous infinite-space bound on the k-vacuum block only; k-excited
/// states are not covered and the full-space sharp tail floor stays open.
#[test]
fn k_vacuum_quadratic_tail_floor_bound() {
    for g in [0.25_f64, 0.5, 1.0, 2.0] {
        for cutoff in [0_u32, 2] {
            let finite_degree = cutoff + 2;
            let (_core, full) = verify_complement_tail_floor_at_g(
                "SU2", SU2_COLORS, cutoff, finite_degree, g);
            let m = 3.0 * SU2_COLORS as f64;
            let n_min = 2.0 * ((cutoff / 2 + 1) as f64);
            let coeff = (g.powf(2.0 / 3.0) / 4.0)
                .min(2.0 * g.powf(-2.0 / 3.0));
            let bound = coeff * (2.0 * n_min + m);
            assert!(
                full >= bound - 1e-8,
                "SU2 g={g} C={cutoff}: full floor {full} below k-vacuum quadratic bound {bound}"
            );
            let spectral = m / 2.0_f64.sqrt();
            assert!(
                full >= spectral - 1e-8,
                "SU2 g={g} C={cutoff}: full floor {full} below k-vacuum exact spectrum floor {spectral}"
            );
            eprintln!(
                "Y16n k-vacuum quadratic bound SU2 g={g} C={cutoff} \
                 N_min={n_min} coeff={coeff:.6e} bound={bound:.6e} \
                 spectral={spectral:.6e} full_floor={full:.6e}"
            );
        }
    }
    let g = 1.0_f64;
    let (_core, full) = verify_complement_tail_floor_at_g(
        "SU3", SU3_COLORS, 0, 2, g);
    let m = 3.0 * SU3_COLORS as f64;
    let n_min = 2.0_f64;
    let coeff = g.powf(2.0 / 3.0) / 4.0;
    let bound = coeff * (2.0 * n_min + m);
    assert!(
        full >= bound - 1e-8,
        "SU3 g={g} C=0: full floor {full} below k-vacuum quadratic bound {bound}"
    );
    assert!(
        (bound - 7.0).abs() < 1e-12,
        "SU3 g=1 C=0 k-vacuum quadratic bound {bound} != 7"
    );
    let spectral = m / 2.0_f64.sqrt();
    assert!(
        (spectral - 12.0 * 2.0_f64.sqrt()).abs() < 1e-12,
        "SU3 g=1 C=0 k-vacuum exact spectrum floor {spectral} != 12 sqrt(2)"
    );
    assert!(
        full >= spectral - 1e-8,
        "SU3 g={g} C=0: full floor {full} below k-vacuum exact spectrum floor {spectral}"
    );
    eprintln!(
        "Y16n k-vacuum quadratic bound SU3 g={g} C=0 N_min={n_min} \
         bound={bound:.6e} spectral={spectral:.6e} full_floor={full:.6e}"
    );
}

/// `qym-y16p-*`: the dispersion is a sum of squares and the k-vacuum block is
/// only a compression.  A squeezed k canonical pair obeys `Q = exp(-r) Q_b`,
/// so its moment `<Q^2> = exp(-2 r)` goes to zero while field moments stay
/// fixed.  The full-space floor therefore reduces to the `k = 0` core floor;
/// the k-vacuum compression floor `M / sqrt(2)` is not a full-space bound.
#[test]
fn k_squeeze_dispersion_reduction_and_core_floor() {
    let dim = 5usize;
    let mut adag = DMatrix::<f64>::zeros(dim, dim);
    let mut a = DMatrix::<f64>::zeros(dim, dim);
    for n in 0..dim {
        if n + 1 < dim {
            adag[(n + 1, n)] = ((n + 1) as f64).sqrt();
        }
        if n > 0 {
            a[(n - 1, n)] = (n as f64).sqrt();
        }
    }
    let q = &adag + &a;
    let q2 = &q * &q;
    let q2_vac = q2[(0, 0)];
    assert!(
        (q2_vac - 1.0).abs() < 1e-12,
        "k-vacuum <Q^2> = {q2_vac} != 1"
    );
    for r in [0.0_f64, 0.25, 0.5, 1.0, 2.0] {
        let t = (-r).exp();
        let cosh = (t + 1.0 / t) / 2.0;
        let sinh = (1.0 / t - t) / 2.0;
        let as_ = &a * cosh - &adag * sinh;
        let as_dag = &adag * cosh - &a * sinh;
        let qs = &as_dag + &as_;
        let mut err: f64 = 0.0;
        for i in 0..dim - 1 {
            for j in 0..dim - 1 {
                err = err.max((qs[(i, j)] - t * q[(i, j)]).abs());
            }
        }
        assert!(err < 1e-12, "squeezed Q scaling error {err} at r={r}");
        let qs2 = &qs * &qs;
        let moment = qs2[(0, 0)];
        assert!(
            (moment - t * t).abs() < 1e-12,
            "squeezed <Q^2> = {moment} != exp(-2 r) = {}",
            t * t
        );
        assert!(
            moment <= q2_vac + 1e-12,
            "squeezing must not increase <Q^2>"
        );
    }
    // Dispersion expectation on a product squeezed-k x field-vacuum state:
    // c * <Q_k^2> * <q_A^2> = c * exp(-2 r).
    let c = 7.5_f64;
    let mut last = f64::INFINITY;
    for r in [0.0_f64, 0.5, 1.0, 2.0, 4.0] {
        let t = (-r).exp();
        let expectation = c * (t * t) * q2_vac;
        assert!(
            expectation < last,
            "dispersion expectation must decrease with squeezing"
        );
        last = expectation;
    }
    assert!(
        last < 1e-3 * c,
        "squeezed dispersion expectation {last} should vanish relative to {c}"
    );
    // On the k-vacuum compression the dispersion adds a positive amount to
    // the finite-window complement floor; in full space the squeezed k state
    // removes it, so the full-space tail floor reduces to the core floor.
    let (core, full) = verify_complement_tail_floor_at_g("SU2", SU2_COLORS, 0, 4, 1.0);
    assert!(
        full > core + 1e-6,
        "k-vacuum finite-window full floor {full} must exceed core floor {core}"
    );
    eprintln!(
        "Y16p k-squeeze reduction SU2 g=1 C=0 D=4 core={core:.6e} \
         k_vacuum_full={full:.6e} dispersion_gap={:.6e}",
        full - core
    );
}

/// YN16 / YA8(a): general-`g` scaling of the finite-window complement floor.
/// With `width_a = g^{-1/3}` the `k = 0` core obeys the exact dilation
/// identity `h_core(g) = g^{2/3} h_core(1)` (the `.cdb` `qym-y16h-*`
/// checks), so the truncated complement floor must equal `g^{2/3}` times
/// its `g = 1` value.  The full operator adds the nonnegative dispersion
/// term, so its compressed complement floor is at least the core floor.
/// These remain finite-window diagnostics; the sharp `C`-dependent
/// infinite-space tail floor remains open.
#[test]
fn finite_window_complement_general_g_scaling() {
    let gs = [0.25_f64, 0.5, 1.0, 2.0];
    let core1 = 133.0 / 8.0;
    for g in gs {
        let (core, full) = verify_complement_tail_floor_at_g("SU2", SU2_COLORS, 0, 2, g);
        let s = g.powf(2.0 / 3.0);
        let expected_core = s * core1;
        assert!(
            (core - expected_core).abs() < 1e-9 * expected_core.max(1.0),
            "SU2 core g={g}: floor {core} != g^(2/3) * 133/8 = {expected_core}"
        );
        let mu = (g * g / 32.0).powf(1.0 / 3.0);
        assert!(
            full >= mu - 1e-8,
            "SU2 full g={g}: floor {full} below U4 floor {mu}"
        );
        assert!(
            full >= core - 1e-8,
            "SU2 full g={g}: floor {full} below core floor {core}"
        );
        // The compression is linear in `g` at fixed width choice: the
        // dispersion term enters with `g^{-2/3}` and its `D = 2, C = 0`
        // complement floor is `13`, so the full floor is
        // `(133/8) g^{2/3} + 13 g^{-2/3}` to numerical precision.
        let expected_full = s * core1 + 13.0 / s;
        assert!(
            (full - expected_full).abs() < 1e-8 * expected_full,
            "SU2 full g={g}: floor {full} != (133/8) g^(2/3) + 13 g^(-2/3) = {expected_full}"
        );
        eprintln!(
            "Y16b g-scaling SU2 C=0 D=2 g={g} core={:.6e} core/g^(2/3)={:.6} \
             full={:.6e} full/g^(2/3)={:.6e}",
            core,
            core / s,
            full,
            full / s
        );
    }
    // The same dilation decomposition holds for `SU(3)` at `C = 0`, `D = 2`:
    // the core floor is `(97/2) g^{2/3}` and the dispersion complement floor
    // is `28`, so the full floor is `(97/2) g^{2/3} + 28 g^{-2/3}`.
    let su3_core1 = 97.0 / 2.0;
    for g in [0.5_f64, 1.0, 2.0] {
        let (core, full) = verify_complement_tail_floor_at_g("SU3", SU3_COLORS, 0, 2, g);
        let s = g.powf(2.0 / 3.0);
        let expected_core = s * su3_core1;
        assert!(
            (core - expected_core).abs() < 1e-8 * expected_core.max(1.0),
            "SU3 core g={g}: floor {core} != g^(2/3) * 97/2 = {expected_core}"
        );
        let mu = (g * g / 32.0).powf(1.0 / 3.0);
        assert!(
            full >= mu - 1e-8,
            "SU3 full g={g}: floor {full} below U4 floor {mu}"
        );
        assert!(
            full >= core - 1e-8,
            "SU3 full g={g}: floor {full} below core floor {core}"
        );
        let expected_full = s * su3_core1 + 28.0 / s;
        assert!(
            (full - expected_full).abs() < 1e-8 * expected_full,
            "SU3 full g={g}: floor {full} != (97/2) g^(2/3) + 28 g^(-2/3) = {expected_full}"
        );
        eprintln!(
            "Y16b g-scaling SU3 C=0 D=2 g={g} core={:.6e} core/g^(2/3)={:.6} \
             full={:.6e} full/g^(2/3)={:.6e}",
            core,
            core / s,
            full,
            full / s
        );
    }
    // `SU(2)` `C = 2`, `D = 4`: at `g = 1` the exact floors are `185/8`
    // (core) and `321/8` (full).  The dilation part must scale as
    // `g^{2/3}`; the dispersion complement floor is `17` if the two
    // minimisers agree, so test the same decomposition away from `g = 1`.
    let su2_c2_core1 = 185.0 / 8.0;
    for g in [0.5_f64, 2.0] {
        let (core, full) = verify_complement_tail_floor_at_g("SU2", SU2_COLORS, 2, 4, g);
        let s = g.powf(2.0 / 3.0);
        let expected_core = s * su2_c2_core1;
        assert!(
            (core - expected_core).abs() < 1e-8 * expected_core.max(1.0),
            "SU2 C=2 D=4 core g={g}: floor {core} != g^(2/3) * 185/8 = {expected_core}"
        );
        let mu = (g * g / 32.0).powf(1.0 / 3.0);
        assert!(
            full >= mu - 1e-8,
            "SU2 C=2 D=4 full g={g}: floor {full} below U4 floor {mu}"
        );
        assert!(
            full >= core - 1e-8,
            "SU2 C=2 D=4 full g={g}: floor {full} below core floor {core}"
        );
        let expected_full = s * su2_c2_core1 + 17.0 / s;
        assert!(
            (full - expected_full).abs() < 1e-8 * expected_full,
            "SU2 C=2 D=4 full g={g}: floor {full} != (185/8) g^(2/3) + 17 g^(-2/3) = {expected_full}"
        );
        eprintln!(
            "Y16b g-scaling SU2 C=2 D=4 g={g} core={:.6e} core/g^(2/3)={:.6} \
             full={:.6e} full/g^(2/3)={:.6e}",
            core,
            core / s,
            full,
            full / s
        );
    }
    // `SU(2)` `C = 0`, `D = 4`: here the complement contains degrees `2` and
    // `4`, so the core minimiser is off-diagonal and the floor at `g = 1` is
    // below `133/8`.  The core operator still scales exactly by the dilation
    // identity; the full floor is measured to check whether the simple
    // `core(g) + dispersion/g^{2/3}` decomposition survives off-diagonal
    // mixing.  It is not assumed here: only `full >= core` and the U4 floor
    // are asserted.
    let mut core_at_one = 0.0_f64;
    for g in [1.0_f64, 0.5, 2.0] {
        let (core, full) = verify_complement_tail_floor_at_g("SU2", SU2_COLORS, 0, 4, g);
        let s = g.powf(2.0 / 3.0);
        if g == 1.0 {
            core_at_one = core;
        } else {
            let expected_core = s * core_at_one;
            assert!(
                (core - expected_core).abs() < 1e-8 * expected_core.max(1.0),
                "SU2 C=0 D=4 core g={g}: floor {core} != g^(2/3) * {core_at_one} = {expected_core}"
            );
        }
        let mu = (g * g / 32.0).powf(1.0 / 3.0);
        assert!(
            full >= mu - 1e-8,
            "SU2 C=0 D=4 full g={g}: floor {full} below U4 floor {mu}"
        );
        assert!(
            full >= core - 1e-8,
            "SU2 C=0 D=4 full g={g}: floor {full} below core floor {core}"
        );
        eprintln!(
            "Y16b g-scaling SU2 C=0 D=4 g={g} core={:.6e} core/g^(2/3)={:.6} \
             full={:.6e} full/g^(2/3)={:.6e}",
            core,
            core / s,
            full,
            full / s
        );
    }
}

/// YN16 / YA8(a): resolve the SU(3) `D = 2` window by field degree.
/// The window contains only the vacuum (`d = 0`, one state) and the
/// degree-2 shell (`d = 2`, 300 states), so the `C = 0` complement is
/// exactly the degree-2 shell and its floor is its exact diagonal minimum
/// (`97/2` core, `153/2` full).  The operator has the same degree band
/// `{0, 2, 4}`; in this window the only nonzero off-diagonal block is
/// `(0, 2)`.  This is a finite-window diagnostic only; the sharp
/// `C`-dependent infinite-space tail floor remains open.
#[test]
fn finite_window_complement_su3_degree_shells() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU3_COLORS, 1.0, width_a);
    let labels = field_window(SU3_COLORS, 2);
    let degrees: Vec<u32> = labels.iter().map(label_degree).collect();
    let max_degree = *degrees.iter().max().unwrap();
    assert_eq!(labels.len(), 301, "SU3 D=2 window size");
    let hw_core = dense_hamiltonian(&model.k0_core_hamiltonian(), &labels);
    let hw_full = dense_hamiltonian(&model.hamiltonian(), &labels);
    let shells: Vec<Vec<usize>> = (0..=max_degree)
        .map(|d| {
            (0..labels.len())
                .filter(|&i| degrees[i] == d)
                .collect()
        })
        .collect();
    assert!(shells[0].len() == 1, "SU3: vacuum shell must have one state");
    assert!(shells[1].is_empty(), "SU3: no degree-1 states");
    assert!(shells[2].len() == 300, "SU3: degree-2 shell size");
    for (kind, hw) in [("core", &hw_core), ("full", &hw_full)] {
        for (rows, cols) in [(0_usize, 0_usize), (2, 2)] {
            let block = DMatrix::from_fn(shells[rows].len(), shells[cols].len(), |i, j| {
                hw[(shells[rows][i], shells[cols][j])]
            });
            let min_eig = block
                .symmetric_eigen()
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            eprintln!(
                "Y16b degree shell SU3 {kind} d={rows} dim={} diagonal_min={:.6e}",
                shells[rows].len(),
                min_eig
            );
            if rows == 2 {
                let expected = if kind == "core" { 97.0 / 2.0 } else { 153.0 / 2.0 };
                assert!(
                    (min_eig - expected).abs() < 1e-9,
                    "SU3 {kind}: degree-2 diagonal minimum {min_eig} != {expected}"
                );
            }
        }
        // Only the (0, 2) off-diagonal block may be nonzero in this window.
        for (d, rows) in shells.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            for (d2, cols) in shells.iter().enumerate() {
                if cols.is_empty() || d2 < d {
                    continue;
                }
                let block = DMatrix::from_fn(rows.len(), cols.len(), |i, j| {
                    hw[(rows[i], cols[j])]
                });
                let norm = block
                    .clone()
                    .svd(false, false)
                    .singular_values
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                let diff = d2 - d;
                if diff == 0 || diff == 2 || diff == 4 {
                    eprintln!(
                        "Y16b degree band SU3 {kind} ({d},{d2}) norm={:.6e}",
                        norm
                    );
                } else {
                    assert!(
                        norm < 1e-9,
                        "SU3 {kind} degree block ({d},{d2}) must vanish, got norm {norm}"
                    );
                }
            }
        }
    }
    // On each field-degree shell the full operator differs from the core by
    // the scalar dispersion `g^{-2/3} (2 N + M)`, with `M = 3 n_color`.
    // Here `g = 1`, `M = 24`: `24` on `d = 0`, `28` on `d = 2`.
    for (d, rows) in shells.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let shift = 2.0 * d as f64 + 3.0 * SU3_COLORS as f64;
        for &i in rows {
            for &j in rows {
                let delta = hw_full[(i, j)] - hw_core[(i, j)];
                let target = if i == j { shift } else { 0.0 };
                assert!(
                    (delta - target).abs() < 1e-9,
                    "SU3 shell difference at degree {d} ({i},{j}): {delta} != {target}"
                );
            }
        }
    }
}

/// YN16 / YA8(a): resolve the finite-window complement floor by field
/// degree shell, and check that the operator `h` is banded in field degree
/// with offsets `{0, 2, 4}`.  The band structure is exact for the Mehler
/// operator: the quadratic part changes the degree by at most 2 and the
/// quartic part by at most 4, and both conserve the degree parity.  This is
/// a finite-window diagnostic only; the sharp `C`-dependent infinite-space
/// tail floor remains open.
#[test]
fn finite_window_complement_degree_shells() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
    let labels = field_window(SU2_COLORS, 4);
    let degrees: Vec<u32> = labels.iter().map(label_degree).collect();
    let max_degree = *degrees.iter().max().unwrap();
    let hw_core = dense_hamiltonian(&model.k0_core_hamiltonian(), &labels);
    let hw_full = dense_hamiltonian(&model.hamiltonian(), &labels);
    let shells: Vec<Vec<usize>> = (0..=max_degree)
        .map(|d| {
            (0..labels.len())
                .filter(|&i| degrees[i] == d)
                .collect()
        })
        .collect();
    for (kind, hw) in [("core", &hw_core), ("full", &hw_full)] {
        let mut diagonal_min = vec![0.0_f64; shells.len()];
        for (d, idx) in shells.iter().enumerate() {
            if idx.is_empty() {
                continue;
            }
            let block = DMatrix::from_fn(idx.len(), idx.len(), |i, j| {
                hw[(idx[i], idx[j])]
            });
            let min_eig = block
                .symmetric_eigen()
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            diagonal_min[d] = min_eig;
            eprintln!(
                "Y16b degree shell SU2 {kind} d={d} dim={} diagonal_min={:.6e}",
                idx.len(),
                min_eig
            );
        }
        for (d, rows) in shells.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            for (d2, cols) in shells.iter().enumerate() {
                if cols.is_empty() || d2 < d {
                    continue;
                }
                let block = DMatrix::from_fn(rows.len(), cols.len(), |i, j| {
                    hw[(rows[i], cols[j])]
                });
                let norm = block
                    .clone()
                    .svd(false, false)
                    .singular_values
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                let diff = d2 - d;
                if diff == 0 || diff == 2 || diff == 4 {
                    eprintln!(
                        "Y16b degree band SU2 {kind} ({d},{d2}) norm={:.6e}",
                        norm
                    );
                } else {
                    assert!(
                        norm < 1e-9,
                        "SU2 {kind} degree block ({d},{d2}) must vanish, got norm {norm}"
                    );
                }
            }
        }
        // Odd field degrees are absent from the field window, so `Q_{C=0}`
        // equals `Q_{C=1}` and `Q_{C=2}` equals `Q_{C=3}`.  That explains the
        // odd-cutoff plateaus in `finite_window_complement_tail_floor`.
        for odd in [1_usize, 3] {
            assert!(
                shells[odd].is_empty(),
                "SU2 {kind}: field window must have no degree-{odd} states"
            );
        }
        // Exact diagonal shell minima.  The degree-4 shell is the `C = 2`
        // complement, so its minimum equals the `C = 2` complement floor.
        let (d2_min, d4_min) = if kind == "core" {
            (133.0 / 8.0, 185.0 / 8.0)
        } else {
            (237.0 / 8.0, 321.0 / 8.0)
        };
        assert!((diagonal_min[2] - d2_min).abs() < 1e-9,
            "SU2 {kind}: degree-2 diagonal minimum {}", diagonal_min[2]);
        assert!((diagonal_min[4] - d4_min).abs() < 1e-9,
            "SU2 {kind}: degree-4 diagonal minimum {}", diagonal_min[4]);
        // The `C = 0` complement floor is below both diagonal shell minima:
        // the (2,4) band coupling lowers the minimum by about 6.2 (core) or
        // 10.0 (full).
        let c0_min = if kind == "core" {
            10.450399914_f64
        } else {
            19.595728_f64
        };
        let min_diag = diagonal_min[2].min(diagonal_min[4]);
        let drop = min_diag - c0_min;
        assert!(
            drop > 5.5 && drop < 10.5,
            "SU2 {kind}: (2,4) band coupling drop {drop}"
        );
    }
    // On each field-degree shell the full operator differs from the core by
    // the scalar dispersion `g^{-2/3} (2 N + M)`, with `M = 3 n_color`.
    // Here `g = 1`, `M = 9`: `13` on `d = 2`, `17` on `d = 4`.
    for (d, rows) in shells.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let shift = 2.0 * d as f64 + 3.0 * SU2_COLORS as f64;
        for &i in rows {
            for &j in rows {
                let delta = hw_full[(i, j)] - hw_core[(i, j)];
                let target = if i == j { shift } else { 0.0 };
                assert!(
                    (delta - target).abs() < 1e-9,
                    "SU2 shell difference at degree {d} ({i},{j}): {delta} != {target}"
                );
            }
        }
    }
}

fn label_occupation_vec(label: &JointOuterBasis, coords: usize) -> Vec<u32> {
    let mut occ = vec![0u32; coords];
    if let Some((inner, _)) = label.inner_occupations().first() {
        for (mode, n) in inner.bosons() {
            if (*mode as usize) < coords {
                occ[*mode as usize] = *n;
            }
        }
    }
    occ
}

/// YN16 / YA8(a): the full-minus-core shell identity holds beyond the dense
/// windows.  On the k-free subspace with fixed amplitude degree `N`, the
/// dispersion block equals `g^{-2/3} (2N + 3 n_color) I` (the exact
/// operator identity verified symbolically in `docs/qym_magnetic_packet.cdb`,
/// `qym-y16k-*`).  Here we apply the live operators to single k-free basis
/// states of degree `6` (`SU(2)`, beyond the `D = 4` window) and degree `4`
/// (`SU(3)`, beyond the `D = 2` window), and check every k-free same-degree
/// component of `(h_full - h_core) |state>`.  The non-k-free or
/// degree-changing components are allowed to be nonzero; this is a
/// finite-degree action check, not a proof of the sharp infinite-space tail
/// floor.
#[test]
fn degree_shell_scalar_identity_beyond_window() {
    for g in [0.5_f64, 1.0, 2.0] {
        let width_a = g.powf(-1.0 / 3.0);
        let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
        let degree = 6u32;
        let coords = 3 + 3 * SU2_COLORS as usize;
        let mut occ = vec![0u32; coords];
        occ[3] = degree;
        let label = model.one_particle_basis(&occ);
        let state = base(&label);
        let h_core = model.k0_core_hamiltonian();
        let h_full = model.hamiltonian();
        let mut diff = apply(&h_full, &state);
        add_scaled(&mut diff, &apply(&h_core, &state), C::from(-1.0));
        let expected =
            g.powf(-2.0 / 3.0) * (2.0 * degree as f64 + 3.0 * SU2_COLORS as f64);
        let mut other_norm = 0.0_f64;
        for (target, amp) in &diff {
            let occ_t = label_occupation_vec(target, coords);
            let k_free_same = occ_t[..3].iter().all(|&n| n == 0)
                && occ_t[3..].iter().sum::<u32>() == degree;
            if k_free_same {
                let want = if target == &label { expected } else { 0.0 };
                assert!(
                    (amp.re - want).abs() < 1e-8 * expected.max(1.0),
                    "SU2 g={g} degree={degree}: k-free same-degree component {amp} != {want}"
                );
                assert!(
                    amp.im.abs() < 1e-9,
                    "SU2 g={g} degree={degree}: dispersion must be real, got {amp}"
                );
            } else {
                other_norm = other_norm.max(amp.norm());
            }
        }
        // D also couples to k-excited or other-degree states, so the shell
        // identity is a block statement only.
        assert!(
            other_norm > 1e-6,
            "SU2 g={g} degree={degree}: expected nonzero off-block dispersion action"
        );
        eprintln!(
            "Y16b beyond-window SU2 g={g} degree={degree} shift={expected:.6} \
             max_off_block={other_norm:.6e}"
        );
    }
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU3_COLORS, 1.0, width_a);
    let degree = 4u32;
    let coords = 3 + 3 * SU3_COLORS as usize;
    let mut occ = vec![0u32; coords];
    occ[3] = degree;
    let label = model.one_particle_basis(&occ);
    let state = base(&label);
    let h_core = model.k0_core_hamiltonian();
    let h_full = model.hamiltonian();
    let mut diff = apply(&h_full, &state);
    add_scaled(&mut diff, &apply(&h_core, &state), C::from(-1.0));
    let expected = g.powf(-2.0 / 3.0) * (2.0 * degree as f64 + 3.0 * SU3_COLORS as f64);
    let mut other_norm = 0.0_f64;
    for (target, amp) in &diff {
        let occ_t = label_occupation_vec(target, coords);
        let k_free_same = occ_t[..3].iter().all(|&n| n == 0)
            && occ_t[3..].iter().sum::<u32>() == degree;
        if k_free_same {
            let want = if target == &label { expected } else { 0.0 };
            assert!(
                (amp.re - want).abs() < 1e-8 * expected.max(1.0),
                "SU3 g={g} degree={degree}: k-free same-degree component {amp} != {want}"
            );
            assert!(amp.im.abs() < 1e-9, "SU3 dispersion must be real, got {amp}");
        } else {
            other_norm = other_norm.max(amp.norm());
        }
    }
    assert!(other_norm > 1e-6, "SU3 expected nonzero off-block dispersion action");
    eprintln!(
        "Y16b beyond-window SU3 g={g} degree={degree} shift={expected:.6} \
         max_off_block={other_norm:.6e}"
    );
}

/// YN16 / YA8(a): live check of the degree +/-2 blocks of the k-vacuum
/// dispersion operator beyond the dense windows, corresponding to the
/// exact symbolic `qym-y16l-*` block in `docs/qym_magnetic_packet.cdb`.
/// On the k-free subspace `D = P_k (h_full - h_core) P_k = sum_m q_m^2`:
///   P_{k=0, d} D P_{k=0, d} = (2 d + M) I,
///   P_{k=0, d+2} D P_{k=0, d} = sum_m (a_m^dag)^2,
///   P_{k=0, d-2} D P_{k=0, d} = sum_m a_m^2,
/// with all other degree offsets zero.  Starting from the normalized Fock
/// state with two amplitude quanta in mode 0, the degree-4 components carry
/// the ladder factors `sqrt(12)` (same mode) and `sqrt(2)` (one pair in a
/// different mode); the degree-0 component carries `sqrt(2)`.  This is a
/// finite-degree action check, not a proof of the sharp infinite-space
/// tail floor.
#[test]
fn dispersion_k_vacuum_offdiagonal_blocks() {
    let coords = 3 + 3 * SU2_COLORS as usize;
    let amplitude_modes = 3 * SU2_COLORS as usize;
    let degree = 2u32;
    let mut occ = vec![0u32; coords];
    occ[3] = degree;
    for g in [0.5_f64, 1.0, 2.0] {
        let width_a = g.powf(-1.0 / 3.0);
        let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
        let src = model.one_particle_basis(&occ);
        let state = base(&src);
        let h_core = model.k0_core_hamiltonian();
        let h_full = model.hamiltonian();
        let mut diff = apply(&h_full, &state);
        add_scaled(&mut diff, &apply(&h_core, &state), C::from(-1.0));
        let scale = g.powf(-2.0 / 3.0);
        let diag = scale * (2.0 * degree as f64 + 3.0 * SU2_COLORS as f64);
        let mut expected: BTreeMap<JointOuterBasis, f64> = BTreeMap::new();
        expected.insert(src.clone(), diag);
        // Lowering 2 -> 0 via a_0^2: sqrt(2 * 1).
        let occ_low = vec![0u32; coords];
        *expected
            .entry(model.one_particle_basis(&occ_low))
            .or_insert(0.0) += scale * (2.0_f64).sqrt();
        // Raising 2 -> 4 via sum_m (a_m^dag)^2.
        let mut occ_same = occ.clone();
        occ_same[3] = degree + 2;
        *expected
            .entry(model.one_particle_basis(&occ_same))
            .or_insert(0.0) += scale * (12.0_f64).sqrt();
        for m in 1..amplitude_modes {
            let mut occ_pair = occ.clone();
            occ_pair[3 + m] = 2;
            *expected
                .entry(model.one_particle_basis(&occ_pair))
                .or_insert(0.0) += scale * (2.0_f64).sqrt();
        }
        for (target, amp) in &diff {
            let occ_t = label_occupation_vec(target, coords);
            if occ_t[..3].iter().all(|&n| n == 0) {
                let want = expected.remove(target).unwrap_or(0.0);
                assert!(
                    (amp.re - want).abs() < 1e-8 * scale.max(1.0),
                    "SU2 g={g}: k-free dispersion component {amp} != {want}"
                );
                assert!(
                    amp.im.abs() < 1e-9,
                    "SU2 g={g}: dispersion must be real, got {amp}"
                );
            }
        }
        assert!(
            expected.is_empty(),
            "SU2 g={g}: missing expected k-free dispersion components: {}",
            expected.len()
        );
    }
}

#[test]
fn full_operator_schur_compression_correction() {
    verify_schur_compression_correction(
        "SU2",
        SU2_COLORS,
        0,
        4,
        Some(65736.0 / 24025.0),
    );
    verify_schur_compression_correction("SU2", SU2_COLORS, 2, 4, None);
    verify_schur_compression_correction(
        "SU3",
        SU3_COLORS,
        0,
        2,
        Some(85680.0 / 64009.0),
    );
    verify_core_schur_bound(
        "SU2",
        SU2_COLORS,
        0,
        4,
        Some((2889.0 / 32.0, 81.0 / 8.0, 23112.0 / 6889.0)),
    );
    verify_core_schur_bound("SU2", SU2_COLORS, 2, 4, None);
    verify_core_schur_bound(
        "SU3",
        SU3_COLORS,
        0,
        2,
        Some((2235.0 / 4.0, 39.0, 35760.0 / 24649.0)),
    );
}

/// Finite-window diagnostic at `D = 8`: extend the SU(2) `k = 0` core
/// complement trend `D = 2 -> 4 -> 6 -> 8`.  The `D = 8` window has
/// `16414` states, so it uses a sparse matrix and sparse Lanczos.
/// Only the finite-window value is reported; the sharp `C`-dependent
/// infinite-space core tail floor remains open.
#[test]
fn finite_window_core_tail_floor_d8() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
    let labels = field_window(SU2_COLORS, 8);
    assert_eq!(labels.len(), 16414, "SU2 D=8 field window dimension");
    let h_core = model.k0_core_hamiltonian();
    let cols = sparse_hamiltonian(&h_core, &labels);
    let nnz: usize = cols.iter().map(|c| c.len()).sum();
    eprintln!("Y16b SU2 D=8 sparse Hamiltonian nnz={nnz}");
    let mut prev = -1.0_f64;
    for (cutoff, expected_q, expected_lambda, d6_lambda) in [
        (0_u32, 16413_usize, 6.477713_f64, 7.724383_f64),
        (2, 16368, 10.45009, 14.50356),
        (4, 15873, 18.18699, 29.625),
    ] {
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            q_idx.len(),
            expected_q,
            "SU2 D=8 C={cutoff} complement dimension"
        );
        let mut pos = vec![usize::MAX; labels.len()];
        for (new_i, &old_i) in q_idx.iter().enumerate() {
            pos[old_i] = new_i;
        }
        let mut q_cols = vec![Vec::<(usize, f64)>::new(); q_idx.len()];
        for (new_j, &old_j) in q_idx.iter().enumerate() {
            for &(old_i, v) in &cols[old_j] {
                if pos[old_i] != usize::MAX {
                    q_cols[new_j].push((pos[old_i], v));
                }
            }
        }
        let (lambda_min, residual) = lanczos_smallest_sparse(&q_cols, 300);
        eprintln!(
            "Y16b complement floor SU2 core g={g} C={cutoff} D=8 Q={} \
             lambda_min={:.6e} lanczos_residual={:.3e}",
            q_idx.len(),
            lambda_min,
            residual
        );
        assert!(
            residual < 1e-5,
            "SU2 D=8 C={cutoff} core Lanczos did not converge: residual {residual:.3e}"
        );
        assert!(
            lambda_min >= -1e-8,
            "SU2 D=8 C={cutoff} core complement floor {lambda_min} must be nonnegative"
        );
        assert!(
            (lambda_min - expected_lambda).abs() < 1e-4,
            "SU2 D=8 C={cutoff} core complement floor {lambda_min} \
             differs from expected {expected_lambda}"
        );
        assert!(
            lambda_min <= d6_lambda + 1e-6,
            "SU2 D=8 C={cutoff} core complement floor {lambda_min} \
             must not exceed D=6 floor {d6_lambda}"
        );
        if cutoff > 0 {
            assert!(
                lambda_min >= prev - 1e-6,
                "SU2 D=8 core complement floor must not decrease with C: \
                 {prev} -> {lambda_min} at C={cutoff}"
            );
        }
        prev = lambda_min;
    }
}

/// Finite-window diagnostic at `D = 10`: extend the SU(2) `k = 0` core
/// complement trend `D = 2 -> 4 -> 6 -> 8 -> 10`.  The `D = 10` window has
/// `60172` states, so it uses a sparse matrix and sparse Lanczos.
/// Only the finite-window value is reported; the sharp `C`-dependent
/// infinite-space core tail floor remains open.
#[test]
fn finite_window_core_tail_floor_d10() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
    let labels = field_window(SU2_COLORS, 10);
    assert_eq!(labels.len(), 60172, "SU2 D=10 field window dimension");
    let h_core = model.k0_core_hamiltonian();
    let cols = sparse_hamiltonian(&h_core, &labels);
    let nnz: usize = cols.iter().map(|c| c.len()).sum();
    eprintln!("Y16b SU2 D=10 sparse Hamiltonian nnz={nnz}");
    let mut prev = -1.0_f64;
    for (cutoff, expected_q, expected_lambda, d8_lambda) in [
        (0_u32, 60171_usize, 5.975887_f64, 6.477713_f64),
        (2, 60126, 8.748853, 10.45009),
        (4, 59631, 13.27117, 18.18699),
    ] {
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            q_idx.len(),
            expected_q,
            "SU2 D=10 C={cutoff} complement dimension"
        );
        let mut pos = vec![usize::MAX; labels.len()];
        for (new_i, &old_i) in q_idx.iter().enumerate() {
            pos[old_i] = new_i;
        }
        let mut q_cols = vec![Vec::<(usize, f64)>::new(); q_idx.len()];
        for (new_j, &old_j) in q_idx.iter().enumerate() {
            for &(old_i, v) in &cols[old_j] {
                if pos[old_i] != usize::MAX {
                    q_cols[new_j].push((pos[old_i], v));
                }
            }
        }
        let (lambda_min, residual) = lanczos_smallest_sparse(&q_cols, 300);
        eprintln!(
            "Y16b complement floor SU2 core g={g} C={cutoff} D=10 Q={} \
             lambda_min={:.6e} lanczos_residual={:.3e}",
            q_idx.len(),
            lambda_min,
            residual
        );
        assert!(
            residual < 1e-5,
            "SU2 D=10 C={cutoff} core Lanczos did not converge: residual {residual:.3e}"
        );
        assert!(
            lambda_min >= -1e-8,
            "SU2 D=10 C={cutoff} core complement floor {lambda_min} must be nonnegative"
        );
        assert!(
            (lambda_min - expected_lambda).abs() < 1e-4,
            "SU2 D=10 C={cutoff} core complement floor {lambda_min} \
             differs from expected {expected_lambda}"
        );
        assert!(
            lambda_min <= d8_lambda + 1e-6,
            "SU2 D=10 C={cutoff} core complement floor {lambda_min} \
             must not exceed D=8 floor {d8_lambda}"
        );
        if cutoff > 0 {
            assert!(
                lambda_min >= prev - 1e-6,
                "SU2 D=10 core complement floor must not decrease with C: \
                 {prev} -> {lambda_min} at C={cutoff}"
            );
        }
        prev = lambda_min;
    }
}

/// Finite-window diagnostic for SU(3): the `D = 4` `k = 0` core window has
/// `17851` states, so it uses a sparse matrix and sparse Lanczos instead of
/// the dense path.  Only the finite-window value is reported; the sharp
/// `C`-dependent infinite-space core tail floor remains open.
#[test]
fn finite_window_core_tail_floor_su3_d4() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU3_COLORS, 1.0, width_a);
    let labels = field_window(SU3_COLORS, 4);
    assert_eq!(labels.len(), 17851, "SU3 D=4 field window dimension");
    let h_core = model.k0_core_hamiltonian();
    let cols = sparse_hamiltonian(&h_core, &labels);
    let nnz: usize = cols.iter().map(|c| c.len()).sum();
    eprintln!("Y16b SU3 D=4 sparse Hamiltonian nnz={nnz}");
    let mut prev = -1.0_f64;
    for (cutoff, expected_q, expected_lambda, d2_lambda) in [
        (0_u32, 17850_usize, 31.38603_f64, 97.0_f64 / 2.0),
        (2, 17550, 58.0, f64::INFINITY),
    ] {
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            q_idx.len(),
            expected_q,
            "SU3 D=4 C={cutoff} complement dimension"
        );
        let mut pos = vec![usize::MAX; labels.len()];
        for (new_i, &old_i) in q_idx.iter().enumerate() {
            pos[old_i] = new_i;
        }
        let mut q_cols = vec![Vec::<(usize, f64)>::new(); q_idx.len()];
        for (new_j, &old_j) in q_idx.iter().enumerate() {
            for &(old_i, v) in &cols[old_j] {
                if pos[old_i] != usize::MAX {
                    q_cols[new_j].push((pos[old_i], v));
                }
            }
        }
        let (lambda_min, residual) = lanczos_smallest_sparse(&q_cols, 300);
        eprintln!(
            "Y16b complement floor SU3 core g={g} C={cutoff} D=4 Q={} \
             lambda_min={:.6e} lanczos_residual={:.3e}",
            q_idx.len(),
            lambda_min,
            residual
        );
        assert!(
            residual < 1e-5,
            "SU3 D=4 C={cutoff} core Lanczos did not converge: residual {residual:.3e}"
        );
        assert!(
            lambda_min >= -1e-8,
            "SU3 D=4 C={cutoff} core complement floor {lambda_min} must be nonnegative"
        );
        assert!(
            (lambda_min - expected_lambda).abs() < 1e-4,
            "SU3 D=4 C={cutoff} core complement floor {lambda_min} \
             differs from expected {expected_lambda}"
        );
        if cutoff == 0 {
            assert!(
                lambda_min <= d2_lambda + 1e-6,
                "SU3 D=4 C=0 core complement floor {lambda_min} \
                 must not exceed D=2 floor {d2_lambda}"
            );
        }
        if cutoff > 0 {
            assert!(
                lambda_min >= prev - 1e-6,
                "SU3 D=4 core complement floor must not decrease with C: \
                 {prev} -> {lambda_min} at C={cutoff}"
            );
        }
        prev = lambda_min;
    }
}

/// Finite-window diagnostic at `D = 12`: extend the SU(2) `k = 0` core
/// complement trend `D = 2 -> 4 -> 6 -> 8 -> 10 -> 12`.  The `D = 12`
/// window has `186142` states, so it uses a sparse matrix and sparse
/// Lanczos.  Only the finite-window value is reported; the sharp
/// `C`-dependent infinite-space core tail floor remains open.
#[test]
fn finite_window_core_tail_floor_d12() {
    let g = 1.0_f64;
    let width_a = g.powf(-1.0 / 3.0);
    let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width_a);
    let labels = field_window(SU2_COLORS, 12);
    assert_eq!(labels.len(), 186142, "SU2 D=12 field window dimension");
    let h_core = model.k0_core_hamiltonian();
    let cols = sparse_hamiltonian(&h_core, &labels);
    let nnz: usize = cols.iter().map(|c| c.len()).sum();
    eprintln!("Y16b SU2 D=12 sparse Hamiltonian nnz={nnz}");
    let mut prev = -1.0_f64;
    for (cutoff, expected_q, expected_lambda, d10_lambda) in [
        (0_u32, 186141_usize, 5.778417_f64, 5.975887_f64),
        (2, 186096, 7.778932, 8.748853),
        (4, 185601, 10.66309, 13.27117),
    ] {
        let q_idx: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label_degree(label) > cutoff)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            q_idx.len(),
            expected_q,
            "SU2 D=12 C={cutoff} complement dimension"
        );
        let mut pos = vec![usize::MAX; labels.len()];
        for (new_i, &old_i) in q_idx.iter().enumerate() {
            pos[old_i] = new_i;
        }
        let mut q_cols = vec![Vec::<(usize, f64)>::new(); q_idx.len()];
        for (new_j, &old_j) in q_idx.iter().enumerate() {
            for &(old_i, v) in &cols[old_j] {
                if pos[old_i] != usize::MAX {
                    q_cols[new_j].push((pos[old_i], v));
                }
            }
        }
        let (lambda_min, residual) = lanczos_smallest_sparse(&q_cols, 300);
        eprintln!(
            "Y16b complement floor SU2 core g={g} C={cutoff} D=12 Q={} \
             lambda_min={:.6e} lanczos_residual={:.3e}",
            q_idx.len(),
            lambda_min,
            residual
        );
        assert!(
            residual < 1e-5,
            "SU2 D=12 C={cutoff} core Lanczos did not converge: residual {residual:.3e}"
        );
        assert!(
            lambda_min >= -1e-8,
            "SU2 D=12 C={cutoff} core complement floor {lambda_min} must be nonnegative"
        );
        assert!(
            (lambda_min - expected_lambda).abs() < 1e-4,
            "SU2 D=12 C={cutoff} core complement floor {lambda_min} \
             differs from expected {expected_lambda}"
        );
        assert!(
            lambda_min <= d10_lambda + 1e-6,
            "SU2 D=12 C={cutoff} core complement floor {lambda_min} \
             must not exceed D=10 floor {d10_lambda}"
        );
        if cutoff > 0 {
            assert!(
                lambda_min >= prev - 1e-6,
                "SU2 D=12 core complement floor must not decrease with C: \
                 {prev} -> {lambda_min} at C={cutoff}"
            );
        }
        prev = lambda_min;
    }
}
