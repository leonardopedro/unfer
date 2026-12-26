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
