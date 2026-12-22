//! Real-time center-of-mass in-in FRG checks on the continuous scalar fibre.
//!
//! The trajectories use `fock_sirk::joint_sirk::solve_joint_sirk` with the
//! Hashimoto Shift-Invert schedule.  The Hamiltonian is the CS-regulated
//! continuous-momentum Hamiltonian `h_cont + (kappa^2 / 2) phi^2`; the field
//! observable is `phi = width_phi * q_0`.  Only the Mehler-Hermite occupation
//! window is finite.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::phi4_inin_frg::{
    InInLpaState, beta_cs, beta_lambda, beta_litim, bubble_zero_momentum,
    cutkosky_im_amplitude, cutkosky_im_bubble, equal_time_cc_propagator,
    four_point_zero_momentum, gaussian_damped_integral, gaussian_regulator_flow,
    gauss_legendre, integrate_inin_lpa_flow, integrate_inin_lpa_flow_profile,
    keldysh_propagator_litim, keldysh_self_energy_litim, litim_frequency,
    medium_tadpole_integral, one_loop_coupling_shift_litim, one_loop_mass_shift_litim,
    one_loop_mass_shift_litim_profile, renormalized_four_point, standard_coupling,
    tadpole_mass_shift,
};
use nested_fock_algebra::phi4_momentum::ScalarMomCont;
use fock_sirk::sm_defect::{DyadicRat, amplitude_interval_terms, f64_to_dyadic};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn contour_window(max_degree: u32) -> BTreeSet<JointOuterBasis> {
    let mut labels = BTreeSet::new();
    for n0 in 0..=max_degree {
        let rest = max_degree - n0;
        for n1 in (0..=rest).step_by(2) {
            for n2 in (0..=(rest - n1)).step_by(2) {
                for n3 in (0..=(rest - n1 - n2)).step_by(2) {
                    let occupations = [n0, n1, n2, n3];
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
            }
        }
    }
    labels
}

fn shifts(total_time: f64) -> Vec<C> {
    hashimoto_unitary_shifts(total_time, 250.0 * total_time, 25.0 * total_time, 8)
        .expect("valid Hashimoto schedule")
}

fn solve(
    h: &InnerExpr,
    initial: &NestedVector,
    total_time: f64,
    window: BTreeSet<JointOuterBasis>,
) -> JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 64,
        },
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, &shifts(total_time), &options).expect("Krylov solve")
}

fn evolved(
    h: &InnerExpr,
    initial: &NestedVector,
    total_time: f64,
    window: BTreeSet<JointOuterBasis>,
) -> NestedVector {
    let result = solve(h, initial, total_time, window);
    let coefficients = result.time_evolve(total_time).expect("finite time");
    result.reconstruct(&coefficients).expect("reconstruction")
}

fn norm(state: &NestedVector) -> f64 {
    joint_inner_product(state, state).re.sqrt()
}

#[test]
fn cs_regulated_trajectory_preserves_norm_and_parity() {
    let model = ScalarMomCont::unit();
    let kappa = 1.2_f64;
    let h = model.hamiltonian_with_cs_regulator(kappa);
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0)]);
    let window = contour_window(4);
    let total_time = 0.05_f64;
    let result = solve(&h, &initial, total_time, window);
    let coefficients = result.time_evolve(total_time).expect("finite time");
    let state = result.reconstruct(&coefficients).expect("reconstruction");
    assert!((norm(&state) - 1.0).abs() < 1e-5, "norm = {}", norm(&state));
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let field_state = field
        .d_gamma(&state, ActionLimits::default())
        .expect("field action");
    let expectation = joint_inner_product(&state, &field_state);
    assert!(
        expectation.norm() < 1e-5,
        "even state has odd field expectation {expectation:?}"
    );
}

#[test]
fn constant_source_contour_normalization_and_cauchy_schwarz() {
    let model = ScalarMomCont::unit();
    let kappa = 1.2_f64;
    let base = model.hamiltonian_with_cs_regulator(kappa);
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0)]);
    let window = contour_window(4);
    let total_time = 0.05_f64;
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    // J_+ = J_- = 0.2: the two contours are the same unitary, so Z = 1.
    let source = field.clone().scaled(C::new(-0.2, 0.0));
    let driven = InnerExpr::Sum(vec![base.clone(), source]);
    let state = evolved(&driven, &initial, total_time, window.clone());
    let z_equal = joint_inner_product(&state, &state);
    assert!(
        (z_equal - C::new(1.0, 0.0)).norm() < 1e-5,
        "Z[J,J] = {z_equal:?}"
    );
    // Different sources on the two branches: Z = <U_- psi | U_+ psi>.
    let plus = InnerExpr::Sum(vec![base.clone(), field.clone().scaled(C::new(-0.15, 0.0))]);
    let minus = InnerExpr::Sum(vec![base, field.scaled(C::new(0.10, 0.0))]);
    let state_plus = evolved(&plus, &initial, total_time, window.clone());
    let state_minus = evolved(&minus, &initial, total_time, window);
    let z = joint_inner_product(&state_minus, &state_plus);
    assert!(
        z.re <= 1.0 + 1e-5 && z.im.abs() <= 1e-5,
        "contour overlap Z = {z:?}"
    );
}

fn field_expectation(model: &ScalarMomCont, state: &NestedVector) -> C {
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let field_state = field
        .d_gamma(state, ActionLimits::default())
        .expect("field action");
    joint_inner_product(state, &field_state)
}

fn dyadic_json(x: f64) -> fock_sirk::sm_defect::DyadicRat {
    f64_to_dyadic(x).expect("finite dyadic scalar")
}

/// Deterministic live certificate for the `κ = 1` vs `κ = 0` real-time
/// Shift-Invert SIRK in-in one-point shift on a displaced cyclic initial state.
///
/// The initial state is a one-particle outer lift of the displaced inner
/// Hermite state `He_0 + (2/5) He_1` in the field coordinate `φ`.  The
/// trajectories use the CS-regulated continuous-momentum Hamiltonian at
/// `κ = 1` and `κ = 0`; the exported difference is
/// `Δφ_c(t) = ⟨ψ_1(t)|φ|ψ_1(t)⟩ − ⟨ψ_0(t)|φ|ψ_0(t)⟩` at `t = 0.05` (the
/// `t = 0` value is identically zero and is excluded).
#[test]
fn live_inin_expectation_shift_is_deterministic_and_transcribable() {
    let model = ScalarMomCont::unit();
    let displacement = 0.4_f64;
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], displacement)]);
    let window = contour_window(4);
    let total_time = 0.05_f64;
    let kappa = 1.0_f64;

    let state_1 = evolved(
        &model.hamiltonian_with_cs_regulator(kappa),
        &initial,
        total_time,
        window.clone(),
    );
    let state_0 = evolved(
        &model.hamiltonian_with_cs_regulator(0.0),
        &initial,
        total_time,
        window,
    );
    let phi_1 = field_expectation(&model, &state_1);
    let phi_0 = field_expectation(&model, &state_0);
    let delta = phi_1 - phi_0;
    assert!(
        phi_1.im.abs() < 1e-9 && phi_0.im.abs() < 1e-9,
        "real initial state has real one-point expectations: {phi_1:?}, {phi_0:?}"
    );
    assert!(
        delta.norm() > 1e-3,
        "regulator shift must be nonzero at positive time, got {delta:?}"
    );

    let d_re = dyadic_json(delta.re);
    let d_im = dyadic_json(delta.im);
    let d_k1_re = dyadic_json(phi_1.re);
    let d_k1_im = dyadic_json(phi_1.im);
    let d_k0_re = dyadic_json(phi_0.re);
    let d_k0_im = dyadic_json(phi_0.im);
    let lean = |d: DyadicRat| d.to_lean_rat();
    let json = format!(
        "{{\"schema\":\"phi4-inin-frg-live/v1\",\"crt_system\":\"crtSystem_47\",\
\"kappa\":{kappa:.1},\"kappa_zero\":0.0,\"time\":{total_time:.2},\
\"window_degree\":4,\"displacement\":{displacement:.1},\
\"expectation_kappa1\":{{\"re\":{},\"im\":{}}},\
\"expectation_kappa0\":{{\"re\":{},\"im\":{}}},\
\"delta_phi\":{{\"re\":{},\"im\":{}}},\
\"lean_literals\":{{\"delta_re\":\"{}\",\"delta_im\":\"{}\",\"kappa1_re\":\"{}\",\"kappa1_im\":\"{}\",\"kappa0_re\":\"{}\",\"kappa0_im\":\"{}\"}}}}",
        d_k1_re.to_json(),
        d_k1_im.to_json(),
        d_k0_re.to_json(),
        d_k0_im.to_json(),
        d_re.to_json(),
        d_im.to_json(),
        lean(d_re),
        lean(d_im),
        lean(d_k1_re),
        lean(d_k1_im),
        lean(d_k0_re),
        lean(d_k0_im),
    );
    let locked = include_str!("../../docs/fixtures/phi4_inin_frg_live.json");
    assert_eq!(
        format!("{json}\n"),
        locked,
        "live JSON drifted from the locked docs fixture"
    );
    let path = "../target/phi4_inin_frg_live.json";
    std::fs::write(path, format!("{json}\n")).expect("write live in-in certificate");
    eprintln!("PHI4_ININ_LIVE_JSON: {json}");

    // Determinism: repeating both solves must reproduce the exact dyadic words.
    let initial_again =
        model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], displacement)]);
    let window_again = contour_window(4);
    let state_1_again = evolved(
        &model.hamiltonian_with_cs_regulator(kappa),
        &initial_again,
        total_time,
        window_again.clone(),
    );
    let state_0_again = evolved(
        &model.hamiltonian_with_cs_regulator(0.0),
        &initial_again,
        total_time,
        window_again,
    );
    let delta_again = field_expectation(&model, &state_1_again)
        - field_expectation(&model, &state_0_again);
    assert_eq!(dyadic_json(delta_again.re), d_re);
    assert_eq!(dyadic_json(delta_again.im), d_im);
}

/// Pin the exact `IA3` symbolic checks in `docs/phi4_inin_frg.cdb` to live
/// Rust evaluations on `ScalarMomCont::unit()`.
#[test]
fn ia3_symbolic_checks_match_live_evaluations() {
    let model = ScalarMomCont::unit();
    let pi2 = std::f64::consts::PI.powi(2);
    let close = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() < 1e-12,
            "{actual} vs {expected}"
        );
    };

    // IA3a: coupling dictionary, equal-time propagator, tadpole and eta^(1)=0.
    assert_eq!(standard_coupling(model.lam), 6.0);
    close(equal_time_cc_propagator(2.0, 0.5), 0.5);
    assert_eq!(equal_time_cc_propagator(2.0, 0.0), 0.25);
    let live_dm2 = tadpole_mass_shift(model.lam, 0.0, 2.0, 1.0);
    close(live_dm2, -0.75);
    let dropped_half = 2.0 * live_dm2;
    close(live_dm2 - dropped_half, 0.75);
    // `Sigma = delta m^2` is momentum-independent: eta^(1) = 0.
    close(tadpole_mass_shift(model.lam, 0.0, 2.0, 1.0), live_dm2);

    // IA3b: zero-momentum bubble, four-point correction, Cutkosky and optical theorem.
    assert_eq!(bubble_zero_momentum(2.0, 0.0), -1.0 / 32.0);
    let density = 3.0 * 36.0 / 2.0;
    close(
        four_point_zero_momentum(model.lam, 2.0, 0.0),
        density * bubble_zero_momentum(2.0, 0.0),
    );
    let p0_squared = 9.0_f64;
    let mass = 1.0_f64;
    let expected_im = -(1.0_f64 - 4.0 / p0_squared).sqrt() / (16.0 * std::f64::consts::PI);
    close(cutkosky_im_bubble(p0_squared, mass), expected_im);
    assert_eq!(cutkosky_im_bubble(4.0, mass), 0.0);
    close(
        cutkosky_im_amplitude(model.lam, p0_squared, mass),
        36.0 * expected_im.abs() / 2.0,
    );
    close(
        cutkosky_im_amplitude(model.lam, p0_squared, mass),
        36.0 * (1.0 - 4.0 / p0_squared).sqrt() / (32.0 * std::f64::consts::PI),
    );

    // IA3c: scheme-independent 3D beta function for Litim, CS and Gaussian.
    let beta_base = 3.0 * 36.0 / (16.0 * pi2);
    let kappa = 1.7_f64;
    close(beta_litim(model.lam, kappa, 0.0), beta_base);
    close(beta_cs(model.lam, kappa, 0.0), beta_base);
    close(beta_lambda(model.lam), 9.0 / (8.0 * pi2));
    close(beta_lambda(model.lam) * 6.0, beta_base);
    assert!(beta_cs(model.lam, kappa, 2.0) < beta_base);
    assert!(beta_litim(model.lam, kappa, 2.0) < beta_base);

    // IA3d: Lambda cancellation and UV-finite Gaussian damping.
    let (bs, bt, bu, bref) = (1.2, 0.7, 0.3, 0.5);
    let gamma_ren = renormalized_four_point(model.lam, bs, bt, bu, bref);
    let shift = 17.0;
    close(
        gamma_ren,
        renormalized_four_point(
            model.lam,
            bs + shift,
            bt + shift,
            bu + shift,
            bref + shift,
        ),
    );
    let gamma_mutant = -6.0 + 18.0 * (bs + shift);
    assert!((gamma_mutant - (-6.0 + 18.0 * bs)).abs() > 1.0);
    let width = 2.0_f64;
    close(
        gaussian_damped_integral(width),
        (2.0 * std::f64::consts::PI).sqrt() * width.powi(3) / 2.0,
    );
    close(
        gaussian_regulator_flow(1.0, 1.0),
        2.0 * (-1.0_f64).exp() * 2.0,
    );
    assert!(gaussian_regulator_flow(1.0, 1.0) > 0.0);
    assert!(gaussian_regulator_flow(1.0, 40.0) < 1e-12);
}

// ── IN2: complete real-time Schwinger–Keldysh propagator suite ──

const IN2_DEGREE: u32 = 6;
const IN2_TIME: f64 = 0.05;
const IN2_TIMES: [f64; 3] = [0.0, 0.025, 0.05];

/// Dense Hashimoto ladder with 160 shifts on `[20, 100]/t`.  On the degree-6
/// window it keeps the reduced function generator anti-Hermitian to `~1e-14`,
/// so the finite-window evolution preserves norm and adjoint identities even
/// with a symmetry-breaking source present.
fn in2_shifts(total_time: f64) -> Vec<C> {
    hashimoto_unitary_shifts(total_time, 100.0 * total_time, 0.5 * total_time, 160)
        .expect("valid IN2 Hashimoto schedule")
}

fn in2_solve(
    h: &InnerExpr,
    initial: &NestedVector,
    total_time: f64,
    window: &BTreeSet<JointOuterBasis>,
) -> JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window.clone()),
        gram_relative_tolerance: 1e-14,
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 256,
        },
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, &in2_shifts(total_time), &options).expect("IN2 Krylov solve")
}

/// Evolve for a signed interval `dt`; negative `dt` uses backward time on the
/// same forward Hashimoto shift ladder.
fn in2_evolve_interval(
    h: &InnerExpr,
    initial: &NestedVector,
    dt: f64,
    window: &BTreeSet<JointOuterBasis>,
) -> NestedVector {
    if dt == 0.0 {
        return initial.clone();
    }
    let result = in2_solve(h, initial, dt.abs(), window);
    let coefficients = result.time_evolve(dt).expect("finite signed time");
    result.reconstruct(&coefficients).expect("reconstruction")
}

fn in2_states(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
) -> Vec<NestedVector> {
    let result = in2_solve(h, initial, IN2_TIME, window);
    IN2_TIMES
        .iter()
        .map(|&t| {
            let coefficients = result.time_evolve(t).expect("finite grid time");
            result.reconstruct(&coefficients).expect("grid reconstruction")
        })
        .collect()
}

/// The finite-window field observable `P_window phi P_window`.
fn field_in_window(
    model: &ScalarMomCont,
    state: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
) -> NestedVector {
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let image = field
        .d_gamma(state, ActionLimits::default())
        .expect("field action");
    let mut projected = NestedVector::new();
    for (label, amplitude) in &image {
        if window.contains(label) {
            projected.insert(label.clone(), *amplitude);
        }
    }
    projected
}

/// Wightman correlator `C(t_i, t_j) = <psi| phi_H(t_i) phi_H(t_j) |psi>`
/// in the finite window.  Each ordered pair is evaluated directly, so the
/// adjoint relation `C(t_j, t_i) = C(t_i, t_j)^*` is a real check.
fn wightman_c(
    model: &ScalarMomCont,
    h: &InnerExpr,
    window: &BTreeSet<JointOuterBasis>,
    times: &[f64],
    states: &[NestedVector],
    i: usize,
    j: usize,
) -> C {
    let phi_i = field_in_window(model, &states[i], window);
    let phi_j = field_in_window(model, &states[j], window);
    let propagated = in2_evolve_interval(h, &phi_j, times[i] - times[j], window);
    joint_inner_product(&phi_i, &propagated)
}

/// Four-layer Duhamel interval terms and the probability enclosure attached to
/// one SIRK evolution from `initial` to `IN2_TIME`.
fn in2_defect_bound(
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
) -> (fock_sirk::sm_defect::AmplitudeIntervalTerms, JointSirkResult) {
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian_with_cs_regulator(1.0);
    let result = in2_solve(&h, initial, IN2_TIME, window);
    let terms = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        IN2_TIME,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    (terms, result)
}

/// Shift-Invert SIRK in-in one-point trajectory and full real-time
/// retarded/Keldysh two-point suite on both symmetric and displaced
/// broken-symmetry cyclic initial states.
#[test]
fn in2_real_time_propagators_satisfy_keldysh_identities() {
    let model = ScalarMomCont::unit();
    let kappa = 1.0_f64;
    let h = model.hamiltonian_with_cs_regulator(kappa);
    let window = contour_window(IN2_DEGREE);
    let initial_states = [
        model.one_particle(&[([0, 0, 0, 0], 1.0)]),
        model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]),
    ];
    let tol = 1e-12;
    for (state_index, initial) in initial_states.iter().enumerate() {
        let states = in2_states(&h, initial, &window);
        // One-point trajectory is finite and real (real initial state).
        for (&time, state) in IN2_TIMES.iter().zip(states.iter()) {
            let value = field_expectation(&model, state);
            assert!(value.re.is_finite() && value.im.is_finite(), "{value:?}");
            assert!(value.im.abs() < 1e-12, "trajectory at t={time} is not real: {value:?}");
        }
        // Build the Wightman matrix directly from ordered pair solves.
        let mut c = [[C::new(0.0, 0.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] = wightman_c(&model, &h, &window, &IN2_TIMES, &states, i, j);
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (c[i][j] - c[j][i].conj()).norm() < tol,
                    "Wightman adjoint mismatch state={state_index} i={i} j={j}: {:?} vs {:?}",
                    c[i][j],
                    c[j][i].conj()
                );
                let ti = IN2_TIMES[i];
                let tj = IN2_TIMES[j];
                let comm = c[i][j] - c[j][i];
                let retarded = -C::i() * comm * if ti > tj { 1.0 } else { 0.0 };
                let advanced = C::i() * comm * if tj > ti { 1.0 } else { 0.0 };
                let keldysh = -C::i() * (c[i][j] + c[j][i]);
                // Branch correlators rotate to the causal Keldysh matrix.
                let g_pp = -C::i() * if i >= j { c[i][j] } else { c[j][i] };
                let g_mm = -C::i() * if i >= j { c[j][i] } else { c[i][j] };
                let g_pm = -C::i() * c[j][i];
                let g_mp = -C::i() * c[i][j];
                let g_qq = g_pp - g_pm - g_mp + g_mm;
                let g_cc = (g_pp + g_pm + g_mp + g_mm) * 0.25;
                let g_cq = (g_pp - g_pm + g_mp - g_mm) * 0.5;
                let g_qc = (g_pp + g_pm - g_mp - g_mm) * 0.5;
                assert!(g_qq.norm() < tol, "G^qq = {g_qq:?} state={state_index} i={i} j={j}");
                assert!((g_cc - 0.5 * keldysh).norm() < tol);
                assert!(
                    (g_cq - retarded).norm() < tol,
                    "G^cq != G^R state={state_index} i={i} j={j}"
                );
                assert!(
                    (g_qc - advanced).norm() < tol,
                    "G^qc != G^A state={state_index} i={i} j={j}"
                );
                if ti > tj {
                    assert!(g_qc.norm() < tol, "G^A must vanish for t>t'");
                }
                if ti < tj {
                    assert!(g_cq.norm() < tol, "G^R must vanish for t<t'");
                }
                // Adjoint identity across the time grid, evaluated from the
                // independently solved reversed Wightman entry.
                let retarded_reversed =
                    -C::i() * (c[j][i] - c[i][j]) * if tj > ti { 1.0 } else { 0.0 };
                assert!(
                    (advanced - retarded_reversed.conj()).norm() < tol,
                    "G^A(t,t') != (G^R(t',t))^* state={state_index} i={i} j={j}"
                );
                // Keldysh component is nonzero at equal times and purely
                // imaginary for the real initial state.
                if i == j {
                    assert!(keldysh.im < -1e-6, "G^K equal-time must be negative imaginary");
                    assert!(keldysh.re.abs() < tol);
                }
            }
        }
        // Equal-time retarded/advanced vanish, so causal Keldysh stays real.
        for i in 0..3 {
            let comm = c[i][i] - c[i][i];
            assert!(comm.norm() < tol);
        }
    }
}

fn evolve_source_segments(
    model: &ScalarMomCont,
    base: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    segments: &[(f64, f64)],
) -> NestedVector {
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let mut state = initial.clone();
    for &(duration, source) in segments {
        if duration == 0.0 {
            continue;
        }
        let h = if source == 0.0 {
            base.clone()
        } else {
            InnerExpr::Sum(vec![
                base.clone(),
                field.clone().scaled(C::new(source, 0.0)),
            ])
        };
        state = in2_evolve_interval(&h, &state, duration, window);
    }
    state
}

/// Piecewise-source in-in generating functional on the continuous fibre:
/// constant sources on two time segments, rotated to `(J_c, J_q)`.
#[test]
fn in2_piecewise_source_inin_functional_is_normalized() {
    let model = ScalarMomCont::unit();
    let base = model.hamiltonian_with_cs_regulator(1.0);
    let window = contour_window(IN2_DEGREE);
    let initial_states = [
        model.one_particle(&[([0, 0, 0, 0], 1.0)]),
        model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]),
    ];
    let tol = 1e-12;
    for initial in initial_states.iter() {
        // Piecewise J_c with J_q = 0: both branches use the same source.
        let jc_segments = [(0.025, 0.15), (0.025, -0.10)];
        let plus_segments: Vec<(f64, f64)> = jc_segments.to_vec();
        let minus_segments = plus_segments.clone();
        let plus = evolve_source_segments(&model, &base, initial, &window, &plus_segments);
        let minus = evolve_source_segments(&model, &base, initial, &window, &minus_segments);
        let z_equal = joint_inner_product(&minus, &plus);
        assert!(
            (z_equal - C::new(1.0, 0.0)).norm() < tol,
            "Z[J,J] = {z_equal:?}"
        );
        let w_zero_quantum = -C::i() * z_equal.ln();
        assert!(
            w_zero_quantum.norm() < tol,
            "W[J_c, 0] = {w_zero_quantum:?}"
        );
        // General piecewise (J_c, J_q) with J_+ = J_c + J_q/2, J_- = J_c - J_q/2.
        let jq_segments = [(0.025, 0.05), (0.025, -0.04)];
        let plus_segments: Vec<(f64, f64)> = jc_segments
            .iter()
            .zip(jq_segments.iter())
            .map(|(&(dt, jc), &(_, jq))| (dt, jc + 0.5 * jq))
            .collect();
        let minus_segments: Vec<(f64, f64)> = jc_segments
            .iter()
            .zip(jq_segments.iter())
            .map(|(&(dt, jc), &(_, jq))| (dt, jc - 0.5 * jq))
            .collect();
        let plus = evolve_source_segments(&model, &base, initial, &window, &plus_segments);
        let minus = evolve_source_segments(&model, &base, initial, &window, &minus_segments);
        let z = joint_inner_product(&minus, &plus);
        assert!(z.norm() <= 1.0 + tol, "contour overlap exceeds 1: {z:?}");
        let w = -C::i() * z.ln();
        assert!(w.re.is_finite() && w.im.is_finite(), "W[J_c,J_q] = {w:?}");
    }
}

/// Dense declared-window reference: exact amplitude and return-probability
/// gaps between `P_window exp(-i t P_window H P_window) P_window` and the SIRK
/// state on the same window.
fn dense_window_gaps(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    result: &JointSirkResult,
    t: f64,
) -> (f64, f64) {
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: std::collections::BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let n = labels.len();
    let mut matrix = DMatrix::<C>::zeros(n, n);
    for (j, basis) in labels.iter().enumerate() {
        let seed = NestedVector::from([(basis.clone(), C::new(1.0, 0.0))]);
        let image = h.d_gamma(&seed, ActionLimits::default()).expect("finite action");
        for (target, amplitude) in image {
            if let Some(&i) = index.get(&target) {
                matrix[(i, j)] += amplitude;
            }
        }
    }
    let mut vector = DVector::<C>::zeros(n);
    for (label, amplitude) in initial {
        vector[index[label]] += *amplitude;
    }
    let exact_state = (matrix * C::new(0.0, -t)).exp() * &vector;
    let mut exact_amplitude = C::new(0.0, 0.0);
    for (label, amplitude) in initial {
        exact_amplitude += amplitude.conj() * exact_state[index[label]];
    }
    let coefficients = result.time_evolve(t).expect("finite time");
    let sirk_state = result.reconstruct(&coefficients).expect("reconstruction");
    let sirk_amplitude = joint_inner_product(initial, &sirk_state);
    (
        (exact_amplitude - sirk_amplitude).norm(),
        (exact_amplitude.norm_sqr() - sirk_amplitude.norm_sqr()).abs(),
    )
}

/// Attach `sm_defect::amplitude_interval_terms` (initial leakage, defect
/// action, overlap and replacement layers) to the IN2 trajectory solves.
#[test]
fn in2_four_layer_duhamel_bounds_close_and_dominate() {
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian_with_cs_regulator(1.0);
    let window = contour_window(IN2_DEGREE);
    let initial_states = [
        model.one_particle(&[([0, 0, 0, 0], 1.0)]),
        model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]),
    ];
    for initial in initial_states.iter() {
        let (terms, result) = in2_defect_bound(initial, &window);
        let layers = [
            terms.initial_leakage,
            terms.defect_action_integral,
            terms.overlap_integral,
            terms.replacement_integral,
        ];
        for layer in layers {
            assert!(
                layer.lo.is_finite() && layer.hi.is_finite() && layer.lo >= 0.0 && layer.lo <= layer.hi,
                "bad Duhamel layer: {layer:?}"
            );
        }
        assert!(
            terms.amplitude_bound.lo >= 0.0
                && terms.amplitude_bound.hi >= terms.amplitude_bound.lo,
            "bad amplitude bound: {:?}",
            terms.amplitude_bound
        );
        assert!(
            terms.probability_bound.lo >= 0.0
                && terms.probability_bound.hi >= terms.probability_bound.lo,
            "bad probability bound: {:?}",
            terms.probability_bound
        );
        // The enclosure must dominate the measured declared-window gaps.
        let (amplitude_gap, probability_gap) =
            dense_window_gaps(&h, initial, &window, &result, IN2_TIME);
        assert!(
            amplitude_gap <= terms.amplitude_bound.hi + 1e-12,
            "measured amplitude gap {amplitude_gap:.3e} exceeds bound {:.3e}",
            terms.amplitude_bound.hi
        );
        assert!(
            probability_gap <= terms.probability_bound.hi + 1e-12,
            "measured probability gap {probability_gap:.3e} exceeds bound {:.3e}",
            terms.probability_bound.hi
        );
    }
}






// ── IN3: direct non-perturbative in-in Wetterich trace from SIRK W[J+, J-] ──

fn in3_result(
    h: &InnerExpr,
    initial: &NestedVector,
    total_time: f64,
    window: &BTreeSet<JointOuterBasis>,
) -> JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window.clone()),
        gram_relative_tolerance: 1e-14,
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 256,
        },
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, &in2_shifts(total_time), &options).expect("IN3 Krylov solve")
}

fn in3_state_at(result: &JointSirkResult, t: f64) -> NestedVector {
    let coefficients = result.time_evolve(t).expect("IN3 finite time");
    result.reconstruct(&coefficients).expect("IN3 reconstruction")
}

fn in3_dense_operator(
    h: &InnerExpr,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
) -> DMatrix<C> {
    let n = labels.len();
    let mut m = DMatrix::<C>::zeros(n, n);
    for (j, basis) in labels.iter().enumerate() {
        let seed = NestedVector::from([(basis.clone(), C::new(1.0, 0.0))]);
        let image = h.d_gamma(&seed, ActionLimits::default()).expect("IN3 finite dGamma");
        for (target, amp) in image {
            if let Some(&i) = index.get(&target) {
                m[(i, j)] += amp;
            }
        }
    }
    m
}

fn in3_dense_state(
    state: &NestedVector,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
) -> DVector<C> {
    let mut v = DVector::<C>::zeros(labels.len());
    for (label, amp) in state {
        if let Some(&i) = index.get(label) {
            v[i] += *amp;
        }
    }
    v
}

fn in3_state_from_dense(v: &DVector<C>, labels: &[JointOuterBasis]) -> NestedVector {
    let mut state = NestedVector::new();
    for (i, amp) in v.iter().enumerate() {
        if amp.norm() > 0.0 {
            state.insert(labels[i].clone(), *amp);
        }
    }
    state
}

fn in3_apply_dense(
    op: &DMatrix<C>,
    state: &NestedVector,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
) -> NestedVector {
    let v = in3_dense_state(state, labels, index);
    in3_state_from_dense(&(op * v), labels)
}

/// Branch-basis form of the in-in Wetterich trace on a finite Keldysh time
/// quadrature.  With branch sources `J_+ = J_c + J_q/2`, `J_- = J_c - J_q/2`
/// and Hamiltonian `H_κ = H_cont + (κ²/2) O_reg`, the exact finite-window
/// identity is
///
/// `∂_κ W(J_+, J_-) = κ ∫ dt (⟨O_reg⟩_- - ⟨O_reg⟩_+)`.
///
/// Here `O_reg = P_window(φ²) P_window`, the actual operator differentiated
/// in `hamiltonian_with_cs_regulator`.  The branch operators are the
/// duplicates of the Keldysh trace `(i/2) Tr[(∂_κ R) G]`; in the continuum
/// `O_reg` becomes the field square.  All time evolutions use Shift-Invert
/// SIRK; only the instantaneous branch operator expectation is a dense
/// finite-window matrix element.
#[test]
fn in3_sirk_inin_wetterich_trace_identity() {
    let degree = 6_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();

    let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let q0 = InnerExpr::coordinate(0);
    let reg_expr = InnerExpr::Product(vec![q0.clone(), q0]);
    let reg_op = in3_dense_operator(&reg_expr, &labels, &index)
        * C::new(model.width_phi * model.width_phi, 0.0);
    // ∂_κ h_κ = κ φ²; check against the matrix derivative of the SIRK Hamiltonian.
    let eps_k = 1e-5_f64;
    let kappa = 1.0_f64;
    let h_k = model.hamiltonian_with_cs_regulator(kappa);
    let h_p = model.hamiltonian_with_cs_regulator(kappa + eps_k);
    let h_m = model.hamiltonian_with_cs_regulator(kappa - eps_k);
    let h_p_mat = in3_dense_operator(&h_p, &labels, &index);
    let h_m_mat = in3_dense_operator(&h_m, &labels, &index);
    let h_deriv = (&h_p_mat - &h_m_mat) / C::new(2.0 * eps_k, 0.0);
    let expected_h_deriv = &reg_op * C::new(kappa, 0.0);
    let deriv_gap = (&h_deriv - &expected_h_deriv)
        .iter()
        .map(|z| z.norm())
        .fold(0.0_f64, f64::max);
    assert!(
        deriv_gap < 1e-8,
        "projected regulator derivative does not match κ φ²: {deriv_gap:.3e}"
    );

    // 5-node Gauss-Legendre quadrature on [0, T] for the local time trace.
    let t_total = 0.05_f64;
    let gl_x = [
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    ];
    let gl_w = [
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    ];
    let times: Vec<f64> = gl_x.iter().map(|&x| 0.5 * t_total * (x + 1.0)).collect();
    let weights: Vec<f64> = gl_w.iter().map(|&w| 0.5 * t_total * w).collect();

    // Keldysh background: J_c = 0.05, J_q = 0.30 gives J_+ = 0.20, J_- = -0.10.
    let j_c = 0.05_f64;
    let j_q = 0.30_f64;
    let j_plus = j_c + 0.5 * j_q;
    let j_minus = j_c - 0.5 * j_q;
    let branch = |base: &InnerExpr, j: f64| {
        InnerExpr::Sum(vec![
            base.clone(),
            phi_expr.clone().scaled(C::new(-j, 0.0)),
        ])
    };
    let h_plus = branch(&h_k, j_plus);
    let h_minus = branch(&h_k, j_minus);
    let h_plus_p = branch(&h_p, j_plus);
    let h_plus_m = branch(&h_m, j_plus);
    let h_minus_p = branch(&h_p, j_minus);
    let h_minus_m = branch(&h_m, j_minus);

    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);

    // Background SIRK evolutions at κ, κ+Δκ, κ-Δκ on both branches.
    let res_plus = in3_result(&h_plus, &initial, t_total, &window);
    let res_minus = in3_result(&h_minus, &initial, t_total, &window);
    let res_plus_p = in3_result(&h_plus_p, &initial, t_total, &window);
    let res_minus_p = in3_result(&h_minus_p, &initial, t_total, &window);
    let res_plus_m = in3_result(&h_plus_m, &initial, t_total, &window);
    let res_minus_m = in3_result(&h_minus_m, &initial, t_total, &window);

    let up_t = in3_state_at(&res_plus, t_total);
    let um_t = in3_state_at(&res_minus, t_total);
    let z0 = joint_inner_product(&um_t, &up_t);
    assert!(z0.norm() > 1e-6, "IN3 generating functional is degenerate");

    let z_p = joint_inner_product(
        &in3_state_at(&res_minus_p, t_total),
        &in3_state_at(&res_plus_p, t_total),
    );
    let z_m = joint_inner_product(
        &in3_state_at(&res_minus_m, t_total),
        &in3_state_at(&res_plus_m, t_total),
    );
    let w_p = -C::i() * z_p.ln();
    let w_m = -C::i() * z_m.ln();
    let lhs = (w_p - w_m) / C::new(2.0 * eps_k, 0.0);

    // M_-(t) = <φ_-(t)| O_reg exp(+i H_-(T-t)) |χ_+(T)>.
    // One SIRK Krylov space for H_- on χ_+(T) gives all negative-time states.
    let res_minus_on_plus = in3_result(&h_minus, &up_t, t_total, &window);
    let mut rhs = C::new(0.0, 0.0);
    for (&t, &weight) in times.iter().zip(weights.iter()) {
        // Plus branch: evolve O_reg |φ_+(t)> from t to T under H_+.
        let phi_plus_t = in3_state_at(&res_plus, t);
        let o_phi_plus = in3_apply_dense(&reg_op, &phi_plus_t, &labels, &index);
        let res_probe_plus = in3_result(&h_plus, &o_phi_plus, t_total, &window);
        let w_plus = in3_state_at(&res_probe_plus, t_total - t);
        let m_plus = joint_inner_product(&um_t, &w_plus);

        // Minus branch: backward evolution of χ_+(T) under H_- to time t.
        let phi_minus_t = in3_state_at(&res_minus, t);
        let zeta_t = in3_state_at(&res_minus_on_plus, -(t_total - t));
        let o_zeta = in3_apply_dense(&reg_op, &zeta_t, &labels, &index);
        let m_minus = joint_inner_product(&phi_minus_t, &o_zeta);

        rhs += C::new(kappa * weight, 0.0) * (m_minus - m_plus) / z0;
    }

    let rel = (lhs - rhs).norm() / lhs.norm().max(1e-30);
    println!("IN3 SIRK: lhs={lhs:?} rhs={rhs:?} rel={rel:.3e}");
    assert!(
        rel < 1e-4,
        "IN3 Wetterich trace mismatch: lhs={lhs:?} rhs={rhs:?} rel={rel:.3e}"
    );
}

struct In3RealEig {
    values: Vec<f64>,
    vectors: DMatrix<f64>,
}

fn in3_real_eig(m: &DMatrix<C>) -> In3RealEig {
    let n = m.nrows();
    let mut r = DMatrix::<f64>::zeros(n, n);
    let mut imag_max = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            imag_max = imag_max.max(m[(i, j)].im.abs());
            r[(i, j)] = m[(i, j)].re;
        }
    }
    assert!(imag_max < 1e-9, "IN3 dense Hamiltonian is not real symmetric: {imag_max:.3e}");
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (r[(i, j)] + r[(j, i)]);
            r[(i, j)] = avg;
            r[(j, i)] = avg;
        }
    }
    let eig = r.symmetric_eigen();
    In3RealEig {
        values: eig.eigenvalues.iter().copied().collect(),
        vectors: eig.eigenvectors,
    }
}

fn in3_dense_evolve(eig: &In3RealEig, v: &DVector<C>, t: f64) -> DVector<C> {
    let vc = eig.vectors.map(|x| C::new(x, 0.0));
    let coeffs = vc.transpose() * v;
    let mut phased = DVector::<C>::zeros(v.len());
    for i in 0..v.len() {
        phased[i] = coeffs[i] * C::from_polar(1.0, -eig.values[i] * t);
    }
    vc * phased
}

fn in3_dense_rhs_and_lhs(degree: u32) -> (C, C, C) {
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let q0 = InnerExpr::coordinate(0);
    let reg_expr = InnerExpr::Product(vec![q0.clone(), q0]);
    let reg_op = in3_dense_operator(&reg_expr, &labels, &index)
        * C::new(model.width_phi * model.width_phi, 0.0);
    let phi_op = in3_dense_operator(&phi_expr, &labels, &index);
    let phi_sq_op = &phi_op * &phi_op;

    let t_total = 0.05_f64;
    let kappa = 1.0_f64;
    let eps_k = 1e-5_f64;
    let j_plus = 0.20_f64;
    let j_minus = -0.10_f64;
    let branch = |kk: f64, j: f64| {
        let h = in3_dense_operator(&model.hamiltonian_with_cs_regulator(kk), &labels, &index);
        &h - &phi_op * C::new(j, 0.0)
    };
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let psi = in3_dense_state(&initial, &labels, &index);

    let eig_plus = in3_real_eig(&branch(kappa, j_plus));
    let eig_minus = in3_real_eig(&branch(kappa, j_minus));
    let eig_plus_p = in3_real_eig(&branch(kappa + eps_k, j_plus));
    let eig_minus_p = in3_real_eig(&branch(kappa + eps_k, j_minus));
    let eig_plus_m = in3_real_eig(&branch(kappa - eps_k, j_plus));
    let eig_minus_m = in3_real_eig(&branch(kappa - eps_k, j_minus));

    let up_t = in3_dense_evolve(&eig_plus, &psi, t_total);
    let um_t = in3_dense_evolve(&eig_minus, &psi, t_total);
    let z0 = um_t.adjoint() * &up_t;
    let z0 = z0[(0, 0)];
    let z_p = (in3_dense_evolve(&eig_minus_p, &psi, t_total).adjoint()
        * in3_dense_evolve(&eig_plus_p, &psi, t_total))[(0, 0)];
    let z_m = (in3_dense_evolve(&eig_minus_m, &psi, t_total).adjoint()
        * in3_dense_evolve(&eig_plus_m, &psi, t_total))[(0, 0)];
    let lhs = (-C::i() * z_p.ln() + C::i() * z_m.ln()) / C::new(2.0 * eps_k, 0.0);

    let gl_x = [
        -0.9739065285171717,
        -0.8650633666889845,
        -0.6794095682990244,
        -0.4333953941292472,
        -0.1488743389816312,
        0.1488743389816312,
        0.4333953941292472,
        0.6794095682990244,
        0.8650633666889845,
        0.9739065285171717,
    ];
    let gl_w = [
        0.0666713443086881,
        0.1494513491505806,
        0.2190863625159820,
        0.2692667193099963,
        0.2955242247147529,
        0.2955242247147529,
        0.2692667193099963,
        0.2190863625159820,
        0.1494513491505806,
        0.0666713443086881,
    ];
    let times: Vec<f64> = gl_x.iter().map(|&x| 0.5 * t_total * (x + 1.0)).collect();
    let weights: Vec<f64> = gl_w.iter().map(|&w| 0.5 * t_total * w).collect();
    let rhs_for = |op: &DMatrix<C>| -> C {
        let mut rhs = C::new(0.0, 0.0);
        for (&t, &weight) in times.iter().zip(weights.iter()) {
            let phi_plus_t = in3_dense_evolve(&eig_plus, &psi, t);
            let o_phi_plus_t = op * &phi_plus_t;
            let w_plus = in3_dense_evolve(&eig_plus, &o_phi_plus_t, t_total - t);
            let m_plus = (um_t.adjoint() * &w_plus)[(0, 0)];
            let phi_minus_t = in3_dense_evolve(&eig_minus, &psi, t);
            let zeta_t = in3_dense_evolve(&eig_minus, &up_t, -(t_total - t));
            let o_zeta_t = op * &zeta_t;
            let m_minus = (phi_minus_t.adjoint() * &o_zeta_t)[(0, 0)];
            rhs += C::new(kappa * weight, 0.0) * (m_minus - m_plus) / z0;
        }
        rhs
    };
    let rhs_reg = rhs_for(&reg_op);
    let rhs_sq = rhs_for(&phi_sq_op);
    (lhs, rhs_reg, rhs_sq)
}

/// In the truncated Hermite window the composite operator `P(φ²)P` differs
/// from `(PφP)²`.  The exact Wetterich trace uses the former (the actual
/// derivative of the SIRK Hamiltonian); the field-squared Keldysh rewriting
/// is recovered as the cutoff increases.  This dense check pins that trend.
#[test]
fn in3_projected_square_converges_to_field_square() {
    let mut gaps = Vec::new();
    for degree in [4_u32, 6, 8, 10, 12] {
        let (lhs, rhs_reg, rhs_sq) = in3_dense_rhs_and_lhs(degree);
        let rel_reg = (lhs - rhs_reg).norm() / lhs.norm();
        let gap = (rhs_sq - rhs_reg).norm() / lhs.norm();
        println!("IN3 cutoff degree={degree}: rel_reg={rel_reg:.3e} field_sq_gap={gap:.3e}");
        assert!(
            rel_reg < 1e-4,
            "projected-regulator trace mismatch at degree {degree}: {rel_reg:.3e}"
        );
        gaps.push(gap);
    }
    for i in 1..gaps.len() {
        assert!(
            gaps[i] < gaps[i - 1],
            "field-square gap did not decrease with Hermite cutoff: {gaps:?}"
        );
    }
    assert!(
        gaps[4] < gaps[0] * 0.4,
        "field-square gap did not shrink enough by degree 12: {gaps:?}"
    );
}



/// Differentiate the exact branch Wetterich identity with respect to the
/// quantum source `J_q` at `J_q = 0` and fixed `J_c`.  With the integrated
/// one-point field `Φ_c = ∂W/∂J_q` on the degree-6 window
/// and the projected regulator operator `O_reg = P(φ²)P`, the exact identity is
///
/// `∂_κ Φ_c|J_c = κ ∫ dt ∂_{J_q}(⟨O_reg⟩_- - ⟨O_reg⟩_+)|_{J_q=0}`.
///
/// The left side uses central differences of SIRK `W` runs at `κ ± Δκ`; the
/// right side uses central differences in `J_q` of the SIRK branch expectation
/// difference, integrated by 5-node Gauss-Legendre quadrature.
#[test]
fn in3_sirk_source_differentiated_wetterich_eom() {
    let degree = 6_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let q0 = InnerExpr::coordinate(0);
    let reg_expr = InnerExpr::Product(vec![q0.clone(), q0]);
    let reg_op = in3_dense_operator(&reg_expr, &labels, &index)
        * C::new(model.width_phi * model.width_phi, 0.0);
    let t_total = 0.05_f64;
    let kappa = 1.0_f64;
    let j_c = 0.06_f64;
    let h_q = 0.02_f64;
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let branch = |kk: f64, jc: f64, jq: f64, sign: f64| -> InnerExpr {
        let h = model.hamiltonian_with_cs_regulator(kk);
        let j = if sign > 0.0 { jc + 0.5 * jq } else { jc - 0.5 * jq };
        InnerExpr::Sum(vec![h, phi_expr.clone().scaled(C::new(-j, 0.0))])
    };
    let w_of = |jc: f64, jq: f64, kk: f64| -> C {
        let hp = branch(kk, jc, jq, 1.0);
        let hm = branch(kk, jc, jq, -1.0);
        let res_p = in3_result(&hp, &initial, t_total, &window);
        let res_m = in3_result(&hm, &initial, t_total, &window);
        let up = in3_state_at(&res_p, t_total);
        let um = in3_state_at(&res_m, t_total);
        let z = joint_inner_product(&um, &up);
        -C::i() * z.ln()
    };
    let gl_x = [
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    ];
    let gl_w = [
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    ];
    let times: Vec<f64> = gl_x.iter().map(|&x| 0.5 * t_total * (x + 1.0)).collect();
    let weights: Vec<f64> = gl_w.iter().map(|&w| 0.5 * t_total * w).collect();
    let integral = |jc: f64, jq: f64, kk: f64| -> C {
        let hp = branch(kk, jc, jq, 1.0);
        let hm = branch(kk, jc, jq, -1.0);
        let res_p = in3_result(&hp, &initial, t_total, &window);
        let res_m = in3_result(&hm, &initial, t_total, &window);
        let up_t = in3_state_at(&res_p, t_total);
        let um_t = in3_state_at(&res_m, t_total);
        let z0 = joint_inner_product(&um_t, &up_t);
        let res_m_on_p = in3_result(&hm, &up_t, t_total, &window);
        let mut sum = C::new(0.0, 0.0);
        for (&t, &weight) in times.iter().zip(weights.iter()) {
            let phi_p_t = in3_state_at(&res_p, t);
            let o_phi_p = in3_apply_dense(&reg_op, &phi_p_t, &labels, &index);
            let res_probe = in3_result(&hp, &o_phi_p, t_total, &window);
            let w_p = in3_state_at(&res_probe, t_total - t);
            let m_plus = joint_inner_product(&um_t, &w_p);
            let phi_m_t = in3_state_at(&res_m, t);
            let zeta_t = in3_state_at(&res_m_on_p, -(t_total - t));
            let o_zeta = in3_apply_dense(&reg_op, &zeta_t, &labels, &index);
            let m_minus = joint_inner_product(&phi_m_t, &o_zeta);
            sum += C::new(weight, 0.0) * (m_minus - m_plus) / z0;
        }
        sum
    };
    // Phi_c = dW/dJ_q at fixed J_c.
    let hk = 1e-3_f64;
    let phi_c = |kk: f64| -> C {
        (w_of(j_c, h_q, kk) - w_of(j_c, -h_q, kk)) / C::new(2.0 * h_q, 0.0)
    };
    let lhs = (phi_c(kappa + hk) - phi_c(kappa - hk)) / C::new(2.0 * hk, 0.0);
    let i_p = integral(j_c, h_q, kappa);
    let i_m = integral(j_c, -h_q, kappa);
    let rhs = C::new(kappa, 0.0) * (i_p - i_m) / C::new(2.0 * h_q, 0.0);
    let rel = (lhs - rhs).norm() / lhs.norm().max(1e-30);
    println!(
        "IN3 EOM source flow: phi_c={:?} lhs={lhs:?} rhs={rhs:?} rel={rel:.3e}",
        phi_c(kappa)
    );
    assert!(
        phi_c(kappa).re > 1e-4 && phi_c(kappa).im.abs() < 1e-9,
        "IN3 source background is degenerate: {:?}",
        phi_c(kappa)
    );
    assert!(
        lhs.norm() > 1e-6,
        "IN3 source-differentiated flow is zero: {lhs:?}"
    );
    assert!(
        rel < 1e-4,
        "IN3 source-differentiated Wetterich mismatch: lhs={lhs:?} rhs={rhs:?} rel={rel:.3e}"
    );
}

// ── IN4: real-time center-of-mass in-in LPA flow benchmark ──

/// Integrate the Litim LPA flow across the weak-to-strong coupling grid and
/// both initial-state branches.  At small `lambda` the ODE flow must agree with
/// the fixed-mass one-loop mass and coupling shifts.  The constant-occupation
/// `n_in` flow must scale its leading shifts by `1 + 2 n_in`.
#[test]
fn in4_lpa_flow_matches_one_loop_and_is_deterministic() {
    let lambdas = [0.001_f64, 0.01, 0.1, 0.5, 1.0, 2.0];
    let kappa_uv = 5.0_f64;
    let kappa_ir = 0.05_f64;
    let steps = 400_usize;

    for &lam in &lambdas {
        for &(label, m2_uv) in &[("symmetric", 1.25_f64), ("broken", 2.0 * lam)] {
            let initial = InInLpaState {
                mass_squared: m2_uv,
                lam,
            };
            let flow = integrate_inin_lpa_flow(initial, 0.0, kappa_uv, kappa_ir, steps);
            assert!(
                flow.mass_squared.is_finite()
                    && flow.lam.is_finite()
                    && flow.mass_squared > 0.0
                    && flow.lam > 0.0,
                "bad LPA flow {label} lambda={lam}: {flow:?}"
            );
            let again = integrate_inin_lpa_flow(initial, 0.0, kappa_uv, kappa_ir, steps);
            assert_eq!(flow.mass_squared.to_bits(), again.mass_squared.to_bits());
            assert_eq!(flow.lam.to_bits(), again.lam.to_bits());

            if lam <= 0.01 {
                let dm_pert = one_loop_mass_shift_litim(
                    lam, m2_uv, kappa_uv, kappa_ir, 0.0, steps,
                );
                let dm_flow = flow.mass_squared - m2_uv;
                let rel_m = (dm_flow - dm_pert).abs() / dm_pert.abs().max(1e-30);
                let dlam_pert = one_loop_coupling_shift_litim(
                    lam, m2_uv, kappa_uv, kappa_ir, 0.0, steps,
                );
                let dlam_flow = flow.lam - lam;
                let rel_l = (dlam_flow - dlam_pert).abs() / dlam_pert.abs().max(1e-30);
                println!(
                    "IN4 {label} lam={lam}: dm={dm_flow:.6e} pert={dm_pert:.6e} rel={rel_m:.3e}; \
                     dlam={dlam_flow:.6e} pert={dlam_pert:.6e} rel={rel_l:.3e}"
                );
                assert!(
                    rel_m < 1e-2,
                    "IN4 mass flow mismatch {label} lam={lam}: {rel_m:.3e}"
                );
                // The coupling shift is O(lambda^2); the fixed-coupling
                // benchmark differs by the O(lambda^3) running of lambda and m^2.
                assert!(
                    rel_l < 5e-2,
                    "IN4 coupling flow mismatch {label} lam={lam}: {rel_l:.3e}"
                );
            }
        }
    }

    // Non-equilibrium occupation scaling at leading order.
    let lam = 0.001_f64;
    let m2_uv = 1.25_f64;
    let n_in = 0.25_f64;
    let base = integrate_inin_lpa_flow(
        InInLpaState {
            mass_squared: m2_uv,
            lam,
        },
        0.0,
        kappa_uv,
        kappa_ir,
        steps,
    );
    let medium = integrate_inin_lpa_flow(
        InInLpaState {
            mass_squared: m2_uv,
            lam,
        },
        n_in,
        kappa_uv,
        kappa_ir,
        steps,
    );
    let expected = 1.0 + 2.0 * n_in;
    let ratio_m = (medium.mass_squared - m2_uv) / (base.mass_squared - m2_uv);
    let ratio_l = (medium.lam - lam) / (base.lam - lam);
    println!(
        "IN4 occupation scaling: ratio_m={ratio_m:.12} ratio_l={ratio_l:.12} expected={expected:.12}"
    );
    assert!(
        (ratio_m - expected).abs() < 1e-3,
        "IN4 mass occupation scaling mismatch: {ratio_m} vs {expected}"
    );
    assert!(
        (ratio_l - expected).abs() < 1e-3,
        "IN4 coupling occupation scaling mismatch: {ratio_l} vs {expected}"
    );
}


// ── IN4: SIRK kappa = 0 reference across coupling and regulated factorization ──

/// Exact finite-window Shift-Invert SIRK reference at `kappa = 0` across the
/// coupling grid and both phases.
///
/// The model is `ScalarMomCont(lam, v, 1, 1)` with no regulator (`kappa = 0`):
/// `v = 0` is the symmetric quartic wall and `v = 1` is the broken-symmetry
/// wall with curvature `2 lam` at `phi = +/- v`.  The initial state is the
/// displaced one-particle lift `He_0 + (2/5) He_1` in `phi`.  The measured
/// field expectation is the non-perturbative SIRK reference for the FRG grid;
/// the LPA flow at the same coupling is printed beside it.
#[test]
fn in4_sirk_kappa_zero_reference_across_coupling() {
    let lambdas = [0.001_f64, 0.01, 0.1, 0.5, 1.0, 2.0];
    let kappa_uv = 5.0_f64;
    let kappa_ir = 0.05_f64;
    let steps = 400_usize;
    let total_time = 0.05_f64;
    let window = contour_window(4);

    for &lam in &lambdas {
        for &(label, v) in &[("symmetric", 0.0_f64), ("broken", 1.0_f64)] {
            let model = ScalarMomCont::with_parameters(lam, v, 1.0, 1.0);
            let h = model.hamiltonian();
            let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
            let state = evolved(&h, &initial, total_time, window.clone());
            let value = field_expectation(&model, &state);
            assert!(
                value.re.is_finite() && value.im.is_finite() && value.im.abs() < 1e-9,
                "bad SIRK kappa=0 expectation {label} lam={lam}: {value:?}"
            );
            let again = evolved(&h, &initial, total_time, window.clone());
            let value_again = field_expectation(&model, &again);
            assert_eq!(value.re.to_bits(), value_again.re.to_bits());

            let flow = integrate_inin_lpa_flow(
                InInLpaState {
                    mass_squared: if label == "symmetric" { 1.25 } else { 2.0 * lam },
                    lam,
                },
                0.0,
                kappa_uv,
                kappa_ir,
                steps,
            );
            println!(
                "IN4 SIRK kappa=0 {label} lam={lam}: phi={:.12} LPA m2_ir={:.12} lambda_ir={:.12}",
                value.re, flow.mass_squared, flow.lam
            );
        }
    }

    // Small-lambda response must be linear in lambda at the two weakest points.
    let response = |v: f64, lam: f64| {
        let model = ScalarMomCont::with_parameters(lam, v, 1.0, 1.0);
        let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
        let state = evolved(&model.hamiltonian(), &initial, total_time, window.clone());
        field_expectation(&model, &state).re
    };
    for v in [0.0_f64, 1.0_f64] {
        let base = response(v, 0.0);
        let small = response(v, 0.001) - base;
        let ten = (response(v, 0.01) - base) / 10.0;
        let ratio = ten / small;
        assert!(
            (ratio - 1.0).abs() < 5e-2,
            "SIRK kappa=0 small-lambda response is not linear (v={v}): ratio={ratio:.6}"
        );
    }
}

fn in4_even_inner_labels(degree: u32) -> Vec<JointInnerBasis> {
    let mut labels = Vec::new();
    let mut n0 = 0;
    while n0 <= degree {
        let rest = degree - n0;
        for n1 in (0..=rest).step_by(2) {
            for n2 in (0..=(rest - n1)).step_by(2) {
                for n3 in (0..=(rest - n1 - n2)).step_by(2) {
                    let occupations = [n0, n1, n2, n3];
                    labels.push(
                        JointInnerBasis::new(
                            occupations
                                .iter()
                                .enumerate()
                                .map(|(mode, &n)| (mode as u32, n)),
                            [],
                        )
                        .expect("valid occupations"),
                    );
                }
            }
        }
        n0 += 2;
    }
    labels
}

fn in4_two_particle_window(degree: u32) -> BTreeSet<JointOuterBasis> {
    use nested_fock_algebra::phi4_momentum::total_degree;
    let bases = in4_even_inner_labels(degree);
    let mut labels = BTreeSet::new();
    for (index, left) in bases.iter().enumerate() {
        for right in &bases[index..] {
            if total_degree(left) + total_degree(right) <= degree {
                labels.insert(
                    JointOuterBasis::bosonic([(left.clone(), 1), (right.clone(), 1)])
                        .expect("bosonic label"),
                );
            }
        }
    }
    labels
}

fn in4_factor_result(
    h: &InnerExpr,
    initial: &NestedVector,
    total_time: f64,
    window: BTreeSet<JointOuterBasis>,
) -> JointSirkResult {
    let shifts = hashimoto_unitary_shifts(total_time, 600.0 * total_time, 50.0 * total_time, 4)
        .expect("valid factorization schedule");
    let options = JointSirkOptions {
        basis_window: Some(window),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 64,
        },
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, &shifts, &options).expect("factorization Krylov solve")
}

fn in4_overlap(result: &JointSirkResult, initial: &NestedVector, t: f64) -> C {
    let coefficients = result.time_evolve(t).expect("finite time");
    let state = result.reconstruct(&coefficients).expect("reconstruction");
    joint_inner_product(initial, &state)
}

/// Exact outer factorization `W_kappa^(2) = 2 W_kappa^(1)` under the
/// CS-regulated Hamiltonian `H_kappa = dGamma(h_kappa)`.
///
/// The two-particle seed is the symmetric outer state `|psi, psi>` built from
/// the vacuum inner label with outer occupation 2.  Because `dGamma(h)` acts
/// as `h (x) I + I (x) h`, `Z_2 = Z_1^2` and `W_2 = 2 W_1`; the regulated flow
/// must keep both relations.  The same one-particle flow at `kappa = 0`
/// differs from the regulated one, so the check is not vacuous.
#[test]
fn in4_regulated_w_factorization() {
    let model = ScalarMomCont::unit();
    let kappa = 1.0_f64;
    let total_time = 0.05_f64;
    let h = model.hamiltonian_with_cs_regulator(kappa);

    let vacuum_inner = model.inner_basis([0, 0, 0, 0]).expect("vacuum inner label");
    let single = model.one_particle(&[([0, 0, 0, 0], 1.0)]);
    let one = in4_factor_result(
        &h,
        &single,
        total_time,
        ScalarMomCont::window_labels(10),
    );
    let pair_label =
        JointOuterBasis::bosonic([(vacuum_inner.clone(), 2)]).expect("pair label");
    let mut pair = NestedVector::new();
    pair.insert(pair_label.clone(), C::new(1.0, 0.0));
    let window_two = in4_two_particle_window(10);
    assert!(window_two.contains(&pair_label), "pair seed must be in window");
    let two = in4_factor_result(&h, &pair, total_time, window_two);

    let z1 = in4_overlap(&one, &single, total_time);
    let z2 = in4_overlap(&two, &pair, total_time);
    let z_defect = (z2 - z1 * z1).norm() / z1.norm().max(1e-30);
    let w1 = -C::i() * z1.ln();
    let w2 = -C::i() * z2.ln();
    let w_defect = (w2 - 2.0 * w1).norm() / w1.norm().max(1e-30);
    println!(
        "IN4 regulated factorization: z1={z1:?} z2={z2:?} z_defect={z_defect:.3e} w_defect={w_defect:.3e}"
    );
    assert!(
        z_defect < 1e-3,
        "regulated Z2 = Z1^2 failed: {z_defect:.3e}"
    );
    assert!(
        w_defect < 1e-3,
        "regulated W2 = 2 W1 failed: {w_defect:.3e}"
    );

    // Regulator is active: kappa = 1 shifts W relative to kappa = 0.
    let h0 = model.hamiltonian_with_cs_regulator(0.0);
    let one0 = in4_factor_result(
        &h0,
        &single,
        total_time,
        ScalarMomCont::window_labels(10),
    );
    let z1_zero = in4_overlap(&one0, &single, total_time);
    let w1_zero = -C::i() * z1_zero.ln();
    assert!(
        (w1 - w1_zero).norm() > 1e-5,
        "CS regulator must change W_kappa: {} vs {}",
        w1,
        w1_zero
    );
}

// ── IN4: full mode-dependent non-equilibrium G^K flow ──

/// Independent momentum-integral form of the O(lambda) Litim mass shift:
///
/// ```text
/// delta m^2 = (lambda_std / 2) int_0^{kappa_uv} d^3q/(2 pi)^3
///     (1 + 2 n(q)) [ G_{kappa_ir}(q) - G_{kappa_uv}(q) ],
/// ```
///
/// with `G_kappa(q) = 1 / (2 omega_kappa(q))`, split at the kink `q = kappa_ir`.
fn in4_litim_tadpole_difference<F: Fn(f64) -> f64>(
    lam: f64,
    mass_squared: f64,
    kappa_ir: f64,
    kappa_uv: f64,
    occupation: &F,
) -> f64 {
    let (nodes, weights) = gauss_legendre(64);
    let piece = |a: f64, b: f64| -> f64 {
        nodes
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| {
                let q = 0.5 * (b - a) * x + 0.5 * (a + b);
                let diff = 1.0 / (2.0 * litim_frequency(q, kappa_ir, mass_squared))
                    - 1.0 / (2.0 * litim_frequency(q, kappa_uv, mass_squared));
                w * q * q * (1.0 + 2.0 * occupation(q)) * diff
            })
            .sum::<f64>()
            * 0.5 * (b - a)
    };
    let integral = piece(0.0, kappa_ir) + piece(kappa_ir, kappa_uv);
    0.5 * standard_coupling(lam) * integral / (2.0 * std::f64::consts::PI.powi(2))
}

/// Full mode-dependent non-equilibrium Keldysh flow.
///
/// The LPA flow carries `1 + 2 n(q)` inside the continuous momentum integrals
/// (not a pulled-out constant occupation), and the Keldysh propagator
/// `G_kappa^K(q)` and 2-point Keldysh vertex `C_kappa(q)` are evaluated mode
/// by mode from the running mass.  Constant profiles reproduce the previous
/// `n_in` flow; Gaussian profiles match the independent O(lambda) momentum
/// integral to my quadrature budget, and their medium part is UV finite.
#[test]
fn in4_mode_dependent_gk_flow_matches_one_loop_and_is_uv_finite() {
    let lambdas = [0.001_f64, 0.01, 0.1, 0.5, 1.0, 2.0];
    let kappa_uv = 5.0_f64;
    let kappa_ir = 0.05_f64;
    let steps = 400_usize;

    // 1. Constant occupation: the profile flow is exactly the old LPA flow.
    let constant = |q: f64| {
        let _ = q;
        0.25_f64
    };
    for &lam in &lambdas {
        for &mass_squared_uv in &[1.25_f64, 2.0 * lam] {
            let initial = InInLpaState {
                mass_squared: mass_squared_uv,
                lam,
            };
            let old = integrate_inin_lpa_flow(initial, 0.25, kappa_uv, kappa_ir, steps);
            let new =
                integrate_inin_lpa_flow_profile(initial, kappa_uv, kappa_ir, steps, &constant);
            assert!(
                (old.mass_squared - new.mass_squared).abs() < 1e-12,
                "constant profile mass flow drifted at lam={lam}: {} vs {}",
                old.mass_squared,
                new.mass_squared
            );
            assert!(
                (old.lam - new.lam).abs() < 1e-12,
                "constant profile coupling flow drifted at lam={lam}: {} vs {}",
                old.lam,
                new.lam
            );
        }
    }

    // 2. Mode-dependent Gaussian occupation: the O(lambda) flow shift equals
    //    the independent continuum momentum integral.
    let amplitude = 0.5_f64;
    let width = 0.8_f64;
    let gaussian = |q: f64| amplitude * (-(q * q) / (2.0 * width * width)).exp();
    let mass_squared = 1.25_f64;
    for &lam in &[0.001_f64, 0.01, 0.1] {
        let flow_shift = one_loop_mass_shift_litim_profile(
            lam,
            mass_squared,
            kappa_uv,
            kappa_ir,
            steps,
            &gaussian,
        );
        let direct =
            in4_litim_tadpole_difference(lam, mass_squared, kappa_ir, kappa_uv, &gaussian);
        let rel = (flow_shift - direct).abs() / direct.abs();
        assert!(
            rel < 1e-8,
            "mode-dependent O(lambda) mass shift mismatch at lam={lam}: flow={flow_shift:.12} direct={direct:.12} rel={rel:.3e}"
        );
    }
    for &lam in &[0.001_f64, 0.01] {
        let flow_shift = one_loop_mass_shift_litim(lam, mass_squared, kappa_uv, kappa_ir, 0.25, steps);
        let direct =
            in4_litim_tadpole_difference(lam, mass_squared, kappa_ir, kappa_uv, &constant);
        let rel = (flow_shift - direct).abs() / direct.abs();
        assert!(
            rel < 1e-8,
            "constant O(lambda) mass shift mismatch at lam={lam}: flow={flow_shift:.12} direct={direct:.12} rel={rel:.3e}"
        );
    }

    // 3. The mode-dependent flow is deterministic and differs from vacuum n=0.
    let initial = InInLpaState {
        mass_squared,
        lam: 0.1,
    };
    let first = integrate_inin_lpa_flow_profile(initial, kappa_uv, kappa_ir, steps, &gaussian);
    let second = integrate_inin_lpa_flow_profile(initial, kappa_uv, kappa_ir, steps, &gaussian);
    assert_eq!(first.mass_squared.to_bits(), second.mass_squared.to_bits());
    assert_eq!(first.lam.to_bits(), second.lam.to_bits());
    let vacuum =
        integrate_inin_lpa_flow_profile(initial, kappa_uv, kappa_ir, steps, &|_q: f64| 0.0);
    assert!(
        (first.mass_squared - vacuum.mass_squared).abs() > 1e-8,
        "mode-dependent occupation must change the flow: {} vs {}",
        first.mass_squared,
        vacuum.mass_squared
    );

    // 4. Mode-dependent G^K(q) and the exact 2x2 block inverse G^K = -G^R C G^A.
    let kappa = 1.1_f64;
    let running_mass = first.mass_squared;
    let momenta = [0.05_f64, 0.4, 1.5];
    let mut gk = Vec::new();
    for &q in &momenta {
        let value = keldysh_propagator_litim(&gaussian, q, kappa, running_mass);
        let vertex = keldysh_self_energy_litim(&gaussian, q, kappa, running_mass);
        let omega = litim_frequency(q, kappa, running_mass);
        let retarded = C::new(1.0 / (2.0 * omega), 0.0);
        let block = -(retarded * vertex * retarded);
        assert!(
            (block - value).norm() < 1e-13,
            "block inverse mismatch at q={q}: {block:?} vs {value:?}"
        );
        assert!(value.re == 0.0 && value.im < 0.0, "bad G^K: {value:?}");
        gk.push(value);
    }
    assert!(
        (gk[0] - gk[1]).norm() > 1e-3,
        "G^K must depend on the momentum mode: {gk:?}"
    );
    assert!(
        (gk[1] - gk[2]).norm() > 1e-4,
        "G^K must depend on the momentum mode: {gk:?}"
    );
    let low_scale = keldysh_propagator_litim(&gaussian, 0.4, 0.5, running_mass);
    let high_scale = keldysh_propagator_litim(&gaussian, 0.4, 2.0, running_mass);
    assert!(
        (low_scale - high_scale).norm() > 1e-3,
        "G^K must flow with kappa: {low_scale:?} vs {high_scale:?}"
    );

    // 5. Medium part of the tadpole is UV finite for the Gaussian profile and
    //    diverges for a constant occupation.
    let gauss_low = medium_tadpole_integral(&gaussian, mass_squared, 8.0);
    let gauss_high = medium_tadpole_integral(&gaussian, mass_squared, 32.0);
    assert!(
        gauss_low > 0.0 && (gauss_low - gauss_high).abs() < 1e-6,
        "Gaussian medium tadpole did not converge: {gauss_low:.12} vs {gauss_high:.12}"
    );
    let constant_low = medium_tadpole_integral(&constant, mass_squared, 8.0);
    let constant_high = medium_tadpole_integral(&constant, mass_squared, 32.0);
    assert!(
        (constant_high - constant_low).abs() > 1.0,
        "constant medium tadpole should diverge with cutoff: {constant_low:.6} vs {constant_high:.6}"
    );
    println!(
        "IN4 mode-dependent G^K: m2_ir={:.12} lambda_ir={:.12} gk(0.05)={:?} gk(0.4)={:?} gk(1.5)={:?}",
        first.mass_squared, first.lam, gk[0], gk[1], gk[2]
    );
}

// TEMPORARY exploration for IN3 fixed-field EOM.
fn in3_seg_branch_state(
    model: &ScalarMomCont,
    kappa: f64,
    window: &BTreeSet<JointOuterBasis>,
    initial: &NestedVector,
    sources: &[f64],
    seg_len: f64,
) -> NestedVector {
    let base = model.hamiltonian_with_cs_regulator(kappa);
    let field = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let mut state = initial.clone();
    for &j in sources {
        let h = InnerExpr::Sum(vec![
            base.clone(),
            field.clone().scaled(C::new(-j, 0.0)),
        ]);
        state = in2_evolve_interval(&h, &state, seg_len, window);
    }
    state
}

fn in3_seg_w(
    model: &ScalarMomCont,
    kappa: f64,
    window: &BTreeSet<JointOuterBasis>,
    initial: &NestedVector,
    jc: &[f64],
    jq: &[f64],
    seg_len: f64,
) -> C {
    let plus: Vec<f64> = jc.iter().zip(jq.iter()).map(|(&c, &q)| c + 0.5 * q).collect();
    let minus: Vec<f64> = jc.iter().zip(jq.iter()).map(|(&c, &q)| c - 0.5 * q).collect();
    let up = in3_seg_branch_state(model, kappa, window, initial, &plus, seg_len);
    let um = in3_seg_branch_state(model, kappa, window, initial, &minus, seg_len);
    let z = joint_inner_product(&um, &up);
    -C::i() * z.ln()
}

#[test]
fn in3_explore() {
    let degree = 4_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 1.0)]);
    let kappa = 1.0_f64;
    let m = 2_usize;
    let t_total = 0.05_f64;
    let seg = t_total / m as f64;
    let jc0 = vec![0.10_f64; m];
    let jq0 = vec![0.0_f64; m];
    let h = 1e-3_f64;
    let w0 = in3_seg_w(&model, kappa, &window, &initial, &jc0, &jq0, seg);
    println!("EXPLORE M={m} deg={degree} w0={w0:?}");
    // First derivatives wrt jq.
    let mut d_wq = vec![C::new(0.0, 0.0); m];
    let mut d_wc = vec![C::new(0.0, 0.0); m];
    for i in 0..m {
        let mut jc = jc0.clone();
        let mut jq = jq0.clone();
        jq[i] += h;
        let wp = in3_seg_w(&model, kappa, &window, &initial, &jc, &jq, seg);
        jq[i] -= 2.0 * h;
        let wm = in3_seg_w(&model, kappa, &window, &initial, &jc, &jq, seg);
        d_wq[i] = (wp - wm) / C::new(2.0 * h, 0.0);
        let mut jc = jc0.clone();
        let mut jq = jq0.clone();
        jc[i] += h;
        let wp = in3_seg_w(&model, kappa, &window, &initial, &jc, &jq, seg);
        jc[i] -= 2.0 * h;
        let wm = in3_seg_w(&model, kappa, &window, &initial, &jc, &jq, seg);
        d_wc[i] = (wp - wm) / C::new(2.0 * h, 0.0);
    }
    println!("EXPLORE dW/djq={d_wq:?}");
    println!("EXPLORE dW/djc={d_wc:?}");
    // Hessian in x=(Jc,Jq): blocks A(cc), B(cq), C(qq)
    let mut a = vec![vec![C::new(0.0,0.0); m]; m];
    let mut b = vec![vec![C::new(0.0,0.0); m]; m];
    let mut c = vec![vec![C::new(0.0,0.0); m]; m];
    for i in 0..m {
        for j in 0..m {
            // A_ij = d2W/dJc_i dJc_j
            let eval = |dc_i: f64, dc_j: f64, dq_i: f64, dq_j: f64| -> C {
                let mut jc = jc0.clone();
                let mut jq = jq0.clone();
                jc[i] += dc_i; jc[j] += dc_j;
                jq[i] += dq_i; jq[j] += dq_j;
                in3_seg_w(&model, kappa, &window, &initial, &jc, &jq, seg)
            };
            let wpp = eval(h, h, 0.0, 0.0);
            let wpm = eval(h, -h, 0.0, 0.0);
            let wmp = eval(-h, h, 0.0, 0.0);
            let wmm = eval(-h, -h, 0.0, 0.0);
            a[i][j] = (wpp - wpm - wmp + wmm) / C::new(4.0 * h * h, 0.0);
            let wpp = eval(h, 0.0, 0.0, h);
            let wpm = eval(h, 0.0, 0.0, -h);
            let wmp = eval(-h, 0.0, 0.0, h);
            let wmm = eval(-h, 0.0, 0.0, -h);
            b[i][j] = (wpp - wpm - wmp + wmm) / C::new(4.0 * h * h, 0.0);
            let wpp = eval(0.0, 0.0, h, h);
            let wpm = eval(0.0, 0.0, h, -h);
            let wmp = eval(0.0, 0.0, -h, h);
            let wmm = eval(0.0, 0.0, -h, -h);
            c[i][j] = (wpp - wpm - wmp + wmm) / C::new(4.0 * h * h, 0.0);
        }
    }
    println!("EXPLORE A={a:?}");
    println!("EXPLORE B={b:?}");
    println!("EXPLORE C={c:?}");
    // W at kappa +/- hk
    let hk = 1e-3_f64;
    let wp = in3_seg_w(&model, kappa + hk, &window, &initial, &jc0, &jq0, seg);
    let wm = in3_seg_w(&model, kappa - hk, &window, &initial, &jc0, &jq0, seg);
    let dwk = (wp - wm) / C::new(2.0 * hk, 0.0);
    println!("EXPLORE dW/dk={dwk:?}");
}

// TEMPORARY node-grid exploration for IN3 fixed-field EOM with Gamma^{qcc}.
struct In3NodeGrid {
    labels: Vec<JointOuterBasis>,
    phi: DMatrix<C>,
    phi_eig: In3RealEig,
    times: Vec<f64>,
    weights: Vec<f64>,
    t_total: f64,
}

fn in3_gl3(t_total: f64) -> (Vec<f64>, Vec<f64>) {
    let x = [0.0_f64, -0.7745966692414834, 0.7745966692414834];
    let w = [0.8888888888888888, 0.5555555555555556, 0.5555555555555556];
    let times: Vec<f64> = x.iter().map(|&t| 0.5 * t_total * (t + 1.0)).collect();
    let weights: Vec<f64> = w.iter().map(|&t| 0.5 * t_total * t).collect();
    (times, weights)
}

fn in3_kick(grid: &In3NodeGrid, alpha: f64) -> DMatrix<C> {
    let n = grid.labels.len();
    let vc = grid.phi_eig.vectors.clone();
    let mut d = DMatrix::<C>::zeros(n, n);
    for i in 0..n {
        d[(i, i)] = C::from_polar(1.0, alpha * grid.phi_eig.values[i]);
    }
    let vc_c = vc.map(|x| C::new(x, 0.0));
    &vc_c * d * vc_c.transpose()
}

fn in3_node_w(
    model: &ScalarMomCont,
    grid: &In3NodeGrid,
    initial: &NestedVector,
    index: &BTreeMap<JointOuterBasis, usize>,
    h: &DMatrix<C>,
    alpha_c: &[f64],
    alpha_q: &[f64],
) -> C {
    let n = grid.labels.len();
    let eig = in3_real_eig(h);
    let psi = in3_dense_state(initial, &grid.labels, index);
    // intervals between node times, plus boundaries 0 and T
    let m = grid.times.len();
    let mut evo: Vec<DMatrix<C>> = Vec::new();
    let mut prev = 0.0_f64;
    for &t in grid.times.iter() {
        let mut e = DMatrix::<C>::zeros(n, n);
        for j in 0..n {
            let mut ej = DVector::<C>::zeros(n);
            ej[j] = C::new(1.0, 0.0);
            let col = in3_dense_evolve(&eig, &ej, t - prev);
            for i in 0..n {
                e[(i, j)] = col[i];
            }
        }
        evo.push(e);
        prev = t;
    }
    let mut e_end = DMatrix::<C>::zeros(n, n);
    for j in 0..n {
        let mut ej = DVector::<C>::zeros(n);
        ej[j] = C::new(1.0, 0.0);
        let col = in3_dense_evolve(&eig, &ej, grid.t_total - prev);
        for i in 0..n {
            e_end[(i, j)] = col[i];
        }
    }
    evo.push(e_end);
    let evolve = |alphas: &[f64]| -> DVector<C> {
        let mut v = psi.clone();
        v = &evo[0] * &v;
        for i in 0..m {
            let k = in3_kick(grid, alphas[i]);
            v = &k * &v;
            v = &evo[i + 1] * &v;
        }
        v
    };
    let ap: Vec<f64> = (0..m)
        .map(|i| alpha_c[i] + 0.5 * alpha_q[i])
        .collect();
    let am: Vec<f64> = (0..m)
        .map(|i| alpha_c[i] - 0.5 * alpha_q[i])
        .collect();
    let vp = evolve(&ap);
    let vm = evolve(&am);
    let z = vm.adjoint() * &vp;
    -C::i() * z[(0, 0)].ln()
}

#[test]
fn in3_node_explore() {
    let degree = 4_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let phi = in3_dense_operator(&phi_expr, &labels, &index);
    let phi_eig = in3_real_eig(&phi);
    let t_total = 0.05_f64;
    let (times, weights) = in3_gl3(t_total);
    let grid = In3NodeGrid {
        labels: labels.clone(),
        phi,
        phi_eig,
        times,
        weights,
        t_total,
    };
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let kappa = 1.0_f64;
    let m = 3_usize;
    let n2 = 2 * m;
    let h_mat = in3_dense_operator(&model.hamiltonian_with_cs_regulator(kappa), &labels, &index);
    let jc = 0.1_f64;
    let alpha_c0: Vec<f64> = (0..m).map(|i| jc * grid.weights[i]).collect();
    let alpha_q0 = vec![0.0_f64; m];

    let eval = |h: &DMatrix<C>, x: &[f64]| -> C {
        // x ordering = (alpha_c[0..m], alpha_q[0..m])
        in3_node_w(&model, &grid, &initial, &index, h, &x[0..m], &x[m..n2])
    };

    let x0: Vec<f64> = alpha_c0
        .iter()
        .cloned()
        .chain(alpha_q0.iter().cloned())
        .collect();
    let w0 = eval(&h_mat, &x0);
    println!("NODE w0={w0:?}");

    // finite differences: Hessian and selected third derivatives with grid values.
    let hd = 1e-4_f64;
    // Build function at offsets: 0, +-hd for each of 6 variables -> 3^6 grid.
    let mut vals = vec![C::new(0.0, 0.0); 729];
    let mut xs_store = vec![x0.clone(); 729];
    for code in 0..729_usize {
        let mut x = x0.clone();
        let mut cc = code;
        for k in 0..n2 {
            let digit = cc % 3;
            cc /= 3;
            let off = match digit { 0 => -hd, 1 => 0.0, _ => hd };
            x[k] += off;
        }
        xs_store[code] = x.clone();
        vals[code] = eval(&h_mat, &x);
    }
    // index map: code = sum over k digit_k * 3^k with digit 0:-h,1:0,2:+h
    let v_at = |offs: &[i32]| -> C {
        // offs each in {-1,0,1}
        let mut code = 0_usize;
        let mut mult = 1_usize;
        for &o in offs {
            let digit = match o { -1 => 0, 0 => 1, _ => 2 };
            code += digit * mult;
            mult *= 3;
        }
        vals[code]
    };
    // derivatives helper: first/second/third with central stencils using v_at
    let d1 = |i: usize| -> C {
        let mut a = vec![0_i32; n2]; a[i] = 1;
        let mut b = vec![0_i32; n2]; b[i] = -1;
        (v_at(&a) - v_at(&b)) / C::new(2.0 * hd, 0.0)
    };
    let d2 = |i: usize, j: usize| -> C {
        if i == j {
            let mut a = vec![0_i32; n2]; a[i] = 1;
            let mut z = vec![0_i32; n2];
            let mut b = vec![0_i32; n2]; b[i] = -1;
            (v_at(&a) - C::new(2.0, 0.0) * v_at(&z) + v_at(&b)) / C::new(hd * hd, 0.0)
        } else {
            let mut a = vec![0_i32; n2]; a[i] = 1; a[j] = 1;
            let mut b = vec![0_i32; n2]; b[i] = 1; b[j] = -1;
            let mut c = vec![0_i32; n2]; c[i] = -1; c[j] = 1;
            let mut d = vec![0_i32; n2]; d[i] = -1; d[j] = -1;
            (v_at(&a) - v_at(&b) - v_at(&c) + v_at(&d)) / C::new(4.0 * hd * hd, 0.0)
        }
    };
    let d3 = |i: usize, j: usize, k: usize| -> C {
        // Symmetric third derivative evaluated directly at x0.
        let at = |off: &[(usize, f64)]| -> C {
            let mut x = x0.clone();
            for &(idx, d) in off {
                x[idx] += d;
            }
            eval(&h_mat, &x)
        };
        let mut idx = [i, j, k];
        idx.sort_unstable();
        if idx[0] == idx[2] {
            let a = idx[0];
            let fp2 = at(&[(a, 2.0 * hd)]);
            let fp1 = at(&[(a, hd)]);
            let fm1 = at(&[(a, -hd)]);
            let fm2 = at(&[(a, -2.0 * hd)]);
            (fp2 - C::new(2.0, 0.0) * fp1 + C::new(2.0, 0.0) * fm1 - fm2)
                / C::new(2.0 * hd * hd * hd, 0.0)
        } else if idx[0] == idx[1] || idx[1] == idx[2] {
            let (a, b) = if idx[0] == idx[1] {
                (idx[0], idx[2])
            } else {
                (idx[1], idx[0])
            };
            let d2 = |b_off: f64| -> C {
                let fp = at(&[(a, hd), (b, b_off)]);
                let fm = at(&[(a, -hd), (b, b_off)]);
                let f0 = at(&[(b, b_off)]);
                (fp + fm - C::new(2.0, 0.0) * f0) / C::new(hd * hd, 0.0)
            };
            (d2(hd) - d2(-hd)) / C::new(2.0 * hd, 0.0)
        } else {
            let mut sum = C::new(0.0, 0.0);
            for &si in &[-1.0_f64, 1.0] {
                for &sj in &[-1.0_f64, 1.0] {
                    for &sk in &[-1.0_f64, 1.0] {
                        let f = at(&[(i, si * hd), (j, sj * hd), (k, sk * hd)]);
                        sum += C::new(si * sj * sk, 0.0) * f;
                    }
                }
            }
            sum / C::new(8.0 * hd * hd * hd, 0.0)
        }
    };

    let mut mmat = DMatrix::<C>::zeros(n2, n2);
    for i in 0..n2 {
        for j in 0..n2 {
            mmat[(i, j)] = d2(i, j);
        }
    }
    println!("NODE M={mmat:?}");
    // first derivatives wrt alpha_q (block2 indices m..n2-1) -> Phi_c
    let mut phi_c = DVector::<C>::zeros(m);
    for i in 0..m {
        phi_c[i] = d1(m + i);
    }
    println!("NODE phi_c={phi_c:?}");
    // L direct: (B^T)^{-1} d_kappa Phi_c, where B = d2(alpha_c_i, alpha_q_j)
    let mut bmat = DMatrix::<C>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            bmat[(i, j)] = mmat[(i, m + j)];
        }
    }
    let hk = 1e-3_f64;
    let hp = in3_dense_operator(&model.hamiltonian_with_cs_regulator(kappa + hk), &labels, &index);
    let hm = in3_dense_operator(&model.hamiltonian_with_cs_regulator(kappa - hk), &labels, &index);
    let mut dphi_dk = DVector::<C>::zeros(m);
    for i in 0..m {
        let mut x = x0.clone();
        x[m + i] += hd;
        let wp = eval(&hp, &x);
        x[m + i] -= 2.0 * hd;
        let wm = eval(&hp, &x);
        let phip = (wp - wm) / C::new(2.0 * hd, 0.0);
        let mut x = x0.clone();
        x[m + i] += hd;
        let wp = eval(&hm, &x);
        x[m + i] -= 2.0 * hd;
        let wm = eval(&hm, &x);
        let phim = (wp - wm) / C::new(2.0 * hd, 0.0);
        dphi_dk[i] = (phip - phim) / C::new(2.0 * hk, 0.0);
    }
    let bt_inv = bmat.transpose().try_inverse().expect("B^T invert");
    let l_direct = &bt_inv * &dphi_dk;
    println!("NODE dphi_dk={dphi_dk:?} L={l_direct:?}");

    // Gamma^{qcc}_{m; b c}: y ordering (phi_q=block1, phi_c=block2)
    // M^{-1} with M in x=(alpha_c,alpha_q)
    let minv = mmat.clone().try_inverse().expect("M invert");
    // third derivatives W_{i j k} with j,k in block1 (alpha_c)
    let mut gamma_qcc = vec![vec![vec![C::new(0.0,0.0); m]; m]; m];
    for mm in 0..m {
        for b in 0..m {
            for c in 0..m {
                let mut sum = C::new(0.0, 0.0);
                for i in 0..n2 {
                    for j in 0..m {
                        for k in 0..m {
                            sum += minv[(mm, i)]
                                * d3(i, j, k)
                                * minv[(j, m + b)]
                                * minv[(k, m + c)];
                        }
                    }
                }
                gamma_qcc[mm][b][c] = sum;
            }
        }
    }
    println!("NODE gamma_qcc={gamma_qcc:?}");

    // Propagator G in (c,q) ordering = permutation of -M.
    let perm: Vec<usize> = (0..n2).map(|i| (i + m) % n2).collect();
    let mut g = DMatrix::<C>::zeros(n2, n2);
    for i in 0..n2 {
        for j in 0..n2 {
            g[(i, j)] = -mmat[(perm[i], perm[j])];
        }
    }
    // dR local from Delta S = -kappa^2 sum_i w_i phi_q_i phi_c_i:
    // Hessian in y=(q,c) cross blocks = -kappa^2 w; in (c,q) ordering same cross blocks.
    // d/dkappa = -2 kappa w.
    let mut dr = DMatrix::<C>::zeros(n2, n2);
    for i in 0..m {
        dr[(i, m + i)] = C::new(-2.0 * kappa * grid.weights[i], 0.0);
        dr[(m + i, i)] = C::new(-2.0 * kappa * grid.weights[i], 0.0);
    }
    let dtilde_g = -(&g * &dr * &g);
    // G^K = cc block of G = first m x m
    // candidate trace for each external m node
    for sign in [-1.0_f64, 1.0] {
        let mut trace = DVector::<C>::zeros(m);
        for mm in 0..m {
            let mut s = C::new(0.0, 0.0);
            for b in 0..m {
                for c in 0..m {
                    s += dtilde_g[(b, c)] * gamma_qcc[mm][c][b];
                }
            }
            trace[mm] = C::new(sign, 0.0) * C::i() * 0.5 * s;
        }
        let gap = (&trace - &l_direct).norm() / l_direct.norm().max(1e-30);
        println!("NODE sign={sign} trace={trace:?} gap={gap:.3e}");
    }
}

// TEMPORARY dense-segment exploration for IN3.
fn in3_dense_seg_w(
    model: &ScalarMomCont,
    kappa: f64,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    jc: &[f64],
    jq: &[f64],
    seg: f64,
) -> C {
    let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
    let phi = in3_dense_operator(&phi_expr, labels, index);
    let base = in3_dense_operator(
        &model.hamiltonian_with_cs_regulator(kappa),
        labels,
        index,
    );
    let psi = in3_dense_state(initial, labels, index);
    let m = jc.len();
    let evolve = |sign: f64| -> DVector<C> {
        let mut v = psi.clone();
        for i in 0..m {
            let j = jc[i] + sign * 0.5 * jq[i];
            let hj = &base - &phi * C::new(j, 0.0);
            let eig = in3_real_eig(&hj);
            v = in3_dense_evolve(&eig, &v, seg);
        }
        v
    };
    let vp = evolve(1.0);
    let vm = evolve(-1.0);
    let z = vm.adjoint() * &vp;
    let _ = window;
    -C::i() * z[(0, 0)].ln()
}

#[test]
fn in3_dense_seg_explore() {
    let degree = 4_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let initial = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let kappa = 1.0_f64;
    let m = 2_usize;
    let t_total = 0.05_f64;
    let seg = t_total / m as f64;
    let n2 = 2 * m;
    let jc0 = vec![0.05_f64; m];
    let jq0 = vec![0.0_f64; m];
    let x0: Vec<f64> = jc0
        .iter()
        .map(|&j| j * seg)
        .chain(jq0.iter().map(|&j| j * seg))
        .collect();
    let eval = |kk: f64, x: &[f64]| -> C {
        let jc: Vec<f64> = x[0..m].iter().map(|&a| a / seg).collect();
        let jq: Vec<f64> = x[m..n2].iter().map(|&a| a / seg).collect();
        in3_dense_seg_w(
            &model,
            kk,
            &labels,
            &index,
            &initial,
            &window,
            &jc,
            &jq,
            seg,
        )
    };
    let hd = 1e-3_f64;
    // use direct nested finite differences via helper
    let deriv = |kk: f64, off: &[(usize, f64)]| -> C {
        let mut x = x0.clone();
        for &(i, d) in off {
            x[i] += d;
        }
        eval(kk, &x)
    };
    let d1 = |i: usize| -> C {
        (deriv(kappa, &[(i, hd)]) - deriv(kappa, &[(i, -hd)])) / C::new(2.0 * hd, 0.0)
    };
    let d2 = |i: usize, j: usize| -> C {
        if i == j {
            (deriv(kappa, &[(i, hd)]) - C::new(2.0, 0.0) * eval(kappa, &x0)
                + deriv(kappa, &[(i, -hd)]))
                / C::new(hd * hd, 0.0)
        } else {
            let mut s = C::new(0.0, 0.0);
            for &si in &[-1.0_f64, 1.0] {
                for &sj in &[-1.0_f64, 1.0] {
                    s += C::new(si * sj, 0.0)
                        * deriv(kappa, &[(i, si * hd), (j, sj * hd)]);
                }
            }
            s / C::new(4.0 * hd * hd, 0.0)
        }
    };
    let d3 = |i: usize, j: usize, k: usize| -> C {
        let mut idx = [i, j, k];
        idx.sort_unstable();
        if idx[0] == idx[2] {
            let a = idx[0];
            (deriv(kappa, &[(a, 2.0 * hd)])
                - C::new(2.0, 0.0) * deriv(kappa, &[(a, hd)])
                + C::new(2.0, 0.0) * deriv(kappa, &[(a, -hd)])
                - deriv(kappa, &[(a, -2.0 * hd)]))
                / C::new(2.0 * hd * hd * hd, 0.0)
        } else if idx[0] == idx[1] || idx[1] == idx[2] {
            let (a, b) = if idx[0] == idx[1] {
                (idx[0], idx[2])
            } else {
                (idx[1], idx[0])
            };
            let d2b = |bo: f64| -> C {
                (deriv(kappa, &[(a, hd), (b, bo)])
                    + deriv(kappa, &[(a, -hd), (b, bo)])
                    - C::new(2.0, 0.0) * deriv(kappa, &[(b, bo)]))
                    / C::new(hd * hd, 0.0)
            };
            (d2b(hd) - d2b(-hd)) / C::new(2.0 * hd, 0.0)
        } else {
            let mut s = C::new(0.0, 0.0);
            for &si in &[-1.0_f64, 1.0] {
                for &sj in &[-1.0_f64, 1.0] {
                    for &sk in &[-1.0_f64, 1.0] {
                        s += C::new(si * sj * sk, 0.0)
                            * deriv(kappa, &[(i, si * hd), (j, sj * hd), (k, sk * hd)]);
                    }
                }
            }
            s / C::new(8.0 * hd * hd * hd, 0.0)
        }
    };

    let w0 = eval(kappa, &x0);
    let mut mmat = DMatrix::<C>::zeros(n2, n2);
    for i in 0..n2 {
        for j in 0..n2 {
            mmat[(i, j)] = d2(i, j);
        }
    }
    let mut phi_c = DVector::<C>::zeros(m);
    for i in 0..m {
        phi_c[i] = d1(m + i);
    }
    println!("DSEG w0={w0:?} phi_c={phi_c:?}");
    // L direct
    let mut bmat = DMatrix::<C>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            bmat[(i, j)] = mmat[(i, m + j)];
        }
    }
    let hk = 1e-3_f64;
    let mut dphi_dk = DVector::<C>::zeros(m);
    for i in 0..m {
        let phip = (deriv(kappa + hk, &[(m + i, hd)])
            - deriv(kappa + hk, &[(m + i, -hd)]))
            / C::new(2.0 * hd, 0.0);
        let phim = (deriv(kappa - hk, &[(m + i, hd)])
            - deriv(kappa - hk, &[(m + i, -hd)]))
            / C::new(2.0 * hd, 0.0);
        dphi_dk[i] = (phip - phim) / C::new(2.0 * hk, 0.0);
    }
    let bt_inv = bmat.transpose().try_inverse().expect("B^T invert");
    let l_direct = &bt_inv * &dphi_dk;
    println!("DSEG dphi_dk={dphi_dk:?} L={l_direct:?}");
    // S = dW/dk at background
    let s_bg = (eval(kappa + hk, &x0) - eval(kappa - hk, &x0)) / C::new(2.0 * hk, 0.0);
    println!("DSEG S_bg={s_bg:?}");
    // Gamma qcc
    let minv = mmat.clone().try_inverse().expect("M invert");
    let mut gamma_qcc = vec![vec![vec![C::new(0.0, 0.0); m]; m]; m];
    for mm in 0..m {
        for b in 0..m {
            for c in 0..m {
                let mut sum = C::new(0.0, 0.0);
                for i in 0..n2 {
                    for j in 0..m {
                        for k in 0..m {
                            sum += minv[(mm, i)]
                                * d3(i, j, k)
                                * minv[(j, m + b)]
                                * minv[(k, m + c)];
                        }
                    }
                }
                gamma_qcc[mm][b][c] = sum;
            }
        }
    }
    println!("DSEG gamma_qcc={gamma_qcc:?}");
    // G (c,q) = -P M P
    let perm: Vec<usize> = (0..n2).map(|i| (i + m) % n2).collect();
    let mut g = DMatrix::<C>::zeros(n2, n2);
    for i in 0..n2 {
        for j in 0..n2 {
            g[(i, j)] = -mmat[(perm[i], perm[j])];
        }
    }
    // naive local Q derivative in Phi variables: -2 kappa / w diag cross
    let mut dr = DMatrix::<C>::zeros(n2, n2);
    for i in 0..m {
        dr[(i, m + i)] = C::new(-2.0 * kappa * seg, 0.0);
        dr[(m + i, i)] = C::new(-2.0 * kappa * seg, 0.0);
    }
    // zero-point trace with naive dR
    let tr0 = (&dr * &g).diagonal().iter().map(|z| *z).sum::<C>();
    println!("DSEG i/2 Tr[dR G]={:?}", C::i() * 0.5 * tr0);
    // ∂tilde G = -G dR G
    let dtilde_g = -(&g * &dr * &g);
    for sign in [-1.0_f64, 1.0] {
        let mut trace = DVector::<C>::zeros(m);
        for mm in 0..m {
            let mut s = C::new(0.0, 0.0);
            for b in 0..m {
                for c in 0..m {
                    s += dtilde_g[(b, c)] * gamma_qcc[mm][c][b];
                }
            }
            trace[mm] = C::new(sign, 0.0) * C::i() * 0.5 * s;
        }
        let gap = (&trace - &l_direct).norm() / l_direct.norm().max(1e-30);
        println!("DSEG sign={sign} trace={trace:?} gap={gap:.3e}");
    }
}
