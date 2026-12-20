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
use nested_fock_algebra::phi4_momentum::ScalarMomCont;
use num_complex::Complex64 as C;
use std::collections::BTreeSet;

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
