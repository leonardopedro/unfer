//! Real-time center-of-mass in-in LPA flow example for the scalar fibre.
//!
//! The flow uses the 3D Litim regulator and a constant initial-state
//! occupation `n_in`.  It integrates `(m_kappa^2, lambda_kappa)` from
//! `kappa_uv = 5` down to `kappa_ir = 0.05` with classical RK4 in `ln kappa`.

use nested_fock_algebra::phi4_inin_frg::{
    InInLpaState, integrate_inin_lpa_flow, integrate_inin_lpa_flow_profile,
    keldysh_propagator_litim, one_loop_coupling_shift_litim, one_loop_mass_shift_litim,
    one_loop_mass_shift_litim_profile,
};

fn main() {
    let lambdas = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0];
    let kappa_uv = 5.0_f64;
    let kappa_ir = 0.05_f64;
    let steps = 400_usize;

    println!(
        "{{\"schema\":\"phi4-inin-frg-lpa/v1\",\"regulator\":\"litim\",\"kappa_uv\":{kappa_uv:.2},\"kappa_ir\":{kappa_ir:.2},\"steps\":{steps}}}"
    );
    for &lam in &lambdas {
        for (label, mass_squared_uv) in [
            ("symmetric", 1.25_f64),
            ("broken", 2.0 * lam),
        ] {
            let initial = InInLpaState {
                mass_squared: mass_squared_uv,
                lam,
            };
            let final_state = integrate_inin_lpa_flow(initial, 0.0, kappa_uv, kappa_ir, steps);
            let mass_shift_one_loop =
                one_loop_mass_shift_litim(lam, mass_squared_uv, kappa_uv, kappa_ir, 0.0, steps);
            let coupling_shift_one_loop = one_loop_coupling_shift_litim(
                lam,
                mass_squared_uv,
                kappa_uv,
                kappa_ir,
                0.0,
                steps,
            );
            println!(
                "{{\"lambda_uv\":{lam:.6},\"state\":\"{label}\",\"m2_uv\":{mass_squared_uv:.8},\
\"m2_ir\":{:.12},\"lambda_ir\":{:.12},\"one_loop_mass_shift\":{mass_shift_one_loop:.12},\
\"one_loop_coupling_shift\":{coupling_shift_one_loop:.12}}}",
                final_state.mass_squared, final_state.lam
            );
        }
    }

    // Mode-dependent non-equilibrium G^K flow: Gaussian occupation profile.
    let amplitude = 0.5_f64;
    let width = 0.8_f64;
    let gaussian = |q: f64| amplitude * (-(q * q) / (2.0 * width * width)).exp();
    let mass_squared = 1.25_f64;
    println!(
        "{{\"schema\":\"phi4-inin-frg-lpa-profile/v1\",\"regulator\":\"litim\",\"occupation\":\"gaussian\",\"amplitude\":{amplitude:.2},\"width\":{width:.2},\"kappa_uv\":{kappa_uv:.2},\"kappa_ir\":{kappa_ir:.2},\"steps\":{steps}}}"
    );
    for &lam in &lambdas {
        let initial = InInLpaState {
            mass_squared,
            lam,
        };
        let final_state =
            integrate_inin_lpa_flow_profile(initial, kappa_uv, kappa_ir, steps, &gaussian);
        let mass_shift_one_loop = one_loop_mass_shift_litim_profile(
            lam,
            mass_squared,
            kappa_uv,
            kappa_ir,
            steps,
            &gaussian,
        );
        let gk = keldysh_propagator_litim(&gaussian, 0.4, kappa_ir, final_state.mass_squared);
        println!(
            "{{\"lambda_uv\":{lam:.6},\"m2_ir\":{:.12},\"lambda_ir\":{:.12},\"one_loop_mass_shift\":{mass_shift_one_loop:.12},\"gk_q04_im\":{:.12}}}",
            final_state.mass_squared, final_state.lam, gk.im
        );
    }
}
