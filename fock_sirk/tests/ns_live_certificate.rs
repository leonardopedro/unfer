//! Live `ShiftInvert` SIRK certificate for the Lagrangian Navier–Stokes
//! one-parcel penalty cell (`NSN-2` / `NS-S1`).
//!
//! The cell is `ν = 0.5`, `f = (0.25, -0.125, 0.125)`, `κ = 4`, occupation
//! cutoff `n_max = 2`, time `t = 0.015625`.  The test checks Hermiticity,
//! solves with `JointKrylovMethod::ShiftInvert`, writes the exact dyadic JSON
//! payload to `../target/ns_live_cert.json`, and prints the compact one-line
//! record consumed by `BookProof/Ns/ChapterNsLiveCert.lean`.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, joint_inner_product,
    solve_joint_sirk,
};
use fock_sirk::ns_certificate::{
    emit_ns_compact_line, ns_dynamic_certificate, ns_occupation_window,
    ns_window_matrix, penalty_family_expression, vacuum_seed,
};
use nested_fock_algebra::exact_inner::{JointOuterBasis, NestedVector};
use num_complex::Complex64 as C;

const NU: f64 = 0.5;
const FORCE: [f64; 3] = [0.25, -0.125, 0.125];
const KAPPA: f64 = 4.0;
const N_MAX: u32 = 2;
const TIME: f64 = 0.015625;
const RANK: usize = 6;

fn solve_cell() -> (fock_sirk::joint_sirk::JointSirkResult, NestedVector, Vec<JointOuterBasis>) {
    let h = penalty_family_expression(NU, FORCE, KAPPA);
    let window = ns_occupation_window(N_MAX);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let initial = vacuum_seed();
    let options = JointSirkOptions {
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 100,
        },
        basis_window: Some(window),
        ..JointSirkOptions::default()
    };
    let shifts =
        hashimoto_unitary_shifts(TIME, 60.0 * TIME, 5.0 * TIME, RANK).expect("valid shifts");
    let result = solve_joint_sirk(&h, &initial, &shifts, &options)
        .expect("NS Shift-Invert cell solves");
    (result, initial, labels)
}

#[test]
fn ns_shift_invert_live_cell_is_hermitian_and_certified() {
    let h = penalty_family_expression(NU, FORCE, KAPPA);
    let window = ns_occupation_window(N_MAX);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let matrix = ns_window_matrix(&h, &labels);
    assert_eq!(matrix.nrows(), labels.len());
    assert_eq!(matrix.ncols(), labels.len());
    let mut asym = 0.0_f64;
    for i in 0..labels.len() {
        for j in 0..labels.len() {
            asym = asym.max((matrix[(i, j)] - matrix[(j, i)].conj()).norm());
        }
    }
    assert!(asym < 1e-10, "NS one-parcel matrix must be Hermitian: {asym:e}");

    let (result, initial, labels) = solve_cell();
    let cert = ns_dynamic_certificate(
        &result, &initial, NU, FORCE, KAPPA, N_MAX, TIME,
    )
    .expect("NS live certificate");
    let payload = &cert.payload;
    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    assert_eq!(payload["target_module"], "BookProof.Ns.ChapterNsLiveCert");
    assert_eq!(payload["target_lean_file"], "ChapterNsLiveCert.lean");
    assert_eq!(payload["model"], "ns-one-parcel-penalty");
    assert!(payload["basis_V"].as_array().unwrap().len() >= labels.len());
    assert_eq!(payload["action_HV"].as_array().unwrap().len(),
        payload["basis_V"].as_array().unwrap().len());
    let margin = payload["neumann_shift_margin"]["mantissa"].as_i64().unwrap();
    assert!(margin > 0, "Neumann shift margin must be positive");
    let orth = payload["orthogonality_defect"]["mantissa"].as_i64().unwrap();
    assert!(orth >= 0, "orthogonality defect must bound zero from above");
    let duh = payload["duhamel_bound"]["mantissa"].as_i64().unwrap();
    assert!(duh >= 0, "Duhamel bound must be nonnegative");

    let reference = matrix.clone() * C::new(0.0, -TIME);
    let evolved = reference.exp();
    let vacuum_inner = nested_fock_algebra::exact_inner::JointInnerBasis::vacuum();
    let vacuum_label =
        JointOuterBasis::bosonic([(vacuum_inner, 1)]).expect("vacuum label");
    let j = labels
        .iter()
        .position(|label| *label == vacuum_label)
        .expect("vacuum in window");
    let p_exact = evolved[(j, j)].norm_sqr();
    let sirk_state = result
        .reconstruct(&result.time_evolve(TIME).expect("finite time"))
        .expect("reconstruction");
    let p_sirk = joint_inner_product(&initial, &sirk_state).norm_sqr();
    assert!(
        (p_sirk - p_exact).abs() <= payload["duhamel_bound"]["mantissa"]
            .as_f64()
            .unwrap()
            * 2f64.powi(payload["duhamel_bound"]["exp"].as_i64().unwrap() as i32),
        "SIRK return probability is outside the live Duhamel bound"
    );
    let interval = payload["return_probability_interval"].as_array().unwrap();
    let lo = interval[0].as_f64().unwrap();
    let hi = interval[1].as_f64().unwrap();
    assert!(lo <= p_exact && p_exact <= hi);

    let repeat = ns_dynamic_certificate(
        &result, &initial, NU, FORCE, KAPPA, N_MAX, TIME,
    )
    .expect("repeat certificate");
    assert_eq!(cert.payload, repeat.payload, "exporter must be deterministic");
    assert_eq!(cert.compact_line, repeat.compact_line);
    assert_eq!(
        cert.compact_line,
        include_str!("fixtures/ns_live_cert_line.json"),
        "committed live fixture must match the exporter"
    );

    let text = serde_json::to_string_pretty(payload).unwrap();
    std::fs::write("../target/ns_live_cert.json", format!("{text}\n"))
        .expect("write NS live certificate");
    eprintln!("NS_LIVE_CERT_LINE: {}", emit_ns_compact_line(&cert));
    eprintln!(
        "NS_LIVE_CERT_VALUES: rank={} rows={} margin={} orth={} duh={} \
         p_sirk={p_sirk:.12} p_exact={p_exact:.12}",
        result.rank(),
        labels.len(),
        margin,
        orth,
        duh,
    );
}
