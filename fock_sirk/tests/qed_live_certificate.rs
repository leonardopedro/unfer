//! Deterministic exact export of the abelian (free Maxwell) QED quadratic cell.
//!
//! The cell is the `g = 0` two-mode operator
//! `H = ½p₀² + ½p₁² + ½(A₀ − A₁)²` on the occupation basis `n₀ + n₁ ≤ 2`
//! (6 states), split at `m = 3`.  The test writes the compact wire record to
//! `../target/qed_live_cert_g0n2.json` and asserts the exact arithmetic seam
//! `0 ≤ eps < mu ≤ dmin − rmax` and `g_bits = 0`.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, solve_joint_sirk,
};
use fock_sirk::qed_certificate::{
    QED_ABELIAN_COUPLING_BITS, emit_qed_abelian_cell_json, emit_qed_photon_energy_json,
    free_photon_energy_interval, qed_abelian_cell, qed_dynamic_certificate,
};
use fock_sirk::qym_certificate::weyl_matrix;
use fock_sirk::sm_defect::DyadicRat;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{ActionLimits, InnerExpr, JointOuterBasis, NestedVector};
use nested_fock_algebra::qed_momentum::QedMomCont;
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn cell() -> fock_sirk::qym_certificate::QymMatrixBoundCell {
    qed_abelian_cell(2, 3).expect("abelian QED cell closes the exact seam")
}

#[test]
fn qed_live_cell_is_abelian_and_closes_the_exact_seam() {
    let mat = weyl_matrix(0.0, 2);
    assert_eq!(mat.nrows(), 6);
    assert_eq!(mat.ncols(), 6);
    let mut asym = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            asym = asym.max((mat[(i, j)] - mat[(j, i)].conj()).norm());
        }
    }
    assert!(asym < 1e-12, "cell matrix must be Hermitian, defect {asym}");

    let c = cell();
    assert_eq!(c.g_bits, QED_ABELIAN_COUPLING_BITS);
    assert_eq!((c.rows, c.cols, c.split), (6, 6, 3));
    let q = |d: fock_sirk::sm_defect::DyadicRat| d.mantissa as i128;
    assert_eq!(c.mu.exp, -20);
    assert_eq!(c.eps.exp, -20);
    assert_eq!(c.dmin.exp, -20);
    assert_eq!(c.rmax.exp, -20);
    assert!(0 <= q(c.eps), "eps must be nonnegative");
    assert!(q(c.eps) < q(c.mu), "eps < mu");
    assert!(q(c.mu) <= q(c.dmin) - q(c.rmax), "mu <= dmin - rmax");
}

#[test]
fn qed_free_photon_energy_interval_is_exact_and_deterministic() {
    let r = free_photon_energy_interval();
    assert_eq!(r.modes, 3);
    assert_eq!(r.omega[0].exp, -1);
    assert_eq!(r.omega[1].exp, -1);
    assert_eq!(r.omega[2].exp, -1);
    assert_eq!(
        (
            r.omega[0].mantissa,
            r.omega[1].mantissa,
            r.omega[2].mantissa
        ),
        (1, 2, 3)
    );
    assert_eq!(r.low, r.omega[0]);
    assert_eq!(r.high, r.omega[2]);
    let first = emit_qed_photon_energy_json(&r);
    let second = emit_qed_photon_energy_json(&r);
    assert_eq!(first, second, "exporter must be deterministic");
    assert_eq!(first.lines().count(), 1, "one compact wire line");
    let path = "../target/qed_photon_energy_v1.json";
    std::fs::write(path, format!("{first}\n")).expect("write exported energy record");
    eprintln!("QED_PHOTON_ENERGY_JSON: {first}");
}

#[test]
fn qed_live_cell_export_is_deterministic_and_printed() {
    let first = emit_qed_abelian_cell_json(&cell());
    let second = emit_qed_abelian_cell_json(&cell());
    assert_eq!(first, second, "exporter must be deterministic");
    assert_eq!(first.lines().count(), 1, "one compact wire line");
    let path = "../target/qed_live_cert_g0n2.json";
    std::fs::write(path, format!("{first}\n")).expect("write exported cell");
    eprintln!("QED_LIVE_CERT_JSON: {first}");
}

fn solve_dynamic_cell(
    h: &nested_fock_algebra::exact_inner::InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    time: f64,
    rank: usize,
) -> fock_sirk::joint_sirk::JointSirkResult {
    let options = JointSirkOptions {
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 100,
        },
        basis_window: Some(window.clone()),
        ..JointSirkOptions::default()
    };
    let shifts = hashimoto_unitary_shifts(time, 60.0 * time, 5.0 * time, rank)
        .expect("valid Hashimoto shifts");
    solve_joint_sirk(h, initial, &shifts, &options).expect("dynamic QED SIRK cell solves")
}

/// Exact dense window return probability `|<initial|exp(-i t P H P)|initial>|²`.
fn dense_window_return(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    t: f64,
) -> f64 {
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, label)| (label, i))
        .collect();
    let n = labels.len();
    let mut matrix = DMatrix::<C>::zeros(n, n);
    for (j, label) in labels.iter().enumerate() {
        let seed = NestedVector::from([(label.clone(), C::new(1.0, 0.0))]);
        let image = h.d_gamma(&seed, ActionLimits::default()).expect("finite QED action");
        for (target, amplitude) in image {
            if let Some(&i) = index.get(&target) {
                matrix[(i, j)] += amplitude;
            }
        }
    }
    let evolved = (matrix * C::new(0.0, -t)).exp();
    let mut column = nalgebra::DVector::<C>::zeros(n);
    for (label, amplitude) in initial {
        column[index[label]] += *amplitude;
    }
    let state = evolved * column;
    let mut overlap = C::new(0.0, 0.0);
    for (label, amplitude) in initial {
        overlap += amplitude.conj() * state[index[label]];
    }
    overlap.norm_sqr()
}

fn dyadic_f64(field: &serde_json::Value) -> f64 {
    let mantissa = field["mantissa"].as_i64().expect("dyadic mantissa") as f64;
    let exp: i32 = field["exp"].as_i64().expect("dyadic exponent") as i32;
    mantissa * 2f64.powi(exp)
}

fn check_dynamic_payload(
    cert: &fock_sirk::qym_certificate::QymDynamicCertificate,
    window: &BTreeSet<JointOuterBasis>,
    rank: usize,
    p_exact: f64,
) {
    let payload = &cert.payload;
    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    assert_eq!(
        payload["target_module"],
        "BookProof.Qed.ChapterQedDynamicLiveCert"
    );
    assert_eq!(
        payload["target_lean_file"],
        "ChapterQedDynamicLiveCert.lean"
    );
    assert_eq!(payload["crt_system"], "crtSystem_47");
    let rows = payload["basis_V"].as_array().unwrap().len();
    assert!(rows >= window.len(), "basis spans at least the window");
    assert_eq!(payload["action_HV"].as_array().unwrap().len(), rows);
    assert_eq!(payload["basis_V"][0].as_array().unwrap().len(), rank);
    assert_eq!(payload["seed_c"].as_array().unwrap().len(), rank);
    assert_eq!(payload["generator_G"].as_array().unwrap().len(), rank);
    let margin = payload["neumann_shift_margin"]["mantissa"]
        .as_i64()
        .unwrap();
    assert!(margin > 0);
    let interval = payload["return_probability_interval"].as_array().unwrap();
    let lo = interval[0].as_f64().unwrap();
    let hi = interval[1].as_f64().unwrap();
    assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
    let amp_re = dyadic_f64(&payload["amplitude"]["re"]);
    let amp_im = dyadic_f64(&payload["amplitude"]["im"]);
    let p_sirk = amp_re * amp_re + amp_im * amp_im;
    let duhamel = dyadic_f64(&payload["duhamel_bound"]);
    assert!(duhamel.is_finite() && duhamel >= 0.0);
    // The certified amplitude bound dominates the measured probability gap,
    // and the exact window probability lies inside the exported interval.
    let probability_charge = 2.0 * duhamel + duhamel * duhamel;
    assert!(
        (p_sirk - p_exact).abs() <= probability_charge + 1e-12,
        "p_sirk={p_sirk:.15e}, p_exact={p_exact:.15e}, |gap|={:.3e} > charge {probability_charge:.3e}",
        (p_sirk - p_exact).abs()
    );
    assert!(
        (p_sirk - p_exact).abs() <= duhamel + 1e-12,
        "DN9 literal bound: p_sirk={p_sirk:.15e}, p_exact={p_exact:.15e}, |gap|={:.3e} > duhamel_bound {duhamel:.3e}",
        (p_sirk - p_exact).abs()
    );
    assert!(
        lo - 1e-12 <= p_exact && p_exact <= hi + 1e-12,
        "exact window return {p_exact:.15e} outside exported interval [{lo:.15e}, {hi:.15e}]"
    );
    assert_eq!(cert.lean_literals.len(), 4);
    let spec = [
        ("amplitude_re", &payload["amplitude"]["re"]),
        ("amplitude_im", &payload["amplitude"]["im"]),
        ("duhamel_bound", &payload["duhamel_bound"]),
        ("neumann_shift_margin", &payload["neumann_shift_margin"]),
    ];
    for ((name, literal), (expected_name, field)) in cert.lean_literals.iter().zip(spec.iter()) {
        assert_eq!(name, expected_name);
        assert!(
            literal.contains(": \u{211a}"),
            "Lean literal must be typed as ℚ: {literal}"
        );
        let mantissa = field["mantissa"].as_i64().unwrap();
        let exp: i16 = field["exp"].as_i64().unwrap().try_into().unwrap();
        let dyadic = DyadicRat { mantissa, exp };
        assert_eq!(literal, &dyadic.to_lean_rat());
    }
    let text = serde_json::to_string_pretty(payload).unwrap();
    let roundtrip: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(&roundtrip, payload, "payload must round-trip exactly");
}

#[test]
fn qed_dynamic_fibre_certificate_is_exact_and_transcribable() {
    let t = 0.05;
    let model = QedMomCont::unit();
    let h = model.hamiltonian();
    let window = QedMomCont::window_labels(8);
    assert_eq!(window.len(), 294);
    let vacuum = model.one_particle_basis(&[0, 0, 0, 0, 0, 0]);
    let initial = NestedVector::from([(vacuum, C::new(1.0, 0.0))]);
    let result = solve_dynamic_cell(&h, &initial, &window, t, 4);
    let p_exact = dense_window_return(&h, &initial, &window, t);
    let cert = qed_dynamic_certificate(&result, &initial, t).expect("QED fibre certificate");
    check_dynamic_payload(&cert, &window, result.rank(), p_exact);
    let text = serde_json::to_string_pretty(&cert.payload).unwrap();
    let path = "../target/qed_dynamic_live_cert_fibre.json";
    std::fs::write(path, format!("{text}\n")).expect("write QED fibre certificate");
    eprintln!(
        "QED_DYNAMIC_FIBRE: rank={} labels={} prob={:?}",
        result.rank(),
        window.len(),
        cert.payload["return_probability_interval"]
    );
}

#[test]
fn qed_dynamic_static_charge_certificate_is_exact_and_transcribable() {
    let t = 0.05;
    let model = QedMomCont::unit();
    let h = model.static_charge_hamiltonian([1.0, 0.0, 0.0], 0.302_822_120_88);
    let window = QedMomCont::window_labels_with_axial_source(8, 0);
    assert_eq!(window.len(), 441);
    let vacuum = model.one_particle_basis(&[0, 0, 0, 0, 0, 0]);
    let initial = NestedVector::from([(vacuum, C::new(1.0, 0.0))]);
    let result = solve_dynamic_cell(&h, &initial, &window, t, 4);
    let p_exact = dense_window_return(&h, &initial, &window, t);
    let cert = qed_dynamic_certificate(&result, &initial, t).expect("static-charge certificate");
    check_dynamic_payload(&cert, &window, result.rank(), p_exact);
    let text = serde_json::to_string_pretty(&cert.payload).unwrap();
    let path = "../target/qed_dynamic_live_cert_static_charge.json";
    std::fs::write(path, format!("{text}\n")).expect("write static-charge certificate");
    eprintln!(
        "QED_DYNAMIC_STATIC: rank={} labels={} prob={:?}",
        result.rank(),
        window.len(),
        cert.payload["return_probability_interval"]
    );
}
