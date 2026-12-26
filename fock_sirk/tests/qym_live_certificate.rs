//! Deterministic exact export of a real Weyl-gauge QYM matrix-bound cell.
//!
//! The cell is the non-abelian `g = 0.5` two-mode operator
//! `H = ½p₀² + ½p₁² + ½B²`, `B = (A₀ − A₁) + (g/2)A₀A₁`, on the occupation
//! basis `n₀ + n₁ ≤ 2` (6 states), split at `m = 3`.  The test writes the
//! compact wire record to `../target/qym_live_cert_g05n2.json` and asserts the
//! exact arithmetic seam `0 ≤ eps < mu ≤ dmin − rmax`.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use fock_sirk::qym_certificate::{
    emit_qym_matrix_bound_json, qym_dynamic_certificate, qym_dynamic_certificate_json,
    qym_matrix_bound_cell, qym_transition_certificate, weyl_expression, weyl_matrix,
    weyl_occupation_window,
};
use fock_sirk::sm_defect::DyadicRat;
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::yang_mills_momentum::YangMillsMomCont;
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn cell() -> fock_sirk::qym_certificate::QymMatrixBoundCell {
    qym_matrix_bound_cell(0.5, 2, 3).expect("real QYM cell closes the seam")
}

#[test]
fn qym_live_cell_is_hermitian_and_closes_the_exact_seam() {
    let mat = weyl_matrix(0.5, 2);
    assert_eq!(mat.nrows(), 6);
    assert_eq!(mat.ncols(), 6);
    let mut asym = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            asym = asym.max((mat[(i, j)] - mat[(j, i)].conj()).norm());
        }
    }
    assert!(asym < 1e-12, "cell matrix must be Hermitian, defect {asym}");
    let max_im = mat.iter().map(|z| z.im.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_im < 1e-12,
        "Weyl-gauge cell must be real, max im {max_im}"
    );

    let c = cell();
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
fn qym_live_cell_export_is_deterministic_and_printed() {
    let first = emit_qym_matrix_bound_json(&cell());
    let second = emit_qym_matrix_bound_json(&cell());
    assert_eq!(first, second, "exporter must be deterministic");
    assert_eq!(first.lines().count(), 1, "one compact wire line");
    let path = "../target/qym_live_cert_g05n2.json";
    std::fs::write(path, format!("{first}\n")).expect("write exported cell");
    eprintln!("QYM_LIVE_CERT_JSON: {first}");
}

#[test]
fn qym_live_dynamic_certificate_is_deterministic_and_closed() {
    let first = qym_dynamic_certificate_json(0.5, 2, 0.05, 4).expect("dynamic certificate");
    let second = qym_dynamic_certificate_json(0.5, 2, 0.05, 4).expect("dynamic certificate");
    assert_eq!(first, second, "dynamic exporter must be deterministic");
    assert_eq!(first["schema"], "qym-dynamic-dyadic-certificate/v1");
    assert_eq!(first["rows"], 6);
    assert_eq!(first["n_max"], 2);
    let bound = first["duhamel_bound"]["mantissa"].as_i64().unwrap() as f64
        * 2f64.powi(first["duhamel_bound"]["exp"].as_i64().unwrap() as i32);
    assert!(bound.is_finite() && bound > 0.0, "positive duhamel bound");
    let interval = first["return_probability_interval"].as_array().unwrap();
    assert_eq!(interval.len(), 2);
    assert!(interval[0].as_f64().unwrap() <= interval[1].as_f64().unwrap());
    let line = serde_json::to_string(&first).expect("serialize dynamic certificate");
    assert_eq!(line.lines().count(), 1, "one compact wire line");
    let path = "../target/qym_dynamic_live_cert_g05n2_t005.json";
    std::fs::write(path, format!("{line}\n")).expect("write dynamic certificate");
    eprintln!("QYM_DYNAMIC_CERT_JSON: {line}");
}

fn solve_dynamic_cell(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    time: f64,
    rank: usize,
) -> JointSirkResult {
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
    solve_joint_sirk(h, initial, &shifts, &options).expect("dynamic SIRK cell solves")
}

/// Dense finite-window reference evolution of the same operator.
struct WindowReference {
    index: BTreeMap<JointOuterBasis, usize>,
    matrix: DMatrix<C>,
}

impl WindowReference {
    fn build(h: &InnerExpr, window: &BTreeSet<JointOuterBasis>) -> Self {
        let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
        let index: BTreeMap<JointOuterBasis, usize> = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, label)| (label, i))
            .collect();
        let mut matrix = DMatrix::<C>::zeros(labels.len(), labels.len());
        for (j, basis) in labels.iter().enumerate() {
            let image = h
                .d_gamma(
                    &NestedVector::from([(basis.clone(), C::from(1.0))]),
                    ActionLimits::default(),
                )
                .expect("finite window action");
            for (target, amplitude) in image {
                if let Some(&i) = index.get(&target) {
                    matrix[(i, j)] += amplitude;
                }
            }
        }
        Self { index, matrix }
    }

    fn reference_return(&self, initial: &NestedVector, t: f64) -> f64 {
        assert_eq!(initial.len(), 1, "reference seed must be one basis label");
        let (label, amplitude) = initial.iter().next().unwrap();
        let j = self.index[label];
        let evolved = (self.matrix.clone() * C::new(0.0, -t)).exp();
        (evolved[(j, j)] * amplitude * amplitude.conj()).norm_sqr()
    }
}

fn sirk_return(result: &JointSirkResult, initial: &NestedVector, t: f64) -> f64 {
    let state = result
        .reconstruct(&result.time_evolve(t).expect("finite time"))
        .expect("reconstruction");
    joint_inner_product(initial, &state).norm_sqr()
}

fn dyadic_f64(field: &serde_json::Value) -> f64 {
    let mantissa = field["mantissa"].as_i64().expect("dyadic mantissa") as f64;
    let exp = field["exp"].as_i64().expect("dyadic exponent") as i32;
    mantissa * 2f64.powi(exp)
}

/// Assert the live SIRK return probability is enclosed by the Duhamel bound
/// and the exact dense-window return probability lies in the exported interval.
fn assert_certified_return(
    name: &str,
    payload: &serde_json::Value,
    result: &JointSirkResult,
    initial: &NestedVector,
    h: &InnerExpr,
    window: &BTreeSet<JointOuterBasis>,
    t: f64,
) -> f64 {
    let reference = WindowReference::build(h, window);
    let p_exact = reference.reference_return(initial, t);
    let p_sirk = sirk_return(result, initial, t);
    let duhamel = dyadic_f64(&payload["duhamel_bound"]);
    let gap = (p_sirk - p_exact).abs();
    let interval = payload["return_probability_interval"]
        .as_array()
        .expect("return interval");
    let lo = interval[0].as_f64().unwrap();
    let hi = interval[1].as_f64().unwrap();
    eprintln!(
        "QYM_DYNAMIC_{name}: p_sirk={p_sirk:.12} p_exact={p_exact:.12} \
         gap={gap:.3e} duhamel={duhamel:.3e} interval=[{lo:.6e},{hi:.6e}]"
    );
    assert!(
        gap <= duhamel,
        "{name}: |p_sirk - p_exact| = {gap:e} exceeds duhamel_bound {duhamel:e}"
    );
    assert!(
        lo <= p_exact && p_exact <= hi,
        "{name}: exact return {p_exact:e} outside [{lo:e},{hi:e}]"
    );
    p_exact
}

fn packet_label(x: u32, y: u32, z: u32) -> JointOuterBasis {
    let inner = JointInnerBasis::new([(0, x), (1, y), (2, z)], []).unwrap();
    JointOuterBasis::bosonic([(inner, 1)]).unwrap()
}

fn packet_parity_window(cutoff: u32) -> BTreeSet<JointOuterBasis> {
    let mut result = BTreeSet::new();
    for x in 0..=cutoff {
        for y in 0..=cutoff - x {
            for z in 0..=cutoff - x - y {
                let px = x % 2;
                if y % 2 == px && z % 2 == px {
                    result.insert(packet_label(x, y, z));
                }
            }
        }
    }
    result
}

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
                .unwrap();
        let coeff = &fixture["packet_action"];
        Packet {
            entry: fixture["entry_decimal"].as_str().unwrap().parse().unwrap(),
            profile_metric: serde_json::from_value(coeff["profile_metric"].clone()).unwrap(),
            curl_norm_squared: serde_json::from_value(coeff["curl_norm_squared"].clone()).unwrap(),
            wall_12_13: serde_json::from_value(coeff["wall_12_13"].clone()).unwrap(),
        }
    }

    fn hamiltonian(&self, g: f64) -> InnerExpr {
        let q: [InnerExpr; 3] = std::array::from_fn(|mode| InnerExpr::coordinate(mode as u32));
        let p: [InnerExpr; 3] = std::array::from_fn(|mode| InnerExpr::momentum(mode as u32));
        let mut terms = Vec::new();
        for mode in 0..3 {
            terms.push(
                InnerExpr::Product(vec![p[mode].clone(), p[mode].clone()])
                    .scaled(C::from(0.5 / self.profile_metric[mode])),
            );
            terms.push(
                InnerExpr::Product(vec![q[mode].clone(), q[mode].clone()])
                    .scaled(C::from(0.5 * self.curl_norm_squared[mode])),
            );
        }
        let triple = vec![q[0].clone(), q[1].clone(), q[2].clone()];
        terms.push(InnerExpr::Product(triple).scaled(C::from(g * self.entry)));
        for (index, wall) in self.wall_12_13.iter().enumerate() {
            let other = index + 1;
            let words = [
                q[0].clone(),
                q[0].clone(),
                q[other].clone(),
                q[other].clone(),
            ];
            terms.push(InnerExpr::Product(words.to_vec()).scaled(C::from(0.5 * g * g * wall)));
        }
        InnerExpr::Sum(terms)
    }
}

#[test]
fn qym_dynamic_weyl_certificate_is_exact_and_transcribable() {
    let t = 0.05;
    let h = weyl_expression(0.5);
    let window = weyl_occupation_window(4);
    let one_particle =
        JointOuterBasis::bosonic([(JointInnerBasis::new([(0u32, 1u32)], []).unwrap(), 1)]).unwrap();
    let initial = NestedVector::from([(one_particle, C::from(1.0))]);
    let result = solve_dynamic_cell(&h, &initial, &window, t, 4);
    let cert = qym_dynamic_certificate(&result, &initial, t).expect("Weyl dynamic certificate");
    let payload = &cert.payload;
    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    assert_eq!(
        payload["target_module"],
        "BookProof.Qym.ChapterYangMillsDynamicLiveCert"
    );
    assert_eq!(
        payload["target_lean_file"],
        "ChapterYangMillsDynamicLiveCert.lean"
    );
    assert_eq!(payload["crt_system"], "crtSystem_47");
    let rows = payload["basis_V"].as_array().unwrap().len();
    assert!(
        rows >= window.len(),
        "basis spans at least the declared window"
    );
    assert_eq!(payload["action_HV"].as_array().unwrap().len(), rows);
    assert_eq!(
        payload["basis_V"][0].as_array().unwrap().len(),
        result.rank()
    );
    let duh = payload["duhamel_bound"]["mantissa"].as_i64().unwrap();
    assert!(duh >= 0);
    let margin = payload["neumann_shift_margin"]["mantissa"]
        .as_i64()
        .unwrap();
    assert!(margin > 0);
    assert!(payload["return_probability_interval"][0].as_f64().unwrap() >= 0.0);

    // Lean literals must reconstruct the exact dyadic payload values.
    let spec = [
        ("amplitude_re", &payload["amplitude"]["re"]),
        ("amplitude_im", &payload["amplitude"]["im"]),
        ("duhamel_bound", &payload["duhamel_bound"]),
        ("neumann_shift_margin", &payload["neumann_shift_margin"]),
    ];
    assert_eq!(cert.lean_literals.len(), spec.len());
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

    let p_exact = assert_certified_return("WEYL", payload, &result, &initial, &h, &window, t);
    let text = serde_json::to_string_pretty(payload).unwrap();
    let path = "../target/qym_dynamic_live_cert_weyl.json";
    std::fs::write(path, format!("{text}\n")).expect("write Weyl dynamic certificate");
    let roundtrip: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(&roundtrip, payload, "payload must round-trip exactly");
    eprintln!(
        "QYM_DYNAMIC_WEYL: rank={} labels={} duhamel={duh} p_exact={p_exact:.12}",
        result.rank(),
        window.len()
    );
}

#[test]
fn qym_dynamic_packet_certificate_is_exact_and_transcribable() {
    let t = 0.05;
    let packet = Packet::reference();
    let h = packet.hamiltonian(1.0);
    let window = packet_parity_window(6);
    let vacuum = packet_label(0, 0, 0);
    let initial = NestedVector::from([(vacuum, C::from(1.0))]);
    let result = solve_dynamic_cell(&h, &initial, &window, t, 4);
    let cert = qym_dynamic_certificate(&result, &initial, t).expect("packet dynamic certificate");
    let payload = &cert.payload;
    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    assert_eq!(
        payload["target_lean_file"],
        "ChapterYangMillsDynamicLiveCert.lean"
    );
    let rows = payload["basis_V"].as_array().unwrap().len();
    assert!(
        rows >= window.len(),
        "basis spans at least the declared window"
    );
    assert_eq!(payload["action_HV"].as_array().unwrap().len(), rows);
    assert_eq!(
        payload["basis_V"][0].as_array().unwrap().len(),
        result.rank()
    );
    let interval = payload["return_probability_interval"].as_array().unwrap();
    let lo = interval[0].as_f64().unwrap();
    let hi = interval[1].as_f64().unwrap();
    assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
    for (name, literal) in &cert.lean_literals {
        assert!(
            !literal.contains("NaN") && !literal.contains("inf"),
            "{name}: {literal}"
        );
        assert!(literal.contains(": \u{211a}"));
    }
    let p_exact = assert_certified_return("PACKET", payload, &result, &initial, &h, &window, t);
    let text = serde_json::to_string_pretty(payload).unwrap();
    let path = "../target/qym_dynamic_live_cert_packet.json";
    std::fs::write(path, format!("{text}\n")).expect("write packet dynamic certificate");
    eprintln!(
        "QYM_DYNAMIC_PACKET: rank={} labels={} prob=[{lo:.6e},{hi:.6e}] p_exact={p_exact:.12}",
        result.rank(),
        window.len()
    );
}

#[test]
fn qym_dynamic_yang_mills_certificate_is_exact_and_transcribable() {
    let t = 0.05;
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let window = YangMillsMomCont::window_labels(2);
    assert_eq!(window.len(), 52, "continuous even-total parity window");
    let vacuum = model.one_particle_basis(&[0; 12]);
    let initial = NestedVector::from([(vacuum, C::from(1.0))]);
    let result = solve_dynamic_cell(&h, &initial, &window, t, 6);
    let cert = qym_dynamic_certificate(&result, &initial, t)
        .expect("YangMillsMomCont dynamic certificate");
    let repeat = qym_dynamic_certificate(&result, &initial, t)
        .expect("repeat YangMillsMomCont dynamic certificate");
    assert_eq!(
        cert.payload, repeat.payload,
        "exporter must be deterministic"
    );
    let payload = &cert.payload;
    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    assert_eq!(
        payload["target_module"],
        "BookProof.Qym.ChapterYangMillsDynamicLiveCert"
    );
    assert_eq!(
        payload["target_lean_file"],
        "ChapterYangMillsDynamicLiveCert.lean"
    );
    assert_eq!(payload["crt_system"], "crtSystem_47");
    let rows = payload["basis_V"].as_array().unwrap().len();
    assert!(
        rows >= result.rank(),
        "basis covers the compiled Krylov rank"
    );
    assert_eq!(payload["action_HV"].as_array().unwrap().len(), rows);
    assert_eq!(
        payload["basis_V"][0].as_array().unwrap().len(),
        result.rank()
    );
    for (name, literal) in &cert.lean_literals {
        assert!(
            !literal.contains("NaN") && !literal.contains("inf"),
            "{name}: {literal}"
        );
        assert!(literal.contains(": \u{211a}"));
    }
    let p_exact = assert_certified_return("YANG_MILLS", payload, &result, &initial, &h, &window, t);
    let text = serde_json::to_string_pretty(payload).unwrap();
    let path = "../target/qym_dynamic_live_cert_yang_mills.json";
    std::fs::write(path, format!("{text}\n")).expect("write YangMills dynamic certificate");
    let roundtrip: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(&roundtrip, payload, "payload must round-trip exactly");
    eprintln!(
        "QYM_DYNAMIC_YANG_MILLS: rank={} labels={} p_exact={p_exact:.12}",
        result.rank(),
        window.len()
    );
}

#[test]
fn qym_transition_yang_mills_off_diagonal_is_exact_and_transcribable() {
    let t = 0.05;
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let window = YangMillsMomCont::window_labels(2);
    assert_eq!(window.len(), 52);
    let vac_occ = [0u32; 12];
    let initial = NestedVector::from([(
        model.one_particle_basis(&vac_occ),
        C::from(1.0),
    )]);
    let mut kpair = vac_occ;
    kpair[0] = 2;
    let mut apair = vac_occ;
    apair[3] = 2;
    let channels = [
        ("0->k0^2", NestedVector::from([(model.one_particle_basis(&kpair), C::from(1.0))])),
        ("0->A00^2", NestedVector::from([(model.one_particle_basis(&apair), C::from(1.0))])),
    ];
    let res_i = solve_dynamic_cell(&h, &initial, &window, t, 6);
    let reference = WindowReference::build(&h, &window);
    let evolved = (reference.matrix.clone() * C::new(0.0, -t)).exp();
    let i_idx = reference.index[initial.keys().next().unwrap()];
    let state_i = res_i
        .reconstruct(&res_i.time_evolve(t).expect("time_evolve"))
        .expect("reconstruct");
    for (name, final_ket) in &channels {
        let res_f = solve_dynamic_cell(&h, final_ket, &window, t, 6);
        let payload = qym_transition_certificate(&res_i, &initial, &res_f, final_ket, t)
            .expect("transition certificate");
        let repeat = qym_transition_certificate(&res_i, &initial, &res_f, final_ket, t)
            .expect("repeat transition certificate");
        assert_eq!(payload, repeat, "transition exporter must be deterministic");
        assert_eq!(payload["schema"], "qym-transition-dyadic-certificate/v1");
        assert_eq!(
            payload["target_module"],
            "BookProof.Qym.ChapterYangMillsDynamicLiveCert"
        );
        assert_eq!(payload["crt_system"], "crtSystem_47");
        for path in ["initial", "final"] {
            let block = &payload[path];
            let rows = block["basis_V"].as_array().unwrap().len();
            assert!(rows >= res_i.rank(), "{path} block spans the Krylov rank");
            assert_eq!(block["action_HV"].as_array().unwrap().len(), rows);
            assert_eq!(block["basis_V"][0].as_array().unwrap().len(), block["rank"].as_u64().unwrap() as usize);
            assert_eq!(block["seed_c"].as_array().unwrap().len(), block["rank"].as_u64().unwrap() as usize);
        }
        for forbidden in ["hw_dom", "hr_eq", "hrem"] {
            assert!(
                payload.get(forbidden).is_none(),
                "zero-hypothesis payload must not carry {forbidden}"
            );
        }
        let bound_hi = dyadic_f64(&payload["initial_interval"]["amplitude_bound"]["hi"]);
        let f_idx = reference.index[final_ket.keys().next().unwrap()];
        let exact = evolved[(f_idx, i_idx)];
        let sirk_amp = joint_inner_product(final_ket, &state_i);
        let gap = (exact - sirk_amp).norm();
        eprintln!(
            "QYM_TRANSITION_{name}: |A_exact|={:.4e} gap={gap:.3e} hi={bound_hi:.3e}",
            exact.norm()
        );
        assert!(bound_hi.is_finite() && bound_hi >= 0.0);
        assert!(
            gap <= bound_hi + 1e-13,
            "{name}: gap {gap:e} exceeds exported transition bound {bound_hi:e}"
        );
        let text = serde_json::to_string_pretty(&payload).unwrap();
        std::fs::write(
            "../target/qym_dynamic_transition_cert_yang_mills.json",
            format!("{text}\n"),
        )
        .expect("write YangMills transition certificate");
        let roundtrip: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(&roundtrip, &payload, "payload must round-trip exactly");
    }
}
