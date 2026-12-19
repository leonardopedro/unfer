//! Deterministic exact export of a real Weyl-gauge QYM matrix-bound cell.
//!
//! The cell is the non-abelian `g = 0.5` two-mode operator
//! `H = ½p₀² + ½p₁² + ½B²`, `B = (A₀ − A₁) + (g/2)A₀A₁`, on the occupation
//! basis `n₀ + n₁ ≤ 2` (6 states), split at `m = 3`.  The test writes the
//! compact wire record to `../target/qym_live_cert_g05n2.json` and asserts the
//! exact arithmetic seam `0 ≤ eps < mu ≤ dmin − rmax`.

use fock_sirk::qym_certificate::{emit_qym_matrix_bound_json, qym_dynamic_certificate_json, qym_matrix_bound_cell, weyl_matrix};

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
    let first = qym_dynamic_certificate_json(0.5, 2, 0.05, 4)
        .expect("dynamic certificate");
    let second = qym_dynamic_certificate_json(0.5, 2, 0.05, 4)
        .expect("dynamic certificate");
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
