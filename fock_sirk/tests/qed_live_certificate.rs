//! Deterministic exact export of the abelian (free Maxwell) QED quadratic cell.
//!
//! The cell is the `g = 0` two-mode operator
//! `H = ½p₀² + ½p₁² + ½(A₀ − A₁)²` on the occupation basis `n₀ + n₁ ≤ 2`
//! (6 states), split at `m = 3`.  The test writes the compact wire record to
//! `../target/qed_live_cert_g0n2.json` and asserts the exact arithmetic seam
//! `0 ≤ eps < mu ≤ dmin − rmax` and `g_bits = 0`.

use fock_sirk::qed_certificate::{
    QED_ABELIAN_COUPLING_BITS, emit_qed_abelian_cell_json, emit_qed_photon_energy_json,
    free_photon_energy_interval, qed_abelian_cell,
};
use fock_sirk::qym_certificate::weyl_matrix;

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
