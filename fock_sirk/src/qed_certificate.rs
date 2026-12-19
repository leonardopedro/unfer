//! Exact dyadic export of the finite abelian (free Maxwell) QED cell.
//!
//! The abelian `f_abc = 0` specialization of the Weyl-gauge cell in
//! [`crate::qym_certificate`] is the free Maxwell quadratic operator
//!
//! ```text
//!   H = ½ p₀² + ½ p₁² + ½ B²,   B = A₀ − A₁,
//! ```
//!
//! on the two-mode occupation basis `n₀ + n₁ ≤ n_max`, split at `split`
//! states.  Its `g = 0` matrix is the concrete free-QED quadratic observable;
//! the four seam bounds are computed from that matrix, rounded outward to a
//! dyadic grid, and printed as exact decimal expansions.  No `f64` value is
//! trusted by the Lean reader: the kernel checks the parsed decimals directly.
//!
//! The record is an abelian quadratic cell, not a photon mass gap and not an
//! interacting charged-matter QED model.

use crate::joint_sirk::JointSirkResult;
use crate::qym_certificate::{
    QymDynamicCertificate, QymMatrixBoundCell, dyadic_decimal, qym_dynamic_certificate,
    qym_matrix_bound_cell,
};
use crate::sm_defect::DyadicRat;
use nested_fock_algebra::exact_inner::NestedVector;
use serde_json::json;

/// The abelian cell fixes the coupling to `g = 0`.
pub const QED_ABELIAN_COUPLING_BITS: u64 = 0;

/// Compute the abelian (`g = 0`) quadratic cell `(n_max, split)`.
pub fn qed_abelian_cell(n_max: u32, split: usize) -> Option<QymMatrixBoundCell> {
    let cell = qym_matrix_bound_cell(0.0, n_max, split)?;
    if cell.g_bits == QED_ABELIAN_COUPLING_BITS {
        Some(cell)
    } else {
        None
    }
}

/// Exact free-photon energy interval for the first three momenta
/// `p_k = (k+1)/2`: the massless dispersion `ω_k = |p_k|` has exact dyadic
/// values `1/2, 1, 3/2`, with interval `[1/2, 3/2]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QedPhotonEnergyInterval {
    pub modes: u32,
    pub omega: [DyadicRat; 3],
    pub low: DyadicRat,
    pub high: DyadicRat,
}

/// Construct the exact free-photon energy interval record.
pub fn free_photon_energy_interval() -> QedPhotonEnergyInterval {
    let at = |k: i64| DyadicRat {
        mantissa: k,
        exp: -1,
    };
    let omega = [at(1), at(2), at(3)];
    QedPhotonEnergyInterval {
        modes: 3,
        omega,
        low: omega[0],
        high: omega[2],
    }
}

/// Emit the compact single-line wire record of the free-photon energy
/// interval.  All arithmetic fields are exact decimal literals.
pub fn emit_qed_photon_energy_json(r: &QedPhotonEnergyInterval) -> String {
    format!(
        "{{\"kind\":\"qed_photon_energy_interval\",\"schema\":\"qed-photon-energy/v1\",\
\"modes\":{},\"omega0\":{},\"omega1\":{},\"omega2\":{},\"low\":{},\"high\":{}}}",
        r.modes,
        dyadic_decimal(r.omega[0]),
        dyadic_decimal(r.omega[1]),
        dyadic_decimal(r.omega[2]),
        dyadic_decimal(r.low),
        dyadic_decimal(r.high),
    )
}

/// Dynamical live certificate for a solved QED finite cell.
///
/// This reuses the exact `phi4-dyadic-crt-certificate/v1` field layout and
/// `DyadicRat::to_lean_rat` scalar literals, and targets
/// `ChapterQedDynamicLiveCert.lean` with `crtSystem_47` and the Lean
/// `phi4_taylor_duhamel_return_bound` theorem.
pub fn qed_dynamic_certificate(
    result: &JointSirkResult,
    initial: &NestedVector,
    time: f64,
) -> Result<QymDynamicCertificate, String> {
    let mut cert = qym_dynamic_certificate(result, initial, time)?;
    cert.payload["target_module"] = json!("BookProof.Qed.ChapterQedDynamicLiveCert");
    cert.payload["target_lean_file"] = json!("ChapterQedDynamicLiveCert.lean");
    cert.payload["crt_system"] = json!("crtSystem_47");
    Ok(cert)
}

/// Emit the compact single-line wire record consumed by the Lean QED live
/// certificate.  Every arithmetic field is an exact decimal literal.
pub fn emit_qed_abelian_cell_json(cell: &QymMatrixBoundCell) -> String {
    format!(
        "{{\"kind\":\"qed_abelian_cell\",\"schema\":\"qed-abelian-cell/v1\",\
\"g_bits\":{},\"n_max\":{},\"rows\":{},\"cols\":{},\"m\":{},\"mu\":{},\"eps\":{},\
\"dmin\":{},\"rmax\":{}}}",
        cell.g_bits,
        cell.n_max,
        cell.rows,
        cell.cols,
        cell.split,
        dyadic_decimal(cell.mu),
        dyadic_decimal(cell.eps),
        dyadic_decimal(cell.dmin),
        dyadic_decimal(cell.rmax),
    )
}
