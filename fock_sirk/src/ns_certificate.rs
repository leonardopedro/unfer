//! Exact dyadic export of a live Shift-Invert SIRK cell for Lagrangian
//! Navier–Stokes (`NSN-2` / `NS-S1`).
//!
//! The cell is the canonical one-parcel Lagrangian operator
//!
//! ```text
//!   h = ½ Σ_m P_m² + ν Σ_m Q_m² + Σ_m f_m P_m
//! ```
//!
//! with the optional volume-preservation penalty
//! `V_κ = κ (det F − 1)²`, `det F = Π_m (1 + Q_m)`.  The outer basis is a
//! finite one-parcel window built from the inner occupation labels, and the
//! Krylov basis comes from the real Shift-Invert solver
//! (`JointKrylovMethod::ShiftInvert`), not the legacy forward products.
//!
//! The exporter writes the exact `(V, HV, G, c)` blocks as dyadic rationals
//! together with `neumann_shift_margin`, the upper-rounded
//! `orthogonality_defect`, the signed amplitude interval terms (which use the
//! `.T` bilinear pairing of `sm_defect::amplitude_interval_terms`), and a
//! compact one-line record whose decimal fields are exact dyadic expansions.
//! The Lean module `BookProof.Ns.ChapterNsLiveCert` parses that line and checks
//! its arithmetic seam; every analytic enclosure linking the finite cell to
//! the continuum operator remains a named hypothesis there.

use crate::joint_sirk::{JointSirkResult, joint_inner_product};
use crate::sm_defect::{
    DyadicRat, amplitude_interval_terms, f64_to_dyadic, phi4_dyadic_certificate_json,
};
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
pub use nested_fock_algebra::ns_lagrangian::{
    one_parcel_expression, penalty_family_expression, volume_expression,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Fractional bits of the outward-rounded compact-record grid.
pub const NS_CELL_GRID_BITS: u32 = 20;

/// A finite Lagrangian Navier–Stokes SIRK cell and its live dyadic record.
#[derive(Clone, Debug)]
pub struct NsDynamicCertificate {
    /// Complete dyadic JSON payload (`basis_V`, `action_HV`, `generator_G`, `seed_c`, ...).
    pub payload: Value,
    /// Compact one-line exact-decimal record consumed by `ChapterNsLiveCert.lean`.
    pub compact_line: String,
    /// Lean 4 `ℚ` literals for the scalar certificate fields.
    pub lean_literals: Vec<(&'static str, String)>,
}

/// The one-parcel occupation window of three bosonic modes with total
/// occupation at most `n_max`.
pub fn ns_occupation_window(n_max: u32) -> BTreeSet<JointOuterBasis> {
    let mut labels = BTreeSet::new();
    for n0 in 0..=n_max {
        for n1 in 0..=n_max - n0 {
            for n2 in 0..=n_max - n0 - n1 {
                let inner = JointInnerBasis::new([(0u32, n0), (1u32, n1), (2u32, n2)], [])
                    .expect("valid NS occupation label");
                labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
            }
        }
    }
    labels
}

/// The vacuum one-parcel seed used by the live cell.
pub fn vacuum_seed() -> NestedVector {
    let inner = JointInnerBasis::vacuum();
    let outer = JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic vacuum label");
    NestedVector::from([(outer, Complex64::from(1.0))])
}

/// Exact dense matrix of `h` on the one-parcel occupation window, in the
/// canonical label order.  Used by the Rust test to check Hermiticity and the
/// dense reference evolution.
pub fn ns_window_matrix(
    h: &InnerExpr,
    window: &[JointOuterBasis],
) -> DMatrix<Complex64> {
    let limits = ActionLimits::default();
    let n = window.len();
    let mut out = DMatrix::<Complex64>::zeros(n, n);
    for (j, src) in window.iter().enumerate() {
        let image = h
            .d_gamma(
                &NestedVector::from([(src.clone(), Complex64::new(1.0, 0.0))]),
                limits,
            )
            .expect("finite NS cell action");
        for (i, tgt) in window.iter().enumerate() {
            out[(i, j)] = image.get(tgt).copied().unwrap_or_default();
        }
    }
    out
}

fn lower_grid(x: f64) -> DyadicRat {
    let scale = (1u64 << NS_CELL_GRID_BITS) as f64;
    let margin = 2.0_f64.powi(-((NS_CELL_GRID_BITS + 1) as i32));
    let scaled = ((x - margin) * scale).floor() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(NS_CELL_GRID_BITS as i16),
    }
}

fn upper_grid(x: f64) -> DyadicRat {
    let scale = (1u64 << NS_CELL_GRID_BITS) as f64;
    let margin = 2.0_f64.powi(-((NS_CELL_GRID_BITS + 1) as i32));
    let scaled = ((x + margin) * scale).ceil() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(NS_CELL_GRID_BITS as i16),
    }
}

/// Exact decimal expansion of a dyadic `m * 2^exp`.
pub fn dyadic_decimal(d: DyadicRat) -> String {
    if d.mantissa == 0 {
        return "0".to_string();
    }
    if d.exp >= 0 {
        let pow = 1i128
            .checked_shl(d.exp as u32)
            .expect("dyadic exponent fits");
        return format!("{}", d.mantissa as i128 * pow);
    }
    let k = (-d.exp) as u32;
    let pow5 = 5i128.checked_pow(k).expect("decimal scale fits");
    let num = d.mantissa as i128 * pow5;
    let pow10 = 10i128.checked_pow(k).expect("decimal scale fits");
    let sign = if num < 0 { "-" } else { "" };
    let abs = num.abs();
    let int = abs / pow10;
    let frac = abs % pow10;
    format!("{sign}{int}.{frac:0width$}", width = k as usize)
}

struct PathExport {
    v: DMatrix<Complex64>,
    hv: DMatrix<Complex64>,
    c: DVector<Complex64>,
    rows: usize,
}

fn path_export(result: &JointSirkResult, seed: &NestedVector) -> Result<PathExport, String> {
    let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
    for vector in result
        .orthonormal_basis
        .iter()
        .chain(result.orthonormal_images.iter())
    {
        for label in vector.keys() {
            label_set.insert(label.clone());
        }
    }
    if label_set.is_empty() {
        return Err("empty Krylov basis".into());
    }
    let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
    let rank = result.orthonormal_basis.len();
    if rank == 0 || result.orthonormal_images.len() != rank {
        return Err("invalid Krylov rank".into());
    }
    let mut v = DMatrix::<Complex64>::zeros(labels.len(), rank);
    let mut hv = DMatrix::<Complex64>::zeros(labels.len(), rank);
    for (col, (basis, image)) in result
        .orthonormal_basis
        .iter()
        .zip(result.orthonormal_images.iter())
        .enumerate()
    {
        for (row, label) in labels.iter().enumerate() {
            if let Some(&value) = basis.get(label) {
                v[(row, col)] = value;
            }
            if let Some(&value) = image.get(label) {
                hv[(row, col)] = value;
            }
        }
    }
    let c = DVector::<Complex64>::from_iterator(
        rank,
        result
            .orthonormal_basis
            .iter()
            .map(|basis| joint_inner_product(basis, seed)),
    );
    Ok(PathExport {
        v,
        hv,
        c,
        rows: labels.len(),
    })
}

/// Build the exact dyadic live certificate for a solved NS cell.
///
/// `nu` is the viscosity, `kappa` the weak-compressibility penalty, `n_max`
/// the inner occupation cutoff, and `time` the finite evolution time.  The
/// function rejects a negative or non-finite time and a non-positive Neumann
/// margin; the remaining analytic enclosures stay named hypotheses in Lean.
pub fn ns_dynamic_certificate(
    result: &JointSirkResult,
    initial: &NestedVector,
    nu: f64,
    force: [f64; 3],
    kappa: f64,
    n_max: u32,
    time: f64,
) -> Result<NsDynamicCertificate, String> {
    if !time.is_finite() || time < 0.0 {
        return Err("time must be finite and nonnegative".into());
    }
    if !result.neumann_shift_margin.is_finite() || result.neumann_shift_margin <= 0.0 {
        return Err("non-positive Neumann shift margin".into());
    }
    let export = path_export(result, initial)?;
    let coefficients = result.time_evolve(time).map_err(|e| e.to_string())?;
    let state = result
        .reconstruct(&coefficients)
        .map_err(|e| e.to_string())?;
    let amplitude = joint_inner_product(initial, &state);
    let live = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        time,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    let duhamel = live.amplitude_bound.hi;
    let margin = upper_grid(result.neumann_shift_margin.max(1e-16));
    let orth = upper_grid(live.orthogonality_defect.hi.max(0.0));
    let duhamel_export = upper_grid(duhamel.max(0.0));
    let mut payload = phi4_dyadic_certificate_json(
        &export.v,
        &export.hv,
        &result.function_generator,
        &export.c,
        result.neumann_shift_margin,
        amplitude.re,
        amplitude.im,
        duhamel,
    )
    .map_err(|e| e.to_string())?;
    payload["target_module"] = json!("BookProof.Ns.ChapterNsLiveCert");
    payload["target_lean_file"] = json!("ChapterNsLiveCert.lean");
    payload["model"] = json!("ns-one-parcel-penalty");
    payload["nu"] = json!(nu);
    payload["force"] = json!(force);
    payload["kappa"] = json!(kappa);
    payload["n_max"] = json!(n_max);
    payload["rank"] = json!(result.rank());
    payload["rows"] = json!(export.rows);
    payload["orthogonality_defect"] = orth.to_json();
    payload["amplitude_terms"] = live.to_json();

    let prob = payload["return_probability_interval"]
        .as_array()
        .ok_or_else(|| "missing return probability interval".to_string())?
        .to_vec();
    let prob_lo_f = prob
        .first()
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "missing probability lower bound".to_string())?;
    let prob_hi_f = prob
        .get(1)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "missing probability upper bound".to_string())?;
    let prob_lo = lower_grid(prob_lo_f);
    let prob_hi = upper_grid(prob_hi_f);
    let nu_d = f64_to_dyadic(nu).ok_or_else(|| "non-finite nu".to_string())?;
    let kappa_d = f64_to_dyadic(kappa).ok_or_else(|| "non-finite kappa".to_string())?;
    let time_d = f64_to_dyadic(time).ok_or_else(|| "non-finite time".to_string())?;

    let compact_line = format!(
        concat!(
            "{{\"kind\":\"ns_shift_invert_dyadic_cell\",",
            "\"schema\":\"ns-shift-invert-dyadic-cell/v1\",",
            "\"nu\":{},\"kappa\":{},\"n_max\":{},\"time\":{},",
            "\"rows\":{},\"rank\":{},",
            "\"neumann_shift_margin\":{},",
            "\"orthogonality_defect\":{},",
            "\"duhamel_bound\":{},",
            "\"prob_lo\":{},\"prob_hi\":{}}}\n"
        ),
        dyadic_decimal(nu_d),
        dyadic_decimal(kappa_d),
        n_max,
        dyadic_decimal(time_d),
        export.rows,
        result.rank(),
        dyadic_decimal(margin),
        dyadic_decimal(orth),
        dyadic_decimal(duhamel_export),
        dyadic_decimal(prob_lo),
        dyadic_decimal(prob_hi),
    );

    let lean_rat = |x: f64| -> Result<String, String> {
        f64_to_dyadic(x)
            .map(DyadicRat::to_lean_rat)
            .ok_or_else(|| format!("non-finite certificate scalar {x}"))
    };
    let lean_literals = vec![
        ("amplitude_re", lean_rat(amplitude.re)?),
        ("amplitude_im", lean_rat(amplitude.im)?),
        ("duhamel_bound", lean_rat(duhamel)?),
        ("neumann_shift_margin", lean_rat(result.neumann_shift_margin)?),
        ("orthogonality_defect", lean_rat(live.orthogonality_defect.hi)?),
    ];
    Ok(NsDynamicCertificate {
        payload,
        compact_line,
        lean_literals,
    })
}

/// Emit only the compact one-line exact-decimal record (used by tests and
/// fixture regeneration).
pub fn emit_ns_compact_line(cert: &NsDynamicCertificate) -> String {
    cert.compact_line.clone()
}

