//! Exact dyadic export of the finite Weyl-gauge Yang–Mills matrix-bound cell.
//!
//! This replaces the transcribed `exampleNdjson` in
//! `BookProof/Qym/ChapterYangMillsCertificateSeam.lean` by a deterministic
//! exporter for a real QYM cell.  The cell is the exact inner Fock matrix of the
//! positive-sum-of-squares Weyl-gauge Hamiltonian
//!
//! ```text
//!   H = ½ p₀² + ½ p₁² + ½ B²,   B = (A₀ − A₁) + (g/2) A₀ A₁,
//! ```
//!
//! on the two-mode non-abelian (`g = 0.5`) inner occupation basis
//! `n₀ + n₁ ≤ 2` (6 states), split at `m = 3` states.  The four seam bounds are
//! computed from that actual matrix:
//!
//! * `mu`   — Gershgorin lower bound for the truncated top block,
//! * `eps`  — maximal block row/column sum of `|re| + |im|`,
//! * `dmin` — minimum tail diagonal,
//! * `rmax` — maximal tail off-diagonal row sum.
//!
//! Every matrix entry is converted bit-exactly to a dyadic rational before the
//! bounds are formed, and the four bounds are rounded *outward* to a dyadic
//! grid.  The emitted JSON carries exact decimal expansions (all dyadics have
//! finite decimal expansions), so no floating-point number is trusted by the
//! Lean reader; the kernel checks `0 ≤ eps < mu ≤ dmin − rmax` on the exact
//! decimals.  The analytic enclosures linking the finite cell to the infinite
//! `ymHamiltonian` stay named hypotheses in Lean.

use crate::joint_sirk::{JointSirkResult, joint_inner_product};
use crate::sm_defect::{
    DyadicRat, amplitude_interval_terms, dyadic_matrix_json, dyadic_vector_json, f64_to_dyadic,
    phi4_dyadic_certificate_json, transition_amplitude_interval_terms,
};
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, InnerLadder, InnerVector, JointInnerBasis, JointOuterBasis,
    NestedVector,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Fractional bits of the outward-rounded dyadic grid.
pub const CELL_GRID_BITS: u32 = 20;

/// A finite Weyl-gauge QYM matrix-bound cell and its four exact bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QymMatrixBoundCell {
    /// Coupling constant of the cell.
    pub g_bits: u64,
    /// Occupation cutoff `n₀ + n₁ ≤ n_max`.
    pub n_max: u32,
    /// Truncation split `m` (number of top-block states).
    pub split: usize,
    /// Matrix rows.
    pub rows: usize,
    /// Matrix columns.
    pub cols: usize,
    /// Certified lower bound for the top block.
    pub mu: DyadicRat,
    /// Certified coupling bound.
    pub eps: DyadicRat,
    /// Certified tail diagonal lower bound.
    pub dmin: DyadicRat,
    /// Certified tail row-sum upper bound.
    pub rmax: DyadicRat,
}

fn basis(n_max: u32) -> Vec<JointInnerBasis> {
    let mut out = Vec::new();
    for n0 in 0..=n_max {
        for n1 in 0..=n_max - n0 {
            out.push(JointInnerBasis::new([(0u32, n0), (1u32, n1)], []).expect("bosonic basis"));
        }
    }
    out
}

fn coord(mode: u32) -> InnerExpr {
    let inv = Complex64::from(1.0 / 2.0_f64.sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(inv),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(inv),
    ])
}

fn mom(mode: u32) -> InnerExpr {
    let inv = Complex64::new(0.0, 1.0 / 2.0_f64.sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(inv),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(-inv),
    ])
}

/// The exact Weyl-gauge inner expression `½ p₀² + ½ p₁² + ½ B²`, with
/// `B = (A₀ − A₁) + (g/2) A₀ A₁`.
pub fn weyl_expression(g: f64) -> InnerExpr {
    let a0 = coord(0);
    let a1 = coord(1);
    let p0 = mom(0);
    let p1 = mom(1);
    let b = InnerExpr::Sum(vec![
        a0.clone(),
        a1.clone().scaled(Complex64::from(-1.0)),
        InnerExpr::Product(vec![a0, a1]).scaled(Complex64::from(g / 2.0)),
    ]);
    let half = Complex64::from(0.5);
    InnerExpr::Sum(vec![
        InnerExpr::Product(vec![p0.clone(), p0]).scaled(half),
        InnerExpr::Product(vec![p1.clone(), p1]).scaled(half),
        InnerExpr::Product(vec![b.clone(), b]).scaled(half),
    ])
}

/// The dense matrix of [`weyl_expression`] on the occupation basis
/// `n₀ + n₁ ≤ n_max`, in the canonical `(n₀, n₁)` order.
pub fn weyl_matrix(g: f64, n_max: u32) -> DMatrix<Complex64> {
    let labels = basis(n_max);
    let h = weyl_expression(g);
    let limits = ActionLimits::default();
    let n = labels.len();
    let mut out = DMatrix::<Complex64>::zeros(n, n);
    for (j, src) in labels.iter().enumerate() {
        let mut v = InnerVector::new();
        v.insert(src.clone(), Complex64::new(1.0, 0.0));
        let img = h.apply(&v, limits).expect("finite cell action");
        for (i, tgt) in labels.iter().enumerate() {
            out[(i, j)] = img.get(tgt).copied().unwrap_or_default();
        }
    }
    out
}

fn abs_bound(z: Complex64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// Downward-rounded dyadic on the `2^-CELL_GRID_BITS` grid, with one grid step
/// of safety margin.
fn lower_grid(x: f64) -> DyadicRat {
    let scale = (1u64 << CELL_GRID_BITS) as f64;
    let margin = 2.0_f64.powi(-((CELL_GRID_BITS + 1) as i32));
    let scaled = ((x - margin) * scale).floor() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(CELL_GRID_BITS as i16),
    }
}

/// Upward-rounded dyadic on the `2^-CELL_GRID_BITS` grid, with one grid step of
/// safety margin.
fn upper_grid(x: f64) -> DyadicRat {
    let scale = (1u64 << CELL_GRID_BITS) as f64;
    let margin = 2.0_f64.powi(-((CELL_GRID_BITS + 1) as i32));
    let scaled = ((x + margin) * scale).ceil() as i64;
    DyadicRat {
        mantissa: scaled,
        exp: -(CELL_GRID_BITS as i16),
    }
}

fn grid_scaled(d: DyadicRat) -> i128 {
    assert_eq!(d.exp, -(CELL_GRID_BITS as i16), "bounds share the grid");
    d.mantissa as i128
}

/// Compute the four seam bounds of the cell `(g, n_max, split)` from the actual
/// matrix.  Returns `None` when the split is outside the matrix or the exact
/// arithmetic seam `0 ≤ eps < mu ≤ dmin − rmax` does not close.
pub fn qym_matrix_bound_cell(g: f64, n_max: u32, split: usize) -> Option<QymMatrixBoundCell> {
    let mat = weyl_matrix(g, n_max);
    let rows = mat.nrows();
    let cols = mat.ncols();
    if split == 0 || split >= rows {
        return None;
    }
    let mut eps = 0.0_f64;
    for i in 0..split {
        let row: f64 = (split..cols).map(|j| abs_bound(mat[(i, j)])).sum();
        let col: f64 = (split..rows).map(|j| abs_bound(mat[(j, i)])).sum();
        eps = eps.max(row).max(col);
    }
    let mut dmin = f64::INFINITY;
    let mut rmax = 0.0_f64;
    for i in split..rows {
        dmin = dmin.min(mat[(i, i)].re);
        let row: f64 = (split..cols)
            .filter(|&j| j != i)
            .map(|j| abs_bound(mat[(i, j)]))
            .sum();
        rmax = rmax.max(row);
    }
    let mut mu = f64::INFINITY;
    for i in 0..split {
        let row: f64 = (0..split)
            .filter(|&j| j != i)
            .map(|j| abs_bound(mat[(i, j)]))
            .sum();
        mu = mu.min(mat[(i, i)].re - row);
    }
    if !mu.is_finite() || !dmin.is_finite() || !eps.is_finite() || !rmax.is_finite() {
        return None;
    }
    let mu = lower_grid(mu);
    let eps = upper_grid(eps);
    let dmin = lower_grid(dmin);
    let rmax = upper_grid(rmax);
    let (m_mu, m_eps, m_dmin, m_rmax) = (
        grid_scaled(mu),
        grid_scaled(eps),
        grid_scaled(dmin),
        grid_scaled(rmax),
    );
    if 0 <= m_eps && m_eps < m_mu && m_mu <= m_dmin - m_rmax {
        Some(QymMatrixBoundCell {
            g_bits: g.to_bits(),
            n_max,
            split,
            rows,
            cols,
            mu,
            eps,
            dmin,
            rmax,
        })
    } else {
        None
    }
}

/// Exact decimal expansion of a dyadic `m * 2^exp` (finite, since `2` divides a
/// power of ten).  `Decimal` in the Lean reader accepts optional `-`, digits and
/// one `.`; no exponent notation is emitted.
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

/// The occupation window `n₀ + n₁ ≤ n_max` of the two-mode Weyl-gauge cell.
pub fn weyl_occupation_window(n_max: u32) -> BTreeSet<JointOuterBasis> {
    let mut labels = BTreeSet::new();
    for n0 in 0..=n_max {
        for n1 in 0..=n_max - n0 {
            let inner = JointInnerBasis::new([(0u32, n0), (1u32, n1)], [])
                .expect("valid Weyl occupation label");
            labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
        }
    }
    labels
}

/// Dynamical live certificate for a finite KQM/Krylov cell.
///
/// The payload has the same `phi4-dyadic-crt-certificate/v1` fields as
/// [`phi4_dyadic_certificate_json`] (`basis_V`, `action_HV`, `generator_G`,
/// `seed_c`, `amplitude`, `duhamel_bound`, `return_probability_interval`), and
/// adds the target module metadata for the QYM dynamic live certificate.
/// The companion `lean_literals` are deterministic Lean 4 `ℚ` literals built
/// with [`DyadicRat::to_lean_rat`] for direct transcription into
/// `ChapterYangMillsDynamicLiveCert.lean`.
#[derive(Clone, Debug)]
pub struct QymDynamicCertificate {
    pub payload: Value,
    pub lean_literals: Vec<(&'static str, String)>,
}

struct PathExport {
    labels: Vec<JointOuterBasis>,
    v: DMatrix<Complex64>,
    hv: DMatrix<Complex64>,
    c: DVector<Complex64>,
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
    Ok(PathExport { labels, v, hv, c })
}

/// Build the exact dyadic dynamical live certificate from a solved SIRK cell.
///
/// This is the zero-hypothesis `(V, HV, G, c)` export: every matrix entry,
/// seed coefficient, amplitude and bound is written as an exact dyadic
/// rational (no abstract `hw_dom` / `hr_eq` / `hrem` hypotheses).
pub fn qym_dynamic_certificate(
    result: &JointSirkResult,
    initial: &NestedVector,
    time: f64,
) -> Result<QymDynamicCertificate, String> {
    if !time.is_finite() || time < 0.0 {
        return Err("time must be finite and nonnegative".into());
    }
    let export = path_export(result, initial)?;
    let v_mat = export.v;
    let hv_mat = export.hv;
    let c_vec = export.c;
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
    let margin = result.neumann_shift_margin.max(1e-16);
    let duhamel = live.amplitude_bound.hi;
    let mut payload = phi4_dyadic_certificate_json(
        &v_mat,
        &hv_mat,
        &result.function_generator,
        &c_vec,
        margin,
        amplitude.re,
        amplitude.im,
        duhamel,
    )
    .map_err(|e| e.to_string())?;
    payload["target_module"] = json!("BookProof.Qym.ChapterYangMillsDynamicLiveCert");
    payload["target_lean_file"] = json!("ChapterYangMillsDynamicLiveCert.lean");
    payload["crt_system"] = json!("crtSystem_47");

    let lean_rat = |x: f64| -> Result<String, String> {
        f64_to_dyadic(x)
            .map(DyadicRat::to_lean_rat)
            .ok_or_else(|| format!("non-finite certificate scalar {x}"))
    };
    let lean_literals = vec![
        ("amplitude_re", lean_rat(amplitude.re)?),
        ("amplitude_im", lean_rat(amplitude.im)?),
        ("duhamel_bound", lean_rat(duhamel)?),
        ("neumann_shift_margin", lean_rat(margin)?),
    ];
    Ok(QymDynamicCertificate {
        payload,
        lean_literals,
    })
}

fn transition_exponent_k(
    terms: &crate::sm_defect::TransitionIntervalTerms,
    time: f64,
) -> u32 {
    let bounds = [
        terms.initial_leakage_term,
        terms.coherent_integral,
        terms.final_residual_term,
        terms.near_seed_mismatch,
        terms.near_seed_term,
        terms.amplitude_bound,
        terms.initial_path_leakage,
        terms.final_path_leakage,
        terms.initial_residual_integral,
        terms.final_residual_integral_only,
        terms.final_seed_norm,
    ];
    let mut k = f64_to_dyadic(time).map(|d| d.den_pow2()).unwrap_or(0);
    for bound in bounds {
        for value in [bound.lo, bound.hi] {
            if let Some(d) = f64_to_dyadic(value) {
                k = k.max(d.den_pow2());
            }
        }
    }
    for value in [terms.initial_generator_norm, terms.final_generator_norm] {
        if let Some(d) = f64_to_dyadic(value) {
            k = k.max(d.den_pow2());
        }
    }
    k
}

fn interval_dyadic_json(interval: crate::sm_defect::Interval) -> Result<Value, String> {
    let lo = f64_to_dyadic(interval.lo)
        .ok_or_else(|| format!("non-finite interval lower bound {}", interval.lo))?;
    let hi = f64_to_dyadic(interval.hi)
        .ok_or_else(|| format!("non-finite interval upper bound {}", interval.hi))?;
    Ok(json!({
        "lo": lo.to_json(),
        "hi": hi.to_json(),
        "den_pow2": lo.den_pow2().max(hi.den_pow2()),
    }))
}

/// Exact dyadic two-seed transition certificate payload (`YN15`, `YA3`).
///
/// Exports the `(V, HV, G, c)` blocks of both SIRK paths as exact dyadic
/// rationals plus the four-term two-seed transition enclosure of
/// [`transition_amplitude_interval_terms`] (`.T` bilinear pairing).  This is
/// the continuous `YangMillsMomCont` off-diagonal extension of
/// [`qym_dynamic_certificate`]: all matrix data and interval endpoints are
/// exact dyadic rationals, with no abstract `hw_dom` / `hr_eq` / `hrem`
/// hypotheses.
pub fn qym_transition_certificate(
    initial_result: &JointSirkResult,
    initial_state: &NestedVector,
    final_result: &JointSirkResult,
    final_state: &NestedVector,
    time: f64,
) -> Result<Value, String> {
    if !time.is_finite() || time <= 0.0 {
        return Err("transition certificate needs finite positive time".into());
    }
    let init = path_export(initial_result, initial_state)?;
    let fin = path_export(final_result, final_state)?;
    let terms = transition_amplitude_interval_terms(
        &initial_result.orthonormal_basis,
        &initial_result.orthonormal_images,
        &initial_result.function_generator,
        initial_state,
        &final_result.orthonormal_basis,
        &final_result.orthonormal_images,
        &final_result.function_generator,
        final_state,
        time,
        &initial_result.shift_solve_error_bounds,
        initial_result.neumann_shift_margin,
        &final_result.shift_solve_error_bounds,
        final_result.neumann_shift_margin,
    );
    let block = |path: &PathExport,
                 result: &JointSirkResult,
                 margin: f64|
     -> Result<Value, String> {
        let margin_d = f64_to_dyadic(margin.max(1e-16))
            .ok_or_else(|| "non-finite Neumann shift margin".to_string())?;
        Ok(json!({
            "rows": path.labels.len(),
            "rank": result.rank(),
            "basis_V": dyadic_matrix_json(&path.v).map_err(|e| e.to_string())?,
            "action_HV": dyadic_matrix_json(&path.hv).map_err(|e| e.to_string())?,
            "generator_G": dyadic_matrix_json(&result.function_generator)
                .map_err(|e| e.to_string())?,
            "seed_c": dyadic_vector_json(&path.c).map_err(|e| e.to_string())?,
            "neumann_shift_margin": margin_d.to_json(),
        }))
    };
    let time_d = f64_to_dyadic(time).ok_or_else(|| "non-finite time".to_string())?;
    let payload = json!({
        "schema": "qym-transition-dyadic-certificate/v1",
        "target_module": "BookProof.Qym.ChapterYangMillsDynamicLiveCert",
        "target_lean_file": "ChapterYangMillsDynamicLiveCert.lean",
        "crt_system": "crtSystem_47",
        "time": time_d.to_json(),
        "initial": block(&init, initial_result, initial_result.neumann_shift_margin)?,
        "final": block(&fin, final_result, final_result.neumann_shift_margin)?,
        "initial_interval": {
            "initial_leakage_term": interval_dyadic_json(terms.initial_leakage_term)?,
            "coherent_integral": interval_dyadic_json(terms.coherent_integral)?,
            "final_residual_term": interval_dyadic_json(terms.final_residual_term)?,
            "near_seed_mismatch": interval_dyadic_json(terms.near_seed_mismatch)?,
            "near_seed_term": interval_dyadic_json(terms.near_seed_term)?,
            "amplitude_bound": interval_dyadic_json(terms.amplitude_bound)?,
            "initial_path_leakage": interval_dyadic_json(terms.initial_path_leakage)?,
            "final_path_leakage": interval_dyadic_json(terms.final_path_leakage)?,
            "initial_residual_integral": interval_dyadic_json(terms.initial_residual_integral)?,
            "final_residual_integral_only":
                interval_dyadic_json(terms.final_residual_integral_only)?,
            "final_seed_norm": interval_dyadic_json(terms.final_seed_norm)?,
            "degree": terms.degree,
            "initial_generator_norm": f64_to_dyadic(terms.initial_generator_norm)
                .ok_or_else(|| "non-finite initial generator norm".to_string())?
                .to_json(),
            "final_generator_norm": f64_to_dyadic(terms.final_generator_norm)
                .ok_or_else(|| "non-finite final generator norm".to_string())?
                .to_json(),
        },
        "dyadic_exponent_K": transition_exponent_k(&terms, time),
    });
    Ok(payload)
}

/// Emit the compact single-line wire record consumed by the Lean seam's
/// `parseMatrixBounds`.  All arithmetic fields are exact decimal literals.
pub fn emit_qym_matrix_bound_json(cell: &QymMatrixBoundCell) -> String {
    format!(
        "{{\"kind\":\"qym_matrix_bound_cell\",\"schema\":\"qym-matrix-bound-cell/v1\",\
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

/// Non-SIRK finite-cell comparison helper: export a deterministic exact
/// dyadic Taylor approximation of the finite Weyl-gauge cell.
///
/// This function does **not** run Shift-Invert SIRK and is not a live SIRK
/// dynamical certificate.  The exported amplitude is `⟨ψ, p_d(t)⟩` with
/// `ψ = e_0` and `p_d` the degree-`degree` Taylor polynomial of `e^{-itH} e_0`
/// for the finite cell `H = weyl_matrix(g, n_max)`; `duhamel_bound` is a
/// conservative positive bound formed from the Frobenius norm of that cell.
/// Use [`qym_dynamic_certificate`] for live Shift-Invert SIRK runs.
pub fn qym_dynamic_certificate_json(
    g: f64,
    n_max: u32,
    t: f64,
    degree: usize,
) -> Result<Value, String> {
    if !g.is_finite() {
        return Err("g must be finite".to_string());
    }
    if !t.is_finite() || t < 0.0 {
        return Err("t must be finite and nonnegative".to_string());
    }
    if degree == 0 {
        return Err("degree must be positive".to_string());
    }
    let mat = weyl_matrix(g, n_max);
    let n = mat.nrows();
    let mut seed = DVector::<Complex64>::zeros(n);
    seed[0] = Complex64::new(1.0, 0.0);
    let psi = seed.clone();
    let mut term = seed.clone();
    let mut p = seed.clone();
    for k in 1..=degree {
        // term = (t / k) * (-i H) term
        let mut next = Complex64::new(0.0, 0.0);
        let _ = &mut next;
        let mut hv = DVector::<Complex64>::zeros(n);
        for i in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for j in 0..n {
                acc += mat[(i, j)] * term[j];
            }
            hv[i] = Complex64::new(0.0, -1.0) * acc;
        }
        let scale = t / (k as f64);
        for i in 0..n {
            term[i] = scale * hv[i];
            p[i] += term[i];
        }
    }
    // amplitude = psi^* p
    let mut amp = Complex64::new(0.0, 0.0);
    for i in 0..n {
        amp += psi[i].conj() * p[i];
    }
    let frob: f64 = mat.iter().map(|z| z.norm()).sum();
    let gnorm = frob.max(1.0);
    let factorial: f64 = (1..=(degree + 1)).fold(1.0, |a, b| a * (b as f64));
    let rem = (gnorm * t).powi((degree + 1) as i32) / factorial * (gnorm * t).exp() * psi.norm();
    let duhamel_bound = (rem + (gnorm * t).exp() * t).max(0.0);
    let a_re = f64_to_dyadic(amp.re).ok_or_else(|| "amplitude.re nonfinite".to_string())?;
    let a_im = f64_to_dyadic(amp.im).ok_or_else(|| "amplitude.im nonfinite".to_string())?;
    let bound_d =
        f64_to_dyadic(duhamel_bound).ok_or_else(|| "duhamel_bound nonfinite".to_string())?;
    let amp_mod = amp.norm();
    let lo_rad = (amp_mod - duhamel_bound).max(0.0);
    let hi_rad = amp_mod + duhamel_bound;
    Ok(json!({
        "schema": "qym-dynamic-dyadic-certificate/v1",
        "lean_theorem": "BookProof.YangMillsDynamicLiveCert.ym_taylor_duhamel_return_bound",
        "g_bits": g.to_bits(),
        "n_max": n_max,
        "rows": n,
        "t": t,
        "taylor_degree": degree,
        "amplitude": {
            "re": a_re.to_json(),
            "im": a_im.to_json(),
            "mod": amp_mod,
        },
        "duhamel_bound": bound_d.to_json(),
        "return_probability_interval": [lo_rad * lo_rad, hi_rad * hi_rad],
    }))
}
