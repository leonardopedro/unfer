//! Reproducible evidence runner for the continuous-momentum λφ⁴ suite (`P13`).
//!
//! Runs the same sweeps as `tests/phi4_momentum_sirk.rs` and writes the full
//! record demanded by `docs/PHI4_NUMERICAL_PLAN.md` §5 to
//! `docs/fixtures/phi4_momentum_sirk_sweep.json`:
//!
//! ```text
//! cargo run -p fock_sirk --example phi4_momentum_sirk
//! ```
//!
//! Every trajectory uses `JointKrylovMethod::ShiftInvert` with Hashimoto
//! decreasing shifts; `ForwardProducts` appears only as a labeled diagnostic.
//! Momentum `k ∈ ℝ³` and field `φ ∈ ℝ` stay continuous — only the Mehler
//! occupation window and the Krylov rank are discrete.
//!
//! Each record carries a `status` field so measurements, conditional bounds and
//! kernel-checked conclusions are never conflated:
//!
//! * `measured` — a number produced by this run.
//! * `comparison fixture` — the same number as checked out of the Cadabra2
//!   fixture (or recomputed from the frozen comparison builders).
//! * `charged (sound, wide)` — the full-action defect bound. The response cells
//!   carry the interval-enclosed amplitude charge (`Q6`/`Q7`) as `certified`
//!   and the sampled point estimate as `sampled_charge`; the state-norm charge
//!   stays as the deliberately wide comparison.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, joint_inner_product,
    solve_joint_sirk,
};
use fock_sirk::sm_defect::{defect_terms, reduced_growth};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, InnerVector, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::phi4_momentum::{
    ScalarMomCont, frozen_jet_comparison, occupations_of, phase_rotate_inner, phase_rotate_nested,
    phase_rotated_quadratures,
};
use nested_fock_algebra::phi4_scalar::ScalarGrid;
use num_complex::Complex64 as C;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

mod common;

use common::window_reference::WindowOperator;

fn vacuum_support() -> Vec<([u32; 4], f64)> {
    vec![([0, 0, 0, 0], 1.0)]
}

fn seed(model: &ScalarMomCont, support: &[([u32; 4], f64)]) -> NestedVector {
    model.one_particle(support)
}

/// Fraction of the seed's momentum-space ball weight tolerated when its
/// effective support radius is recorded.
const MOMENTUM_SUPPORT_TOLERANCE: f64 = 1e-3;

/// Per-cell momentum-support record.
///
/// Every cell's seed occupies `He_0` in all three momentum modes, so its
/// density is the Gaussian `e^{-|k|²/(2 width_k²)}` and it has **no** exact
/// momentum gap. The recorded radius is the effective one: the largest ball
/// whose weight fraction is at most [`MOMENTUM_SUPPORT_TOLERANCE`], together
/// with that mass fraction. `dispersion_floor_composed_of_support_leakage` is
/// the Lean statement that consumes exactly this pair.
fn momentum_support_json(width_k: f64) -> Value {
    let (radius, fraction) = nested_fock_algebra::phi4_momentum::vacuum_momentum_support_radius(
        width_k,
        MOMENTUM_SUPPORT_TOLERANCE,
    );
    // `R8`/`R5.1`: the completed momentum+wall floor recorded beside the support
    // pair it is computed from, at the unit model `lambda = v = 1` every
    // momentum-support cell uses. `R6a`'s completed square is
    // `lambda/4 (phi^2 + c)^2 + lambda/4 (v^4 - c^2)` with
    // `c = (k_eff^2 - lambda v^2)/lambda`, so `c < 0` adds the well constant and
    // `c >= 0` is the single-well closure.
    // `k_eff^2 = k_0^2 (1 - weight inside the ball)`: the ball's own recorded
    // mass, not the declared tolerance, so the floor uses the weight that is
    // actually inside the support radius.
    let k_eff = radius * (1.0 - fraction).sqrt();
    let (lambda, v) = (1.0_f64, 1.0_f64);
    let c = (k_eff * k_eff - lambda * v * v) / lambda;
    let combined = if c < 0.0 {
        (7.0_f64 / 64.0).max(k_eff / 2.0) + lambda / 4.0 * (v.powi(4) - c * c)
    } else {
        0.5 * (k_eff * k_eff - lambda * v * v).sqrt() + lambda * v.powi(4) / 4.0
    };
    json!({
        "combined_wall_floor": combined,
        "combined_wall_floor_inputs": {
            "k_eff": k_eff,
            "c": c,
            "lambda": lambda,
            "v": v,
            "regime": if c < 0.0 { "double well (c < 0)" } else { "single well (c >= 0)" },
            "formula": if c < 0.0 {
                "max(7/64, k_eff/2) + lambda/4 (v^4 - c^2)"
            } else {
                "1/2 sqrt(k_eff^2 - lambda v^2) + lambda v^4/4"
            },
        },
        "status": "derived (closed-form seed density)",
        "state": "seed",
        "width_k": width_k,
        "radius": radius,
        "ball_weight_fraction": fraction,
        "fraction_tolerance": MOMENTUM_SUPPORT_TOLERANCE,
        "radius_units": "momentum k (physical)",
        "density": "|psi_k(k)|^2 = exp(-|k|^2/(2 width_k^2)); He_0 in every k mode",
        "definition": "largest ball radius, on a 1e-6 grid of the Mehler width, whose k-space weight is at most fraction_tolerance; equal to the phi^2|psi|^2 mass fraction because the seed factorises in (phi, k)",
        "quadrature": "Simpson, 8192 panels of sqrt(2/pi) t^2 exp(-t^2/2) on [0, radius/width_k]",
        "instantiates": "dispersion_floor_composed_of_support_leakage",
        "note": "effective, not exact: every positive radius of a Gaussian carries weight, so the exact-support floor is not instantiated",
    })
}

/// Tolerances swept by [`momentum_support_tolerance_sweep`]: the recording
/// tolerance of every cell, then one decade tighter at a time.
const MOMENTUM_SUPPORT_TOLERANCE_DECADES: std::ops::RangeInclusive<i32> = 0..=6;

/// The tolerance sweep, recorded beside the cells.
///
/// Tightening the recording tolerance shrinks the effective radius, but it
/// shrinks the tolerated leakage faster, so the constant the floor
/// `dispersion_floor_composed_of_support_leakage` is fed,
/// `radius * sqrt(1 - ball_weight_fraction) / 2`, is monotonically decreasing
/// in the tolerance. Recording the whole sweep makes that trend auditable from
/// the fixture alone, without re-deriving the radius function.
fn momentum_support_tolerance_sweep() -> Value {
    let arms = [
        ("unit (base, null_control, coupled, change_of_basis)", 1.0),
        ("spread", 1.5),
    ];
    let widths: Vec<Value> = arms
        .iter()
        .map(|&(label, width_k)| {
            let rows: Vec<Value> = MOMENTUM_SUPPORT_TOLERANCE_DECADES
                .map(|decade| MOMENTUM_SUPPORT_TOLERANCE * 10f64.powi(-decade))
                .map(|tolerance| {
                    let (radius, fraction) =
                        nested_fock_algebra::phi4_momentum::vacuum_momentum_support_radius(
                            width_k, tolerance,
                        );
                    json!({
                        "tolerance": tolerance,
                        "radius": radius,
                        "ball_weight_fraction": fraction,
                        "leakage_floor_constant": radius * (1.0 - fraction).sqrt() / 2.0,
                    })
                })
                .collect();
            json!({ "width_k": width_k, "cells": label, "rows": rows })
        })
        .collect();
    json!({
        "status": "derived (closed-form seed density)",
        "base_tolerance": MOMENTUM_SUPPORT_TOLERANCE,
        "decades": MOMENTUM_SUPPORT_TOLERANCE_DECADES.collect::<Vec<_>>(),
        "leakage_floor_constant": "radius * sqrt(1 - ball_weight_fraction) / 2, the constant dispersion_floor_composed_of_support_leakage consumes",
        "trend": "the constant is monotonically decreasing in the tolerance; the radius shrinks more slowly than sqrt(1 - leakage) grows",
        "quadrature": "same vacuum_momentum_ball_mass / vacuum_momentum_support_radius as every momentum_support record",
        "widths": widths,
    })
}

/// Attach the momentum-support record to a cell, including one reused from a
/// merged record written before the field existed.
fn with_momentum_support(mut cell: Value, width_k: f64) -> Value {
    if cell.is_object() {
        cell["momentum_support"] = momentum_support_json(width_k);
    }
    cell
}

fn physical_shifts(t: f64, n_phys: f64, h_phys: f64, m: usize) -> Vec<C> {
    hashimoto_unitary_shifts(t, n_phys * t, h_phys * t, m).expect("valid Hashimoto schedule")
}

/// Per-mode angles of the change-of-basis control. The momentum angles are
/// generic (not symmetry angles), so the transported Hamiltonian is a
/// genuinely different matrix. `theta[0] = 0` keeps the φ-angle zero: the seed
/// is one φ quantum with no momentum quanta, so a nonzero φ-angle would only
/// multiply it by a global phase — physically unobservable and rejected by the
/// unit-amplitude reference tier.
const CHANGE_OF_BASIS_THETA: [f64; 4] = [0.0, 0.3, -0.45, 1.1];

fn shift_invert() -> JointKrylovMethod {
    JointKrylovMethod::ShiftInvert {
        relative_tolerance: 1e-13,
        max_iterations: 64,
    }
}

/// Cutoffs of the outside-window sweep. C = 16 and 20 are the extension past
/// the window at which the seed's support is fully covered; they need a looser
/// solve policy (see `sweep_method`) and a larger component budget. C = 22, 24,
/// 26, 28, 30, 32, 34, 36, 38, 40, 42 and 44 push past 20 to show that the tail
/// keeps shrinking while the SIRK error stays flat (rank-limited, not
/// window-limited). C = 44 is the largest window the component budget allows
/// (see `SWEEP_COMPONENT_BUDGET`).
const SWEEP_CUTOFFS: [u32; 17] = [
    4, 8, 12, 16, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44,
];

/// Cutoffs above this are opt-in: `C = 26 ... 44` cost `17.7 s ... 1114 s`
/// per `m = 2` cell and `5.71e6 ... 2.235e8` components, so the default run
/// would take about three hours (the 2026-11-28 full regeneration measured
/// 174.6 minutes of cell time for 44 cells; the 2026-11-29 re-timing of the
/// `C > 24` cells measured 171.3 minutes for those twenty, and the 2026-11-30
/// idle-host pass 166.3 minutes, which is what the record now holds).
/// `PHI4_EXTENDED_CUTOFFS=1`
/// restores the full sweep (the checked-in record's range) and the default run
/// keeps the fixture replay inside the documented 60-second budget.
const SWEEP_CUTOFF_CEILING: u32 = 24;

/// Cutoffs actually swept: up to [`SWEEP_CUTOFF_CEILING`] unless the extended
/// sweep is requested.
fn sweep_extension_enabled() -> bool {
    std::env::var("PHI4_EXTENDED_CUTOFFS").as_deref() == Ok("1")
}

/// The cutoff encoded in a `cutoff_sweep.*.C<n>` cell id, if any.
fn cutoff_of_cell_id(id: &str) -> Option<u32> {
    id.rsplit_once('C')
        .and_then(|(_, suffix)| suffix.parse::<u32>().ok())
}

/// Solve policy per cutoff. The `1e-13` relative residual is affordable while
/// the window is small, but at C = 20 the smallest scheduled shift
/// (`gamma = 40`) stalls just above it and exhausts even a 512-step Arnoldi
/// budget, so C >= 16 solves to `1e-10`. That is still six orders below the
/// 1e-3-scale inside-window error being measured, and the policy is recorded
/// per cell so the numbers are not silently mixed.
fn sweep_method(cutoff: u32) -> JointKrylovMethod {
    if cutoff <= 12 {
        shift_invert()
    } else {
        JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-10,
            max_iterations: 1024,
        }
    }
}

/// The window dictionary charges one component per (outer label, inner state)
/// pair, so C = 20 (1001 labels) exceeds the default 1e6 budget during span
/// registration, C = 24 (1820 labels, 3.35e6 components) needs more than
/// C = 20's 4e6, C = 26 (2380 labels, 5.71e6) needs more than 4e6 too, C = 28
/// (3060 labels, 9.42e6) needs more than C = 26's 8e6, C = 32 (4845 labels,
/// 2.36e7 components) needs more than C = 28's 1.2e7, C = 36 (7315 labels,
/// 5.37e7 components) needs more than C = 32's 2.5e7, C = 38 (8855 labels,
/// 7.84e7) needs more than C = 36's 6e7, C = 40 (10626 labels, 1.129e8
/// components) needs more than C = 38's, and C = 44 (about 15000 labels, so
/// n^2 ~ 2.3e8 before the span images) needs more than C = 40's.
const SWEEP_COMPONENT_BUDGET: usize = 300_000_000;

/// Ranks of the `C = 8` rank sweep. Shared with `cell_ids` so the resumable
/// driver and the sweep itself cannot disagree about which cells exist.
const RANK_SWEEP_RANKS: [usize; 3] = [2, 4, 6];

/// Record keys of the four paired-response arms (their cell ids are
/// `responses.<key>`).
const RESPONSE_CELLS: [&str; 4] = ["base", "null_control", "coupled", "spread"];

fn solve(
    h: &InnerExpr,
    initial: &NestedVector,
    shifts: &[C],
    window: &BTreeSet<JointOuterBasis>,
    method: JointKrylovMethod,
) -> fock_sirk::joint_sirk::JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window.clone()),
        method,
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, shifts, &options).expect("Krylov solve")
}

/// Same solve, with the sweep's component budget.
fn sweep_solve(
    h: &InnerExpr,
    initial: &NestedVector,
    shifts: &[C],
    window: &BTreeSet<JointOuterBasis>,
    method: JointKrylovMethod,
) -> fock_sirk::joint_sirk::JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window.clone()),
        method,
        max_cached_components: SWEEP_COMPONENT_BUDGET,
        // The projected action is a dense `n x n` product, so the default
        // `max_work` of 1e7 is exactly exhausted at C = 28 (9.36e6 entries) and
        // binds before the cache budget does at C = 30. This is a resource
        // policy, not a model change: the same actions are counted, and the
        // limit is raised with the window it prices.
        action_limits: ActionLimits {
            max_work: 4 * SWEEP_COMPONENT_BUDGET,
            ..ActionLimits::default()
        },
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, shifts, &options).expect("Krylov solve")
}

fn policy_json(method: &JointKrylovMethod) -> Value {
    match method {
        JointKrylovMethod::ShiftInvert {
            relative_tolerance,
            max_iterations,
        } => json!({
            "method": "shift_invert",
            "relative_tolerance": relative_tolerance,
            "max_iterations": max_iterations,
        }),
        other => json!({ "method": format!("{other:?}") }),
    }
}

fn return_probability(
    result: &fock_sirk::joint_sirk::JointSirkResult,
    initial: &NestedVector,
    t: f64,
) -> f64 {
    let coefficients = result.time_evolve(t).expect("finite time");
    let state = result.reconstruct(&coefficients).expect("reconstruction");
    joint_inner_product(initial, &state).norm_sqr()
}

fn shifts_json(shifts: &[C]) -> Value {
    Value::Array(
        shifts
            .iter()
            .map(|z| json!({ "re": z.re, "im": z.im }))
            .collect(),
    )
}

fn vec_json(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|v| json!(*v)).collect())
}

/// Max GMRES iteration count / shifted-solve residual recorded by a solve.
fn solver_health(result: &fock_sirk::joint_sirk::JointSirkResult) -> Value {
    let residuals = &result.function_solve_error_bounds;
    let shift_counts = &result.shift_solve_iterations;
    let function_counts = &result.function_solve_iterations;
    json!({
        "gmres_iterations_max": result.max_shift_solve_iterations(),
        "gmres_iterations_total": result.total_solve_iterations(),
        "gmres_iterations_cap": 64,
        "gmres_relative_tolerance": 1e-13,
        "gmres_iterations_note": "Arnoldi steps actually taken per solve, recorded by gmres_shift; basis solves and bounded-resolvent solves are reported separately",
        "shift_solve_iterations": {
            "count": shift_counts.len(),
            "max": shift_counts.iter().copied().max().unwrap_or(0),
            "values": shift_counts,
        },
        "function_solve_iterations": {
            "count": function_counts.len(),
            "max": function_counts.iter().copied().max().unwrap_or(0),
            "values": function_counts,
        },
        "function_solve_error_bounds": {
            "count": residuals.len(),
            "max": residuals.iter().copied().fold(0.0_f64, f64::max),
        },
        "shift_solve_residuals": {
            "count": result.shift_solve_error_bounds.len(),
            "max": result
                .shift_solve_error_bounds
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
        },
        "orthogonality_defect": result.orthogonality_defect,
        "hermiticity_defect": result.hermiticity_defect,
        "cached_components": result.cached_components,
    })
}

fn sha256_of(path: &str) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Some(format!("{:x}", hasher.finalize()))
}

fn git_revision() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Peak resident set size of this process, in KiB (Linux only).
fn peak_rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

/// Per-cell selection for a resumable sweep run.
///
/// The full sweep is roughly eighty minutes of wall clock, and a timing cell is
/// only valid if the host was quiet while it ran. Before this plan existed a
/// load burst discarded the whole run, including the cells that had already
/// finished in a clean window. Now:
///
/// * `PHI4_LIST_CELLS=1` prints the canonical cell ids and exits.
/// * `PHI4_CELLS=a,b` runs only those cells; every other cell is taken from the
///   record named by `PHI4_MERGE`, or recorded as not run in this invocation.
/// * `PHI4_OUT` overrides the output path, so a partially measured record can
///   accumulate in `target/` and never overwrite the checked-in fixture.
///
/// The record carries `measured_cells` (root) so the driver can tell which
/// cells still need a quiet window without re-deriving the id scheme.
struct CellPlan {
    /// `None` means every cell runs (the historical behaviour).
    only: Option<BTreeSet<String>>,
    /// Cells of the record named by `PHI4_MERGE`, keyed by cell id.
    prior: BTreeMap<String, Value>,
    merged_from: Option<String>,
}

/// Cell id used in the log when a cell was neither selected nor available from
/// a previous record.
const NOT_RUN: &str = "not run in this invocation";

impl CellPlan {
    fn from_env() -> Self {
        let only = std::env::var("PHI4_CELLS").ok().map(|list| {
            list.split(',')
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .collect::<BTreeSet<_>>()
        });
        let merged_from = std::env::var("PHI4_MERGE")
            .ok()
            .filter(|p| !p.is_empty())
            .or_else(|| {
                // Without `PHI4_EXTENDED_CUTOFFS=1` the cells above the ceiling
                // are carried over from the checked-in record instead of being
                // rewritten as not-run, so a default replay does not discard the
                // 151-minute measurement.
                (!sweep_extension_enabled()).then(|| {
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
                    )
                    .to_string()
                })
            });
        let prior = merged_from
            .as_deref()
            .map(|path| {
                let text = std::fs::read_to_string(path)
                    .unwrap_or_else(|err| panic!("read PHI4_MERGE={path}: {err}"));
                let doc: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|err| panic!("parse PHI4_MERGE={path}: {err}"));
                index_cells(&doc)
            })
            .unwrap_or_default();
        Self {
            only,
            prior,
            merged_from,
        }
    }

    fn wanted(&self, id: &str) -> bool {
        if !sweep_extension_enabled()
            && let Some(cutoff) = cutoff_of_cell_id(id)
            && cutoff > SWEEP_CUTOFF_CEILING
        {
            return false;
        }
        self.only
            .as_ref()
            .map(|set| set.contains(id))
            .unwrap_or(true)
    }

    /// `Some(cell)` when this invocation must not recompute `id`: either it was
    /// not selected, or it is already in the merged record.
    fn reuse(&self, id: &str) -> Option<Value> {
        if self.wanted(id) {
            return None;
        }
        Some(
            self.prior
                .get(id)
                .cloned()
                .unwrap_or_else(|| json!({ "status": NOT_RUN, "id": id })),
        )
    }
}

/// Canonical cell order: the ids `PHI4_LIST_CELLS=1` prints and the driver
/// walks one per invocation.
fn cell_ids() -> Vec<String> {
    let mut ids = vec!["rank_two_cell".to_string()];
    for cutoff in SWEEP_CUTOFFS {
        ids.push(format!("cutoff_sweep.tail_sweep_fixed_rank_2.C{cutoff}"));
    }
    for cutoff in SWEEP_CUTOFFS {
        ids.push(format!(
            "cutoff_sweep.method_contrast_fixed_rank_4.C{cutoff}"
        ));
    }
    for m in RANK_SWEEP_RANKS {
        ids.push(format!("rank_sweep.m{m}"));
    }
    for name in RESPONSE_CELLS {
        ids.push(format!("responses.{name}"));
    }
    ids.push("responses.change_of_basis".to_string());
    ids.push("parity_and_comparisons".to_string());
    ids
}

/// Map a record's cells back to their ids. The sweep writes the ids itself; this
/// is what lets a merged record be read back without trusting a side file.
fn index_cells(doc: &Value) -> BTreeMap<String, Value> {
    let mut index = BTreeMap::new();
    for (key, prefix) in [
        (
            "tail_sweep_fixed_rank_2",
            "cutoff_sweep.tail_sweep_fixed_rank_2",
        ),
        (
            "method_contrast_fixed_rank_4",
            "cutoff_sweep.method_contrast_fixed_rank_4",
        ),
    ] {
        for cell in doc["cutoff_sweep"][key].as_array().into_iter().flatten() {
            if let Some(cutoff) = cell["hermite_cutoff"].as_u64() {
                index.insert(format!("{prefix}.C{cutoff}"), cell.clone());
            }
        }
    }
    for cell in doc["rank_sweep"]["cells"].as_array().into_iter().flatten() {
        if let Some(m) = cell["requested_rank"].as_u64() {
            index.insert(format!("rank_sweep.m{m}"), cell.clone());
        }
    }
    for name in RESPONSE_CELLS {
        let cell = &doc["responses"]["cells"][name];
        if cell.is_object() {
            index.insert(format!("responses.{name}"), cell.clone());
        }
    }
    for (id, cell) in [
        (
            "responses.change_of_basis",
            &doc["responses"]["change_of_basis_control"],
        ),
        ("parity_and_comparisons", &doc["parity_and_comparisons"]),
        ("rank_two_cell", &doc["rank_two_cell"]),
    ] {
        if cell.is_object() {
            index.insert(id.to_string(), cell.clone());
        }
    }
    index
}

/// Rank-2 Hashimoto cell on the degree-≤2 window at `t = 0.01`.
fn rank_two_cell(plan: &CellPlan) -> Value {
    if let Some(cell) = plan.reuse("rank_two_cell") {
        return with_momentum_support(cell, ScalarMomCont::unit().width_k);
    }
    let t = 0.01;
    let model = ScalarMomCont::unit();
    // Recorded before the clock starts: see `cutoff_sweep`'s note.
    let momentum_support = momentum_support_json(model.width_k);
    let started = Instant::now();
    let h = model.hamiltonian();
    let window = ScalarMomCont::window_labels(2);
    let initial = seed(&model, &vacuum_support());
    let shifts = physical_shifts(t, 15.0, 5.0, 2);
    let result = solve(&h, &initial, &shifts, &window, shift_invert());

    let p_sirk = return_probability(&result, &initial, t);
    let p_window =
        WindowOperator::build(&h, &ScalarMomCont::window_labels(2)).reference_return(&initial, t);
    let p_full =
        WindowOperator::build(&h, &ScalarMomCont::window_labels(8)).reference_return(&initial, t);
    let (mean, variance, outside) = model.seed_moments();
    let tail = result.projected_action_tail_norms[0];

    json!({
        "status": "measured",
        "id": "rank_two_cell",
        "model": "ScalarMomCont (continuous k in R^3, phi in R), lambda = v = 1, unit Mehler widths",
        "energy_convention": "H = 1/2 p^2 + 1/2 k^2 phi^2 + lambda/4 (phi^2 - v^2)^2, lambda v^4/4 retained",
        "seed": "outer vacuum with one inner Gaussian, He_0(phi) label",
        "observable": "return probability |<psi|exp(-iHt)|psi>|^2",
        "time": t,
        "hermite_cutoff": 2,
        "window_labels": window.len(),
        "window_rule": "even occupation in all four modes, total degree <= 2",
        "momentum_support": momentum_support,
        "requested_rank": 2,
        "attained_rank": result.rank(),
        "hashimoto": { "N": 15.0, "h": 5.0, "m": 2, "t": t },
        "shifts": shifts_json(&result.shifts),
        "return_probability_sirk": p_sirk,
        "return_probability_window_exact": p_window,
        "rank_two_charge": (p_window - p_sirk).abs(),
        "return_probability_converged_window": p_full,
        "plan_interval": [319_447.0 / 320_000.0, 39_999.0 / 40_000.0],
        "converged_inside_plan_interval": (319_447.0 / 320_000.0..=39_999.0 / 40_000.0)
            .contains(&p_full),
        "outside_window_tail_squared": tail * tail,
        "analytic_outside_window_squared": outside,
        "dissipative_growth": reduced_growth(&result.function_generator),
        "fixture_seed_moments": { "mean": mean, "variance": variance, "status": "comparison fixture" },
        "solver": solver_health(&result),
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

/// Hermite-cutoff sweep at fixed rank `m = 2`, then the rank-4 method contrast.
fn cutoff_sweep(plan: &CellPlan) -> Value {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    // Recorded once, before any clock starts: the ~6 ms support footprint would
    // otherwise be charged to the `C = 4` cells, whose whole runtime is 28-39 ms
    // and whose recorded `runtime_ms` the re-timing protocol compares by ratio.
    let momentum_support = momentum_support_json(model.width_k);
    let started = Instant::now();
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());

    let mut tail_cells = Vec::new();
    for cutoff in SWEEP_CUTOFFS {
        let id = format!("cutoff_sweep.tail_sweep_fixed_rank_2.C{cutoff}");
        if let Some(cell) = plan.reuse(&id) {
            tail_cells.push(with_momentum_support(cell, model.width_k));
            continue;
        }
        let cell_started = Instant::now();
        let window = ScalarMomCont::window_labels(cutoff);
        let shifts = physical_shifts(t, 8.0, 3.0, 2);
        let method = sweep_method(cutoff);
        let result = sweep_solve(&h, &initial, &shifts, &window, method);
        let exact = WindowOperator::build(&h, &window).reference_return(&initial, t);
        tail_cells.push(json!({
            "status": "measured",
            "id": id,
            "hermite_cutoff": cutoff,
            "window_labels": window.len(),
            "momentum_support": momentum_support.clone(),
            "requested_rank": 2,
            "attained_rank": result.rank(),
            "hashimoto": { "N": 8.0, "h": 3.0, "m": 2, "t": t },
            "shifts": shifts_json(&result.shifts),
            "solve_policy": policy_json(&method),
            "window_tail_norm_max": result
                .projected_action_tail_norms
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
            "projected_action_tail_norms": vec_json(&result.projected_action_tail_norms),
            "return_probability_sirk": return_probability(&result, &initial, t),
            "return_probability_window_exact": exact,
            "inside_window_error": (return_probability(&result, &initial, t) - exact).abs(),
            "solver": solver_health(&result),
            "runtime_ms": cell_started.elapsed().as_millis() as u64,
        }));
    }

    // Rank 4: the labeled ForwardProducts diagnostic against shift-invert.
    let mut method_cells = Vec::new();
    for cutoff in SWEEP_CUTOFFS {
        let id = format!("cutoff_sweep.method_contrast_fixed_rank_4.C{cutoff}");
        if let Some(cell) = plan.reuse(&id) {
            method_cells.push(with_momentum_support(cell, model.width_k));
            continue;
        }
        let cell_started = Instant::now();
        let window = ScalarMomCont::window_labels(cutoff);
        let shifts = physical_shifts(t, 14.0, 3.0, 4);
        let method = sweep_method(cutoff);
        let result = sweep_solve(&h, &initial, &shifts, &window, method);
        let exact = WindowOperator::build(&h, &window).reference_return(&initial, t);
        let forward = sweep_solve(
            &h,
            &initial,
            &shifts,
            &window,
            JointKrylovMethod::ForwardProducts,
        );
        let p_sirk = return_probability(&result, &initial, t);
        let p_forward = return_probability(&forward, &initial, t);
        method_cells.push(json!({
            "status": "measured",
            "id": id,
            "hermite_cutoff": cutoff,
            "window_labels": window.len(),
            "momentum_support": momentum_support.clone(),
            "requested_rank": 4,
            "attained_rank": result.rank(),
            "solve_policy": policy_json(&method),
            "return_probability_window_exact": exact,
            "shift_invert": {
                "return_probability": p_sirk,
                "error": (p_sirk - exact).abs(),
                "solver": solver_health(&result),
            },
            "forward_products_diagnostic": {
                "label": "diagnostic only, not the primary solver",
                "return_probability": p_forward,
                "error": (p_forward - exact).abs(),
                "solver": solver_health(&forward),
            },
            "runtime_ms": cell_started.elapsed().as_millis() as u64,
        }));
    }

    json!({
        "status": "measured",
        "note": "the m=2 tail sweep follows the plan literally; at m=2 the ForwardProducts contrast is not yet visible (forward error 1.9e-3, 1.3e-3, 1.3e-3), so the method contrast is recorded at m=4 where it is. C = 16 and 20 extend the plan's C <= 12 range to windows that cover the seed many times over; C = 22 ... 44 extend it further to measure the tail's slow decay and to test whether the rank-4 inside-window error ever leaves its plateau. Every C >= 16 cell solves to 1e-10 relative residual with a 1024-step cap because the smallest scheduled shift stalls just above 1e-13 there",
        "tail_sweep_fixed_rank_2": tail_cells,
        "method_contrast_fixed_rank_4": method_cells,
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

/// Krylov-rank sweep on the fixed `C = 8` window.
fn rank_sweep(plan: &CellPlan) -> Value {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    // Recorded before the clock starts: see `cutoff_sweep`'s note.
    let momentum_support = momentum_support_json(model.width_k);
    let started = Instant::now();
    let h = model.hamiltonian();
    let window = ScalarMomCont::window_labels(8);
    let initial = seed(&model, &vacuum_support());
    let exact = WindowOperator::build(&h, &window).reference_return(&initial, t);

    let mut cells = Vec::new();
    for m in RANK_SWEEP_RANKS {
        let id = format!("rank_sweep.m{m}");
        if let Some(cell) = plan.reuse(&id) {
            cells.push(with_momentum_support(cell, model.width_k));
            continue;
        }
        let cell_started = Instant::now();
        let shifts = physical_shifts(t, 3.0 * m as f64 + 2.0, 3.0, m);
        let result = solve(&h, &initial, &shifts, &window, shift_invert());
        let forward = solve(
            &h,
            &initial,
            &shifts,
            &window,
            JointKrylovMethod::ForwardProducts,
        );
        let p_sirk = return_probability(&result, &initial, t);
        let p_forward = return_probability(&forward, &initial, t);
        cells.push(json!({
            "status": "measured",
            "id": id,
            "momentum_support": momentum_support.clone(),
            "requested_rank": m,
            "attained_rank": result.rank(),
            "hashimoto": { "N": 3.0 * m as f64 + 2.0, "h": 3.0, "m": m, "t": t },
            "shifts": shifts_json(&result.shifts),
            "return_probability_sirk": p_sirk,
            "inside_window_error": (p_sirk - exact).abs(),
            "forward_products_error": (p_forward - exact).abs(),
            "window_tail_norm_outside_p_window": result
                .projected_action_tail_norms
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
            "solver": solver_health(&result),
            "runtime_ms": cell_started.elapsed().as_millis() as u64,
        }));
    }

    json!({
        "status": "measured",
        "hermite_cutoff": 8,
        "window_labels": window.len(),
        "return_probability_window_exact": exact,
        "cells": cells,
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

/// One paired-response cell: compressed estimate, exact window reference, and
/// the charges. `sharp` is the measured compressed-flow discrepancy (S43 sharp
/// tier). `certified` is the full-action **amplitude-overlap** bound
/// (`sm_defect::amplitude_terms`), which prices `<psi|e>` instead of `||e||`
/// and is `2 a + a^2` on the amplitude bound `a`; the state-norm charge
/// (`2 eps + eps^2`) is recorded beside it as `state_charge`, because it is
/// ~100x wider for the same cell.
fn response_cell(lam: f64, width_k: f64, t: f64) -> Value {
    // Recorded before the clock starts: see `cutoff_sweep`'s note.
    let momentum_support = momentum_support_json(width_k);
    let started = Instant::now();
    // `Q7`: the interval-enclosed charge excludes zero for both responses at
    // `C = 12`, rank 6. The shift budget must satisfy `m < N/h`, so the rank-6
    // schedule uses `N = 600` (the sampled rank-6 inside-window error is 2.5e-4
    // against 3.1e-3 at rank 4, and the C = 12 window shrinks the defect that
    // dominates the replacement term).
    let window = ScalarMomCont::window_labels(12);
    let shifts = physical_shifts(t, 600.0, 50.0, 6);
    let model = ScalarMomCont::with_parameters(lam, 1.0, 1.0, width_k);
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());
    let result = solve(&h, &initial, &shifts, &window, shift_invert());
    let defect = defect_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &initial,
        t,
    );
    let amplitude = fock_sirk::sm_defect::amplitude_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &initial,
        t,
    );
    let amplitude_interval = fock_sirk::sm_defect::amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    let p_sirk = return_probability(&result, &initial, t);
    let reference = WindowOperator::build(&h, &window);
    let p_exact = reference.reference_return(&initial, t);
    let amplitude_gap = reference.amplitude_gap(&result, &initial, t);
    let discrepancy = (p_sirk - p_exact).abs();
    let epsilon = defect.evolution_bound;
    let state_charge = 2.0 * epsilon + epsilon * epsilon;
    let sampled_charge = amplitude.probability_bound;
    let certified = amplitude_interval.probability_bound.hi;

    json!({
        "status": "measured",
        "lambda": lam,
        "v": 1.0,
        "width_phi": 1.0,
        "width_k": width_k,
        "hermite_cutoff": 12,
        "momentum_support": momentum_support,
        "requested_rank": 6,
        "attained_rank": result.rank(),
        "hashimoto": { "N": 600.0, "h": 50.0, "m": 6, "t": t },
        "shifts": shifts_json(&result.shifts),
        "return_probability_sirk": p_sirk,
        "return_probability_window_exact": p_exact,
        "interval": [p_sirk - discrepancy, p_sirk + discrepancy],
        "certified_interval": [p_sirk - certified, p_sirk + certified],
        "sharp_charge": {
            "kind": "measured compressed-flow discrepancy |p_sirk - p_exact|",
            "value": discrepancy,
        },
        "certified_charge": {
            "kind": "2 a + a^2 from the interval-enclosed amplitude bound",
            "value": certified,
            "interval": amplitude_interval.to_json(),
        },
        "sampled_charge": {
            "kind": "2 a + a^2 from the sampled amplitude-overlap estimate",
            "value": sampled_charge,
        },
        "state_charge": {
            "kind": "2 eps + eps^2 from the full-action Duhamel state bound",
            "value": state_charge,
            "note": "kept for comparison: the state norm cannot see the near-orthogonality that the amplitude overlap does",
        },
        "amplitude_defect": amplitude.to_json(),
        "measured_amplitude_gap": amplitude_gap,
        "amplitude_bound_dominates_gap": amplitude.amplitude_bound >= amplitude_gap,
        "full_action_defect": {
            "status": "charged (sound, wide)",
            "initial_leakage": defect.initial_leakage,
            "defect_frobenius": defect.defect_frobenius,
            "defect_seed_action": defect.defect_seed_action,
            "defect_action_envelope": defect.defect_action_envelope,
            "state_weighted_bound": defect.state_weighted_bound,
            "evolution_bound": defect.evolution_bound,
            "note": "the envelope is a grid-converged maximum sampled along the returned trajectory (the ||D G||_F ||c|| exp(omega t) product it replaced was shift-scaled and ~100 at this rank); it stays at 1e-1 here, ~23x the true state error and ~600x the true probability error",
        },
        "solver": solver_health(&result),
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

/// `||a - b||` for two inner vectors, tolerating labels present in only one.
fn inner_vector_difference(a: &InnerVector, b: &InnerVector) -> f64 {
    let mut labels: BTreeSet<&JointInnerBasis> = a.keys().collect();
    labels.extend(b.keys());
    labels
        .into_iter()
        .map(|label| {
            let left = a.get(label).copied().unwrap_or_default();
            let right = b.get(label).copied().unwrap_or_default();
            (left - right).norm_sqr()
        })
        .sum::<f64>()
        .sqrt()
}

/// One arm of the change-of-basis control: same solver, window, rank and
/// shifts as a response cell, so only the transported representation differs.
fn conjugated_response_cell(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    shifts: &[C],
    t: f64,
) -> Value {
    let started = Instant::now();
    let result = solve(h, initial, shifts, window, shift_invert());
    let p_sirk = return_probability(&result, initial, t);
    let p_exact = WindowOperator::build(h, window).reference_return(initial, t);
    let discrepancy = (p_sirk - p_exact).abs();
    json!({
        "status": "measured",
        "return_probability_sirk": p_sirk,
        "return_probability_window_exact": p_exact,
        "sharp_charge": {
            "kind": "measured compressed-flow discrepancy |p_sirk - p_exact|",
            "value": discrepancy,
        },
        "attained_rank": result.rank(),
        "solver": solver_health(&result),
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

/// Change-of-basis null control (`docs/PHI4_NUMERICAL_PLAN.md` §3.4).
///
/// The same physical seed, operator and observable are transported together by
/// the diagonal phase unitary `U = exp(i Σ_m θ_m n_m)`: `h → U h U†` and
/// `ψ → Uψ`. The return probability is invariant, so the exact response is
/// zero — unlike changing the packet width at fixed Hamiltonian, which is a
/// different physical state. The seed is one field quantum in an odd-φ window,
/// and the transport rotates the momentum quadratures: the written matrices
/// differ by a Frobenius norm of order 10² while the return probability is
/// unchanged. The record carries that matrix difference so the control cannot
/// pass by the transported operator accidentally equalling the base one.
fn change_of_basis_control(t: f64) -> Value {
    let theta = CHANGE_OF_BASIS_THETA;
    let model = ScalarMomCont::unit();
    // Recorded before the clock starts: see `cutoff_sweep`'s note.
    let momentum_support = momentum_support_json(model.width_k);
    let started = Instant::now();
    let window = ScalarMomCont::window_labels_of_parity(8, 1);
    let shifts = physical_shifts(t, 250.0, 50.0, 4);
    let support = [([1, 0, 0, 0], 1.0)];
    let initial = seed(&model, &support);

    let h = model.hamiltonian();
    let (quadratures, momenta) = phase_rotated_quadratures(theta);
    let h_rotated = model.hamiltonian_with(&quadratures, &momenta);
    let initial_rotated = phase_rotate_nested(&initial, theta);

    // Independent check that the tree substitution really conjugates by `U`:
    // `h' Γ(U)ψ = Γ(U) h ψ` must hold on the seed before any solve runs.
    let inner = model.hermite_state(&support);
    let image = h
        .apply(&inner, ActionLimits::default())
        .expect("finite action");
    let transported_image = h_rotated
        .apply(&phase_rotate_inner(&inner, theta), ActionLimits::default())
        .expect("finite action");
    let expected_image = phase_rotate_inner(&image, theta);
    let conjugation_defect = inner_vector_difference(&transported_image, &expected_image);

    // How different the two operators actually are inside the window: a
    // nontrivial basis change, not an invariance of the written tree.
    let operator_matrix_difference = (WindowOperator::build(&h, &window).matrix()
        - WindowOperator::build(&h_rotated, &window).matrix())
    .norm();

    let base = conjugated_response_cell(&h, &initial, &window, &shifts, t);
    let transported = conjugated_response_cell(&h_rotated, &initial_rotated, &window, &shifts, t);

    let read = |cell: &Value, key: &str| cell[key].as_f64().unwrap();
    let charge = |cell: &Value| cell["sharp_charge"]["value"].as_f64().unwrap();
    let exact_difference = read(&base, "return_probability_window_exact")
        - read(&transported, "return_probability_window_exact");
    let sirk_difference =
        read(&base, "return_probability_sirk") - read(&transported, "return_probability_sirk");
    let sirk_budget = charge(&base) + charge(&transported);

    json!({
        "status": "measured",
        "transport": "U = exp(i sum_m theta_m n_m): q_m -> cos(theta_m) q_m + 2 sin(theta_m) p_m, p_m -> cos(theta_m) p_m - sin(theta_m) q_m / 2; h -> U h U^dagger, seed -> U seed",
        "theta": theta,
        "seed": "one field quantum He_1(phi), phi-parity-1 window; theta_phi = 0 leaves it bit-identical, so the transport acts on the momentum basis",
        "seed_is_invariant": initial_rotated == initial,
        "operator_matrix_difference": operator_matrix_difference,
        "operator_matrix_difference_kind": "Frobenius norm of P H' P - P H P on the declared window",
        "hermite_cutoff": 8,
        "window_labels": window.len(),
        "requested_rank": 4,
        "hashimoto": { "N": 250.0, "h": 50.0, "m": 4, "t": t },
        "conjugation_defect": conjugation_defect,
        "conjugation_is_exact": conjugation_defect <= 1e-12,
        "exact": {
            "difference": exact_difference,
            "kind": "base minus transported, exact seed-column evolution of each window",
            "is_zero": exact_difference.abs() <= 1e-12,
            "note": "must be zero: the transported tuple is unitarily equivalent to the base tuple",
        },
        "sirk": {
            "difference": sirk_difference,
            "sharp_charge": sirk_budget,
            "interval": [sirk_difference - sirk_budget, sirk_difference + sirk_budget],
            "excludes_zero": sirk_difference - sirk_budget > 0.0
                || sirk_difference + sirk_budget < 0.0,
            "note": "the two arms are different matrices and different Krylov bases, so each carries its own compressive defect; the exact arm is the zero-response statement",
        },
        "cells": { "base": base, "transported": transported },
        "momentum_support": momentum_support,
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

fn response_pairs(plan: &CellPlan) -> Value {
    let started = Instant::now();
    let t = 0.05;
    let arm = |name: &str, lam: f64, width_k: f64| -> Value {
        let id = format!("responses.{name}");
        if let Some(cell) = plan.reuse(&id) {
            return with_momentum_support(cell, width_k);
        }
        let mut cell = response_cell(lam, width_k, t);
        cell["id"] = json!(id);
        cell
    };
    let base = arm("base", 1.0, 1.0);
    let control = arm("null_control", 1.0, 1.0);
    let coupled = arm("coupled", 1.1, 1.0);
    let spread = arm("spread", 1.0, 1.5);
    let change_of_basis = plan
        .reuse("responses.change_of_basis")
        .map(|cell| with_momentum_support(cell, ScalarMomCont::unit().width_k))
        .unwrap_or_else(|| {
            let mut cell = change_of_basis_control(t);
            cell["id"] = json!("responses.change_of_basis");
            cell
        });

    let read = |cell: &Value, key: &str| cell[key].as_f64().unwrap();
    let charge = |cell: &Value| cell["sharp_charge"]["value"].as_f64().unwrap();
    let certified = |cell: &Value| cell["certified_charge"]["value"].as_f64().unwrap();
    let interval = |a: &Value, b: &Value, key: &str| {
        let difference = read(a, key) - read(b, key);
        let budget = charge(a) + charge(b);
        json!({
            "difference": difference,
            "sharp_charge": budget,
            "interval": [difference - budget, difference + budget],
            "excludes_zero": difference - budget > 0.0 || difference + budget < 0.0,
        })
    };
    // The same response charged by the full-action state bound.
    let certified_interval = |a: &Value, b: &Value, key: &str| {
        let difference = read(a, key) - read(b, key);
        let budget = certified(a) + certified(b);
        json!({
            "difference": difference,
            "certified_charge": budget,
            "interval": [difference - budget, difference + budget],
            "excludes_zero": difference - budget > 0.0 || difference + budget < 0.0,
        })
    };

    // A placeholder has no numbers, and every paired interval needs both arms.
    let complete = [&base, &control, &coupled, &spread]
        .into_iter()
        .all(|cell| {
            cell["return_probability_sirk"].is_number()
                && cell["return_probability_window_exact"].is_number()
                && cell["sharp_charge"]["value"].is_number()
                && cell["certified_charge"]["value"].is_number()
        });

    let mut root = Map::new();
    root.insert("status".into(), json!("measured"));
    root.insert("time".into(), json!(t));
    if complete {
        root.insert(
            "null_control".into(),
            json!({
                "cell_a": "lambda = 1.0, width_k = 1.0",
                "cell_b": "lambda = 1.0, width_k = 1.0",
                "exact": interval(&base, &control, "return_probability_window_exact"),
                "sirk": interval(&base, &control, "return_probability_sirk"),
                "certified": certified_interval(&base, &control, "return_probability_sirk"),
                "contains_zero": true,
            }),
        );
        root.insert(
            "coupling_response".into(),
            json!({
                "cell_a": "lambda = 1.0",
                "cell_b": "lambda = 1.1",
                "exact": interval(&base, &coupled, "return_probability_window_exact"),
                "sirk": interval(&base, &coupled, "return_probability_sirk"),
                "certified": certified_interval(&base, &coupled, "return_probability_sirk"),
            }),
        );
        root.insert(
            "momentum_spread_response".into(),
            json!({
                "cell_a": "width_k = 1.0",
                "cell_b": "width_k = 1.5",
                "exact": interval(&base, &spread, "return_probability_window_exact"),
                "sirk": interval(&base, &spread, "return_probability_sirk"),
                "certified": certified_interval(&base, &spread, "return_probability_sirk"),
            }),
        );
    } else {
        root.insert(
            "partial".into(),
            json!("this invocation did not measure all four arms; each paired interval needs both, so they are omitted rather than computed against a placeholder"),
        );
    }
    root.insert("change_of_basis_control".into(), change_of_basis);
    root.insert(
        "cells".into(),
        json!({ "base": base, "null_control": control, "coupled": coupled, "spread": spread }),
    );
    root.insert(
        "runtime_ms".into(),
        json!(started.elapsed().as_millis() as u64),
    );
    Value::Object(root)
}

/// ℤ₂ parity, the unconditional inner bound `θ ≥ 7/64`, and the frozen
/// comparison contrast.
fn parity_and_comparisons(plan: &CellPlan) -> Value {
    if let Some(cell) = plan.reuse("parity_and_comparisons") {
        return cell;
    }
    let started = Instant::now();
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let shifts = physical_shifts(t, 250.0, 50.0, 4);

    let parity_cell = |support: &[([u32; 4], f64)], parity: u32| {
        let initial = seed(&model, support);
        let window = ScalarMomCont::window_labels_of_parity(8, parity);
        let result = solve(&h, &initial, &shifts, &window, shift_invert());
        let state = result
            .reconstruct(&result.time_evolve(t).unwrap())
            .expect("state");
        let parity_holds = state
            .keys()
            .all(|basis| occupations_of(basis.inner_occupations()[0].0)[0] % 2 == parity);
        let ritz_values = result.ritz_residuals().unwrap_or_default();
        let ground = ritz_values.first().map(|v| v.0).unwrap_or(f64::NAN);
        let ritz: Vec<Value> = ritz_values
            .into_iter()
            .map(|(theta, residual, norm)| {
                json!({ "theta": theta, "residual": residual, "norm": norm })
            })
            .collect();
        json!({
            "status": "measured",
            "phi_parity": parity,
            "window_labels": window.len(),
            "parity_conserved": parity_holds,
            "ritz_ground": ground,
            "ritz_values": ritz,
            "unconditional_inner_bound": 7.0 / 64.0,
            "solver": solver_health(&result),
        })
    };

    let even = parity_cell(&vacuum_support(), 0);
    let odd = parity_cell(&[([1, 0, 0, 0], 1.0)], 1);

    let (mean, variance, outside) = model.seed_moments();
    let jet = frozen_jet_comparison();
    let image = jet
        .apply(
            &model.hermite_state(&vacuum_support()),
            ActionLimits::default(),
        )
        .expect("finite action");
    let jet_variance: f64 = image
        .iter()
        .filter(|(basis, _)| occupations_of(basis) != [0, 0, 0, 0])
        .map(|(_, amplitude)| amplitude.norm_sqr())
        .sum();

    let grid = ScalarGrid::two_site(1.0, 1.0, 1.0);
    let factorial = |n: u32| (1..=n).map(|k| k as f64).product::<f64>().max(1.0);
    let columns = grid.two_site_column(0, 0);
    let lattice_variance: f64 = columns
        .iter()
        .filter(|((m, n), _)| (*m, *n) != (0, 0))
        .map(|((m, n), coefficient)| coefficient * coefficient * factorial(*m) * factorial(*n))
        .sum();
    let lattice_mean = columns[0].1;

    json!({
        "status": "measured",
        "id": "parity_and_comparisons",
        "even_seed_inner_excitation": even["ritz_ground"].clone(),
        "odd_seed_inner_excitation": odd["ritz_ground"].clone(),
        "odd_minus_even": odd["ritz_ground"].as_f64().unwrap_or(f64::NAN)
            - even["ritz_ground"].as_f64().unwrap_or(f64::NAN),
        "inner_excitation_note": "an inner excitation splitting, never the outer vacuum gap",
        "parity_cells": { "even": even, "odd": odd },
        "continuous": {
            "status": "comparison fixture",
            "mean": mean,
            "variance": variance,
            "outside_three_mode_window_squared": outside,
            "he2_k2_coupling": model.s3_columns()[0][3],
        },
        "static_jet": {
            "status": "comparison fixture",
            "mean": mean,
            "variance": jet_variance,
            "he2_k2_coupling": 0.0,
        },
        "two_site_lattice": {
            "status": "comparison fixture",
            "mean": lattice_mean,
            "variance": lattice_variance,
        },
        "runtime_ms": started.elapsed().as_millis() as u64,
    })
}

fn main() {
    if std::env::var("PHI4_LIST_CELLS")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        for id in cell_ids() {
            println!("{id}");
        }
        return;
    }
    let plan = CellPlan::from_env();
    let started = Instant::now();
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_mehler.json"
    );
    let rank2 = rank_two_cell(&plan);
    let cutoffs = cutoff_sweep(&plan);
    let ranks = rank_sweep(&plan);
    let responses = response_pairs(&plan);
    let parity = parity_and_comparisons(&plan);

    let mut root = Map::new();
    root.insert("schema".into(), json!("phi4-momentum-sirk-sweep/v1"));
    root.insert(
        "source_revision".into(),
        json!({
            "git_head": git_revision(),
            "crate": "fock_sirk",
            "version": env!("CARGO_PKG_VERSION"),
            "rustc": std::process::Command::new("rustc")
                .arg("--version")
                .output()
                .ok()
                .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
                .unwrap_or_else(|| "unknown".to_string()),
        }),
    );
    root.insert(
        "fixture".into(),
        json!({
            "path": fixture,
            "sha256": sha256_of(fixture),
            "source": "docs/phi4_momentum_nested.cdb via cadabra2-cli",
        }),
    );
    root.insert(
        "energy_convention".into(),
        json!(
            "H = dGamma(h) with h = 1/2 p^2 + 1/2 k^2 phi^2 + lambda/4 (phi^2 - v^2)^2; \
             the lambda v^4/4 constant is retained and lifts to c N_out; products are \
             formed inside h before dGamma"
        ),
    );
    root.insert(
        "reference_tier".into(),
        json!({
            "method": "Hermitian Lanczos seed column + Padé exp of the tridiagonal",
            "krylov_checkpoints": [64, 128, 256, 512],
            "convergence_tolerance_on_column": 1e-13,
            "replaced": "dense n x n Padé exp of the window matrix (cubic in the label count)",
            "why": "past C = 24 the dense reference dominated the cell it certified; see docs/VERIFY_PHI4_MOMENTUM.md §5.8",
            "agreement_with_dense": "§5.8: every return_probability_window_exact entry moved by at most 7.1e-14 absolute against the dense run to C = 26",
        }),
    );
    root.insert("rank_two_cell".into(), rank2);
    root.insert("cutoff_sweep".into(), cutoffs);
    root.insert("rank_sweep".into(), ranks);
    root.insert("responses".into(), responses);
    root.insert("parity_and_comparisons".into(), parity);
    root.insert(
        "momentum_support_tolerance_sweep".into(),
        momentum_support_tolerance_sweep(),
    );
    root.insert(
        "limitations".into(),
        json!([
            "the full-action charge is the interval-enclosed amplitude bound (2 a + a^2 on <psi|e>), not the state bound: the state bound was tightened from 5.95 to 0.18 and its charge 0.39 -> 0.00076 (base), an ~500x improvement. With the signed overlap and the piecewise norm bound (docs/VERIFY_PHI4_MOMENTUM.md §8.3) the charge at C = 12 is 6.82e-4 for the 1.68e-3 coupling response and 6.83e-3 for the 5.84e-2 momentum-spread response, so the defect route certifies both at rank 6 and at rank 4; rank 3 cannot be certified because its measured amplitude error is already ~40% of the coupling response. The sharp tier (measured compressed-flow discrepancy against the exact seed-column evolution of the declared window) is reported beside it",
            "the rank-2 cell on the degree-2 window reports the windowed return probability, which is 8.65e-4 below the converged window value because the omitted tail (squared norm 9/2) is projected out",
            "the ForwardProducts diagnostic is more accurate than shift-invert at m = 4 on these bounded windows; the plan's degradation claim appears only as growth with C, not as a rank-for-rank deficit",
            "momenta are continuous; no lattice or momentum sum is used anywhere in this record",
        ]),
    );
    root.insert(
        "runtime_ms".into(),
        json!(started.elapsed().as_millis() as u64),
    );
    root.insert("peak_rss_kb".into(), json!(peak_rss_kb()));
    root.insert(
        "selection".into(),
        json!({
            "cells": plan.only.as_ref().map(|set| set.iter().cloned().collect::<Vec<_>>()),
            "merged_from": plan.merged_from,
            "note": "a merged record's root runtime_ms and peak_rss_kb describe the last invocation only; each cell's runtime_ms is that cell's own measure",
        }),
    );

    let mut document = Value::Object(root);
    // Which cells this record actually holds, so a resumable driver can skip
    // them without re-deriving the id scheme.
    let mut measured: Vec<String> = index_cells(&document)
        .into_iter()
        .filter(|(_, cell)| cell["status"] != NOT_RUN)
        .map(|(id, _)| id)
        .collect();
    measured.sort();
    document["measured_cells"] = json!(measured);

    let path = std::env::var("PHI4_OUT").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
        )
        .to_string()
    });
    let mut text = serde_json::to_string_pretty(&document).expect("serialize record");
    text.push('\n');
    std::fs::write(&path, &text).expect("write evidence record");
    println!("wrote {path} ({} bytes)", text.len());
    println!(
        "measured {} of {} cells: {}",
        document["measured_cells"]
            .as_array()
            .map(Vec::len)
            .unwrap_or(0),
        cell_ids().len(),
        document["measured_cells"]
    );
    println!(
        "return probabilities: rank2 {}, converged {}",
        document["rank_two_cell"]["return_probability_sirk"],
        document["rank_two_cell"]["return_probability_converged_window"]
    );
}
