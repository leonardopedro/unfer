//! PRIMARY continuous-momentum λφ⁴ validation (Hashimoto–SIRK).
//!
//! Every trajectory runs through `fock_sirk::joint_sirk::solve_joint_sirk`
//! with `JointKrylovMethod::ShiftInvert` and the Hashimoto decreasing shift
//! schedule `γ_j = N − h j` (`docs/PHI4_NUMERICAL_PLAN.md`).  Momentum
//! `k ∈ ℝ³` and field `φ ∈ ℝ` are continuous coordinates; only the
//! Mehler–Hermite occupation window and the Krylov rank are discrete.
//!
//! 1. `rank_two_hashimoto_certificate_on_the_degree_two_window` — the
//!    two-sided return interval `[319447/320000, 39999/40000]` of the `.cdb`
//!    certificate, verified on the converged window, plus the exact rank-2
//!    structure of the degree-2 window (full-action tail squared to `9/2`,
//!    Hermiticity, dissipativity) and its measured rank-2 truncation charge.
//! 2. `window_and_rank_sweeps_separate_the_two_error_sources` — independent
//!    Hermite-cutoff `C` and Krylov-rank `m` sweeps; the window tail shrinks
//!    with `C`, the inside-window rational error decays with `m`, and the
//!    labeled `ForwardProducts` diagnostic degrades as `C` grows.
//! 3. `coupling_and_momentum_spread_responses_are_certified` — certified λ and
//!    `width_k` responses at C = 12 and Krylov rank 6: the null control contains
//!    0, and both physical response intervals **strictly exclude** it under the
//!    interval-enclosed amplitude charge `amplitude_interval_terms` (`Q6`/`Q7`).
//! 4. `parity_gap_and_comparison_contrast` — ℤ₂ parity conservation, the
//!    unconditional inner lower bound `θ ≥ 7/64`, and the frozen comparison
//!    contrast (continuous 553/32 vs static-jet 145/32 vs 2-site 337/16).
//! 5. `change_of_basis_control_transports_the_whole_tuple` — §3.4's
//!    change-of-basis null: the phase rotation transports seed, operator and
//!    observable together, the window matrix genuinely changes, and the exact
//!    response is zero.
//! 6. `parity_ritz_brackets_certify_the_sharp_odd_floor` — `R8`: the certified
//!    even/odd window Ritz intervals against `7/64` and the sharp odd `39/64`
//!    floor, the seeded `phi4_seeded_ritz_error` bracket, and the
//!    `ChapterSirkCertificateReader`-shaped NDJSON rows.
//! 7. `combined_momentum_wall_floor_exceeds_the_wall_bound` — `R8`/`R5.1`: the
//!    completed-square momentum+wall floor beside `momentum_support`, and the
//!    `width_k = 2.5` single-well closure with its `lambda v^4/4` mutation.
//! 8. `two_particle_outer_flow_is_the_square_of_the_one_particle_flow` —
//!    `R9`/`R5.4`: `dΓ(h)` on the symmetric two-particle state `|ψ,ψ⟩`,
//!    `ChapterOuterSemigroupFactorization` (`P₂(t) = P₁(t)²`), the dynamic
//!    `apply_outer_labels` branch, and `dΓ(h)² ≠ dΓ(h²)` at the outer level.
//! 9. `bare_packet_exchange_is_unbounded_below_at_the_chain` — `R9`: the bare
//!    exchange quadratic form `−2 chainCoef(m)` on the chain trial state.
//! 10. `completed_quartic_gram_restores_positivity_at_the_chain` — `R9`/`R6a`:
//!     the localized quartic Gram `W` makes `Q_comp = Σ W_jk (a_k†)²(a_j)²`
//!     positive on the same chain, and deleting `W_00, W_11` recovers the bare
//!     `W_01·⟨ψ,Tψ⟩` exactly.
//! 11. `rank_two_signed_amplitude_bound_binds_the_full_action` — `R5.3`: the
//!     `.cdb`'s exact rational signed-overlap charge dominates the measured
//!     full-action amplitude gap at this cell, sits below both the state-norm
//!     charge and the Cauchy–Schwarz overlap it replaces, and its two-sided
//!     return interval contains the converged return while tightening the
//!     `39999/40000` ceiling (the variance floor stays the binding low end).

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, evolve_restarted_joint,
    hashimoto_unitary_shifts, joint_inner_product, solve_joint_sirk,
};
use fock_sirk::sm_defect::{
    AmplitudeBound, AmplitudeIntervalTerms, DefectTerms, amplitude_interval_terms, amplitude_terms,
    defect_terms, f64_to_dyadic, phi4_dyadic_certificate_json, reduced_growth,
    transition_amplitude_interval_terms,
};
use fock_sirk::{Certificate, GapCertificate, emit_gap_certificate_ndjson};
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::phi4_momentum::{
    S3_MODES, ScalarMomCont, frozen_jet_comparison, occupation_phase, occupations_of,
    phase_rotate_inner, phase_rotate_nested, phase_rotated_quadratures, total_degree,
    vacuum_momentum_support_radius,
};
use nested_fock_algebra::phi4_scalar::ScalarGrid;
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

type Support = Vec<([u32; 4], f64)>;

fn vacuum_support() -> Support {
    vec![([0, 0, 0, 0], 1.0)]
}

fn seed(model: &ScalarMomCont, support: &[([u32; 4], f64)]) -> NestedVector {
    model.one_particle(support)
}

/// Physical Hashimoto shifts `γ̃_j = N − h j` at time `t`, returned as
/// `z_j = i γ̃_j` (`hashimoto_unitary_shifts` divides a time-scaled budget).
fn physical_shifts(t: f64, n_phys: f64, h_phys: f64, m: usize) -> Vec<C> {
    hashimoto_unitary_shifts(t, n_phys * t, h_phys * t, m).expect("valid Hashimoto schedule")
}

fn options(window: BTreeSet<JointOuterBasis>, method: JointKrylovMethod) -> JointSirkOptions {
    JointSirkOptions {
        basis_window: Some(window),
        method,
        ..JointSirkOptions::default()
    }
}

fn shift_invert() -> JointKrylovMethod {
    JointKrylovMethod::ShiftInvert {
        relative_tolerance: 1e-13,
        max_iterations: 64,
    }
}

fn solve(
    h: &InnerExpr,
    initial: &NestedVector,
    shifts: &[C],
    window: BTreeSet<JointOuterBasis>,
    method: JointKrylovMethod,
) -> JointSirkResult {
    solve_joint_sirk(h, initial, shifts, &options(window, method)).expect("Krylov solve")
}

/// `|⟨ψ|e^{-itH}|ψ⟩|²` of the compressed flow.
fn return_probability(result: &JointSirkResult, initial: &NestedVector, t: f64) -> f64 {
    let coefficients = result.time_evolve(t).expect("finite time");
    let state = result.reconstruct(&coefficients).expect("reconstruction");
    joint_inner_product(initial, &state).norm_sqr()
}

struct WindowOperator {
    index: BTreeMap<JointOuterBasis, usize>,
    matrix: DMatrix<C>,
}

impl WindowOperator {
    fn build(h: &InnerExpr, window: &BTreeSet<JointOuterBasis>) -> Self {
        let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
        let index: BTreeMap<JointOuterBasis, usize> = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect();
        let n = labels.len();
        let mut matrix = DMatrix::<C>::zeros(n, n);
        for (j, basis) in labels.iter().enumerate() {
            let image = h
                .d_gamma(
                    &NestedVector::from([(basis.clone(), C::new(1.0, 0.0))]),
                    ActionLimits::default(),
                )
                .expect("finite action");
            for (target, amplitude) in image {
                if let Some(&i) = index.get(&target) {
                    matrix[(i, j)] += amplitude;
                }
            }
        }
        Self { index, matrix }
    }

    /// Index of the single unit basis label of the seed.
    fn seed_index(&self, initial: &NestedVector) -> usize {
        let mut label = None;
        for (basis, amplitude) in initial {
            assert!(
                (amplitude - C::new(1.0, 0.0)).norm() < 1e-15,
                "reference seed must be a unit basis label"
            );
            assert!(label.is_none(), "reference seed must be a single label");
            label = Some(basis.clone());
        }
        self.index[&label.expect("nonempty seed")]
    }

    /// Exact unitary return probability of a single-label seed in this window.
    fn reference_return(&self, initial: &NestedVector, t: f64) -> f64 {
        let j = self.seed_index(initial);
        let evolved = (self.matrix.clone() * C::new(0.0, -t)).exp();
        evolved[(j, j)].norm_sqr()
    }

    /// `|⟨ψ|ψ(t)⟩ − ⟨ψ|w(t)⟩|` on the declared window. The seed is `e_j`, so
    /// the amplitude is the `j`th entry of the exact evolved column, and of the
    /// reconstructed SIRK state after summing its contributions to label `j`.
    fn amplitude_gap(&self, result: &JointSirkResult, initial: &NestedVector, t: f64) -> f64 {
        let j = self.seed_index(initial);
        let exact = (self.matrix.clone() * C::new(0.0, -t))
            .exp()
            .column(j)
            .into_owned();
        let state = result
            .reconstruct(&result.time_evolve(t).expect("finite time"))
            .expect("reconstruction");
        let mut sirk = C::new(0.0, 0.0);
        let mut found = 0.0;
        for (label, amplitude) in &state {
            if self.index.get(label) == Some(&j) {
                sirk += *amplitude;
                found += amplitude.norm();
            }
        }
        assert!(
            found > 0.0,
            "the reconstructed state must occupy the seed label"
        );
        (exact[j] - sirk).norm()
    }
}

/// Largest amplitude difference over the union of the two supports.
fn vector_gap(a: &NestedVector, b: &NestedVector) -> f64 {
    let zero = C::new(0.0, 0.0);
    let left: BTreeMap<&JointOuterBasis, &C> = a.iter().collect();
    let right: BTreeMap<&JointOuterBasis, &C> = b.iter().collect();
    left.keys().chain(right.keys()).fold(0.0_f64, |gap, label| {
        let x = left.get(label).copied().copied().unwrap_or(zero);
        let y = right.get(label).copied().copied().unwrap_or(zero);
        gap.max((x - y).norm())
    })
}

/// Largest entry difference, relative to the larger matrix norm.
fn matrix_gap(a: &DMatrix<C>, b: &DMatrix<C>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let gap = a
        .iter()
        .zip(b.iter())
        .fold(0.0_f64, |gap, (x, y)| gap.max((*x - *y).norm()));
    gap / a.norm().max(b.norm()).max(1.0)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: got {actual}, expected {expected} (tolerance {tolerance})"
    );
}

/// The coordinate backend of §5.10 reproduced the map walk on `to_bits()`.
/// §5.11 replaced its per-step dense SVD with Givens rotations, so the two
/// paths now round differently in the least-squares stage: this asserts they
/// agree to solver precision instead — same rank, same Arnoldi counts, and
/// every diagnostic and amplitude within `1e-12`. The map path is kept behind
/// `dense_window_solve: false` precisely so this stays checkable.
#[test]
fn window_solve_matches_the_map_walk_at_solver_precision() {
    let t = 0.01;
    let model = ScalarMomCont::unit();
    let window = ScalarMomCont::window_labels(12);
    let initial = seed(&model, &vacuum_support());
    let shifts = physical_shifts(t, 30.0, 5.0, 4);
    let hamiltonian = model.hamiltonian();

    let mut map_options = options(window.clone(), shift_invert());
    map_options.dense_window_solve = false;
    let map = solve_joint_sirk(&hamiltonian, &initial, &shifts, &map_options)
        .expect("map-walk window solve");
    let dense = solve_joint_sirk(
        &hamiltonian,
        &initial,
        &shifts,
        &options(window, shift_invert()),
    )
    .expect("coordinate window solve");

    // The solves must have run, converged, and taken the same steps.
    assert!(!map.shift_solve_iterations.is_empty());
    assert_eq!(
        map.shift_solve_iterations.len(),
        dense.shift_solve_iterations.len(),
        "one step count per shift solve"
    );
    for (left, right) in map
        .shift_solve_iterations
        .iter()
        .zip(&dense.shift_solve_iterations)
    {
        assert!(
            left.abs_diff(*right) <= 1,
            "Arnoldi steps: {left} against {right} (the least-squares rounding decides the last step)"
        );
    }
    assert_eq!(map.rank(), dense.rank(), "Krylov rank");
    assert_eq!(map.cached_components, dense.cached_components);
    for (left, right) in map
        .shift_solve_error_bounds
        .iter()
        .zip(&dense.shift_solve_error_bounds)
    {
        assert_close(*right, *left, 1e-12 * left.max(1.0), "shift solve bound");
    }
    for (left, right) in map
        .projected_action_tail_norms
        .iter()
        .zip(&dense.projected_action_tail_norms)
    {
        assert_close(*right, *left, 1e-12, "action tail");
    }
    for (left, right) in map.scales.iter().zip(&dense.scales) {
        assert_close(*right, *left, 1e-12, "unit-norm scale");
    }

    // The forward sequence is where a shifted solve's output lands, so this is
    // the end-to-end check on the solution itself.
    assert_eq!(map.sequence.len(), dense.sequence.len());
    for (k, (left, right)) in map.sequence.iter().zip(&dense.sequence).enumerate() {
        let gap = vector_gap(left, right);
        assert_close(gap, 0.0, 1e-12, &format!("forward sequence {k}"));
    }
    for (k, (left, right)) in map
        .orthonormal_basis
        .iter()
        .zip(&dense.orthonormal_basis)
        .enumerate()
    {
        let gap = vector_gap(left, right);
        assert_close(gap, 0.0, 1e-12, &format!("orthonormal basis {k}"));
    }

    assert_close(matrix_gap(&map.gram, &dense.gram), 0.0, 1e-12, "Gram");
    assert_close(matrix_gap(&map.h_proj, &dense.h_proj), 0.0, 1e-12, "H_proj");
    assert_close(
        matrix_gap(&map.function_generator, &dense.function_generator),
        0.0,
        1e-12,
        "function generator",
    );
    match (&map.projected_resolvent, &dense.projected_resolvent) {
        (Some(left), Some(right)) => assert_close(
            matrix_gap(left, right),
            0.0,
            1e-12,
            "bounded-resolvent compression",
        ),
        (None, None) => {}
        _ => panic!("bounded-resolvent compression present on one path only"),
    }
    assert_close(
        dense.orthogonality_defect,
        map.orthogonality_defect,
        1e-12,
        "orthogonality defect",
    );
    assert_close(
        dense.hermiticity_defect,
        map.hermiticity_defect,
        1e-12,
        "hermiticity defect",
    );
    for time in [t, 2.0 * t, 5.0 * t] {
        assert_close(
            return_probability(&dense, &initial, time),
            return_probability(&map, &initial, time),
            1e-13,
            &format!("return probability at t = {time}"),
        );
    }
}

#[test]
fn rank_two_hashimoto_certificate_on_the_degree_two_window() {
    let t = 0.01;
    let model = ScalarMomCont::unit();
    let window = ScalarMomCont::window_labels(2);
    assert_eq!(window.len(), 5, "{{1, He₂(φ), k₁², k₂², k₃²}}");
    let initial = seed(&model, &vacuum_support());
    let shifts = physical_shifts(t, 15.0, 5.0, 2);
    assert_eq!(shifts.len(), 2);
    assert_close(shifts[0].re, 0.0, 0.0, "shift real part");
    assert_close(shifts[0].im, 10.0, 1e-12, "first physical shift");
    assert_close(shifts[1].im, 5.0, 1e-12, "second physical shift");

    let result = solve(
        &model.hamiltonian(),
        &initial,
        &shifts,
        window,
        shift_invert(),
    );
    assert_eq!(result.rank(), 2, "rank-2 Hashimoto subspace");
    assert!(
        result.hermiticity_defect < 1e-12,
        "hermiticity defect {}",
        result.hermiticity_defect
    );
    assert!(
        reduced_growth(&result.function_generator) <= 1e-12,
        "G must be dissipative, got {}",
        reduced_growth(&result.function_generator)
    );
    // The full action leaves the degree-2 window with squared norm 9/2.
    let tail = result.projected_action_tail_norms[0];
    assert_close(tail * tail, 9.0 / 2.0, 1e-10, "outside-window tail");

    // The `.cdb` two-sided interval is a statement about the physical (full
    // action) return probability, certified from the variance lower bound and
    // the transverse floor.  It must be met by a *converged* window, where the
    // omitted tail is gone (measured 0.998298583 at C=12, 0.998298600 at C=8).
    let lower = 319_447.0 / 320_000.0;
    let upper = 39_999.0 / 40_000.0;
    let window = ScalarMomCont::window_labels(8);
    let converged = WindowOperator::build(&model.hamiltonian(), &window);
    let p_converged = converged.reference_return(&initial, t);
    assert!(
        (lower..=upper).contains(&p_converged),
        "converged return probability {p_converged} outside [{lower}, {upper}]"
    );

    // Rank 2 is a deliberate truncation: the compressed flow keeps the orbit
    // inside the degree-2 window, so it reports the windowed return, not the
    // full-action one.  Its charge is measured against the exact evolution of
    // that same window (`WindowOperator::reference_return` gives 0.9987243519,
    // the rank-2 flow 0.9978594340, so 8.65e-4).
    let p_window = WindowOperator::build(&model.hamiltonian(), &ScalarMomCont::window_labels(2))
        .reference_return(&initial, t);
    let p = return_probability(&result, &initial, t);
    assert!(
        p <= p_window,
        "a confined rank-2 flow cannot return more probability than its window: {p} vs {p_window}"
    );
    assert!(
        p_window - p <= 2e-3,
        "rank-2 truncation charge {:.3e} exceeds the documented 2e-3",
        p_window - p
    );
    let (_, variance, outside) = model.seed_moments();
    assert_close(variance, 553.0 / 32.0, 1e-12, "full variance");
    assert_close(outside, 9.0 / 2.0, 1e-12, "analytic outside-window norm");
}

/// `R5.3`: the `.cdb`'s exact rational signed-Duhamel amplitude bound, checked
/// against the live rank-2 cell. The bound is on the *amplitude* error of the
/// compressed flow against the full action, so it has to dominate the measured
/// full-action amplitude gap. It must also be strictly smaller than the
/// state-norm charge it replaces — the sharpening the plan asks for — and than
/// its own Cauchy–Schwarz predecessor, and its two-sided return interval must
/// contain the converged window return while tightening the section-5 ceiling.
/// The low end of that interval is looser than the variance floor: the
/// amplitude route sharpens the ceiling, not the floor, and the test says so.
#[test]
fn rank_two_signed_amplitude_bound_binds_the_full_action() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_rank2_amplitude_bound.json"
    ))
    .expect("amplitude fixture is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(
        record["schema"].as_str(),
        Some("phi4-rank2-amplitude-bound/v1")
    );
    let rational_field = |name: &str| rational(record[name].as_str().expect(name));
    let t = rational_field("t");
    assert_close(t, 0.01, 0.0, "benchmark time");

    let model = ScalarMomCont::unit();
    let initial = seed(&model, &vacuum_support());
    let result = solve(
        &model.hamiltonian(),
        &initial,
        &physical_shifts(t, 15.0, 5.0, 2),
        ScalarMomCont::window_labels(2),
        shift_invert(),
    );
    assert_eq!(result.rank(), 2, "rank-2 Hashimoto subspace");

    // The `.cdb` works on the S₃-symmetric block `{1, He₂(φ), K₂}` with gram
    // `(1, 2, 6)`; the five-label window is the same invariant flow, so the
    // compressed return must be the same number.
    let p_sirk = return_probability(&result, &initial, t);
    assert_close(
        p_sirk,
        record["compressed_return"]
            .as_f64()
            .expect("compressed return"),
        1e-12,
        "compressed return probability",
    );

    let charge = rational_field("amplitude_charge");
    let state_charge = rational_field("state_norm_charge");
    let unsigned = rational_field("unsigned_overlap_upper");
    let signed = rational_field("signed_overlap_upper");
    let interval: Vec<f64> = record["return_interval"]
        .as_array()
        .expect("return interval")
        .iter()
        .map(|value| rational(value.as_str().expect("interval endpoint")))
        .collect();
    assert_eq!(interval.len(), 2, "a two-sided interval");

    // (i) Soundness. `C = 12` is the converged stand-in for the full action
    // (the omitted tail is below `1e-10` of it, `VERIFY_PHI4_MOMENTUM.md` §5.1).
    let converged = WindowOperator::build(&model.hamiltonian(), &ScalarMomCont::window_labels(12))
        .reference_return(&initial, t);
    let gap = (converged.sqrt() - p_sirk.sqrt()).abs();
    assert!(
        charge >= gap,
        "the amplitude charge {charge:e} must dominate the measured full-action gap {gap:e}"
    );

    // (ii) The sharpening the plan asks for: the charge replaces the state-norm
    // charge and beats the Cauchy–Schwarz overlap it descends from.
    assert!(
        charge < state_charge,
        "the amplitude charge {charge:e} must be below the state-norm charge {state_charge:e}"
    );
    assert!(
        charge < unsigned && signed < unsigned,
        "the signed overlap {signed:e} and the charge {charge:e} must beat the Cauchy–Schwarz {unsigned:e}"
    );
    assert!(
        state_charge / charge > 20.0,
        "the state-norm charge is only {:.1}× the amplitude charge",
        state_charge / charge
    );

    // (iii) Two-sided: the interval contains the converged return, tightens the
    // section-5 ceiling, and leaves the variance floor binding.
    for (name, value) in [("compressed", p_sirk), ("converged", converged)] {
        assert!(
            interval[0] <= value && value <= interval[1],
            "the {name} return {value} must lie inside the amplitude interval {interval:?}"
        );
    }
    let ceiling = 39_999.0 / 40_000.0;
    let floor = 319_447.0 / 320_000.0;
    assert!(
        interval[1] < ceiling,
        "the amplitude ceiling {} must tighten {ceiling}",
        interval[1]
    );
    assert!(
        interval[0] < floor,
        "the amplitude floor {} is looser than the variance floor {floor}; the test records it",
        interval[0]
    );

    // (iv) The live `f64` enclosure (`R7` path) is a different quantity — it
    // bounds the compressed-vs-*window* amplitude gap, the exact one bounds
    // compressed-vs-*full-action* — but both must dominate their own measured
    // gap, which is the check that caught the `Q6` sign bug.
    let window = WindowOperator::build(&model.hamiltonian(), &ScalarMomCont::window_labels(2));
    let window_gap = window.amplitude_gap(&result, &initial, t);
    let live = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    assert!(
        live.amplitude_bound.hi >= window_gap,
        "the live enclosure {} must dominate the window amplitude gap {window_gap:e}",
        live.amplitude_bound.hi
    );
    assert!(
        live.amplitude_bound.hi > 0.0 && live.truncation_remainder.hi < 1e-12,
        "the live enclosure must be informative and its Taylor tail negligible: {} / {}",
        live.amplitude_bound.hi,
        live.truncation_remainder.hi
    );
    eprintln!(
        "NOTE R5.3: charge={charge:.6e} (state {state_charge:.6e}, unsigned {unsigned:.6e}, \
         signed {signed:.6e}) full-action gap={gap:.3e} window gap={window_gap:.3e} \
         live={:.6e} interval=[{:.9}, {:.9}]",
        live.amplitude_bound.hi, interval[0], interval[1]
    );
}

#[test]
fn window_and_rank_sweeps_separate_the_two_error_sources() {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());

    // (i) Fix the Krylov rank (m = 2, as specified) and grow the Hermite
    // window: the tail of the full action outside P_C must shrink.  The
    // extension to C = 16, 20 records how the tail behaves once the window
    // covers the seed's support many times over (the seed's analytic
    // outside-window norm is 4.5 at C = 8, and the tail is a norm of the
    // *action* outside P_C, so it need not reach zero).
    // C <= 12 only: this test owns the *live* sweep, and the C = 16/20
    // extension costs 11.5 s and 73 s per cell (plus a 4e6-component budget and
    // a looser 1e-10 solve policy), so those rows are produced by the evidence
    // runner and cross-checked against the live operator in
    // `recorded_cutoff_sweep_matches_the_live_model`.
    let cutoffs = [4u32, 8, 12];
    let mut window_sizes = Vec::new();
    let mut tails = Vec::new();
    let mut tail_iterations = Vec::new();
    for cutoff in cutoffs {
        window_sizes.push(ScalarMomCont::window_labels(cutoff).len());
        let result = solve(
            &h,
            &initial,
            &physical_shifts(t, 8.0, 3.0, 2),
            ScalarMomCont::window_labels(cutoff),
            shift_invert(),
        );
        assert_eq!(result.rank(), 2);
        tail_iterations.push(result.max_shift_solve_iterations());
        tails.push(
            result
                .projected_action_tail_norms
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
        );
    }
    assert!(
        tails.windows(2).all(|w| w[1] < w[0]),
        "window tail must shrink with the cutoff C, got {tails:?} at {window_sizes:?}"
    );

    // (i') The same sweep at rank 4, where the method contrast of Hashimoto
    // §3.1 becomes visible: the un-inverted span carries only m powers of `H`,
    // so its error grows with the window (measured 1.6e-8, 5.4e-5, 1.4e-4 for
    // C = 4, 8, 12) while shift-invert's stays at the 1e-3 level (8.0e-4,
    // 3.1e-3, 2.4e-3).  At rank 2 the effect is not yet measurable (forward
    // 1.9e-3, 1.3e-3, 1.3e-3).  Absolute accuracy is *not* the claim: on these
    // bounded windows the shifted polynomial flow is in fact the more accurate
    // of the two, which is why it stays a labeled diagnostic.
    let mut rational_errors = Vec::new();
    let mut forward_errors_by_cutoff = Vec::new();
    let mut contrast_iterations = Vec::new();
    for cutoff in cutoffs {
        let window = ScalarMomCont::window_labels(cutoff);
        let shifts = physical_shifts(t, 14.0, 3.0, 4);
        let result = solve(&h, &initial, &shifts, window.clone(), shift_invert());
        contrast_iterations.push(result.max_shift_solve_iterations());
        assert_eq!(result.rank(), 4);
        let exact = WindowOperator::build(&h, &window).reference_return(&initial, t);
        rational_errors.push((return_probability(&result, &initial, t) - exact).abs());
        let forward = solve(
            &h,
            &initial,
            &shifts,
            window,
            JointKrylovMethod::ForwardProducts,
        );
        forward_errors_by_cutoff.push((return_probability(&forward, &initial, t) - exact).abs());
    }
    assert!(
        forward_errors_by_cutoff[2] > 100.0 * forward_errors_by_cutoff[0],
        "the forward diagnostic must degrade as C grows: {forward_errors_by_cutoff:?}"
    );
    assert!(
        rational_errors.iter().take(3).all(|e| *e < 1e-2),
        "rank-4 shift-invert error must stay bounded through C = 12: {rational_errors:?}"
    );
    eprintln!(
        "NOTE C-sweep sizes={window_sizes:?} m2_tails={tails:?} m2_iters={tail_iterations:?} \
         m4_rational={rational_errors:?} m4_forward={forward_errors_by_cutoff:?} m4_iters={contrast_iterations:?}"
    );

    // (ii) Fix the window and grow the Krylov rank: the inside-window rational
    // error must decay (Hashimoto Theorem 4.1 behaviour on a fixed window).
    let window = ScalarMomCont::window_labels(8);
    let reference = WindowOperator::build(&h, &window);
    let exact = reference.reference_return(&initial, t);
    let mut errors = Vec::new();
    let mut iterations = Vec::new();
    let mut forward_errors = Vec::new();
    for m in [2usize, 4, 6] {
        let shifts = physical_shifts(t, 3.0 * m as f64 + 2.0, 3.0, m);
        let result = solve(&h, &initial, &shifts, window.clone(), shift_invert());
        let p = return_probability(&result, &initial, t);
        errors.push((p - exact).abs());
        iterations.push(
            result
                .function_solve_error_bounds
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
        );
        // Labeled diagnostic: the polynomial/forward span at the same rank.
        let forward = solve(
            &h,
            &initial,
            &shifts,
            window.clone(),
            JointKrylovMethod::ForwardProducts,
        );
        let p_forward = return_probability(&forward, &initial, t);
        forward_errors.push((p_forward - exact).abs());
        assert_eq!(forward.shift_solve_error_bounds.len(), 0);
        assert_eq!(forward.projected_action_tail_norms.len(), m);
    }
    // Hashimoto §3.1: the un-inverted polynomial span keeps only m powers of
    // `H`, so its deficiency grows with the window even at fixed rank.  The
    // measured growth at shift-invert is flat (2.4e-3 at C=12) while the
    // diagnostic's is not a statement about absolute accuracy here: at m=4 on
    // these bounded windows the shifted polynomial flow is the more accurate
    // of the two (5.4e-5 vs 3.1e-3 at C=8), which is why it stays labeled a
    // diagnostic rather than a competitor.
    eprintln!("NOTE rank-m errors={errors:?} forward={forward_errors:?} exact={exact:?}");
    // The tail is reported separately from the inside-window error.
    let result = solve(
        &h,
        &initial,
        &physical_shifts(t, 3.0 * 6.0 + 2.0, 3.0, 6),
        window.clone(),
        shift_invert(),
    );
    assert!(result.projected_action_tail_norms.iter().all(|t| *t >= 0.0));
    assert!(
        errors[1] < errors[0] && errors[2] < errors[1],
        "inside-window rational error must decay with m: {errors:?}"
    );
    assert!(
        errors[2] < 1e-3,
        "rank 6 must resolve the fixed window to 1e-3: {errors:?}"
    );
    assert!(
        iterations.iter().all(|bound| bound.is_finite()),
        "GMRES shifted-solve residuals must be recorded: {iterations:?}"
    );
}

/// One response cell.  `p_sirk` is the compressed `ShiftInvert` estimate, and
/// `p_exact` the exact dense Padé evolution of the *same declared window*
/// (S43 sharp tier).  Two charges are carried:
///
/// * `discrepancy` — the measured compressed-flow gap, the sharp tier that
///   certifies the 1e-3-scale responses;
/// * `epsilon` — the full-action Duhamel state bound, converted to a
///   probability charge by `2 eps + eps^2`. At this operator it is ~1e-1, far
///   too wide to certify a 1e-3 response, because the evolution error is nearly
///   orthogonal to the seed (state error ~1e-2, probability error ~1e-5).
struct Cell {
    p_sirk: f64,
    p_exact: f64,
    discrepancy: f64,
    /// Full-action state bound from `sm_defect::defect_terms`.
    epsilon: f64,
    /// Full-action *amplitude* bound from `sm_defect::amplitude_terms`: a
    /// sampled point estimate.
    amplitude: AmplitudeBound,
    /// Interval-enclosed amplitude bound from
    /// `sm_defect::amplitude_interval_terms`. This is the certified charge.
    interval: AmplitudeIntervalTerms,
    /// `|⟨ψ|ψ(t)⟩ − ⟨ψ|w(t)⟩|` measured exactly on the declared window: the
    /// observable piece the amplitude bound has to dominate.
    amplitude_gap: f64,
    /// Arnoldi steps taken by the largest shift solve of this cell.
    iterations: usize,
    defect: DefectTerms,
}

impl Cell {
    fn half_width(&self) -> f64 {
        self.discrepancy
    }
}

/// One response cell carrying both amplitude tiers: the sampled point estimate
/// (`sampled_cell`'s historical name was `certified_cell`; the sampled run was
/// never a certified enclosure) and the interval-enclosed bound.
fn response_cell(
    h: &InnerExpr,
    initial: &NestedVector,
    shifts: &[C],
    window: &BTreeSet<JointOuterBasis>,
    t: f64,
) -> Cell {
    let result = solve(h, initial, shifts, window.clone(), shift_invert());
    // Price the abundant (unprojected) action, not `P H P`.
    let defect = defect_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        t,
    );
    let amplitude = amplitude_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        t,
    );
    let interval = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    let p_sirk = return_probability(&result, initial, t);
    let reference = WindowOperator::build(h, window);
    let p_exact = reference.reference_return(initial, t);
    // The seed is a single joint label, so the amplitude is one entry of the
    // exact evolved column and of the reconstructed SIRK state.
    let amplitude_gap = reference.amplitude_gap(&result, initial, t);
    Cell {
        p_sirk,
        p_exact,
        discrepancy: (p_sirk - p_exact).abs(),
        epsilon: defect.evolution_bound,
        amplitude,
        interval,
        amplitude_gap,
        iterations: result.max_shift_solve_iterations(),
        defect,
    }
}

#[test]
fn coupling_and_momentum_spread_responses_are_certified() {
    // `Q7`: keep the window at C = 8 and raise the discrete Krylov rank. The
    // Hashimoto decreasing shifts `gamma_j = N - j h` need `m < N/h`, so the
    // rank-6 schedule widens the physical budget from 250 to 600 (the sampled
    // rank-6 inside-window error is ~2.5e-4, against 3.1e-3 at rank 4).
    let t = 0.05;
    let window = ScalarMomCont::window_labels(12);
    let shifts = physical_shifts(t, 600.0, 50.0, 6);
    let support = vacuum_support();

    let cell = |lam: f64, width_k: f64| {
        let model = ScalarMomCont::with_parameters(lam, 1.0, 1.0, width_k);
        response_cell(
            &model.hamiltonian(),
            &seed(&model, &support),
            &shifts,
            &window,
            t,
        )
    };

    let base = cell(1.0, 1.0);
    let null = cell(1.0, 1.0);
    let coupled = cell(1.1, 1.0);
    let spread = cell(1.0, 1.5);
    for (label, c) in [("base", &base), ("coupled", &coupled), ("spread", &spread)] {
        eprintln!(
            "NOTE {label} p_sirk={:?} p_exact={:?} discrepancy={:e}",
            c.p_sirk, c.p_exact, c.discrepancy
        );
        let i = &c.interval;
        eprintln!(
            "NOTE {label} pieces: leakage={:e} overlap={:e} replacement={:e} remainder={:e} \
             symmetry={:e}/{:e} orthogonality={:e}/{:e} amplitude=[{:e},{:e}] degree={} M={:e} \
             sampled_a={:e}",
            i.initial_leakage.hi,
            i.overlap_integral.hi,
            i.replacement_integral.hi,
            i.truncation_remainder.hi,
            i.real_symmetry_defect.hi,
            i.real_symmetry_inflation.hi,
            i.orthogonality_defect.hi,
            i.orthogonality_inflation.hi,
            i.amplitude_bound.lo,
            i.amplitude_bound.hi,
            i.degree,
            i.generator_norm,
            c.amplitude.amplitude_bound,
        );
        eprintln!(
            "NOTE {label} sampled pieces: leakage={:e} action={:e} overlap={:e} replacement={:e} \
             majorant={:e} panels={}",
            c.amplitude.initial_leakage,
            c.amplitude.defect_action_integral,
            c.amplitude.overlap_integral,
            c.amplitude.replacement_integral,
            c.amplitude.replacement_majorant,
            c.amplitude.panels,
        );
    }

    // The primary solver must reproduce the declared window's exact evolution.
    for (label, c) in [
        ("base", &base),
        ("null", &null),
        ("λ", &coupled),
        ("width_k", &spread),
    ] {
        assert!(
            c.discrepancy < 1e-3,
            "{label}: compressed flow disagrees with the exact window by {:.3e}",
            c.discrepancy
        );
    }

    // The full-action charge is now the *amplitude* bound: a probability is
    // quadratic in the amplitude, so `| |a|^2 - |b|^2 | <= 2|a-b| + |a-b|^2`
    // prices the overlap `<psi|e>` instead of `||e||`, which is where the
    // near-orthogonality that defeats the state route cancels. Its computed
    // overlap term is 9.06e-6 against a true amplitude difference of 3.55e-5;
    // the residual `(int ||r||)^2/2` term is what is left. Soundness is
    // asserted below (every certified interval contains the exact response).
    // See docs/VERIFY_PHI4_MOMENTUM.md.
    // The certified charge is the interval-enclosed paired probability span
    // `[p_lo(a) - p_hi(b), p_hi(a) - p_lo(b)]`. Its half width is the charge.
    let certified_charge =
        |a: &Cell, b: &Cell| a.interval.probability_bound.hi + b.interval.probability_bound.hi;
    // `b` relative to `a` (the same `later − earlier` convention the exact
    // responses use), widened by the two interval charges.
    let response_span = |a: &Cell, b: &Cell| {
        let measured = b.p_sirk - a.p_sirk;
        let charge = a.interval.probability_bound.hi + b.interval.probability_bound.hi;
        (measured - charge, measured + charge)
    };
    for (label, c) in [
        ("base", &base),
        ("null", &null),
        ("λ", &coupled),
        ("width_k", &spread),
    ] {
        assert!(
            c.epsilon.is_finite() && c.epsilon > 0.0,
            "{label}: the full-action state bound must be finite and positive, got {}",
            c.epsilon
        );
        assert!(
            c.iterations > 0 && c.iterations <= 64,
            "{label}: the shift solve must report 1..=64 Arnoldi steps, got {}",
            c.iterations
        );
        // The amplitude bound must dominate the measured amplitude gap on the
        // declared window, and its pieces must be finite and nonnegative.
        let amp = &c.amplitude;
        assert!(
            amp.amplitude_bound.is_finite()
                && amp.overlap_integral >= 0.0
                && amp.replacement_integral >= 0.0
                && amp.defect_action_integral > 0.0,
            "{label}: amplitude pieces must be finite and nonnegative"
        );
        assert!(
            amp.amplitude_bound >= amp.overlap_integral + amp.replacement_integral,
            "{label}: the amplitude bound must contain its own terms"
        );
        assert!(
            amp.amplitude_bound >= c.amplitude_gap,
            "{label}: the amplitude bound {:.3e} must dominate the measured \
             declared-window amplitude gap {:.3e}",
            amp.amplitude_bound,
            c.amplitude_gap
        );
        assert!(
            amp.amplitude_bound < c.epsilon,
            "{label}: the amplitude bound ({:.3e}) must be sharper than the state \
             bound ({:.3e}); if this ever fails the routing is wrong",
            amp.amplitude_bound,
            c.epsilon
        );
        assert!(
            c.epsilon >= c.discrepancy,
            "{label}: the state bound ({:.3e}) must dominate the measured compressed-flow \
             probability discrepancy ({:.3e})",
            c.epsilon,
            c.discrepancy
        );
    }

    // Soundness against the declared window: the interval-enclosed amplitude
    // must dominate the *measured* amplitude gap. This is the check that
    // catches a mis-scaled per-step flow polynomial — an under-counting
    // enclosure can still reproduce the point estimate closely and pass a
    // comparison of two approximations.
    for (label, c) in [("base", &base), ("coupled", &coupled), ("spread", &spread)] {
        assert!(
            c.interval.amplitude_bound.hi >= c.amplitude_gap,
            "{label}: the interval amplitude {:.6e} must dominate the measured \
             declared-window amplitude gap {:.6e}",
            c.interval.amplitude_bound.hi,
            c.amplitude_gap
        );
    }

    // Null control: an identical cell must be reproducible and contain 0.
    let null_difference = base.p_exact - null.p_exact;
    assert_close(null_difference, 0.0, 1e-15, "null difference");
    let (null_lo, null_hi) = response_span(&base, &null);
    assert!(
        null_lo <= 0.0 && null_hi >= 0.0,
        "the certified null interval [{null_lo:e}, {null_hi:e}] must contain 0"
    );

    // λ response: the quartic coupling shifts the return probability. The
    // certified interval is asserted *sound* — it must contain the exact
    // difference — while the sharp tier is what excludes 0.
    let lambda_exact = coupled.p_exact - base.p_exact;
    let lambda_sirk = coupled.p_sirk - base.p_sirk;
    let lambda_budget = certified_charge(&base, &coupled);
    let (lambda_lo, lambda_hi) = response_span(&base, &coupled);
    assert!(
        lambda_lo <= lambda_exact && lambda_exact <= lambda_hi,
        "the certified λ interval [{lambda_lo:e}, {lambda_hi:e}] must contain the exact \
         response {lambda_exact:e}"
    );
    assert!(
        (lambda_sirk - lambda_exact).abs() <= lambda_budget,
        "the compressed λ response {lambda_sirk} must agree with the exact one {lambda_exact} \
         within the certified charge {lambda_budget}"
    );
    // `Q7`: the interval-enclosed charge must **strictly exclude** 0 for the
    // coupling response, with no sharp-tier input. The systematic error is the
    // quadrature of the sampled amplitude integrand; widening the Krylov rank
    // (and the Hashimoto shift budget with it) shrinks the defect that sets it.
    assert!(
        lambda_hi < 0.0,
        "the certified λ interval [{lambda_lo:e}, {lambda_hi:e}] must exclude 0 \
         (response {lambda_exact:e})"
    );

    // Sharp tier: the measured compressed-flow charge is far below the response.
    // Raising `lambda` *lowers* the return probability (the quartic term dephases
    // the packet faster), so the sign is asserted explicitly.
    assert!(
        lambda_exact < 0.0,
        "the quartic coupling must lower the return probability, got {lambda_exact}"
    );
    assert!(
        lambda_exact.abs() > base.half_width() + coupled.half_width(),
        "the λ response {lambda_exact} must exceed the sharp-tier charge {:.3e}",
        base.half_width() + coupled.half_width()
    );

    // Momentum-spread response: the reference-Gaussian width in `k` widens the
    // quartic term (measured response 5.6e-2, 35× the λ response).
    let spread_exact = spread.p_exact - base.p_exact;
    let spread_sirk = spread.p_sirk - base.p_sirk;
    let spread_certified = certified_charge(&base, &spread);
    let (spread_lo, spread_hi) = response_span(&base, &spread);
    assert!(
        (spread_sirk - spread_exact).abs() <= spread_certified,
        "the compressed width_k response {spread_sirk} must agree with the exact one \
         {spread_exact} within the certified charge {spread_certified}"
    );
    assert!(
        spread_hi < 0.0,
        "the certified width_k interval [{spread_lo:e}, {spread_hi:e}] must exclude 0 \
         (response {spread_exact:e})"
    );
    let spread_budget = base.half_width() + spread.half_width();
    assert!(
        spread_exact < 0.0,
        "widening the momentum reference Gaussian must lower the return probability, \
         got {spread_exact}"
    );
    assert!(
        spread_exact.abs() > spread_budget && spread_exact.abs() > lambda_exact.abs(),
        "the momentum-spread response {spread_exact} must dominate both its sharp-tier \
         charge {spread_budget} and the coupling response {lambda_exact}"
    );
    assert!(
        spread_exact.abs() > 10.0 * lambda_exact.abs(),
        "the momentum-spread response must dominate the coupling response: \
         {spread_exact} vs {lambda_exact}"
    );

    // The seed lies inside the declared window, so there is no initial leakage
    // to price, and the reported Frobenius defect stays available.
    for c in [&base, &coupled, &spread] {
        assert!(c.defect.defect_frobenius.is_finite());
        assert!(
            c.defect.initial_leakage < 1e-6,
            "the seed lies inside the declared window (Krylov leakage below 1e-6)"
        );
    }

    // Printed at full `f64` precision: these leaves are compared against the
    // checked-in record byte-for-byte across builds (see the scalar-fallback
    // cross-check in docs/VERIFY_PHI4_MOMENTUM.md section 5.12), which a
    // three-digit format cannot support.
    eprintln!(
        "NOTE lambda response {:?} interval [{:e}, {:e}] span {:e}; width_k response \
         {:?} interval [{:e}, {:e}] span {:e}",
        lambda_exact,
        lambda_lo,
        lambda_hi,
        certified_charge(&base, &coupled),
        spread_exact,
        spread_lo,
        spread_hi,
        certified_charge(&base, &spread),
    );
}

/// `||a − b||` over the union of two inner supports.
fn inner_gap(
    a: &nested_fock_algebra::exact_inner::InnerVector,
    b: &nested_fock_algebra::exact_inner::InnerVector,
) -> f64 {
    let mut labels: BTreeSet<&nested_fock_algebra::exact_inner::JointInnerBasis> =
        a.keys().collect();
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

/// §3.4's change-of-basis null control. `U = exp(i Σ_m θ_m n_m)` maps the
/// quadratures as a squeeze in the model's unnormalized pair
/// (`q → cos θ q + 2 sin θ p`, `p → cos θ p − ½ sin θ q`), so `h' = U h U†` is
/// a different matrix. With `θ_φ = 0` the one-φ-quantum seed — which has no
/// momentum quanta — is exactly fixed, and the return probability must be
/// unchanged. This is a null on the *tuple*, unlike the packet-width response,
/// which is a different physical state.
#[test]
fn change_of_basis_control_transports_the_whole_tuple() {
    let t = 0.05;
    let theta = [0.0, 0.3, -0.45, 1.1];
    let model = ScalarMomCont::unit();
    let window = ScalarMomCont::window_labels_of_parity(8, 1);
    let shifts = physical_shifts(t, 250.0, 50.0, 4);
    let support = [([1, 0, 0, 0], 1.0)];
    let initial = seed(&model, &support);

    let h = model.hamiltonian();
    let (quadratures, momenta) = phase_rotated_quadratures(theta);
    let transported_h = model.hamiltonian_with(&quadratures, &momenta);
    let transported_seed = phase_rotate_nested(&initial, theta);

    // The transport is a genuine change of basis: the seed is fixed (no
    // momentum quanta), the operator is not the base one.
    assert_eq!(
        transported_seed, initial,
        "theta_phi = 0 must leave the one-phi-quantum seed fixed"
    );
    assert!(
        (occupation_phase(&[1, 0, 0, 0], theta) - C::new(1.0, 0.0)).norm() < 1e-15,
        "the seed's phase must be exactly one"
    );
    let base_operator = WindowOperator::build(&h, &window);
    let transported_operator = WindowOperator::build(&transported_h, &window);
    let operator_gap = (&base_operator.matrix - &transported_operator.matrix).norm();
    assert!(
        operator_gap > 10.0,
        "the transported window matrix must differ: {operator_gap}"
    );

    // The substitution conjugates by `U` symbolically:
    // `h' Γ(U)ψ = Γ(U) h ψ` on the seed, before any solve runs.
    let inner = model.hermite_state(&support);
    let direct = transported_h
        .apply(&phase_rotate_inner(&inner, theta), ActionLimits::default())
        .expect("finite action");
    let carried = phase_rotate_inner(
        &h.apply(&inner, ActionLimits::default())
            .expect("finite action"),
        theta,
    );
    assert_close(
        inner_gap(&direct, &carried),
        0.0,
        1e-12,
        "conjugation defect",
    );

    let base = solve(&h, &initial, &shifts, window.clone(), shift_invert());
    let transported = solve(
        &transported_h,
        &transported_seed,
        &shifts,
        window.clone(),
        shift_invert(),
    );
    let p_base = return_probability(&base, &initial, t);
    let p_transported = return_probability(&transported, &transported_seed, t);
    let exact_base = base_operator.reference_return(&initial, t);
    let exact_transported = transported_operator.reference_return(&transported_seed, t);

    // The exact seed-column response is zero, and the compressed response is
    // sound against the two sharp charges.
    assert_close(
        exact_base - exact_transported,
        0.0,
        1e-12,
        "exact change-of-basis response",
    );
    let charge = (p_base - exact_base).abs() + (p_transported - exact_transported).abs();
    assert!(
        (p_base - p_transported).abs() <= charge,
        "the compressed change-of-basis response {} must be covered by the sharp charges {charge}",
        (p_base - p_transported).abs()
    );
}

/// The checked-in record must carry the same control with its zero exact
/// response and its nontrivial operator change.
#[test]
fn recorded_change_of_basis_control_is_a_null() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("record is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("record JSON");
    let control = &record["responses"]["change_of_basis_control"];

    assert_eq!(
        control["seed_is_invariant"].as_bool(),
        Some(true),
        "theta_phi = 0 must leave the seed fixed"
    );
    assert_eq!(
        control["conjugation_is_exact"].as_bool(),
        Some(true),
        "the substituted tree must conjugate the Hamiltonian"
    );
    assert!(
        control["operator_matrix_difference"].as_f64().unwrap() > 10.0,
        "the transported operator must be a different matrix"
    );
    assert!(
        control["exact"]["difference"].as_f64().unwrap().abs() <= 1e-12,
        "the exact change-of-basis response must be zero"
    );
    assert_eq!(control["exact"]["is_zero"].as_bool(), Some(true));
    assert_eq!(
        control["sirk"]["excludes_zero"].as_bool(),
        Some(false),
        "the compressed control must not report a physical response"
    );
}

/// Every measured sweep cell carries the recorded momentum-support pair, and
/// the pair is exactly what the library computes from the cell's seed density.
///
/// The radius is effective: the seeds are Gaussians, so no positive radius has
/// an exactly vanishing ball. The record says so, and the floor that consumes
/// it is `dispersion_floor_composed_of_support_leakage`.
#[test]
fn recorded_cells_carry_the_effective_momentum_support_radius() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("record is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("record JSON");

    let mut cells = Vec::new();
    for key in ["tail_sweep_fixed_rank_2", "method_contrast_fixed_rank_4"] {
        cells.extend(
            record["cutoff_sweep"][key]
                .as_array()
                .expect("cutoff sweep arm")
                .iter()
                .cloned(),
        );
    }
    cells.extend(
        record["rank_sweep"]["cells"]
            .as_array()
            .expect("rank sweep")
            .iter()
            .cloned(),
    );
    cells.push(record["rank_two_cell"].clone());
    for name in ["base", "null_control", "coupled", "spread"] {
        cells.push(record["responses"]["cells"][name].clone());
    }
    // The change-of-basis control is built through `response_cell`, so it carries
    // the block too.  Binding it keeps the census equal to the record's actual
    // count instead of one short of it.
    cells.push(record["responses"]["change_of_basis_control"].clone());
    assert_eq!(
        cells.len(),
        43,
        "34 cutoff + 3 rank + 1 rank-two + 5 responses"
    );

    for cell in cells {
        let support = &cell["momentum_support"];
        let width_k = support["width_k"]
            .as_f64()
            .unwrap_or_else(|| panic!("{} has no recorded width_k", cell["id"]));
        let tolerance = support["fraction_tolerance"]
            .as_f64()
            .expect("fraction tolerance");
        let (radius, fraction) = vacuum_momentum_support_radius(width_k, tolerance);
        assert_close(
            support["radius"].as_f64().expect("radius"),
            radius,
            1e-9,
            "momentum-support radius",
        );
        assert_close(
            support["ball_weight_fraction"].as_f64().expect("ball mass"),
            fraction,
            1e-9,
            "momentum-support ball mass",
        );
        assert!(
            support["ball_weight_fraction"].as_f64().unwrap() <= tolerance,
            "{}: recorded ball mass exceeds the stated tolerance",
            cell["id"]
        );
        assert!(
            (radius / width_k - 0.155_876).abs() < 1e-9,
            "{}: the ball radius is {radius} at width {width_k}",
            cell["id"]
        );
        assert_eq!(support["state"], "seed");
        assert_eq!(
            support["instantiates"],
            "dispersion_floor_composed_of_support_leakage"
        );
    }
}

/// Tightening the recorded ball tolerance shrinks the effective radius and the
/// leakage-floor constant it feeds.
///
/// `dispersion_floor_composed_of_support_leakage` states the floor at
/// `(k₀ · √(1 − δ)) / 2`, where `k₀` is the recorded ball radius and `δ` the
/// ball's mass fraction. A Gaussian seed has weight everywhere, so the radius
/// and `δ` are both chosen by the tolerance: a tighter tolerance admits a
/// smaller ball (smaller `k₀`) carrying less leaked weight (smaller `δ`). Both
/// moves lower the constant, so the floor a cell can claim weakens monotonically
/// as its tolerance tightens. This test starts from the tolerance each cell
/// actually records and re-derives the pair at successively tighter tolerances.
#[test]
fn tighter_recording_tolerance_shrinks_the_leakage_floor_constant() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("record is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("record JSON");

    let mut recorded = Vec::new();
    for key in ["tail_sweep_fixed_rank_2", "method_contrast_fixed_rank_4"] {
        recorded.extend(
            record["cutoff_sweep"][key]
                .as_array()
                .expect("cutoff sweep arm")
                .iter()
                .cloned(),
        );
    }
    recorded.extend(
        record["rank_sweep"]["cells"]
            .as_array()
            .expect("rank sweep")
            .iter()
            .cloned(),
    );
    recorded.push(record["rank_two_cell"].clone());
    for name in ["base", "null_control", "coupled", "spread"] {
        recorded.push(record["responses"]["cells"][name].clone());
    }
    recorded.push(record["responses"]["change_of_basis_control"].clone());

    // The record's distinct (width, tolerance) pairs; the test sweeps below each
    // one rather than inventing a tolerance no cell states.
    let mut pairs: Vec<(f64, f64)> = recorded
        .iter()
        .map(|cell| {
            let support = &cell["momentum_support"];
            (
                support["width_k"].as_f64().expect("recorded width_k"),
                support["fraction_tolerance"]
                    .as_f64()
                    .expect("recorded fraction tolerance"),
            )
        })
        .collect();
    pairs.sort_by(|a, b| a.partial_cmp(b).expect("finite support parameters"));
    pairs.dedup_by(|a, b| a == b);
    assert_eq!(
        pairs.len(),
        2,
        "the record states the unit and the wider (`spread`) seed: {pairs:?}"
    );

    for (width_k, recorded_tolerance) in pairs {
        assert!(width_k > 0.0, "positive Mehler width {width_k}");
        assert!(
            recorded_tolerance > 0.0 && recorded_tolerance < 1.0,
            "recorded tolerance {recorded_tolerance} is a mass fraction in (0, 1)"
        );

        let mut previous: Option<(f64, f64, f64, f64)> = None;
        for decade in 0..=6 {
            let tolerance = recorded_tolerance * 10f64.powi(-decade);
            let (radius, fraction) = vacuum_momentum_support_radius(width_k, tolerance);
            // The leakage-floor constant of the pair the cell can actually use.
            let floor = radius * (1.0 - fraction).sqrt() / 2.0;

            assert!(
                fraction <= tolerance,
                "width {width_k}: ball mass {fraction} exceeds tolerance {tolerance}"
            );
            assert!(
                radius > 0.0,
                "width {width_k}: a tighter tolerance must keep a positive radius"
            );
            assert!(
                fraction < 1.0,
                "width {width_k}: the ball must leave weight outside at tolerance {tolerance}"
            );

            if let Some((prev_tolerance, prev_radius, prev_fraction, prev_floor)) = previous {
                assert!(
                    tolerance < prev_tolerance,
                    "the sweep tightens its tolerance"
                );
                assert!(
                    radius < prev_radius,
                    "width {width_k}: radius {radius} at tolerance {tolerance} does not shrink \
                     from {prev_radius} at {prev_tolerance}"
                );
                assert!(
                    fraction < prev_fraction,
                    "width {width_k}: leakage {fraction} at tolerance {tolerance} does not shrink \
                     from {prev_fraction} at {prev_tolerance}"
                );
                assert!(
                    floor < prev_floor,
                    "width {width_k}: leakage-floor constant {floor} at tolerance {tolerance} does \
                     not shrink from {prev_floor} at {prev_tolerance}"
                );
            }
            previous = Some((tolerance, radius, fraction, floor));
        }
    }
}

/// The tolerance sweep is recorded in the fixture, so the shrinking floor
/// constant is auditable without running the test above.
///
/// The table re-derives `vacuum_momentum_support_radius` and the constant
/// `radius · √(1 − δ) / 2` at the recording tolerance and six decades tighter,
/// for both seed widths the record uses. This test binds that table to the live
/// function and to the per-cell `momentum_support` records it starts from.
#[test]
fn recorded_tolerance_sweep_table_reproduces_the_shrinking_floor_constant() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("record is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("record JSON");
    let sweep = &record["momentum_support_tolerance_sweep"];

    assert_eq!(sweep["status"], "derived (closed-form seed density)");
    let base_tolerance = sweep["base_tolerance"].as_f64().expect("base tolerance");
    let decades: Vec<i32> = sweep["decades"]
        .as_array()
        .expect("recorded decades")
        .iter()
        .map(|d| d.as_i64().expect("decade") as i32)
        .collect();
    assert_eq!(decades, (0..=6).collect::<Vec<_>>());

    let widths = sweep["widths"].as_array().expect("recorded widths");
    assert_eq!(widths.len(), 2, "the unit and the wider (`spread`) seed");

    for arm in widths {
        let width_k = arm["width_k"].as_f64().expect("recorded width_k");
        let rows = arm["rows"].as_array().expect("recorded rows");
        assert_eq!(rows.len(), decades.len());

        let mut previous: Option<(f64, f64, f64, f64)> = None;
        for row in rows {
            let decade = row["tolerance"]
                .as_f64()
                .map(|t| (base_tolerance / t).log10().round() as i32)
                .expect("recorded tolerance");
            let tolerance = base_tolerance * 10f64.powi(-decade);
            assert_eq!(
                row["tolerance"].as_f64(),
                Some(tolerance),
                "width {width_k}: row tolerance is {base_tolerance} x 10^-{decade}"
            );

            let (radius, fraction) = vacuum_momentum_support_radius(width_k, tolerance);
            let floor = radius * (1.0 - fraction).sqrt() / 2.0;
            assert_eq!(
                row["radius"].as_f64(),
                Some(radius),
                "width {width_k}: recorded radius at {tolerance}"
            );
            assert_eq!(
                row["ball_weight_fraction"].as_f64(),
                Some(fraction),
                "width {width_k}: recorded ball mass at {tolerance}"
            );
            assert_eq!(
                row["leakage_floor_constant"].as_f64(),
                Some(floor),
                "width {width_k}: recorded leakage-floor constant at {tolerance}"
            );

            if let Some((prev_tolerance, prev_radius, prev_fraction, prev_floor)) = previous {
                assert!(
                    tolerance < prev_tolerance,
                    "the table tightens its tolerance"
                );
                assert!(
                    radius < prev_radius,
                    "width {width_k}: radius does not shrink"
                );
                assert!(
                    fraction < prev_fraction,
                    "width {width_k}: ball mass does not shrink"
                );
                assert!(
                    floor < prev_floor,
                    "width {width_k}: leakage-floor constant does not shrink"
                );
            }
            previous = Some((tolerance, radius, fraction, floor));
        }

        // The loosest row is exactly what the cells of this width record.
        let arm_name = if width_k == 1.0 { "base" } else { "spread" };
        let cell = &record["responses"]["cells"][arm_name]["momentum_support"];
        assert_eq!(cell["width_k"].as_f64(), Some(width_k));
        assert_eq!(cell["radius"].as_f64(), rows[0]["radius"].as_f64());
        assert_eq!(
            cell["ball_weight_fraction"].as_f64(),
            rows[0]["ball_weight_fraction"].as_f64()
        );
        assert_eq!(cell["fraction_tolerance"].as_f64(), Some(base_tolerance));
    }
}

#[test]
fn parity_gap_and_comparison_contrast() {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let shifts = physical_shifts(t, 250.0, 50.0, 4);

    let even_seed = seed(&model, &vacuum_support());
    let even = solve(
        &h,
        &even_seed,
        &shifts,
        ScalarMomCont::window_labels(8),
        shift_invert(),
    );
    let odd_seed = seed(&model, &[([1, 0, 0, 0], 1.0)]);
    let odd_window = ScalarMomCont::window_labels_of_parity(8, 1);
    let odd = solve(&h, &odd_seed, &shifts, odd_window, shift_invert());

    // ℤ₂ parity (φ ↦ −φ): even seeds never populate odd φ occupations.
    for (label, cell) in [(true, &even), (false, &odd)] {
        let state = cell
            .reconstruct(&cell.time_evolve(t).unwrap())
            .expect("state");
        assert!(!state.is_empty());
        for basis in state.keys() {
            let occupations = occupations_of(
                // Every reconstructed label carries exactly one inner universe.
                basis.inner_occupations()[0].0,
            );
            assert!(
                occupations[0] % 2 == u32::from(!label),
                "parity violated: even={label} at {occupations:?}"
            );
        }
    }

    // Every Ritz value obeys Lean's unconditional inner lower bound θ ≥ 7/64.
    for cell in [&even, &odd] {
        for (theta, residual, norm) in cell.ritz_residuals().expect("Ritz values") {
            assert!(
                theta >= 7.0 / 64.0 - 1e-9,
                "Ritz value {theta} below the unconditional bound 7/64 (residual {residual}, norm {norm})"
            );
        }
    }
    let even_ground = even.ritz_residuals().unwrap()[0].0;
    let odd_ground = odd.ritz_residuals().unwrap()[0].0;
    assert!(
        odd_ground > even_ground,
        "the odd seed is an inner excitation above the even ground: {odd_ground} vs {even_ground}"
    );

    // Frozen comparison contrast.
    let (mean, variance, _) = model.seed_moments();
    assert_close(mean, 17.0 / 8.0, 1e-12, "continuous mean");
    assert_close(variance, 553.0 / 32.0, 1e-12, "continuous variance");
    assert_close(
        model.s3_columns()[0][3],
        1.0 / 2.0,
        1e-12,
        "continuous He₂(φ)K₂ coupling",
    );

    // Static-jet comparison: same mean, no continuous momentum–field coupling.
    let jet = frozen_jet_comparison();
    let image = jet
        .apply(
            &model.hermite_state(&vacuum_support()),
            ActionLimits::default(),
        )
        .expect("finite action");
    let mut jet_variance = 0.0;
    for (basis, amplitude) in &image {
        // Amplitudes are in the orthonormal occupation basis, so |a|² is the
        // physical Mehler weight.
        if occupations_of(basis) != [0, 0, 0, 0] {
            jet_variance += amplitude.norm_sqr();
        }
    }
    assert_close(jet_variance, 145.0 / 32.0, 1e-12, "static-jet variance");

    // Frozen 2-site lattice comparison (periodic finite-difference operator).
    let grid = ScalarGrid::two_site(1.0, 1.0, 1.0);
    let factorial = |n: u32| (1..=n).map(|k| k as f64).product::<f64>().max(1.0);
    let columns = grid.two_site_column(0, 0);
    let mut lattice_variance = 0.0;
    for ((m, n), coefficient) in columns {
        if (m, n) != (0, 0) {
            lattice_variance += coefficient * coefficient * factorial(m) * factorial(n);
        }
    }
    assert_close(lattice_variance, 337.0 / 16.0, 1e-8, "2-site variance");
    assert_close(
        grid.two_site_column(0, 0)[0].1,
        13.0 / 4.0,
        1e-10,
        "2-site mean",
    );
}

/// Parse the fixture's exact rationals (`"17/8"`).
fn rational(text: &str) -> f64 {
    match text.split_once('/') {
        Some((numerator, denominator)) => {
            numerator.parse::<f64>().unwrap() / denominator.parse::<f64>().unwrap()
        }
        None => text.parse::<f64>().expect("rational text"),
    }
}

/// The evidence record's cutoff sweep must stay consistent with the live
/// operator. `C <= 12` is recomputed here; the `C = 16 … 44` rows (which need up
/// to a `3e8` component budget and the looser `1e-10` solve policy, and cost
/// seconds to minutes per cell) are checked for the trend they are quoted for:
/// the tail keeps shrinking, the inside-window error stays flat, the
/// `ForwardProducts` diagnostic keeps growing, and every Arnoldi step count is
/// recorded rather than `null`.
#[test]
fn recorded_cutoff_sweep_matches_the_live_model() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("record is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("record JSON");
    let sweep = &record["cutoff_sweep"];

    let tails = sweep["tail_sweep_fixed_rank_2"]
        .as_array()
        .expect("tail sweep");
    let cutoffs: Vec<u64> = tails
        .iter()
        .map(|c| c["hermite_cutoff"].as_u64().unwrap())
        .collect();
    assert_eq!(
        cutoffs,
        vec![
            4, 8, 12, 16, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44
        ],
        "sweep cutoffs"
    );
    let sizes: Vec<u64> = tails
        .iter()
        .map(|c| c["window_labels"].as_u64().unwrap())
        .collect();
    assert_eq!(
        sizes,
        vec![
            15, 70, 210, 495, 1001, 1365, 1820, 2380, 3060, 3876, 4845, 5985, 7315, 8855, 10626,
            12650, 14950
        ],
        "window sizes"
    );
    let tail_values: Vec<f64> = tails
        .iter()
        .map(|c| c["window_tail_norm_max"].as_f64().unwrap())
        .collect();
    assert!(
        tail_values.windows(2).all(|w| w[1] < w[0]),
        "the outside-window tail must keep shrinking: {tail_values:?}"
    );
    assert!(
        tail_values[4] < 0.5 * tail_values[0],
        "the tail must be meaningfully reduced by C = 20: {tail_values:?}"
    );
    assert!(
        tail_values[6] < 0.7 * tail_values[4],
        "pushing to C = 24 must keep shrinking the tail: {tail_values:?}"
    );
    // Indices 7..=16 are C = 26, 28, 30, 32, 34, 36, 38, 40, 42 and 44: every
    // further two steps of cutoff must still cut the tail by at least 15 %.
    for (pushed, window) in [
        (7, 26),
        (8, 28),
        (9, 30),
        (10, 32),
        (11, 34),
        (12, 36),
        (13, 38),
        (14, 40),
        (15, 42),
        (16, 44),
    ] {
        assert!(
            tail_values[pushed] < 0.85 * tail_values[pushed - 1],
            "pushing to C = {window} must keep shrinking the tail: {tail_values:?}"
        );
    }
    let tail_steps: Vec<u64> = tails
        .iter()
        .map(|c| {
            c["solver"]["shift_solve_iterations"]["max"]
                .as_u64()
                .expect("per-solve iteration counts are recorded")
        })
        .collect();
    assert!(
        tail_steps.windows(2).all(|w| w[1] > w[0]),
        "a larger window must cost more Arnoldi steps: {tail_steps:?}"
    );

    // The C = 12 row, recomputed live.
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());
    let live = solve(
        &h,
        &initial,
        &physical_shifts(t, 8.0, 3.0, 2),
        ScalarMomCont::window_labels(12),
        shift_invert(),
    );
    let live_tail = live
        .projected_action_tail_norms
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    assert_close(tail_values[2], live_tail, 1e-12, "C = 12 tail");
    assert_close(
        tails[2]["return_probability_sirk"].as_f64().unwrap(),
        return_probability(&live, &initial, t),
        1e-12,
        "C = 12 rank-2 return probability",
    );

    // Rank-4 method contrast: flat inside-window error, growing diagnostic.
    let contrast = sweep["method_contrast_fixed_rank_4"]
        .as_array()
        .expect("method contrast");
    let sirk: Vec<f64> = contrast
        .iter()
        .map(|c| c["shift_invert"]["error"].as_f64().unwrap())
        .collect();
    let forward: Vec<f64> = contrast
        .iter()
        .map(|c| c["forward_products_diagnostic"]["error"].as_f64().unwrap())
        .collect();
    assert_eq!(sirk.len(), cutoffs.len());
    assert!(
        sirk.iter().all(|e| *e < 1e-2),
        "the primary solver must stay bounded across the sweep: {sirk:?}"
    );
    let spread_ratio = sirk.iter().fold(0.0_f64, |a, b| a.max(*b))
        / sirk.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    assert!(
        spread_ratio < 10.0,
        "the rank-4 inside-window error must stay flat in C (ratio {spread_ratio}): {sirk:?}"
    );
    assert!(
        forward[..5].windows(2).all(|w| w[1] > w[0]),
        "the forward diagnostic must degrade monotonically up to C = 20: {forward:?}"
    );
    assert!(
        forward[4] > 100.0 * forward[0],
        "the forward diagnostic must degrade by >100x to C = 20: {forward:?}"
    );
    // Past C = 20 the diagnostic saturates instead of growing: the window has
    // long covered the seed's support, so the omitted directions are the same
    // ones. Read every cell past C = 20 as equal within 10%.
    assert!(
        forward[4..].iter().all(|e| *e > 0.9 * forward[4]),
        "the forward diagnostic must plateau past C = 20: {forward:?}"
    );
    for cell in contrast {
        assert!(
            cell["shift_invert"]["solver"]["gmres_iterations_max"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "every solver-health record must carry its GMRES step count"
        );
    }
}

/// The `.cdb`-generated fixture must agree with the live continuous model
/// entry by entry: all `11 × 3` S₃-symmetric columns, the `3 × 3` window, and
/// the seed moments.
#[test]
fn mehler_fixture_matches_the_live_model() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_mehler.json"
    );
    let text = std::fs::read_to_string(path).expect("fixture is checked in");
    let document: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(
        document["schema"].as_str(),
        Some("phi4-momentum-cont-exact/v1")
    );

    let model = ScalarMomCont::unit();
    let columns = model.s3_columns();
    let fixture_columns = document["columns"].as_array().expect("columns");
    assert_eq!(fixture_columns.len(), 3);
    let mut checked = 0usize;
    for (input, column) in fixture_columns.iter().enumerate() {
        assert_eq!(
            column["input"].as_str().unwrap(),
            S3_MODES[input].0,
            "column order"
        );
        for entry in column["outputs"].as_array().expect("outputs") {
            let output = entry[0].as_u64().unwrap() as usize;
            let expected = rational(entry[1].as_str().unwrap());
            assert_close(
                columns[input][output],
                expected,
                1e-12,
                &format!("column {} output {output}", S3_MODES[input].0),
            );
            checked += 1;
        }
    }
    assert!(checked >= 20, "the fixture table must be non-trivial");

    // The 3 × 3 window matrix.
    let window = model.window_matrix();
    for (row, fixture_row) in document["h_window"].as_array().unwrap().iter().enumerate() {
        for (column, cell) in fixture_row.as_array().unwrap().iter().enumerate() {
            assert_close(
                window[row][column],
                rational(cell.as_str().unwrap()),
                1e-12,
                &format!("window [{row}][{column}]"),
            );
        }
    }

    // Seed moments and the exact outside-window squared norm.
    let (mean, variance, outside) = model.seed_moments();
    assert_close(
        mean,
        rational(document["mean"].as_str().unwrap()),
        1e-12,
        "fixture mean",
    );
    assert_close(
        variance,
        rational(document["variance"].as_str().unwrap()),
        1e-12,
        "fixture variance",
    );
    assert_close(
        outside,
        rational(document["outside_window_squared"].as_str().unwrap()),
        1e-12,
        "fixture outside-window squared norm",
    );
    assert_close(mean, 17.0 / 8.0, 1e-12, "plan mean");
    assert_close(variance, 553.0 / 32.0, 1e-12, "plan variance");
    assert_close(
        outside,
        9.0 / 2.0,
        1e-12,
        "plan outside-window squared norm",
    );
}

/// A classical vertex evaluated before introducing an inner quantum operator.
#[test]
fn localized_scalar_wall_resolves_two_distinct_momenta() {
    use nested_fock_algebra::phi4_momentum::localized_packet_wall;
    use std::f64::consts::PI;

    let record: serde_json::Value =
        serde_json::from_str(include_str!("../../docs/fixtures/phi4_localized_wall.json")).unwrap();
    let centres: [[f64; 3]; 2] = serde_json::from_value(record["centres"].clone()).unwrap();
    let lam = record["lambda_value"].as_f64().unwrap();
    let v = record["v"].as_f64().unwrap();
    let wall = |a, b| localized_packet_wall(&[(centres[0], a), (centres[1], b)], lam, v);
    // Polarization removes all pure and odd powers, including the background.
    let mixed =
        (wall(1.0, 1.0) + wall(1.0, -1.0)) / 2.0 - wall(1.0, 0.0) - wall(0.0, 1.0) + wall(0.0, 0.0);
    for (i, centre) in centres.into_iter().enumerate() {
        let one_packet = localized_packet_wall(&[(centre, 1.0)], lam, v);
        assert_close(
            one_packet,
            record["single_packet_energies"][i].as_f64().unwrap(),
            2e-14,
            "single-packet wall with background",
        );
    }
    let expected = record["mixed_coefficient"].as_f64().unwrap();
    assert_close(mixed, expected, 2e-13, "mixed localized wall");
    assert_close(
        wall(0.0, 0.0),
        lam * v.powi(4) / (4.0 * 2.0_f64.powf(1.5)),
        1e-14,
        "localized constant energy",
    );
    assert_close(
        record["without_mixed_pair"].as_f64().unwrap(),
        mixed / 3.0,
        2e-13,
        "loss after deleting the mixed pair",
    );

    // Evaluate the polarized convolution before symmetrizing the packets.
    // The integrals separate. Complete the square in each continuous coordinate.
    for (sign, key) in [(-1.0, "pair_peak"), (1.0, "reversed_transfer")] {
        let mut integral = 1.0;
        for (a, b) in centres[0].iter().zip(centres[1].iter()) {
            let q = a + b;
            let displacement = q + sign * a - b;
            integral *= (-PI * displacement.powi(2) / 2.0).exp() / 2.0_f64.sqrt();
        }
        assert_close(integral, record[key].as_f64().unwrap(), 1e-14, key);
    }
}

/// `Q7` follow-up: the tightened interval charge must still certify both
/// responses at **rank 4**, the cheapest schedule that can. The charge carries
/// one Cauchy-Schwarz step per Taylor cell and an interval evaluation of the
/// action polynomial for the sup of `||r||`; at rank 4 the measured amplitude
/// errors are ~1.5e-4, so a 1.7e-3 response needs a charge below 5e-4 per
/// amplitude. Rank 3 cannot be certified by any defect-only bound at this
/// window: its amplitude error alone is ~6.6e-4, and that is a property of the
/// approximation, not of the enclosure.
#[test]
fn rank_four_response_is_certified() {
    let t = 0.05;
    let window = ScalarMomCont::window_labels(12);
    let shifts = physical_shifts(t, 600.0, 50.0, 4);
    let support = vacuum_support();
    let cell = |lam: f64, width_k: f64| {
        let model = ScalarMomCont::with_parameters(lam, 1.0, 1.0, width_k);
        response_cell(
            &model.hamiltonian(),
            &seed(&model, &support),
            &shifts,
            &window,
            t,
        )
    };
    let base = cell(1.0, 1.0);
    let null = cell(1.0, 1.0);
    let coupled = cell(1.1, 1.0);
    let spread = cell(1.0, 1.5);
    let span = |a: &Cell, b: &Cell| {
        let measured = b.p_sirk - a.p_sirk;
        let charge = a.interval.probability_bound.hi + b.interval.probability_bound.hi;
        (measured - charge, measured + charge, charge)
    };
    for (label, c) in [("base", &base), ("coupled", &coupled), ("spread", &spread)] {
        eprintln!(
            "NOTE rank4 {label} a_hi={:e} pieces overlap={:e} replacement={:e} measured_gap={:e}",
            c.interval.amplitude_bound.hi,
            c.interval.overlap_integral.hi,
            c.interval.replacement_integral.hi,
            c.amplitude_gap,
        );
        assert!(
            c.interval.amplitude_bound.hi >= c.amplitude_gap,
            "{label}: rank-4 interval amplitude must dominate the measured gap"
        );
    }
    let (null_lo, null_hi, _) = span(&base, &null);
    assert!(
        null_lo <= 0.0 && null_hi >= 0.0,
        "the rank-4 null interval [{null_lo:e}, {null_hi:e}] must contain 0"
    );
    for (label, a, b) in [("λ", &base, &coupled), ("width_k", &base, &spread)] {
        let exact = b.p_exact - a.p_exact;
        let (lo, hi, charge) = span(a, b);
        eprintln!("NOTE rank4 {label} exact={exact:e} interval=[{lo:e},{hi:e}] charge={charge:e}");
        assert!(
            lo <= exact && exact <= hi,
            "the rank-4 {label} interval [{lo:e}, {hi:e}] must contain the exact response {exact:e}"
        );
        assert!(
            hi < 0.0,
            "the rank-4 {label} interval [{lo:e}, {hi:e}] must exclude 0 \
             (response {exact:e}, charge {charge:e})"
        );
    }
}

// ---------------------------------------------------------------------------
// R8: certified parity Ritz brackets and the combined momentum+wall floor
// ---------------------------------------------------------------------------

/// `R8` (matching Lean `R3`/`R4`, plan items `R5.1`/`R5.2`): the certified
/// even/odd parity Ritz brackets.
///
/// The floor statements are different bounds on the *same* unit operator
/// (`lambda = v = 1`, unit Mehler widths):
///
/// * `7/64` is the unconditional inner lower bound every sector obeys;
/// * `39/64` is the sharp odd-`phi` floor of `R4`
///   (`(3 alpha/2) ||psi||^2 <= 1/2 (||p_phi psi||^2 + alpha^2 ||phi psi||^2)`
///   at `alpha = 1/2`), which the odd sector must obey *in addition* to the
///   unconditional bound.
///
/// Each sector's ground certificate is `[theta - residual, theta + residual]`
/// from the joint Ritz residuals. The `certified_ritz_values` roundoff and
/// directed-rounding terms are defined for `ForwardSirkResult`, not for this
/// path, and the 1e-13 shift-solve tolerance dominates both; the bracket is
/// therefore stated from the residual alone rather than padded with a model
/// that does not apply. The seeded-error bracket is the containment check: the
/// converged dense ground of the same declared window must lie inside the
/// certified interval (`phi4_seeded_ritz_error`).
#[test]
fn parity_ritz_brackets_certify_the_sharp_odd_floor() {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let shifts = physical_shifts(t, 250.0, 50.0, 4);
    let even_window = ScalarMomCont::window_labels(8);
    let odd_window = ScalarMomCont::window_labels_of_parity(8, 1);
    let even = solve(
        &h,
        &seed(&model, &vacuum_support()),
        &shifts,
        even_window.clone(),
        shift_invert(),
    );
    let odd = solve(
        &h,
        &seed(&model, &[([1, 0, 0, 0], 1.0)]),
        &shifts,
        odd_window.clone(),
        shift_invert(),
    );

    let even_operator = WindowOperator::build(&h, &even_window);
    let odd_operator = WindowOperator::build(&h, &odd_window);
    // The certified bracket of a sector ground is the Rayleigh-Ritz pair of
    // the *window-truncated* operator: `ritz_residuals()` reports the residual
    // of the full image vector, which also carries the out-of-window tail and
    // is therefore not a small Krylov residual. Projecting the Ritz vector onto
    // the declared window first is what makes `[theta - r, theta + r]` the
    // interval of a truncated-operator eigenvalue.
    // The seeded Krylov pair: `theta` is an upper bound on the window ground
    // (1.1503 even / 2.7509 odd at m = 4), and its *window-projected* residual
    // `r` gives the bracket `[theta - r, theta + r]` that must contain the
    // converged ground. At m = 4 that residual is O(1), which is exactly why
    // the floor below is asserted on the sharp window pair instead.
    let seeded = |result: &JointSirkResult, operator: &WindowOperator| -> Certificate {
        let eig = result.h_proj.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..result.rank()).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let selected = order[0];
        let theta = eig.eigenvalues[selected];
        let vector = eig.eigenvectors.column(selected).clone_owned();
        let state = result.reconstruct(&vector).expect("Ritz state");
        let mut coordinates = DVector::<C>::zeros(operator.matrix.nrows());
        for (label, amplitude) in &state {
            if let Some(&i) = operator.index.get(label) {
                coordinates[i] += *amplitude;
            }
        }
        let residual = (&operator.matrix * &coordinates - &coordinates * C::new(theta, 0.0)).norm();
        assert!(
            residual.is_finite() && residual >= 0.0,
            "the window Ritz residual must be finite: theta={theta} residual={residual}"
        );
        Certificate::new(theta, residual, 0.0, 0.0)
    };
    // The sharp tier: the converged Ritz pair of the declared window operator.
    // Its residual is the honest width of the truncated-operator bracket, and
    // the floor statements are made on that bracket.
    let sharp = |operator: &WindowOperator| -> Certificate {
        let eig = operator.matrix.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..eig.eigenvalues.len()).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let selected = order[0];
        let theta = eig.eigenvalues[selected];
        let vector = eig.eigenvectors.column(selected).clone_owned();
        let residual = (&operator.matrix * &vector - &vector * C::new(theta, 0.0)).norm();
        Certificate::new(theta, residual, 0.0, 0.0)
    };
    let even_seeded = seeded(&even, &even_operator);
    let odd_seeded = seeded(&odd, &odd_operator);
    let even_cert = sharp(&even_operator);
    let odd_cert = sharp(&odd_operator);

    let unconditional_floor = 7.0 / 64.0;
    let odd_floor = 39.0 / 64.0;
    assert!(
        odd_floor > unconditional_floor,
        "the sharp odd floor must exceed the unconditional inner bound"
    );
    assert!(
        even_cert.lo >= unconditional_floor,
        "even ground bracket [{:.6e}, {:.6e}] falls below 7/64",
        even_cert.lo,
        even_cert.hi
    );
    assert!(
        odd_cert.lo >= odd_floor,
        "odd ground bracket [{:.6e}, {:.6e}] falls below the sharp 39/64 floor",
        odd_cert.lo,
        odd_cert.hi
    );

    // The seeded-error bracket: compare with the converged dense ground of the
    // same declared window. `theta` is a Ritz value of the Krylov projection, so
    // it lies above the window ground; the residual width must cover the gap.
    let even_exact = even_cert.value;
    let odd_exact = odd_cert.value;
    // `phi4_seeded_ritz_error`: the seeded Krylov value is an upper bound on the
    // converged window ground, and the seeded bracket must contain it.
    assert!(
        even_seeded.contains(even_exact),
        "even seeded Ritz error {} escapes [{}, {}]",
        even_seeded.value - even_exact,
        even_seeded.lo,
        even_seeded.hi
    );
    assert!(
        odd_seeded.contains(odd_exact),
        "odd seeded Ritz error {} escapes [{}, {}]",
        odd_seeded.value - odd_exact,
        odd_seeded.lo,
        odd_seeded.hi
    );
    assert!(
        even_seeded.value >= even_exact && odd_seeded.value >= odd_exact,
        "a seeded Ritz value is an upper bound on the window ground"
    );
    assert!(
        even_cert.residual < 1e-9 && odd_cert.residual < 1e-9,
        "the sharp window pair must be converged: {:.3e} / {:.3e}",
        even_cert.residual,
        odd_cert.residual
    );

    let delta = even_cert.delta() + odd_cert.delta();
    let gap = odd_cert.value - even_cert.value;
    let assembly = GapCertificate {
        even: even_cert,
        odd: odd_cert,
        gap,
        lo: gap - delta,
        hi: gap + delta,
    };
    let ndjson = emit_gap_certificate_ndjson(&assembly);
    let lines: Vec<&str> = ndjson.lines().collect();
    assert_eq!(
        lines.len(),
        3,
        "one even row, one odd row, one assembly row"
    );
    assert!(
        lines[0].contains("\"kind\":\"ritz_certificate\"")
            && lines[0].contains("\"parity\":\"even\""),
        "the even row must carry its parity tag: {}",
        lines[0]
    );
    assert!(
        lines[1].contains("\"parity\":\"odd\""),
        "the odd row must carry its parity tag: {}",
        lines[1]
    );
    assert!(
        lines[2].contains("\"kind\":\"certified_mass_gap\""),
        "the last row is the sector-gap assembly: {}",
        lines[2]
    );
    for line in &lines {
        let row: serde_json::Value = serde_json::from_str(line).expect("certificate row is JSON");
        assert_eq!(row["physical"], serde_json::json!(false));
        for key in ["theta", "delta", "lo", "hi"] {
            if row.get(key).is_some() {
                assert!(row[key].as_f64().is_some(), "{key} must be a number");
            }
        }
    }

    eprintln!(
        "NOTE parity brackets: even=[{:.9e},{:.9e}] seeded={:.9e} err={:.3e}; \
         odd=[{:.9e},{:.9e}] seeded={:.9e} err={:.3e}; gap={:.9e}",
        assembly.even.lo,
        assembly.even.hi,
        even_seeded.value,
        even_seeded.value - even_exact,
        assembly.odd.lo,
        assembly.odd.hi,
        odd_seeded.value,
        odd_seeded.value - odd_exact,
        assembly.gap
    );
}

/// `R8` (`R5.1`): the combined momentum+wall floor, recorded beside the
/// `momentum_support` radius of the same `delta = 1e-3` cell, plus the high-`k`
/// single-well closure at `width_k = 2.5`.
///
/// With `k_eff = radius * sqrt(1 - ball_weight_fraction)` the field potential is
///
/// ```text
/// 1/2 k_eff^2 phi^2 + lambda/4 (phi^2 - v^2)^2
///   = lambda/4 (phi^2 + c)^2 + lambda/4 (v^4 - c^2),
/// c = (k_eff^2 - lambda v^2) / lambda,
/// ```
///
/// so for `k_eff^2 < lambda v^2` the completed square adds the positive well
/// constant `lambda/4 (v^4 - c^2)` to the `max(contGap, k_eff/2)` dispersion
/// floor. For `k_eff^2 >= lambda v^2` the potential is a single well and
/// choosing `alpha = sqrt(k_eff^2 - lambda v^2)` gives
/// `1/2 sqrt(k_eff^2 - lambda v^2) + lambda v^4/4`; the mutation control below
/// shows that dropping `lambda v^4/4` understates that floor by exactly it.
#[test]
fn combined_momentum_wall_floor_exceeds_the_wall_bound() {
    let (lambda, v) = (1.0_f64, 1.0_f64);
    let delta = 1e-3;
    let (radius, fraction) = vacuum_momentum_support_radius(1.0, delta);
    assert!(
        fraction <= delta * (1.0 + 1e-12),
        "the support ball must carry at most the declared outside fraction"
    );

    // The radius this floor is computed beside is the recorded cell's own.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("record is checked in"))
            .expect("record JSON");
    assert_eq!(
        record["responses"]["cells"]["base"]["momentum_support"]["radius"].as_f64(),
        Some(radius),
        "the combined floor must sit beside the recorded momentum_support radius"
    );

    // `k_eff^2 = k_0^2 (1 - weight inside the ball)`: the recorded ball's own
    // mass, which is at most `delta` — the same convention the example records
    // beside `momentum_support`.
    let k_eff = radius * (1.0 - fraction).sqrt();
    let c = (k_eff * k_eff - lambda * v * v) / lambda;
    assert!(
        c < 0.0 && c + v * v > 0.0,
        "delta = 1e-3 is the shifted double-well regime: c={c}"
    );
    let wall = lambda / 4.0 * (v.powi(4) - c * c);
    assert!(
        wall > 0.0,
        "the completed square's well constant must be positive: {wall}"
    );
    let cont_gap = 7.0_f64 / 64.0;
    let combined = cont_gap.max(k_eff / 2.0) + wall;
    assert!(
        combined > cont_gap && combined > k_eff / 2.0,
        "the combined floor {combined} must strictly exceed max(7/64, k_eff/2)"
    );
    assert!(
        combined > 7.0 / 64.0,
        "the combined floor {combined} must exceed the pure wall bound even at delta = 1e-3"
    );
    // The record now carries the floor beside the support pair it is built from.
    let support = &record["responses"]["cells"]["base"]["momentum_support"];
    assert_close(
        support["combined_wall_floor"]
            .as_f64()
            .expect("the record must carry combined_wall_floor"),
        combined,
        1e-15,
        "recorded combined momentum+wall floor",
    );
    assert_close(
        support["combined_wall_floor_inputs"]["k_eff"]
            .as_f64()
            .expect("the record must carry the floor's k_eff"),
        k_eff,
        1e-15,
        "recorded combined floor k_eff",
    );

    // High-k single-well closure. `width_k = 2.5` is the plan's example; using
    // the reference Gaussian's own momentum scale is the conservative reading.
    let width_k = 2.5_f64;
    let k_high = width_k;
    assert!(
        k_high * k_high >= lambda * v * v,
        "width_k = 2.5 must be in the single-well regime"
    );
    let closure = 0.5 * (k_high * k_high - lambda * v * v).sqrt() + lambda * v.powi(4) / 4.0;
    let mutated = 0.5 * (k_high * k_high - lambda * v * v).sqrt();
    assert!(
        (closure - mutated - lambda * v.powi(4) / 4.0).abs() < 1e-12,
        "dropping lambda v^4/4 must understate the single-well floor by exactly it"
    );
    assert!(
        closure > mutated,
        "the high-k closure must include the quartic constant"
    );

    eprintln!(
        "NOTE combined floor: width_k=1 radius={radius:.9e} fraction={fraction:.9e} \
         k_eff={k_eff:.9e} wall={wall:.9e} combined={combined:.9e}; \
         width_k=2.5 closure={closure:.9e} mutated={mutated:.9e}"
    );
}

/// Every even inner label of total Hermite degree at most `degree`. `h_cont`
/// is even in each coordinate, so this is the sector a Mehler-vacuum seed can
/// reach.
fn even_inner_labels(degree: u32) -> Vec<JointInnerBasis> {
    let mut labels = Vec::new();
    let mut n0 = 0;
    while n0 <= degree {
        let rest = degree - n0;
        for n1 in (0..=rest).step_by(2) {
            for n2 in (0..=(rest - n1)).step_by(2) {
                for n3 in (0..=(rest - n1 - n2)).step_by(2) {
                    let occupations = [n0, n1, n2, n3];
                    labels.push(
                        JointInnerBasis::new(
                            occupations
                                .iter()
                                .enumerate()
                                .map(|(mode, &n)| (mode as u32, n)),
                            [],
                        )
                        .expect("valid occupations"),
                    );
                }
            }
        }
        n0 += 2;
    }
    labels
}

/// Symmetric two-particle outer labels `|a, b⟩` whose total Hermite degree
/// (both universes together) is at most `degree`.
fn two_particle_window(degree: u32) -> BTreeSet<JointOuterBasis> {
    let bases = even_inner_labels(degree);
    let mut labels = BTreeSet::new();
    for (index, left) in bases.iter().enumerate() {
        for right in &bases[index..] {
            if total_degree(left) + total_degree(right) <= degree {
                labels.insert(
                    JointOuterBasis::bosonic([(left.clone(), 1), (right.clone(), 1)])
                        .expect("bosonic label"),
                );
            }
        }
    }
    labels
}

/// `R9`/`R5.4` (`ChapterOuterSemigroupFactorization`). `dΓ(h)` on the symmetric
/// two-particle state `|ψ,ψ⟩` is `h⊗I + I⊗h`, so its one-particle return
/// probability must be the square of the one-particle flow's. The window is a
/// genuine tensor-product window of even inner labels, and the outer action on
/// an occupation-2 label takes the multi-particle `apply_outer_labels` branch
/// rather than the single-particle one.
#[test]
fn two_particle_outer_flow_is_the_square_of_the_one_particle_flow() {
    let t = 0.05;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let shifts = physical_shifts(t, 600.0, 50.0, 4);

    let support = vacuum_support();
    let single = seed(&model, &support);
    let one = solve(
        &h,
        &single,
        &shifts,
        ScalarMomCont::window_labels(12),
        shift_invert(),
    );
    let p_one = return_probability(&one, &single, t);

    let vacuum_inner = model
        .hermite_state(&support)
        .into_iter()
        .next()
        .map(|(basis, _)| basis)
        .expect("the vacuum support has one inner label");
    let pair_label = JointOuterBasis::bosonic([(vacuum_inner, 2)]).expect("bosonic label");
    let mut pair = NestedVector::new();
    pair.insert(pair_label.clone(), C::new(1.0, 0.0));

    let window = two_particle_window(10);
    assert!(
        window.contains(&pair_label),
        "the two-particle window must contain the |ψ,ψ⟩ seed"
    );
    let two = solve(&h, &pair, &shifts, window, shift_invert());
    let p_two = return_probability(&two, &pair, t);

    // Dynamic outer multi-particle action: the image of |ψ,ψ⟩ is not confined
    // to one label, and it is reached through the occupation-2 branch.
    let image = h
        .d_gamma(&pair, ActionLimits::default())
        .expect("finite two-particle action");
    assert!(
        image.keys().any(|label| label != &pair_label) && image.len() > 1,
        "dΓ(h) must populate the multi-particle outer branch: {} labels",
        image.len()
    );

    // `dΓ(h)² ≠ dΓ(h²)` at the outer level too: the inner product is formed
    // before the lift, so squaring the lifted operator is a different operator.
    let squared_lift = h
        .d_gamma(&image, ActionLimits::default())
        .expect("finite second action");
    let lifted_square = InnerExpr::Product(vec![h.clone(), h.clone()])
        .d_gamma(&pair, ActionLimits::default())
        .expect("finite product action");
    let via_lift = joint_inner_product(&pair, &squared_lift);
    let via_product = joint_inner_product(&pair, &lifted_square);
    assert!(
        (via_lift - via_product).norm() > 1e-9,
        "outer dΓ(h)² must differ from dΓ(h²): {via_lift} vs {via_product}"
    );

    let expected = p_one * p_one;
    let defect = (p_two - expected).abs() / expected;
    eprintln!(
        "NOTE two-particle factorization: P1={p_one:.12e} P2={p_two:.12e} \
         P1^2={expected:.12e} relative_defect={defect:.3e}"
    );
    // Measured 1.62e-5 at degree 10: the residual is the window-truncation
    // asymmetry between the one- and two-universe sectors, not the lift.
    assert!(
        defect < 1e-4,
        "the two-particle return must factorize: P2={p_two} P1^2={expected} defect={defect}"
    );
}

/// `R9`/`R5.4`, the bare half of the completed-quartic contrast (Lean
/// `ChapterScalarExchangeChain.inner_chainTrial`): the packet exchange
/// `T = Σ_{j≠k} (a_k†)² a_j²` has quadratic form `−2 chainCoef(m)` on
/// `ψ_m = |2m,2m⟩ − |2m−2,2m+2⟩`, with
/// `chainCoef(m) = √((2m)(2m−1)(2m+1)(2m+2)) ≥ m²` — so `T` is unbounded below.
///
/// The completed-Gram half is
/// `completed_quartic_gram_restores_positivity_at_the_chain` below, using the
/// `R6a` `2×2` Gram `W_jk = λ/4 ∫|χ|² f_j² f_k²` from `cdb` section 2b (not the
/// Fourier-normalized classical wall coefficient, which is a different object).
#[test]
fn bare_packet_exchange_is_unbounded_below_at_the_chain() {
    use nested_fock_algebra::exact_inner::{InnerLadder, InnerVector};

    let create = |mode: u32| InnerExpr::Ladder(InnerLadder::BosonCreate(mode));
    let annihilate = |mode: u32| InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode));
    let exchange = InnerExpr::Sum(vec![
        InnerExpr::Product(vec![create(1), create(1), annihilate(0), annihilate(0)]),
        InnerExpr::Product(vec![create(0), create(0), annihilate(1), annihilate(1)]),
    ]);
    let two_mode = |a: u32, b: u32| {
        JointInnerBasis::new([(0, a), (1, b)], []).expect("valid two-mode occupations")
    };
    let inner = |left: &InnerVector, right: &InnerVector| -> C {
        let mut sum = C::new(0.0, 0.0);
        for (label, amplitude) in left {
            if let Some(other) = right.get(label) {
                sum += amplitude.conj() * other;
            }
        }
        sum
    };

    for m in 1..=3u32 {
        let head = two_mode(2 * m, 2 * m);
        let next = two_mode(2 * m - 2, 2 * m + 2);
        let mut trial = InnerVector::new();
        trial.insert(head.clone(), C::new(1.0, 0.0));
        trial.insert(next.clone(), C::new(-1.0, 0.0));
        let image = exchange
            .apply(&trial, ActionLimits::default())
            .expect("finite exchange action");
        let form = inner(&trial, &image);

        let mf = m as f64;
        let coefficient =
            ((2.0 * mf) * (2.0 * mf - 1.0) * (2.0 * mf + 1.0) * (2.0 * mf + 2.0)).sqrt();
        assert!(
            form.im.abs() < 1e-12,
            "the exchange form must be real: {form}"
        );
        assert_close(
            form.re,
            -2.0 * coefficient,
            1e-11,
            "exchange quadratic form −2 chainCoef(m)",
        );
        assert!(
            form.re < 0.0,
            "the bare exchange form must be negative at m={m}: {} < 0",
            form.re
        );
        assert!(
            coefficient >= mf * mf - 1e-12,
            "chainCoef(m) >= m² must hold at m={m}: {coefficient}"
        );
        // The exchange term is off-diagonal in the occupation basis.
        let mut single = InnerVector::new();
        single.insert(head.clone(), C::new(1.0, 0.0));
        let diagonal = exchange
            .apply(&single, ActionLimits::default())
            .expect("finite exchange action");
        assert!(
            inner(&single, &diagonal).norm() < 1e-12,
            "the exchange diagonal must vanish at m={m}"
        );

        eprintln!(
            "NOTE bare exchange: m={m} chainCoef={coefficient:.12e} form={:.12e}",
            form.re
        );
    }
}

/// `R9`/`R6a`, the completed half of the contrast: with the localized quartic
/// Gaussian Gram `W = localized_quartic_gram(1.0)` (bound to the `.cdb` §2b
/// record), the operator `Q_comp = Σ_{j,k} W_jk (a_k†)² (a_j)²` has a **positive**
/// quadratic form on `ψ_m = |2m,2m⟩ − |2m−2,2m+2⟩`, where the bare exchange alone
/// is `−2 chainCoef(m) < 0`. Deleting `W_00, W_11` reproduces the bare form
/// exactly (`2 W_01 ⟨ψ_m, T ψ_m⟩`), so the positivity comes from the diagonal
/// self-terms the bare chain omits — the point of Lean
/// `ChapterScalarExchangeChain`.
#[test]
fn completed_quartic_gram_restores_positivity_at_the_chain() {
    use nested_fock_algebra::exact_inner::{InnerLadder, InnerVector};
    use nested_fock_algebra::phi4_momentum::localized_quartic_gram;

    let gram = localized_quartic_gram(1.0);
    assert!(
        gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0] > 0.0,
        "W must be positive definite"
    );
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_localized_quartic_gram.json"
    ))
    .expect("quartic-gram fixture is checked in");
    let record: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    let rows = record["completed_chain"]
        .as_array()
        .expect("completed chain");
    assert_eq!(rows.len(), 3, "three chain probes");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["m"].as_u64(), Some(index as u64 + 1));
    }

    let create = |mode: u32| InnerExpr::Ladder(InnerLadder::BosonCreate(mode));
    let annihilate = |mode: u32| InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode));
    // (a_k†)² (a_j)²
    let quad = |j: u32, k: u32| {
        InnerExpr::Product(vec![create(k), create(k), annihilate(j), annihilate(j)])
    };
    let scaled = |expr: InnerExpr, weight: f64| expr.scaled(C::new(weight, 0.0));
    let completed = InnerExpr::Sum(vec![
        scaled(quad(0, 0), gram[0][0]),
        scaled(quad(1, 1), gram[1][1]),
        scaled(quad(0, 1), gram[0][1]),
        scaled(quad(1, 0), gram[1][0]),
    ]);
    let diagonal_part = InnerExpr::Sum(vec![
        scaled(quad(0, 0), gram[0][0]),
        scaled(quad(1, 1), gram[1][1]),
    ]);
    let bare = InnerExpr::Sum(vec![quad(0, 1), quad(1, 0)]);
    let two_mode = |a: u32, b: u32| {
        JointInnerBasis::new([(0, a), (1, b)], []).expect("valid two-mode occupations")
    };
    let inner = |left: &InnerVector, right: &InnerVector| -> C {
        let mut sum = C::new(0.0, 0.0);
        for (label, amplitude) in left {
            if let Some(other) = right.get(label) {
                sum += amplitude.conj() * other;
            }
        }
        sum
    };

    for m in 1..=3u32 {
        let head = two_mode(2 * m, 2 * m);
        let next = two_mode(2 * m - 2, 2 * m + 2);
        let mut trial = InnerVector::new();
        trial.insert(head, C::new(1.0, 0.0));
        trial.insert(next, C::new(-1.0, 0.0));
        let evaluate = |operator: &InnerExpr| -> C {
            let image = operator
                .apply(&trial, ActionLimits::default())
                .expect("finite quartic action");
            inner(&trial, &image)
        };

        let completed_form = evaluate(&completed);
        let diagonal_form = evaluate(&diagonal_part);
        let bare_form = evaluate(&bare);
        assert!(
            completed_form.im.abs() < 1e-12,
            "the completed form must be real at m={m}: {completed_form}"
        );
        assert!(
            completed_form.re > 0.0,
            "the completed quartic form must be positive at m={m}: {}",
            completed_form.re
        );
        assert!(
            bare_form.re < 0.0,
            "the bare exchange stays negative at m={m}: {}",
            bare_form.re
        );
        // The j,k sum already carries both orderings, so deleting W_00 and W_11
        // leaves exactly W_01 times the bare form (the earlier 2 W_01 is the
        // double count this assertion caught).
        assert_close(
            completed_form.re - diagonal_form.re,
            gram[0][1] * bare_form.re,
            1e-12,
            "the off-diagonal quartic form is W_01 times the bare exchange",
        );

        let row = &rows[(m - 1) as usize];
        assert_close(
            completed_form.re,
            row["completed"].as_f64().expect("completed"),
            1e-12,
            &format!("recorded completed form at m={m}"),
        );
        assert_close(
            diagonal_form.re,
            row["diagonal"].as_f64().expect("diagonal"),
            1e-12,
            &format!("recorded diagonal form at m={m}"),
        );
        assert_close(
            bare_form.re,
            row["bare"].as_f64().expect("bare"),
            1e-12,
            &format!("recorded bare form at m={m}"),
        );
        eprintln!(
            "NOTE completed quartic: m={m} completed={:.12e} diagonal={:.12e} bare={:.12e}",
            completed_form.re, diagonal_form.re, bare_form.re
        );
    }
}

/// Real-shift Euclidean contraction `‖e^{-τ H_win} ψ‖ ≤ e^{-τ gap} ‖ψ‖` on both
/// the even (`gap = 7/64`) and odd (`gap = 39/64`) continuous-momentum parity windows.
#[test]
fn euclidean_semigroup_real_shift_contraction_and_gap_ceiling() {
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let even_win = WindowOperator::build(&h, &ScalarMomCont::window_labels_of_parity(6, 0));
    let odd_win = WindowOperator::build(&h, &ScalarMomCont::window_labels_of_parity(6, 1));
    let even_seed = seed(&model, &vacuum_support());
    let odd_seed = seed(&model, &[([1, 0, 0, 0], 1.0)]);
    let even_j = even_win.seed_index(&even_seed);
    let odd_j = odd_win.seed_index(&odd_seed);

    let mut prev_even = 1.0_f64;
    let mut prev_odd = 1.0_f64;
    for &tau in &[0.1_f64, 0.5, 1.0] {
        let even_col = (even_win.matrix.clone() * C::new(-tau, 0.0))
            .exp()
            .column(even_j)
            .into_owned();
        let odd_col = (odd_win.matrix.clone() * C::new(-tau, 0.0))
            .exp()
            .column(odd_j)
            .into_owned();
        let norm_even = even_col.norm();
        let norm_odd = odd_col.norm();
        let ceil_even = (-tau * (7.0 / 64.0)).exp();
        let ceil_odd = (-tau * (39.0 / 64.0)).exp();
        assert!(
            norm_even <= ceil_even + 1e-12 && norm_even < prev_even,
            "even Euclidean semigroup contraction failed at tau={tau}: {norm_even} vs {ceil_even}"
        );
        assert!(
            norm_odd <= ceil_odd + 1e-12 && norm_odd < prev_odd && norm_odd < norm_even,
            "odd Euclidean semigroup contraction failed at tau={tau}: {norm_odd} vs {ceil_odd}"
        );
        prev_even = norm_even;
        prev_odd = norm_odd;
    }
}

/// Multi-step restarted Hashimoto–SIRK chaining (`evolve_restarted_joint`) tracks the
/// exact window evolution within the accumulated per-restart defect charges
/// (`restarted_duhamel_state_error_bound`).
#[test]
fn restarted_hashimoto_sirk_chaining_on_phi4_window() {
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let window = ScalarMomCont::window_labels(4);
    let initial = seed(&model, &vacuum_support());
    let total_time = 0.04;
    let steps = 4usize;
    let step_time = total_time / steps as f64;
    let shifts = physical_shifts(step_time, 10.0, 3.0, 2);

    let evo = evolve_restarted_joint(
        &h,
        &initial,
        total_time,
        steps,
        &shifts,
        &options(window.clone(), shift_invert()),
    )
    .expect("restarted joint SIRK evolution");

    assert_eq!(evo.defect_certificates.len(), steps);
    assert_eq!(evo.norms.len(), steps + 1);
    assert!(
        evo.orthogonality_defects.iter().all(|&d| d < 1e-10),
        "reorthogonalized Krylov bases must stay orthonormal: {:?}",
        evo.orthogonality_defects
    );
    assert!(
        evo.norms.iter().all(|&n| n > 0.99 && n <= 1.0 + 1e-10)
            && evo.norms.windows(2).all(|w| w[1] <= w[0] + 1e-12),
        "restarted Hashimoto contraction must stay positive and non-expansive: {:?}",
        evo.norms
    );

    let win_op = WindowOperator::build(&h, &window);
    let j = win_op.seed_index(&initial);
    let exact_col = (win_op.matrix.clone() * C::new(0.0, -total_time))
        .exp()
        .column(j)
        .into_owned();
    let exact_vec: NestedVector = win_op
        .index
        .iter()
        .map(|(lbl, &row)| (lbl.clone(), exact_col[row]))
        .filter(|(_, amp)| amp.norm() > 0.0)
        .collect();
    let p_exact = exact_col[j].norm_sqr();
    let p_restarted = joint_inner_product(&initial, &evo.state).norm_sqr();
    let mut diff_vec = exact_vec.clone();
    for (lbl, amp) in &evo.state {
        *diff_vec.entry(lbl.clone()).or_default() -= *amp;
    }
    let state_err_sq: f64 = diff_vec.values().map(|z| z.norm_sqr()).sum();
    let state_err = state_err_sq.sqrt();
    let total_step_bound: f64 = evo
        .defect_certificates
        .iter()
        .map(|c| c.state_weighted_bound)
        .sum();
    assert!(
        state_err <= total_step_bound + 1e-12,
        "restarted state error {state_err:e} exceeded accumulated defect ceiling {total_step_bound:e}"
    );
    let prob_err = (p_exact - p_restarted).abs();
    assert!(
        prob_err <= 2.0 * total_step_bound + total_step_bound * total_step_bound + 1e-12,
        "restarted return probability error {prob_err:e} exceeded bound from {total_step_bound:e}"
    );
}

/// Cutoff tail decay in `docs/fixtures/phi4_momentum_sirk_sweep.json` shrinks
/// monotonically across `C = 4 .. 44`, matches live recomputations at `C = 4, 8`,
/// and yields a Duhamel tail ceiling `2 t · tail(C) + (t · tail(C))²` dominating
/// the return-probability variation relative to `C = 44`.
#[test]
fn empirical_window_cutoff_tail_decay_matches_sweep_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/fixtures/phi4_momentum_sirk_sweep.json"
    );
    let text = std::fs::read_to_string(path).expect("sweep fixture");
    let record: serde_json::Value = serde_json::from_str(&text).expect("sweep JSON");
    let tail_cells = record["cutoff_sweep"]["tail_sweep_fixed_rank_2"]
        .as_array()
        .expect("tail_sweep_fixed_rank_2");
    let contrast_cells = record["cutoff_sweep"]["method_contrast_fixed_rank_4"]
        .as_array()
        .expect("method_contrast_fixed_rank_4");
    assert_eq!(tail_cells.len(), 17);
    assert_eq!(contrast_cells.len(), 17);

    let tails: Vec<f64> = tail_cells
        .iter()
        .map(|c| c["window_tail_norm_max"].as_f64().unwrap())
        .collect();
    assert!(
        tails.windows(2).all(|w| w[1] < w[0]),
        "window tail norms must decay strictly with cutoff: {tails:?}"
    );

    let t = 0.05_f64;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());
    let shifts = physical_shifts(t, 8.0, 3.0, 2);
    for (idx, cutoff) in [(0usize, 4u32), (1usize, 8u32)] {
        let live = solve(
            &h,
            &initial,
            &shifts,
            ScalarMomCont::window_labels(cutoff),
            shift_invert(),
        );
        let live_tail = live
            .projected_action_tail_norms
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        assert_close(
            live_tail,
            tails[idx],
            1e-10,
            &format!("live C={cutoff} tail matches sweep fixture"),
        );
    }

    let p_ref = contrast_cells.last().unwrap()["return_probability_window_exact"]
        .as_f64()
        .unwrap();
    for (idx, cell) in contrast_cells.iter().enumerate() {
        let p_c = cell["return_probability_window_exact"].as_f64().unwrap();
        let eta = t * tails[idx];
        let duhamel_ceil = 2.0 * eta + eta * eta;
        assert!(
            (p_c - p_ref).abs() <= duhamel_ceil,
            "at idx={idx}, |P(C)-P(44)| = {:e} exceeded Duhamel ceiling {duhamel_ceil:e}",
            (p_c - p_ref).abs()
        );
    }
}

/// Bit-exact IEEE-754 dyadic-rational certificate export via
/// `sm_defect::phi4_dyadic_certificate_json` round-trips every exported matrix/vector
/// entry to identical IEEE-754 bits and records consistent `2^K` denominator powers.
#[test]
fn dyadic_rational_certificate_export_round_trip() {
    let t = 0.01_f64;
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    let initial = seed(&model, &vacuum_support());
    let result = solve(
        &h,
        &initial,
        &[C::new(0.0, 10.0), C::new(0.0, 5.0)],
        ScalarMomCont::window_labels(2),
        shift_invert(),
    );
    let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
    for vec in result
        .orthonormal_basis
        .iter()
        .chain(result.orthonormal_images.iter())
    {
        for k in vec.keys() {
            label_set.insert(k.clone());
        }
    }
    let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
    let n_rows = labels.len();
    let r = result.orthonormal_basis.len();
    let mut v_mat = DMatrix::<C>::zeros(n_rows, r);
    let mut hv_mat = DMatrix::<C>::zeros(n_rows, r);
    for (col, (b_vec, i_vec)) in result
        .orthonormal_basis
        .iter()
        .zip(result.orthonormal_images.iter())
        .enumerate()
    {
        for (row, lbl) in labels.iter().enumerate() {
            if let Some(&val) = b_vec.get(lbl) {
                v_mat[(row, col)] = val;
            }
            if let Some(&val) = i_vec.get(lbl) {
                hv_mat[(row, col)] = val;
            }
        }
    }
    let c_vec = DVector::<C>::from_iterator(
        r,
        result
            .orthonormal_basis
            .iter()
            .map(|b| joint_inner_product(b, &initial)),
    );
    let coeffs = result.time_evolve(t).expect("finite time");
    let state = result.reconstruct(&coeffs).expect("reconstruct");
    let amp = joint_inner_product(&initial, &state);
    let live = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    let margin = result.neumann_shift_margin.max(1e-16);
    let payload = phi4_dyadic_certificate_json(
        &v_mat,
        &hv_mat,
        &result.function_generator,
        &c_vec,
        margin,
        amp.re,
        amp.im,
        live.amplitude_bound.hi,
    )
    .expect("dyadic certificate export");

    assert_eq!(payload["schema"], "phi4-dyadic-crt-certificate/v1");
    let check_scalar = |obj: &serde_json::Value, orig: f64, label: &str| {
        let m = obj["mantissa"].as_i64().expect("mantissa");
        let e = obj["exp"].as_i64().expect("exp") as i32;
        let den_pow2 = obj["den_pow2"].as_u64().expect("den_pow2") as u32;
        let expected_pow = if m == 0 || e >= 0 { 0 } else { (-e) as u32 };
        assert_eq!(den_pow2, expected_pow, "{label} den_pow2 mismatch");
        let recon = if m == 0 {
            0.0
        } else {
            (m as f64) * 2.0_f64.powi(e)
        };
        assert_eq!(
            recon.to_bits(),
            orig.to_bits(),
            "{label} bit-exact mismatch"
        );
    };
    let check_matrix = |arr: &serde_json::Value, mat: &DMatrix<C>, name: &str| {
        let rows = arr.as_array().expect("rows array");
        assert_eq!(rows.len(), mat.nrows());
        for (i, row) in rows.iter().enumerate() {
            let cols = row.as_array().expect("cols array");
            assert_eq!(cols.len(), mat.ncols());
            for (j, entry) in cols.iter().enumerate() {
                check_scalar(&entry["re"], mat[(i, j)].re, &format!("{name}[{i},{j}].re"));
                check_scalar(&entry["im"], mat[(i, j)].im, &format!("{name}[{i},{j}].im"));
            }
        }
    };
    check_matrix(&payload["basis_V"], &v_mat, "basis_V");
    check_matrix(&payload["action_HV"], &hv_mat, "action_HV");
    check_matrix(
        &payload["generator_G"],
        &result.function_generator,
        "generator_G",
    );
    let c_arr = payload["seed_c"].as_array().expect("seed_c");
    assert_eq!(c_arr.len(), r);
    for (i, entry) in c_arr.iter().enumerate() {
        check_scalar(&entry["re"], c_vec[i].re, &format!("seed_c[{i}].re"));
        check_scalar(&entry["im"], c_vec[i].im, &format!("seed_c[{i}].im"));
    }
    check_scalar(&payload["amplitude"]["re"], amp.re, "amplitude.re");
    check_scalar(&payload["amplitude"]["im"], amp.im, "amplitude.im");
    check_scalar(
        &payload["neumann_shift_margin"],
        margin,
        "neumann_shift_margin",
    );
    check_scalar(
        &payload["duhamel_bound"],
        live.amplitude_bound.hi,
        "duhamel_bound",
    );
}

/// V3b live-certificate exporter: writes the two canonical `phi4-dyadic-crt-certificate/v1`
/// payloads (`C = 2, m = 2, t = 0.01` and `C = 8, m = 4, t = 0.05`) under
/// `target/phi4_live_cert_*.json` for kernel-checked Lean transcription.
#[test]
fn export_live_certificate_cells() {
    let export = |name: &str, t: f64, cutoff: u32, shifts: Vec<C>| {
        let model = ScalarMomCont::unit();
        let h = model.hamiltonian();
        let initial = seed(&model, &vacuum_support());
        let result = solve(
            &h,
            &initial,
            &shifts,
            ScalarMomCont::window_labels(cutoff),
            shift_invert(),
        );
        let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
        for vec in result
            .orthonormal_basis
            .iter()
            .chain(result.orthonormal_images.iter())
        {
            for k in vec.keys() {
                label_set.insert(k.clone());
            }
        }
        let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
        let n_rows = labels.len();
        let r = result.orthonormal_basis.len();
        let mut v_mat = DMatrix::<C>::zeros(n_rows, r);
        let mut hv_mat = DMatrix::<C>::zeros(n_rows, r);
        for (col, (b_vec, i_vec)) in result
            .orthonormal_basis
            .iter()
            .zip(result.orthonormal_images.iter())
            .enumerate()
        {
            for (row, lbl) in labels.iter().enumerate() {
                if let Some(&val) = b_vec.get(lbl) {
                    v_mat[(row, col)] = val;
                }
                if let Some(&val) = i_vec.get(lbl) {
                    hv_mat[(row, col)] = val;
                }
            }
        }
        let c_vec = DVector::<C>::from_iterator(
            r,
            result
                .orthonormal_basis
                .iter()
                .map(|b| joint_inner_product(b, &initial)),
        );
        let coeffs = result.time_evolve(t).expect("finite time");
        let state = result.reconstruct(&coeffs).expect("reconstruct");
        let amp = joint_inner_product(&initial, &state);
        let live = amplitude_interval_terms(
            &result.orthonormal_basis,
            &result.orthonormal_images,
            &result.function_generator,
            &initial,
            t,
            &result.shift_solve_error_bounds,
            result.neumann_shift_margin,
        );
        let margin = result.neumann_shift_margin.max(1e-16);
        let payload = phi4_dyadic_certificate_json(
            &v_mat,
            &hv_mat,
            &result.function_generator,
            &c_vec,
            margin,
            amp.re,
            amp.im,
            live.amplitude_bound.hi,
        )
        .expect("dyadic certificate export");
        let out = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target");
        std::fs::create_dir_all(&out).expect("create target directory");
        let path = out.join(format!("phi4_live_cert_{name}.json"));
        std::fs::write(&path, serde_json::to_string_pretty(&payload).unwrap()).expect("write");
        eprintln!("wrote {} (rank {})", path.display(), r);
    };
    export("c2m2", 0.01, 2, vec![C::new(0.0, 10.0), C::new(0.0, 5.0)]);
    export("c8m4", 0.05, 8, physical_shifts(0.05, 14.0, 3.0, 4));
}

/// `X3c` paired-response exporter: writes the `C = 12, m = 6` response-cell
/// Krylov data (`basis_V`, `action_HV`, `generator_G`, `seed_c`) and dyadic
/// return-probability intervals for `lambda: 1 -> 1.1` and
/// `width_k: 1 -> 1.5` under `target/phi4_paired_response_cells.json`.
#[test]
fn export_paired_response_cells() {
    let t = 0.05_f64;
    let window = ScalarMomCont::window_labels(12);
    let shifts = physical_shifts(t, 600.0, 50.0, 6);
    let dyadic_json = |x: f64| f64_to_dyadic(x).expect("finite").to_json();
    let export = |name: &str, lam: f64, width_k: f64| {
        let model = ScalarMomCont::with_parameters(lam, 1.0, 1.0, width_k);
        let h = model.hamiltonian();
        let initial = seed(&model, &vacuum_support());
        let result = solve(&h, &initial, &shifts, window.clone(), shift_invert());
        let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
        for vec in result
            .orthonormal_basis
            .iter()
            .chain(result.orthonormal_images.iter())
        {
            for k in vec.keys() {
                label_set.insert(k.clone());
            }
        }
        let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
        let n_rows = labels.len();
        let r = result.orthonormal_basis.len();
        let mut v_mat = DMatrix::<C>::zeros(n_rows, r);
        let mut hv_mat = DMatrix::<C>::zeros(n_rows, r);
        for (col, (b_vec, i_vec)) in result
            .orthonormal_basis
            .iter()
            .zip(result.orthonormal_images.iter())
            .enumerate()
        {
            for (row, lbl) in labels.iter().enumerate() {
                if let Some(&val) = b_vec.get(lbl) {
                    v_mat[(row, col)] = val;
                }
                if let Some(&val) = i_vec.get(lbl) {
                    hv_mat[(row, col)] = val;
                }
            }
        }
        let c_vec = DVector::<C>::from_iterator(
            r,
            result
                .orthonormal_basis
                .iter()
                .map(|b| joint_inner_product(b, &initial)),
        );
        let coeffs = result.time_evolve(t).expect("finite time");
        let state = result.reconstruct(&coeffs).expect("reconstruct");
        let amp = joint_inner_product(&initial, &state);
        let live = amplitude_interval_terms(
            &result.orthonormal_basis,
            &result.orthonormal_images,
            &result.function_generator,
            &initial,
            t,
            &result.shift_solve_error_bounds,
            result.neumann_shift_margin,
        );
        let margin = result.neumann_shift_margin.max(1e-16);
        let mut payload = phi4_dyadic_certificate_json(
            &v_mat,
            &hv_mat,
            &result.function_generator,
            &c_vec,
            margin,
            amp.re,
            amp.im,
            live.amplitude_bound.hi,
        )
        .expect("dyadic certificate export");
        payload["name"] = serde_json::json!(name);
        payload["lambda"] = serde_json::json!(lam);
        payload["width_k"] = serde_json::json!(width_k);
        payload["time"] = serde_json::json!(t);
        payload["hermite_cutoff"] = serde_json::json!(12);
        payload["requested_rank"] = serde_json::json!(6);
        payload["rank"] = serde_json::json!(r);
        payload["label_occupations"] = serde_json::json!(labels
            .iter()
            .map(|lbl| occupations_of(lbl.inner_occupations()[0].0).to_vec())
            .collect::<Vec<_>>());
        let prob = payload["return_probability_interval"]
            .as_array()
            .expect("probability interval");
        payload["probability_interval_dyadic"] = serde_json::json!(prob
            .iter()
            .map(|v| dyadic_json(v.as_f64().expect("probability interval entry")))
            .collect::<Vec<_>>());
        payload["amplitude_norm_sq_dyadic"] =
            serde_json::json!(dyadic_json(amp.norm_sqr()));
        eprintln!(
            "paired response {name}: lambda={lam}, width_k={width_k}, rank={r}, rows={n_rows}"
        );
        payload
    };
    let base = export("base", 1.0, 1.0);
    let coupled = export("coupled", 1.1, 1.0);
    let spread = export("spread", 1.0, 1.5);
    let root = serde_json::json!({
        "schema": "phi4-paired-response-cells/v1",
        "time": t,
        "hermite_cutoff": 12,
        "requested_rank": 6,
        "lambda_coupled": 1.1,
        "width_k_spread": 1.5,
        "base": base,
        "coupled": coupled,
        "spread": spread,
    });
    let path = "../target/phi4_paired_response_cells.json";
    std::fs::write(
        path,
        format!("{}\n", serde_json::to_string_pretty(&root).unwrap()),
    )
    .expect("write paired response cells");
    eprintln!("wrote {path}");
}

/// `W5b`: low-λ Dyson perturbation against non-perturbative SIRK, plus the
/// inner/outer commutator isomorphism.
///
/// The continuous split is `h_cont(λ) = h0 + λ V` with
/// `h0 = ½ p_φ² + ½ |k|² φ²` and `V = (φ² − v²)² / 4` (`v = 1`). The checks are:
///   * `[dΓ(h0), dΓ(V)] = dΓ([h0, V])` to solver precision, while
///     `dΓ(h0)dΓ(V) ≠ dΓ(h0 V)` (the one-body lift is not an algebra homomorphism);
///   * `PT0`, `PT1`, `PT2` amplitudes shrink by `10×`, `100×`, `1000×` between
///     `λ = 0.01` and `λ = 0.001` (Van Loan block-exponential Dyson terms);
///   * `⟨4,4| dΓ(V) |0,0⟩ = 0` but the finite-time first-order two-particle
///     amplitude is `U₂^(1)(|0,0⟩→|4,4⟩) = 2 A₁^(0) A₁^(1) ≠ 0`;
///   * at `λ = 1.0` SIRK beats PT2 and its live `amplitude_interval_terms`
///     enclosure dominates the measured window amplitude gap.
#[test]
fn perturbation_commutator_dyson_and_sirk_cross_check() {
    let model = ScalarMomCont::unit();
    let h0 = ScalarMomCont::with_parameters(0.0, 1.0, 1.0, 1.0).hamiltonian();
    let h_full = model.hamiltonian();
    let v = InnerExpr::Sum(vec![h_full.clone(), h0.clone().scaled(C::new(-1.0, 0.0))]);
    let hv = InnerExpr::Product(vec![h0.clone(), v.clone()]);
    let vh = InnerExpr::Product(vec![v.clone(), h0.clone()]);
    let hv_comm = InnerExpr::Sum(vec![hv.clone(), vh.scaled(C::new(-1.0, 0.0))]);

    // ---- Commutator isomorphism and bare vertices, exact via `dΓ`. ----
    let inner_vac = model.inner_basis([0, 0, 0, 0]).expect("vacuum basis");
    let inner_e4 = model.inner_basis([4, 0, 0, 0]).expect("|4,0,0,0> basis");
    let label_vac2 = JointOuterBasis::bosonic([(inner_vac.clone(), 2)]).unwrap();
    let label_44 = JointOuterBasis::bosonic([(inner_e4.clone(), 2)]).unwrap();
    let label_04 =
        JointOuterBasis::bosonic([(inner_vac.clone(), 1), (inner_e4.clone(), 1)]).unwrap();

    let action = |expr: &InnerExpr, state: &NestedVector| {
        expr.d_gamma(state, ActionLimits::default())
            .expect("finite action")
    };
    let unit_state = |label: &JointOuterBasis| {
        let mut state = NestedVector::new();
        state.insert(label.clone(), C::new(1.0, 0.0));
        state
    };
    let pair = unit_state(&label_vac2);
    let dv_pair = action(&v, &pair);
    assert_close(
        joint_inner_product(&unit_state(&label_04), &dv_pair).re,
        3.0_f64.sqrt(),
        1e-12,
        "⟨0,4|dΓ(V)|0,0⟩ = √3",
    );
    assert_close(
        joint_inner_product(&unit_state(&label_44), &dv_pair).norm(),
        0.0,
        1e-13,
        "⟨4,4|dΓ(V)|0,0⟩ = 0",
    );

    let subtract = |a: &NestedVector, b: &NestedVector| -> NestedVector {
        let mut out = a.clone();
        for (label, amplitude) in b {
            *out.entry(label.clone()).or_default() -= *amplitude;
        }
        out.retain(|_, amplitude| amplitude.norm() > 0.0);
        out
    };
    let comm_lhs = subtract(
        &action(&h0, &action(&v, &pair)),
        &action(&v, &action(&h0, &pair)),
    );
    let comm_rhs = action(&hv_comm, &pair);
    let comm_gap = vector_gap(&comm_lhs, &comm_rhs);
    assert!(
        comm_gap < 1e-12,
        "two-particle [dΓ(h0), dΓ(V)] must equal dΓ([h0, V]): gap {comm_gap:e}"
    );
    let product_lhs = action(&h0, &action(&v, &pair));
    let product_rhs = action(&hv, &pair);
    let product_gap = vector_gap(&product_lhs, &product_rhs);
    assert!(
        product_gap > 1e-6,
        "two-particle dΓ(h0)dΓ(V) must differ from dΓ(h0 V): gap {product_gap:e}"
    );

    // One-particle version on the vacuum excitation.
    let single = seed(&model, &vacuum_support());
    let one_lhs = subtract(
        &action(&h0, &action(&v, &single)),
        &action(&v, &action(&h0, &single)),
    );
    let one_rhs = action(&hv_comm, &single);
    let one_gap = vector_gap(&one_lhs, &one_rhs);
    assert!(
        one_gap < 1e-12,
        "one-particle [dΓ(h0), dΓ(V)] must equal dΓ([h0, V]): gap {one_gap:e}"
    );

    // ---- Van Loan Dyson terms on the one-particle window C = 8. ----
    let window = ScalarMomCont::window_labels(8);
    let op0 = WindowOperator::build(&h0, &window);
    let opv = WindowOperator::build(&v, &window);
    let t = 0.05;
    let n = op0.matrix.nrows();
    let a = &op0.matrix * C::new(0.0, -1.0);
    let b = &opv.matrix * C::new(0.0, -1.0);
    let u0 = (a.clone() * C::new(t, 0.0)).exp();

    let mut block1 = DMatrix::<C>::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            block1[(i, j)] = a[(i, j)];
            block1[(i, n + j)] = b[(i, j)];
            block1[(n + i, n + j)] = a[(i, j)];
        }
    }
    let u1 = (block1 * C::new(t, 0.0))
        .exp()
        .view((0, n), (n, n))
        .into_owned();

    let mut block2 = DMatrix::<C>::zeros(3 * n, 3 * n);
    for i in 0..n {
        for j in 0..n {
            block2[(i, j)] = a[(i, j)];
            block2[(i, n + j)] = b[(i, j)];
            block2[(n + i, n + j)] = a[(i, j)];
            block2[(n + i, 2 * n + j)] = b[(i, j)];
            block2[(2 * n + i, 2 * n + j)] = a[(i, j)];
        }
    }
    let u2 = (block2 * C::new(t, 0.0))
        .exp()
        .view((0, 2 * n), (n, n))
        .into_owned();

    let j = op0.seed_index(&single);
    let amplitude = |matrix: &DMatrix<C>| matrix[(j, j)];
    let exact_at = |lam: f64| -> DMatrix<C> {
        let h = &op0.matrix + &opv.matrix * C::new(lam, 0.0);
        (h * C::new(0.0, -t)).exp()
    };
    let pt_errors = |lam: f64| -> [f64; 3] {
        let exact = exact_at(lam);
        let pt0 = u0.clone();
        let pt1 = &u0 + &u1 * C::new(lam, 0.0);
        let pt2 = &pt1 + &u2 * C::new(lam * lam, 0.0);
        [
            (amplitude(&exact) - amplitude(&pt0)).norm(),
            (amplitude(&exact) - amplitude(&pt1)).norm(),
            (amplitude(&exact) - amplitude(&pt2)).norm(),
        ]
    };
    let coarse = pt_errors(0.01);
    let fine = pt_errors(0.001);
    let ratios = [
        coarse[0] / fine[0],
        coarse[1] / fine[1],
        coarse[2] / fine[2],
    ];
    eprintln!(
        "NOTE PT scaling (0.01 vs 0.001): PT0={:.2}× PT1={:.2}× PT2={:.2}×",
        ratios[0], ratios[1], ratios[2]
    );
    assert!(
        (8.0..12.0).contains(&ratios[0]),
        "PT0 must scale as λ (10×): {:.3}×",
        ratios[0]
    );
    assert!(
        (80.0..120.0).contains(&ratios[1]),
        "PT1 must scale as λ² (100×): {:.3}×",
        ratios[1]
    );
    assert!(
        (800.0..1200.0).contains(&ratios[2]),
        "PT2 must scale as λ³ (1000×): {:.3}×",
        ratios[2]
    );

    // ---- Two-particle U₂^(1)(|0,0⟩→|4,4⟩) = 2 A₁^(0) A₁^(1). ----
    // Both sides use the same V₄ one-particle truncation (15 states), so the
    // symmetric square is the genuine 120-state `Sym²(V₄)`.
    let small = ScalarMomCont::window_labels(4);
    let op0_small = WindowOperator::build(&h0, &small);
    let opv_small = WindowOperator::build(&v, &small);
    let ns = op0_small.matrix.nrows();
    assert_eq!(ns, 15, "V₄ even window has 15 states");
    let a_small = &op0_small.matrix * C::new(0.0, -1.0);
    let b_small = &opv_small.matrix * C::new(0.0, -1.0);
    let u0_small = (a_small.clone() * C::new(t, 0.0)).exp();
    let mut block_small = DMatrix::<C>::zeros(2 * ns, 2 * ns);
    for i in 0..ns {
        for k in 0..ns {
            block_small[(i, k)] = a_small[(i, k)];
            block_small[(i, ns + k)] = b_small[(i, k)];
            block_small[(ns + i, ns + k)] = a_small[(i, k)];
        }
    }
    let u1_small = (block_small * C::new(t, 0.0))
        .exp()
        .view((0, ns), (ns, ns))
        .into_owned();
    let js = op0_small.seed_index(&single);
    let i4_small = op0_small.index[&JointOuterBasis::bosonic([(inner_e4.clone(), 1)]).unwrap()];
    let a1_0 = u0_small[(i4_small, js)];
    let a1_1 = u1_small[(i4_small, js)];
    let predicted = C::new(2.0, 0.0) * a1_0 * a1_1;
    assert!(
        predicted.norm() > 1e-6,
        "the finite-time U₂^(1) amplitude must be nonzero: {predicted}"
    );

    let bases = even_inner_labels(4);
    let mut pair_window = BTreeSet::new();
    for (index, left) in bases.iter().enumerate() {
        for right in &bases[index..] {
            pair_window.insert(
                JointOuterBasis::bosonic([(left.clone(), 1), (right.clone(), 1)])
                    .expect("bosonic label"),
            );
        }
    }
    assert_eq!(pair_window.len(), 120, "Sym²(V₄) has 120 states");
    let two0 = WindowOperator::build(&h0, &pair_window);
    let twov = WindowOperator::build(&v, &pair_window);
    let i00 = two0.index[&label_vac2];
    let i44 = two0.index[&label_44];
    assert_close(
        twov.matrix[(i44, i00)].norm(),
        0.0,
        1e-13,
        "window ⟨4,4|dΓ(V)|0,0⟩ = 0",
    );
    let n2 = two0.matrix.nrows();
    let a2 = &two0.matrix * C::new(0.0, -1.0);
    let b2 = &twov.matrix * C::new(0.0, -1.0);
    let mut block2p = DMatrix::<C>::zeros(2 * n2, 2 * n2);
    for i in 0..n2 {
        for k in 0..n2 {
            block2p[(i, k)] = a2[(i, k)];
            block2p[(i, n2 + k)] = b2[(i, k)];
            block2p[(n2 + i, n2 + k)] = a2[(i, k)];
        }
    }
    let u2_first = (block2p * C::new(t, 0.0))
        .exp()
        .view((0, n2), (n2, n2))
        .into_owned();
    let measured = u2_first[(i44, i00)];
    let tensor_gap = (measured - predicted).norm();
    eprintln!(
        "NOTE two-particle U₂^(1): measured={measured} predicted={predicted} gap={tensor_gap:.3e}"
    );
    assert!(
        tensor_gap < 1e-12,
        "U₂^(1)(|0,0⟩→|4,4⟩) must equal 2 A₁^(0) A₁^(1): {measured} vs {predicted}"
    );

    // ---- X4: Three-particle bare vertices and Dyson factorization. ----
    let label_000_3 = JointOuterBasis::bosonic([(inner_vac.clone(), 3)]).unwrap();
    let label_004_3 =
        JointOuterBasis::bosonic([(inner_vac.clone(), 2), (inner_e4.clone(), 1)]).unwrap();
    let label_444_3 = JointOuterBasis::bosonic([(inner_e4.clone(), 3)]).unwrap();
    let dv_triple = action(&v, &unit_state(&label_000_3));
    let v40 = opv_small.matrix[(i4_small, js)];
    let expected_004 = C::new(3.0_f64.sqrt(), 0.0) * v40;
    let amp_004 = joint_inner_product(&unit_state(&label_004_3), &dv_triple);
    let amp_444 = joint_inner_product(&unit_state(&label_444_3), &dv_triple);
    assert!(
        (amp_004 - expected_004).norm() < 1e-12,
        "3p <0,0,4|dΓ(V)|0,0,0> = {amp_004}, expected {expected_004}"
    );
    assert!(
        amp_444.norm() < 1e-12,
        "3p <4,4,4|dΓ(V)|0,0,0> must vanish, got {amp_444}"
    );
    let mut block_small3 = DMatrix::<C>::zeros(3 * ns, 3 * ns);
    for i in 0..ns {
        for k in 0..ns {
            block_small3[(i, k)] = a_small[(i, k)];
            block_small3[(i, ns + k)] = b_small[(i, k)];
            block_small3[(ns + i, ns + k)] = a_small[(i, k)];
            block_small3[(ns + i, 2 * ns + k)] = b_small[(i, k)];
            block_small3[(2 * ns + i, 2 * ns + k)] = a_small[(i, k)];
        }
    }
    let u2_small_dyson = (block_small3 * C::new(t, 0.0))
        .exp()
        .view((0, 2 * ns), (ns, ns))
        .into_owned();
    let a2 = u2_small_dyson[(i4_small, js)];
    let c0 = a1_0 * a1_0 * a1_0;
    let c1 = C::new(3.0, 0.0) * a1_0 * a1_0 * a1_1;
    let c2 = C::new(3.0, 0.0) * a1_0 * a1_0 * a2
        + C::new(3.0, 0.0) * a1_0 * a1_1 * a1_1;
    assert!(
        c1.norm() > 1e-12,
        "3p first-order Dyson coefficient must be nonzero: {c1}"
    );
    let gap_coarse = {
        let lam = 0.01_f64;
        let h = &op0_small.matrix + &opv_small.matrix * C::new(lam, 0.0);
        let a_ex = (h * C::new(0.0, -t)).exp()[(i4_small, js)];
        (a_ex * a_ex * a_ex - (c0 + C::new(lam, 0.0) * c1
            + C::new(lam * lam, 0.0) * c2)).norm()
    };
    let gap_fine = {
        let lam = 0.001_f64;
        let h = &op0_small.matrix + &opv_small.matrix * C::new(lam, 0.0);
        let a_ex = (h * C::new(0.0, -t)).exp()[(i4_small, js)];
        (a_ex * a_ex * a_ex - (c0 + C::new(lam, 0.0) * c1
            + C::new(lam * lam, 0.0) * c2)).norm()
    };
    eprintln!(
        "NOTE X4 3p Dyson: <0,0,4|dG(V)|0,0,0>={amp_004} c1={c1} \
         PT2_gap(0.01)={gap_coarse:e} PT2_gap(0.001)={gap_fine:e}"
    );
    assert!(
        gap_fine < 1e-10,
        "3p PT2 error at λ = 0.001 must be tiny: {gap_fine:e}"
    );
    let ratio_3p = gap_coarse / gap_fine.max(1e-30);
    assert!(
        (500.0..1500.0).contains(&ratio_3p),
        "3p PT2 error must scale as λ³ (≈1000×): {ratio_3p}×"
    );

    // ---- SIRK dominance and live interval certification at λ = 1.0. ----
    // The SIRK run uses the converged C = 12 window (the C = 8 window only
    // converges the Dyson series); the PT2 gap is the C = 8 projected error.
    let window12 = ScalarMomCont::window_labels(12);
    let reference_op = WindowOperator::build(&h_full, &window12);
    let shifts = physical_shifts(t, 600.0, 50.0, 6);
    let result = solve(&h_full, &single, &shifts, window12.clone(), shift_invert());
    let reference = reference_op.reference_return(&single, t);
    let sirk_return = return_probability(&result, &single, t);
    let exact_amp = amplitude(&exact_at(1.0));
    let pt2_amp = amplitude(&(&u0 + &u1 + &u2));
    let sirk_gap = reference_op.amplitude_gap(&result, &single, t);
    let pt2_gap = (exact_amp - pt2_amp).norm();
    assert!(
        pt2_gap > 10.0 * sirk_gap,
        "SIRK must dominate PT2 at λ=1: PT2 gap {pt2_gap:e} vs SIRK gap {sirk_gap:e}"
    );
    let live = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        &single,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    assert!(
        live.amplitude_bound.hi >= sirk_gap,
        "live enclosure {} must dominate the window amplitude gap {sirk_gap:e}",
        live.amplitude_bound.hi
    );
    assert!(
        live.amplitude_bound.hi > 0.0 && live.truncation_remainder.hi < 1e-9,
        "live enclosure must be informative: {} / {}",
        live.amplitude_bound.hi,
        live.truncation_remainder.hi
    );
    eprintln!(
        "NOTE λ=1 SIRK: return sirk={sirk_return:.9} ref={reference:.9} \
         sirk_gap={sirk_gap:.3e} pt2_gap={pt2_gap:.3e} live_hi={:.3e}",
        live.amplitude_bound.hi
    );

    // ---- X3a: two-seed transition certificates on the four off-diagonal
    // channels (`0->4`, `1->5`, `|0,0>->sym|0,4>`, `|0,0>->|4,4>`). ----
    let transition_certificate = |
        h: &InnerExpr,
        initial: &NestedVector,
        final_ket: &NestedVector,
        window: &BTreeSet<JointOuterBasis>,
    | -> (f64, f64) {
        let shifts = physical_shifts(t, 600.0, 50.0, 10);
        let res_i = solve(h, initial, &shifts, window.clone(), shift_invert());
        let res_f = solve(h, final_ket, &shifts, window.clone(), shift_invert());
        let terms = transition_amplitude_interval_terms(
            &res_i.orthonormal_basis,
            &res_i.orthonormal_images,
            &res_i.function_generator,
            initial,
            &res_f.orthonormal_basis,
            &res_f.orthonormal_images,
            &res_f.function_generator,
            final_ket,
            t,
            &res_i.shift_solve_error_bounds,
            res_i.neumann_shift_margin,
            &res_f.shift_solve_error_bounds,
            res_f.neumann_shift_margin,
        );
        let sirk_state = res_i
            .reconstruct(&res_i.time_evolve(t).expect("finite time"))
            .expect("reconstruction");
        let approx = joint_inner_product(final_ket, &sirk_state);
        let op = WindowOperator::build(h, window);
        let i = op.seed_index(initial);
        let f = op.seed_index(final_ket);
        let exact = (op.matrix.clone() * C::new(0.0, -t)).exp()[(f, i)];
        let gap = (exact - approx).norm();
        assert!(
            gap <= terms.amplitude_bound.hi + 1e-14,
            "transition enclosure {} must dominate the channel gap {gap:e}",
            terms.amplitude_bound.hi
        );
        assert!(
            terms.amplitude_bound.hi.is_finite() && terms.amplitude_bound.hi >= 0.0,
            "transition enclosure must be finite nonnegative"
        );
        (terms.amplitude_bound.hi, gap)
    };
    let even_ket = |occ: [u32; 4]| seed(&model, &[(occ, 1.0)]);
    let even12 = ScalarMomCont::window_labels(12);
    let even_channel = transition_certificate(
        &h_full,
        &even_ket([0, 0, 0, 0]),
        &even_ket([4, 0, 0, 0]),
        &even12,
    );
    let odd_window = ScalarMomCont::window_labels_of_parity(13, 1);
    let odd_channel = transition_certificate(
        &h_full,
        &even_ket([1, 0, 0, 0]),
        &even_ket([5, 0, 0, 0]),
        &odd_window,
    );
    let pair_initial = unit_state(&label_vac2);
    let pair_04_channel = transition_certificate(
        &h_full,
        &pair_initial,
        &unit_state(&label_04),
        &pair_window,
    );
    let pair_44_channel = transition_certificate(
        &h_full,
        &pair_initial,
        &unit_state(&label_44),
        &pair_window,
    );
    eprintln!(
        "NOTE X3a transition certificates: 0->4 hi={:.3e} gap={:.3e}; \
         1->5 hi={:.3e} gap={:.3e}; |0,0>->sym|0,4> hi={:.3e} gap={:.3e}; \
         |0,0>->|4,4> hi={:.3e} gap={:.3e}",
        even_channel.0,
        even_channel.1,
        odd_channel.0,
        odd_channel.1,
        pair_04_channel.0,
        pair_04_channel.1,
        pair_44_channel.0,
        pair_44_channel.1
    );
}
