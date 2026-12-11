//! UL4 — R15's figures as `TRL-U` obligations (the coupled leg).
//!
//! `pcnl/tests/r15_parity.rs` pins the `S0–S6` numbers against the Lean facts
//! inside `pcnl`; `prob_kernel::whyml` re-checks `TRL-U` witnesses as integer
//! goals. Neither of those, on its own, says the two speak about the same
//! numbers — that gap is what this file closes: the figure is computed by
//! **pcnl's** own kernel, converted exactly (a dyadic `f64` is a rational, not
//! an approximation here), and handed to the `TRL-U` emitter as a witness.
//!
//! The `S2` KL/TV pair is the vehicle because it is exactly representable: two
//! three-point distributions with quarter-mass differences have total-variation
//! distance exactly `1/4`, so `tv_distance` can be compared to the `Rat` the
//! goal states with `==` rather than a tolerance. A tolerance would let the two
//! legs drift about the figure, which is precisely what the parity pin exists
//! to prevent.
//!
//! Every goal is a closed integer fact, so `why3 prove -P alt-ergo` deciding
//! the module is the same claim the Rust leg's own falsification tests make: a
//! witness that is not the theorem's leaves a goal unprovable. An absent
//! engine is a skip here, never a pass.

use pcnl::ensemble_diag::tv_distance;
use prob_kernel::usmk::{
    decide_gram, gram_matrix, ln_enclosure, Enclosure, ProbVec, Rat, DEFAULT_LN_TERMS,
};
use prob_kernel::whyml::{trl_u_emit, TrlUDeclaration, TRL_U_THEORY_GOALS};
use unfer_protocol::WhymlOp;

/// The R15 `S2` pair: `p` puts half its mass on the first point, `q` on the
/// last, and the quarter-masses differ on exactly those two points, so
/// `TV(p, q) = ½·(¼ + ¼) = ¼`.
fn r15_s2_pair() -> (Vec<f64>, Vec<f64>) {
    (vec![0.5, 0.25, 0.25], vec![0.25, 0.25, 0.5])
}

/// The declarations every test below states: the TV figure as a `Rat`, `p` as a
/// `ProbVec` on the simplex, `ln 2` as the enclosure the KL side of the same
/// packet is bracketed by, and a `decideGram` certificate for the basis the
/// ensemble diagnostics are stated over.
fn declarations() -> Vec<TrlUDeclaration> {
    let (p, q) = r15_s2_pair();
    let tv = tv_distance(&p, &q).expect("the S2 pair is a pair of distributions");
    let tv_rat = Rat::from_f64_exact(tv).expect("a dyadic f64 is a rational");
    // The coupling, stated as an equality: pcnl's number *is* the rational the
    // goal will name. If `tv_distance` ever changes definition, this fails
    // before any goal is emitted.
    assert_eq!(
        tv_rat,
        Rat::new(1, 4).expect("1/4 is inside the carrier"),
        "pcnl's R15 S2 total-variation distance is no longer exactly 1/4"
    );

    let quarter = Rat::new(1, 4).expect("1/4 is inside the carrier");
    let half = Rat::HALF;
    let simplex = ProbVec::new(vec![half, quarter, quarter])
        .expect("1/2 + 1/4 + 1/4 = 1, so the vector is on the simplex");
    let ln2 = ln_enclosure(Rat::TWO, DEFAULT_LN_TERMS).expect("ln 2 is bracketable");
    let identity = gram_matrix(&[
        vec![Rat::ONE, Rat::ZERO],
        vec![Rat::ZERO, Rat::ONE],
    ])
    .expect("a 2x2 basis is square");
    let gram = decide_gram(&identity, 2).expect("the identity Gram matrix is PSD, rank 2");
    vec![
        TrlUDeclaration::rat("r15_s2_tv", tv_rat),
        TrlUDeclaration::prob_vec("r15_s2_p", &simplex),
        TrlUDeclaration::enclosure("r15_s2_ln2", &ln2),
        TrlUDeclaration::gram("r15_s2_basis", &gram, 2),
    ]
}

/// The emitted goals name R15's four facts, and the count is the theory's four
/// lemmas plus one per instance — the certificate states two, so four
/// declarations are five goals. A silently dropped obligation would change the
/// count, which is why it is asserted rather than described.
#[test]
fn r15_figures_are_stated_as_trl_u_goals() {
    let report = trl_u_emit("R15Parity", &declarations(), WhymlOp::Emit, 30_000)
        .expect("every R15 witness is inside the A1 carrier");
    let mlw = &report.whyml;
    for expected in [
        "goal d0_r15_s2_tv_carrier: carrier_ok 1 4",
        // `1/2, 1/4, 1/4` over the common denominator `4`: one integer
        // identity, `2 + 1 + 1 = 4`.
        "goal d1_r15_s2_p_simplex: 0 <= 2 /\\ 0 <= 1 /\\ 0 <= 1 /\\ 2 + 1 + 1 = 4",
        "goal d2_r15_s2_ln2_ordered: enclosure_ok",
        "goal d3_r15_s2_basis_psd:",
        "goal d3_r15_s2_basis_rank: 2 <= 2",
    ] {
        assert!(
            mlw.contains(expected),
            "the emitted module does not state `{expected}`:\n{mlw}"
        );
    }
    // Four theory lemmas (the interval rules) plus the instances: the `Rat`,
    // the vector and the enclosure state one each and the certificate two.
    assert_eq!(report.goals, TRL_U_THEORY_GOALS + 5);
}

/// The same module, discharged. Every body is a closed integer formula, so
/// `Valid` for the whole file is a claim the text can keep; a figure that
/// stopped being the theorem's — a `TV` of `1/3`, an inverted enclosure, a
/// negative pivot — is `Invalid` while it still parses.
#[test]
fn r15_trl_u_goals_are_discharged_by_alt_ergo() {
    if std::env::var("WHY3_CLI").is_err() && which("why3").is_none() {
        eprintln!("SKIP: why3 is not on PATH and WHY3_CLI is unset");
        return;
    }
    let report = trl_u_emit("R15Parity", &declarations(), WhymlOp::Prove, 120_000)
        .expect("the emitter does not need the prover to build the module");
    assert_eq!(
        report.verified,
        Some(true),
        "the R15 TRL-U goals were not discharged: {:?}",
        report.error
    );
}

/// `PATH` lookup without a shell, so the skip above is about the engine and not
/// about `which` being installed.
fn which(program: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(program))
            .find(|candidate| candidate.is_file())
    })
}
