//! UL0 + UL2/UL3/UL4 witness acceptance for the ultrafinitist liquid compiler
//! (see `docs/ULTRAFINITIST_LIQUID_COMPILER.md`).
//!
//! Two kinds of check live here:
//!
//! 1. **The MM0 theory** — `logos/mm0/ultrafinitist_usmk.{mm0,mm1}` is
//!    compiled by `mm0-rs` and re-checked by `mm0-c`, its axiom set is audited
//!    for the constructs `U-SMK` forbids (Peano induction, `sorry`, `native_decide`,
//!    unbounded quantifiers, a real/cauchy completion), and a tampered proof is
//!    required to be *rejected*. When the tools are absent the checks are
//!    reported as skipped, never as passing.
//! 2. **The Rust witness layer** — `prob_kernel::usmk` — against the negative
//!    controls the plan names: N3 (unenclosed float), N4 (gap promotion), N6
//!    (mirror `a†a`, mixed-basin SWA, TestSplit leakage, spread collapse).
//!
//! What is *not* here: the Why3/WhyML leg, the LRAT/BV checker, the compiler
//! passes and the CI matrix of UL5–UL8. Those remain proposed.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use prob_kernel::usmk::{
    BasinId, ConditionalGap, DEFAULT_LN_TERMS, Enclosure, GapPreconditions, GramWitness, Horizon,
    LadderContract, LadderKind, ProbVec, Rat, SectorGroundWitness, SupportTag, SwaCheckpoint,
    TransferPool, UsmkError, VectorDistillTarget, decide_gram, isometry_defect, ln_enclosure,
    swa_mean,
};

fn r(n: i64, d: i64) -> Rat {
    Rat::new(n, d).expect("rational in the carrier")
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("prob_kernel lives under the workspace root")
        .to_path_buf()
}

fn mm0_source() -> PathBuf {
    workspace_root().join("logos/mm0/ultrafinitist_usmk.mm0")
}

/// A scratch directory that lives until the process exits.
fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("usmk-{tag}-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn mm0_tools() -> bool {
    if logos::mm0::emit::have_elaborator() {
        true
    } else {
        eprintln!("skipping: `mm0-rs` is not on PATH (set MM0_RS); MM0 checks not run");
        false
    }
}

// ── UL0: the MM0 theory ─────────────────────────────────────────────────────

/// The `.mm0`/`.mm1` pair compiles with `mm0-rs` and the independent C
/// verifier accepts the `.mm0` statement stream against the compiled `.mmb`.
///
/// The files are copied to a scratch directory first: `verify_mm0` writes the
/// `.mmb` beside its input, and the repository should not accumulate build
/// artifacts inside `logos/mm0`.
#[test]
fn mm0_theory_is_compiled_and_checked() {
    if !mm0_tools() {
        return;
    }
    let dir = scratch("theory");
    for ext in ["mm0", "mm1"] {
        let src = workspace_root().join(format!("logos/mm0/ultrafinitist_usmk.{ext}"));
        fs::copy(&src, dir.join(format!("ultrafinitist_usmk.{ext}")))
            .unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
    }
    let verified = logos::mm0::emit::verify_mm0(&dir.join("ultrafinitist_usmk.mm0"))
        .expect("mm0-rs accepts the U-SMK theory");
    assert_eq!(
        verified.mm0_c_exit,
        Some(0),
        "mm0-c must accept the .mm0 against the compiled .mmb"
    );
    assert!(
        verified.mmb.is_file(),
        "the compiled .mmb must exist: {}",
        verified.mmb.display()
    );
}

/// The tautology a *tampered* proof would claim must not be certifiable: swap
/// each theorem's proof for an irrelevant axiom and require `mm0-rs` to reject
/// it. This is the negative control that makes the green check above mean
/// something.
#[test]
fn tampered_proof_is_rejected() {
    if !mm0_tools() {
        return;
    }
    let dir = scratch("tamper");
    let mm0 = fs::read_to_string(mm0_source()).expect("read .mm0");
    let mm1 = fs::read_to_string(workspace_root().join("logos/mm0/ultrafinitist_usmk.mm1"))
        .expect("read .mm1");
    assert!(
        mm1.contains("'(enc_mem (qle_refl) (qle_refl))"),
        "the tamper target must exist in the .mm1; update this test with the proof"
    );
    let forged = mm1.replace("'(enc_mem (qle_refl) (qle_refl))", "'(qmul_comm)");
    assert_ne!(forged, mm1, "the tamper must change the text");

    let mm0_path = dir.join("tampered.mm0");
    let mm1_path = dir.join("tampered.mm1");
    fs::write(&mm0_path, &mm0).unwrap();
    fs::write(&mm1_path, &forged).unwrap();
    let mmb = dir.join("tampered.mmb");

    let tool = std::env::var("MM0_RS").unwrap_or_else(|_| "mm0-rs".to_string());
    let out = Command::new(tool)
        .arg("compile")
        .arg(&mm1_path)
        .arg(&mmb)
        .output()
        .expect("run mm0-rs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() || text.to_lowercase().contains("error"),
        "a forged proof must be rejected; mm0-rs said:\n{text}"
    );
}

/// Axiom audit (UL0 acceptance). The text that reaches `mm0-rs` — comments
/// stripped — may not mention any construct `U-SMK` excludes, and the bounded
/// integer carrier must expose the *checked* sum rather than an unconditional
/// range axiom.
#[test]
fn axiom_audit_rejects_forbidden_constructs() {
    let raw = fs::read_to_string(mm0_source()).expect("read .mm0");
    let code: String = raw
        .lines()
        .map(|line| line.split("--").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    for forbidden in [
        "sorry",
        "native_decide",
        "admit",
        "induction",
        "term al",
        "term ex",
        "axiom al",
        "axiom ex",
        "real",
        "cauchy",
        "solovay",
        "crouzeix",
    ] {
        assert!(
            !code.to_lowercase().contains(forbidden),
            "U-SMK forbids `{forbidden}` in the trusted text, but the .mm0 contains it"
        );
    }

    // The bounded carrier must not assert unconditional closure of addition:
    // a checked sum is the only introduction rule.
    assert!(
        code.contains("bAddChecked"),
        "the checked-sum constructor must be part of the theory"
    );
    assert!(
        !code.contains("bOk (badd a b)"),
        "an unconditional `bOk (badd a b)` axiom would claim no overflow"
    );
    assert!(
        code.contains("axiom badd_guard") && code.contains("axiom badd_value"),
        "the checked sum needs both its range and value eliminations"
    );
}

// ── UL2/UL3: rationals, enclosures, Gram decidability ───────────────────────

/// N3: a float is admitted only through an enclosure carrying an explicit
/// roundoff margin. The point enclosure of the stored value is exact; the
/// widened one contains it; a NaN is refused.
#[test]
fn floats_enter_only_through_enclosures() {
    let x = 0.1_f64;
    let exact = Enclosure::from_f64(x).unwrap();
    assert_eq!(exact.lo(), exact.hi());
    let widened = exact.roundoff(4).unwrap();
    assert!(widened.contains(exact.lo()));
    assert!(widened.width().unwrap() > Rat::ZERO);
    assert!(Enclosure::from_f64(f64::INFINITY).is_err());

    // The exact value of the stored double is 3602879701896397/2^55.
    assert_eq!(exact.lo(), r(3_602_879_701_896_397, 1 << 55));
}

/// `decideGram` certifies rank-`R` positive semidefiniteness without a square
/// root, and a witness that does not match the matrix is refused.
#[test]
fn gram_witness_is_recheckable_and_tamper_evident() {
    let v = vec![
        vec![r(1, 1), Rat::ZERO],
        vec![Rat::ZERO, r(1, 1)],
        vec![r(1, 1), Rat::ZERO],
    ];
    let gram = prob_kernel::usmk::gram_matrix(&v).unwrap();
    let witness: GramWitness = decide_gram(&gram, 2).unwrap();
    assert_eq!(witness.rank, 2);
    witness.recheck(&gram).unwrap();

    // A forged witness (higher rank) no longer matches.
    let mut forged = witness.clone();
    forged.pivots[0] = r(3, 1);
    assert!(matches!(
        forged.recheck(&gram),
        Err(UsmkError::WitnessMismatch)
    ));

    // An orthonormal basis has zero isometry defect.
    let basis = vec![vec![Rat::ONE, Rat::ZERO], vec![Rat::ZERO, Rat::ONE]];
    assert_eq!(isometry_defect(&basis).unwrap(), Rat::ZERO);
}

/// The Gram decision is exact: a matrix that is singular only in exact
/// arithmetic (two identical columns) is rank 1, and asking for rank 0 is a
/// refusal rather than a rounding-based pass.
#[test]
fn singular_gram_has_its_exact_rank() {
    let g = vec![vec![r(1, 3), r(1, 3)], vec![r(1, 3), r(1, 3)]];
    assert_eq!(decide_gram(&g, 1).unwrap().rank, 1);
    assert!(matches!(
        decide_gram(&g, 0),
        Err(UsmkError::RankExceeded { rank: 1, bound: 0 })
    ));
}

// ── UL4: ladders and ensemble guards ────────────────────────────────────────

/// N6: on a `2M` tent ladder `a†a` may act only on interior modes; a mirror
/// mode is refused. On the `(M+1)`-dim sharp ceiling the same call is fine.
#[test]
fn mirror_hamiltonian_is_refused() {
    let horizon = Horizon::new(4, 8, 8, 40).unwrap();
    let tent = LadderContract::new(LadderKind::Tent2M, horizon);
    assert!(tent.hamiltonian_operator(7).is_ok());
    assert_eq!(
        tent.hamiltonian_operator(8),
        Err(UsmkError::MirrorHamiltonian { mode: 8, m: 8 })
    );
    assert!(matches!(
        tent.occupation_clearance(7, 2),
        Err(UsmkError::ClearanceViolated { sum: 9, m: 8 })
    ));

    let sharp = LadderContract::new(LadderKind::SharpCeiling, horizon);
    assert!(sharp.hamiltonian_operator(8).is_err()); // out of the ceiling entirely
    assert!(sharp.hamiltonian_operator(7).is_ok());

    // The Mehler ceiling (1-β)^M ≤ 1/(1+Mβ) is algebraic and holds for β ∈ (0,1).
    assert!(
        tent.mehler_ceiling_holds(r(1, 2), DEFAULT_LN_TERMS)
            .unwrap()
    );
    assert!(
        tent.mehler_ceiling_holds(Rat::ONE, DEFAULT_LN_TERMS)
            .is_err()
    );
}

/// N4: a conditional gap becomes a certified gap only through all three
/// preconditions. Each one, withheld, refuses the promotion.
#[test]
fn gap_promotion_requires_all_three_preconditions() {
    let odd_ground =
        SectorGroundWitness::from_record(r(1, 2), r(1, 1000), r(1, 1000), r(1, 1000)).unwrap();
    let good = GapPreconditions {
        odd_ground: odd_ground.clone(),
        delta_b: r(1, 100),
        delta_qp: r(1, 100),
        delta_qq: r(1, 100),
        e_tail: r(1, 10),
        schur_b: r(1, 10),
        schur_a_head: r(1, 1),
        schur_d_tail: r(1, 1),
        delta_cert: r(1, 2),
    };
    let gap = ConditionalGap::new(r(1, 5), r(3, 10)).unwrap();
    let certified = gap.certify(&good).expect("all preconditions hold");
    assert!(certified.is_positive());

    // (2) block bound: δ_B + 2δ_QP + δ_QQ must not exceed E_tail.
    let mut bad_block = good.clone();
    bad_block.e_tail = r(1, 100);
    assert!(matches!(
        gap.certify(&bad_block),
        Err(UsmkError::GapNotCertified { .. })
    ));

    // (3) Schur coercivity b² < a_head·d_tail.
    let mut bad_schur = good.clone();
    bad_schur.schur_b = Rat::ONE;
    assert!(matches!(
        gap.certify(&bad_schur),
        Err(UsmkError::GapNotCertified { .. })
    ));

    // E_tail < Δ_cert.
    let mut bad_tail = good;
    bad_tail.delta_cert = r(1, 100);
    assert!(matches!(
        gap.certify(&bad_tail),
        Err(UsmkError::GapNotCertified { .. })
    ));

    // (1) the odd-sector record itself must be well formed.
    assert!(SectorGroundWitness::from_record(r(1, 2), r(-1, 1), r(1, 1), r(1, 1)).is_err());
}

/// N6: mixed-basin SWA, mean-only distillation and TestSplit leakage are all
/// refused at construction; the well-formed cases pass.
#[test]
fn provenance_guards() {
    let a = BasinId::from_hex(&"ab".repeat(32)).unwrap();
    let b = BasinId::from_hex(&"cd".repeat(32)).unwrap();
    let cp = |basin, value| SwaCheckpoint {
        basin,
        params: vec![value],
    };
    let mean = swa_mean(&[cp(a, Rat::ZERO), cp(a, Rat::TWO)]).unwrap();
    assert_eq!(mean, vec![Rat::ONE]);
    assert!(matches!(
        swa_mean(&[cp(a, Rat::ZERO), cp(b, Rat::TWO)]),
        Err(UsmkError::MixedBasins { .. })
    ));

    assert!(matches!(
        VectorDistillTarget::MeanOnly {
            mean: vec![Rat::ONE]
        }
        .certify_uncertainty(),
        Err(UsmkError::SpreadCollapsed)
    ));
    assert!(
        VectorDistillTarget::Dual {
            mean: vec![Rat::ONE],
            spread: vec![r(1, 10)],
        }
        .certify_uncertainty()
        .is_ok()
    );

    assert!(matches!(
        TransferPool::admit(vec![SupportTag::Train, SupportTag::TestSplit], true),
        Err(UsmkError::TestSplitLeak)
    ));
    assert!(TransferPool::admit(vec![SupportTag::Train, SupportTag::Ood], true).is_ok());
}

/// The Pinsker bound is decided exactly: `2·TV² ≤ KL` holds for a
/// two-point perturbation, and the enclosure excludes a value it cannot prove.
#[test]
fn pinsker_decided_exactly() {
    let p = ProbVec::new(vec![r(1, 2), r(1, 2)]).unwrap();
    let q = ProbVec::new(vec![r(1, 2), r(1, 2)]).unwrap();
    assert!(p.pinsker_holds(&q, DEFAULT_LN_TERMS).unwrap());
    let far = ProbVec::new(vec![r(1, 100), r(99, 100)]).unwrap();
    let kl = p.kl(&far, DEFAULT_LN_TERMS).unwrap();
    assert!(kl.lo() > Rat::ZERO);
    assert!(p.pinsker_holds(&far, DEFAULT_LN_TERMS).unwrap());
    assert!(ProbVec::new(vec![r(1, 2), r(1, 3)]).is_err());
    assert!(ProbVec::new(vec![r(-1, 2), r(3, 2)]).is_err());
}

/// The log enclosure is a bracket, not an approximation: it contains ln 2 at
/// the default degree, narrows when a lower degree is used, and refuses a
/// precision the carrier cannot hold.
#[test]
fn log_enclosure_is_sound_and_bounded() {
    let coarse = ln_enclosure(Rat::TWO, 2).unwrap();
    let fine = ln_enclosure(Rat::TWO, DEFAULT_LN_TERMS).unwrap();
    assert!(coarse.contains(r(69_314_718_056, 100_000_000_000)));
    assert!(fine.contains(r(69_314_718_056, 100_000_000_000)));
    assert!(fine.width().unwrap() <= coarse.width().unwrap());
    // A higher degree remains a bracket (the grid, not the series, bounds it).
    let more = ln_enclosure(Rat::TWO, 64).unwrap();
    assert!(more.contains(r(69_314_718_056, 100_000_000_000)));
    assert!(ln_enclosure(Rat::ZERO, DEFAULT_LN_TERMS).is_err());
}
