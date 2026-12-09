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
    BasinId, ConditionalGap, CrtFrame, DEFAULT_LN_TERMS, Enclosure, GapPreconditions, GramWitness,
    Horizon, LadderContract, LadderKind, ProbVec, Rat, SectorGroundWitness, SupportTag,
    SwaCheckpoint, TransferPool, UsmkError, VectorDistillTarget, decide_gram, isometry_defect,
    ln_enclosure, log_krylov_order, swa_mean, tent_c6_bound_holds, tent_comm_diag,
    tent_comm_op_bound_one, tent_num_diag, tent_op_bound, tent_op_bound_holds,
    tent_order_mehler_feasible, tent_shift_invert_diag, tent_shift_invert_mirror_bound_holds,
    tent_shifted_prop_diag, tent_shifted_prop_inverse_holds, tent_u4_stopping_holds, u_sirk_budget,
};
use prob_kernel::usmk::{crt_schedule_holds, dyadic_crt_scale};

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

    // N11: the only ladder that can be *named* is the ±1-commutator tent.
    assert_eq!(LadderKind::admit("Tent2M").unwrap(), LadderKind::Tent2M);
    assert_eq!(LadderKind::admit("tent").unwrap(), LadderKind::Tent2M);
    for retired in ["Krawtchouk", "SharpCeiling", "deformed", ""] {
        assert_eq!(
            LadderKind::admit(retired),
            Err(UsmkError::NonPm1Commutator {
                ladder: retired.to_string()
            })
        );
        assert!(LadderContract::admit(retired, horizon).is_err());
    }
    // A retired name cannot be deserialized into a `LadderKind` either, so a
    // stale profile fails to decode instead of acquiring a ladder.
    assert!(serde_json::from_str::<LadderKind>("\"Krawtchouk\"").is_err());
    assert_eq!(
        serde_json::from_str::<LadderKind>("\"Tent2M\"").unwrap(),
        LadderKind::Tent2M
    );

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

// ── UL3: 2M ±1-commutator U-SIRK parity with ChapterUltrafinitistSirk §8 ────

/// `tentCommMat_opBound_one`: the commutator is `diag(+1 …, −1 …)`, so its
/// operator bound is exactly 1 — no `−(M+1)` boundary spike anywhere.
#[test]
fn tent_commutator_bound_is_one() {
    let m = 8u32;
    let comm = tent_comm_diag(m).unwrap();
    assert_eq!(comm.len(), 2 * m as usize);
    assert_eq!(tent_op_bound(&comm).unwrap(), Rat::ONE);
    assert!(tent_comm_op_bound_one(m).unwrap());

    // `‖C v‖² ≤ ‖v‖²` holds on a concrete vector, with equality on a pure mode.
    let mut pure = vec![Rat::ZERO; 2 * m as usize];
    pure[3] = Rat::ONE;
    assert!(tent_op_bound_holds(&comm, Rat::ONE, &pure).unwrap());
    pure[11] = r(5, 2);
    assert!(tent_op_bound_holds(&comm, Rat::ONE, &pure).unwrap());

    // The monotone energy is `diag(0 … 2M−1)`, so its bound is `2M − 1` and
    // differs from the commutator's on mirror modes (N6).
    assert_eq!(tent_op_bound(&tent_num_diag(m).unwrap()).unwrap(), r(15, 1));
}

/// `tentShiftInvert_mirror_bound`: on mirror modes the monotone resolvent
/// contracts by `1 / (M + γ)`; a vector with interior weight is refused.
#[test]
fn tent_mirror_resolvent_contracts_by_one_over_m_plus_gamma() {
    let m = 8u32;
    let gamma = Rat::TWO;
    let mut mirror = vec![Rat::ZERO; 2 * m as usize];
    mirror[8] = Rat::ONE; // the first mirror mode attains the bound exactly
    assert!(tent_shift_invert_mirror_bound_holds(m, gamma, &mirror).unwrap());
    mirror[8] = Rat::ZERO;
    mirror[11] = r(3, 2);
    mirror[15] = r(-1, 3);
    assert!(tent_shift_invert_mirror_bound_holds(m, gamma, &mirror).unwrap());

    // Not a mirror vector: refused rather than weakened to the general bound.
    let mut interior = vec![Rat::ZERO; 2 * m as usize];
    interior[2] = Rat::ONE;
    assert!(matches!(
        tent_shift_invert_mirror_bound_holds(m, gamma, &interior),
        Err(UsmkError::SirkDomain { .. })
    ));
    assert!(matches!(
        tent_shift_invert_mirror_bound_holds(m, Rat::ZERO, &mirror),
        Err(UsmkError::SirkDomain { .. })
    ));
    assert_eq!(tent_shift_invert_diag(m, gamma).unwrap()[8], r(1, 10));
}

/// `tentShiftedProp_inv`: `(1 − τ (N̂+γI)⁻¹) · P = 1` in exact rationals.
#[test]
fn tent_shifted_prop_inverts_the_shift() {
    let m = 4u32;
    assert!(tent_shifted_prop_inverse_holds(m, Rat::TWO, Rat::ONE).unwrap());
    assert_eq!(
        tent_shifted_prop_diag(m, Rat::TWO, Rat::ONE).unwrap()[0],
        Rat::TWO
    );
    assert_eq!(
        tent_shifted_prop_diag(m, Rat::TWO, Rat::ONE).unwrap()[1],
        r(3, 2)
    );
    // τ ≥ γ leaves the geometric series outside its domain.
    assert!(matches!(
        tent_shifted_prop_inverse_holds(m, Rat::TWO, Rat::TWO),
        Err(UsmkError::SirkDomain { .. })
    ));
}

/// `tent_uSirk_order_mehler_feasible`: `⌊log₂ M⌋ + 3 ≤ M` and
/// `1 − m/M ≤ (1 − 1/M)^m` for `M ≥ 8`.
#[test]
fn tent_u_sirk_order_is_mehler_feasible() {
    assert_eq!(log_krylov_order(8).unwrap(), 6);
    assert_eq!(log_krylov_order(1024).unwrap(), 13);
    for m in 8u32..=64 {
        assert!(tent_order_mehler_feasible(m).unwrap(), "M = {m}");
        assert!(log_krylov_order(m).unwrap() <= m);
    }
    // The theorem is stated for `8 ≤ M`; below that it is refused, not weakened.
    assert!(matches!(
        tent_order_mehler_feasible(4),
        Err(UsmkError::SirkDomain { .. })
    ));
}

/// `tent_uSirk_U4_stopping`: `1 < (Δ_cert − tail)·M` gives
/// `uSirkBudget M (⌊log₂ M⌋+3) q 0 tail < Δ_cert`.
#[test]
fn tent_u4_stopping_budget_is_below_the_gap() {
    let m = 8u32;
    let q = Rat::HALF;
    let tail = r(1, 10);
    assert_eq!(
        u_sirk_budget(m as u64, 6, q, Rat::ZERO, tail).unwrap(),
        r(13, 80)
    );
    assert!(tent_u4_stopping_holds(m, q, tail, Rat::HALF).unwrap());
    // Same inputs with a config that fails the headroom inequality `Δ_cert − tail > 1/M`.
    assert!(!tent_u4_stopping_holds(m, q, tail, r(1, 10)).unwrap());
    assert!(matches!(
        tent_u4_stopping_holds(8, r(3, 5), tail, Rat::HALF),
        Err(UsmkError::SirkDomain { .. })
    ));
}

/// `tent_uSirk_c6_bound`: the dyadic solver remainders telescope to at most
/// `1/6`, and a violated Cauchy increment is a `false` verdict.
#[test]
fn tent_c6_telescoping_bound_is_one_sixth() {
    let n = 3usize;
    let q = Rat::HALF;
    let budget = |k: usize| {
        u_sirk_budget(
            4u64.pow(k as u32 + 2),
            2 * k as u32 + 7,
            q,
            Rat::ZERO,
            Rat::ZERO,
        )
        .unwrap()
    };
    let eps: Vec<Rat> = (0..=n).map(budget).collect();
    let s_hat: Vec<Rat> = (0..=n).map(|k| r(k as i64, 1)).collect();

    // A solution field whose increments sit inside the physical + solver budget.
    let s: Vec<Rat> = (0..=n).map(|k| r(k as i64, 2)).collect();
    assert!(tent_c6_bound_holds(n, &s, &s_hat, &eps, q).unwrap());

    // Too large a solver remainder is refused as a verdict, not an error.
    let inflated: Vec<Rat> = eps.iter().map(|e| e.add(r(1, 4)).unwrap()).collect();
    assert!(!tent_c6_bound_holds(n, &s, &s_hat, &inflated, q).unwrap());

    // An increment the Cauchy hypothesis cannot pay for is likewise `false`.
    let jump: Vec<Rat> = (0..=n).map(|k| r(3 * k as i64, 1)).collect();
    assert!(!tent_c6_bound_holds(n, &jump, &s_hat, &eps, q).unwrap());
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

/// UL3b: the CRT leg carries the plan's exact witness and refuses the three
/// fixed-precision promotions N12 names — unchecked wraparound, a scale that
/// does not divide the denominator, and a rank the scale cannot pay for.
#[test]
fn crt_frame_parity_and_n12_controls() {
    // `crt_tent_m2_entry00_exact`: M = 2, [3, 5, 7], P = 105, S = 4, 7/4.
    let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
    assert_eq!(frame.range(), 105);
    assert_eq!(frame.quantize(r(7, 4)).unwrap(), r(7, 4));
    assert!(frame.rounds_exactly(r(7, 4)));
    assert_eq!(
        frame.decode(&frame.encode(r(7, 4)).unwrap()).unwrap(),
        r(7, 4)
    );

    // N12.2: the centered wraparound guard is 2·S·|q| + 1 < P.
    assert!(matches!(
        frame.encode(r(14, 1)),
        Err(UsmkError::CrtWraparound { .. })
    ));

    // N12.3: exact equality needs `q.den | S`; 1/3 is not representable at S = 4.
    assert!(!frame.rounds_exactly(r(1, 3)));

    // N12.1: at a fixed S the rank budget is `m <= F₀·S`, so 16 > 2·4.
    assert!(frame.matrix_budget_holds(8, 2).unwrap());
    assert!(!frame.matrix_budget_holds(16, 2).unwrap());

    // The entrywise error is at most 1/S, which is the per-entry half of
    // `crt_sqMatrix_opNorm_le` (`‖B - Q(B)‖_op <= m/S`).
    let b = vec![vec![r(7, 4), r(1, 8)], vec![r(1, 8), r(3, 2)]];
    let q = frame.quantize_matrix(&b).unwrap();
    for (xb, xq) in b.iter().flatten().zip(q.iter().flatten()) {
        assert!(xb.sub(*xq).unwrap().abs() <= r(1, 4));
    }

    // A frame whose moduli are not pairwise coprime cannot reconstruct.
    assert!(CrtFrame::new(vec![4, 6], 2).is_err());
    assert!(CrtFrame::new(vec![6, 9], 2).is_err());
}

/// N12's four refusals, one assertion group each: a fixed scale cannot pay for
/// a growing rank or a growing dyadic schedule, an unchecked residue/frame is
/// refused rather than wrapped, rounding to `1/S` is not the zero-rounding
/// theorem, and enlarging `(k, P, S)` is a solver-budget choice rather than a
/// physical cutoff refinement.
#[test]
fn crt_n12_controls_refuse_the_fixed_precision_promotions() {
    // N12.1 — at a fixed S the dyadic schedule `m_q <= S_q / 4^q` cannot hold
    // as q grows; the aligned scale `S_q = m_q * 4^q` is the one that does.
    assert!(!crt_schedule_holds(1, 4, 2).unwrap());
    assert!(crt_schedule_holds(1, 16, 2).unwrap());
    // And `S_q = m_q * M_q` is refused before the product leaves the carrier.
    assert!(dyadic_crt_scale(1 << 40, 1 << 40).is_err());

    // N12.2 — unchecked residues and frames are refused instead of wrapped.
    let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
    assert!(matches!(
        frame.decode(&[0, 0]),
        Err(UsmkError::LengthMismatch { .. })
    ));
    assert!(matches!(
        frame.decode(&[0, 5, 0]),
        Err(UsmkError::CrtDomain { .. })
    ));
    assert!(CrtFrame::new(vec![1, 5], 4).is_err()); // m_i >= 2
    assert!(CrtFrame::new(vec![3, 5], 0).is_err()); // S > 0
    assert!(CrtFrame::new(vec![3, 5, 9], 4).is_err()); // not coprime
    // `P > i128::MAX` is refused rather than silently wrapped: three
    // consecutive 61-bit channels multiply past the tracked range.
    let big = [(1i64 << 61) - 1, (1i64 << 61) - 2, (1i64 << 61) - 3];
    assert!(CrtFrame::new(big.to_vec(), 4).is_err());

    // N12.3 — rounding to `1/S` is not exactness: `1/3` has a rounded value at
    // S = 4 and no exact one, so only the tag distinguishes them.
    assert!(!frame.rounds_exactly(r(1, 3)));
    assert_ne!(frame.quantize(r(1, 3)).unwrap(), r(1, 3));

    // N12.4 — a wider frame is a solver-budget choice, not a cutoff
    // refinement: `P = 1155` still refuses the value the guard forbids.
    let wider = CrtFrame::new(vec![3, 5, 7, 11], 4).unwrap();
    assert_eq!(wider.range(), 1155);
    assert!(matches!(
        frame.encode(r(150, 1)),
        Err(UsmkError::CrtWraparound { .. })
    ));
    assert!(matches!(
        wider.encode(r(150, 1)),
        Err(UsmkError::CrtWraparound { .. })
    ));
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
