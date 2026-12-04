//! UL4b as a build gate: SIRK/PCNL placement plans and their LRAT/BV
//! certificates.
//!
//! The plan's acceptance check for UL4b is a positive/negative placement
//! corpus. `hardware_bounds_validation.rs` checks the per-buffer questions;
//! this file checks the pass: a whole lowering is admitted only when the
//! obligations derived from its placements certify, and the certificate is a
//! proof object (DIMACS + LRAT) that re-checks from its texts alone — no solver
//! verdict is trusted for it.

use logos::core_ir::{CoreIR, Literal, PrimOp};
use prob_kernel::buildgate::{
    gate_build, gate_obligations, HardwareBoundsGate, Lane, Placement, PlacementPlan, SeamDecl,
    E_OBLIGATION,
};
use prob_kernel::bvcert::{certify_obligations, hw_goals};
use prob_kernel::hwprofile::{
    DType, Footprint, HostProfile, MachineProfile, MemSpace, RegArray, Scope, SeamHop, SyncTag,
    E_CAPACITY, E_PEAK, E_REGISTER, E_SEAM, H100_PROFILE_JSON, HOST_PROFILE_JSON, NPU_PROFILE_JSON,
};
use prob_kernel::lrat;
use prob_kernel::whyml::HwObligation;

fn h100() -> MachineProfile {
    MachineProfile::from_json(H100_PROFILE_JSON).unwrap()
}

fn npu() -> MachineProfile {
    MachineProfile::from_json(NPU_PROFILE_JSON).unwrap()
}

fn host() -> HostProfile {
    HostProfile::from_json(HOST_PROFILE_JSON).unwrap()
}

/// The SIRK step: `StateDictionary`, Gram matrix and HBM-resident basis live at
/// once, one sharp-ceiling tile is staged in SMEM, and the staged value crosses
/// host -> HBM -> L2 -> SMEM. The Gram diagonal tile stays in registers.
fn sirk_plan() -> PlacementPlan {
    PlacementPlan {
        module: "SirkStep".into(),
        placements: vec![
            Placement::new(
                "state dictionary",
                Lane::Sirk,
                MemSpace::Hbm,
                Scope::Device,
                128 * 256 * 8,
                0,
                4,
            ),
            Placement::new(
                "gram",
                Lane::Sirk,
                MemSpace::Hbm,
                Scope::Device,
                128 * 128 * 8,
                1,
                3,
            ),
            Placement::new(
                "shifted basis",
                Lane::Sirk,
                MemSpace::Hbm,
                Scope::Device,
                128 * 256 * 8,
                2,
                4,
            ),
            Placement::new(
                "sharp-ceiling tile",
                Lane::Sirk,
                MemSpace::Smem,
                Scope::Device,
                (4096 + 1) * 8,
                2,
                3,
            ),
        ],
        seams: vec![SeamDecl {
            name: "stage".into(),
            hops: vec![
                SeamHop {
                    from: MemSpace::CpuDram,
                    to: MemSpace::Hbm,
                    sync: SyncTag::DmaWait,
                    arrives: Footprint::Const,
                },
                SeamHop {
                    from: MemSpace::Hbm,
                    to: MemSpace::L2,
                    sync: SyncTag::Relaxed,
                    arrives: Footprint::Const,
                },
                SeamHop {
                    from: MemSpace::L2,
                    to: MemSpace::Smem,
                    sync: SyncTag::ReleaseAcquire,
                    arrives: Footprint::Const,
                },
            ],
            required: Footprint::Const,
        }],
        registers: vec![RegArray {
            name: "gram diagonal".into(),
            dtype: DType::F32,
            len: 256,
            indices: vec![Some(0), Some(127), Some(255)],
        }],
        arena_bytes: 512 * 1024 * 1024,
    }
}

/// The PCNL step: checkpoints cycling through the NPU's SRAM, with the rollout
/// coming back over a DMA wait.
fn pcnl_plan(checkpoints: u64, live: bool) -> PlacementPlan {
    let mut placements: Vec<Placement> = (0..checkpoints)
        .map(|i| {
            Placement::new(
                format!("checkpoint {}", i),
                Lane::Pcnl,
                MemSpace::NpuSram,
                Scope::Device,
                256 * 1024,
                if live { 0 } else { i },
                if live { checkpoints } else { i + 1 },
            )
        })
        .collect();
    // The policy itself stays on the host: the stick declares only `cpu_dram`
    // and `npu_sram`, and a placement never invents a third space (N9).
    placements.push(Placement::new(
        "policy weights",
        Lane::Pcnl,
        MemSpace::CpuDram,
        Scope::Host,
        8 * 1024 * 1024,
        0,
        checkpoints,
    ));
    PlacementPlan {
        module: "PcnlRollout".into(),
        placements,
        seams: vec![SeamDecl {
            name: "rollout".into(),
            hops: vec![SeamHop {
                from: MemSpace::NpuSram,
                to: MemSpace::CpuDram,
                sync: SyncTag::DmaWait,
                arrives: Footprint::Const,
            }],
            required: Footprint::Const,
        }],
        registers: vec![],
        arena_bytes: 64 * 1024 * 1024,
    }
}

#[test]
fn a_sirk_plan_is_admitted_and_the_certificate_rechecks_from_its_texts() {
    let verdict = gate_build(&sirk_plan(), &h100(), &host());
    assert!(verdict.admitted, "{}", verdict.summary());
    assert!(verdict.refusals.is_empty());
    let cert = verdict
        .certificate
        .as_ref()
        .expect("the build is gated on it");

    // An independent consumer sees only the two texts.
    let checked = lrat::verify_text(&cert.dimacs, &cert.lrat).expect("the LRAT derivation checks");
    assert_eq!(checked.empty_clause_id, cert.empty_clause_id);
    assert_eq!(cert.goals.len(), verdict.goals);
    assert_eq!(checked.clauses, cert.clauses);

    // Re-emitting is deterministic, so the hash is a usable build fingerprint.
    let again = gate_build(&sirk_plan(), &h100(), &host());
    assert_eq!(
        again.certificate.unwrap().sha256,
        cert.sha256,
        "the certificate must be a pure function of the plan"
    );
}

#[test]
fn a_pcnl_plan_is_admitted_and_overcommit_is_refused() {
    let machine = npu();
    let capacity = machine.space(MemSpace::NpuSram).unwrap().capacity;
    let per_checkpoint = 256 * 1024;
    let fits = capacity / per_checkpoint;

    let verdict = gate_build(&pcnl_plan(fits, false), &machine, &host());
    assert!(verdict.admitted, "{}", verdict.summary());

    // One more checkpoint live at the same instant exceeds the SRAM. The pass
    // refuses it structurally and does not certify anything.
    let verdict = gate_build(&pcnl_plan(fits + 1, true), &machine, &host());
    assert!(!verdict.admitted);
    assert!(verdict.certificate.is_none());
    assert!(
        verdict.refusals.iter().any(|e| e.code == E_PEAK),
        "{}",
        verdict.summary()
    );
}

#[test]
fn sirk_scratch_on_a_space_the_sku_does_not_have_is_refused() {
    // The NPU stick declares no SMEM and no HBM, so the SIRK plan cannot be
    // placed on it at all: the tile is refused, never resized or spilled.
    let verdict = gate_build(&sirk_plan(), &npu(), &host());
    assert!(!verdict.admitted);
    assert!(verdict.certificate.is_none());
    assert!(
        verdict
            .refusals
            .iter()
            .any(|e| e.code == E_CAPACITY && e.what.contains("smem")),
        "{}",
        verdict.summary()
    );
    assert!(
        verdict
            .refusals
            .iter()
            .any(|e| e.code == E_CAPACITY && e.what.contains("hbm")),
        "{}",
        verdict.summary()
    );

    // A plan that only places what the SKU declares is admitted.
    let verdict = gate_build(&pcnl_plan(2, false), &npu(), &host());
    assert!(verdict.admitted, "{}", verdict.summary());
}

#[test]
fn an_unawaited_seam_refuses_the_build() {
    let mut plan = sirk_plan();
    plan.seams[0].hops[0].sync = SyncTag::Relaxed;
    let verdict = gate_build(&plan, &h100(), &host());
    assert!(!verdict.admitted);
    assert!(verdict.certificate.is_none());
    assert!(
        verdict.refusals.iter().any(|e| e.code == E_SEAM),
        "{}",
        verdict.summary()
    );
}

#[test]
fn a_seam_whose_value_is_unknown_is_refused() {
    let mut plan = sirk_plan();
    plan.seams[0].hops[2].arrives = Footprint::Top;
    let verdict = gate_build(&plan, &h100(), &host());
    assert!(!verdict.admitted);
    assert!(
        verdict.refusals.iter().any(|e| e.code == E_SEAM),
        "{}",
        verdict.summary()
    );
}

#[test]
fn register_arrays_must_be_static_and_native() {
    let mut plan = sirk_plan();
    plan.registers[0].indices = vec![None];
    let verdict = gate_build(&plan, &h100(), &host());
    assert!(
        verdict.refusals.iter().any(|e| e.code == E_REGISTER),
        "{}",
        verdict.summary()
    );

    let mut plan = sirk_plan();
    plan.registers[0].dtype = DType::Fp4;
    let verdict = gate_build(&plan, &h100(), &host());
    assert!(
        verdict.refusals.iter().any(|e| e.code == E_REGISTER),
        "{}",
        verdict.summary()
    );
}

#[test]
fn the_compiler_arena_bounds_the_pass() {
    let mut plan = sirk_plan();
    plan.arena_bytes = 8 * 1024 * 1024 * 1024;
    let verdict = gate_build(&plan, &h100(), &host());
    assert!(!verdict.admitted);
    assert!(
        verdict
            .refusals
            .iter()
            .any(|e| e.code == E_CAPACITY && e.what.contains("CompilerArena")),
        "{}",
        verdict.summary()
    );
}

#[test]
fn a_false_obligation_has_no_certificate_and_is_refused_with_e6034() {
    // The obligations' fields are public, so a claim can be stated directly.
    // A seam that arrives `Top` but is claimed `Bot` is false: nothing can
    // certify it, and the refusal is the gate's own code rather than a warning.
    let tampered = vec![HwObligation::Seam {
        name: "tampered".into(),
        hops: vec![Footprint::Top],
        claimed: Footprint::Bot,
        required: Footprint::Const,
    }];
    let (cert, refusals) = gate_obligations(&tampered);
    assert!(cert.is_none());
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0].code, E_OBLIGATION);

    // The same numbers, honestly claimed, do certify.
    let honest = vec![HwObligation::Seam {
        name: "honest".into(),
        hops: vec![Footprint::Top],
        claimed: Footprint::Top,
        required: Footprint::Top,
    }];
    let (cert, refusals) = gate_obligations(&honest);
    assert!(refusals.is_empty());
    cert.unwrap().verify().unwrap();
}

#[test]
fn the_two_legs_agree_on_the_goal_count() {
    // `hw_emit` writes the obligations as WhyML goals; `bvcert` bit-blasts the
    // same obligations. If the two derivations drift, this fails.
    let plan = sirk_plan();
    let verdict = gate_build(&plan, &h100(), &host());
    let obligations = &verdict.obligations;
    let declared: usize = obligations.iter().map(HwObligation::goal_count).sum();
    assert_eq!(hw_goals(obligations).len(), declared);
    assert_eq!(verdict.goals, declared);

    let cert = certify_obligations(obligations).unwrap();
    assert_eq!(cert.goals.len(), declared);
}

#[test]
fn an_undeclared_hop_has_no_edge_to_certify() {
    // `E6002` is a bit test: the obligation carries the source space's declared
    // out-edges as a mask, so a hop the profile does not declare leaves its bit
    // clear and the goal is false. The certificate refuses it even when the
    // structural walk is bypassed, which is what "every code has a goal" buys.
    let machine = h100();
    let undeclared = HwObligation::edge(
        "smem -> hbm",
        machine.edge_mask(MemSpace::Smem),
        MemSpace::Hbm.index(),
    );
    let declared = HwObligation::edge(
        "cpu_dram -> hbm",
        machine.edge_mask(MemSpace::CpuDram),
        MemSpace::Hbm.index(),
    );
    let (cert, refusals) = gate_obligations(&[undeclared]);
    assert!(cert.is_none());
    assert_eq!(refusals[0].code, E_OBLIGATION);
    let (cert, refusals) = gate_obligations(&[declared]);
    assert!(refusals.is_empty());
    cert.unwrap().verify().unwrap();
}

// ── the Austral pass: an out-of-bounds module cannot be emitted ──────

fn fold_term() -> CoreIR {
    // function step(h: Int64, a: Int64): Int64 is return (h - a); end;
    // fold(step, 0, Tag100)
    CoreIR::Fold(
        Box::new(CoreIR::Lam(
            "h".into(),
            Box::new(CoreIR::Lam(
                "a".into(),
                Box::new(CoreIR::Prim(
                    PrimOp::Sub64,
                    vec![CoreIR::Var("h".into()), CoreIR::Var("a".into())],
                )),
            )),
        )),
        Box::new(CoreIR::Lit(Literal::Int64(0))),
        Box::new(CoreIR::Con(100, vec![])),
    )
}

#[test]
fn the_emitted_austral_is_the_gates_output() {
    let gate = HardwareBoundsGate::from_json(H100_PROFILE_JSON, HOST_PROFILE_JSON).unwrap();
    let emitted = gate.emit(&fold_term()).expect("inside the SKU");
    // The source exists only because the verdict admitted it, and the verdict's
    // certificate re-checks from its texts.
    assert!(emitted.source.contains("fold"));
    let cert = emitted.verdict.certificate.as_ref().unwrap();
    cert.verify().unwrap();
    assert!(
        emitted
            .requirements
            .accumulators
            .iter()
            .any(|a| a.words == 1),
        "the fold's accumulator is the register placement"
    );
}

#[test]
fn a_module_outside_the_declared_sku_produces_no_source() {
    // A SKU whose register file holds one 32-bit register: the fold's 64-bit
    // accumulator does not fit, so the build is refused at `E6009`/`E6034` and
    // there is no emitted source to compile.
    let mut machine = h100();
    for decl in &mut machine.spaces {
        if decl.space == MemSpace::Reg {
            decl.capacity = 4;
        }
    }
    let gate = HardwareBoundsGate::new(machine, host());
    let refused = gate.emit(&fold_term()).expect_err("outside the SKU");
    assert!(!refused.admitted && refused.certificate.is_none());
    assert!(
        refused.refusals.iter().any(|e| e.code == E_CAPACITY),
        "{}",
        refused.summary()
    );
}

#[test]
fn the_certificate_is_a_file_next_to_the_module_and_rechecks_from_it() {
    // The artifact is the point: the files on disk are enough, and a consumer
    // that reads them needs no goal, plan or certificate struct.
    let gate = HardwareBoundsGate::from_json(H100_PROFILE_JSON, HOST_PROFILE_JSON).unwrap();
    let dir = std::env::temp_dir().join(format!("unfer-buildgate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let emitted = gate
        .emit_for(&fold_term(), logos::austral_codegen::hardware::Lane::Sirk)
        .unwrap_or_else(|v| panic!("{}", v.summary()));
    let files = emitted.write(&dir).expect("the artifacts are written");

    let source = std::fs::read_to_string(&files.source).expect("the module is on disk");
    assert_eq!(source, emitted.source);
    let dimacs = std::fs::read_to_string(files.dimacs.as_ref().unwrap()).unwrap();
    let lrat = std::fs::read_to_string(files.lrat.as_ref().unwrap()).unwrap();
    let checked = lrat::verify_text(&dimacs, &lrat).expect("the written pair checks");
    assert_eq!(
        checked.clauses,
        emitted.verdict.certificate.as_ref().unwrap().clauses
    );

    // A truncated proof in the file is refused: the file is what is checked, not
    // the in-memory certificate.
    let mut lines: Vec<&str> = lrat.lines().collect();
    lines.pop();
    assert!(
        lrat::verify_text(&dimacs, &lines.join("\n")).is_err(),
        "a proof that stops before the empty clause cannot verify"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_gate_does_not_need_a_solver() {
    // The certificate is derived in-process. `why3`/alt-ergo are a separate,
    // optional cross-check (`hw_emit(..., Prove)`), never the gate.
    let verdict = gate_build(&sirk_plan(), &h100(), &host());
    let cert = verdict.certificate.unwrap();
    assert!(cert.engine_ms < 10_000, "bit-blasting is not a search");
    assert!(cert.vars > 0 && cert.clauses > 0 && cert.steps > 0);
}
