# PLAN_ULTRAFINITIST_LIQUID_COMPILER — Why3/SMT + MM0-Verified AustralVM Compiler with Ultrafinitist Liquid Types (SIRK, PCNL Ensembles & Hardware Bounds)

**Status: active implementation plan (updated 2026-12-19; originally drafted 2026-11-30; renamed from `PLAN_FINITIST_LIQUID_COMPILER.md`).**

> **Present status (2026-12-19) & foundational update:** Substantial portions of `UL0–UL7` have
> landed across `unfer`, `../australVM`, and `../timepiece`, tracked against live verification
> commands in [ULTRAFINITIST_LIQUID_COMPILER.md](docs/ULTRAFINITIST_LIQUID_COMPILER.md),
> [UL5_REFINEMENT.md](docs/UL5_REFINEMENT.md), and
> [check-ultrafinitist-usmk](scripts/check-ultrafinitist-usmk):
> - **Implemented:** `UL0` (`logos/mm0/ultrafinitist_usmk.{mm0,mm1}` + CI gate); `UL1`
>   (`pragma Liquid_Profile(<lane>)` + `HardwareBoundsGate.ml` + `lib/liquid/UltrafinitistGate.ml`,
>   `E6040` UF1/UF2, 6 cases in `../australVM/test/ultrafinitist_gate/`); `UL2` across both legs —
>   Rust + Why3 (`prob_kernel/src/usmk.rs`, `whyml.rs`), the OCaml `decideGram`
>   (`../australVM/lib/liquid/GramDecide.ml`), the general `TRL-U` obligations
>   (`LiquidConstraints.trl_u_*`), the shared goal set
>   ([trl_u_goals.rs](prob_kernel/examples/trl_u_goals.rs) → `trl-u-goals.txt`) and `Tent2M` goal
>   emission; `UL3` across all four legs — Rust parity (`usmk.rs`), Why3 `TentBound` goals (`whyml.rs`),
>   OCaml `LiquidConstraints.ml` parity (`tent_goals`,
>   [tent2m_goals.rs](prob_kernel/examples/tent2m_goals.rs),
>   [regen-goal-golden](../australVM/scripts/regen-goal-golden), and
>   [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml)), `.aui` wrappers (`041-tent2m-aui`), and
>   Lean `2M`-dimensional `±1`-commutator U-SIRK (`ChapterUltrafinitistSirk` §8) + retirement of
>   non-`±1` ladder variants (N11); `UL4` Rust witness layer (`ProbVec`, `ln_enclosure`,
>   `pinsker_holds`, `swa_mean`, `TransferPool`, `VectorDistillTarget::certify_uncertainty`), the
>   `.aui` surface ([043-pcnl-aui](../australVM/test-programs/suites/043-pcnl-aui/README.md): the
>   pool's N6 requirements, the exact simplex, `BasinId`/`Window` separation and the spread
>   certificate, with the four prohibitions as captured refusals) and the coupled R15 leg
>   ([r15_trl_u_parity.rs](prob_kernel/tests/r15_trl_u_parity.rs)); `UL4b`
>   hardware-bounds pipeline end-to-end (`hwprofile.rs`, `fleet_profiles/`, `bvcert.rs`, `lrat.rs`,
>   `buildgate.rs`, `logos/src/austral_codegen/hardware.rs`,
>   `../australVM/lib/{HardwareBoundsGate,LratBvCheck}.ml`, `RegTile`/`E6033`, and `tent_2m_tile`
>   + `CompilerArena`/`StepMax`/`StackMax` P6 ledger rows, and `Memory.allocateBuffer`
>   recognized as a register tile through its call anchor); and `UL5` refinement relation + all six
>   clause arithmetic cores (`../australVM/mm0/refinement_ledger.{mm0,mm1}`, 18 theorems, 0
>   `sorry`) + P1–P6 row producers
>   (`../australVM/mm0/rows/{LoopRows,Release,Tiles,Erasure,Enclosure,Symbolic,Undeclared}.{json,mm0,mm1}` gated by
>   `trusted_edges.json` + `check-trusted-edges`) + executable counterexamples. Also landed in
>   `../timepiece` (2026-12-08): the Lean formalization of the arbitrarily large
>   (non-ultrafinitist) CRT finite-precision SIRK bridge (`ChapterSirkCrtPrecision.lean`,
>   `ChapterBudgetEnvelope.lean` §4, `Convergence.lean` `C6CrtCertificate`,
>   `ChapterYangMillsResolventBudget.lean`, `ChapterYangMillsTransverseChart.lean`, and
>   `ContinuumManifest.lean` §6b). `UL3b` CRT finite-precision parity landed across all four legs on
>   2026-12-09 (Rust `CrtFrame` checkers, Why3 `CrtBound` goals, OCaml `crt_goals` golden, `.aui`
>   `042-crt-aui` + RNS tile admission).
> - **UL6 transfer refinement (2026-12-18):** each edge's ceiling is now per buffer
>   (`plan_ceiling_<edge> b`, `plan_places_<edge> b`, `plan_live_<edge> m b i`) and the
>   producer fills each buffer's ceiling from its P3 `off + size <= extent` rows
>   (`HardwareBoundsGate.refinement_rows_json` `ceilings`, checked by `scripts/refinement-ledger-rows`); and **`UL7` (4-gate self-extension round trip, closed 2026-12-18 in `../australVM` commit `79fdebd5e`):** [check-ul7-roundtrip](../australVM/scripts/check-ul7-roundtrip) proves all four `.mlw` gate specs via `why3 prove -P alt-ergo`, re-extracts with `unfer_ocaml.drv` for byte identity, checks Zarith absence, and re-checks the `UL5` `P6` `Tiles` self-bound row via `mm0-rs` + `mm0-c`.
> - **Remaining / proposed:** **`UL7b`**
>   (Direct Why3 `Mltree → DeltaNet` extraction ↔ LLM-AustralVM equivalence & property transfer —
>   Phase 1 baseline `UL7b.1`+`.1b` `ocaml2coreir` + `logos iso-ocaml` + `int list`/bounded folds,
>   `UL7b.2` `a1_no_wrap.mlw` + `check-why3-a1-range`, and the `authorize_gate` anchor +
>   `ul7b.ocaml_dn_translation` ledger edge + `check-ocaml-anchor` are landed; `UL7b.2b` direct
>   Why3 `Mltree → CoreIR/DeltaNet` code generator in `../why3` (`src/extract/deltanet.ml` +
>   `extraction_drivers/deltanet.drv` / `unfer_deltanet.drv` via `WHY3_CLI` subprocess, with
>   optional `.cmxs` plugin loading on stock `why3`) + conditional/ADT reducer agent, `UL7b.3`
>   untrusted LLM synthesis-verify loop + `avm-pkg`, and `UL7b.4` remaining anchor ports remain),
>   and `UL8` (unified CI matrix). `UL4b`'s allocation limit is closed (`allocateBuffer`
>   is a register tile when the callee's shape is the allocator and the argument a literal, checked
>   by the JIT), and `UL5` P6's three self-bounds are ledger rows (arena, `StepMax`, `StackMax`).
> - **Direct Why3 → DeltaNet ↔ LLM-AustralVM equivalence path (`UL7b`, 2026-12-12):** Mirroring
>   [PLAN_avm_pkg.md](../australVM/PLAN_avm_pkg.md) §4.16 (where Nix expressions and LLM-authored
>   AustralVM modules are both lowered to DeltaNets and compared for canonical UNF isomorphism),
>   the target `UL7b` architecture implements the DeltaNet backend directly inside the local Why3
>   codebase `../why3` (`src/extract/deltanet.ml` + `extraction_drivers/deltanet.drv` /
>   `unfer_deltanet.drv`, invoked strictly as a subprocess via `WHY3_CLI`, with optional `.cmxs`
>   plugin loading on stock `why3`), printing Why3's post-verification, ghost-erased `Mltree`
>   directly to `CoreIR` / DeltaNets with the exact same Why3 proof power as OCaml extraction and
>   without needing a general OCaml-to-DeltaNet translator. Both the direct Why3 DeltaNet extraction and an LLM-generated AustralVM cell (`austral2coreir`) are compared via an
>   explicit bijective isomorphism witness `π` (`logos iso --json` / `uk_austral_defeq`) under A1
>   no-wrap range bounds, transferring every extensional property proved in Why3 onto the AustralVM
>   cell with zero trust in the LLM before the cell enters `UL1`–`UL6` and `avm-pkg` signed
>   packaging. The already-landed `ocaml2coreir` / `logos iso-ocaml` bridge serves as the Phase 1
>   baseline and optional differential execution oracle.
> - **Strict `±1`-commutator foundation & CRT bridge (2026-12-09):** This compiler plan and `TRL-U`
>   rest **solely on the `2M`-dimensional `±1`-commutator ultrafinitist theory**
>   (`[a_M, a_M†] = ±I` on `Fin (2 * M) → ℚ`). Non-`±1`-commutator theories (`I - (2/M) N̂` and
>   `I - (M+1) Π_M`) are **excluded** from the active axiom profile and archived in
>   [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean).
>   Meanwhile, `TRL-U` and `ultrafinitist_usmk.mm0` stay strictly ultrafinitist per compiled cell,
>   while the mathematical relation between original real/complex Hashimoto–Nodera SIRK bounds and
>   `Tent2M` U-SIRK bounds runs through **arbitrarily large (non-ultrafinitist) CRT residue
>   systems** in [ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean):
>   real SIRK maximum error carries explicit `(P, S)` dependence (`sirkBound + m / S`), fixed
>   precision hits an irreducible floor (`1 / S`) and linear blow-up, and CRT-representable
>   rationals (`q.den ∣ S`, `2 S |q| + 1 < P`) recover exact equality `E_real = E_ultra`.
>
> Both **the verified compiler itself (analysis passes, witness checkers, MM0/WhyML extractors, and
> runtime loader)** and **every compiled AustralVM program or runtime cell (including SIRK and PCNL
> kernels)** must verify ultrafinitist proofs that declared hardware bounds are respected, drawing
> architectural inspiration from `../Vx/` (recorded in [ATTRIBUTION.md](ATTRIBUTION.md), with zero
> code vendored).

---

## Anchor References Across the Three Workspaces

- **In `unfer`:**
  [ATTRIBUTION.md](ATTRIBUTION.md) ·
  [ULTRAFINITIST_LIQUID_COMPILER](docs/ULTRAFINITIST_LIQUID_COMPILER.md) ·
  [UL5_REFINEMENT](docs/UL5_REFINEMENT.md) ·
  [check-ultrafinitist-usmk](scripts/check-ultrafinitist-usmk) ·
  [WHYML_CYCLE](docs/WHYML_CYCLE.md) ·
  [LOGOS_MM0](docs/LOGOS_MM0.md) ·
  [MASS_GAP_SPEC](docs/MASS_GAP_SPEC.md) ·
  [PCNL_STATUS](docs/PCNL_STATUS.md) ·
  [PCNL_P6_REVIEW](docs/PCNL_P6_REVIEW.md) ·
  [PLAN_MASS_GAP](PLAN_MASS_GAP.md) ·
  [PROJECT_PLAN](PROJECT_PLAN.md) ·
  [pcnl/DEVELOPMENT_PLAN](pcnl/DEVELOPMENT_PLAN.md) ·
  [pcnl/RESEARCH_PCNL](pcnl/RESEARCH_PCNL.md) ·
  [pcnl/EDGE0_RLCD_PLAN](pcnl/EDGE0_RLCD_PLAN.md) ·
  [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0) ·
  [ultrafinitist_usmk.mm1](logos/mm0/ultrafinitist_usmk.mm1) ·
  [hardware.rs](logos/src/austral_codegen/hardware.rs) ·
  [usmk.rs](prob_kernel/src/usmk.rs) ·
  [whyml.rs](prob_kernel/src/whyml.rs) ·
  [hwprofile.rs](prob_kernel/src/hwprofile.rs) ·
  [buildgate.rs](prob_kernel/src/buildgate.rs) ·
  [bvcert.rs](prob_kernel/src/bvcert.rs) ·
  [lrat.rs](prob_kernel/src/lrat.rs) ·
  [verify.rs](prob_kernel/src/verify.rs) ·
  [usmk_validation.rs](prob_kernel/tests/usmk_validation.rs) ·
  [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs) ·
  [build_gate_validation.rs](prob_kernel/tests/build_gate_validation.rs) ·
  [fock_sirk/certificate.rs](fock_sirk/src/certificate.rs) ·
  [fock_sirk/linalg.rs](fock_sirk/src/linalg.rs) ·
  [tent2m_goals.rs](prob_kernel/examples/tent2m_goals.rs) ·
  [logos/src/core_ir/types.rs](logos/src/core_ir/types.rs) ·
  [logos/src/translate.rs](logos/src/translate.rs) ·
  [logos/src/ocaml_front.rs](logos/src/ocaml_front.rs) ·
  [logos/testdata/ocaml_iso](logos/testdata/ocaml_iso/pairs.json) ·
  [logos/src/deltanet/unf.rs](logos/src/deltanet/unf.rs) ·
  [logos/src/deltanet/ted.rs](logos/src/deltanet/ted.rs) ·
  [logos/lean/Confluence.lean](logos/lean/Confluence.lean) ·
  [sirk_core_model/README](sirk_core_model/README.md) ·
  [ode_sirk/esa.rs](ode_sirk/src/esa.rs) ·
  [ode_sirk/flow.rs](ode_sirk/src/flow.rs)
- **In `../australVM`:**
  [PLAN_liquid_types](../australVM/PLAN_liquid_types.md) ·
  [PLAN_avm_pkg.md](../australVM/PLAN_avm_pkg.md) ·
  [examples/nix-pkg/README.md](../australVM/examples/nix-pkg/README.md) ·
  [examples/nix-pkg/run.sh](../australVM/examples/nix-pkg/run.sh) ·
  [LIQUID](../australVM/docs/LIQUID.md) ·
  [PROOF_CHAIN](../australVM/docs/PROOF_CHAIN.md) ·
  [lean4mm0](../australVM/docs/lean4mm0.md) ·
  [COMPOSITION](../australVM/docs/proof/COMPOSITION.md) ·
  [SOURCE_IR](../australVM/docs/proof/SOURCE_IR.md) ·
  [SEMANTICS](../australVM/docs/proof/SEMANTICS.md) ·
  [NATIVE_EDGE](../australVM/docs/proof/NATIVE_EDGE.md) ·
  [PARSED_WGSL](../australVM/docs/proof/PARSED_WGSL.md) ·
  [GPU_PLAN](../australVM/docs/proof/GPU_PLAN.md) ·
  [NPU_PROFILE](../australVM/docs/proof/NPU_PROFILE.md) ·
  [Compiler_plugin.ml](../australVM/lib/Compiler_plugin.ml) ·
  [deltanet_plugin.ml](../australVM/lib/deltanet_plugin.ml) ·
  [authorize_gate.mlw](../australVM/lib/why3_plugin/authorize_gate.mlw) ·
  [a1_no_wrap.mlw](../australVM/lib/why3_plugin/a1_no_wrap.mlw) ·
  [npu_dma_gate.mlw](../australVM/lib/why3_plugin/npu_dma_gate.mlw) ·
  [unfer_ocaml.drv](../australVM/lib/why3_plugin/unfer_ocaml.drv) ·
  [authorize_gate.ocaml_iso.json](../australVM/mm0/fixtures/authorize_gate.ocaml_iso.json) ·
  [check-why3-a1-range](../australVM/scripts/check-why3-a1-range) ·
  [check-ocaml-anchor](../australVM/scripts/check-ocaml-anchor) ·
  [HardwareBoundsGate.ml](../australVM/lib/HardwareBoundsGate.ml) ·
  [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml) ·
  [hardware_gate.rs](../australVM/safestos/cranelift/src/hardware_gate.rs) ·
  [TotalityCheck.ml](../australVM/lib/liquid/TotalityCheck.ml) ·
  [LiquidWhy3.ml](../australVM/lib/liquid/LiquidWhy3.ml) ·
  [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml) ·
  [LiquidTypes.ml](../australVM/lib/liquid/LiquidTypes.ml) ·
  [LiquidParse.ml](../australVM/lib/liquid/LiquidParse.ml) ·
  [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0) ·
  [refinement_ledger.mm1](../australVM/mm0/refinement_ledger.mm1) ·
  [liquid_split.mm0](../australVM/mm0/liquid_split.mm0) ·
  [linearity_certificate.mm0](../australVM/mm0/linearity_certificate.mm0) ·
  [layout_certificate.mm0](../australVM/mm0/layout_certificate.mm0) ·
  [clif.mm0](../australVM/mm0/clif.mm0) ·
  [isa.mm0](../australVM/mm0/isa.mm0) ·
  [gap_certificate.mm0](../australVM/mm0/gap_certificate.mm0) ·
  [mlir_pass.mm0](../australVM/mm0/mlir_pass.mm0) ·
  [CpsLoopLoweringTest.ml](../australVM/test/CpsLoopLoweringTest.ml) ·
  [RefinementCounterexamplesTest.ml](../australVM/test/RefinementCounterexamplesTest.ml) ·
  [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml) ·
  [regen-goal-golden](../australVM/scripts/regen-goal-golden) ·
  [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion) ·
  [check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0) ·
  [LiquidErasureTest.ml](../australVM/test/LiquidErasureTest.ml) ·
  [HwLanePragmaTest.ml](../australVM/test/hw_lane_pragma/HwLanePragmaTest.ml)
- **In `../timepiece`:**
  [ultrafinite.md](../timepiece/ultrafinite.md) ·
  [pcnl.md](../timepiece/pcnl.md) ·
  [UltrafinitistSMK.lean](../timepiece/Book/UltrafinitistSMK.lean) ·
  [SirkReliability.lean](../timepiece/Book/SirkReliability.lean) ·
  [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean) (archived non-`±1`-commutator theories — **excluded from active compiler axioms**) ·
  [ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) (specifically Section 6: `2M`-dimensional `±1`-commutator tent algebra) ·
  [ChapterUltrafinitistSirk](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean) (specifically Sections 1–7 generic Crouzeix-free SIRK + Section 8 `2M`-dimensional `±1`-commutator U-SIRK) ·
  [ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean) (arbitrarily large non-ultrafinitist CRT finite-precision SIRK bounds & real↔`2M` U-SIRK bridge) ·
  [ChapterBudgetEnvelope](../timepiece/BookProof/Sirk/ChapterBudgetEnvelope.lean) (§4 CRT rounding non-growth & fixed-scale blow-up) ·
  [ChapterYangMillsResolventBudget](../timepiece/BookProof/Qym/ChapterYangMillsResolventBudget.lean) (`uniform_resolvent_envelope_crt`, `crt_u4_resolvent_gap_explicit`, `crt_u4_transfer_from_uSirk`, `crt_uniform_mass_error_of_rayleigh_edges`) ·
  [ChapterYangMillsTransverseChart](../timepiece/BookProof/Qym/ChapterYangMillsTransverseChart.lean) (`chart_sirk_error_le_budget_crt`) ·
  [ContinuumManifest](../timepiece/BookProof/OSReconstruction/ContinuumManifest.lean) (§6b `CrtPrecisionBudget`, `crt_precision_not_continuum`, `HorizonSchedule.dyadicCrtScale`, `dyadicCrt_round_eq_inv_horizon`, `exists_crtSystem_for_envelope`, `exists_crt_precision_refinement`) ·
  [Convergence](../timepiece/BookProof/BalabanRG/Convergence.lean) (`C6CrtCertificate`, `dyadic_crt_remainder_summable`, `fixed_crt_scale_not_summable`) ·
  [ChapterGramPolyDecision](../timepiece/BookProof/Ultrafinitism/ChapterGramPolyDecision.lean) ·
  [ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean) ·
  [ChapterKrawtchoukTail](../timepiece/BookProof/Ultrafinitism/ChapterKrawtchoukTail.lean) (finite Boolean/dyadic probability & complexity-obstruction carrier only — **not** a CCR ladder) ·
  [ChapterUltrafinitistTensor](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistTensor.lean) (finite Cartesian carrier only — **not** a CCR ladder) ·
  [SatisficingTarget](../timepiece/BookProof/MCMC/SatisficingTarget.lean) ·
  [PriorRefreshDoeblin](../timepiece/BookProof/MCMC/PriorRefreshDoeblin.lean) ·
  [GaussianProductGap](../timepiece/BookProof/MCMC/GaussianProductGap.lean) ·
  [IntraBasinSWA](../timepiece/BookProof/MCMC/IntraBasinSWA.lean) ·
  [PacBayesBasin](../timepiece/BookProof/MCMC/PacBayesBasin.lean) ·
  [PosteriorDistillation](../timepiece/BookProof/MCMC/PosteriorDistillation.lean) ·
  [PolicyDistillationReturn](../timepiece/BookProof/MCMC/PolicyDistillationReturn.lean) ·
  [PredictiveErrorFromGap](../timepiece/BookProof/MCMC/PredictiveErrorFromGap.lean) ·
  [ApproximateKernelError](../timepiece/BookProof/MCMC/ApproximateKernelError.lean) ·
  [GradientNoise](../timepiece/BayesianTransformer/Probability/GradientNoise.lean) ·
  [GlobalLipschitz](../timepiece/BayesianTransformer/Transformer/GlobalLipschitz.lean)
- **In `../why3` (local Why3 source clone `../why3.git`, reference & direct extraction-backend modifications, subprocess-only per N8):**
  `src/extract/mltree.mli`, `src/extract/compile.ml`, `src/extract/pdriver.mli`,
  `src/extract/cakeml.ml` (~515-line minimal printer template), `src/extract/ocaml.ml`,
  `src/tools/why3extract.ml`, and `extraction_drivers/{cakeml,ocaml64}.drv`.

---

## 1. The Ultrafinitist Axiom Profile (`U-SMK_{D,M,ρ,B}`) & Exact Decidability Boundary

All compiler correctness theorems (in MM0) and Liquid refinement obligations (in Why3/SMT,
LRAT/BV witness checkers, and rational witness checkers) are restricted to the ultrafinitist object
profile **`U-SMK_{D,M,ρ,B}`** formalized in [UltrafinitistSMK.lean](../timepiece/Book/UltrafinitistSMK.lean)
and described in [ultrafinite.md](../timepiece/ultrafinite.md). Specifically, the compiler's trusted
base is bounded by the six axioms/modules **A1–A6**:

### 1.1 Axiom Profile A1–A6

1. **A1 — Finite carriers & bounded exact scalars (`𝔻_{p,B}` / `ℚ` / `Int64` in `[-2^62, 2^62)`):**
   Every carrier is a finite Cartesian or rational product space at explicit horizon `(D, M, R, B)`:
   - exact rationals `ℚ` (`Q`: `num/den` with `den > 0`), bounded signed integers `B` in
     `[-2^62, 2^62)` with the checked addition `bAddChecked` as sole introduction rule, and ordered
     rational interval enclosures `E` (`enc l h`), already kernel-formalized in
     [logos/mm0/ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0), matching
     `ultraMul_exact_below`
     ([ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean))
     and the range discipline of [LIQUID.md §1.4](../australVM/docs/LIQUID.md);
   - discrete Boolean/dyadic probability and complexity-obstruction carriers `BitCube M`
     ([ChapterKrawtchoukTail](../timepiece/BookProof/Ultrafinitism/ChapterKrawtchoukTail.lean)) and
     `MultiTail D M = ({-1, +1}^M)^D`
     ([ChapterUltrafinitistTensor](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistTensor.lean)),
     used **strictly** as finite Boolean/dyadic sample spaces and parity/point-indicator
     obstruction carriers (explaining Why3/SMT retention in §1.2), **not** as CCR ladder algebras.

   Forbidden in compiler proofs and Liquid VCs: unbounded Peano induction over arbitrary `ℕ`,
   Cauchy real completion (`ℝ` / `SolovayHilbertSpace`), unbounded-operator ESA theory, Crouzeix's
   theorem on complex domains, and unenclosed raw IEEE `f64` real-number axioms. The unbounded
   prime/CRT existence theorems (`exists_prime_crtSystem`, `exists_crtSystem_gt` in
   [ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean)) belong
   strictly to the external Lean meta-theory rather than [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0):
   any single compiled AustralVM cell fixes a concrete finite coprime residue tuple
   `CrtFrame[k, P, S]` whose individual moduli `m_i` stay in `B` (`|v| < 2^62`), while families
   of compiled cells can scale `(k, P, S)` arbitrarily without altering the per-cell ultrafinitist
   axiom base.

2. **A2 — `2M`-Dimensional `±1`-Commutator Ladder Algebra (Mirrored-Tent Gegenbauer–Hermite):**
   The **sole** active Fock/polynomial ladder algebra in `TRL-U` is the `2M`-dimensional,
   zero-trace, exact `±1`-commutator mirrored-tent algebra on `Fin (2 * M) → ℚ`
   ([ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) Section 6,
   [UltrafinitistSMK.lean](../timepiece/Book/UltrafinitistSMK.lean)):
   - symmetric tent weights `tentWeight M k = min (k + 1) (2 * M - 1 - k)` (`w_{2M-1} = 0`),
     positive-definite rational inner product `tentDot`, ladder operators `tentCreOp` / `tentAnnOp`;
   - **exact `±1` commutator everywhere:** `[a_M, a_M†] = diag(+1, …, +1, -1, …, -1)`
     (`tent_ccr_full`), involutive commutator `C² = I` (`tent_ccr_involution`,
     `‖[a_M, a_M†]‖_op = 1`), zero trace (`trace_tent_ccr_eq_zero`), and explicit finite-horizon
     ladder norms `‖a_M†‖_op² ≤ M` / `‖a_M‖_op² ≤ M` (`tentCreOp_norm_sq_le`,
     `tentAnnOp_norm_sq_le`);
   - **exact Gegenbauer deformation & Hermite recovery:** `tentGegenbauerCommDiag_trace_zero`,
     pointwise Gegenbauer→`±1` convergence `tentGegenbauerCommDiag_tendsto_pm_one` (`O(1/λ)`), and
     exact probabilistic Hermite agreement `tentPoly_eq_probHermiteQ` on the physical sector
     `0 ≤ k ≤ M`;
   - **monotone mirror energy vs. raw `a_M† a_M` fold-back & Mehler suppression:** on physical
     modes `0 ≤ k < M`, `tentNumOp` coincides with `a_M† a_M` (`tentCreOp_tentAnnOp_physical`); on
     mirror modes `M ≤ k < 2M`, `a_M† a_M` folds back to `2M - k` (`tentCreOp_tentAnnOp_mirror`) and
     is therefore forbidden as a Hamiltonian (control **N6**), whereas the monotone energy operator
     `tentNumOp` satisfies `k ≥ M` and `tent_mirror_mehler_suppressed` enforces the `(1 - β)^M ≤ (1 + Mβ)⁻¹`
     ceiling across mirror modes.

   > **Excluded Non-`±1`-Commutator Theories (Not Admitted in `TRL-U`):** Neither the
   > Krawtchouk deformed CCR (`[a_M, a_M†] = I - (2/M) N̂`, `ChapterDeformedCCR`) nor the
   > `(M + 1)`-dimensional `-M`-spike sharp-ceiling Gegenbauer theory (`[a_M, a_M†] = I - (M + 1) Π_M`,
   > `ChapterGegenbauerCCR` §§3–5) is admitted in the active compiler axiom base; both are quarantined
   > in [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean). The
   > old `Krawtchouk` / `SharpCeiling` enum variants were retired from `prob_kernel/src/usmk.rs`
   > on 2026-12-08: `LadderKind` now has the single `Tent2M` variant, admission by name
   > (`LadderKind::admit`) refuses the retired theories, and `serde` decoding them fails, so a
   > stale profile is a build error rather than a non-`±1` ladder.

3. **A3 — Computable $O(m^3)$ rational Gram realizability (`decideGram`):**
   Every finite-channel PSD and bounded-rank matrix query `G ⪰ 0 ∧ rank(G) ≤ R` over `ℚ` reduces
   to the polynomial-time rational Schur-elimination procedure `decideGram G R` (`decide_gram` in
   [usmk.rs](prob_kernel/src/usmk.rs)), proved sound (`decideGram_sound`) and complete
   (`decideGram_complete`) in
   [ChapterGramPolyDecision](../timepiece/BookProof/Ultrafinitism/ChapterGramPolyDecision.lean). This
   replaces doubly exponential real-closed-field decision procedures and supplies decidable quadratic /
   covariance / Gram checks where SMT nonlinear real arithmetic stalls (`Real` multiplication in
   [LIQUID.md §2.2](../australVM/docs/LIQUID.md)).

4. **A4 — Crouzeix-free `2M`-Dimensional `±1`-Commutator U-SIRK & Schur/Block Certificates:**
   Shift-invert rational Krylov bounds over `ℚ` hold without complex spectral assumptions via
   [ChapterUltrafinitistSirk](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean):
   - **generic Crouzeix-free U-SIRK core (Sections 1–7):** `uHashimoto_shift_bound`,
     `uShiftInvert_opBound`, `uShiftInvert_perturbation_bound`, `hashimoto_shift_transfer_identity`,
     `uKrylov_poly_transfer`, `uSirk_error_bound`, `uSirk_error_bound_leaky`,
     `uSirk_isometry_decideGram`, `uSirk_ritz_residual_bound`, `uSirk_fullSpace_block_bound`, and
     `uSirk_U4_schur_head_tail_margin`;
   - **`2M`-dimensional `±1`-commutator U-SIRK realization (Section 8):** concrete rational matrix
     operators `tentNumMat` (monotone energy on `Fin (2 * M)`, `tentNumMat_mulVec_eq_tentNumOp`,
     `tentNumMat_eq_tentCre_tentAnn_physical`, `tentNumMat_mirror_ge`), unit-norm commutator
     `tentCommMat` (`tentCommMat_opBound_one`, `‖C‖_op ≤ 1` — no `-(M+1)` boundary spike),
     exact shifted resolvent `tentShiftInvert M γ` (`tentCommMat_mul_tentShiftInvert`,
     `tentShiftInvert_opBound`, and `1 / (M + γ)` resolvent mirror contraction
     `tentShiftInvert_mirror_bound` on `M ≤ k < 2M`), rational shifted propagator `tentShiftedProp`
     (`tentShiftedProp_inv`), exactness at full dimension `m = 2M` (`tent_uSirk_exact_at_full_horizon`),
     polynomial-factor Krylov residual & log-step feasibility (`tent_uSirk_converges_to_M_tol`,
     `tent_uSirk_order_mehler_feasible`), rational U4 stopping and C6 telescoping margin
     (`tent_uSirk_U4_stopping`, `tent_uSirk_c6_bound`), and the concrete `M = 2` Gram check
     `tent_uSirk_m2_id4_decideGram`;
   - **external non-ultrafinitist CRT bridge to original Hashimoto–Nodera real/complex SIRK
     ([ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean),
     [ChapterBudgetEnvelope](../timepiece/BookProof/Sirk/ChapterBudgetEnvelope.lean) §4,
     [ChapterYangMillsResolventBudget](../timepiece/BookProof/Qym/ChapterYangMillsResolventBudget.lean),
     [ChapterYangMillsTransverseChart](../timepiece/BookProof/Qym/ChapterYangMillsTransverseChart.lean),
     [ContinuumManifest](../timepiece/BookProof/OSReconstruction/ContinuumManifest.lean) §6b,
     [Convergence](../timepiece/BookProof/BalabanRG/Convergence.lean)):** models numerical
     finite precision without an ultrafinitist scalar cap via `CrtSystem k` (`ZMod.prodEquivPi`),
     establishing `m / S` matrix rounding (`crt_sqMatrix_opNorm_le`), explicit `(P, S)` dependence
     in real SIRK bounds (`sirk_max_error_crt_explicit`, `sirk_error_le_budget_crt`,
     `chart_sirk_error_le_budget_crt`), joint convergence vs. fixed-scale obstructions
     (`sirk_max_error_crt_tendsto_zero`, `sirk_fixed_precision_floor`,
     `fixed_crt_scale_unbounded`, `fixed_crt_scale_not_summable`), isometric `2M` lift
     (`tent_uSirk_to_real_sirk_exact`), two-sided `O(1/S)` error bridge & U4 transfer
     (`real_sirk_vs_ultrafinitist_crt_bridge`, `real_vs_uSirk_error_diff_le`,
     `crt_u4_transfer_from_uSirk`), and zero quantization error on CRT-representable rationals
     (`crtRound_exact_of_dvd`, `real_eq_uSirk_error_of_exact_crt`, witness
     `crt_tent_m2_entry00_exact`).

5. **A5 — Quantitative finite-horizon feasibility & rational interval enclosures:**
   Approximate deductions and finite-horizon cutoffs carry explicit quantitative bounds via
   `FiniteEffect`, `mehlerFeasEffect`, `sorites_consistency_theorem`, and `parikh_proof_chain_drift`
   ([ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean)),
   while numerical floating-point results enter `TRL-U` solely through rational interval enclosures
   `[lo, hi]` carrying explicit unit roundoff (`u = 2⁻⁵³`), backward-error margins (`c(n)·u·‖Ĝ‖`),
   and outward-rounded `2⁻⁴⁸` dyadic series evaluation (`ln_enclosure` via `2·atanh z`, zero
   `f64::ln`, already landed in [usmk.rs](prob_kernel/src/usmk.rs)).

6. **A6 — Declarative Hardware Topology & Resource-Bounded Computation (`../Vx/` pattern):**
   Every ultrafinitist `Horizon[D, M, R, B]` is anchored to explicit finite `MachineProfile` and
   `HostProfile` declarations ([hwprofile.rs](prob_kernel/src/hwprofile.rs),
   `prob_kernel/fleet_profiles/`): an acyclic `within:` memory-space containment hierarchy with
   positive capacities, alignments, and granules (`cap(child) <= cap(parent)`), directional
   interconnect transfer edges, native `dtypes`, thread/subgroup/block hierarchy limits, and
   explicit host/cell resource ceilings (`CompilerArena`, `StackMax`, `StepMax`, with proof-step
   and approximation chains bounded via `parikh_proof_chain_drift`). No target memory space or
   compiler scratch buffer may be implicitly assumed infinite or ambient.

### 1.2 Exact Two-Subset Decidability Split (Why Why3/SMT Stays Essential)

Restricting compiler proofs to `U-SMK_{D,M,ρ,B}` yields two cleanly separated subsets of Austral's
`T1–T5` total fragment ([TotalityCheck.ml](../australVM/lib/liquid/TotalityCheck.ml)):

| Austral Fragment | Decidable in principle in `U-SMK`? | Primary Verification Route | Rationale |
| :--- | :---: | :--- | :--- |
| **Fixed-horizon total Austral** (`T1–T5` + bounded machine ints + fixed-length `Span[T, N]` + bounded folds + `Rat` / `Enclosure` / `ProbVec`; **no** unbounded `List[T]` or unbounded `Int * Int`) | **Yes (finite carrier)** | **Split:** Why3/Alt-Ergo SMT + LRAT/BV for discrete logic/bounds/ADTs + **`U-SMK` rational witness checkers** for Gram/`2M`-SIRK/PCNL | Low-degree spectral/Mehler methods miss Boolean `parity` (`parity_low_degree_l2_error`) and rare boundary inputs of mass `2⁻ᴹ` (`pointInd_sq_expect`), whereas Why3 + `bvcert` handle bit/word/split checks and `decideGram` decides PSD/rank-$R$ in $O(m^3)$. |
| **Full Total Austral Subset** (`T1–T5` with arbitrary `List[T]` under `fold`/`case` or unbounded `Int * Int`) | **No (`Π⁰₁`-complete)** | **Sound partial automation only:** Why3/Alt-Ergo + explicit invariants (no completeness claim) | Arbitrary `fold` + `case` over `List[Nat8]` expresses Post Correspondence Problem verification, and unbounded `Int` multiplication expresses Diophantine equations (MRDP). |

---

## 2. Dual-Verifier Compiler Architecture (Why3/SMT + Ultrafinitist MM0, `U-SMK` & Hardware-Bound Checking)

```text
  .aui / .aum (pragma Liquid_Profile(<lane>) + TRL-U + MemSpace contracts)
       │         ◄─── MachineProfile + HostProfile (prob_kernel/fleet_profiles/*.json + CompilerArena)
       ▼  TypingPass (Stages.Tast)
  TotalityCheck.ml (T1–T5)
    + [landed]   HardwareBoundsGate.ml (lane pragma, footprint walk, E6002..E6033, RegTile)
    + [landed]   UltrafinitistGate.ml (E6040: unbounded List[T] / structural recursive carrier,
                 unrestricted Int * Int, under pragma Liquid_Profile(Ultrafinitist))
       │
       ├──────────────────────────────────────────────────────┬─────────────────────────────────────┐
       ▼                                                      ▼                                     ▼
  [A] Why3 / Alt-Ergo Leg                                [B] U-SMK Rational Witness Generator  [C] LRAT/BV Proof Generator & Checker
      [landed] whyml.rs (trl_u_emit, hw_emit BV64)           [landed] usmk.rs (Rat, Enclosure,     [landed] bvcert.rs + lrat.rs +
      [landed] LiquidConstraints.ml (trl_u_*, Tent2M,                 decide_gram, ln_enclosure,            ../australVM/lib/LratBvCheck.ml
               CrtFrame parity)                                       ConditionalGap::certify,     • Bit-blasts E6002/E6003 (bw_and)
      • Int64 ∈ [-2^62, 2^62), ADT/match, span splits                 ProbVec, kl, pinsker_holds)           & E6009/E6010/E6029 over bv.BV64
      • Arithmetic hw goals E6009/E6010/E6029                         [landed] Tent2M & CrtFrame parity,   • RUP-only LRAT proof re-checked
        (Note: bitwise E6002/E6003 route to [C])                      PCNL R15 parity, GramDecide.ml        in-process (zero solver trust)
                                                                      & .aui suites (041–043)
       │                                                      │                                     │
       └──────────────────────────────────────────────────────┴─────────────────┬───────────────────┘
                                                                                ▼  (all provers & checkers pass)
                   ultrafinitist_usmk.mm0/.mm1  +  refinement_ledger.mm0/.mm1  ──(mm0-rs + mm0-c)──▶ `.mmb`
                   • [landed] Q/B/E carrier axioms (unfer) + P1–P6 ledger cores & row producers (australVM)
                   • [landed] P1 denominator anchored pre-lowering (coverage.loops.mono), P2 source-to-CPS
                     pairing, P6 arena/StepMax/StackMax self-bounds (rows)
                   • [proposed] P2/P4 walk anchoring, non-literal P1 endpoints
                                  │
                                  ▼  Backend compositional transfer (TRANSFER.md — UL6 proof, UL7b DeltaNet bridge)
             clif.mm0 / isa.mm0 (CPU) · mlir_pass.mm0 / layout_certificate.mm0 / PARSED_WGSL.md (GPU)
             + transfer.mm0 (state-level cpu_admit/gpu_admit) + trusted_edges.json
```

Four strict engineering invariants govern this architecture:

1. **Keep Why3/Alt-Ergo subprocess-only (LGPL isolation):** Every Why3 invocation goes through
   [LiquidWhy3.ml](../australVM/lib/liquid/LiquidWhy3.ml) or [whyml.rs](prob_kernel/src/whyml.rs)
   (`WhymlOp::Prove` / `trl_u_emit` / `hw_emit`) as a subprocess (`why3 prove -P alt-ergo`,
   `why3 extract -D unfer_ocaml.drv` for Phase 1 OCaml extraction, and
   `WHY3_CLI` `why3 extract -D deltanet.drv` / `unfer_deltanet.drv` for direct Why3 → DeltaNet
   extraction), preserving the licensing and missing-prover (`NoEngine ≠ Proved`) contract of
   [WHYML_CYCLE](docs/WHYML_CYCLE.md). Both direct improvements in the LGPL `../why3` tree
   (`src/extract/deltanet.ml` + `extraction_drivers/deltanet.drv`) and any optional `.cmxs`
   extraction plugin (`--extra-config`) execute strictly inside the external `why3` subprocess
   (never linked into Apache/MIT Rust or OCaml binaries) and emit user-owned `CoreIR` JSON /
   DeltaNet text.
2. **Double-check `U-SMK` witnesses inside Why3 and MM0:** A heavy numerical certificate (for
   example an $m \times m$ rational Gram factorization `L, d` from `decide_gram`, or rational
   upper/lower bounds for an ensemble KL/Pinsker theorem) is *synthesized* in Rust/OCaml and
   *checked* in polynomial time inside an MM0/WhyML predicate — never blindly trusted.
3. **Never trust an external solver's hardware-bound verdict without checking its proof (`../Vx/` pattern):**
   As implemented in [bvcert.rs](prob_kernel/src/bvcert.rs), [lrat.rs](prob_kernel/src/lrat.rs), and
   [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml) (modeling `../Vx/src/hir/lrat.rs` and
   `../Vx/src/hir/bv_check.rs`), every QF_BV / SMT hardware-bound verdict is verified by an
   in-compiler RUP-only LRAT generator/checker (`sat` assertions re-evaluated on concrete witnesses;
   `unsat` obligations bit-blasted locally and verified from DIMACS + LRAT text). Furthermore,
   `UL4b` established a measured verification split: Alt-Ergo closes arithmetic `E6009`/`E6010`/`E6029`
   word goals via `hw_emit`, whereas 64-bit bitwise `bw_and`/`bw_not` mask tests (`E6002`/`E6003`) do
   not close in Alt-Ergo and are therefore proved exclusively via the `bvcert`/`lrat` +
   `LratBvCheck.ml` bit-blasted RUP leg.
4. **MM0 proof composition & compiler self-boundedness (`SourceSafe ∧ Refines ⇒ TargetSafe`):**
   Follow the compositional contract of [PROOF_CHAIN.md](../australVM/docs/PROOF_CHAIN.md) and
   [COMPOSITION.md](../australVM/docs/proof/COMPOSITION.md). Source-to-CPS preservation follows
   [UL5_REFINEMENT.md](docs/UL5_REFINEMENT.md) (`Tast + TRL-U → CoreIR/CPS`, with P2/P3 ledger cores
   already checked in [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0)). Backend
   lowerings into [clif.mm0](../australVM/mm0/clif.mm0), [isa.mm0](../australVM/mm0/isa.mm0),
   [mlir_pass.mm0](../australVM/mm0/mlir_pass.mm0),
   [layout_certificate.mm0](../australVM/mm0/layout_certificate.mm0), and
   [PARSED_WGSL.md](../australVM/docs/proof/PARSED_WGSL.md) reuse source-level safety, enclosure,
   and hardware-bound proofs while naming every unproved machine/driver edge explicitly in
   `trusted_edges.json`. Simultaneously, compiler passes satisfy `TRL-U` + MM0 self-bounds
   (`CompilerArena`, `StackMax`, `StepMax`). Where optional Lean4export corroboration is used via
   [verify.rs](prob_kernel/src/verify.rs) (`nanoda_lib`), proof terms must remain `rfl`-reducible
   with zero `native_decide` ([LOGOS_MM0](docs/LOGOS_MM0.md)).

### 2.1 Direct Why3 → DeltaNet Code Generation & Untrusted LLM Translation to AustralVM (`PLAN_avm_pkg.md` §4.16 Pattern)

Mirroring the [Nix → AustralVM verifier](../australVM/examples/nix-pkg/README.md) in
[PLAN_avm_pkg.md](../australVM/PLAN_avm_pkg.md) §4.16 (where independently authored Nix
expressions and LLM-generated AustralVM modules are both lowered to DeltaNets and checked for
canonical UNF isomorphism before signed `avm-pkg` packaging), **`UL7b`** uses direct Why3 code
generation to DeltaNets plus DeltaNet equivalence checking to turn an **untrusted LLM** into a
property-preserving Why3 → AustralVM synthesizer:

```text
  WhyML (.mlw + proved U-SMK / capability / SIRK / PCNL postconditions under A1 in_band bounds)
        │
        ▼  why3 prove -P alt-ergo (subprocess-only, LGPL-isolated)
        │  ──▶ Why3 Compile/Translate (ghost erasure, region/effect check, monomorphization) ──▶ typed Mltree
        │
        ├── [Target direct leg]  ../why3 (src/extract/deltanet.ml + extraction_drivers/deltanet.drv,
        │     Pdriver.register_printer "deltanet", WHY3_CLI subprocess; or optional .cmxs via --extra-config)
        │     ──▶ CoreIR JSON (logos/src/core_ir/types.rs + typed Signature + not_lowered manifest)
        │
        ├── [Phase 1 baseline / optional differential oracle]
        │     why3 extract -D unfer_ocaml.drv ──▶ .ml ──▶ ocaml2coreir (logos/src/ocaml_front.rs)
        │
        └── [Untrusted LLM leg (0% TCB): synthesize AustralVM .aui/.aum from .mlw spec ─▶ verify ─▶ retry]
              ──▶ austral2coreir (logos/src/translate.rs)
                        │                                              │
                        ▼  logos/src/deltanet (unf.rs + ted.rs)        ▼  logos/src/deltanet (unf.rs + ted.rs)
                     net_why3, unf_hash_why3, ted_hash_why3         net_au, unf_hash_au, ted_hash_au
                                        │                              │
                                        └──────────────┬───────────────┘
                                                       ▼
                         logos iso-why3 / logos iso-ocaml / uk_austral_defeq
                           (explicit bijection witness π, verified=true fixed-point check,
                            ordered input/output ports)
                         + optional MM0 replay (check-deltanet-fold-mm0 / check-deltanet-conversion)
                                                       │
                                                       ▼  (matched net + A1 range alignment)
                    Extensional Why3 properties transfer to AustralVM (.aui / .aum)
                                                       │
                                                       ▼  independent compiler & loader checks (N8/UL1–UL6)
               TotalityCheck + UltrafinitistGate (E6040) + HardwareBoundsGate/LratBvCheck (E6002..E6033)
               + UL5/UL6 MM0 ledgers + avm-pkg build --plan --for (sources = [unf_hash_why3]) ──▶ load --exec
```

Why emitting DeltaNets directly from Why3 works with the exact same verification power as OCaml
extraction while removing the OCaml translator from the target critical path, reusing
[logos/src/core_ir/types.rs](logos/src/core_ir/types.rs), [logos/src/translate.rs](logos/src/translate.rs),
[deltanet/unf.rs](logos/src/deltanet/unf.rs), [deltanet/ted.rs](logos/src/deltanet/ted.rs),
[deltanet_plugin.ml](../australVM/lib/deltanet_plugin.ml),
[check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion), and
[check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0):

1. **Full Why3 verification power without an OCaml syntax middleman:** Why3's VCgen, Alt-Ergo
   proof discharge, ghost erasure, region/mutability analysis, and monomorphization all happen
   identically *before* `Pdriver` dispatches Why3's verified, ghost-erased, typed `Mltree.decl`
   IR (`../why3` `src/extract/compile.ml` + `src/extract/mltree.mli`) to `printer "deltanet"`
   (`../why3` `src/extract/deltanet.ml`) instead of `printer "ocaml"`. Printing `CoreIR` JSON
   ([logos/src/core_ir/types.rs](logos/src/core_ir/types.rs)) directly from `Mltree` preserves the
   full power of Why3 lemmas, preconditions, postconditions, loop variants, and `TRL-U` invariants
   over the emitted DeltaNet, eliminates OCaml syntax parsing (`ocaml2coreir`), closes the text-only
   sort-comparison caveat recorded on `ul7b.ocaml_dn_translation` in
   [trusted_edges.json](../australVM/mm0/trusted_edges.json), and inspects mutability, exceptions,
   and effects directly on `Mltree` (`Eassign`, `Eraise`, `Eexn`, `Ewhile`, `Efor`, `e_effect`,
   `is_ghost`). The already-landed `ocaml2coreir` / `logos iso-ocaml` bridge remains available as the
   Phase 1 baseline and optional differential execution oracle.
2. **A1 no-wrap integer alignment (`Why3 int` = DeltaNet `Add64` = Austral `Int64`, without 63-bit OCaml `int`):**
   As recorded in [LIQUID.md §8.5](../australVM/docs/LIQUID.md) and
   [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion), Phase 1's
   [unfer_ocaml.drv](../australVM/lib/why3_plugin/unfer_ocaml.drv) maps Why3 `int` to 63-bit
   native OCaml `int` whereas DeltaNet's `Add64` and Austral's `Int64` are 64-bit signed/modular
   and MM0 Peano arithmetic is unbounded. Direct `unfer_deltanet.drv` maps A1-bounded Why3 `int`
   (and `mach.int.Int63`/`Int64`) straight to `CoreIR` `Literal::Int64` / `PrimOp::{Add64,Sub64,Mul64}`,
   eliminating the 63-bit OCaml `int` squeeze while retaining
   [a1_no_wrap.mlw](../australVM/lib/why3_plugin/a1_no_wrap.mlw)'s `in_band` (`|v| < 2^62`) and
   `add_headroom` (`|a + b| < 2^63`) contracts enforced by
   [check-why3-a1-range](../australVM/scripts/check-why3-a1-range) so Why3 mathematical integers
   agree with modular `Add64` (and remain compatible with optional OCaml differential execution).
3. **Closed pure total `Why3-DN` (`Mltree`) fragment with loud refusal (exit `2`):**
   Only pure, total, monomorphic `Mltree` definitions enter the bridge — `Dlet (Lvar | Lsym)`
   bindings, bounded list-fold `Dlet (Lrec rdefs)` lowered to `CoreIR::Fold` over `Nil`/`Cons`,
   `Econst`, `Evar`, `Eapp`, `Efun`, `Elet`, `Ematch` (with `exn_branch = []`),
   `Int64`/`Bool`/`Float64`, `int list`, and (once the reducer's conditional/ADT agent lands) `Eif`
   and finite-tag `Ematch` / immutable `Drecord` (`is_mutable = false`), with **zero** mutable
   `Eassign` / mutable `Drecord`, `Eraise`/`Eexn` exceptions or non-empty `exn_branch`,
   `Ewhile`/`Efor`, multi-statement `Eblock`, `Eabsurd`, `Dexn`, `Dval`, `Lany`, non-fold `Lrec`,
   non-empty `e_effect`, `Obj`, or unbounded recursion. Unsupported `Mltree` constructs in `../why3`
   `src/extract/deltanet.ml` (or optional `.cmxs` plugin), `ocaml2coreir`, or `austral2coreir` must
   be recorded in `not_lowered` and exit `2` (`could not compare`) whenever targeted or called —
   never silently dropped or approximated.
4. **Checked isomorphism witness `π` & port ordering (never bare hashes) & extensional/resource separation:**
   Mirroring `witness_ok` in [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion)
   and `iso_report` in [logos/src/cli/mod.rs](logos/src/cli/mod.rs), acceptance requires a verified
   bijective node-permutation witness `π` mapping every source/target observable node in declared
   parameter order (`p_0, …, p_{k-1}`, catching swapped-argument bugs such as `acc_two p1 p0 p2` in
   [check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0)) plus `verified: true`
   second-pass fixed-point confluence ([Confluence.lean](logos/lean/Confluence.lean)). Algebraic
   polynomial equality via `ted_hash` ([ted.rs](logos/src/deltanet/ted.rs)) applies strictly inside
   the proved A1 no-wrap `Int64` fragment. A passing comparison proves **extensional functional
   equivalence** (`∀ x ∈ D, ⟦austral⟧(x) = ⟦why3⟧(x)`), transferring functional invariants and
   postconditions proved in Why3 onto the AustralVM module, while linear ownership (`memsafe.mm0`),
   `MemSpace` and register bounds (`UL4b`), pass preservation (`UL5`/`UL6`), and capability gating
   (`avm-pkg load --exec`) remain enforced independently by the AustralVM compiler and loader.
5. **Zero LLM trust, subprocess-only LGPL isolation, & explicit TCB ledger:**
   The LLM sits strictly outside the TCB: a hallucinated module simply fails `logos iso-why3` (or
   Phase 1 `logos iso-ocaml`) with exit `2` or `1` and triggers regeneration. Following **N8**, both
   direct `../why3` backend code (`src/extract/deltanet.ml` + `extraction_drivers/deltanet.drv`
   invoked via `WHY3_CLI`) and any optional `.cmxs` plugin run strictly inside the external
   `why3 extract` subprocess (never linked into Apache/MIT binaries), and the extraction printer
   (`ul7b.why3_deltanet_extraction`), Phase 1 `ocaml2coreir` (`ul7b.ocaml_dn_translation`),
   `austral2coreir`, and the DeltaNet reducer are declared explicitly in
   [trusted_edges.json](../australVM/mm0/trusted_edges.json), guarded continuously by
   declared-mismatch pairs, 1-literal mutation tests (exit `1`), differential agreement between
   `deltanet.drv` / `unfer_deltanet.drv` and `unfer_ocaml.drv` on shared anchors, and post-packaging
   `avm-pkg load --exec` checks ([examples/nix-pkg/run.sh](../australVM/examples/nix-pkg/run.sh)).

---

## 3. Ultrafinitist Liquid Type Extensions (`TRL-U`)

Extending the baseline TRL grammar in [LIQUID.md §2](../australVM/docs/LIQUID.md), **`TRL-U`** adds
ultrafinitist sorts, measures, and type-state tags tailored to rational linear algebra, `2M`-dim
`±1`-commutator SIRK spectral enclosures, and PCNL ensemble contracts.

### 3.1 Core `TRL-U` Sorts & Transcendental Elimination Discipline

| `TRL-U` Construct | Underlying Ultrafinitist Representation | Verification Rule & Current Status |
| :--- | :--- | :--- |
| `Rat` (`num / den`, `den > 0`) | Canonical `ℚ` pair inside horizon bound `B` (`[-2^62, 2^62)`) | Exact rational arithmetic (`+`, `-`, `*`, safe division with `den != 0`); overflow guarded (`ultrafinitist_usmk.mm0`, `usmk.rs` `Rat`, `whyml.rs` `trl_u_emit` **landed**). |
| `Enclosure[lo, hi]` | Ordered rational pair `lo <= hi` enclosing an `f64` value | Sound outward interval arithmetic; `f64` enters `TRL-U` solely with explicit roundoff (`u = 2⁻⁵³`) + backward-error margin (`usmk.rs` `Enclosure` **landed**; `.aui` surface **landed** in `041-tent2m-aui`). |
| `Horizon[D, M, R, B]` / `TentLadder[M]` | Positive naturals parameterizing `U-SMK_{D,M,ρ,B}` on `Fin (2 * M) → ℚ` | Fixes the **`2M`-dimensional `±1`-commutator mirrored-tent algebra** (no non-`±1` ladder selector); enforces static interior clearance `L_occ + deg <= M` and N6 mirror guard (`usmk.rs` `Horizon` **landed**; legacy `Krawtchouk`/`SharpCeiling` enum variants retired 2026-12-08, N11 admission enforced). |
| `CrtFrame[k, P, S]` / `ExactCrtRat[q, S, P]` | Tuple of `k` pairwise coprime moduli `m_i >= 2` (`m_i < 2^62`), dynamic range `P = ∏ m_i`, and scale `S > 0` | Arbitrarily large non-ultrafinitist RNS precision carrier per compiled cell (unbounded across families via external `exists_crtSystem_gt`). Enforces centered wraparound margin `2 * S * \|x\| + 1 < P`, rational zero-rounding tag `q.den \| S` (`crtRound_exact_of_dvd`), and matrix rounding budget `m <= F₀ * S` (`crtRoundingTerm_le`) (**`UL3b` landed**, Lean formalization in `ChapterSirkCrtPrecision`). |
| `GramCert[m, R]` | Symmetric rational `m × m` matrix `G` + witness `(k ≤ R, d > 0, L)` | Discharged in $O(m^3)$ by `decide_gram` / `GramWitness::recheck` (`decideGram_sound` / `decideGram_complete`; Rust + Why3 **landed**, and the OCaml `GramDecide` leg **landed** with `UL2` — exact `ℚ`, same refusals, carrier-enforcing). |
| `ProbVec[K]` | Length-`K` vector of nonnegative `Rat` (or `Enclosure`) summing to `1` | Simplex invariants `0 <= p[i]`, `sum(p) == 1` in `ℚ` (`usmk.rs` `ProbVec` **landed**; `.aui` surface **landed** in `043-pcnl-aui`). |
| `SupportTag[s]`, `TransferPool[kind]` | Finite provenance tags (`Train`, `UnlabeledPool`, `OOD`, `TestSplit`) | Nominal subtyping guard blocking `TestSplit` leakage and unverified OOD/adaptation promotion (`usmk.rs` **landed**; `.aui` surface **landed** in `043-pcnl-aui`). |
| `BasinId[b]`, `TargetId[h_t]`, `KernelId[h_k]` | Content-addressed identity hashes (`pcnl/src/certificate.rs`) | Static separation between parameter basins, target definitions, and Markov proposals (`usmk.rs` **landed**; `.aui` surface **landed** in `043-pcnl-aui`). |

**Eliminating transcendentals from the trusted axiom base:** Functions like `exp`, `log`, and
`sqrt` in SIRK/PCNL never invoke continuous analysis or SMT transcendental heuristics inside `TRL-U`.
Instead:
1. Algebraic bounds (Schur margin `b^2 < a_head * d_tail`, Cauchy–Schwarz `‖Xu - μu‖^2 ≤ ε^2`,
   squared Pinsker `2 * TV(p, q)^2 <= KL(p || q)`, and quadratic variance bounds) are rewritten into
   **square-root-free polynomial inequalities** (`uSirk_U4_schur_head_tail_margin`, `tvFin_sq_le_kl`,
   already enforced in `usmk.rs` `ConditionalGap::certify` and `pinsker_holds`).
2. Logarithmic and exponential quantities (`ln`, `exp(-Φ)`, `H(p)`, `KL(p || q)`) are bracketed by
   rational Taylor/hyperbolic envelopes rounded outward onto a fixed `2⁻⁴⁸` dyadic grid so chained
   KL sums stay inside the `B = 2^62` denominator/numerator horizon (`ln_enclosure` /
   `ln2_enclosure` via `2·atanh z` with `|R| ≤ 3|z|^(2N+1)` and zero `f64::ln` already implemented in
   [usmk.rs](prob_kernel/src/usmk.rs)).

### 3.2 Liquid Types for `../unfer/fock_sirk` & `../unfer/ode_sirk` (`2M` `±1`-Commutator U-SIRK)

1. **`TentLadder[M]` & Energy-Operator Safety (`ChapterGegenbauerCCR` §6, `ChapterUltrafinitistSirk` §8):**
   - Contracts carry `Horizon[D, M, R, B]` fixing the `2M`-dimensional `±1`-commutator tent space
     `Fin (2 * M) → ℚ` (`tent_ccr_full`, `‖[a_M, a_M†]‖_op = 1`, `trace_tent_ccr_eq_zero`,
     `tentPoly_eq_probHermiteQ` on `0 <= k <= M`).
   - `TentEnergyOp[M]` distinguishes the **monotone** energy operator `tentNumMat` (`tentNumOp`,
     eigenvalue `k` for all `0 <= k < 2 * M`, `tentNumMat_eq_tentCre_tentAnn_physical`,
     `tentNumMat_mirror_ge`, symmetric lower-bounded `tentNumMat_lowerBounded`) from raw
     `a_M† a_M` (`tentCreOp_tentAnnOp_mirror`), **forbidding** `a_M† a_M` on mirror modes `k >= M`
     (`MirrorHamiltonian`, control **N6** — already enforced for `Tent2M` in `usmk.rs`
     `LadderContract::hamiltonian_operator`).
   - Suppression across the mirror boundary `k >= M` uses `tent_mirror_mehler_suppressed` (`(1 - β)^M <= 1 / (1 + M * β)`).
   - **Cleanup item (`UL3`, done 2026-12-08):** `LadderKind` in
     [usmk.rs](prob_kernel/src/usmk.rs) has the single `Tent2M` variant;
     `LadderKind::admit`/`LadderContract::admit` refuse `"Krawtchouk"`, `"SharpCeiling"` and any
     other name with [`UsmkError::NonPm1Commutator`], and [usmk_validation.rs](prob_kernel/tests/usmk_validation.rs)
     asserts both the admission refusal and the `serde` decode failure (N11).

2. **Gram Whitening & Isometry Certification (`fock_sirk/src/linalg.rs`):**
   - Krylov basis orthonormalization / whitening outputs `V` carry `GramCert[m, R]` verifying
     `Vᵀ V ≈ I` within rational residual tolerance, matching `uSirk_isometry_decideGram` and
     `tent_uSirk_m2_id4_decideGram` (`usmk.rs` `decide_gram` / `isometry_defect` **landed**).

3. **`2M` Hashimoto Shift-Invert & Rational Krylov Error Budgets (`ChapterUltrafinitistSirk` §8):**
   - Resolvent wrappers witness:
     - exact commutator bound `tentCommMat_opBound_one` (`‖C‖_op <= 1` without boundary spikes),
     - shift-invert algebra `tentCommMat_mul_tentShiftInvert`, `tentShiftInvert_isRatShiftInvert`,
       `tentShiftInvert_opBound` (`‖(H + γ I)⁻¹‖ <= (e + γ)⁻¹`), and `tentShiftedProp_inv`,
     - **mirror-mode resolvent contraction** `tentShiftInvert_mirror_bound` (`1 / (M + γ)` on
       `M <= k < 2M`),
     - full-dimension exactness `tent_uSirk_exact_at_full_horizon` (`m = 2 * M`), geometric
       remainder (`uSirk_error_bound`, `uSirk_error_bound_leaky`), logarithmic tolerance & Mehler
       feasibility (`tent_uSirk_converges_to_M_tol`, `tent_uSirk_order_mehler_feasible`), and
       rational U4 stopping / C6 telescoping budgets (`tent_uSirk_U4_stopping`, `tent_uSirk_c6_bound`).

4. **Certified Ritz Enclosures & Strict Separation of Cross-Sector Gap Estimates (`fock_sirk/src/certificate.rs`):**
   - `Certificate` ([fock_sirk/src/certificate.rs](fock_sirk/src/certificate.rs)) maps to a `TRL-U`
     record carrying `Enclosure[θ - δ, θ + δ]` with `δ = residual + roundoff + enclosure` and
     `roundoff >= n^3 * 2^-53 * ‖Ĝ‖` (`h_proj_spectral_norm`, `SectorGroundWitness::from_record`
     **landed** in `usmk.rs`).
   - Enforcing the 2026-11-10 audit in types, cross-sector assembly returns
     `ConditionalGap` (`ConditionalGapEstimate[lo, hi]`) **only**; upgrading to `CertifiedGap`
     requires three non-forgable preconditions checked in `ConditionalGap::certify` (**landed** in
     `usmk.rs`, private constructor):
     1. an explicit witness (`SectorGroundWitness`) that `θᵒ₀` lies within `δᵒ` of the odd-sector ground state,
     2. full-space block decomposition `δ_B + 2*δ_QP + δ_QQ <= E_tail` (`uSirk_fullSpace_block_bound`),
     3. square-root-free Schur coercivity `b^2 < a_head * d_tail` (`uSirk_U4_schur_head_tail_margin`)
        and `E_tail < Δ_cert`.

5. **ODE SIRK & Aeneas Boundary (`ode_sirk/src/{esa,flow}.rs`, `sirk_core_model`):**
   - Polynomial/rational chart transformations in `ode_sirk` carry explicit positive denominator and
     interval-enclosure preconditions (`flow.rs`, `esa.rs`, still `.aui` proposed).
   - Calls into the Aeneas-extracted core model (`sirk_core_model`) retain an explicit trust tag for
     its 7 documented `f64`-body functions ([sirk_core_model/README.md](sirk_core_model/README.md)),
     bridged into `TRL-U` strictly through `Enclosure[lo, hi]` wrappers rather than `f64` equality.

6. **Arbitrarily Large CRT Finite-Precision Bridge & Real-vs-`Tent2M` Error Transfer ([ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean), Landed `UL3b`):**
   - **Explicit `(P, S)` dependence on real/complex Hashimoto–Nodera SIRK:** Quantizing reduced
     `m × m` matrices over `CrtFrame[k, P, S]` incurs `‖B - crtQuantMatrix sys S B‖_op <= m / S`
     (`crt_sqMatrix_opNorm_le`) whenever `2 * S * |B_{ij}| + 1 < P`, yielding the explicit real SIRK
     error bounds `sirkBound C Dmin h 1 m + m / S` (`sirk_end_to_end_crt`,
     `sirk_max_error_crt_explicit`, `sirk_error_le_budget_crt`, `chart_sirk_error_le_budget_crt`,
     `crt_u4_resolvent_gap_explicit`, and `crt_uniform_mass_error_of_rayleigh_edges`). Joint
     convergence requires `m / S_m -> 0` (`sirk_max_error_crt_tendsto_zero`); holding `S` fixed
     traps real SIRK above `1 / S` (`sirk_fixed_precision_floor`) and breaks U2 non-growth
     (`fixed_crt_scale_unbounded`).
   - **Two-sided bridge & exact equality on `Tent2M` U-SIRK inputs:** `tent_uSirk_to_real_sirk_exact`
     lifts rational `Fin (2 * M) -> ℚ` U-SIRK bounds isometrically into `EuclideanSpace ℂ (Fin (2 * M))`.
     `real_sirk_vs_ultrafinitist_crt_bridge`, `real_vs_uSirk_error_diff_le`, and
     `crt_u4_transfer_from_uSirk` bound `|E_real - E_ultra|` linearly in the CRT operator,
     reduced-matrix, and seed mismatches `(δ_op, δ_approx, δ_seed)`. Whenever inputs satisfy
     `ExactCrtRat[q, S, P]` (`q.den | S` and `2 * S * |q| + 1 < P`), CRT quantization error
     vanishes identically (`crtRound_exact_of_dvd`, `real_eq_uSirk_error_of_exact_crt`, witnessed at
     `M = 2`, `[3, 5, 7]`, `P = 105`, `S = 4`, entry `7/4` by `crt_tent_m2_entry00_exact`).
   - **Schedule & C6 accounting (`U-C1`, `U-C3`, `U-C4`):** Maintaining rank-uniform U2/U3 envelopes
     (`errorBudget_crt_nonGrowth`, `uniform_resolvent_envelope_crt`) requires `m <= F₀ * S_m`, while
     setting `S_q = m_q * M_q` (`HorizonSchedule.dyadicCrtScale`, `dyadicCrt_round_eq_inv_horizon`)
     aligns `m_q / S_q = 1 / M_q` and `m_q <= S_q / 4^q` yields summable three-term `C6` remainders
     (`C6CrtCertificate`, `dyadic_crt_remainder_summable`, vs. `fixed_crt_scale_not_summable`). Per
     `crt_precision_not_continuum`, enlarging `(k, P, S)` changes `SolverBudget` only and never
     refines physical cutoffs `(a_q, L, R_q)`.

### 3.3 Liquid Types for AI Model Ensembles (`../unfer/pcnl/` & `../timepiece/pcnl.md` S0–S6)

Every `TRL-U` AI-ensemble refinement maps 1-to-1 onto a landed Lean theorem in
`../timepiece/BookProof/MCMC/` (`S0–S6`) or `../timepiece/BayesianTransformer/` and its Rust
runtime counterpart in `../unfer/pcnl/src/`. The rational probability/KL/Pinsker/provenance/SWA/vector-distill
witness core (`ProbVec`, `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`, `SupportTag`,
`TransferPool`, `swa_mean`, `VectorDistillTarget::certify_uncertainty`) has **landed** in
[usmk.rs](prob_kernel/src/usmk.rs), while R15.2 dark-knowledge distillation, R15.3 shell-hinge bounds,
and byte-exact R15 campaign replay are live in `../unfer/pcnl/`; the `.aui` wrappers for the six
remaining modules and the `r15_parity` compiler coupling have landed (`UL4`, fixture 006 and
[r15_trl_u_parity.rs](prob_kernel/tests/r15_trl_u_parity.rs)).

| AI Ensemble Layer | Rust Modules (`../unfer/pcnl/src/`) | Lean Theorems (`../timepiece/`) | `TRL-U` Contract & Compile-Time Rejection Rule |
| :--- | :--- | :--- | :--- |
| **Target/Kernel Identity & Pool Hygiene (D0, R15.0–R15.1)** | `certificate.rs`, `manifest.rs` | D0 / R15 provenance invariants | Distinct `TargetId`, `KernelId`, `AdaptationFrozen == true` post-burn-in, and `TransferPool` disjointness rejecting any flow from `TestSplit` or teacher outputs into evidence prefixes (`usmk.rs` `TransferPool` **landed**). |
| **Satisficing Target & Plateau Odds (S0)** | `satisficing.rs`, `ensemble.rs`, `evidence_enclosure.rs` | `SatisficingTarget.lean` (`huberSatPot_eq_zero_of_le`, `plateau_odds_bound`) | Nonnegative `L(θ) >= 0`, `τ > 0`, `κ > 0`, `0 <= α`, certified `Z_lo = p0_mass * exp_lo(-phi_sup) > 0`, valid `KneeRule` parameters, and vanishing Huber gradient inside `{L <= τ}` when `α == 0`. |
| **Prior-Refresh Doeblin, Canaries & Unadjusted Pricing (S1, S6, SG-pCNL)** | `certificate.rs`, `operator_cert.rs`, `approx_pricing.rs` | `PriorRefreshDoeblin.lean`, `GaussianProductGap.lean`, `ApproximateKernelError.lean`, `GradientNoise.lean`, `GlobalLipschitz.lean` | `MinorizationCert` enforces `0 < ω <= 1` and `c = ω * Z_lo / M`; `GaussianOperatorCert` enforces `0 < h * λ < 2` (`1 - h*λ ∈ (0, 1)`) and bias factor `1 / (1 - h*λ/2)`; `GlobalLipschitz` requires `ε > 0` for `W/(‖W‖+ε)`; `GradientNoise` tracks `((N/B + 1) M)^2`; `CanarySpectralCert` **cannot coerce** to a full-space nonlinear transformer gap (`MissingDtEstimate`). |
| **Intra-Basin SWA vs. Barriers (S2)** | `swa.rs`, `ensemble_diag.rs` | `IntraBasinSWA.lean` (`satPot_swa_le`, `swaMeanSq_le`, `relu_swap_midpoint_error`) | Averaging `θ_swa = K⁻¹ Σ θ_k` is typed over `(BasinId[b], ConvexFloorFlag[true])`: unaligned inter-basin checkpoints from distinct `BasinId`s are rejected (`usmk.rs` `swa_mean` **landed**); `OptimizerEndpoint` is typed distinctly from `ExplicitNoiseSample` targeting `π_{τ,κ,α}`. |
| **PAC-Bayes Basin Certificates (S3)** | `certificate.rs`, `pacbayes` checks | `PacBayesBasin.lean` (`klDens_gibbs`, `klDens_conditioning`, `pacBayes_bound`) | Requires `N >= 1`, i.i.d. bounded score `b ∈ [0, 1]`, positive basin mass `P_0(A) > 0`, and mixture-KL upper enclosure `M⁻¹ Σ KL(Q_m || P_0)` (`usmk.rs` `mixture`/`kl` **landed**). |
| **Inter-Basin Categorical & Vector Distillation (S4)** | `distill.rs`, `ensemble_diag.rs` | `PosteriorDistillation.lean` (`tvFin_sq_le_kl`, `mean_plus_minus`) | **Categorical:** `p_ens : ProbVec[K]` guarantees `KL(p_ens || q) >= 0`, Jensen–Shannon gap `H(p_ens) - mean H(p_m) >= 0`, and rational Pinsker `2 * TV^2 <= KL` (`usmk.rs` **landed**). **Vector:** `VectorDistillTarget` requires both `mean` and `spread` heads (`MeanOnlyVectorTarget` tagged `SpreadCollapsed` cannot certify uncertainty, `usmk.rs` `certify_uncertainty` **landed**). OOD outputs carry `SupportTag[OOD]`. |
| **Ensemble RL Policies & Return Stability (S5)** | `rl_track.rs`, `mdp.rs`, `policy_model.rs`, `policy_readout.rs`, `constrained.rs`, `continual.rs`, `dt_subspace.rs` | `PolicyDistillationReturn.lean` (`distilled_return_bound`), `PredictiveErrorFromGap.lean` | Enforces `|V(π_ens) - V(π_stu)| <= (1/2) * R_span * H * (H + 1) * delta_tv` (`R_span >= 0`, `H >= 1`); separates `PerStepBMA` from `EpisodeDraw`, separates `OptimizationConstrained` (`constrained.rs`) from `McmcSample`, and requires prefix retention on `continual.rs` streams. |

**Retired & excluded AI surfaces:** Following [pcnl.md](../timepiece/pcnl.md) and
[EDGE0_RLCD_PLAN.md](pcnl/EDGE0_RLCD_PLAN.md), the retired **R9 / Edge0-RLCD** latent-MoE /
four-path REINFORCE U-statistic and the deprioritized **R12** signed rotation head are excluded
from `TRL-U` contracts and MM0 witness generation.

### 3.4 Hardware-Bound Liquid Types & Dual Proof Obligations (Compiled Programs & Compiler Self-Bounds, `../Vx/` Pattern)

Following the heterogeneous placement, capacity, seam, and solver-checking discipline of `../Vx/`
(`../Vx/README.md`, `../Vx/fleet/README.md`, `../Vx/src/hir/{memory,seam,lrat,bv_check}.rs`,
`../Vx/formal/memory_model/vx.cat`), `TRL-U` makes hardware limits first-class type-level
obligations for **both** compiled AustralVM workloads and the verified compiler itself. Most of the
schema, build-gate, RUP/LRAT bit-blaster, Austral lane pass, and raw-pointer `E6033` `RegTile`
recognizer have **landed** (`UL4b`).

#### 3.4.1 Declarative Machine & Host Profiles (`../Vx/fleet/README.md`, `../Vx/src/hir/memory.rs`)

- **Shared vocabulary without fabricated spaces ([hwprofile.rs](prob_kernel/src/hwprofile.rs)):**
  Targets share a common space vocabulary (`CPU_DRAM`, `HBM`, `L2`, `SMEM`, `REG`, `NPU_SRAM`), but
  each `MachineProfile` declares a space *only if the hardware physically possesses it* (omitting
  `SMEM` on `x86_64_host` and `x86_64_npu_stick` causes compile-time `E6009` refusal rather than
  inventing a capacity number). Three SKU profiles ship under `prob_kernel/fleet_profiles/`:
  `x86_64_h100_sxm.json`, `x86_64_host.json`, and `x86_64_npu_stick.json`.
- **Hierarchy & coherence laws:** `within:` edges form a DAG where every space has positive
  `capacity`, `alignment`, `granule`, `replicas`, and `scope` (`thread`, `subgroup`, `sm`,
  `device`), `cap(child) <= cap(parent)`, `Topology` specifies `levels` and supported `dtypes`, and
  every hardware number carries an explicit provenance tag (`spec:`, `measured:`, or `unverified`).
- **Separate `--host` and `--machine` + roofline contention honesty:** Staging through host
  memory requires an explicit `HostProfile` (`E6014`-style refusal otherwise), extended with
  `CompilerArena` for SafestOS and compiler execution. Contention timings carry explicit `Sharing`
  records whenever concurrent flows traverse the same link (`../Vx/src/hir/memory.rs`).

#### 3.4.2 Hardware-Bound Liquid Obligations for Compiled AustralVM Programs (SIRK, PCNL & Kernels)

| Hardware Bound Class (`../Vx/` inspiration) | `TRL-U` Obligation, Diagnostic & Landed Check | SIRK (`2M` `±1` Tent) / PCNL / Runtime Concretion |
| :--- | :--- | :--- |
| **Capacity admission (`E6009`/`E6010`, `NpuDmaGate`)** | Single-allocation `aligned_size(buf) <= cap(space)` and peak live working-set sum `<= cap(space)` in `hwprofile.rs`, `whyml::hw_emit` (`bv.BV64`), `bvcert`/`lrat`, and `HardwareBoundsGate.ml` (**landed**). | Pins `Horizon[D, M, R, B]` to real SRAM/HBM bytes: `StateDictionary`, `m × m` Gram/whitened matrices, and **`2M` tent tiles** `(2 * M) * sizeof(f64)` ([GPU_PLAN.md](../australVM/docs/proof/GPU_PLAN.md), [NPU_PROFILE.md](../australVM/docs/proof/NPU_PROFILE.md)); `M` PCNL checkpoints, SWA accumulator, and `TransferPool` batches. For `UL3b` CRT/RNS lanes (`CrtFrame[k, P, S]`), sizes `k`-channel residue tiles `(2 * M) * k * sizeof(word)` and `m × m × k` residue matrices (`k = O(log P)` via `two_pow_le_modulus`) inside `HBM`/`SMEM` budgets so SKUs incapable of holding `(m, S_m, P)` fail admission at compile time. (The `2M` tent tile fixture `tent_2m_tile`, with `tent_2m_tile_beyond_smem_fails` as its oversize control, replaced `sharp_ceiling_tile` in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs).) |
| **Address-space visibility & pointer domains (`E6003`, `E6029`)** | Every `Span`/`Buffer`/`Tensor` carries its `MemSpace`; dereferencing outside `visible_from` or mismatching space fails. Bit-mask checks proved in `bvcert`/`lrat` (**landed**; Alt-Ergo `bw_and` bypassed cleanly). | Prevents host SafestOS cells from dereferencing `HBM`/`NPU_SRAM` device addresses directly across [SOURCE_IR.md](../australVM/docs/proof/SOURCE_IR.md). |
| **Linear transfers & reachability (`E6002`)** | Moving data between spaces requires explicit linear `transfer(src, dst_space)` along a declared hardware edge (`HardwareBoundsGate` + `bvcert`/`lrat`, **landed**; `safestos/cranelift/src/hardware_gate.rs` appends `prob_kernel::buildgate::lane_seams`). | Enforces single-consumer linearity ([linearity_certificate.mm0](../australVM/mm0/linearity_certificate.mm0)) across host → HBM → L2 → SMEM (SIRK) and host ↔ NPU SRAM (PCNL). |
| **Per-hop seam & scoped sync (`../Vx/src/hir/seam.rs`, `vx.cat`)** | Bit-packed abstract footprint state (`Bot`/`Const`/`Top`) + transfer sync tag (`Relaxed` only within one scope; host arrival requires DMA wait; chain strength = weakest hop), discharged in `whyml::hw_emit` + `bvcert`/`lrat` (**landed**). | Rejects reading async DMA outputs before await/fence and blocks subgroup/block/device scope mismatches ([PARSED_WGSL.md](../australVM/docs/proof/PARSED_WGSL.md)). |
| **Register indexing, bank layout & native `dtypes` (`E6033`, `layout_certificate.mm0`)** | `REG`-placed tiles require compile-time-constant in-range indices (`RegTile`, refused rather than spilled) and native `Topology.dtypes`. Reachable from Austral source via `pragma Unsafe_Module;` raw pointer index `p[k]` (`p + k·sizeof T`, measured in [CpsLoopLoweringTest.ml](../australVM/test/CpsLoopLoweringTest.ml)); `Memory.allocateBuffer` is a register tile too: the mono id is opaque, so the callee is identified by its shape (one `MReturn`, the `au_calloc` embed, its count the callee's own parameter) and a call with a literal count is the anchor (`RegTile.allocators_of_decls`). | Prevents silent register spilling and blocks undeclared tensor ops (e.g. `fp4` on H100); the `layout_certificate.mm0` swizzle/bank composition is landed under `UL6` (certificates 9–10: the composition with every bank rotation, over the general `(a, b, m)` image theorems `row_image_eq`/`grid_image_eq`, which the artifact names on its `-- not-certified:` line). |

#### 3.4.3 Hardware-Bound Proofs for the Verified Compiler & AustralVM Runtime Itself

1. **Compiler self-boundedness (`CompilerArena`, `StackMax`, `StepMax`):**
   `HardwareBoundsGate` (`prob_kernel/src/buildgate.rs`, `logos/src/austral_codegen/hardware.rs`,
   and `../australVM/lib/HardwareBoundsGate.ml`) already measures `arena_bytes` for the pass walk
   and refuses plans exceeding `CompilerArena` (e.g., an 8-byte `CompilerArena` fails cleanly in
   `build_gate_validation.rs`, **landed**). All three figures reach MM0 ledger rows (`UL5` P6):
   `HardwareBoundsGate.refinement_rows_json` writes the walk's `bytes` against the host's
   `CompilerArena`, its `steps` against the declared `StepMax` (the same budget a P1 loop row's
   measure is checked against — the compiler is inside the bound it imposes) and its `depth`
   against the declared `StackMax`, and
   [scripts/refinement-ledger-rows](../australVM/scripts/refinement-ledger-rows) decides each
   comparison, then states the instance (`mm0/rows/Tiles.{json,mm0,mm1}`), refusing to state the
   half whose ceiling the host never declared — pinned as `mm0/rows/Undeclared.{json,mm0,mm1}`, a
   build whose host declares the arena and neither `StepMax` nor `StackMax`, so only the arena
   half is stated. `refinement_ledger.mm0` proves the shared-budget
   cores (`p6_a_pass_fits_the_step_bound`, `p6_the_loop_fits_the_step_bound`,
   `p6_a_pass_fits_the_stack_bound`), so a `StepMax` that covers the compiler's walk and a
   program's loop bounds both. Solver work `<= StepMax` for the Why3 leg (`parikh_proof_chain_drift`)
   remains queued.
2. **Solver-untrusted proof checking (`../Vx/src/hir/lrat.rs`, `../Vx/src/hir/bv_check.rs`):**
   Implemented in [bvcert.rs](prob_kernel/src/bvcert.rs), [lrat.rs](prob_kernel/src/lrat.rs), and
   [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml): `gate_build` derives a RUP-only LRAT
   refutation of the negated `bv.BV64` obligation conjunction (`certify` self-checks before
   returning), emits deterministic `<module>.<lane>.cnf`/`.lrat` files, and `../australVM` re-checks
   them in-process. RAT hints and solver `unsat` verdicts alone are never accepted (N9).

---

## 4. Implementation Status & Phased Roadmap (`UL0–UL8`)

### 4.1 Present Implementation Ledger (2026-12-19)

| Packet | Status | Landed Artifacts & Measured Checks | Remaining Work |
| :--- | :---: | :--- | :--- |
| **`UL0`** | **Implemented (in `unfer`)** | [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0), [ultrafinitist_usmk.mm1](logos/mm0/ultrafinitist_usmk.mm1), [check-ultrafinitist-usmk](scripts/check-ultrafinitist-usmk) (steps 1–2: axiom audit + `mm0-rs`/`mm0-c` + tampered proof rejection). | Mirror/bundle into `../australVM/mm0/` if cross-repo standalone checks require it. |
| **`UL1`** | **Implemented** | `pragma Liquid_Profile(<lane>)` parsed (`CstUtil.ml`, `Cst.ml`, `Compiler.ml`) and resolved by [HardwareBoundsGate.ml](../australVM/lib/HardwareBoundsGate.ml); `E6001` unknown lane & duplicate conflicting lane refusal tested in [HwLanePragmaTest.ml](../australVM/test/hw_lane_pragma/HwLanePragmaTest.ml) (9 cases). [UltrafinitistGate.ml](../australVM/lib/liquid/UltrafinitistGate.ml) enforces the finite-carrier profile for a module that declares `Liquid_Profile(Ultrafinitist)`, refusing `E6040` **UF1** (unbounded carrier: the TRL `List[T]` sort, or any declared type that reaches itself — structural, not a name test) and **UF2** (unrestricted `x * y`, where a literal scaling `2 * n` is admitted); the profile is orthogonal to the lane (`profiles` beside `lanes`, only lanes can conflict), module pragmas reach the typed pass via `Compiler_plugin.set_module_pragmas`, and the gate is inert without the declaration. Measured in [UltrafinitistGateTest.ml](../australVM/test/ultrafinitist_gate/UltrafinitistGateTest.ml) (6 cases through the real compiler): `Span[Nat8, n]` + `2 * n` admitted, recursive `List`/`Chain` and `m * n` refused `E6040`, the same product contract with no profile admitted, `Sirk` + `Ultrafinitist` admitted in the `sirk` lane. | Maintain the suite as the profile's acceptance; a new `Liquid_Profile` value that is neither a lane nor the profile must stay `E6001`. |
| **`UL2`** | **Implemented (Rust + Why3 + OCaml)** | [usmk.rs](prob_kernel/src/usmk.rs) (`Rat`, `Enclosure`, `decide_gram`, `GramWitness::recheck`, `isometry_defect`), [usmk_validation.rs](prob_kernel/tests/usmk_validation.rs), [whyml.rs](prob_kernel/src/whyml.rs) (`trl_u_emit` + `WhymlOp::Prove` Alt-Ergo, the four `TrlUKind` sorts), and the OCaml leg: [GramDecide.ml](../australVM/lib/liquid/GramDecide.ml) decides `G ⪰ 0 ∧ rank ≤ R` over exact `ℚ` (LDLᵀ, same check order and refusal texts as `usmk::decide_gram`, A1 carrier re-checked so both legs refuse the same matrices), [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml) renders the general `TRL-U` obligations (`trl_u_rat`/`trl_u_enclosure`/`trl_u_prob_vec`/`trl_u_gram`, `trl_u_goals`, `trl_u_mlw`), [trl_u_goals.rs](prob_kernel/examples/trl_u_goals.rs) emits the Rust leg's goal set, and [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml) holds the two together through `TrlUGoalGolden` (7 cases, incl. the sort/decide refusals). | Keep `regen-goal-golden trl_u --check` current; two planned mechanisms were deliberately not followed and the reasons are in `../australVM/docs/LIQUID.md` §8.5 (no extraction: the driver's `int` wraps where the Rust leg's `checked_*` refuses; no `Compiler_plugin` ref: `austral_core` cannot depend on `austral_liquid` or Zarith). |
| **`UL3`** | **Implemented (Rust + Lean + Why3 + OCaml + `.aui`)** | `usmk.rs` `ConditionalGap::certify` → `CertifiedGap` (private constructor, three N4 checks); single-variant `LadderKind::Tent2M` with N11 admission; `usmk.rs` parity checkers `tent_comm_op_bound_one`, `tent_shift_invert_mirror_bound_holds`, `tent_shifted_prop_inverse_holds`, `tent_order_mehler_feasible`, `tent_u4_stopping_holds` + `u_sirk_budget`, `tent_c6_bound_holds` (all exact `ℚ`); the same five bounds as `whyml::TrlUKind::TentBound` goals (`tent_comm_bound`, `tent_mirror_contract`, `tent_mehler_order`, `tent_u4_stopping`, `tent_c6_telescoping`), discharged by `why3 prove -P alt-ergo`; OCaml parity leg in [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml) (`tent_goals`) checked against [tent2m_goals.rs](prob_kernel/examples/tent2m_goals.rs) via [regen-goal-golden](../australVM/scripts/regen-goal-golden) and [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml); `../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean` §8; and the `.aui` wrappers + bare-`Float64` refusal fixture in [041-tent2m-aui](../australVM/test-programs/suites/041-tent2m-aui/README.md). | Maintain golden sync on edits to §8 `TentBound` goals (`regen-goal-golden tent2m --check`). |
| **`UL3b`** | **Implemented (Rust + Lean + Why3 + OCaml + `.aui`)** | **Landed in `../timepiece` (2026-12-08):** [ChapterSirkCrtPrecision](../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean) (`CrtSystem`, `exists_crtSystem_gt`, `crt_sqMatrix_opNorm_le`, `sirk_max_error_crt_explicit`, `sirk_error_le_budget_crt`, `sirk_max_error_crt_tendsto_zero`, `sirk_fixed_precision_floor`, `tent_uSirk_to_real_sirk_exact`, `real_sirk_vs_ultrafinitist_crt_bridge`, `real_vs_uSirk_error_diff_le`, `real_eq_uSirk_error_of_exact_crt`, `crt_tent_m2_entry00_exact`), [ChapterBudgetEnvelope](../timepiece/BookProof/Sirk/ChapterBudgetEnvelope.lean) §4, [Convergence](../timepiece/BookProof/BalabanRG/Convergence.lean) (`C6CrtCertificate`), [ChapterYangMillsResolventBudget](../timepiece/BookProof/Qym/ChapterYangMillsResolventBudget.lean), [ChapterYangMillsTransverseChart](../timepiece/BookProof/Qym/ChapterYangMillsTransverseChart.lean) (`chart_sirk_error_le_budget_crt`), [ContinuumManifest](../timepiece/BookProof/OSReconstruction/ContinuumManifest.lean) §6b (`CrtPrecisionBudget`, `dyadicCrtScale`), and `Book/{SirkReliability,UltrafinitistSMK}.lean`. | **Leg 1 — Rust:** `CrtFrame`/`rat` witness checkers (`crt_encode`/`decode_int`, `crt_round_exact_of_dvd`, matrix `m/S` budget, the `M=2, [3,5,7], P=105, S=4` parity test) in `usmk.rs`/`usmk_validation.rs`. **Leg 2 — Why3 + OCaml:** cross-multiplied integer goals for the four guards (`TrlUKind::CrtBound`), emitted by [crt_goals.rs](prob_kernel/examples/crt_goals.rs) and re-derived on the OCaml side by `crt_goals` in [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml); [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml) holds the two to each other through `CrtGolden`, generated by `lib/liquid/dune` from [crt-goals.txt](../australVM/lib/liquid/golden/crt-goals.txt) and re-pinned only by [regen-goal-golden](../australVM/scripts/regen-goal-golden) (`crt --check`). **Leg 3 — `.aui` + hardware:** [042-crt-aui](../australVM/test-programs/suites/042-crt-aui/README.md) states `CrtFrame[k, P, S]` / `ExactCrtRat[q, S, P]` on the interface (wraparound margin and `q.den \| S` cross-multiplied to integers) and pins the refusal of a body that returns the bare `Int64`; `rns_tiles_fit_the_declared_spaces` admits the `(2 * M) * k * sizeof(word)` residue tile and the `m × m × k` residue matrix against the shipped `f100` profile with `rns_tile_beyond_smem_fails` as its oversize control, both in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs); `crt_n12_controls_refuse_the_fixed_precision_promotions` carries N12.1–N12.4 as one refusal test. |
| **`UL4`** | **Implemented (the four prohibitions, the module surface and the coupled R15 leg)** | `usmk.rs` (`ProbVec`, `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`, `ln_enclosure`/`ln2_enclosure`, `SupportTag`, `TransferPool`, `swa_mean`, `VectorDistillTarget::certify_uncertainty`); R15.2/R15.3/byte-exact replay in `pcnl/`; the `.aui` surface in [043-pcnl-aui](../australVM/test-programs/suites/043-pcnl-aui/README.md) — `PcnlSupport` (N6's `testSplit == 0` and `adaptationFrozen == true` as stated requirements), `PcnlSimplex` (`ProbVec[K]` + `2·tv² <= kl`), `PcnlSwa` (`BasinId`/`Window` as **different types**, so an unaligned average is a type error), `PcnlDistill` (`SpreadCert` vs `MeanTarget`) — with the four refusals as captured compiler diagnostics; fixture 006, the other six modules (`PcnlSatisficing`, `PcnlEnsembleDiag`, `PcnlRlTrack`, `PcnlCertificate`, `PcnlManifest`, `PcnlContinual`) as interface/body pairs stating each module's own invariant; and [r15_trl_u_parity.rs](prob_kernel/tests/r15_trl_u_parity.rs), the coupled leg: pcnl's own `tv_distance` on the S2 pair is compared to the `Rat(1/4)` the `TRL-U` goal names, and the module must be discharged by alt-ergo. | Nothing pending in the packet's surface: every module the packet names has a contract, and the four prohibitions are type-level. |
| **`UL4b`** | **Implemented** | [hwprofile.rs](prob_kernel/src/hwprofile.rs), `prob_kernel/fleet_profiles/*.json`, `whyml::hw_emit`, [bvcert.rs](prob_kernel/src/bvcert.rs), [lrat.rs](prob_kernel/src/lrat.rs), [buildgate.rs](prob_kernel/src/buildgate.rs), [hardware.rs](logos/src/austral_codegen/hardware.rs), [HardwareBoundsGate.ml](../australVM/lib/HardwareBoundsGate.ml), [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml), [hardware_gate.rs](../australVM/safestos/cranelift/src/hardware_gate.rs), `RegTile`/`E6033` ([CpsLoopLoweringTest.ml](../australVM/test/CpsLoopLoweringTest.ml)), `tent_2m_tile` / `tent_2m_tile_beyond_smem_fails`, and the P6 ledger rows (`refinement_rows_json`: arena, `StepMax`, `StackMax`). | No open limit on the register claim: `Memory.allocateBuffer` is a tile (`RegTile.allocators_of_decls` + `test_a_source_allocator_buffer_is_a_register_tile`), its promotion is executed by the JIT (`test_a_source_allocator_tile_executes`), and the refusal end is pinned too — a buffer handed to another function is not a tile (`test_an_escaping_allocator_buffer_is_not_a_tile`): the plan claims no registers and the allocation survives in the CPS. |
| **`UL5`** | **Proposed (relation drafted; P1–P6 arithmetic cores + row producers landed, P1's denominator anchored pre-lowering)** | [UL5_REFINEMENT.md](docs/UL5_REFINEMENT.md); [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0) + [refinement_ledger.mm1](../australVM/mm0/refinement_ledger.mm1) (P1–P6 arithmetic cores, 18 theorems, 0 `sorry`); P1–P6 row producers ([HardwareBoundsGate](../australVM/lib/HardwareBoundsGate.ml), [RefinementRows](../australVM/lib/RefinementRows.ml), [LiquidConstraints](../australVM/lib/liquid/LiquidConstraints.ml)) → [mm0/rows](../australVM/mm0/rows/README.md) gated by [trusted_edges.json](../australVM/mm0/trusted_edges.json) + [check-trusted-edges](../australVM/scripts/check-trusted-edges); [RefinementCounterexamplesTest.ml](../australVM/test/RefinementCounterexamplesTest.ml); [LiquidErasureTest.ml](../australVM/test/LiquidErasureTest.ml). | `UL5` P6's self-bounds are all rows (`arena`/`CompilerArena`, `steps`/`StepMax`, `depth`/`StackMax`), and `refinement_ledger.mm0` carries their cores (18 theorems). P1's runtime-bound rows state a symbolic count (`iterations = n + k`, `measure = n + k + 1`) instead of staying uncountable, P1's denominator carries the monomorphic tree's count (`coverage.loops.mono`), and P2's source-to-CPS link is a row figure: `Compiler_cps` records the source variable each release frees, `LinearityCheck` counts its uses, and the script requires `edges == uses` (`coverage.releases.sources`). |
| **`UL6`** | **Implemented (layout half and per-buffer transfer certificate landed)** | Baseline `clif.mm0`, `isa.mm0`, `mlir_pass.mm0`, `layout_certificate.mm0`, `COMPOSITION.md` exist in `../australVM`. The layout half is closed: `../timepiece/Layout.lean` carries ten `rfl` certificates — the list/layout bijectivity family and the bank-conflict family's composition with every bank rotation (`swizzle_rotations`, `swizzle_composition`) — re-verified in nanoda and re-emitted as `mm0/layout_certificate.{mm0,mm1}` (39 term/def, 29 ax/thm; trust split 5 structural / 5 grounded). The two image facts the per-shape instances used to check are now general theorems — `row_image_eq` (row image `m/gcd(a,m)`) and `grid_image_eq` (grid image `m/gcd(a,b,m)`), both proper subgroups for every `(a, b, m)` with `0 < m`. They are in the pinned export and nanoda-checked, but not certificates: `mm0-c` checks a closed Bool reduction and `cic.mm0`'s `teq` layer has no induction, so the artifact names them on its generated `-- not-certified:` line instead of shrinking its certificate set silently. The transfer half's certificate is landed: [transfer.mm0](../australVM/mm0/proof_chain/transfer.mm0) + `.mm1` state and prove `SourceSafe ∧ Refines ⇒ TargetSafe` for the two residual lowerings (`cpu_admit` CLIF→ISA, `gpu_admit` MLIR→target) as an axiom-free fragment assembled over PC02's word theory and PC03's relation (`clamp_chain_cpu_hi`/`clamp_chain_gpu_hi` spend PC03's `edge_src_ir` as the chain's first hop; 26 theorems, assembled `3 sorts, 32 term/def, 54 ax/thm`). The certificate carries **states, not words**: a state is PC02's `Mem` (one word per index), the lowering is `*_admit_state`, and `cpu_state_cell_hi`/`gpu_state_cell_hi` plus `state_frame_{cpu,gpu}_hi` cover every live cell of it — the live domain is the plan's predicate (`plan_live_<edge> m b i`, defined as that buffer's `plan_places_<edge> b` on that edge's admitted image), the cells the lowering rewrites by the edge, the rest by the frame — so one proof instance is a statement about every live word the plan carries and no live cell is exempt. Its bound is no longer a bare premise: each edge and each buffer has its own placement-plan ceiling (`plan_ceiling_cpu b`, `plan_ceiling_gpu b`), and its two facts (`plan_places_<edge> b` on the lowering's image, `ule (plan_ceiling_<edge> b) u100`) compose by PC02's `ule_trans` in `plan_ceiling_cpu_bound`/`plan_ceiling_gpu_bound`. The producer fills each buffer's ceiling from its P3 `off + size <= extent` row (`HardwareBoundsGate.refinement_rows_json` emits per-buffer `ceilings`, checked by `scripts/refinement-ledger-rows`). Each lowering's edge is a `lowering` edge in [trusted_edges.json](../australVM/mm0/trusted_edges.json), whose producer list names the plan (`HardwareBoundsGate`), cross-checked against the certificate's `-- edge:` markers by [check-trusted-edges](../australVM/scripts/check-trusted-edges); [ul6-transfer](../australVM/scripts/ul6-transfer) checks the assembly, refuses nine mutations of the plan premises/live domain/edge/proof (weakened ceiling, ceiling past the model, plan premise at the source word, GPU theorem spending the CPU ceiling, ceiling taken for another buffer, live-cell domain at the source word, wrong edge, flipped edge, swapped chain hop) and reports a finite necessity witness. [docs/proof/TRANSFER.md](../australVM/docs/proof/TRANSFER.md) records the split. | The certificate is closed at edge and buffer granularity: `plan_ceiling_<edge> b`, `plan_places_<edge> b`, and `plan_live_<edge> m b i` spend only buffer `b`'s ceiling, and the producer's per-buffer `ceilings` rows come from the P3 `off + size <= extent` rows. The producer figures remain the trusted edge (`HardwareBoundsGate.refinement_rows_json`, `scripts/refinement-ledger-rows`). |
| **`UL7`** | **Implemented (round trip for the 4 extracted compiler gates)** | [check-ul7-roundtrip](../australVM/scripts/check-ul7-roundtrip) runs `why3 prove -P alt-ergo` on the four `.mlw` specs the compiler links (`Authorize_gate` 5 goals, `Npu_dma_gate` 2, `Cps_gate` 3, `LiquidMeasure` 1; no `NoEngine`/`Unknown`/`Timeout` accepted, no `axiom`/`parameter`/`admit`/`sorry`/`native_decide` in the source), re-extracts each with `unfer_ocaml.drv` and requires byte-identity with the linked `.ml`, checks the driver maps `int` to native OCaml `int` (not Zarith) and the linking dune `(modules …)` lists name no Why3 library, and re-checks the UL5 P6 self-bound row `mm0/rows/Tiles.{mm0,mm1}` with `mm0-rs` + `mm0-c` (`bytes <= cap`, `steps <= step_max`, `depth <= stack_max`, tampered proof refused). The optional nanoda pure-`rfl` leg re-checks `confluence.ndjson` through `prob_kernel/examples/verify_export` when built. Wired into [verify-invariants](../australVM/scripts/verify-invariants) and `scripts/check-ultrafinitist-usmk` §7. | Keep the four modules linked and the P6 row current; a per-plugin runtime figure row is not claimed (the compiler walk's P6 row is the UL5 self-bound), and direct `unfer_deltanet.drv` extraction stays `UL7b.2b` (blocked on `../why3`). |
| **`UL7b`** | **Partial (`UL7b.1`+`.1b` Phase 1 OCaml-DN baseline, `UL7b.2` A1 band, and six `UL7b.4` anchors landed; direct Why3 → DeltaNet `UL7b.2b` proposed; `UL7b.3` admission loop landed)** | **Landed prerequisites & Phase 1 baseline:** `logos/src/deltanet/` ([unf.rs](logos/src/deltanet/unf.rs), [ted.rs](logos/src/deltanet/ted.rs), [translate.rs](logos/src/translate.rs), [core_ir/types.rs](logos/src/core_ir/types.rs), `logos iso --json`, `uk_austral_unf` / `uk_austral_defeq`), [examples/nix-pkg/](../australVM/examples/nix-pkg/README.md) (`14` pairs, `13` equivalent + `1` declared mismatch + mutation/linker controls + `avm-pkg` signed cells + `load --exec`), [deltanet_plugin.ml](../australVM/lib/deltanet_plugin.ml), [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion), [check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0), and [authorize_gate.mlw](../australVM/lib/why3_plugin/authorize_gate.mlw) + [unfer_ocaml.drv](../australVM/lib/why3_plugin/unfer_ocaml.drv). `UL7b.1`+`.1b` are landed in `unfer`: `logos/src/ocaml_front.rs` (`ocaml2coreir`, closed fragment with `int list` and bounded `CoreIR::Fold`, refusals + `not_lowered` by name) and `logos iso-ocaml`, with `logos/testdata/ocaml_iso/` + mutation/swapped-arg/sort controls. `UL7b.2` lands [a1_no_wrap.mlw](../australVM/lib/why3_plugin/a1_no_wrap.mlw) + [check-why3-a1-range](../australVM/scripts/check-why3-a1-range) (`2^62` band, [npu_dma_gate.mlw](../australVM/lib/why3_plugin/npu_dma_gate.mlw) `Valid`). First `UL7b.4` anchor & N13.4 edge landed: `authorize` in `lib/authorize_gate.ml` compares equivalent with witness to [AuthorizeGate.aum](logos/testdata/ocaml_iso/AuthorizeGate.aum), [AuthorizeGateOr.aum](logos/testdata/ocaml_iso/AuthorizeGateOr.aum) exits `1`, its conditional `gate_verdict` compares through the new `Ite` agent (so the anchor's `not_lowered` list is empty), and `ul7b.ocaml_dn_translation` in [trusted_edges.json](../australVM/mm0/trusted_edges.json) is pinned to [authorize_gate.ocaml_iso.json](../australVM/mm0/fixtures/authorize_gate.ocaml_iso.json) and replayed by [check-ocaml-anchor](../australVM/scripts/check-ocaml-anchor) (`scripts/check-ultrafinitist-usmk` §7). Second and third anchors ride the same edge: [npu_dma_gate.ml](../australVM/lib/npu_dma_gate.ml) (the module constant inlined, the twice-projected `buf.offset`) and [crt_frame.ml](../australVM/lib/crt_frame.ml) — the UL3b `CrtFrame` contract of `SirkCrt.aui` as program guards, so the wraparound margin is the cross-multiplied `2·S·q + den < P·den` and the port is the first whose body is a product — and a fourth, [tent2m.ml](../australVM/lib/tent2m.ml) — the tent ladder's §8 Mehler-order bound, `(M-6)·M⁵ <= (M-1)⁶` with the ladder's `M >= 8` decided in the guard, thirteen copies of `m` through twelve nested duplicators — and a fifth, [gram_decide.ml](../australVM/lib/gram_decide.ml) — A3's `decideGram` on the `2×2` instance, the two principal minors with the second pivot `a·d − b²` cross-multiplied, its arms the LDLᵀ pivots' order and the `RankExceeded` bound a literal in each; porting it added `begin … end` to the OCaml-DN fragment as grouping, not as a sequence — each with its own fixture in [mm0/fixtures/](../australVM/mm0/fixtures/), its normal form pinned (`sym_expr_ml`/`sym_expr_austral`) and its mutant controls at exit `1`. | **`UL7b.2b` (Direct Why3 `Mltree → CoreIR/DeltaNet` extraction):** direct Why3 backend in `../why3` (`src/extract/deltanet.ml` + `extraction_drivers/deltanet.drv` / `unfer_deltanet.drv` via `WHY3_CLI` subprocess, using `src/extract/cakeml.ml` as template; optional `.cmxs` plugin on stock `why3`) emitting `CoreIR` JSON + typed `Signature` + `not_lowered` directly from ghost-erased `Mltree`, `logos iso-why3` CLI + differential oracle against `ocaml2coreir`, the finite-tag ADT `Match` agent (**landed**: `AgentKind::Match`, the `eval_ready_matches` pass, OCaml `type`/projection/`match` and Austral `match … | Tag n(x) -> … end`, pinned by `logos/testdata/ocaml_iso/tag_gate.ml` vs `TagGate.aum`) plus the two constructs that still lacked a spelling then — a module-level constant (`max_npu_sram`, inlined at link time) and a duplicated projection (`buf.offset` read twice) — now **landed** as `UL7b.1c`, so all six anchor fixtures report an empty `not_lowered`; what is still missing for this item is `ul7b.why3_deltanet_extraction` in `trusted_edges.json`, blocked on the `../why3` printer (no `../why3` tree and no Why3 OCaml library in this workspace, only the `why3` 1.8.2 binary). **`UL7b.3`:** the admission half **landed** as [scripts/check-synthesis-verify](scripts/check-synthesis-verify) over [logos/testdata/synthesis/](logos/testdata/synthesis/): a candidate is packaged only when `logos iso-ocaml` reports `equivalent`+`verified` with a complete bijection witness, the plan `avm-pkg build --plan --for` builds it under is keyed by the comparison's own Why3-side digest, and the built cell's `drv_hash` is the plan's resolved id. Execution covers Int64 arithmetic (`trappingAdd`/`trappingMultiply`), conditional (`__if_expr`) and **Float64** cells through the executor's stub table — the Float64 one imports `au_f64_multiply`, and its result is checked as IEEE bits (`0x400e000000000000` = `3.75`) as well as an integer word — with `21` stub cases measured (`17` in-range, `4` overflow traps). `--generate` mutates the admitted entry functions (measured `16` mutants: `6` semantics-preserving admitted, `10` semantic changes refused), and the refusals include a declared precedence mismatch and a Float64 `*` → `+` candidate as well as mutations (exit `1` before anything compiles; an out-of-fragment subject is exit `2`, reported as unmeasured). **`UL7b.4`:** direct Why3→DeltaNet + MM0 replay for `authorize_gate`, `npu_dma_gate`, `Tent2M`/`CrtFrame`/`decideGram`, and PCNL witness checks. |
| **`UL8`** | **Partial (`unfer` CI gate landed)** | `scripts/check-ultrafinitist-usmk` CI job in `unfer` runs MM0 + Rust + Why3 + `hwprofile` + `buildgate` + `lrat`/`bvcert`. | Unified 3-workspace CI matrix covering positive `Tent2M` + `CrtFrame` SIRK / PCNL / `UL7b` Why3→DeltaNet↔AustralVM equivalence (direct `unfer_deltanet.drv` + Phase 1 OCaml baseline) + `avm-pkg load --exec` / multi-chip builds and all **N1–N13** negative controls. |

### 4.2 Detailed Remaining Work Packets (`UL0–UL8`)

- **`UL0` (Done in `unfer`):** [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0) defines `Q`,
  `B` (`|v| < 2^62`), and `E` (`enc l h`) with zero Peano induction, `sorry`, `native_decide`, or
  Cauchy reals; gated by `scripts/check-ultrafinitist-usmk`. Remaining: sync/mirror reference into
  `../australVM/mm0/` if independent builds need it.
- **`UL1` (Done 2026-12-10):** [UltrafinitistGate.ml](../australVM/lib/liquid/UltrafinitistGate.ml)
  runs beside `TotalityCheck` in the liquid pass. A module that declares
  `pragma Liquid_Profile(Ultrafinitist)` is refused `E6040` for **UF1**, an unbounded carrier — the
  TRL `List[T]` sort or any declared type that reaches itself through its own slots, which is what
  a list-shaped fold is made of here, read structurally so a recursive `Chain` is caught too — and
  for **UF2**, an unrestricted `Int * Int`, where one literal factor is a bounded scaling and is
  admitted. Fixed extents (`Span[T, N]`, a record of spans) pass. The declaration is read from the
  module's pragmas (`Compiler_plugin.set_module_pragmas`), `E6001` still refuses a profile name the
  vocabulary does not know, and the profile composes with a lane instead of replacing it. Loops stay
  out of scope: iteration is budgeted by the P1 rows, not refused here. Acceptance:
  `test/ultrafinitist_gate/` (6 cases, through the real compiler).
- **`UL2` (Done 2026-12-10):** the general `TRL-U` obligations now exist on both sides.
  [GramDecide.ml](../australVM/lib/liquid/GramDecide.ml) is the OCaml `decideGram`: exact `ℚ`
  over `Z`, LDLᵀ, the Rust check order (empty / non-square / non-symmetric / `NotPsd i` /
  `RankExceeded`), the Rust refusal texts, and the A1 carrier enforced on every entry and
  pivot so a matrix the Rust `Rat` would refuse is refused here rather than decided at another
  scale. [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml) states the four
  sorts (`trl_u_rat`, `trl_u_enclosure`, `trl_u_prob_vec`, `trl_u_gram`) with the theory
  `whyml::trl_u_emit` fixes (`carrier_ok`, `enclosure_ok`, the four interval lemmas), and a
  `Gram` obligation is **decided** before it is stated — the constructor calls `GramDecide`, so a
  non-PSD matrix never reaches a goal. [trl_u_goals.rs](prob_kernel/examples/trl_u_goals.rs)
  emits the Rust leg's goal set, pinned as
  [trl-u-goals.txt](../australVM/lib/liquid/golden/trl-u-goals.txt) by
  [regen-goal-golden](../australVM/scripts/regen-goal-golden) (`trl_u`), and
  [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml) compares the two legs goal for goal.
  Two planned mechanisms were not followed, for reasons recorded in
  `../australVM/docs/LIQUID.md` §8.5: extraction through `unfer_ocaml.drv` (its `int` is native
  OCaml `int`, so the decider's three-carrier products wrap where the Rust leg's `checked_*`
  refuses — a wrong decision, not an error), and a `Compiler_plugin` hook (`austral_core`
  cannot depend on `austral_liquid` or Zarith, so the hook would have erased the rational
  type at the seam).
- **`UL3` (`2M` `±1`-Commutator Migration & `.aui` SIRK Contracts):**
  1. **Remove non-`±1` ladders (done 2026-12-08):** `LadderKind` in
     [usmk.rs](prob_kernel/src/usmk.rs) is the single `Tent2M` variant, `LadderKind::admit`
     refuses every retired name (N11), and [usmk_validation.rs](prob_kernel/tests/usmk_validation.rs)
     asserts the refusal and the decode failure.
  2. **Align Rust parity with `ChapterUltrafinitistSirk` §8 (done 2026-12-08):**
     `tent_comm_op_bound_one`, `tent_shift_invert_mirror_bound_holds` (`1 / (M + γ)`),
     `tent_shifted_prop_inverse_holds`, `tent_order_mehler_feasible`, `tent_u4_stopping_holds`
     (via `u_sirk_budget`), and `tent_c6_bound_holds` re-check the §8 statements in exact `ℚ`
     on a concrete input, with `ConditionalGap::certify` and the mirror `a†a` refusal intact.
  3. **Emit the same five bounds in the Why3 leg (done 2026-12-08):** `usmk` exposes each bound as
     an exact rational pair (`tent_comm_bound_pair`, `tent_mirror_contract_pair`,
     `tent_mehler_pair`, `tent_u4_stopping_pair`, `tent_c6_pair`) that its own checker compares, so
     the Rust verdict and the goal cannot read different figures. `whyml::TrlUDeclaration::{tent_comm_bound,
     tent_mirror_contract, tent_mehler_order, tent_u4_stopping, tent_c6_telescoping}` state those
     pairs as `TrlUKind::TentBound` goals, cross-multiplied to integers with both denominators'
     positivity, and `why3 prove -P alt-ergo` discharges all six (the commutator bound is an
     equality, so it is two goals).
  4. **Wrap `fock_sirk`, `ode_sirk`, and `sirk_core_model` & OCaml `Tent2M` golden parity (done 2026-12-08):**
     [041-tent2m-aui](../australVM/test-programs/suites/041-tent2m-aui/README.md) declares the three
     interfaces with an `Enclosure` (a `[lo, hi]` record whose constructor requires `lo <= hi`) and
     no function returning a bare `Float64`; the §8 hypotheses ride on the interfaces
     (`tentDimension` carries `result == 2 * m`, `krylovOrder` carries `result <= m`), and
     `002-bare-f64-refused` pins the declaration error a bare result produces. `test-programs/runner.py`
     wires the suite into the default run. Simultaneously, [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml)
     (`tent_goals`), [tent2m_goals.rs](prob_kernel/examples/tent2m_goals.rs),
     [regen-goal-golden](../australVM/scripts/regen-goal-golden), and [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml)
     close OCaml-vs-Rust golden parity for the §8 `TentBound` goals under Why3.
- **`UL3b` (Landed 2026-12-09 — CRT Finite-Precision Bridge Parity & `CrtFrame` Sizing):**
  1. **Rust CRT witness checkers (`prob_kernel/src/usmk.rs`, `usmk_validation.rs`):** Added
     `CrtFrame` (coprime moduli slice `m_i >= 2`, dynamic range `P`, scale `S > 0`), centered
     modular encode/decode over mixed-radix/Garner reconstruction within `2 * S * |x| + 1 < P`, exact
     rational round-trip checker `q.den | S && 2 * S * |q| + 1 < P` (`crt_round_exact_of_dvd`),
     matrix quantization overhead check `m <= F₀ * S` (`crt_rounding_term_le`), dyadic schedule check
     `m_q <= S_q / 4^q`, and the concrete `M = 2`, `[3, 5, 7]`, `P = 105`, `S = 4`, entry `7/4`
     parity test matching `crt_tent_m2_entry00_exact`.
  2. **Why3 `TrlUKind::CrtBound` & OCaml parity:** Emitted cross-multiplied integer goals (zero real
     axioms) for wraparound clearance `2 * S * |x| + 1 < P`, denominator divisibility `q.den | S`,
     matrix budget `m <= F₀ * S`, and two-sided bridge gap `crt_u4_transfer_from_uSirk`, mirrored in
     `LiquidConstraints.ml` + [LiquidVCTest.ml](../australVM/test/LiquidVCTest.ml).
  3. **`.aui` wrappers & hardware byte pricing:** Exposed `CrtFrame` / `ExactCrtRat` in `.aui`
     interfaces and add `(2 * M) * k * sizeof(word)` RNS tile admission + oversize refusal controls
     in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs), plus **N12**
     negative tests.
- **`UL4` (Done 2026-12-10: the four prohibitions, the six remaining modules and the R15 coupling):** the `.aui` surface
  lives in [043-pcnl-aui](../australVM/test-programs/suites/043-pcnl-aui/README.md), and its
  acceptance is stated the way the packet states it — as *compile failures*, not as runtime checks.
  `PcnlSupport` states N6's two requirements (`testSplit == 0`, `adaptationFrozen == true`) and has
  no field for a test-split count at all, so the wide pool (what `usmk::TransferPool` is before
  `admit`) is not the return type; `PcnlSimplex` states the `ProbVec[K]` sort (`den > 0`, entries
  nonnegative, `numeratorSum == den`) plus `2·tv² <= kl`; `PcnlSwa` makes `BasinId` and `Window`
  different types, so the swapped-argument average is a type error instead of an unaligned mean;
  `PcnlDistill` separates `SpreadCert` from `MeanTarget`, so a mean-only target is not a
  certificate. Fixtures 002–005 are each of those refusals with the compiler's captured diagnostic.
  The coupled leg is [r15_trl_u_parity.rs](prob_kernel/tests/r15_trl_u_parity.rs): pcnl's own
  `ensemble_diag::tv_distance` on the S2 pair must equal the `Rat(1/4)` the `TRL-U` goal names, the
  emitted goal set is checked goal by goal, and alt-ergo must discharge the module; it runs inside
  `scripts/check-ultrafinitist-usmk`. Fixture 006 closes the rest of the module surface as
  interface/body pairs: `PcnlSatisficing` (`τ > 0`, `κ > 0`, `0 ≤ α < κ`, `δ > 0`, the plateau
  identity `Φ = α·L` and the gradient factor's floor), `PcnlEnsembleDiag` (in-region fraction,
  `2·tv ≤ 1`, Jensen–Shannon nonnegativity, `ECE ≤ MCE`), `PcnlRlTrack` (corpus sizes, `β ≥ 0`,
  loss nonnegativity, `horizon ≥ 1` and `γ ∈ [0, 1]`), `PcnlCertificate` (`a ∈ (0, 1]`, `Ψ ≤ b`,
  `Z_lo > 0`, `ω·Z_lo`, and only-the-proposal-changes leaves the target hash alone),
  `PcnlManifest` (the FNV-1a offset basis `0xcbf29ce484222325` and the flat key order) and
  `PcnlContinual` (particles, the std floor, `1 ≤ rank ≤ dim`, nonnegative sequential weight).
  The suite's six gate rows pin one contract string per module, so a stub that still compiles is
  not mistaken for the module's claim.
- **`UL4b` (Implemented):** `tent_2m_tile` and
  `tent_2m_tile_beyond_smem_fails` are landed in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs),
  and the pass's three ceilings are wired into `UL5` P6 via
  `HardwareBoundsGate.refinement_rows_json` (arena, `StepMax`, `StackMax`) and
  [scripts/refinement-ledger-rows](../australVM/scripts/refinement-ledger-rows). The last
  allocation limit is closed: `Memory.allocateBuffer` is recognized as a register tile through the
  callee's shape (`RegTile.allocators_of_decls`), the emitted CPS carries no allocator call, and the
  JIT executes it to the same value as the in-function anchor.
- **`UL5` (Front-End MM0 Refinement):** [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0)
  carries one arithmetic core per clause (P1–P6, 18 theorems, 0 `sorry`), and P1–P6 rows are now
  emitted into [mm0/rows](../australVM/mm0/rows/README.md) (`mm0-rs`/`mm0-c`-checked) behind
  [mm0/trusted_edges.json](../australVM/mm0/trusted_edges.json) + [check-trusted-edges](../australVM/scripts/check-trusted-edges).
  P1's denominator is anchored where the rows are not: `HardwareBoundsGate.refinement_rows_json`
  reports the monomorphic tree's loop count (`mono_loops`, travelling as `coverage.loops.mono`),
  and `RefinementRows.merge` plus `scripts/refinement-ledger-rows` refuse a CPS walk whose
  `visited` disagrees — a lowering that never emitted a loop can no longer produce a row set that
  agrees with its own denominator. A runtime-bound loop now states a *symbolic* count
  (`iterations = n + k`, `measure = n + k + 1`, one symbol, checked by the script; `Symbolic.mm0`
  is the instance) instead of staying `uncountable`, and P2's source-to-CPS link is closed in the
  row: `Compiler_cps` records the source variable each release edge frees (through the
  monomorphizer's copies), `LinearityCheck`/`LinearityLedger` count that variable's uses for every
  type (the released value is usually a Free union the linear timeline does not cover), and the
  script requires `edges == uses`, refuses an unpaired edge, and `coverage.releases.sources` makes
  the pairing compulsory. What a symbolic row cannot do is compare its measure with a constant, so
  it carries no `step_max` and does not claim the step bound. P6's other two self-bounds are rows:
  the walk's `steps` against the declared `StepMax` and its `depth` against the declared
  `StackMax`, each refused when the host declared no ceiling. P2/P4 have no pre-lowering anchor
  (their subjects are `Discard`s and functions the lowering creates), which the docs state rather
  than imply.
- **`UL6` (Implemented — layout half and per-buffer transfer certificate landed):** The
  `SourceSafe ∧ Refines ⇒ TargetSafe` transfer certificates exist for the two residual lowerings
  (`mm0/proof_chain/transfer.mm0`, with `clif.mm0`, `isa.mm0`, `mlir_pass.mm0` and
  `layout_certificate.mm0` as the models they name, and the bound laws in `trusted_edges.json`);
  the laws are read from each edge and buffer's placement plan (`plan_places_cpu b`/`plan_places_gpu b`
  on the lowering's image plus `ule (plan_ceiling_cpu b) u100`/`ule (plan_ceiling_gpu b) u100`,
  composed by PC02's `ule_trans`), and the statement is made about a state's live cells (`Mem` +
  `plan_live_cpu m b i`/`plan_live_gpu m b i` + per-cell `refines_*_cell`/`frames_*_cell`). The
  state theorems are stated for the plan's live-cell domain (`live_cpu_cell`/`live_gpu_cell`), so a
  cell outside the domain is not claimed; the per-edge ceilings and live-cell domains are vocabulary
  here, and the producer (`HardwareBoundsGate`'s rows) supplies the figures. The producer fills each
  buffer's ceiling from its P3 `off + size <= extent` rows:
  `HardwareBoundsGate.refinement_rows_json` emits per-buffer `ceilings` rows and
  `scripts/refinement-ledger-rows` refuses a ceiling that disagrees with its span, names no buffer,
  or omits a buffer the spans placed.
- **`UL7` (Why3 self-extension round trip — landed 2026-12-18):** the four WhyML-extracted gates
  the compiler links — `Authorize_gate` (`lib/why3_plugin/authorize_gate.mlw`), `Npu_dma_gate`
  (`npu_dma_gate.mlw`), `Cps_gate` (`cps_gate.mlw`) and `LiquidMeasure`
  (`lib/liquid/subset/liquid_measure.mlw`) — are closed through one gate,
  [check-ul7-roundtrip](../australVM/scripts/check-ul7-roundtrip). It requires `why3 prove -P
  alt-ergo` to return every goal `Valid` (5/2/3/1 goals pinned; `Unknown`, `Timeout`, `NoEngine`, a
  short goal count and an empty run are refused, and no `axiom`/`parameter`/`admit`/`sorry`/
  `native_decide` may appear in the source); `why3 extract -D unfer_ocaml.drv` byte-identical to
  the linked `.ml`; the driver maps Why3 `int` to native OCaml `int` (no Zarith) and the linking
  dune `(modules …)` lists name no Why3 library (N8: the LGPL toolchain is a subprocess); and the
  UL5 P6 self-bound row `mm0/rows/Tiles.{mm0,mm1}` re-checked by `mm0-rs` + `mm0-c` with
  `CompilerArena`/`StepMax`/`StackMax` holding (`bytes <= cap`, `steps <= step_max`,
  `depth <= stack_max`, and a tampered proof refused), with each of the four modules linked. The
  optional nanoda pure-`rfl` leg re-checks `confluence.ndjson` through
  `prob_kernel/examples/verify_export` when that example is built (a missing binary is a note,
  never a pass). Wired into `../australVM/scripts/verify-invariants` (UL7 section) and
  `scripts/check-ultrafinitist-usmk` §7. Still open: a per-plugin runtime figure row is not
  claimed (the compiler walk's P6 row is the UL5 self-bound), and the direct `unfer_deltanet.drv`
  extraction stays `UL7b.2b` (blocked on the `../why3` source tree).
- **`UL7b` (Direct Why3 → DeltaNet Code Generation & LLM-AustralVM Equivalence & Property Transfer):**
  1. **`UL7b.1` (landed 2026-12-12 — Phase 1 baseline `ocaml2coreir` & `logos iso-ocaml`):**
     [logos/src/ocaml_front.rs](logos/src/ocaml_front.rs) lowers the closed `OCaml-DN` fragment to
     `CoreIR` alongside [logos/src/translate.rs](logos/src/translate.rs) and refuses everything
     outside it by name (unbounded recursion, `fun`/`function`, list/option/ref carriers other than
     `int list`, `/`, float arithmetic, a binder nothing reads) at exit `2`;
     `logos iso-ocaml <a.ml> <b.aum> [--entry f] [--json]`
     and `--manifest pairs.json` compare with the checked witness and distinguish *different* (exit
     `1`) from *could not compare* (exit `2`), as the `dnx-verify` workflow does. `UL7b.1b` (landed
     2026-12-12) extends the fragment by two constructs rather than relaxing a refusal: the `int`
     list carrier (`[]`, `[a; b]`, `h :: t`, `int list` → `Con(NIL_TAG)`/`Con(CONS_TAG)`, the tags
     the Austral `Tag` spine uses) and **bounded folds** — a `let rec` is accepted only as
     `match l with [] -> seed | h :: t -> step` with one self-call on the tail, lowered to
     `CoreIR::Fold(λh.λacc.step, seed, l)`, the reducer's own right fold; a permuted call, a second
     call, a non-list scrutinee or a third arm is refused with the reason. A definition the fragment
     cannot lower is reported under `not_lowered` and any call to it is refused by name, so nothing
     is dropped silently. `UL7b.1c` (landed 2026-12-12) adds the two constructs `npu_dma_gate.ml`
     needs, again without relaxing a refusal: a **module-level constant** (`let max : int = 262144`)
     is a nullary definition whose reads are inlined at link time, and a **repeated read** of a
     binder is materialised as the same `CoreIR::Clone`/`Dup` agent the Austral side spells
     `clone …;` — placed as deep as the uses allow, i.e. inside a following `Lam`/`Let` chain, which
     is where the Austral statement sits, so a duplicated value still compares net-for-net. The
     anchor is [npu_dma_gate.ml](logos/testdata/ocaml_iso/npu_dma_gate.ml) against
     [NpuDmaGate.aum](logos/testdata/ocaml_iso/NpuDmaGate.aum) (`dma_ok` projects a record field twice;
     `dma_verdict` branches on two reads of a parameter), both equivalent with identical UNF hashes,
     with [NpuDmaGateMutant.aum](logos/testdata/ocaml_iso/NpuDmaGateMutant.aum) as the declared mismatch
     (a swapped projected field, a constant off by one) at exit `1`.
  2. **`UL7b.2` (A1 no-wrap `.mlw` contract alignment — landed 2026-12-12):** [a1_no_wrap.mlw](../australVM/lib/why3_plugin/a1_no_wrap.mlw)
     is the template (`a1_bound = 2^62`, `in_band`, and the two lemmas that survive: negation
     preserves the band, one addition of two in-band values stays inside a signed 64-bit word), and
     [check-why3-a1-range](../australVM/scripts/check-why3-a1-range) refuses a `lib/why3_plugin/*.mlw`
     that does integer arithmetic without the band, declares a bound other than 2^62, guards no
     operand of an arithmetic operator, or returns `int` without `ensures { in_band result }`,
     re-proving each spec with `why3 prove -P alt-ergo` and self-testing its own refusals. The
     measured case is [npu_dma_gate.mlw](../australVM/lib/why3_plugin/npu_dma_gate.mlw), whose
     `offset + bytes` was silent about the 63-bit wrap `lib/npu_dma_gate.ml` had to work around.
  3. **`UL7b.2b` (proposed — Direct Why3 `Mltree → DeltaNet (CoreIR)` code generator in `../why3` & conditional/ADT reducer agent):**
     Improve Why3's code generator directly to emit DeltaNets rather than translating extracted OCaml:
     - Implement `src/extract/deltanet.ml` and `extraction_drivers/deltanet.drv` / `unfer_deltanet.drv`
       directly inside `../why3` (using `src/extract/cakeml.ml`'s ~515-line `Pdriver.register_printer`
       layout as template over `Mltree.decl` from `src/extract/compile.ml` + `src/extract/pdriver.mli`,
       invoked via `WHY3_CLI` subprocess for LGPL isolation per **N8**; optionally also buildable as
       a standalone `.cmxs` plugin loaded with `--extra-config` on stock `why3`) to print Why3's
       post-verification, ghost-erased, typed `Mltree` straight to `logos/src/core_ir/types.rs` serde
       `CoreIR` JSON + typed `Signature` + `not_lowered` manifest. Because Why3's VCgen, Alt-Ergo
       proof obligations, ghost erasure, and region/effect analysis precede `Pdriver` printing, every
       property proved in WhyML carries identically onto the emitted DeltaNet without an OCaml parser
       or 63-bit OCaml `int` intermediary.
     - Refuse impure, exceptional, partial, or unbounded `Mltree` forms (`Eassign`, `Eraise`, `Eexn`,
       `Ewhile`, `Efor`, `Eblock`, `Eabsurd`, `Dexn`, `Dval`, `Lany`, non-fold `Lrec`, mutable
       `Drecord`, non-empty `exn_branch` / `e_effect`, `Obj`) loudly in `not_lowered` and exit `2`
       when targeted or called.
     - Add `logos iso-why3` (or `logos iso-coreir`) comparing emitted `CoreIR` JSON against
       `austral2coreir`, and verify differential agreement against the landed `UL7b.1b`
       `unfer_ocaml.drv → ocaml2coreir` baseline on `authorize_gate` (`authorize`).
     - Extend `logos/src/deltanet` (`compiler.rs`/`reducer.rs`/`unf.rs`) with a conditional (`If` /
       `Bool` `Match`) and finite-tag ADT agent (replayed via
       [check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0) and
       [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion)) so
       `gate_verdict` (already out of `not_lowered` through the `Ite` agent), `npu_dma_gate`,
       `Tent2M`/`CrtFrame`/`decideGram`, and PCNL witness kernels move out of `not_lowered`.
     - Record `ul7b.why3_deltanet_extraction` in [trusted_edges.json](../australVM/mm0/trusted_edges.json)
       alongside `ul7b.ocaml_dn_translation` with a pinned fixture and negative controls.
  4. **`UL7b.3` (Untrusted synthesis-verify loop & signed `avm-pkg` build — admission half landed 2026-12-13):**
     [scripts/check-synthesis-verify](scripts/check-synthesis-verify) is the gate, and
     [logos/testdata/synthesis/](logos/testdata/synthesis/) is its subject set: eleven candidate pairs
     (`6` admitted, `5` refused, one of them Float64 in each direction), each one `.ml` (the
     Why3-side subject) against a `.aum` port that nothing generated from it, so
     the comparison is a real check of the translation rather than a re-print. The generator is
     **absent by design** — candidates are files on disk, and no LLM provider is wired in this
     workspace; what is measured is the boundary between an untrusted file and a package.
     - **Admission** is `logos iso-ocaml` reporting `equivalent: true`, `verified: true` and an empty
       `not_lowered` list, *plus* a check the CLI's boolean does not make: the witness must be a
       bijection over the wires that covers every port (each parameter and the result). The script's
       self-test pins that check on nine synthetic reports — a dropped pair, a duplicated right
       index, `witness: null`, `verified: false`, a `not_lowered` helper, equal nets with different
       digests and an unknown port vocabulary are refused (seven), while a non-identity but
       bijective witness is admitted, because a translation need not be the identity.
     - **Packaging**: an admitted candidate is built through `avm-pkg build --plan --for`, whose
       plan records `sources = [unf_hash_ml]` — the Why3-side net digest `logos` printed. In the
       Phase 1 baseline that is the digest of the `why3 extract` OCaml net, not of a direct-Why3
       net (`UL7b.2b` is what would move it); the loop recomputes it rather than trusting the plan.
       The built cell's `drv_hash` must equal the id `avm-pkg drv-hash` resolves from that plan, the
       cell must hydrate out of the store byte-identically, and `load --exec` must return the
       manifest's word — measured `x0=1`/`x0=0` for `eq_gate`/`lt_gate`, so a loop that always reads
       one value fails.
     - **Runtime helpers, so the loop runs real computation.** A cell built from Austral source
       imports `Austral.Pervasive::trappingAdd/Subtract/Multiply` for arithmetic and `__if_expr` for
       an if-expression (three arguments — the CPS lowering has already computed both arms).
       [examples/nix-pkg/exec-image-aarch64.rs](../australVM/examples/nix-pkg/exec-image-aarch64.rs)
       now maps one hand-encoded stub page at `0x2000_0000` and prints it with `--stubs`, so the
       loop passes exactly those addresses to `avm-pkg load --resolve` and checks the loader's own
       `calls` list against that table — the offsets exist in one place, not two. Measured:
       `arith_gate` (`(x + 3) * y`, `gate(4, 5)`) executes to `35` and `cond_gate`/
       `cond_gate_false` to `1`/`0`. Which stub is actually *entered* was probed rather than
       assumed: replacing `__if_expr`'s body with `mov w0, #42` turns the conditional cell's `1`
       into `42`, so that helper is on the executed path in both directions, while the same probe on
       the arithmetic stubs changes nothing — in range the lowered guard computes inline, and an
       intentionally overflowing cell still wrapped to `-2^63` with the stub bodies mutated. The
       arithmetic helpers are therefore a **link-time** requirement for these cells (without the
       table the loader refuses them), not an observed runtime call. Because a zero-argument cell
       cannot reach them, the executor carries `--selftest SYMBOL A B [C]`, which calls a stub
       directly, and the loop uses it: measured `21` cases — `17` in-range results and `4` overflows
       that die of **`SIGTRAP`** (`brk #1`) instead of wrapping: `INT64_MAX + 1`, `INT64_MIN - 1`,
       `2^62 · 4`, and `INT64_MIN · -1` (the case a divide-back check misses, which is why the
       multiply stub compares `smulh`'s high half against the sign of the low half).
     - **Float64, end to end.** The page carries the bridge's *remote* names —
       `au_f64_add/subtract/multiply/divide` and `au_f64_lt/le/gt/ge/eq/ne` — because that is what a
       built cell imports: `au_fadd` is the JIT-side spelling and a table naming only it left the
       first packaged Float64 cell unlinked (`unresolved symbol "au_f64_multiply"`). The four
       arithmetic stubs are measured on their bit patterns (`1.5 + 2.25`, `5.0 - 1.25`, `1.5 × 2.5`
       → `3.75`; `7.5 / 2.5` → `3.0`), and the six comparisons on the `0`/`1` word: `1.5 < 2.5`,
       `2.5 <= 2.5`, `1.5 > 2.5` = `0`, `2.5 >= 2.5`, `0.0 = -0.0` = `1`, `0.0 <> -0.0` = `0`, plus a
       NaN pair that is neither `<` nor `>` (the ordered `mi`/`ls`/`gt`/`ge` conditions, which is why
       each of them is false when the pair is unordered). The fragment change that lets a Float64
       candidate reach the gate is in `ocaml_front.rs`: `+ - * /` and the six comparisons are typed
       by their operands (so `x *. y` and the candidate's `x * y` are both `MulF64`), `/` is admitted
       for Float64 only (there is still no `Div64`), and `Int64`/`Float64` mixing is refused rather
       than coerced. The Austral half had the same gap in a quieter place — `resolve_op` typed by
       *literals* only, so `x * y` on two Float64 parameters was `Mul64` — and now records the
       declared `Float64` binders as well, which is what makes the pair agree. Measured: candidate
       `f64_gate` (`gate x y = x *. y`, `main` returning `gate(1.5, 2.5)`) is admitted, packaged, and
       executes with `au_f64_multiply` resolved from the table; the loader's report is a Float64
       word, checked as bits (`x0 = 4615626668101337088`, `f64_bits = 0x400e000000000000` = `3.75`)
       and not only as an integer. The refusal candidate `f64_gate_mutant` (`x * y` → `x + y`) exits
       `1`, which is the evidence the comparison looks at the float operation.
       `bti-exec-selfcheck.sh` still holds (`4` cases) with the stub page installed.
       [examples/nix-pkg/exec-image.rs](../australVM/examples/nix-pkg/exec-image.rs) (x86_64) now maps
       the same table — same names, same bodies, `jo` → `int3` instead of `bcs` → `brk #1` — and has
       the same `--stubs`/`--selftest` modes; its first five offsets are unchanged, so `run.sh`'s and
       `multi-cell.sh`'s existing `--resolve` lines keep pointing at the right code. That page is now
       **executed**, not merely assembled: with `qemu-x86_64` 11.0.3 (unpacked from the archive under
       `/tmp`, no system install) and a static musl build
       (`rustc --target x86_64-unknown-linux-musl -C linker=rust-lld -C link-self-contained=yes`,
       because the host has no x86_64 libc), all `21` `--selftest` cases pass on x86_64 as well —
       `17` in-range results and `4` `SIGTRAP` overflow traps — so the two hosts are now measured
       against the same table. Executing it was what found the one real defect: the six comparison
       bodies ran `ucomisd` on `xmm0`/`xmm1` without first loading them from the CPS argument registers,
       so `lt(1.5, 2.5)` returned `0` while `le`/`ge`/`eq`/`ne` matched their expected answers only
       because the registers happened to be zero; the bodies now begin `movq xmm0, rdi; movq xmm1, rsi`
       (as `exec-image-aarch64.rs` already did with `fmov d0, x0`) and all six disagree correctly.
       `scripts/check-synthesis-verify` runs that page through `qemu-x86_64` and prints it as
       unmeasured, not as a pass, when it cannot (it provisions the emulator itself: `AVM_SYNTH_QEMU`,
       then `PATH`, then an `apt-get download qemu-user` + `dpkg-deb -x` unpack into
       `target/synth-tools`, plus `rustup target add x86_64-unknown-linux-musl` for the static build —
       nothing is assumed to be installed, and nothing lives in `/tmp`).

       **A whole x86_64 cell now runs too, so the bridge gap is closed.** `cps2cell` already took a
       target triple; what was missing was Cranelift's x86 backend, which the bridge's dependency did
       not enable — the capture refused with `Support for this target is disabled`. Adding the feature
       in [../australVM/safestos/cranelift/Cargo.toml](../australVM/safestos/cranelift/Cargo.toml)
       (`cranelift-codegen = { features = ["arm64", "x86"] }`; 0.138 spells it `x86`, not `x64`)
       makes `cps2cell cell.cps cell.avce x86_64-unknown-linux-gnu` emit real x86_64 text here:
       `2 function(s), 1 import(s), 2 relocation(s), 56 bytes of text total, arch x86_64`. The loop
       then packs **every admitted cell** (not only the Float64 one) as an `.avce` under the derivation
       id the plan resolves, and loads each with `--exec` through a `#!/bin/sh` wrapper that `exec`s
       `qemu-x86_64 exec-image-x86_64`. Measured on all six: `eq_gate` `7552` B → `rax=1`, `lt_gate`
       `7548` B → `rax=0`, `arith_gate` `7746` B → `rax=35`, `cond_gate` `7602` B → `rax=1`,
       `cond_gate_false` `7602` B → `rax=0`, `f64_gate` `7614` B → `rax=4615626668101337088`
       (`f64_bits=0x400e000000000000`). So the cell text, its relocations and its stub link are
       exercised on x86_64, not just the hand-written page.

       `examples/nix-pkg/run.sh` and `multi-cell.sh` do the same outside the gate: each captures its
       cells with `cps2cell … x86_64-unknown-linux-gnu` and runs them under `qemu-x86_64` (from
       `AVM_QEMU`, `PATH`, or the gate's `target/synth-tools` copy), skipping with a printed note when
       no emulator or static executor can be had. Both scripts also pick the host executor by
       `uname -m` (they were pinned to `exec-image.rs`, which refuses to run off x86_64), and parse
       `x0=`/`rax=` and compare the packed Float64 bits instead of one host's `f64_bits=` spelling.
       `multi-cell.sh` measured `84` and `53` on the AArch64 host and `84` and `53` again on the x86_64
       cells under qemu — the provider link is the same question on both. `run.sh`'s x86_64 half is no
       longer hand-verified: `run.sh --x86-only` skips the two `dnx-verify` stages (the equivalence check
       and the pair digests, and prints that it has), builds each cell from the Austral source under a
       local plan whose `sources` are those files' own sha256, and runs the same `x86_64_half` function
       the full run uses — measured here as all `13` pairs captured, linked and executed under qemu
       (`arith` → `20`, `float` → `4615626668101337088`, `neg` → `-2`).
       `../australVM/scripts/check-nix-pkg-x86` is the check around that mode: it reads the pair list out
       of `run.sh`, requires an execution line for every pair, and exits `2` instead of `0` when the half
       could not run at all, so an unmeasured half is never a pass. (The full `run.sh`, which needs
       `dnx-verify` from `../dnx`, is still unmeasured in this workspace.) The half also no longer needs
       an emulator on an x86_64 host: it now builds the page there and runs it natively, which is what
       makes it measurable on a CI runner.

       Because a check that cannot fail proves nothing, the loop also carries a **negative control**:
       it writes a copy of `exec-image.rs` with the comparison body's `movq xmm0, rdi; movq xmm1, rsi`
       deleted and ten `nop`s appended past the `ret` (so the array keeps its declared length and the
       only change is the missing load), builds it for x86_64, and requires `au_f64_lt(1.5, 2.5)` to
       answer something *other* than `1` — measured `0`. Had the original bug been of a kind the
       selftest could not see, that control would fail and say so instead of the suite passing.

       A second negative control guards the bits check itself: the same `rax` with one mantissa bit
       flipped (`f64_bits=0x400e000000000001` where the manifest says `0x400e000000000000`) has to be
       refused *for the bits*, and the unflipped string has to pass — otherwise a check that rejected
       everything would satisfy the control. Both paths now go through one `verdict_of_exec`, so the
       host and cross-host executions cannot drift apart.

       **Both page directions are measured, and the summary is a function of what ran.** The stub-page
       selftest used to run the other architecture's page only on an AArch64 host; an x86_64 host printed
       a note, so the AArch64 page was executed on neither a developer machine nor CI. `stub_selftest_other`
       now rotates with `host_arch()` — the AArch64 page under `qemu-aarch64` from an x86_64 host, the
       x86_64 page under `qemu-x86_64` from an AArch64 one — provisioning the emulator itself
       (`AVM_SYNTH_QEMU`, `PATH`, then the `qemu-user` unpack) and the `aarch64-unknown-linux-musl` std
       with it; `AVM_SYNTH_PAGE_ARCH` forces a direction, so the branch a machine does not take by default
       is measurable on that machine. Measured that way here: `21` cases on the statically linked AArch64
       page under `qemu-aarch64` — `17` in-range results and `4` `SIGTRAP` traps, the same table the
       native page passes. The final line is now composed from the run's own counts and its controls'
       verdicts (`summary_line`), so a control that did not run is printed as `unmeasured controls: …`
       rather than folded into "controls hold" (the x86_64 CI runner reported the cross-host half "on both
       hosts" for exactly that reason); `summary_selftest` pins        five compositions, the gap cases included,
       in [logos/testdata/synthesis/summary_cases.json](logos/testdata/synthesis/summary_cases.json) and
       runs on every invocation (`--summary-selftest` runs only it, and needs no tools).
       The **whole-cell** capture rotates the same way (`other_toolchain`): an x86_64 host captures every
       admitted cell for AArch64 with `cps2cell … aarch64-unknown-linux-gnu` and executes those cells
       under `qemu-aarch64`, so the cell text, relocations and stub link are measured on both
       architectures from either host. Measured here by forcing the AArch64 direction: `6` aarch64
       cells executed (`eq_gate`, `lt_gate`, `arith_gate`, `cond_gate`, `cond_gate_false`, `f64_gate`),
       the same six the x86_64 direction passes, plus the `21`-case AArch64 page selftest. The x86_64
       stub-page control for the removed operand load stays on `exec-image.rs` and asks for
       `qemu-x86_64` itself, so it cannot be aimed at the other architecture by the rotation.
       The same audit applied to the other gates' closing lines: `check-sm-symbolic` used to state the
       five SM totals in its own echo, and now reads them back out of the `SM_COMPLETE` line of the
       output it has just compared byte for byte with the fixture (so the sentence cannot state a total
       the module did not print); `check-links-test` counted its cases instead of writing `5`, and
       `PINNED_CASES` fails the run when the number executed and the number documented diverge. Those
       two were the only closing lines in `unfer/scripts/check-*`/`verify-*` that asserted a figure the
       run did not compute (the rest either interpolate their counts or name what they skipped).
       **The same pass over `../australVM`'s `check-*`/`verify-*` (`37` scripts) found two, and one of
       them was a dead check.** `check-todo-ledger` closed with "every code marker is reviewed in
       `docs/TODO_LEDGER.md`", which the gate never measured: it checks that a row *names* the file, and
       the review is the human part, so the line now interpolates the marker and file counts and says
       what it checked. A control in a scratch tree showed the `[stale]` half was worse than an
       over-claim — the row pattern ended in a backslash-escaped trailing backtick, so it matched no row
       at all (measured against a three-row ledger) and a ledger entry whose file was deleted was
       reported by nothing; closing the pattern at the file cell's own backtick moves the count in both
       directions
       (`0` with the file present, `1` after deleting it), and this repo's copy of the script is the same
       file, so it carried the same bug and the same fix. `check-verification-profile` said the evidence
       gate "refuses every mutation" over a fixed list; it now counts and prints `accepted 2 profile(s)
       and refused all 10 mutation(s) it tried`. The remaining closing lines in that directory either
       interpolate their counts, name their skips, or are true in the branch that prints them
       (`check-gpu`'s required-mode line is licensed by `kind == "physical"` plus exit `0` from both the
       hardware corpus and the reduction lane); `check-lockfiles` prints no line at all, which is the
       other honest shape.
     - **Refusals**: the one-operator mutation (`=` → `<=`), the swapped-argument pair
       (`y < x`, which an `=`-shaped candidate could not detect) and the Float64 `*` → `+` candidate
       exit `1`, so nothing about them ever reaches the compiler; so does the **declared mismatch**
       `precedence` — `x + y * 2` on the
       Why3 side against `(x + y) * 2` on the candidate, the translation reading the infix left to
       right, which is the same structural disagreement
       [examples/nix-pkg/](../australVM/examples/nix-pkg/README.md)'s `precedence` row records. The
       subject using `ref`/`while` exits `2` (could not compare) and is reported as **unmeasured**,
       never as a verdict.
     - **Generator (`--generate`)**: single-edit mutants of the admitted candidates' *entry functions*
       (the text before `function main`, because a change to `main` alone is invisible to an
       entry-scoped comparison and would say nothing), labelled by intent. Measured here: `16`
       candidates — `6` semantics-preserving (redundant parentheses) all admitted *with the same
       normal form*, and `10` semantic changes (`=`→`<`, `=`→`<=`, swapped arguments, a changed
       constant, `*`→`+`, an extra Float64 factor) all refused at exit `1`. A vacuous set (no
       equivalent or no divergent mutant) is a failure, so the rate cannot pass by generating
       nothing.
     - **Controls**: editing the admitted candidate after admission moves its digest and
       re-admission refuses (exit `1`); replacing the plan's pinned digest changes the derivation id,
       so the `drv_hash` equality is load-bearing rather than decorative.
       `TotalityCheck`/`UltrafinitistGate`/`HardwareBoundsGate` run inside the compiler invocation
       the build performs (`--pkg-totality`, recorded `totality: proven`), but they are a second net
       rather than the one that removes untrusted code: the fragment has no `var`, `while` or
       recursion, so a candidate using one is refused **before** the compiler — measured, `var` in
       `main` is exit `2` — and an admitted module is already one the totality pass cannot reject.
     - **Not landed**: a Why3-direct admission path (`logos iso-why3`) is still blocked on the same
       `../why3` printer as `UL7b.2b`, and the generator is deterministic rather than an LLM: an
       untrusted generator's own value is that its candidates are *not* labelled, which no local
       process can honestly simulate, so the loop's boundary is measured while the generator's
       quality is not.
  5. **`UL7b.4` (Why3-proved anchor ports & MM0 replay — `authorize_gate` Phase 1 baseline landed 2026-12-12):**
     The first anchor is measured on the Phase 1 OCaml baseline: the in-tree pinned extraction
     [lib/authorize_gate.ml](../australVM/lib/authorize_gate.ml) against
     [AuthorizeGate.aum](logos/testdata/ocaml_iso/AuthorizeGate.aum) is `equivalent` with a
     checked witness over `([Int64], [Int64]) -> Bool`, its declared mismatch
     ([AuthorizeGateOr.aum](logos/testdata/ocaml_iso/AuthorizeGateOr.aum), the step's `and` →
     `or`) exits `1`. The extraction's `if` function (`gate_verdict`) is **not** reported
     `not_lowered` any more: the reducer carries an `Ite` agent (result on the principal port,
     `(condition, then, else)` on aux 1–3, the taken arm wired to the principal's consumer and the
     other to an `Era`), so it compares as the second pinned entry
     (`([Int64], [Int64]) -> Int64`) and the anchor's `not_lowered` list is empty.
     `ul7b.ocaml_dn_translation` in [trusted_edges.json](../australVM/mm0/trusted_edges.json) is
     pinned to [authorize_gate.ocaml_iso.json](../australVM/mm0/fixtures/authorize_gate.ocaml_iso.json)
     and replayed by [check-ocaml-anchor](../australVM/scripts/check-ocaml-anchor) (both entries
     compared field by field, four difference controls — including the branches swapped — and the
     out-of-fragment refusal checked on a module that still has one). `npu_dma_gate.ml` is the
     second anchor on the Phase 1 OCaml baseline (`UL7b.1c` above) and is wired into the same
     replay: [npu_dma_gate.ocaml_iso.json](../australVM/mm0/fixtures/npu_dma_gate.ocaml_iso.json)
     pins both entries field by field and by normal form, so the inlined `262144` and the
     duplicator placed for the second `buf.offset` read are `verified` in the fixture rather than
     only hashed, and its four controls (the mutant module on both entries, the SRAM constant
     mutated, the second read replaced) are each exit 1. The third and fourth anchors are the
     UL3b `CrtFrame` contract ([crt_frame.mlw](../australVM/lib/why3_plugin/crt_frame.mlw), whose
     guards decide the `.aui` signs and so carry three duplicators) and the tent ladder's §8
     Mehler-order bound ([tent2m.mlw](../australVM/lib/why3_plugin/tent2m.mlw), cross-multiplied
     `(M-6)·M⁵ <= (M-1)⁶` with the ladder's `M >= 8` in the guard and thirteen copies through
     twelve nested duplicators), each pinned in [mm0/fixtures/](../australVM/mm0/fixtures/) with
     its mutant at exit 1; that fourth port also corrected
     [unfer_ocaml.drv](../australVM/lib/why3_plugin/unfer_ocaml.drv)'s arithmetic precedences,
     which had been written inverted (it printed `(m - 6) * m` as `m - 6 * m`).
     The fifth anchor is A3's `decideGram` ([gram_decide.mlw](../australVM/lib/why3_plugin/gram_decide.mlw)):
     `[[a, b], [b, d]]` decided by the two principal minors in the integer form of the
     carrier, `a·d − b²` cross-multiplied so nothing divides, LDLᵀ's pivot order as the
     branch order and `RankExceeded` a literal in each arm, with eighteen duplicator
     copies; it also added `begin … end` to the OCaml-DN fragment (Why3's extraction groups
     the second `else` in it), as grouping only — a `;` inside is still refused.
     The sixth anchor is the PCNL witness checker
     ([pcnl_witness.mlw](../australVM/lib/why3_plugin/pcnl_witness.mlw)): `usmk`'s probability
     layer — `ProbVec::new`'s simplex test and `ProbVec::pinsker_holds`'s `2·TV² ≤ KL`
     decision — on the two-point instance `p = (a/d, (d−a)/d)`, where `TV²` is a square, so
     no absolute value is spelled and the bound is the cross-multiplied
     `kl_den·2·(a−a')² ≤ d²·kl_num` (five products, nothing dividing). The KL enclosure's
     lower endpoint crosses as a rational witness argument (`kl_num/kl_den`), because the
     fragment has no logarithm; the two entries
     (`simplex_ok`, `pinsker_gate`) carry four and seventeen read copies, and the mutant
     drops a boundary point of the simplex (`a < d` for `a <= d`) and weakens the Pinsker
     factor `2` to `1`.
     The MM0 half is **landed and gated**: `scripts/check-ultrafinitist-usmk` §7 now
     runs both replays, so the emitted nets are re-checked by `mm0-rs` + `mm0-c` against
     the U-SMK Peano theory rather than by a recorded verdict —
     [check-deltanet-conversion](../australVM/scripts/check-deltanet-conversion) decides
     `n <= 1024 && n + (2 + 3) == n + 5` in the typed reflection, in the Logos reducer and
     in MM0, refusing a binder, literal, profile, cap or width drift, and
     [check-deltanet-fold-mm0](../australVM/scripts/check-deltanet-fold-mm0) replays the
     bounded folds (`singleton_fold_swap`, both conditional range theorems,
     `acc_two_export`, empty/singleton/two-cell spines in both step orientations) while
     keeping the compiled proof fixed as the held statement is mutated. Both exit `0`
     here (`31.5 s` and `177 s`, the latter's hardware gate dominating) and a missing
     reflector binary fails the gate with the build instruction instead of passing.
     Remaining: verify direct `unfer_deltanet.drv` extraction of
     [authorize_gate.mlw](../australVM/lib/why3_plugin/authorize_gate.mlw) and [npu_dma_gate.mlw](../australVM/lib/why3_plugin/npu_dma_gate.mlw)
     directly against AustralVM. That half is **not buildable in this workspace**: it needs
     the `../why3` source tree for `src/extract/deltanet.ml` + `extraction_drivers/`, and the
     `.cmxs` alternative needs Why3's OCaml library, but only the installed `why3` 1.8.2
     binary is present (`../why3` absent, `ocamlfind` absent), so the printer stays
     unmeasured rather than approximated.
- **`UL8` (Cross-Repo CI Matrix):** Run the unified 3-workspace CI matrix covering positive
  `Tent2M`, `CrtFrame`, PCNL, `UL7b` Why3→DeltaNet↔AustralVM equivalence (direct `unfer_deltanet.drv`
  + Phase 1 OCaml baseline) + `avm-pkg load --exec`, multi-chip builds, and all **N1–N13** negative
  controls.

---

## 5. Explicit Negative Controls & Non-Claims (`N1–N13`)

Any implementation claiming compliance with this plan **must fail verification** if it violates
any of controls **N1–N13**:

- **N1 — Completeness overclaim on unbounded inputs:** Never claim ultrafinitist completeness over full
  Austral `T1–T5` modules containing unbounded `List[T]` folds (PCP) or unbounded `Int * Int`
  (MRDP); such modules are outside `UL1`'s decidable finite-carrier guarantee (enforced for P1 in
  [RefinementCounterexamplesTest.ml](../australVM/test/RefinementCounterexamplesTest.ml)).
- **N2 — Mehler / low-degree substitution for bit-exact SMT:** Never replace Why3/SMT + `bvcert`
  checks of integer overflow, parity-like logic, or rare boundary counterexamples (`pointInd_sq_expect`)
  with Mehler/spectral filtering.
- **N3 — Unenclosed raw `f64` arithmetic:** Never treat IEEE `f64` inside `fock_sirk`, `ode_sirk`,
  `sirk_core_model`, or `pcnl` as exact real arithmetic; `TRL-U` admits floats only through checked
  rational enclosures `[lo, hi]` with explicit roundoff (`c(n)·u·‖Ĝ‖`), and computes `ln`/`kl` via
  `2⁻⁴⁸` dyadic rational brackets (`ln_enclosure`).
- **N4 — False gap or continuum promotion (`fock_sirk`):** Never promote `ConditionalGap`
  (missing odd-sector ground proof) or truncated Krylov residual decay to `CertifiedGap` or an
  infinite-volume continuum Yang–Mills mass gap without discharging `uSirk_fullSpace_block_bound` and
  `uSirk_U4_schur_head_tail_margin` (**tested** in `usmk_validation.rs`).
- **N5 — Canary-to-transformer spectral promotion (`pcnl`):** Never coerce `GaussianOperatorCert`
  or `ApproxPricing` linear-Gaussian bounds into a spectral-gap certificate for nonlinear transformer
  posteriors (`MissingDtEstimate`).
- **N6 — Unsafe `2M` tent mirror fold-back or unaligned SWA / collapsed-spread distillation:** Reject
  any `2M` tent Hamiltonian using `a†a` on mirror modes `k >= M` without replacing it by monotone
  `tentNumMat`/`tentNumOp` (`tentCreOp_tentAnnOp_mirror`, **tested** for `Tent2M` in `usmk_validation.rs`),
  any `SWA` average mixing distinct `BasinId`s (`relu_swap_midpoint_error`), any mean-only vector
  distillation posing as uncertainty-calibrated (`mean_plus_minus`), and any `TestSplit` leakage
  into transfer pools (**tested** in `usmk_validation.rs`).
- **N7 — Re-introducing retired R9/Edge0-RLCD or R12 rotation contracts:** Reject PRs adding
  Edge0 four-path REINFORCE U-statistics or `rotation_head` Born-likelihood goals as active
  `TRL-U` proof targets.
- **N8 — Silent backend trust or axiom/license boundary breach:** Never link LGPL Why3 libraries
  into Apache/MIT binaries, never emit `native_decide` inside `nanoda`-checked exports, and never
  hide unproved machine ISA, WGSL/SPIR-V driver, or kernel ABI edges outside `trusted_edges.json`
  (MM0 audit **enforced** by `scripts/check-ultrafinitist-usmk`).
- **N9 — Fabricated SKU hardware spaces or unchecked SMT verdicts (`../Vx/` pattern):** Never
  declare nonexistent spaces on a `MachineProfile` to keep SKU tables uniform (e.g., declaring
  `SMEM` on x86), never omit provenance tags (`spec:`/`measured:`/`unverified`) on hardware limits,
  and never accept an `unsat`/`sat` SMT hardware-bound verdict without running the in-compiler
  RUP LRAT/BV witness checker (`bvcert.rs`/`lrat.rs` + `LratBvCheck.ml`, **tested** in
  `build_gate_validation.rs` including tampered CNF/LRAT rejection).
- **N10 — Unbounded compiler passes or unpriced link contention:** Never exempt compiler analysis
  passes, WhyML-extracted plugins, or the runtime cell loader from explicit `CompilerArena` /
  `StackMax` / `StepMax` self-bounds (**tested** for `CompilerArena` in `build_gate_validation.rs`
  and, for all three, as rows in `mm0/rows/`),
  and never report isolated roofline `DerivedCost` as shared link throughput when `Sharing`
  (`../Vx/src/hir/memory.rs`) is non-empty.
- **N11 — Admission of non-`±1`-commutator ladders into active `TRL-U` contracts:** Reject any
  compiler profile, `Horizon`/`LadderContract` instantiation, or Why3/MM0 witness attempting to use
  a deformed Krawtchouk commutator (`I - (2/M) N̂`) or `(M + 1)` `-M`-spike sharp-ceiling commutator
  (`I - (M+1) Π_M`, [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean))
  inside the active `TRL-U` pipeline; only the `2M`-dimensional `±1`-commutator tent algebra is
  admitted.
- **N12 — Fixed finite precision masquerading as asymptotic SIRK convergence, unchecked CRT
  wraparound, or leaking unbounded CRT dynamic range into `U-SMK` / continuum claims:** Reject any
  bridge or compiler witness that:
  1. claims dimension-independent real SIRK non-growth, `e -> 0`, or C6 summability at a **fixed**
     CRT scale `S` as Krylov rank `m` grows (`sirk_fixed_precision_floor`,
     `fixed_crt_scale_unbounded`, `fixed_crt_scale_not_summable`) instead of verifying `m <= F₀ * S`
     (`crtRoundingTerm_le`, `errorBudget_crt_nonGrowth`) or `m_q <= S_q / 4^q`;
  2. omits pairwise coprimality of moduli or the centered modular wraparound guard
     `2 * S * |x| + 1 < P` (`crtDecodeInt_crtEncode`, `crtQuantInt_range_of_bound`);
  3. asserts exact equality `E_real = E_ultra` (`real_eq_uSirk_error_of_exact_crt`) without
     discharging `q.den | S` (`crtRound_exact_of_dvd`) and `2 * S * |q| + 1 < P`, or without paying
     `(δ_op, δ_approx, δ_seed)` in `real_sirk_vs_ultrafinitist_crt_bridge` / `crt_u4_transfer_from_uSirk`; or
  4. imports the non-ultrafinitist unbounded prime/CRT existence theorems (`exists_crtSystem_gt`)
     into `ultrafinitist_usmk.mm0`, or treats enlarging `(k, P, S)` as a physical cutoff
     refinement (`crt_precision_not_continuum`).
- **N13 — Unverified LLM translation, bare-digest DeltaNet claims, silent integer-width mismatch,
  LGPL plugin breach, or unrecorded translator TCB (`UL7b`):** Reject any Why3 → DeltaNet /
  Why3-OCaml → AustralVM workflow that:
  1. accepts an LLM-generated AustralVM module on unit tests or bare `unf_hash` equality without a
     checked bijective isomorphism witness `π` (`witness_ok`, `verified: true`) covering every
     declared input/output port in order;
  2. omits A1 no-wrap range postconditions (`|v| < 2^62` or explicit `n <= cap`, enforced via
     [a1_no_wrap.mlw](../australVM/lib/why3_plugin/a1_no_wrap.mlw) /
     [check-why3-a1-range](../australVM/scripts/check-why3-a1-range)) from the Why3 `.mlw` source,
     letting Why3 `int`, DeltaNet `Add64`, Austral `Int64`, or Phase 1 63-bit OCaml `int`
     ([unfer_ocaml.drv](../australVM/lib/why3_plugin/unfer_ocaml.drv)) diverge;
  3. silently drops or approximates unsupported `Mltree` / `OCaml-DN` / `Austral` constructs
     (`Eassign`, `Eraise`, `Eexn`, `Ewhile`, `Efor`, `Eblock`, `Eabsurd`, `Dexn`, `Dval`, `Lany`,
     non-fold `Lrec`, non-empty `e_effect`) in `../why3`'s DeltaNet printer, `ocaml2coreir`, or
     `austral2coreir` instead of reporting `not_lowered` and exiting `2` (`could not compare`), or
     links any LGPL `../why3` code (`src/extract/deltanet.ml`) or `.cmxs` printer plugin outside an
     external `WHY3_CLI` `why3 extract` subprocess (**N8**);
  4. passes a declared-mismatch pair, fails to distinguish a 1-literal mutation (must report
     `different`, exit `1` rather than exit `2`) or swapped argument (`acc_two p1 p0 p2`), allows
     direct `unfer_deltanet.drv` and Phase 1 `ocaml2coreir` to disagree on shared anchors, or omits
     `ul7b.why3_deltanet_extraction` / `ul7b.ocaml_dn_translation` / `austral2coreir` / reducer
     edges from `trusted_edges.json`; or
  5. misrepresents DeltaNet extensional equivalence as a proof of Austral linearity, `MemSpace`/register
     bounds (`UL4b`), or `avm-pkg` capability isolation.

---

## 6. Measured Risks & Mitigations

| Risk | Observed Evidence / Mechanism | Concrete Mitigation |
| :--- | :--- | :--- |
| **Why3/Alt-Ergo non-closure on 64-bit bitwise goals (`E6002`/`E6003`)** | Measured in `UL4b`: Alt-Ergo closes arithmetic capacity/seam word obligations (`hw_emit`), while bitwise `bw_and`/`bw_not` axioms fail to close at 64 bits. | Keep the verified solver split cleanly bounded: arithmetic goals run through both Why3 and `bvcert`/`lrat`; bitwise masks run strictly through `bvcert`/`lrat` + `LratBvCheck.ml` (never silently dropped). |
| **Double state width (`2M` vs. `M+1`) and mirror fold-back (`k >= M`)** | Tent representation requires `Fin (2 * M) → ℚ` vectors (`(2*M)*sizeof(f64)` bytes) and raw `a_M† a_M` folds mirror states back to `2M - k`. | Track `(2*M)` byte footprints directly in `hwprofile.rs`/`buildgate.rs` SMEM checks (**UL4b**); statically forbid `a†a` on `k >= M` via `TentEnergyOp` / `MirrorHamiltonian` (**N6**) and contract mirror errors via `tentShiftInvert_mirror_bound`. |
| **Temporary legacy ladder drift in `usmk.rs` & tests** | *Closed 2026-12-08:* `LadderKind` is the single `Tent2M` variant, N11 admission and decode refusals are tested, and the tile fixture is `tent_2m_tile` with `tent_2m_tile_beyond_smem_fails` as its oversize control. | Any re-introduction of a second ladder variant must come with an N11 refusal path and a new `admit` case; `usmk_validation.rs` fails otherwise. |
| **CRT dynamic-range growth (`P = ∏ m_i` vs. `B = 2^62` and SRAM bytes)** | Increasing `S_m >= m / F₀` and avoiding wraparound (`2 S \|x\| + 1 < P`) requires `k = O(log P)` moduli (`two_pow_le_modulus` in `ChapterSirkCrtPrecision`), where `P` itself exceeds `2^62` while per-modulus hardware buffers grow as `(2 * M) * k * sizeof(word)`. | Keep unbounded `exists_crtSystem_gt` in the external `../timepiece` Lean meta-theory; keep per-modulus machine channels `r_i ∈ [0, m_i)` strictly inside `m_i < 2^62` (`B`) without materializing `P` in one `Int64`; and price `(2 * M) * k * sizeof(word)` in `hwprofile.rs`/`buildgate.rs` under **UL3b** / **N12**. |
| **Why3 `int` / DeltaNet `Add64` width divergence, LGPL plugin seam (conditional agent landed 2026-12-12)** | Measured in `LIQUID.md §8.5` (`unfer_ocaml.drv` 63-bit OCaml `int` wraps before `Z`), `npu_dma_gate.mlw` (`offset + bytes` fixed by `a1_no_wrap.mlw`), and `check-deltanet-conversion` (`1024` embedding cap between `Add64` and MM0 Peano `+`). The conditional gap is closed: `gate_verdict` used to be `not_lowered` because the reducer had no `If` agent; `AgentKind::Ite` now exists (aux 1–3 = condition/then/else), is lowered from both `if` spellings, and a literal condition selects its arm and eras the other. A general ADT/tag `match` on a value whose constructors the bridge cannot see is still refused by name. | Enforce A1 `in_band` (`\|v\| < 2^62`) postconditions on every `.mlw` via `check-why3-a1-range` (**N13.2**); emit `CoreIR` JSON directly from Why3's verified `Mltree` via `../why3` (`src/extract/deltanet.ml` + `extraction_drivers/deltanet.drv` / `unfer_deltanet.drv` via `WHY3_CLI` subprocess, or optional `.cmxs` plugin on stock `why3`, LGPL-isolated per **N8**) removing the OCaml syntax middleman and 63-bit OCaml `int` squeeze; keep loud exit-2 refusals + `not_lowered` (**N13.3**); and keep Phase 1 `ocaml2coreir` as a differential oracle. |
| **Pass-to-ledger trust gap (`UL5`)** | `refinement_ledger.mm0` proves the P2/P3 arithmetic cores and P1/P2/P3/P4/P5/P6 rows now come from the build, and the pass-emission edge they depend on is recorded in [`mm0/trusted_edges.json`](../australVM/mm0/trusted_edges.json), gated by [`scripts/check-trusted-edges`](../australVM/scripts/check-trusted-edges) (paths must exist, exactly one `pass_emission` edge over `mm0/rows`, every P5 `origin` resolved against a declared bridge edge). Row completeness is checked at the producer's edge as far as the document itself allows: every counted group a rows file reports needs its own denominator — including one reported empty — so `"loops": []` with no loop coverage, or a `coverage` object that names another group, is refused instead of read as "there were none" (52/52 selftest cases). P1's own denominator is anchored outside the CPS: `coverage.loops.mono` is the monomorphic tree's loop count and must equal `visited`, so a lowering that dropped a loop is refused rather than producing a smaller figure that still adds up. What remains cannot be closed by a denominator at all — P2's `uses` half is a row figure paired at the producer, and P1's runtime-bound rows state a symbol plus an offset rather than a number — so `UL5` remains proposed on the *universal* reading, not on a missing figure. | Keep negative controls in `RefinementCounterexamplesTest.ml` mandatory in CI until row completeness has a producer-side check. |

---

## 7. Cross-Plan Compatibility & Reference Alignment (2026-12-29)

1. **[`PLAN_umbrella_production.md`](../australVM/PLAN_umbrella_production.md) (no general umbrella compiler; `cap-std` on host + `no_std` LFI cells):**
   `U31`/`U32` are descoped. Portable/untrusted Rust modules compile `no_std` flat `ET_REL` → `avce-from-object` → signed `.avm` **v3** cells (`data_start` + ML-DSA-65) and call host `cap-std` capability verbs inside `cps_worker --image` ([scripts/capstd-probe](../australVM/scripts/capstd-probe)). Host front-end invocations preserve [`frontend::Hardening`](../australVM/PLAN_umbrella_production.md#27-cross-plan-compatibility-contract-plan_avm_pkgmd-plan_lfimd--suzuriplan_termux_avm_pkgmd) + `cache::SCHEMA = "umbrella.frontend-cache/2"` + `fold`-only totality (`TotalityCheck.ml` / `lib/Totality.ml`).
2. **[`plan_lfi.md`](../australVM/plan_lfi.md) (L3/L5 Non-Elision Invariant & L4 stop):**
   `TRL-U` / Liquid bounds proofs and `--egison-specialize` must **never** strip `--lfi-sandbox` `__sandbox_load`/`__sandbox_store` + `select_spectre_guard`/`csdb` (**L3**) or bypass `audit_sandbox_addresses` (`LFI-5001`, **L5**) on untrusted or hosted cells, because speculative execution bypasses software-only proof obligations. LFI L4 exotic ARMv8.5–v9.4 opcode decoding stays **FROZEN** at 211 selftest cases.
3. **[`PLAN_avm_pkg.md`](../australVM/PLAN_avm_pkg.md) (Shared ML-DSA-65 store, Sprint 10, §12 DeltaNet seam, & `plan_js.md`):**
   Verified cells share `avm-manifest` (`FORMAT_V4`/`FORMAT_V5` ML-DSA-65) and `.avm` **v3** (`data_start`); Sprint 10 prefix/Android (Gate 11.9) and `../graft` `GAVMPK02` sync landed on 2026-12-19. Pure Rust translation in `§12` (`M1–M3` **CLOSED / FROZEN**, `M4` built at 227 selftest rows) shares `logos` CoreIR/DeltaNet and `dnx-verify` with `UL7b` without duplicating DeltaNet pipelines; [`plan_js.md`](../australVM/plan_js.md) (`crates/dnx-js`, out-of-process JS/TS frontend) shares the single `dnx` Δ-Net engine (`dnx-ast`/`dnx-elab`/`dnx-core`/`dnx-read`).
4. **[`PLAN_egison.md`](../australVM/PLAN_egison.md) (`E0–E6` shipped, `E7`/`EX4b` landed 2026-12-20):**
   All eight generated rule modules and consumers pass `UL4b` `HardwareBoundsGate` (`LratBvCheck.ml`) in both default and `--egison-specialize` modes; `FockOrderRunner` (`6.7 µs`) bridges directly toward `UL3` `Tent2M` `±1`-commutator symbolic normalization, and `E7`/`EX4b` landed on 2026-12-20 (`lib/CertifiedRewrite.ml`, `LiquidCanon.ml`, 5 `logos iso`-certified rules, `scripts/mathed-rules-cell`); `UL1` `UltrafinitistGate` (`E6040`) separates finite-carrier `Span`/fixed-horizon matchers from unbounded stream producers.
5. **[`extended.md`](../australVM/extended.md) (`EX1`–`EX8` implemented) & read-only references (`` `../rattle/` ``, `` `../blood/` ``, `` `../Vx/` ``):**
   [`extended.md`](../australVM/extended.md) ships `EX1`–`EX8` (`EX1`–`EX6`: opaque declaration-level `LiquidWhy3` caching, `<module>.verdict.axioms` ↔ `trusted_edges.json`, witness-producing Cranelift/Rust fast paths instead of raw JIT reflection axioms, `E7.1`/`EX4b` certified Egison rewrites, optional out-of-process `ANTT_CORE_BIN` subprocess replay strictly never linked into Apache/MIT binaries honoring **N8**, and `EX6` `Liquid_Sku`/`Liquid_Hw_Strict`/`E6009`–`E6052` backed by `prob_kernel::buildgate`; `EX7a`–`EX7d` hardening & differential oracle; `EX8a`–`EX8e` incremental compilation; `§2.8b` guaranteed TCO vs Blood affine drop-glue audit). `` `../rattle/` `` (`antt/`, `rattle/docs/THREAT_MODEL.md`, `x86-model/`), `` `../blood/` ``, and `` `../Vx/` `` stay strictly read-only references. All Bend-language plans remain paused and untouched.
6. **[`../suzuri/PLAN_termux_avm_pkg.md`](../suzuri/PLAN_termux_avm_pkg.md) & [`../suzuri/composer.md`](../suzuri/composer.md) (`app.suzuri` Android consumer, Composer tiers, & `\formal` subprocess seam):**
   Suzuri's `mathed` `\formal` derived blocks (`crates/mathed_code_tree/src/formal_seam.rs`, `SUZURI_LOGOS_BIN`, line-delimited JSON `logos unf`) invoke `unfer/logos` strictly out-of-process (**N8**), keeping Why3, Z3, Lean, and `antt-core` completely unlinked from Suzuri's Android APKs across Composer Tiers 0–3 (`G6`/`G11`; slim Tier-0 APK `app.suzuri.composer` measured at 36–38 MB PSS on Waydroid API 33, 2026-12-29). Cross-compiled `mm0-c` (<3 kLoC C, <100 KB `aarch64-linux-android`, `PT_INTERP=/system/bin/linker64`, `min(p_align) >= 0x4000`) stays on hold strictly for explicit execution/build boundaries (`PLAN_termux_avm_pkg.md §3.7`, Task 6.4) — never per editor keystroke. [`../suzuri/composer.md`](../suzuri/composer.md)'s `profiles/sku/android_tier*.json` profiles consume `UL4b`/`EX6` hardware-gate admission (CG1 4-SKU `E6009`–`E6052` refusal matrix verified 2026-12-29), and `formal_seam.rs` (`VerdictLedger`) parses both `ProfileProvenance` and `EX7c` `verdict_class` from `<module>.verdict.axioms`.
