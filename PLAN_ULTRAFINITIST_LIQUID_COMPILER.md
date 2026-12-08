# PLAN_ULTRAFINITIST_LIQUID_COMPILER — Why3/SMT + MM0-Verified AustralVM Compiler with Ultrafinitist Liquid Types (SIRK, PCNL Ensembles & Hardware Bounds)

**Status: active implementation plan (updated 2026-12-08; originally drafted 2026-11-30; renamed from `PLAN_FINITIST_LIQUID_COMPILER.md`).**

> **Present status (2026-12-06) & foundational update:** Substantial portions of `UL0–UL5` have
> landed across `unfer`, `../australVM`, and `../timepiece`, tracked against live verification
> commands in [ULTRAFINITIST_LIQUID_COMPILER.md](docs/ULTRAFINITIST_LIQUID_COMPILER.md),
> [UL5_REFINEMENT.md](docs/UL5_REFINEMENT.md), and
> [check-ultrafinitist-usmk](scripts/check-ultrafinitist-usmk):
> - **Implemented:** `UL0` (`logos/mm0/ultrafinitist_usmk.{mm0,mm1}` + CI gate); `UL1` declaration
>   half (`pragma Liquid_Profile(<lane>)` + `HardwareBoundsGate.ml`); `UL2` Rust + Why3 legs
>   (`prob_kernel/src/usmk.rs`, `whyml.rs`); `UL3` Rust gap-promotion typing
>   (`ConditionalGap::certify` → `CertifiedGap`) + Lean `2M`-dimensional `±1`-commutator U-SIRK
>   (`ChapterUltrafinitistSirk` §8) with, as of 2026-12-08, the Rust parity checks for five of
>   that section's theorems (`tent_comm_op_bound_one`, `tent_shift_invert_mirror_bound_holds`,
>   `tent_order_mehler_feasible`, `tent_u4_stopping_holds`, `tent_c6_bound_holds`), those same
>   five bounds emitted as Why3 `TentBound` goals, and the retirement of the non-`±1` ladder
>   variants (N11); `UL4` Rust witness layer (`ProbVec`, `ln_enclosure`,
>   `pinsker_holds`, `swa_mean`, `TransferPool`, `VectorDistillTarget::certify_uncertainty`); `UL4b`
>   hardware-bounds pipeline end-to-end (`hwprofile.rs`, `fleet_profiles/`, `bvcert.rs`, `lrat.rs`,
>   `buildgate.rs`, `logos/src/austral_codegen/hardware.rs`,
>   `../australVM/lib/{HardwareBoundsGate,LratBvCheck}.ml`, `RegTile`/`E6033`); and `UL5`
>   refinement relation + checked P2/P3 ledger arithmetic cores
>   (`../australVM/mm0/refinement_ledger.{mm0,mm1}`) + executable counterexamples.
> - **Remaining / proposed:** `UL1` `UltrafinitistGate.ml`; `UL2` OCaml `decideGram` plugin &
>   `LiquidConstraints.ml`; `UL3` `Tent2M` U-SIRK parity in the OCaml `LiquidConstraints.ml` leg (the
>   Rust parity, the Why3 `TentBound` goals and the `.aui` wrappers landed 2026-12-08); `UL4` `.aui`
>   PCNL wrappers & R15 parity; `UL4b` `Memory.allocateBuffer` register-claim gap & `Tent2M` tile
>   fixtures; `UL5` row completeness below the producer (the P1–P6 rows are produced and
>   `mm0-c`-checked in `../australVM`, and since 2026-12-08 a reported group without its own
>   denominator is refused, but a producer whose *own* walk is short still reports its own
>   denominator); `UL6`–`UL8`.
> - **Strict `±1`-commutator foundation (2026-12-06):** This compiler plan and `TRL-U` rest
>   **solely on the `2M`-dimensional `±1`-commutator ultrafinitist theory**
>   (`[a_M, a_M†] = ±I` on `Fin (2 * M) → ℚ`). Non-`±1`-commutator theories (`I - (2/M) N̂` and
>   `I - (M+1) Π_M`) are **excluded** from the active axiom profile and archived in
>   [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean).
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
  [pcnl/RESEARCH_PLAN](pcnl/RESEARCH_PLAN.md) ·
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
  [sirk_core_model/README](sirk_core_model/README.md) ·
  [ode_sirk/esa.rs](ode_sirk/src/esa.rs) ·
  [ode_sirk/flow.rs](ode_sirk/src/flow.rs)
- **In `../australVM`:**
  [PLAN_liquid_types](../australVM/PLAN_liquid_types.md) ·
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
  [LiquidErasureTest.ml](../australVM/test/LiquidErasureTest.ml) ·
  [HwLanePragmaTest.ml](../australVM/test/hw_lane_pragma/HwLanePragmaTest.ml)
- **In `../timepiece`:**
  [ultrafinite.md](../timepiece/ultrafinite.md) ·
  [pcnl.md](../timepiece/pcnl.md) ·
  [UltrafinitistSMK.lean](../timepiece/Book/UltrafinitistSMK.lean) ·
  [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean) (archived non-`±1`-commutator theories — **excluded from active compiler axioms**) ·
  [ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) (specifically Section 6: `2M`-dimensional `±1`-commutator tent algebra) ·
  [ChapterUltrafinitistSirk](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean) (specifically Sections 1–7 generic Crouzeix-free SIRK + Section 8 `2M`-dimensional `±1`-commutator U-SIRK) ·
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
   theorem on complex domains, and unenclosed raw IEEE `f64` real-number axioms.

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
     `tent_uSirk_m2_id4_decideGram`.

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
    + [proposed] UltrafinitistGate.ml (reject unbounded List[T] / Int * Int under Ultrafinitist)
       │
       ├──────────────────────────────────────────────────────┬─────────────────────────────────────┐
       ▼                                                      ▼                                     ▼
  [A] Why3 / Alt-Ergo Leg                                [B] U-SMK Rational Witness Generator  [C] LRAT/BV Proof Generator & Checker
      [landed] whyml.rs (trl_u_emit, hw_emit BV64)           [landed] usmk.rs (Rat, Enclosure,     [landed] bvcert.rs + lrat.rs +
      [proposed] LiquidConstraints.ml → .mlw                          decide_gram, ln_enclosure,            ../australVM/lib/LratBvCheck.ml
      • Int64 ∈ [-2^62, 2^62), ADT/match, span splits                 ConditionalGap::certify,     • Bit-blasts E6002/E6003 (bw_and)
      • Arithmetic hw goals E6009/E6010/E6029                         ProbVec, kl, pinsker_holds)           & E6009/E6010/E6029 over bv.BV64
        (Note: bitwise E6002/E6003 route to [C])             • [remaining] Tent2M SIRK parity &    • RUP-only LRAT proof re-checked
                                                               PCNL R15 parity / OCaml plugin        in-process (zero solver trust)
       │                                                      │                                     │
       └──────────────────────────────────────────────────────┴─────────────────┬───────────────────┘
                                                                                ▼  (all provers & checkers pass)
                   ultrafinitist_usmk.mm0/.mm1  +  refinement_ledger.mm0/.mm1  ──(mm0-rs + mm0-c)──▶ `.mmb`
                   • [landed] Q/B/E carrier axioms (unfer) + P2/P3 ledger cores (australVM)
                   • [proposed] P1/P4/P5/P6 rows, pass emission, compiler self-bounds (Arena/Stack/StepMax)
                                  │
                                  ▼  Backend compositional transfer (COMPOSITION.md — proposed UL6)
             clif.mm0 / isa.mm0 (CPU) · mlir_pass.mm0 / layout_certificate.mm0 / PARSED_WGSL.md (GPU)
             + explicit trusted_edges.json for any opaque native/driver/runtime boundary
```

Four strict engineering invariants govern this architecture:

1. **Keep Why3/Alt-Ergo subprocess-only (LGPL isolation):** Every Why3 invocation goes through
   [LiquidWhy3.ml](../australVM/lib/liquid/LiquidWhy3.ml) or [whyml.rs](prob_kernel/src/whyml.rs)
   (`WhymlOp::Prove` / `trl_u_emit` / `hw_emit`) as a subprocess (`why3 prove -P alt-ergo`,
   `why3 extract -D unfer_ocaml.drv`), preserving the licensing and missing-prover
   (`NoEngine ≠ Proved`) contract of [WHYML_CYCLE](docs/WHYML_CYCLE.md).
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

---

## 3. Ultrafinitist Liquid Type Extensions (`TRL-U`)

Extending the baseline TRL grammar in [LIQUID.md §2](../australVM/docs/LIQUID.md), **`TRL-U`** adds
ultrafinitist sorts, measures, and type-state tags tailored to rational linear algebra, `2M`-dim
`±1`-commutator SIRK spectral enclosures, and PCNL ensemble contracts.

### 3.1 Core `TRL-U` Sorts & Transcendental Elimination Discipline

| `TRL-U` Construct | Underlying Ultrafinitist Representation | Verification Rule & Current Status |
| :--- | :--- | :--- |
| `Rat` (`num / den`, `den > 0`) | Canonical `ℚ` pair inside horizon bound `B` (`[-2^62, 2^62)`) | Exact rational arithmetic (`+`, `-`, `*`, safe division with `den != 0`); overflow guarded (`ultrafinitist_usmk.mm0`, `usmk.rs` `Rat`, `whyml.rs` `trl_u_emit` **landed**). |
| `Enclosure[lo, hi]` | Ordered rational pair `lo <= hi` enclosing an `f64` value | Sound outward interval arithmetic; `f64` enters `TRL-U` solely with explicit roundoff (`u = 2⁻⁵³`) + backward-error margin (`usmk.rs` `Enclosure` **landed**; `.aui` surface proposed). |
| `Horizon[D, M, R, B]` / `TentLadder[M]` | Positive naturals parameterizing `U-SMK_{D,M,ρ,B}` on `Fin (2 * M) → ℚ` | Fixes the **`2M`-dimensional `±1`-commutator mirrored-tent algebra** (no non-`±1` ladder selector); enforces static interior clearance `L_occ + deg <= M` and N6 mirror guard (`usmk.rs` `Horizon` **landed**; legacy `Krawtchouk`/`SharpCeiling` enum variants retired 2026-12-08, N11 admission enforced). |
| `GramCert[m, R]` | Symmetric rational `m × m` matrix `G` + witness `(k ≤ R, d > 0, L)` | Discharged in $O(m^3)$ by `decide_gram` / `GramWitness::recheck` (`decideGram_sound` / `decideGram_complete`; Rust + Why3 **landed**, OCaml plugin proposed in `UL2`). |
| `ProbVec[K]` | Length-`K` vector of nonnegative `Rat` (or `Enclosure`) summing to `1` | Simplex invariants `0 <= p[i]`, `sum(p) == 1` in `ℚ` (`usmk.rs` `ProbVec` **landed**; `.aui` surface proposed). |
| `SupportTag[s]`, `TransferPool[kind]` | Finite provenance tags (`Train`, `UnlabeledPool`, `OOD`, `TestSplit`) | Nominal subtyping guard blocking `TestSplit` leakage and unverified OOD/adaptation promotion (`usmk.rs` **landed**; `.aui` surface proposed). |
| `BasinId[b]`, `TargetId[h_t]`, `KernelId[h_k]` | Content-addressed identity hashes (`pcnl/src/certificate.rs`) | Static separation between parameter basins, target definitions, and Markov proposals (`usmk.rs` **landed**; `.aui` surface proposed). |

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

### 3.3 Liquid Types for AI Model Ensembles (`../unfer/pcnl/` & `../timepiece/pcnl.md` S0–S6)

Every `TRL-U` AI-ensemble refinement maps 1-to-1 onto a landed Lean theorem in
`../timepiece/BookProof/MCMC/` (`S0–S6`) or `../timepiece/BayesianTransformer/` and its Rust
runtime counterpart in `../unfer/pcnl/src/`. The rational probability/KL/Pinsker/provenance/SWA/vector-distill
witness core (`ProbVec`, `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`, `SupportTag`,
`TransferPool`, `swa_mean`, `VectorDistillTarget::certify_uncertainty`) has **landed** in
[usmk.rs](prob_kernel/src/usmk.rs), while R15.2 dark-knowledge distillation, R15.3 shell-hinge bounds,
and byte-exact R15 campaign replay are live in `../unfer/pcnl/`; `.aui` wrappers and full
`r15_parity` compiler coupling remain proposed (`UL4`).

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
| **Capacity admission (`E6009`/`E6010`, `NpuDmaGate`)** | Single-allocation `aligned_size(buf) <= cap(space)` and peak live working-set sum `<= cap(space)` in `hwprofile.rs`, `whyml::hw_emit` (`bv.BV64`), `bvcert`/`lrat`, and `HardwareBoundsGate.ml` (**landed**). | Pins `Horizon[D, M, R, B]` to real SRAM/HBM bytes: `StateDictionary`, `m × m` Gram/whitened matrices, and **`2M` tent tiles** `(2 * M) * sizeof(f64)` ([GPU_PLAN.md](../australVM/docs/proof/GPU_PLAN.md), [NPU_PROFILE.md](../australVM/docs/proof/NPU_PROFILE.md)); `M` PCNL checkpoints, SWA accumulator, and `TransferPool` batches. (The `2M` tent tile fixture `tent_2m_tile`, with `tent_2m_tile_beyond_smem_fails` as its oversize control, replaced `sharp_ceiling_tile` in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs).) |
| **Address-space visibility & pointer domains (`E6003`, `E6029`)** | Every `Span`/`Buffer`/`Tensor` carries its `MemSpace`; dereferencing outside `visible_from` or mismatching space fails. Bit-mask checks proved in `bvcert`/`lrat` (**landed**; Alt-Ergo `bw_and` bypassed cleanly). | Prevents host SafestOS cells from dereferencing `HBM`/`NPU_SRAM` device addresses directly across [SOURCE_IR.md](../australVM/docs/proof/SOURCE_IR.md). |
| **Linear transfers & reachability (`E6002`)** | Moving data between spaces requires explicit linear `transfer(src, dst_space)` along a declared hardware edge (`HardwareBoundsGate` + `bvcert`/`lrat`, **landed**; `safestos/cranelift/src/hardware_gate.rs` appends `prob_kernel::buildgate::lane_seams`). | Enforces single-consumer linearity ([linearity_certificate.mm0](../australVM/mm0/linearity_certificate.mm0)) across host → HBM → L2 → SMEM (SIRK) and host ↔ NPU SRAM (PCNL). |
| **Per-hop seam & scoped sync (`../Vx/src/hir/seam.rs`, `vx.cat`)** | Bit-packed abstract footprint state (`Bot`/`Const`/`Top`) + transfer sync tag (`Relaxed` only within one scope; host arrival requires DMA wait; chain strength = weakest hop), discharged in `whyml::hw_emit` + `bvcert`/`lrat` (**landed**). | Rejects reading async DMA outputs before await/fence and blocks subgroup/block/device scope mismatches ([PARSED_WGSL.md](../australVM/docs/proof/PARSED_WGSL.md)). |
| **Register indexing, bank layout & native `dtypes` (`E6033`, `layout_certificate.mm0`)** | `REG`-placed tiles require compile-time-constant in-range indices (`RegTile`, refused rather than spilled) and native `Topology.dtypes`. Reachable from Austral source via `pragma Unsafe_Module;` raw pointer index `p[k]` (`p + k·sizeof T`, measured in [CpsLoopLoweringTest.ml](../australVM/test/CpsLoopLoweringTest.ml)); `Memory.allocateBuffer` still makes no register claim (**explicit open gap**). | Prevents silent register spilling and blocks undeclared tensor ops (e.g. `fp4` on H100); `layout_certificate.mm0` swizzle/bank composition remains queued under `UL6`. |

#### 3.4.3 Hardware-Bound Proofs for the Verified Compiler & AustralVM Runtime Itself

1. **Compiler self-boundedness (`CompilerArena`, `StackMax`, `StepMax`):**
   `HardwareBoundsGate` (`prob_kernel/src/buildgate.rs`, `logos/src/austral_codegen/hardware.rs`,
   and `../australVM/lib/HardwareBoundsGate.ml`) already measures `arena_bytes` for the pass walk
   and refuses plans exceeding `CompilerArena` (e.g., an 8-byte `CompilerArena` fails cleanly in
   `build_gate_validation.rs`, **landed**). The arena report reaches an MM0 ledger row (`UL5` P6):
   `HardwareBoundsGate.refinement_rows_json` writes the `arena` row and
   [scripts/refinement-ledger-rows](../australVM/scripts/refinement-ledger-rows) states it against
   `refinement_ledger.mm0`, refusing to state it at all when the host declared no `cap`. Call-stack
   depth `<= StackMax` and solver work `<= StepMax` (`parikh_proof_chain_drift`) remain queued.
2. **Solver-untrusted proof checking (`../Vx/src/hir/lrat.rs`, `../Vx/src/hir/bv_check.rs`):**
   Implemented in [bvcert.rs](prob_kernel/src/bvcert.rs), [lrat.rs](prob_kernel/src/lrat.rs), and
   [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml): `gate_build` derives a RUP-only LRAT
   refutation of the negated `bv.BV64` obligation conjunction (`certify` self-checks before
   returning), emits deterministic `<module>.<lane>.cnf`/`.lrat` files, and `../australVM` re-checks
   them in-process. RAT hints and solver `unsat` verdicts alone are never accepted (N9).

---

## 4. Implementation Status & Phased Roadmap (`UL0–UL8`)

### 4.1 Present Implementation Ledger (2026-12-06)

| Packet | Status | Landed Artifacts & Measured Checks | Remaining Work |
| :--- | :---: | :--- | :--- |
| **`UL0`** | **Implemented (in `unfer`)** | [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0), [ultrafinitist_usmk.mm1](logos/mm0/ultrafinitist_usmk.mm1), [check-ultrafinitist-usmk](scripts/check-ultrafinitist-usmk) (steps 1–2: axiom audit + `mm0-rs`/`mm0-c` + tampered proof rejection). | Mirror/bundle into `../australVM/mm0/` if cross-repo standalone checks require it. |
| **`UL1`** | **Partial (declaration landed)** | `pragma Liquid_Profile(<lane>)` parsed (`CstUtil.ml`, `Cst.ml`, `Compiler.ml`) and resolved by [HardwareBoundsGate.ml](../australVM/lib/HardwareBoundsGate.ml); `E6001` unknown lane & duplicate conflicting lane refusal tested in [HwLanePragmaTest.ml](../australVM/test/hw_lane_pragma/HwLanePragmaTest.ml) (9 cases). | Implement `UltrafinitistGate.ml` enforcing fixed-carrier / bounded-fold rejection of unbounded `List[T]` and `Int * Int`. |
| **`UL2`** | **Partial (Rust + Why3 landed)** | [usmk.rs](prob_kernel/src/usmk.rs) (`Rat`, `Enclosure`, `decide_gram`, `GramWitness::recheck`, `isometry_defect`), [usmk_validation.rs](prob_kernel/tests/usmk_validation.rs), [whyml.rs](prob_kernel/src/whyml.rs) (`trl_u_emit` + `WhymlOp::Prove` Alt-Ergo). | Extract `decideGram` OCaml plugin via `unfer_ocaml.drv` into [Compiler_plugin.ml](../australVM/lib/Compiler_plugin.ml) and emit TRL-U VCs in [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml). |
| **`UL3`** | **Landed (Rust + Lean + Why3 + `.aui`)** | `usmk.rs` `ConditionalGap::certify` → `CertifiedGap` (private constructor, three N4 checks); single-variant `LadderKind::Tent2M` with N11 admission; `usmk.rs` parity checkers `tent_comm_op_bound_one`, `tent_shift_invert_mirror_bound_holds`, `tent_shifted_prop_inverse_holds`, `tent_order_mehler_feasible`, `tent_u4_stopping_holds` + `u_sirk_budget`, `tent_c6_bound_holds` (all exact `ℚ`); the same five bounds as `whyml::TrlUKind::TentBound` goals (`tent_comm_bound`, `tent_mirror_contract`, `tent_mehler_order`, `tent_u4_stopping`, `tent_c6_telescoping`), discharged by `why3 prove -P alt-ergo`; `../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean` §8 (`2M` `±1`-commutator U-SIRK: `tentNumMat`, `tentCommMat`, `tentShiftInvert_mirror_bound`, `tent_uSirk_*`); and the `.aui` wrappers in [041-tent2m-aui](../australVM/test-programs/suites/041-tent2m-aui/README.md), where no function of the three crates returns a bare `Float64` — every figure crosses as a `[lo, hi]` `Enclosure` whose only constructor requires `lo <= hi`, with `M >= 8`, `order <= m` and `tentDimension == 2 * m` stated on the interfaces. | The suite's second fixture: a body that hands back the bare `Float64` is refused (`austral-stderr.txt` pins the declaration error), so the wrapper is checkable rather than decorative. |
| **`UL4`** | **Partial (Rust witnesses + R15 replay landed)** | `usmk.rs` (`ProbVec`, `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`, `ln_enclosure`/`ln2_enclosure`, `SupportTag`, `TransferPool`, `swa_mean`, `VectorDistillTarget::certify_uncertainty`); R15.2/R15.3/byte-exact replay in `pcnl/`. | Add `.aui` `TRL-U` wrappers for `pcnl/src/` and coupled Rust + `TRL-U` `r15_parity` test. |
| **`UL4b`** | **Implemented** | [hwprofile.rs](prob_kernel/src/hwprofile.rs), `prob_kernel/fleet_profiles/*.json`, `whyml::hw_emit`, [bvcert.rs](prob_kernel/src/bvcert.rs), [lrat.rs](prob_kernel/src/lrat.rs), [buildgate.rs](prob_kernel/src/buildgate.rs), [hardware.rs](logos/src/austral_codegen/hardware.rs), [HardwareBoundsGate.ml](../australVM/lib/HardwareBoundsGate.ml), [LratBvCheck.ml](../australVM/lib/LratBvCheck.ml), [hardware_gate.rs](../australVM/safestos/cranelift/src/hardware_gate.rs), `RegTile`/`E6033` ([CpsLoopLoweringTest.ml](../australVM/test/CpsLoopLoweringTest.ml)). | The fixture is `tent_2m_tile` and its oversize control is `tent_2m_tile_beyond_smem_fails`; the `Memory.allocateBuffer` register-claim gap is documented and pinned by `test_a_source_allocator_buffer_makes_no_register_claim`. `CompilerArena` is tied into `UL5` P6 by the ledger's arena row, so the packet's three items are closed. |
| **`UL5`** | **Proposed (relation stated; all six clause cores checked; P1/P2-target/P3/P4/P5/P6 produced)** | [UL5_REFINEMENT.md](docs/UL5_REFINEMENT.md); [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0) + [refinement_ledger.mm1](../australVM/mm0/refinement_ledger.mm1) (P1–P6 arithmetic cores, 14 theorems, 0 `sorry`); [RefinementCounterexamplesTest.ml](../australVM/test/RefinementCounterexamplesTest.ml); [LiquidErasureTest.ml](../australVM/test/LiquidErasureTest.ml). | P3/P6 rows are produced from the placement plan ([refinement_rows_json](../australVM/lib/HardwareBoundsGate.ml)), P1's and P2's target edge counts from the CPS lowering ([RefinementRows.loop_rows](../australVM/lib/RefinementRows.ml), [RefinementRows.release_rows](../australVM/lib/RefinementRows.ml)), P4's erasure figures from the annotated and stripped CPS ([RefinementRows.erasure_rows](../australVM/lib/RefinementRows.ml)), and P5's enclosures from the Why3 leg's own `§6` range declarations ([LiquidConstraints.declared_ranges](../australVM/lib/liquid/LiquidConstraints.ml), [RefinementRows.enclosure_rows](../australVM/lib/RefinementRows.ml)) → [mm0/rows](../australVM/mm0/rows/README.md) → `mm0-rs`/`mm0-c`, gated by `scripts/verify-invariants`; the emission edge all of that leans on is recorded in [mm0/trusted_edges.json](../australVM/mm0/trusted_edges.json) and re-checked by [scripts/check-trusted-edges](../australVM/scripts/check-trusted-edges); P1's rows cover literal endpoints only, P2's row is the target half (`uses` stays the certificate's), P4's is taken at the pass a serialization exists for, and P5's `origin` names whether the bounds were proved or inherited from a trusted edge. |
| **`UL6`** | **Proposed** | Baseline `clif.mm0`, `isa.mm0`, `mlir_pass.mm0`, `layout_certificate.mm0`, `COMPOSITION.md` exist in `../australVM`. | Emit `SourceSafe ∧ Refines ⇒ TargetSafe` backend transfer certificates + `trusted_edges.json`. |
| **`UL7`** | **Proposed** | [WHYML_CYCLE](docs/WHYML_CYCLE.md) subprocess pattern verified for `trl_u_emit` / `hw_emit`. | Close self-extension round trip (`why3 prove` + `unfer_ocaml.drv` + `mm0-c` + optional `nanoda` `rfl`) for the 4 gates with `UL5` self-bounds. |
| **`UL8`** | **Partial (`unfer` CI gate landed)** | `scripts/check-ultrafinitist-usmk` CI job in `unfer` runs MM0 + Rust + Why3 + `hwprofile` + `buildgate` + `lrat`/`bvcert`. | Unified 3-workspace CI matrix covering positive `Tent2M` SIRK / PCNL / multi-chip builds and all **N1–N11** negative controls. |

### 4.2 Detailed Remaining Work Packets (`UL0–UL8`)

- **`UL0` (Done in `unfer`):** [ultrafinitist_usmk.mm0](logos/mm0/ultrafinitist_usmk.mm0) defines `Q`,
  `B` (`|v| < 2^62`), and `E` (`enc l h`) with zero Peano induction, `sorry`, `native_decide`, or
  Cauchy reals; gated by `scripts/check-ultrafinitist-usmk`. Remaining: sync/mirror reference into
  `../australVM/mm0/` if independent builds need it.
- **`UL1` (Declaration done; gate remaining):** Complete `../australVM/lib/liquid/UltrafinitistGate.ml`
  under `TotalityCheck.ml` so modules under `pragma Liquid_Profile(Ultrafinitist)` reject unbounded
  `List[T]` folds and unrestricted `Int * Int` while admitting fixed-horizon arrays, `Span[T, N]`,
  and bounded folds, with positive/negative tests in `../australVM/test/`.
- **`UL2` (Rust + Why3 done; OCaml plugin remaining):** Extract `decideGram` via `unfer_ocaml.drv`
  into [Compiler_plugin.ml](../australVM/lib/Compiler_plugin.ml) and emit `TRL-U` integer goals from
  [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml), reusing the theory fixed in
  `whyml::trl_u_emit`.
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
  4. **Wrap `fock_sirk`, `ode_sirk`, and `sirk_core_model` (done 2026-12-08):**
     [041-tent2m-aui](../australVM/test-programs/suites/041-tent2m-aui/README.md) declares the three
     interfaces with an `Enclosure` (a `[lo, hi]` record whose constructor requires `lo <= hi`) and
     no function returning a bare `Float64`; the §8 hypotheses ride on the interfaces
     (`tentDimension` carries `result == 2 * m`, `krylovOrder` carries `result <= m`), and
     `002-bare-f64-refused` pins the declaration error a bare result produces. `test-programs/runner.py`
     wires the suite into the default run.
- **`UL4` (PCNL `.aui` Contracts & R15 Parity):** Bind [usmk.rs](prob_kernel/src/usmk.rs) `S0–S6`
  witness emitters to `pcnl/src/{certificate,satisficing,swa,distill,ensemble_diag,rl_track,manifest}.rs`
  and Austral `.aui` interfaces; add coupled Rust + `TRL-U` parity tests aligned with `pcnl` R15
  suites ensuring unaligned SWA, mean-only vector distillation, `TestSplit` leaks, and canary-to-DT
  coercions fail compilation.
- **`UL4b` (Cleanup & Gap Closure — done, one link open):** The `2M` tent tile replaced the
  sharp-ceiling fixture in [hardware_bounds_validation.rs](prob_kernel/tests/hardware_bounds_validation.rs)
  (`tent_2m_tile`, and `tent_2m_tile_beyond_smem_fails` for the over-SMEM control), and the
  `Memory.allocateBuffer` register-claim limitation is documented in
  [ULTRAFINITIST_LIQUID_COMPILER.md](docs/ULTRAFINITIST_LIQUID_COMPILER.md) and pinned by
  `test_a_source_allocator_buffer_makes_no_register_claim`. Remaining: tie `CompilerArena` into
  `UL5` P6.
- **`UL5` (Front-End MM0 Refinement):** [refinement_ledger.mm0](../australVM/mm0/refinement_ledger.mm0)
  now carries one arithmetic core per clause (P1 loop count within the measure and `StepMax`, P2
  consumption counts, P3 byte ranges, P4 erasure and its telescoping, P5 enclosures inherited from
  the `au_f64_*` trusted edges, P6 `HardwareBoundsGate`'s `arena_bytes <= CompilerArena`), and
  `HardwareBoundsGate.refinement_rows_json` + `scripts/refinement-ledger-rows` produce P3 and P6
  rows end to end (`mm0/rows/`, checked by `mm0-rs`/`mm0-c`). What remains is a producer for P1,
  P2, P4 and P5.
- **`UL6`–`UL8` (Backend Composition, Why3 Self-Extension & Cross-Repo CI):** Implement
  `SourceSafe ∧ Refines ⇒ TargetSafe` transfer certificates (`clif.mm0`, `isa.mm0`, `mlir_pass.mm0`,
  `layout_certificate.mm0`, `trusted_edges.json`), close the Why3 subprocess extraction + `mm0-c` +
  optional pure-`rfl` `nanoda` round trip for all 4 compiler gates under `UL5` self-bounds, and run
  the unified 3-workspace **N1–N11** CI matrix.

---

## 5. Explicit Negative Controls & Non-Claims (`N1–N11`)

Any implementation claiming compliance with this plan **must fail verification** if it violates
any of controls **N1–N11**:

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
  `StackMax` / `StepMax` self-bounds (**tested** for `CompilerArena` in `build_gate_validation.rs`),
  and never report isolated roofline `DerivedCost` as shared link throughput when `Sharing`
  (`../Vx/src/hir/memory.rs`) is non-empty.
- **N11 — Admission of non-`±1`-commutator ladders into active `TRL-U` contracts:** Reject any
  compiler profile, `Horizon`/`LadderContract` instantiation, or Why3/MM0 witness attempting to use
  a deformed Krawtchouk commutator (`I - (2/M) N̂`) or `(M + 1)` `-M`-spike sharp-ceiling commutator
  (`I - (M+1) Π_M`, [UltrafinitistAlternativeCCR.lean](../timepiece/Book/UltrafinitistAlternativeCCR.lean))
  inside the active `TRL-U` pipeline; only the `2M`-dimensional `±1`-commutator tent algebra is
  admitted.

---

## 6. Measured Risks & Mitigations

| Risk | Observed Evidence / Mechanism | Concrete Mitigation |
| :--- | :--- | :--- |
| **Why3/Alt-Ergo non-closure on 64-bit bitwise goals (`E6002`/`E6003`)** | Measured in `UL4b`: Alt-Ergo closes arithmetic capacity/seam word obligations (`hw_emit`), while bitwise `bw_and`/`bw_not` axioms fail to close at 64 bits. | Keep the verified solver split cleanly bounded: arithmetic goals run through both Why3 and `bvcert`/`lrat`; bitwise masks run strictly through `bvcert`/`lrat` + `LratBvCheck.ml` (never silently dropped). |
| **Double state width (`2M` vs. `M+1`) and mirror fold-back (`k >= M`)** | Tent representation requires `Fin (2 * M) → ℚ` vectors (`(2*M)*sizeof(f64)` bytes) and raw `a_M† a_M` folds mirror states back to `2M - k`. | Track `(2*M)` byte footprints directly in `hwprofile.rs`/`buildgate.rs` SMEM checks (**UL4b**); statically forbid `a†a` on `k >= M` via `TentEnergyOp` / `MirrorHamiltonian` (**N6**) and contract mirror errors via `tentShiftInvert_mirror_bound`. |
| **Temporary legacy ladder drift in `usmk.rs` & tests** | *Closed 2026-12-08:* `LadderKind` is the single `Tent2M` variant, N11 admission and decode refusals are tested, and the tile fixture is `tent_2m_tile` with `tent_2m_tile_beyond_smem_fails` as its oversize control. | Any re-introduction of a second ladder variant must come with an N11 refusal path and a new `admit` case; `usmk_validation.rs` fails otherwise. |
| **Pass-to-ledger trust gap (`UL5`)** | `refinement_ledger.mm0` proves the P2/P3 arithmetic cores and P1/P2/P3/P4/P5/P6 rows now come from the build, and the pass-emission edge they depend on is recorded in [`mm0/trusted_edges.json`](../australVM/mm0/trusted_edges.json), gated by [`scripts/check-trusted-edges`](../australVM/scripts/check-trusted-edges) (paths must exist, exactly one `pass_emission` edge over `mm0/rows`, every P5 `origin` resolved against a declared bridge edge). Row completeness is now checked at the producer's edge as far as the document itself allows: every counted group a rows file reports needs its own denominator — including one reported empty — so `"loops": []` with no loop coverage, or a `coverage` object that names another group, is refused instead of read as "there were none" (31/31 selftest cases). What the file still cannot check is a producer whose *own* denominator walk was short: that one reports a smaller `visited` and every number it emits still adds up, so `UL5` remains proposed. | Keep negative controls in `RefinementCounterexamplesTest.ml` mandatory in CI until row completeness has a producer-side check. |
