# PLAN_ULTRAFINITIST_LIQUID_COMPILER — Why3/SMT + MM0-Verified AustralVM Compiler with Ultrafinitist Liquid Types (SIRK, PCNL Ensembles & Hardware Bounds)

**Status: proposed plan (2026-11-30).** This document is a design and implementation plan only.
No new compiler pass, Why3 driver, MM0 proof artifact, Lean theorem, Rust witness emitter, or
benchmark measurement is claimed as implemented by writing this file; every `UL0–UL8` artifact
and check below is proposed until implemented and verified in CI. Both **the verified compiler
itself (its analysis passes, witness checkers, MM0/WhyML extractors, and runtime loader)** and
**every compiled AustralVM program or runtime cell (including SIRK and PCNL kernels)** must verify
ultrafinitist proofs that declared hardware bounds are respected, drawing architectural inspiration from
`../Vx/` (design patterns recorded in [ATTRIBUTION.md](ATTRIBUTION.md), with zero code vendored).

---

## Anchor References Across the Three Workspaces

- **In `unfer`:**
  [ATTRIBUTION.md](ATTRIBUTION.md) ·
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
  [whyml.rs](prob_kernel/src/whyml.rs) ·
  [verify.rs](prob_kernel/src/verify.rs) ·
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
  [TotalityCheck.ml](../australVM/lib/liquid/TotalityCheck.ml) ·
  [LiquidWhy3.ml](../australVM/lib/liquid/LiquidWhy3.ml) ·
  [LiquidConstraints.ml](../australVM/lib/liquid/LiquidConstraints.ml) ·
  [LiquidTypes.ml](../australVM/lib/liquid/LiquidTypes.ml) ·
  [LiquidParse.ml](../australVM/lib/liquid/LiquidParse.ml) ·
  [liquid_split.mm0](../australVM/mm0/liquid_split.mm0) ·
  [linearity_certificate.mm0](../australVM/mm0/linearity_certificate.mm0) ·
  [layout_certificate.mm0](../australVM/mm0/layout_certificate.mm0) ·
  [clif.mm0](../australVM/mm0/clif.mm0) ·
  [isa.mm0](../australVM/mm0/isa.mm0) ·
  [gap_certificate.mm0](../australVM/mm0/gap_certificate.mm0) ·
  [mlir_pass.mm0](../australVM/mm0/mlir_pass.mm0)
- **In `../timepiece`:**
  [ultrafinite.md](../timepiece/ultrafinite.md) ·
  [pcnl.md](../timepiece/pcnl.md) ·
  [UltrafinitistSMK.lean](../timepiece/Book/UltrafinitistSMK.lean) ·
  [ChapterKrawtchoukTail](../timepiece/BookProof/Ultrafinitism/ChapterKrawtchoukTail.lean) ·
  [ChapterDeformedCCR](../timepiece/BookProof/Ultrafinitism/ChapterDeformedCCR.lean) ·
  [ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) ·
  [ChapterGramPolyDecision](../timepiece/BookProof/Ultrafinitism/ChapterGramPolyDecision.lean) ·
  [ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean) ·
  [ChapterUltrafinitistTensor](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistTensor.lean) ·
  [ChapterUltrafinitistSirk](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean) ·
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
   discrete bitvectors in `MultiTail D M = ({-1, +1}^M)^D`
   ([ChapterUltrafinitistTensor](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistTensor.lean)),
   exact rationals `ℚ` / dyadic rationals `𝔻_{p,B}`, and bounded signed integers matching both
   `ultraMul_exact_below`
   ([ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean))
   and the `[-2^62, 2^62)` range discipline of [LIQUID.md §1.4](../australVM/docs/LIQUID.md).
   Forbidden in compiler proofs and Liquid VCs: unbounded Peano induction over arbitrary `ℕ`,
   Cauchy real completion (`ℝ` / `SolovayHilbertSpace`), unbounded-operator ESA theory, Crouzeix's
   theorem on complex domains, and unenclosed raw IEEE `f64` real-number axioms.

2. **A2 — Zero-trace finite-horizon ladder & orthogonal polynomial realizations (three compatible options):**
   All linear/polynomial Fock and quadrature computations use one of three `sorry`-free `ℚ` ladder
   algebras with `Tr([a_M, a_M†]) = 0`:
   - **(i) Krawtchouk / `BitCube M` (`(M + 1)`-dim):**
     `walsh_expansion` ([ChapterKrawtchoukTail](../timepiece/BookProof/Ultrafinitism/ChapterKrawtchoukTail.lean))
     and `[a_M, a_M†] = I - (2/M) N̂` ([ChapterDeformedCCR](../timepiece/BookProof/Ultrafinitism/ChapterDeformedCCR.lean)).
   - **(ii) Sharp-ceiling Gegenbauer→Hermite (`(M + 1)`-dim):**
     `O(1/λ)` López–Temme limit and constant-in-`M` interior CCR `[a_M, a_M†] = I - (M + 1) Π_M`
     with `a_M† a_M = N̂` ([ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) §§1–5).
   - **(iii) `2M`-dimensional mirrored-tent Gegenbauer→Hermite (`Fin (2 * M) → ℚ`):**
     symmetric weights `tentWeight M k = min (k + 1) (2M - 1 - k)` (`w_{2M-1} = 0`), bounded unit
     commutator `[a_M, a_M†] = +1` on `0 ≤ k < M` and `-1` on mirror closure modes `M ≤ k < 2M`
     (`tent_ccr_full`, `‖[a_M, a_M†]‖_op = 1`, `trace_tent_ccr_eq_zero`, `‖a_M‖_op² ≤ M`), exact
     `probHermiteQ k` match for `0 ≤ k ≤ M` (`tentPoly_eq_probHermiteQ`), monotone grade operator
     `tentNumOp` vs. fold-back `tentCreOp_tentAnnOp_mirror`, and `(1 + Mβ)⁻¹` Mehler suppression
     across `k ≥ M` (`tent_mirror_mehler_suppressed`,
     [ChapterGegenbauerCCR](../timepiece/BookProof/Ultrafinitism/ChapterGegenbauerCCR.lean) §6).

3. **A3 — Computable $O(m^3)$ rational Gram realizability (`decideGram`):**
   Every finite-channel PSD and bounded-rank matrix query `G ⪰ 0 ∧ rank(G) ≤ R` over `ℚ` reduces
   to the polynomial-time rational Schur-elimination procedure `decideGram G R`, proved sound
   (`decideGram_sound`) and complete (`decideGram_complete`) in
   [ChapterGramPolyDecision](../timepiece/BookProof/Ultrafinitism/ChapterGramPolyDecision.lean). This
   replaces doubly exponential real-closed-field decision procedures and supplies decidable quadratic /
   covariance / Gram checks where SMT nonlinear real arithmetic stalls (`Real` multiplication in
   [LIQUID.md §2.2](../australVM/docs/LIQUID.md)).

4. **A4 — Crouzeix-free rational SIRK & Schur/block certificates:**
   Shift-invert rational Krylov bounds over `ℚ` hold without complex spectral assumptions via
   [ChapterUltrafinitistSirk](../timepiece/BookProof/Ultrafinitism/ChapterUltrafinitistSirk.lean):
   `uHashimoto_shift_bound`, `uShiftInvert_opBound`, `uShiftInvert_perturbation_bound`,
   `hashimoto_shift_transfer_identity`, `uKrylov_poly_transfer`, `uSirk_error_bound`,
   `uSirk_error_bound_leaky`, `uSirk_converges_to_M_tol_log_steps`, `uSirk_isometry_decideGram`,
   `uSirk_ritz_residual_bound`, `uSirk_fullSpace_block_bound`, `uSirk_U4_schur_head_tail_margin`,
   and `uSirk_constant_ccr_U4_stopping`.

5. **A5 — Quantitative finite-horizon feasibility & rational interval enclosures:**
   Approximate deductions and finite-horizon cutoffs carry explicit quantitative bounds via
   `FiniteEffect`, `mehlerFeasEffect`, `sorites_consistency_theorem`, and `parikh_proof_chain_drift`
   ([ChapterMehlerFeasibility](../timepiece/BookProof/Ultrafinitism/ChapterMehlerFeasibility.lean)),
   while numerical floating-point results enter `TRL-U` solely through rational interval enclosures
   `[lo, hi]` carrying explicit unit roundoff (`u = 2⁻⁵³`) and backward-error margins (`c(n)·u·‖Ĝ‖`).

6. **A6 — Declarative Hardware Topology & Resource-Bounded Computation (`../Vx/` pattern):**
   Every ultrafinitist `Horizon[D, M, R, B]` is anchored to explicit finite `MachineProfile` and
   `HostProfile` declarations: an acyclic `within:` memory-space containment hierarchy with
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
| **Fixed-horizon total Austral** (`T1–T5` + bounded machine ints + fixed-length `Span[T, N]` + bounded folds + `Rat` / `Enclosure` / `ProbVec`; **no** unbounded `List[T]` or unbounded `Int * Int`) | **Yes (finite carrier)** | **Split:** Why3/Alt-Ergo SMT for discrete logic/bounds/ADTs + **`U-SMK` rational witness checkers** for Gram/SIRK/PCNL | Low-degree Mehler methods miss `parity` (`parity_low_degree_l2_error`) and single failing inputs of mass `2⁻ᴹ` (`pointInd_sq_expect`), whereas Why3 handles bit/word/split checks and `decideGram` decides PSD/rank-$R$ in $O(m^3)$. |
| **Full Total Austral Subset** (`T1–T5` with arbitrary `List[T]` under `fold`/`case` or unbounded `Int * Int`) | **No (`Π⁰₁`-complete)** | **Sound partial automation only:** Why3/Alt-Ergo + explicit invariants (no completeness claim) | Arbitrary `fold` + `case` over `List[Nat8]` expresses Post Correspondence Problem verification, and unbounded `Int` multiplication expresses Diophantine equations (MRDP). |

---

## 2. Dual-Verifier Compiler Architecture (Why3/SMT + Ultrafinitist MM0, `U-SMK` & Hardware-Bound Checking)

```text
  .aui / .aum (pragma Liquid_Profile(Ultrafinitist) + TRL-U + MemSpace contracts)
       │         ◄─── MachineProfile + HostProfile (fleet/*.vx-style SKU hierarchy + CompilerBounds)
       ▼  TypingPass (Stages.Tast)
  TotalityCheck.ml (T1–T5) + [UL1/UL4b] UltrafinitistGate.ml & HardwareBoundsGate (self-bounded ≤ CompilerArena)
       │
       ├──────────────────────────────────────────────────────┬─────────────────────────────────────┐
       ▼                                                      ▼                                     ▼
  [A] LiquidConstraints.ml → .mlw (Why3 / Alt-Ergo)      [B] U-SMK Rational Witness Generator  [C] LRAT/BV Solver Checker
      Subprocess-only via LiquidWhy3.ml / prob_kernel        • decideGram (O(m³) LDLᵀ factor)      (Vx lrat.rs / bv_check.rs pattern)
      • Int64 ∈ [-2^62, 2^62), ADT/match, span splits       • Rational SIRK / Schur / Ritz         • Independently checks every QF_BV
      • Capacity (E6009/E6010), visibility (E6003),          • Rational Taylor exp/log envelopes     seam/capacity unsat LRAT proof
        reachability (E6002), REG indexing (E6033)           • PCNL S0–S6 KL / JS / Pinsker          & sat counterexample
       │                                                      │                                     │
       └──────────────────────────────────────────────────────┴─────────────────┬───────────────────┘
                                                                                ▼  (all provers & checkers pass)
                   ultrafinitist_usmk.mm0 / .mm1  ──(mm0-rs + mm0-c)──▶ Kernel-checked `.mmb`
                   (Front-end refinement: erasure, linearity_certificate.mm0, liquid_split.mm0,
                    bounded int/enclosure preservation, AND compiler self-bounds Arena/Stack/StepMax)
                                  │
                                  ▼  Backend compositional transfer (COMPOSITION.md)
             clif.mm0 / isa.mm0 (CPU) · mlir_pass.mm0 / layout_certificate.mm0 / PARSED_WGSL.md (GPU)
             + explicit trusted_edges.json for any opaque native/driver/runtime boundary
```

Four strict engineering invariants govern this architecture:

1. **Keep Why3/Alt-Ergo subprocess-only (LGPL isolation):** Every Why3 invocation goes through
   [LiquidWhy3.ml](../australVM/lib/liquid/LiquidWhy3.ml) or [whyml.rs](prob_kernel/src/whyml.rs)
   as a subprocess (`why3 prove -P alt-ergo`, `why3 extract -D unfer_ocaml.drv`), preserving the
   licensing and missing-prover (`NoEngine ≠ Proved`) contract of [WHYML_CYCLE](docs/WHYML_CYCLE.md).
2. **Double-check `U-SMK` witnesses inside Why3 and MM0:** A heavy numerical certificate (for
   example an $m \times m$ rational Gram factorization `L, d` from `decideGram`, or rational
   upper/lower bounds for an ensemble KL/Pinsker theorem) is *synthesized* in Rust/OCaml and
   *checked* in polynomial time inside an MM0/WhyML predicate — never blindly trusted.
3. **Never trust an external solver's hardware-bound verdict without checking its proof (`../Vx/` pattern):**
   Following `../Vx/src/hir/lrat.rs` and `../Vx/src/hir/bv_check.rs`, every QF_BV / SMT hardware-bound
   verdict (capacity arithmetic, alignment, DMA range, per-seam visibility/sync state) is checked by
   an in-compiler verifier (`sat` assertions re-evaluated on concrete counterexamples; `unsat` verdicts
   bit-blasted locally and verified against their LRAT proof alongside `mm0-c`), so a solver bug
   can reject a valid program but cannot accept an unsafe hardware placement or transfer.
4. **MM0 proof composition & compiler self-boundedness (`SourceSafe ∧ Refines ⇒ TargetSafe`):**
   Follow the compositional contract of [PROOF_CHAIN.md](../australVM/docs/PROOF_CHAIN.md) and
   [COMPOSITION.md](../australVM/docs/proof/COMPOSITION.md). Lowerings into
   [clif.mm0](../australVM/mm0/clif.mm0), [isa.mm0](../australVM/mm0/isa.mm0),
   [mlir_pass.mm0](../australVM/mm0/mlir_pass.mm0),
   [layout_certificate.mm0](../australVM/mm0/layout_certificate.mm0), and
   [PARSED_WGSL.md](../australVM/docs/proof/PARSED_WGSL.md) reuse source-level safety, enclosure,
   and hardware-bound proofs while naming every unproved machine/driver edge explicitly in
   `trusted_edges.json`. Simultaneously, the compiler passes themselves satisfy `TRL-U` + MM0
   self-bounds (`CompilerArena`, `StackMax`, `StepMax`). Where optional Lean4export corroboration
   is used via [verify.rs](prob_kernel/src/verify.rs) (`nanoda_lib`), proof terms must remain
   `rfl`-reducible with zero `native_decide` ([LOGOS_MM0](docs/LOGOS_MM0.md)).

---

## 3. Ultrafinitist Liquid Type Extensions (`TRL-U`)

Extending the baseline TRL grammar in [LIQUID.md §2](../australVM/docs/LIQUID.md), **`TRL-U`** adds
ultrafinitist sorts, measures, and type-state tags tailored to rational linear algebra, SIRK spectral
enclosures, and PCNL ensemble contracts.

### 3.1 Core `TRL-U` Sorts & Transcendental Elimination Discipline

| `TRL-U` Construct | Underlying Ultrafinitist Representation | Verification Rule (Why3 / `U-SMK` / MM0) |
| :--- | :--- | :--- |
| `Rat` (`num / den`, `den > 0`) | Canonical `ℚ` pair inside horizon bound `B` | Exact rational arithmetic (`+`, `-`, `*`, safe division with `den != 0`); overflow guarded against `[-2^62, 2^62)` |
| `Enclosure[lo, hi]` | Ordered rational pair `lo <= hi` enclosing an `f64` value (`f64_to_enclosure`) | Sound interval arithmetic; `f64` values enter `TRL-U` only with explicit backward-error + roundoff margin `u = 2⁻⁵³` |
| `Horizon[D, M, R, B]` | Positive naturals parameterizing `U-SMK_{D,M,ρ,B}` | Enforces static clearance (`L_occ + deg <= M`) and ladder choice (`Krawtchouk`, `SharpCeiling`, or `Tent2M`) |
| `GramCert[m, R]` | Symmetric rational `m × m` matrix `G` + witness `(k ≤ R, d > 0, L)` | Discharged in $O(m^3)$ by `decideGram` (`decideGram_sound` / `decideGram_complete`) |
| `ProbVec[K]` | Length-`K` vector of nonnegative `Rat` (or `Enclosure`) summing to `1` | Simplex invariants `0 <= p[i]`, `sum(p) in [1 - eps, 1 + eps]` (or exact `== 1` in `ℚ`) |
| `SupportTag[s]`, `TransferPool[kind]` | Finite provenance tags (`Train`, `UnlabeledPool`, `OOD`, `TestSplit`) | Nominal subtyping guard blocking `TestSplit` leakage and unverified OOD promotion |
| `BasinId[b]`, `TargetId[h_t]`, `KernelId[h_k]` | Content-addressed identity hashes (`pcnl/src/certificate.rs`) | Static separation between parameter basins, target definitions, and Markov proposals |

**Eliminating transcendentals from the trusted axiom base:** Functions like `exp`, `log`, and
`sqrt` in SIRK/PCNL never invoke continuous analysis or SMT transcendental heuristics inside `TRL-U`.
Instead:
1. Algebraic bounds (Schur margin `b^2 < a_head * d_tail`, Cauchy–Schwarz `‖Xu - μu‖^2 ≤ ε^2`,
   squared Pinsker `2 * TV(p, q)^2 <= KL(p || q)`, and quadratic variance bounds) are rewritten into
   **square-root-free polynomial inequalities** (`uSirk_U4_schur_head_tail_margin`, `tvFin_sq_le_kl`).
2. Exponential and logarithmic quantities (`exp(-Φ)`, `H(p)`, `KL(p || q)`) are bracketed by
   rational Taylor/Padé remainder envelopes `exp_lo/exp_hi` and `log_lo/log_hi` verified at fixed
   degree in Why3 and MM0, producing conservative `Enclosure[lo, hi]` intervals.

### 3.2 Liquid Types for `../unfer/fock_sirk` & `../unfer/ode_sirk` Numerical Calculations

1. **Horizon, Support Clearance & `2M` Mirrored-Tent Safety (`ChapterGegenbauerCCR`):**
   - Contracts carry `Horizon[D, M, R, B]` and declare `LadderKind` (`Krawtchouk`, `SharpCeiling`,
     or `Tent2M`).
   - On `SharpCeiling` (`Fin (M + 1)`), iterated operators require either static support clearance
     `L_occ + deg(H) <= M` (`hermCreOp_iterate_clearance`) or a Mehler ceiling bound
     `(1 - β)^M <= 1 / (1 + M * β)` (`constant_ccr_ceiling_mehler_suppressed`).
   - On `Tent2M` (`Fin (2 * M)`), contracts statically guarantee `[a_M, a_M†] = ±I` (`tent_ccr_full`,
     `‖[a_M, a_M†]‖_op = 1`, `trace_tent_ccr_eq_zero`) and exact `probHermiteQ` agreement for
     `0 <= k <= M` (`tentPoly_eq_probHermiteQ`), while **forbidding** `a_M† a_M` from serving as a
     Hamiltonian on mirror modes `k >= M` (due to `tentCreOp_tentAnnOp_mirror` folding back to
     `2M - k`) unless replaced by monotone `tentNumOp` with interior clearance or Mehler damping
     (`tent_mirror_mehler_suppressed`).

2. **Gram Whitening & Isometry Certification (`fock_sirk/src/linalg.rs`):**
   - Krylov basis orthonormalization / whitening outputs `V` carry `GramCert[m, R]` verifying
     `Vᵀ V ≈ I` within rational residual tolerance, matching `uSirk_isometry_decideGram`.

3. **Hashimoto Shift-Invert & Rational Krylov Error Budgets (`ChapterUltrafinitistSirk`):**
   - Resolvent wrappers encode `IsLowerBounded(H, e)`, `e + γ > 0`, and shift-transfer tolerance
     `q = τ / (e + γ) < 1`, certifying:
     - `‖(H + γ I)⁻¹‖ <= (e + γ)⁻¹` (`uShiftInvert_opBound`),
     - geometric Krylov remainder `<= (2 * q^k / (1 - q)) * ‖v‖` (`uSirk_error_bound`, plus
       `(1 - q)⁻¹ * δ` for leaky seeds via `uSirk_error_bound_leaky`),
     - logarithmic stopping order `m = ⌊log₂ M⌋ + 3` (`uSirk_converges_to_M_tol_log_steps`) and
       constant-CCR U4 stopping `1 < (Δ_cert - E_tail) * M` (`uSirk_constant_ccr_U4_stopping`).

4. **Certified Ritz Enclosures & Strict Separation of Cross-Sector Gap Estimates (`fock_sirk/src/certificate.rs`):**
   - `Certificate` ([fock_sirk/src/certificate.rs](fock_sirk/src/certificate.rs)) maps directly to a
     `TRL-U` record carrying rational `Enclosure[θ - δ, θ + δ]` with
     `δ = residual + roundoff + enclosure` and `roundoff >= n^3 * 2^-53 * ‖Ĝ‖` (`h_proj_spectral_norm`).
   - Enforcing the 2026-11-10 audit in types, cross-sector assembly (`certified_mass_gap`) returns
     `ConditionalGapEstimate[lo, hi]` **only**; upgrading to `CertifiedGap[lo, hi]` requires
     three additional non-forgable preconditions checked in `TRL-U`:
     1. an explicit witness that `θᵒ₀` lies within `δᵒ` of the odd-sector ground state,
     2. full-space block decomposition `δ_B + 2*δ_QP + δ_QQ <= E_tail` (`uSirk_fullSpace_block_bound`),
     3. square-root-free Schur coercivity `b^2 < a_head * d_tail` (`uSirk_U4_schur_head_tail_margin`)
        and `E_tail < Δ_cert`.

5. **ODE SIRK & Aeneas Boundary (`ode_sirk/src/{esa,flow}.rs`, `sirk_core_model`):**
   - Polynomial/rational chart transformations in `ode_sirk` carry explicit positive denominator and
     interval-enclosure preconditions (`flow.rs`, `esa.rs`).
   - Calls into the Aeneas-extracted core model (`sirk_core_model`) retain an explicit trust tag for
     its 7 documented `f64`-body functions ([sirk_core_model/README.md](sirk_core_model/README.md)),
     bridged into `TRL-U` strictly through `Enclosure[lo, hi]` wrappers rather than `f64` equality.

### 3.3 Liquid Types for AI Model Ensembles (`../unfer/pcnl/` & `../timepiece/pcnl.md` S0–S6)

Every `TRL-U` AI-ensemble refinement maps 1-to-1 onto a landed Lean theorem in
`../timepiece/BookProof/MCMC/` (`S0–S6`) or `../timepiece/BayesianTransformer/` and its Rust
runtime counterpart in `../unfer/pcnl/src/`:

| AI Ensemble Layer | Rust Modules (`../unfer/pcnl/src/`) | Lean Theorems (`../timepiece/`) | `TRL-U` Contract & Compile-Time Rejection Rule |
| :--- | :--- | :--- | :--- |
| **Target/Kernel Identity & Pool Hygiene (D0, R15.0–R15.1)** | `certificate.rs`, `manifest.rs` | D0 / R15 provenance invariants | Distinct `TargetId`, `KernelId`, `AdaptationFrozen == true` post-burn-in, and `TransferPool` disjointness rejecting any flow from `TestSplit` or teacher outputs into evidence prefixes. |
| **Satisficing Target & Plateau Odds (S0)** | `satisficing.rs`, `ensemble.rs`, `evidence_enclosure.rs` | `SatisficingTarget.lean` (`huberSatPot_eq_zero_of_le`, `plateau_odds_bound`) | Nonnegative `L(θ) >= 0`, `τ > 0`, `κ > 0`, `0 <= α`, certified `Z_lo = p0_mass * exp_lo(-phi_sup) > 0`, valid `KneeRule` parameters, and vanishing Huber gradient inside `{L <= τ}` when `α == 0`. |
| **Prior-Refresh Doeblin, Canaries & Unadjusted Pricing (S1, S6, SG-pCNL)** | `certificate.rs`, `operator_cert.rs`, `approx_pricing.rs` | `PriorRefreshDoeblin.lean`, `GaussianProductGap.lean`, `ApproximateKernelError.lean`, `GradientNoise.lean`, `GlobalLipschitz.lean` | `MinorizationCert` enforces `0 < ω <= 1` and `c = ω * Z_lo / M`; `GaussianOperatorCert` enforces `0 < h * λ < 2` (`1 - h*λ ∈ (0, 1)`) and bias factor `1 / (1 - h*λ/2)`; `GlobalLipschitz` requires `ε > 0` for `W/(‖W‖+ε)`; `GradientNoise` tracks `((N/B + 1) M)^2`; `CanarySpectralCert` **cannot coerce** to a full-space nonlinear transformer gap (`MissingDtEstimate`). |
| **Intra-Basin SWA vs. Barriers (S2)** | `swa.rs`, `ensemble_diag.rs` | `IntraBasinSWA.lean` (`satPot_swa_le`, `swaMeanSq_le`, `relu_swap_midpoint_error`) | Averaging `θ_swa = K⁻¹ Σ θ_k` is typed over `(BasinId[b], ConvexFloorFlag[true])`: unaligned inter-basin checkpoints from distinct `BasinId`s are rejected; `OptimizerEndpoint` (e.g. constant-LR SGD `1:9` noise) is typed distinctly from `ExplicitNoiseSample` targeting `π_{τ,κ,α}`. |
| **PAC-Bayes Basin Certificates (S3)** | `certificate.rs`, `pacbayes` checks | `PacBayesBasin.lean` (`klDens_gibbs`, `klDens_conditioning`, `pacBayes_bound`) | Requires `N >= 1`, i.i.d. bounded score `b ∈ [0, 1]`, positive basin mass `P_0(A) > 0`, and mixture-KL upper enclosure `M⁻¹ Σ KL(Q_m || P_0)`. |
| **Inter-Basin Categorical & Vector Distillation (S4)** | `distill.rs`, `ensemble_diag.rs` | `PosteriorDistillation.lean` (`tvFin_sq_le_kl`, `mean_plus_minus`) | **Categorical:** `p_ens : ProbVec[K]` guarantees `KL(p_ens || q) >= 0`, Jensen–Shannon gap `H(p_ens) - mean H(p_m) >= 0`, and rational Pinsker `2 * TV^2 <= KL`. **Vector:** `VectorDistillTarget` requires both `mean` and `spread` heads with the squared-error ambiguity identity (`MeanOnlyVectorTarget` is tagged `SpreadCollapsed` and cannot certify uncertainty/coverage). OOD transfer outputs carry `SupportTag[OOD]` preventing implicit ID coverage claims. |
| **Ensemble RL Policies & Return Stability (S5)** | `rl_track.rs`, `mdp.rs`, `policy_model.rs`, `policy_readout.rs`, `constrained.rs`, `continual.rs`, `dt_subspace.rs` | `PolicyDistillationReturn.lean` (`distilled_return_bound`), `PredictiveErrorFromGap.lean` | Enforces `|V(π_ens) - V(π_stu)| <= (1/2) * R_span * H * (H + 1) * delta_tv` (`R_span >= 0`, `H >= 1`); separates `PerStepBMA` from `EpisodeDraw`, separates `OptimizationConstrained` (`constrained.rs`) from `McmcSample`, and requires prefix retention on `continual.rs` streams. |

**Retired & excluded AI surfaces:** Following [pcnl.md](../timepiece/pcnl.md) and
[EDGE0_RLCD_PLAN.md](pcnl/EDGE0_RLCD_PLAN.md), the retired **R9 / Edge0-RLCD** latent-MoE /
four-path REINFORCE U-statistic and the deprioritized **R12** signed rotation head are excluded
from `TRL-U` contracts and MM0 witness generation.

### 3.4 Hardware-Bound Liquid Types & Dual Proof Obligations (Compiled Programs & Compiler Self-Bounds, `../Vx/` Pattern)

Following the heterogeneous placement, capacity, seam, and solver-checking discipline of `../Vx/`
(`../Vx/README.md`, `../Vx/fleet/README.md`, `../Vx/src/hir/{memory,seam,lrat,bv_check}.rs`,
`../Vx/formal/memory_model/vx.cat`), `TRL-U` makes hardware limits first-class type-level
obligations for **both** compiled AustralVM workloads and the verified compiler itself.

#### 3.4.1 Declarative Machine & Host Profiles (`../Vx/fleet/README.md`, `../Vx/src/hir/memory.rs`)

- **Shared vocabulary without fabricated spaces:** Targets use a common vocabulary
  (`CPU_DRAM`, `HBM`, `L2`, `SMEM`, `REG`, `NPU_SRAM`), but each `MachineProfile` declares a
  space *only if the hardware physically possesses it* (omitting `SMEM` on an x86 target causes
  compile-time rejection of scratchpad placement rather than inventing a capacity number).
- **Hierarchy & coherence laws:** `within:` edges form a DAG where every space has positive
  `capacity`, `alignment`, `granule`, `replicas`, and `scope` (`thread`, `subgroup`, `sm`,
  `device`), `cap(child) <= cap(parent)`, `Topology` specifies `levels` (`blocks(max_lanes)`,
  `subgroups(lanes)`, `lanes`) and supported `dtypes`, and every hardware number carries an explicit
  provenance tag (`spec:`, `measured:`, or `unverified`).
- **Separate `--host` and `--machine` + roofline contention honesty:** Staging through host
  memory requires an explicit `HostProfile` (`E6014`-style refusal otherwise), extended here with
  hard `CompilerArena` and per-cell stack/heap ceilings for SafestOS and compiler execution.
  Transfer timings follow integer picosecond/cycle roofline `DerivedCost` while carrying explicit
  `Sharing` records whenever concurrent flows traverse the same link (`../Vx/src/hir/memory.rs`).

#### 3.4.2 Hardware-Bound Liquid Obligations for Compiled AustralVM Programs (SIRK, PCNL & Kernels)

| Hardware Bound Class (`../Vx/` inspiration) | `TRL-U` Obligation & Compile-Time Diagnostic | SIRK / PCNL / Runtime Concretion |
| :--- | :--- | :--- |
| **Capacity admission (`E6009`/`E6010`, `NpuDmaGate`)** | Single-allocation bytes `aligned_size(buf) <= cap(space)` and peak live working-set sum across overlapping allocations `<= cap(space)` in `Why3`/`mm0-c`. | Pins `Horizon[D, M, R, B]` to real SRAM/HBM bytes: `StateDictionary`, `m × m` Gram/whitened matrices, and `2M` tent / `(M + 1)` sharp-ceiling tiles ([GPU_PLAN.md](../australVM/docs/proof/GPU_PLAN.md), [NPU_PROFILE.md](../australVM/docs/proof/NPU_PROFILE.md)); `M` PCNL checkpoints, SWA accumulator, student weights, and `TransferPool` batches. |
| **Address-space visibility & pointer domains (`E6003`, `E6029`)** | Every `Span`/`Buffer`/`Tensor` type carries its `MemSpace`; dereferencing a space outside `Topology.visible` or passing a mismatched space pointer fails typechecking. | Prevents host SafestOS cells from dereferencing `HBM`/`NPU_SRAM` device addresses directly; preserves pointer segregation across [SOURCE_IR.md](../australVM/docs/proof/SOURCE_IR.md). |
| **Linear transfers & reachability (`E6002`)** | Moving data between memory spaces requires an explicit linear `transfer(src, dst_space)` along a declared hardware edge (including zero-cost UMA boundaries). | Enforces single-consumer linearity ([linearity_certificate.mm0](../australVM/mm0/linearity_certificate.mm0)) across host ↔ GPU ↔ NPU staging for SIRK batches and PCNL rollouts. |
| **Per-hop seam & scoped sync (`../Vx/src/hir/seam.rs`, `vx.cat`)** | Bit-packed abstract footprint state (`BOT`/`CONST`/`TOP`) + transfer sync tag (`Sync` release-acquire / DMA wait vs. `Relaxed`) checked at every hop (`QF_BV`). | Rejects reading async DMA outputs before await/fence and blocks subgroup/block/device scope mismatches ([PARSED_WGSL.md](../australVM/docs/proof/PARSED_WGSL.md)). |
| **Register indexing, bank layout & native `dtypes` (`E6033`, `layout_certificate.mm0`)** | `REG`-placed arrays require compile-time-constant indices and total footprint `<= cap(REG)`; ops must belong to `Topology.dtypes`; swizzles compose with `layout_certificate.mm0`. | Prevents register spilling into unverified local memory and blocks emulated/unsupported precisions (e.g. undeclared `fp4`/`int4` tensor ops on `sm_90`). |

#### 3.4.3 Hardware-Bound Proofs for the Verified Compiler & AustralVM Runtime Itself

To ensure the verifier and compiler cannot silently overflow stack/heap bounds or accept a buggy
solver verdict while compiling SIRK or PCNL programs:

1. **Compiler self-boundedness (`CompilerArena`, `StackMax`, `StepMax`):**
   Every compiler pass running under [Compiler_plugin.ml](../australVM/lib/Compiler_plugin.ml) or
   extracted via [WHYML_CYCLE](docs/WHYML_CYCLE.md) (`TotalityCheck`, `UltrafinitistGate`,
   `HardwareBoundsGate`, `decideGram` $O(m^3)$ checker, LRAT/BV proof checker, MM0 witness
   emitter, and SafestOS `cell` loader) carries `TRL-U` and MM0 proofs bounding:
   - peak working-set allocation `<= cap(CompilerArena)` against the declared `HostProfile`,
   - call-stack depth `<= StackMax` (statically guaranteed by T1 call-graph acyclicity + `fold`-only iteration),
   - solver/proof-checker work `<= StepMax` (bounded algebraically alongside `parikh_proof_chain_drift`).
2. **Solver-untrusted proof checking (`../Vx/src/hir/lrat.rs`, `../Vx/src/hir/bv_check.rs`):**
   The compiler treats Why3/Alt-Ergo/Z3 as untrusted oracles on hardware-bound SMT/QF_BV queries:
   `sat` results are verified by concrete assertion evaluation, and `unsat` results are verified
   by re-bit-blasting the identical SMT-LIB clauses inside the compiler and checking the LRAT proof
   (plus `mm0-c` verification of the MM0 `.mmb` proof object). Consequently, a prover bug can cause
   compilation refusal (`Unknown`/`Refused`), never a false proof of hardware safety.

---

## 4. Staged Implementation Roadmap (`UL0–UL8`)

| Packet | Scope & Target Files (Proposed) | Concrete Deliverables | Acceptance Check |
| :--- | :--- | :--- | :--- |
| **`UL0`** | `../australVM/mm0/ultrafinitist_usmk.mm0`, `unfer/logos/mm0/` | Define the minimal MM0 ultrafinitist theory (`ℚ`, `[-2^62, 2^62)` ints, finite vectors, rational enclosures, no Peano induction axiom); add theorem/axiom audit rejecting Peano induction, `sorryAx`, and `native_decide`. | `mm0-rs compile ultrafinitist_usmk.mm0` + `mm0-c` exit `0`; axiom audit passes. |
| **`UL1`** | `../australVM/lib/liquid/UltrafinitistGate.ml`, `TotalityCheck.ml`, `LiquidParse.ml` | Add `pragma Liquid_Profile(Ultrafinitist)`; enforce T1–T5 plus fixed-size carriers, concrete `Span[T, N]`, bounded fold count, and rejection of unbounded `List[T]` / unrestricted `Int * Int` in `Ultrafinitist` modules. | Negative + positive unit tests in `test/LiquidTest.ml` reject PCP-like unbounded `List` folds under `Ultrafinitist` while admitting fixed-horizon kernels. |
| **`UL2`** | `../australVM/lib/liquid/{LiquidTypes,LiquidConstraints,LiquidWhy3}.ml`, `prob_kernel/src/whyml.rs` | Extend `TRL` → `TRL-U` AST/constraints (`Rat`, `Enclosure`, `GramCert`, `ProbVec`, provenance tags); emit `.mlw` obligations for Why3/Alt-Ergo + synthesize rational `decideGram` witnesses extracted as an OCaml plugin via `unfer_ocaml.drv` + `Compiler_plugin.ml`. | Golden `.mlw` parity + `why3 prove -P alt-ergo` discharges all emitted VCs without Zarith; `decideGram` OCaml plugin loads cleanly. |
| **`UL3`** | `fock_sirk/src/{certificate,linalg}.rs`, `ode_sirk/src/{esa,flow}.rs`, `../australVM` `.aui` wrappers | Add `TRL-U` contracts for `fock_sirk`, `ode_sirk`, and `2M` mirrored-tent / sharp-ceiling ladders; wrap `f64` SIRK outputs via `Enclosure[lo, hi]` with `c(n)·u·‖Ĝ‖`; enforce `ConditionalGapEstimate` vs. `CertifiedGap` and `tentNumOp` vs. `a†a` mirror guard. | SIRK enclosure & parity suite cross-checks `ChapterUltrafinitistSirk` and `ChapterGegenbauerCCR`; unsafe `a†a` mirror Hamiltonian without clearance is rejected at compile time. |
| **`UL4`** | `pcnl/src/{certificate,satisficing,swa,distill,ensemble_diag,rl_track,manifest}.rs`, `../australVM` `.aui` wrappers | Add `TRL-U` ensemble contracts and rational witness emitters covering `S0–S6` (`SatisficingTarget`, `MinorizationCert`, `GaussianOperatorCert`, `BasinId`-gated SWA, `ProbVec` KL/JS/Pinsker, dual-head vector distillation, `distilled_return_bound`, `TransferPool` isolation). | Coupled Rust + `TRL-U` parity test aligned with `pcnl/tests/r15_parity.rs` passes; unaligned SWA, mean-only vector distill, `TestSplit` leaks, and canary-to-DT coercion all fail typechecking. |
| **`UL4b`** | `../australVM/lib/liquid/HardwareBoundsGate.ml`, `LratBvCheck.ml`, `fleet_profiles/`, `prob_kernel/src/whyml.rs` | Add `../Vx/`-inspired declarative `MachineProfile`/`HostProfile` schema (`within:`, `capacity`, `alignment`, `granule`, `dtypes`, `levels`, `transfer`, provenance tags); implement `E6002`/`E6003`/`E6009`/`E6010`/`E6029`/`E6033`, per-hop seam `QF_BV` checks, SIRK/PCNL byte-budget bindings, and an in-compiler LRAT/BV checker (`../Vx/src/hir/{lrat,bv_check}.rs` pattern). | Hardware placement negative/positive corpus passes; falsified LRAT proofs fail verification; SIRK/PCNL buffers exceeding declared `HBM`/`SMEM`/`NPU_SRAM`/`CompilerArena` fail at compile time. |
| **`UL5`** | `../australVM/mm0/ultrafinitist_usmk.{mm0,mm1}`, `linearity_certificate.mm0`, `liquid_split.mm0`; relation drafted in [UL5_REFINEMENT](docs/UL5_REFINEMENT.md) | Verify `Tast + TRL-U → CoreIR / CPS / KernelIR` preservation in MM0: totality, linear consumption, span split non-aliasing, zero-cost ghost erasure (extending `LiquidErasureTest`), rational `Enclosure` / `Int64` range invariance, and **compiler self-bounds** (`CompilerArena`, `StackMax`, `StepMax`). | `mm0-rs compile` + `mm0-c` check the generated front-end proof `.mmb`; erased CPS bytes remain identical with/without `TRL-U` pragmas; compiler-pass resource bounds discharge cleanly. |
| **`UL6`** | `../australVM/mm0/{clif,isa,mlir_pass,layout_certificate}.mm0`, `../australVM/docs/proof/COMPOSITION.md`, `trusted_edges.json` | Emit `SourceSafe ∧ Refines ⇒ TargetSafe` transfer certificates for capacity, address-space visibility, seam sync, and layout bijectivity across Cranelift (`clif.mm0`/`isa.mm0`) and GPU/NPU (`mlir_pass.mm0` / `layout_certificate.mm0` / `PARSED_WGSL.md`), recording every unverified host/GPU/driver boundary in `trusted_edges.json`. | Compositional `mm0-c` verification passes for supported IR steps; missing hardware/lowering edges fail CI unless explicitly declared in `trusted_edges.json`. |
| **`UL7`** | `prob_kernel/src/{whyml,verify}.rs`, `../australVM/lib/why3_plugin/` | Close the self-extension cycle ([WHYML_CYCLE](docs/WHYML_CYCLE.md)) for `UltrafinitistGramGate`, `SirkEnclosureGate`, `PcnlEnsembleGate`, and `HardwareBoundsGate`: `why3 prove` + `unfer_ocaml.drv` extraction + `mm0-c` proof check (+ optional `nanoda` pure-`rfl` check via `verify_export`), with the extracted plugins themselves satisfying `UL5` self-bounds. | End-to-end round-trip passes with `NoEngine` never treated as `Proved`, zero LGPL library linkage, and verified self-boundedness on every extracted plugin. |
| **`UL8`** | `scripts/`, `.github/workflows/`, `../australVM/test/` | Unified CI matrix running positive SIRK/PCNL/multi-chip builds plus mandatory-reject negative controls (N1–N10 below), including synthetic HBM/SMEM/NPU_SRAM/REG overflows, host-to-device dereferences, missing `transfer()`, unawaited async seams, missing SKU spaces (e.g. `SMEM` on x86), unverified SMT answers, and compiler arena violations. | All positive cases build green with `.mmb` + Why3 + LRAT verdicts; all negative controls abort compilation with structured diagnostics. |

---

## 5. Explicit Negative Controls & Non-Claims

Any implementation claiming compliance with this plan **must fail verification** if it violates
any of controls **N1–N10**:

- **N1 — Completeness overclaim on unbounded inputs:** Never claim ultrafinitist completeness over full
  Austral `T1–T5` modules containing unbounded `List[T]` folds (PCP) or unbounded `Int * Int`
  (MRDP); such modules are outside `UL1`'s decidable finite-carrier guarantee.
- **N2 — Mehler / low-degree substitution for bit-exact SMT:** Never replace Why3/SMT checks of
  integer overflow, parity-like logic, or rare boundary counterexamples (`pointInd_sq_expect`) with
  Mehler/spectral filtering.
- **N3 — Unenclosed raw `f64` arithmetic:** Never treat IEEE `f64` inside `fock_sirk`, `ode_sirk`,
  `sirk_core_model`, or `pcnl` as exact real arithmetic; `TRL-U` admits floats only through checked
  rational enclosures `[lo, hi]` with explicit roundoff (`c(n)·u·‖Ĝ‖`).
- **N4 — False gap or continuum promotion (`fock_sirk`):** Never promote `ConditionalGapEstimate`
  (missing odd-sector ground proof) or truncated Krylov residual decay to `CertifiedGap` or an
  infinite-volume continuum Yang–Mills mass gap without discharging `uSirk_fullSpace_block_bound` and
  `uSirk_U4_schur_head_tail_margin`.
- **N5 — Canary-to-transformer spectral promotion (`pcnl`):** Never coerce `GaussianOperatorCert`
  or `ApproxPricing` linear-Gaussian bounds into a spectral-gap certificate for nonlinear transformer
  posteriors (`MissingDtEstimate`).
- **N6 — Unsafe `2M` tent or unaligned SWA / collapsed-spread distillation:** Reject any `2M` tent
  Hamiltonian using `a†a` on mirror modes `k >= M` without clearance (`tentCreOp_tentAnnOp_mirror`),
  any `SWA` average mixing distinct `BasinId`s (`relu_swap_midpoint_error`), any mean-only vector
  distillation posing as uncertainty-calibrated (`mean_plus_minus`), and any `TestSplit` leakage
  into transfer pools.
- **N7 — Re-introducing retired R9/Edge0-RLCD or R12 rotation contracts:** Reject PRs adding
  Edge0 four-path REINFORCE U-statistics or `rotation_head` Born-likelihood goals as active
  `TRL-U` proof targets.
- **N8 — Silent backend trust or axiom/license boundary breach:** Never link LGPL Why3 libraries
  into Apache/MIT binaries, never emit `native_decide` inside `nanoda`-checked exports, and never
  hide unproved machine ISA, WGSL/SPIR-V driver, or kernel ABI edges outside `trusted_edges.json`.
- **N9 — Fabricated SKU hardware spaces or unchecked SMT verdicts (`../Vx/` pattern):** Never
  declare nonexistent spaces on a `MachineProfile` to keep SKU tables uniform (e.g., declaring
  `SMEM` on x86), never omit provenance tags (`spec:`/`measured:`/`unverified`) on hardware limits,
  and never accept an `unsat`/`sat` SMT hardware-bound verdict without running the in-compiler
  LRAT/BV witness checker (`../Vx/src/hir/{lrat,bv_check}.rs`) and/or `mm0-c`.
- **N10 — Unbounded compiler passes or unpriced link contention:** Never exempt compiler analysis
  passes, WhyML-extracted plugins, or the runtime cell loader from explicit `CompilerArena` /
  `StackMax` / `StepMax` self-bounds, and never report isolated roofline `DerivedCost` as shared
  link throughput when `Sharing` (`../Vx/src/hir/memory.rs`) is non-empty.
