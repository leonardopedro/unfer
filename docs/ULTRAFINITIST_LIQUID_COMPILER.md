# Ultrafinitist liquid compiler — implementation status

This is the status of [`PLAN_ULTRAFINITIST_LIQUID_COMPILER.md`](../PLAN_ULTRAFINITIST_LIQUID_COMPILER.md).
The plan is a multi-workspace design (`unfer`, `../australVM`, `../timepiece`);
what is implemented **in this repository** is the `U-SMK` trusted theory, the
Rust-side rational witness layer, and the gate that runs both; the OCaml and
`../australVM` legs are listed where they land. Everything else in the plan's
`UL0–UL8` table is still proposed and is listed below as such.

The rule the plan sets for itself applies here: writing this file claims
nothing. Each "implemented" row names the artifact and the check that fails if
it regresses.

## What is implemented

| Packet | Artifact | Check |
| :--- | :--- | :--- |
| **UL0** (in `unfer`) | [`logos/mm0/ultrafinitist_usmk.mm0`](../logos/mm0/ultrafinitist_usmk.mm0) and its `.mm1` proofs. Carriers: canonical `Q` (`num/den`, `den > 0`), bounded `B` (`|v| < 2⁶²` with the *checked* sum `bAddChecked` as the only introduction rule), enclosures `E` (`enc l h`, membership). No induction principle, no `sorry`/`native_decide`, no real/Cauchy completion, no `->`-shaped axiom. | `mm0-rs compile` + `mm0-c` on the `.mm0`; axiom audit; a **tampered** proof must be rejected. |
| **UL1** (in `../australVM`) | [`lib/liquid/UltrafinitistGate.ml`](../australVM/lib/liquid/UltrafinitistGate.ml): the finite-carrier profile a module opts into with `pragma Liquid_Profile(Ultrafinitist)`. It refuses `E6040` the two shapes the decidability split names — **UF1 (A1)** an unbounded carrier, namely the TRL `List[T]` sort or *any* declared type that reaches itself through its own slots (the rule is structural, so a recursive `Chain` is refused exactly as a recursive `List` is; `Span[T, N]`, a record of spans, and scalars are admitted), and **UF2 (A3/N1)** an unrestricted product `x * y` with both factors unknown (a literal factor is a fixed scaling and stays in). The profile is **orthogonal to the lowering lane**: `profiles` is a second vocabulary in [`lib/HardwareBoundsGate.ml`](../australVM/lib/HardwareBoundsGate.ml), only the lane half can conflict, `E6001` still refuses a name that is neither, and `Sirk` + `Ultrafinitist` is one lane and one profile. Module-level pragmas reach the typed pass through `Compiler_plugin.set_module_pragmas`; the gate runs first among `LiquidCheck`'s pre-emission gates — ahead of `dump m` and of the contract pass, since a refinement over a carrier the profile cannot state must not reach a `.mlw` — and is inert for a module that declared no profile. Loops are out of scope on purpose — iteration is budgeted by the P1 rows — so the SIRK/PCNL kernels the profile exists for are not refused for having a `while`. | `../australVM/test/ultrafinitist_gate/` (6 cases, through the real compiler): `Span[Nat8, n]` with `2 * n` compiles in the `emit` lane; the same module with a recursive `List` contract or a `Chain`-named one is refused `E6040 UF1`; `m * n` is refused `E6040 UF2`; the identical product contract with no profile declaration compiles (the inertness control); `Sirk` + `Ultrafinitist` is admitted in the `sirk` lane. Run with `dune runtest test/ultrafinitist_gate` (needs `LD_LIBRARY_PATH=$HOME/.local/lib` for the bridge). |
| **UL2** (Rust half) | [`prob_kernel/src/usmk.rs`](../prob_kernel/src/usmk.rs): `Rat` (checked `ℚ` in the carrier), `Enclosure` (ordered endpoints, `f64` admitted only here), `decide_gram` (`O(m³)` LDLᵀ PSD + rank), `GramWitness::recheck`, `gram_matrix`, `isometry_defect`. | `prob_kernel/tests/usmk_validation.rs`: rank-1 singular Gram has exact rank; indefinite/asymmetric refused; forged witness rejected; isometry defect of an orthonormal basis is exactly zero. |
| **UL3** (typing only) | `ConditionalGap::certify` → `CertifiedGap`: the three N4 preconditions (odd-sector ground record, `δ_B + 2δ_QP + δ_QQ ≤ E_tail`, square-root-free Schur `b² < a_head·d_tail` with `E_tail < Δ_cert`). `CertifiedGap` has a private constructor, so it cannot be fabricated. `LadderContract` carries support clearance, the Mehler ceiling, and the N6 mirror-mode refusal; `LadderKind` has exactly one variant (`Tent2M`), and `LadderKind::admit` / `LadderContract::admit` refuse every name that is not the `±1` tent algebra (N11). | Each precondition withheld refuses promotion; `Tent2M` refuses `a†a` on `mode ≥ M`; clearance overflow refused; `"Krawtchouk"` / `"SharpCeiling"` refused at admission and at `serde` decode. |
| **UL3** (`2M` U-SIRK parity) | [`prob_kernel/src/usmk.rs`](../prob_kernel/src/usmk.rs) mirrors `ChapterUltrafinitistSirk` §8 in exact `ℚ`: `tent_num_diag` (monotone `diag(0…2M−1)`), `tent_comm_diag`, `tent_shift_invert_diag`, `tent_shifted_prop_diag`, `tent_apply`/`vec_sq_norm`/`tent_op_bound`/`tent_op_bound_holds`, and the five theorem checkers `tent_comm_op_bound_one`, `tent_shift_invert_mirror_bound_holds` (`1/(M+γ)`), `tent_order_mehler_feasible`, `tent_u4_stopping_holds` (with `u_sirk_budget`), `tent_c6_bound_holds` (dyadic `1/6`), each backed by the exact rational pair its checker compares (`tent_comm_bound_pair`, `tent_mirror_contract_pair`, `tent_mehler_pair`, `tent_u4_stopping_pair`, `tent_c6_pair`). A violated hypothesis is an `SirkDomain` error, never a silent `false`; the same five pairs are emitted as `whyml::TrlUKind::TentBound` integer goals. The `.aui` half lives in [`../australVM/test-programs/suites/041-tent2m-aui`](../australVM/test-programs/suites/041-tent2m-aui/README.md): `fock_sirk`, `ode_sirk` and `sirk_core_model` expose no function returning a bare `Float64` — each figure crosses as a `[lo, hi]` `Enclosure` whose constructor requires `lo <= hi`, with `M >= 8`, `order <= m` and `tentDimension == 2 * m` stated on the interface. | `usmk_validation.rs`: the commutator bound is exactly 1 and holds on a vector; mirror contraction holds with equality at `k = M` and an interior vector is refused; the shifted propagator inverts `1 − τ(N̂+γ)⁻¹` exactly and `τ ≥ γ` is refused; `⌊log₂ M⌋ + 3 ≤ M` and `1 − m/M ≤ (1 − 1/M)^m` for `8 ≤ M ≤ 64`, with `M < 8` refused; `uSirkBudget(8, 6, ½, 0, 1/10) = 13/80 < Δ_cert`; the `C6` window telescopes to `≤ Σ|Ŝ(q+1) − Ŝ q| + 1/6` while an inflated solver remainder and an unpaid increment both come back `false`. |
| **UL4** (witness half) | `ProbVec` (exact simplex), `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`; `ln_enclosure`/`ln2_enclosure` (rational Taylor bracket, no `f64::ln`). Provenance: `SupportTag`/`TransferPool` (TestSplit and unfrozen adaptation refused), basin-gated `swa_mean`, `VectorDistillTarget::certify_uncertainty`. | KL of a zero-support hostile distribution refused as `+∞`; Pinsker decided on exact `TV`; mixed basins / mean-only distillation / TestSplit leaks refused. |
| **UL2** (Why3 leg) | [`prob_kernel/src/whyml.rs`](../prob_kernel/src/whyml.rs): `trl_u_emit` turns witness values (`Rat`, `Enclosure`, `ProbVec`, `GramWitness`) into a WhyML module whose fixed theory is the `TRL-U` carrier/enclosure predicates plus four interval lemmas, and whose per-instance `goal`s are closed **integer** formulas (no real carrier, no Zarith, no transcendental SMT heuristic). `WhymlOp::Prove` runs `why3 prove -P alt-ergo` as a subprocess (`WHY3_CLI` override). The §8 tent U-SIRK bounds join the same module: `TrlUKind::TentBound` states a `usmk` bound pair (`tent_comm_bound`, `tent_mirror_contract`, `tent_mehler_order`, `tent_u4_stopping`, `tent_c6_telescoping`) cross-multiplied to integers with each denominator's positivity, and the commutator bound is stated as an equality (two goals). | `why3 prove -P alt-ergo` discharges every goal of a valid certificate set, including all six tent-bound goals; an inverted enclosure, a `2⁶²` rational, and a tent bound with its two sides swapped are **not** discharged; emission is deterministic and the goal count is declared. |
| **UL2** (OCaml leg, in `../australVM`) | [`lib/liquid/GramDecide.ml`](../australVM/lib/liquid/GramDecide.ml) is the local `decideGram`: `G ⪰ 0 ∧ rank ≤ R` over exact `ℚ`, LDLᵀ, the Rust check order (empty / non-square / non-symmetric / `NotPsd at i` / `RankExceeded`) and the Rust refusal texts, with A1's carrier (`|num|, den < 2⁶²`) re-checked on every entry and pivot so a matrix the Rust `Rat` refuses is refused here rather than decided at another scale. [`lib/liquid/LiquidConstraints.ml`](../australVM/lib/liquid/LiquidConstraints.ml) states the four general `TRL-U` sorts — `trl_u_rat`, `trl_u_enclosure`, `trl_u_prob_vec`, `trl_u_gram` → `trl_u_goals`, `trl_u_mlw` — in the theory `whyml::trl_u_emit` fixes (`carrier_ok`, `enclosure_ok`, the four interval lemmas), and a `Gram` obligation is **decided before it is stated**: the constructor calls `GramDecide`, so a non-PSD matrix or an over-rank certificate never becomes a goal. | [`prob_kernel/examples/trl_u_goals.rs`](../prob_kernel/examples/trl_u_goals.rs) emits the Rust leg's goal set, pinned as `../australVM/lib/liquid/golden/trl-u-goals.txt` by `scripts/regen-goal-golden trl_u` (`--check`); [`LiquidVCTest.ml`](../australVM/test/LiquidVCTest.ml) compares the two legs goal for goal (7 cases: the sort goal set, the same goals proved under Why3, the rank-1/zero-pivot and identity decisions, the forged-witness refusal, the shape refusals, the sort domain refusals, and a non-PSD certificate refused at construction). Two planned mechanisms are deliberately not used: extraction through `unfer_ocaml.drv` (its `int` is native OCaml `int`, so three-carrier products wrap where the Rust leg's `checked_*` refuses — a wrong decision, not an error) and a `Compiler_plugin` ref (`austral_core` cannot depend on `austral_liquid` or Zarith). Reasons: `../australVM/docs/LIQUID.md` §8.5. |
| **UL4** (PCNL `.aui` + coupled R15) | [`test-programs/suites/043-pcnl-aui`](../australVM/test-programs/suites/043-pcnl-aui/README.md): four interfaces over the pcnl evidence surface — `PcnlSupport` (N6's `testSplit == 0` and `adaptationFrozen == true`; the evidence pool has **no** test-split field, so the wide pool is not its return type), `PcnlSimplex` (`ProbVec[K]`: `den > 0`, nonnegative entries, `numeratorSum == den`, plus `2·tv² <= kl`), `PcnlSwa` (`BasinId` and `Window` are different types, so an unaligned average cannot be spelled), `PcnlDistill` (`SpreadCert` vs `MeanTarget`). The four prohibitions are refusals, not runtime checks. Fixture 006 adds the remaining six modules (`PcnlSatisficing`, `PcnlEnsembleDiag`, `PcnlRlTrack`, `PcnlCertificate`, `PcnlManifest`, `PcnlContinual`) as interface/body pairs, each stating its Rust module's invariant (`α < κ` and the plateau identity; `2·tv ≤ 1` and `ECE ≤ MCE`; `β ≥ 0` and `horizon ≥ 1`; `Z_lo > 0` and only-the-proposal-changes; the FNV offset basis and the flat key order; `1 ≤ rank ≤ dim` and the std floor). | Fixture 001 and 006 compile (compile-only); 002–005 are the captured refusals — test-split leak and mean-only distillation (*different return types*), unaligned SWA (`Expected BasinId, got Window`), canary→DT (`Expected DtId, got CanaryId`). The coupled Rust leg is [`prob_kernel/tests/r15_trl_u_parity.rs`](../prob_kernel/tests/r15_trl_u_parity.rs), run by `scripts/check-ultrafinitist-usmk`: pcnl's `tv_distance` on the S2 pair must equal the `Rat(1/4)` its goal names, and alt-ergo must discharge the module. |
| **UL4b** (schema + checks) | [`prob_kernel/src/hwprofile.rs`](../prob_kernel/src/hwprofile.rs): declarative `MachineProfile`/`HostProfile` (`within:`, `capacity`, `alignment`, `granule`, `replicas`, `scope`, `visible_from`, `dtypes`, `levels`, directional `transfers`, required provenance tags) with `E6002` (missing transfer edge), `E6003` (visibility/pointer domain), `E6009` (single-allocation capacity, undeclared space), `E6010` (peak live working set, half-open intervals), `E6029` (per-hop seam: `Bot`/`Const`/`Top` footprint, `relaxed` only inside one scope, host arrival needs the DMA wait, a chain is as strong as its weakest hop), `E6033` (register arrays: native `dtypes`, compile-time-constant in-range indices, refused rather than spilled), plus the `CompilerArena` ceiling. Shipped SKUs: [`prob_kernel/fleet_profiles/`](../prob_kernel/fleet_profiles/). | `prob_kernel/tests/hardware_bounds_validation.rs`: SIRK/PCNL buffers fit declared `HBM`/`SMEM`/`NPU_SRAM`; the host→GPU→SMEM staging seam and the NPU return seam are admitted, an unawaited/relaxed one and a `Top` arrival refused; a static register tile fits, a dynamic index and an undeclared `fp4` op are refused; oversized HBM, an oversized `2M` tent tile, overcommitted NPU checkpoints, a 3 GiB arena, a host dereference of device memory, an unannounced hop, and scratch on a space the SKU does not have all fail with their codes. The same bounds are emitted as ground 64-bit word goals (`whyml::hw_emit`, `bv.BV64`) and re-checked by `why3 prove -P alt-ergo`: no-wrap of the granule rounding, admission `total <= cap`, and the seam's footprint order; a budget that only fits by wrapping and a tampered seam claim stay unproved. |

| **UL4b** (build gate) | [`prob_kernel/src/buildgate.rs`](../prob_kernel/src/buildgate.rs): the pass `gate_build` walks a whole lowering — every SIRK buffer and PCNL checkpoint with its space, addressing scope and half-open live interval, the seams values cross, the arrays kept in registers, and the compiler's own `CompilerArena` — runs the structural checks, derives the `E6002`/`E6003`/`E6009`/`E6010`/`E6029`/`E6033` obligations **from the placements**, and consumes a certificate for them. Refusals are collected, not first-error. A bound the hardware does not meet has no certificate, so the build is refused with `E6034`; a lowering that places nothing makes no claim and is admitted uncertified rather than failing on an empty goal set. | `prob_kernel/tests/build_gate_validation.rs` (13 tests): a SIRK plan and a PCNL plan are admitted; overcommitted NPU checkpoints, an oversized SMEM tile, scratch on a space the SKU lacks, an unawaited/unknown seam, a dynamic register index and an over-`CompilerArena` plan are refused with their codes; a tampered obligation set is refused `E6034`; an undeclared hop has no `E6002` edge to certify; the gate's goal count equals the two legs' derivation; the pass needs no solver; the emitted Austral is the gate's output and an out-of-SKU module produces no source. |
| **UL4b** (Austral pass) | [`prob_kernel/src/buildgate.rs`](../prob_kernel/src/buildgate.rs) `HardwareBoundsGate` is the emission entry point: [`logos/src/austral_codegen/hardware.rs`](../logos/src/austral_codegen/hardware.rs) reports the footprint the Austral backend will have — every materialized local, every `fold` accumulator with its live interval, the constructor payloads, the walk's own per-node arena (`N10`), and, for a SIRK/PCNL lane, the **stage seams its step loops cross** (`footprint_for`/`Lane`: host DRAM → HBM → L2 → SMEM and back for SIRK, host DRAM ↔ NPU SRAM for PCNL) — and the gate maps it onto the declared SKU, runs `gate_build`, and returns the emitted source **only** when the verdict admits it. `emit_for(term, lane)` is that path, so `E6029` is exercised through the emitter rather than only through a hand-built placement plan; `GatedEmission::write`/`buildgate::write_certificate` put the module's DIMACS/LRAT pair next to the emitted source. A refusal carries no source at all, so an out-of-bounds module cannot be emitted, only reported. The split exists because `logos` must not depend on `prob_kernel`; the SKU numbers stay in the declared profiles. | `buildgate` unit tests and `build_gate_validation.rs` (14 tests): an H100-fold module is emitted behind a re-checked certificate whose goals include the accumulator's `E6009` placement; a SIRK module's step loop brings the `E6029` obligation and all six `E6002` hop bits through `emit_for`; a PCNL module is refused on the H100 (no `npu_sram`) and admitted on the stick, and a SIRK module on the stick is refused (no `smem`); the same module against a one-register SKU is refused `E6009` with no source; a `CompilerArena` of 8 bytes refuses it, so the compiler is not exempt from its own bound; a constant module places nothing and is admitted without a claim; the written pair re-checks from the files and a truncated proof file is refused. `logos` unit tests: `let`/`Con`/`fold`/nested-`fold` intervals, the SIRK/PCNL seam paths, a lane with no step loop claiming none, and determinism. |
| **UL4b** (LRAT/BV certificate) | [`prob_kernel/src/bvcert.rs`](../prob_kernel/src/bvcert.rs) bit-blasts the same obligations into a CNF over `bv.BV64` (ground constants, ripple-carry `add`/`sub`, a per-bit `and` and a constant `shl` — which is what makes the `E6002`/`E6003` bit tests provable here and nowhere else — and an `ult` chain that runs least-significant bit first so the most significant difference decides) and derives a RUP refutation of their negated conjunction; [`prob_kernel/src/lrat.rs`](../prob_kernel/src/lrat.rs) is the independent checker — DIMACS + LRAT text in, verdict out, RUP only (a negative/RAT hint is refused, not ignored). `certify` self-checks every certificate before returning it, so a wrong bit-blast cannot leave the process. This is the clause of N9 the SMT legs cannot satisfy: no solver verdict is consulted. | `lrat`/`bvcert` unit tests: a RUP refutation checks, a short-of-conflict or satisfied hint is rejected, a substituted clause and a truncated CNF are rejected, RAT hints are refused, and the texts round-trip; `a_tampered_proof_is_rejected` / `a_tampered_cnf_is_rejected`; a set mask bit certifies while the adjacent clear bit does not, and `bit_of` agrees with `mask >> index` over all 64 positions; emission is deterministic (the hash is a build fingerprint). |

| **UL7b.1** (OCaml-DN half, in `unfer`) | [`logos/src/ocaml_front.rs`](../logos/src/ocaml_front.rs) is `ocaml2coreir`: a parser/lowering from `why3 extract -D unfer_ocaml.drv` OCaml to the same `CoreIR` the Austral side uses, and [`logos/src/cli/mod.rs`](../logos/src/cli/mod.rs)'s `logos iso-ocaml <a.ml> <b.aum> [--entry f] [--json]` / `--manifest pairs.json` compares the two reductions with the **checked isomorphism witness** `SourceComparison` already uses (`equivalent`, `verified`, ordered `ports`, and the `[g1, g2]` pair list — never a bare digest). Exit codes are the translation workflow's, not `iso`'s: 0 equivalent, **1 different**, 2 could not compare, so a mutated literal is distinguishable from a construct that did not run. The fragment is closed and refuses by name: `fun`/`try`/`raise`, an inexhaustive or doubly-bound `match`, a type that was not declared earlier, `/` (no `Div64`), float arithmetic, `bool list`/`float list`/nested lists, `@`, and a binder nothing reads (`_` is the explicit drop and is wired to an `Era`). A binder read more than once is **not** a refusal: a net has one wire per binder, so the front end inserts the duplicator — the second and later reads get fresh names fed by nested `CoreIR::Clone` agents, placed as deep as the uses allow (inside a following `Lam`/`Let` chain), which is the same place and the same agent as the Austral side's `clone …;` statement. A **module-level constant** (`let max : int = 262144`) is a nullary definition whose reads are inlined at link time, so the two sides agree on the literal without a constant table. Three extensions were added rather than a refusal relaxed. **The `int` list carrier**: `[]`, `[a; b]`, `h :: t` and `int list` lower to `Con(NIL_TAG, [])`/`Con(CONS_TAG, [h, t])`, the exact tags an Austral `Tag 100`/`Tag 101` spine uses, so `[Int64]` and `int list` are one term. **Bounded folds**: `let rec f … = match l with [] -> seed | h :: t -> step` is accepted only when `l` is the single consumed `int list` parameter and `step` makes exactly one self-call `f a₁ … t … aₙ` (parameters in order, list argument replaced by the tail); it is lowered to `CoreIR::Fold(λh.λacc.step[acc], seed, l)`, which is what the reducer already does (`Fold f i (Cons h t) → f h (Fold f i t)`), so the recursion depth is the list's length and general recursion is still refused — a permuted call, a second call, a non-list scrutinee or a third arm is refused with the reason. **Finite-tag declared types**: `type t = { a: int; b: bool }` and `type t = A | B of int | C of int * bool` are parsed and lowered to tags in declaration order, with a record as the single-constructor case. A projection `x.a` is a one-arm `Match` on tag 0 that keeps `a` and drops the rest (an `Era`), and `match x with A -> … | B n -> …` is the exhaustive multi-arm one, lowered to `CoreIR::Match` — `AgentKind::Match[(tag, arity)…]`, scrutinee on aux 1, arm bodies next, binders last — which the reducer's `eval_ready_matches` pass fires once the scrutinee is a constructor, splicing the payload onto the chosen arm's binders and handing that arm to the principal's consumer. Austral spells the same split as `match e with | Tag 0 -> … | Tag 1(x) -> … end`; the numbers are the wire-level constructor identity, the same convention as `Tag 100`/`Tag 101` for the list spine. **Conditionals**: `if c then a else b` lowers to `CoreIR::Ite(cond, yes, no)` — `AgentKind::Ite`, result on the principal port and `(condition, then, else)` on aux 1–3 — once `c` is a `Bool` and both arms denote one sort; the reducer's `eval_ready_ites` pass fires it (the condition is an *aux* wire, so the redex never forms principal-to-principal), handing the taken arm to the principal's consumer and wiring the other to a fresh `Era`, so the discarded arm is genuinely erased rather than left as an unread net. Austral spells the same branch as `if c then a else b`, which keeps the two sides comparable instead of one-sided. A module definition the fragment cannot lower is **not dropped**: it is not in scope, so a call to it is refused by name, and the report lists it under `not_lowered` with its construct (`try` in the gate's synthetic control; the anchor below no longer has one). Ports must agree sort for sort (`int`↔`Int64`, `bool`↔`Bool`, `float`↔`Float64`, `int list`↔`[Int64]`), which is `UL7b.2`'s A1 alignment made checkable at the comparison; the *range* postconditions it also asks for are checked by `../australVM/scripts/check-why3-a1-range` (row below). | [`logos/testdata/ocaml_iso/`](../logos/testdata/ocaml_iso/pairs.json) and its unit tests: a positive pair (`add`, `answer`) is equivalent with a witness; a **declared mismatch** (`sub` vs `y - x`) is reported different and the manifest still passes; a **one-literal mutation** of the Austral side is different with exit 1; a **swapped argument call site** (`h(p1, p0)`, callee and parameter names byte-identical) is different while the in-order call is equivalent; a port-sort disagreement and an out-of-fragment source are exit 2 with the reason, the latter naming the construct. `scripts/check-ultrafinitist-usmk` §7 runs `cargo test -p logos --lib 'ocaml_front::'`, `'iso_ocaml_tests::'`, the pinned manifest through the binary, and requires the swapped pair to exit exactly 1. Measured against the real extraction `../australVM/lib/authorize_gate.ml` (byte-compared with the fixture copy): `authorize` **compares equivalent with a witness** to [`AuthorizeGate.aum`](../logos/testdata/ocaml_iso/AuthorizeGate.aum) (`p0:[Int64], p1:[Int64], result:Bool`), `AuthorizeGateOr.aum` (the step's `and` → `or`, a gate that admits a missing grant) is the anchor's declared mismatch and exits 1, and `gate_verdict` (`if authorize grants required then 0 else 1`) **also compares equivalent with a witness** through the `Ite` agent (`result:Int64`), with `not_lowered` empty — a unit test pins the erased-arm behaviour (a literal condition picks its arm and leaves no live `Ite`/`Era`). The tag-side anchor [`tag_gate.ml`](../logos/testdata/ocaml_iso/tag_gate.ml) against [`TagGate.aum`](../logos/testdata/ocaml_iso/TagGate.aum) pins the other agent: `buffer_size` (a record projection that drops a field) and `verdict_code` (a two-arm variant split) both compare equivalent with a witness, and an applied split evaluates rather than staying stuck (`translate::tests::an_applied_match_reduces_to_the_selected_arm`). The second pinned extraction [`npu_dma_gate.ml`](../logos/testdata/ocaml_iso/npu_dma_gate.ml) (byte-compared with `../australVM/lib/npu_dma_gate.ml`) against [`NpuDmaGate.aum`](../logos/testdata/ocaml_iso/NpuDmaGate.aum) adds the two constructs that used to be refusals: `max_npu_sram` is a module-level constant (inlined to `262144` on both sides) and `buf.offset` is projected **twice**, which is the inserted `Clone` on the record (`dma_ok`: `p0:npu_buffer, p1:Int64, result:Bool`; `dma_verdict`: `p0:Int64, p1:Int64, result:Int64`), both equivalent with identical UNF hashes and empty `not_lowered`; [`NpuDmaGateMutant.aum`](../logos/testdata/ocaml_iso/NpuDmaGateMutant.aum) swaps which record field the second copy projects, and shifts the subtraction's constant by one, and both are **different** (exit 1) rather than "could not compare" — so the projection and the literal are load-bearing. |
| **UL7b.2 / UL7b.4** (A1 band, anchor ledger entry, in `../australVM`) | [`lib/why3_plugin/a1_no_wrap.mlw`](../australVM/lib/why3_plugin/a1_no_wrap.mlw) is the A1 no-wrap contract template: `a1_bound = 4611686018427387904` (2⁶², written out because the check requires that literal), `predicate in_band (v: int) = - a1_bound < v < a1_bound`, and the two facts that survive — negation preserves the band, and one addition of two in-band values stays inside a signed 64-bit word (`add_headroom`); `+` is *not* closed on the band, so a spec that adds must carry the sum's band as a caller `requires`. [`scripts/check-why3-a1-range`](../australVM/scripts/check-why3-a1-range) refuses, per `.mlw` in `lib/why3_plugin/`: no band declaration once the spec does integer arithmetic, a bound written as anything but 2⁶², an `in_band` that is not the strict band, an arithmetic operand not named in a `requires { in_band <operand> }`, and an `int` result with no `ensures { in_band result }`; it re-proves every listed spec with `why3 prove -P alt-ergo` (a missing `why3` is reported as a gap, not a pass) and self-tests five refusals and three accepted shapes. [`npu_dma_gate.mlw`](../australVM/lib/why3_plugin/npu_dma_gate.mlw) is the measured case it was written for: the spec did not parse under Why3 1.8.2 (`val constant` with an uppercase name), and its `offset + bytes <= max_npu_sram` is silent about the 63-bit wrap; it now proves `Valid` with `in_band` on both operands and the sum, and [`lib/npu_dma_gate.ml`](../australVM/lib/npu_dma_gate.ml) **is** that extraction — [`scripts/check-why3-extraction-pins`](../australVM/scripts/check-why3-extraction-pins) re-derives each pinned `.ml` from its `.mlw` and requires byte-identity, so a hand-edited extraction cannot drift back to a hand-hardened variant. The third `UL7b.4` port is the UL3b `CrtFrame` contract: [`lib/why3_plugin/crt_frame.mlw`](../australVM/lib/why3_plugin/crt_frame.mlw) states `crt_rounding_ok` (the cross-multiplied margin `2·S·q + den < P·den`), `crt_divisibility_ok` (`den·quotient = scale` — divisibility named by the quotient it has to be, so nothing divides), `crt_rank_budget_ok` (`m <= F₀·S`) and `crt_verdict`; each `.aui` sign condition stays a `requires`, because a body that re-tested it would read two binders twice and the fragment lowers one duplicated binder per function. [`lib/crt_frame.ml`](../australVM/lib/crt_frame.ml) is its byte-for-byte extraction, compared to [`CrtFrame.aum`](logos/testdata/ocaml_iso/CrtFrame.aum) at both pinned entries and pinned in [`mm0/fixtures/crt_frame.ocaml_iso.json`](../australVM/mm0/fixtures/crt_frame.ocaml_iso.json). The N13.4 ledger entry is [`mm0/trusted_edges.json`](../australVM/mm0/trusted_edges.json) `ul7b.ocaml_dn_translation` (kind `driver`, producers `ocaml_front.rs`/`translate.rs`/`deltanet/compiler.rs`), pinned to [`mm0/fixtures/authorize_gate.ocaml_iso.json`](../australVM/mm0/fixtures/authorize_gate.ocaml_iso.json) and replayed by [`scripts/check-ocaml-anchor`](../australVM/scripts/check-ocaml-anchor). | `scripts/check-why3-a1-range --selftest` (5/5 refused, 3/3 accepted) and the tree's four specs pass with all proof goals `Valid`; `scripts/check-ocaml-anchor` requires both pinned entries field by field (`equivalent`, `verified`, ports, both UNF hashes, the witness pair list, `not_lowered`), four controls that must be **differences** (an OCaml seed literal, an Austral seed literal, the declared mismatch, and the branches swapped in the extraction) and the out-of-fragment refusal at exit 2 on a synthetic module that still has one; the second anchor is pinned beside it in [`mm0/fixtures/npu_dma_gate.ocaml_iso.json`](../australVM/mm0/fixtures/npu_dma_gate.ocaml_iso.json) — [`lib/npu_dma_gate.ml`](../australVM/lib/npu_dma_gate.ml) against `NpuDmaGate.aum`, both entries field by field *and* by normal form (`sym_expr_ml`/`sym_expr_austral`, so the inlined `262144` and the duplicator carrying the second `buf.offset` read are visible in the pin), with four controls of its own: the mutant module (`size` for `offset`, `262145` for the SRAM size) is a difference on both entries, and a mutated SRAM constant and a replaced second read on the OCaml side are differences too — each exit 1, never a refusal; `scripts/check-trusted-edges` (4 edges, 18/18 selftest refusals) and its `selftest` accept the new entry. `scripts/check-ultrafinitist-usmk` §7 runs all three scripts (`check-ocaml-anchor`, `check-why3-a1-range`, `check-why3-extraction-pins`, 3/3 pins byte-identical), compares the conditional entry and both declared mismatches through the binary, and its `cmp` keeps the fixture copy of the extraction equal to `../australVM/lib/authorize_gate.ml`. |

The transcendental discipline is the load-bearing part: `exp`/`log` never enter
as floats. `ln` is computed as `2·atanh z` in magnitudes kept on a `2⁻⁴⁸` dyadic
grid and rounded **up**, with the remainder
`|R| ≤ 3|z|^(2N+1)` (`|z| ≤ 1/3`), so the returned interval is a superset of the
true value. Interval arithmetic rounds outward onto the same grid, which is why
a KL sum of several independent series stays inside the carrier instead of
growing a new common denominator per operation.

## What is still proposed (do not mistake it for implemented)

- **UL4b remainder** — `../australVM` runs the pass end to end.
  `lib/HardwareBoundsGate.ml` walks the monomorphic AST (locals, parameters,
  temporaries, the pass arena) and reports the loops it lowered as steps;
  `AUSTRAL_HW_LANE` declares the lowering lane (`emit` by default, or
  `standalone`/`sirk`/`pcnl`), and
  `safestos/cranelift/src/hardware_gate.rs` appends
  `prob_kernel::buildgate::lane_seams` for it — so the hops are this
  repository's derivation through `logos::…::seam_paths` rather than a second
  transcription, and `E6029` refuses a PCNL build on the H100 through the
  compiler's own path. The pair is written into a per-process directory (so
  parallel compilers cannot truncate it) and re-checked **in process** by
  `lib/LratBvCheck.ml`, an OCaml RUP checker with `lrat::verify_text`'s
  semantics: the compiler does not take its writer's word and needs no
  external `lrat_check`. The lane is the module's own declaration
  (`pragma Liquid_Profile(<lane>)`, UL1) with `AUSTRAL_HW_LANE` as the fallback.
  `E6033` is now reachable from Austral source, and what is left is pinned
  rather than argued. Keeping a static tile in registers is design (a): one
  recognizer (`RegTile`) accepts a buffer the function allocates with a literal
  count and touches only at literal indices, the CPS lowering turns it into
  `length` variables instead of a heap buffer, and the walk reports the same
  description as a `registers` entry. The surface that was missing is a raw
  pointer index: `a[k]` on an `Address[T]`/`Pointer[T]` (or a reference to one)
  types and lowers **only** in a module that declared `pragma Unsafe_Module;` —
  the index is unchecked, so the gate is the module's own kind (and
  `ImportResolution` already keeps pointer types out of safe modules, so the
  index check is the inner lock). A read yields a reference to the element, not
  its value, because `DesugarPaths` rewrites `p[k]` as `*(p[k])`: the load is the
  node the desugarer inserted, and the C backend's `au_array_index` cast expects
  the same shape. `Pointer` is the read-only half of the buffer protocol, so a
  store through one is a type error, not an unchecked write. The lowering emits
  `p + k·sizeof T` (the address `Memory.positiveOffset` computes) and resolves the
  borrow temporary the desugarer binds, so a write to a recognized tile reaches
  its element register; both anchor shapes are recognized (a `let` hoists its
  initialiser into a temporary, a `var` keeps the embed inline).
  **Measured**, in `../australVM/test/CpsLoopLoweringTest.ml`: the source buffer
  `@embed(Address[Float64], "au_calloc($1, $2)", sizeof(Float64), 4)` written at
  literals 0 and 3 is claimed as
  `{"name":"reg t","dtype":"f64","len":4,"indices":[0,3]}`, lowers with no
  allocation at all, and the JIT executes it to `1.5 + 2.5 = 4.0` out of the
  elements. A buffer from `Memory.allocateBuffer` is claimed the same way. The
  anchor there is a **call**, not an embed: `var t := allocateBuffer(4)` lowers
  to `t = monomorph_(Id.MonoId n)(4)` and the `au_calloc` sits in the callee, so
  the recognizer identifies the allocator by its shape — one `MReturn`, the
  `au_calloc` embed, and the embed's count its own parameter
  (`RegTile.allocators_of_decls`; the mono id itself is opaque). A call to it
  with a literal count is the tile's anchor, the CPS drops the call, and the JIT
  runs the same fixture to the same `4.0`
  (`test_a_source_allocator_buffer_is_a_register_tile`,
  `test_a_source_allocator_tile_executes`). What still makes no claim is a
  buffer whose count is dynamic, one that escapes (any use that is not a
  constant index refuses the whole tile), and a callee that is not that shape — a
  fixed-size allocator or a wrapper with two returns grants nothing.
- **Bitwise goals in the Why3 leg** — `E6002`/`E6003` are the bit test
  `mask & (1 << index)`. The certificate leg bit-blasts them (per-bit `and`, a
  constant shift as a wire rename), but the Why3 leg refuses them by name
  (`hw_emit`, `arithmetic_obligations` is the view it can emit): the pointwise
  `bw_and`/`bw_not` axioms do not close at 64 bits (measured). So each code is
  proven by the leg that can prove it, and neither leg silently drops one.
- **UL7b remainder** — the rest of the Why3-OCaml ↔ AustralVM bridge. Landed:
  the front end and the comparison (`UL7b.1`), now with the `int` list carrier
  and bounded folds; the A1 no-wrap contract template and its checker
  (`UL7b.2`); the `authorize_gate` anchor compared against the real pinned
  extraction, with its declared mismatch (`UL7b.4`, first of the anchor ports),
  and the second port beside it — `npu_dma_gate`'s `dma_ok` and `dma_verdict`
  entries compared against `lib/npu_dma_gate.ml` under their own fixture, whose
  extra fields carry the normal form itself, so the inlined constant and the
  duplicator's placement are compared rather than only hashed; and the third —
  the UL3b `CrtFrame` margin, the cross-multiplied `2·S·q + den < P·den` that
  `SirkCrt.aui` states, compared against `lib/crt_frame.ml`; it is the first
  port whose body is a *product*, so its fixture pins three products and the
  single duplicator rather than a subtraction; and the translators' ledger
  entry (N13.4). **Not** implemented: the untrusted
  LLM synthesis-verify loop and its `avm-pkg` derivations keyed by the verified
  net digest (`UL7b.3`); the remaining anchor ports — `Tent2M`, `decideGram`
  and the PCNL witness checks — which are not ported yet; and the
  linearity/`MemSpace` claims `UL7b` explicitly does not make. (A module whose
  entry branches is no longer among the reasons: the reducer's `Ite` agent
  lowered the conditional, which is what makes `gate_verdict` a compared entry.)
  The `npu_dma_gate.mlw` ⇄ `lib/npu_dma_gate.ml` pin is an **extraction**, not a
  hand-hardened variant: `scripts/check-why3-a1-range` proves the *spec* sound
  under the band, and `scripts/check-why3-extraction-pins` re-extracts the
  module with `why3 extract -D unfer_ocaml.drv` and requires byte-identity with
  the linked `.ml`, exactly as `cps_gate.mlw` ⇄ `lib/Cps_gate.ml` is compared
  (measured 3/3 pins byte-identical, every goal `Valid`).
- **UL5–UL7** — MM0 preservation proofs for `Tast + TRL-U → CoreIR/CPS`,
  the `clif`/`isa`/`mlir_pass`/`layout_certificate` transfer certificates,
  `trusted_edges.json`, and the Why3 self-extension round trip.   One UL5 clause
  is measured already: a declared lane is free at codegen (`Liquid_Profile`
  reaches the hardware gate, which is where it is read, and two builds of one
  program that differ only in the declaration emit identical CPS bytes). The
  refinement relation is now **drafted** — [`UL5_REFINEMENT.md`](UL5_REFINEMENT.md)
  defines the encoding `⌜·⌝`, the ghost class, the state relation `σ_s ≈ σ_t`,
  and states the six clauses (totality, linear consumption, span-split
  non-aliasing, ghost erasure, `Enclosure`/`Int64` range invariance, compiler
  self-bounds) plus the placement claim as the `reg` case of the same relation.
  It is **proposed**, not verified: it names the one thing the existing
  certificates cannot supply (the link from a source consumption to the CPS
  release edge, and the byte-range address lemma `p + k·sizeof T`), names the
  refinement-ledger rows MM0 checks (produced into `../australVM/mm0/rows` and
  re-checked by `mm0-rs`/`mm0-c`), and lists the counterexample per clause
  that has to exist before any of it is a claim.
- **UL8** — the CI matrix (positive builds + N1–N10 negative controls) across
  the three workspaces.

The `.mm0` theory is a *fragment*: it says what the rational, bounded-integer
and enclosure language is and what its checked-sum rule is. It does not contain
the compiler's refinement relation; that is UL5, and until it exists no
compiler-correctness claim is made here.

## The one command

```sh
bash scripts/check-ultrafinitist-usmk
```

It (1) audits the MM0 text for forbidden constructs, (2) compiles the `.mm1`
with `mm0-rs` and re-checks the `.mm0` with `mm0-c` (plus a tampered proof that
must fail), (3) runs the `usmk` witness tests, (4) emits the `TRL-U` obligations
and discharges them with `why3 prove -P alt-ergo` (tests that also require the
falsified witnesses to stay unproved), and (5) runs the `hwprofile` schema tests,
the SIRK/PCNL hardware-bound corpus, and the `E6009`/`E6010`/`E6029` obligations
re-proved as ground 64-bit word goals. Section (6) then runs the build gate and
the certificate leg — `lrat` and `bvcert` derive and re-check the refutations
from text, and `buildgate` admits only the placement plans whose obligations
certify. Section (7) re-checks the UL7b front end and the `logos iso-ocaml`
comparison over its pinned pairs, including the requirement that the
swapped-argument pair exits 1 rather than 2; it then replays the
`authorize_gate` anchor against the pinned extraction in `../australVM` (and
runs that repository's own N13.4 replay and A1 band check when they are
present). It requires `mm0-rs`, `mm0-c`, `why3`
and `alt-ergo` (a missing tool fails the gate rather than skipping) and honours
`MM0_RS`, `MM0_C`, `WHY3_CLI` and `CARGO`. `scripts/verify-invariants` runs it
when the toolchain is present and reports an explained `[gap]` otherwise; the
`ultrafinitist-usmk` CI job installs the toolchain and runs it for real.

## Non-claims

- No completeness claim over unbounded `List[T]` folds or `Int * Int`
  (N1): `U-SMK` is a finite-carrier profile, and the `.mm0` has no induction
  principle to extend.
- Nothing here certifies an infinite-volume continuum gap (N4): the
  `CertifiedGap` type is a *typing* of the local gap, and the plan's
  full-space/Schur obligations are checked as rational inequalities on
  supplied numbers, not derived from a solve.
- The MM0 theory's consistency is argued by exhibiting the standard model in
  the file's comments, exactly as `logos/mm0/logos_math.mm0` does; it is not
  proved inside MM0.
- The hardware profiles are *declarations*: the gate checks declared numbers
  against declared placements, and does not measure the hardware. `E6002`
  enforces that a transfer has a declared edge, not that the edge is fast.
- The LRAT checker is the **RUP fragment only**: a RAT (negative-hint) step is
  refused rather than skipped, and no DRAT/FRAT input is accepted. Nothing here
  reads a solver's proof output, so a solver's `unsat` line is still never what
  a bound rests on: the certificate is derived in-process from the goal and
  re-checked from its own two texts (`bvcert` + `lrat`), and the `why3` legs are
  a separate cross-check whose verdict is quoted as a verdict. The pair is also
  a build artifact: `gated_emission` writes `<module>.<lane>.cnf`/`.lrat` next to
  the emitted source and `lrat_check` re-verifies them from the files alone.
- `bvcert` covers ground 64-bit `add`/`sub` and the unsigned comparisons. It has
  no multiplication, no bitwise op and no memory model, so it certifies the
  arithmetic of `E6009`/`E6010`/`E6029` and nothing else.
- Why3 and Alt-Ergo are invoked as subprocesses only. Nothing in this crate
  links LGPL code (N8), and the emitted WhyML is checked with `int` arithmetic
  so the extraction path never pulls in Zarith.
