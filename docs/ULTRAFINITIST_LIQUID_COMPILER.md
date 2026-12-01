# Ultrafinitist liquid compiler — implementation status

This is the status of [`PLAN_ULTRAFINITIST_LIQUID_COMPILER.md`](../PLAN_ULTRAFINITIST_LIQUID_COMPILER.md).
The plan is a multi-workspace design (`unfer`, `../australVM`, `../timepiece`);
what is implemented **in this repository** is the `U-SMK` trusted theory, the
Rust-side rational witness layer, and the gate that runs both. Everything else
in the plan's `UL0–UL8` table is still proposed and is listed below as such.

The rule the plan sets for itself applies here: writing this file claims
nothing. Each "implemented" row names the artifact and the check that fails if
it regresses.

## What is implemented

| Packet | Artifact | Check |
| :--- | :--- | :--- |
| **UL0** (in `unfer`) | [`logos/mm0/ultrafinitist_usmk.mm0`](../logos/mm0/ultrafinitist_usmk.mm0) and its `.mm1` proofs. Carriers: canonical `Q` (`num/den`, `den > 0`), bounded `B` (`|v| < 2⁶²` with the *checked* sum `bAddChecked` as the only introduction rule), enclosures `E` (`enc l h`, membership). No induction principle, no `sorry`/`native_decide`, no real/Cauchy completion, no `->`-shaped axiom. | `mm0-rs compile` + `mm0-c` on the `.mm0`; axiom audit; a **tampered** proof must be rejected. |
| **UL2** (Rust half) | [`prob_kernel/src/usmk.rs`](../prob_kernel/src/usmk.rs): `Rat` (checked `ℚ` in the carrier), `Enclosure` (ordered endpoints, `f64` admitted only here), `decide_gram` (`O(m³)` LDLᵀ PSD + rank), `GramWitness::recheck`, `gram_matrix`, `isometry_defect`. | `prob_kernel/tests/usmk_validation.rs`: rank-1 singular Gram has exact rank; indefinite/asymmetric refused; forged witness rejected; isometry defect of an orthonormal basis is exactly zero. |
| **UL3** (typing only) | `ConditionalGap::certify` → `CertifiedGap`: the three N4 preconditions (odd-sector ground record, `δ_B + 2δ_QP + δ_QQ ≤ E_tail`, square-root-free Schur `b² < a_head·d_tail` with `E_tail < Δ_cert`). `CertifiedGap` has a private constructor, so it cannot be fabricated. `LadderContract` (`Krawtchouk` / `SharpCeiling` / `Tent2M`) carries support clearance, the Mehler ceiling, and the N6 mirror-mode refusal. | Each precondition withheld refuses promotion; `Tent2M` refuses `a†a` on `mode ≥ M`; clearance overflow refused. |
| **UL4** (witness half) | `ProbVec` (exact simplex), `tv_distance`, `kl`, `entropy`, `mixture`, `pinsker_holds`; `ln_enclosure`/`ln2_enclosure` (rational Taylor bracket, no `f64::ln`). Provenance: `SupportTag`/`TransferPool` (TestSplit and unfrozen adaptation refused), basin-gated `swa_mean`, `VectorDistillTarget::certify_uncertainty`. | KL of a zero-support hostile distribution refused as `+∞`; Pinsker decided on exact `TV`; mixed basins / mean-only distillation / TestSplit leaks refused. |
| **UL2** (Why3 leg) | [`prob_kernel/src/whyml.rs`](../prob_kernel/src/whyml.rs): `trl_u_emit` turns witness values (`Rat`, `Enclosure`, `ProbVec`, `GramWitness`) into a WhyML module whose fixed theory is the `TRL-U` carrier/enclosure predicates plus four interval lemmas, and whose per-instance `goal`s are closed **integer** formulas (no real carrier, no Zarith, no transcendental SMT heuristic). `WhymlOp::Prove` runs `why3 prove -P alt-ergo` as a subprocess (`WHY3_CLI` override). | `why3 prove -P alt-ergo` discharges every goal of a valid certificate set; an inverted enclosure and a `2⁶²` rational are **not** discharged; emission is deterministic and the goal count is declared. |
| **UL4b** (schema + checks) | [`prob_kernel/src/hwprofile.rs`](../prob_kernel/src/hwprofile.rs): declarative `MachineProfile`/`HostProfile` (`within:`, `capacity`, `alignment`, `granule`, `replicas`, `scope`, `visible_from`, `dtypes`, `levels`, directional `transfers`, required provenance tags) with `E6002` (missing transfer edge), `E6003` (visibility/pointer domain), `E6009` (single-allocation capacity, undeclared space), `E6010` (peak live working set, half-open intervals), `E6029` (per-hop seam: `Bot`/`Const`/`Top` footprint, `relaxed` only inside one scope, host arrival needs the DMA wait, a chain is as strong as its weakest hop), `E6033` (register arrays: native `dtypes`, compile-time-constant in-range indices, refused rather than spilled), plus the `CompilerArena` ceiling. Shipped SKUs: [`prob_kernel/fleet_profiles/`](../prob_kernel/fleet_profiles/). | `prob_kernel/tests/hardware_bounds_validation.rs`: SIRK/PCNL buffers fit declared `HBM`/`SMEM`/`NPU_SRAM`; the host→GPU→SMEM staging seam and the NPU return seam are admitted, an unawaited/relaxed one and a `Top` arrival refused; a static register tile fits, a dynamic index and an undeclared `fp4` op are refused; oversized HBM, oversized sharp-ceiling tile, overcommitted NPU checkpoints, a 3 GiB arena, a host dereference of device memory, an unannounced hop, and scratch on a space the SKU does not have all fail with their codes. The same bounds are emitted as ground 64-bit word goals (`whyml::hw_emit`, `bv.BV64`) and re-checked by `why3 prove -P alt-ergo`: no-wrap of the granule rounding, admission `total <= cap`, and the seam's footprint order; a budget that only fits by wrapping and a tampered seam claim stay unproved. |

The transcendental discipline is the load-bearing part: `exp`/`log` never enter
as floats. `ln` is computed as `2·atanh z` in magnitudes kept on a `2⁻⁴⁸` dyadic
grid and rounded **up**, with the remainder
`|R| ≤ 3|z|^(2N+1)` (`|z| ≤ 1/3`), so the returned interval is a superset of the
true value. Interval arithmetic rounds outward onto the same grid, which is why
a KL sum of several independent series stays inside the carrier instead of
growing a new common denominator per operation.

## What is still proposed (do not mistake it for implemented)

- **UL1** — the `UltrafinitistGate` in `../australVM/lib/liquid/`, the
  `pragma Liquid_Profile(Ultrafinitist)`, and the OCaml accept/reject tests.
- **UL2 plugins** — the `decideGram` OCaml plugin extracted through
  `unfer_ocaml.drv` and loaded by `../australVM/lib/Compiler_plugin.ml`; also
  the `../australVM/lib/liquid/LiquidConstraints.ml` side of the emission.
- **UL4b remainder** — the `LratBvCheck.ml` in-compiler LRAT/BV checker, the
  `HardwareBoundsGate.ml` compiler pass, and the LRAT proofs an independent
  checker would consume. The `QF_BV` leg itself is implemented for the
  arithmetic classes (E6009/E6010/E6029) in the fragment alt-ergo actually
  decides — ground `add`/`ule`/`ult` over `bv.BV64`; the pointwise `bw_*`
  encoding of a bit-packed footprint is **not** emitted, because it does not
  close at 64 bits (measured), so no claim is made about it.
- **UL5–UL7** — MM0 preservation proofs for `Tast + TRL-U → CoreIR/CPS`,
  the `clif`/`isa`/`mlir_pass`/`layout_certificate` transfer certificates,
  `trusted_edges.json`, and the Why3 self-extension round trip.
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
re-proved as ground 64-bit word goals. It requires `mm0-rs`, `mm0-c`, `why3`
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
- No LRAT/BV checker or SMT-verdict checker is implemented, so the last clause
  of N9 ("never accept an `unsat`/`sat` verdict without the in-compiler
  checker") remains design-only here: the `TRL-U` goals are re-derived from the
  witness integers, not from a solver's claim about them.
- Why3 and Alt-Ergo are invoked as subprocesses only. Nothing in this crate
  links LGPL code (N8), and the emitted WhyML is checked with `int` arithmetic
  so the extraction path never pulls in Zarith.
