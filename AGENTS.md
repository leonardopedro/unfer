# Agent Guidelines: Fock-Sirk Project

Welcome, Agent. This repository contains high-performance tools for quantum field theory (QFT) simulations using Nested Fock Spaces and Rational Krylov methods.

## Technical Architecture

Detail: **`docs/ARCHITECTURE.md`**. The rules that are easy to get wrong:

- **SIRK split-mode.** Forward sequence $w_k=(H-z_kI)w_{k-1}$ on the CPU (the branching is exponential, so it stays sparse); `StateDictionary` offloaded, Gram matrix and $H_{proj}$ formed on GPU via `candle-core`. Device: `Device::cuda_if_available(0)`.
- **CAS.** Fields $\mapsto a^\dagger+a$, momenta $\mapsto i(a^\dagger-a)$. Preserve the specified inner operator, including scalar terms. Outer vacuum annihilation follows from the right outer annihilator in `H=dΓ(h)`, not deletion of inner constants; `h+cI` changes `H` by `c N_out`. Legacy scalar-stripping compiler paths are diagnostic conventions requiring explicit model labels. Physics Hamiltonians must commute with the BRST charge. **Quartic-and-worse models MUST bypass `Expression::expand()`** and build `Operator` structures directly: $O(10^4)$ terms recurse infinitely in `distribute`.
- **LaTeX.** `mathhook` → AST → `latex.rs` → operator strings. The LALRPOP parser **requires explicit `*` or `\cdot`**; implicit multiplication by spacing is a parse error.
- **Numerics.** Inverse-free, so no $O(N^3)$ solves. $H_{proj}=W^\dagger H_{raw}W$ by eigendecomposition (whitening replaced a Cholesky that panicked on degenerate Grams); if singular, reduce $m$ or shift $z_k$. **Always** use `nalgebra`'s Padé `exp()` for reduced-system evolution or unitarity is lost.
- **GPU triage (T2.2).** `device::probe_cuda`/`best_device` emit `UK-GPU-<CODE> → <fix>`: `NO_DEVICE`, `ARCH_MISMATCH` (libcublas/libcuda vs driver — fix `LD_LIBRARY_PATH`), `LIBRARY_MISSING`, `OUT_OF_MEMORY`, `OTHER`. See `fock_sirk/examples/debug_cuda.rs`.

The complete SM path uses `exact_inner`/`sm_full` and `joint_sirk`, not the legacy forward-product algorithm above. Its canonical momentum is `p=i(a†−a)/2`, so `[q,p]=i`. The rational basis uses actual shifted solves; evolution uses the compressed bounded resolvent and the paper's function generator.
Explicit finite windows and full-action tails are reported. It supports parity-graded outer states and preserves every inner constant. See `docs/SM_FULL_IMPLEMENTATION.md` for the operator dictionary and scope.

## Maintenance Checklist

- [ ] **Attribution-gate mirror (2026-10-14)**: `scripts/check-attribution` and `scripts/workspace-root.sh` must stay byte-identical with the workspace-root copies — the workspace runner's `check-backup-sync` fails the sweep on drift, and this repo's CI runs its own copy directly, so drift stays green at the root and breaks only here (as it did when the root copy gained the `workspace-backup` exclusion and the `PLAN_*` glob: 3 unresolved claims here, 0 at the root). After editing either file at the root, re-copy it into `unfer/scripts/` and commit both sides.
- [ ] **Sibling pins (X7)**: `.github/sibling-pins` is the only place a sibling commit is written; every workflow checks siblings out through `scripts/checkout-sibling`. `scripts/check-sibling-pins` (H1.17) fails on a `ref:` that is not the row, a branch/default-branch checkout, a hardcoded SHA that disagrees, or a `checkout-sibling` name with no row; `scripts/check-sibling-pins-test` holds those bad-ref fixtures. The emthin row is the one automated bump: `scripts/probe-emthin-vt` moves it when the VT API that blocks `emthin-vt` appears upstream (`scripts/probe-emthin-vt-test` holds the offline ready/blocked/apply fixtures). Nothing looks at the upstream side, so `scripts/check-pin-drift` (`.github/workflows/pin-drift.yml`, Mondays) reports every row whose branch tip is no longer its commit; it only reports (rc 0, warning annotations + step summary) because a daily red on a sibling's push is noise — `--fail-on-drift`, or the dispatch input `fail_on_drift`, makes it a gate, and rc 2 means a malformed table or an unreachable remote, never "up to date".
- [ ] **Quadratic Ordering Check**: Preserve the specified inner constants in the physical record. Label any legacy scalar-stripping compiler convention as a comparison model and test its explicit inner shift; outer vacuum annihilation follows from enclosure.
- [ ] **LaTeX Mapping Check**: Ensure `compile_latex` correctly interprets $a_i^\dagger$ as a creation operator and $a_i$ as annihilation. Note that the `mathhook` LALRPOP parser strictly requires explicit multiplication symbols (`*` or `\cdot`) instead of implicit spacing.
- [ ] **Commutator Validation**: Ensure non-commuting operators are never reordered by the symbolic engine (avoid `.simplify()` where order matters).
- [ ] **PG/Random Start**: Adding a new `HamiltonianType` variant or changing `pauli_grover_a`/`random_start` defaults must be reflected in `QfmConfig`'s `..Default::default()` call sites (`prob_kernel/src/build.rs`, `qfm_text/src/model.rs`).
- [ ] **GPU Execution**: Run examples with `RUST_LOG=candle_core=debug` to confirm active CUDA kernel dispatch.
- [ ] **Vacuum Initialization**: `QuantumState::vacuum()` is the **outer** Fock vacuum — zero inner universes, by design (A16 corrected an earlier claim that it should itself contain one; a `{vac: 0}` entry is not canonical, since annihilation removes entries at n==1). Anything applying **inner** operators must first create one empty inner universe with `OuterBosonCreate(InnerBosonicState::vacuum())` — the pattern every inner-operator test uses (`nested_fock_algebra/src/unit_tests.rs`). `scripts/verify-invariants` gates both halves.
- [ ] **Trust annotations (S21)**: `EffectKind::{Observe, Mutate}` — `observe`-kind effects auto-apply, `mutate`-kind (and un-annotated) always queue for human approval; `uk_registry_vetted` is console-only (UK-4501 to non-hook callers) and never touches the approval lane. Adding an `effect_kinds` entry must keep `GrantSet::is_subset_of` denying Mutate→Observe relabeling.
- [ ] **Admin console (S22)**: `unfer_edge/src/admin.rs` mints the admin exactly once from `UNFER_ADMIN_PRINCIPAL` (default `operator`); hard keys (`grants`, `auth`, `storage`, `backend`) are never patchable — any new hard-config key must be added to the refuse list, and the soft config must stay byte-identical on refusal.
- [ ] **Observability hygiene (S23)**: `uk_audit_append` and `uk_report_issue` MUST run `sanitize_sensitive` (api_key/token/secret/…) before storing; `uk_report_issue` stays a no-op unless `ERROR_REPORT_BINDING` is provisioned; dot-separated owner-log lines carry `component = "kernel.audit"` and the ring is capped (`OWNER_LOG_CAPACITY` 512, drop-oldest). Any new secret-plausible field must be added to the sanitizer, or the secret-scan gate test fails.
- [ ] **Release golden gate (S23/S24)**: `unfer_data::release` manifest CIDs map every deployable artifact byte→sha256; the golden test regenerates only via `UPDATE_GOLDEN=1` — a wrong byte in a module changes the manifest and fails CI.
- [ ] **Budgets / rate limits (S25)**: metered `uk_*` symbols are denied at the loopback chokepoint with `UK-4601 RATE_LIMITED` / `UK-4602 BUDGET_EXCEEDED` + an audit entry — never a post-hoc report; a `GrantSet`/code change must keep the windowed meter (UTC-day key) as the single denial point and `uk_meter_status` read-only.
- [ ] **Sensitive forward latch (S26)**: a `sensitive: true` observation sticks to the caller set; once set, `fetch`/`agent_spawn`/`blueprint_export`/`action_submit`/`gate_approve` are refused `UK-4701 SENSITIVE_LATCHED` until an operator clears it (S22 admin seam). Any new forward-mutating symbol must be added to the latch's refuse list.
- [ ] **Credential vault (S27)**: secrets go through `uk_secret_put/get/revoke` (opaque, grant-gated, encrypted at rest via the S15 `KeyRing`); they must never serialize into a `SessionBlob` snapshot or a `.cell` blueprint — `uk_snapshot`/`uk_blueprint_export` refuse to package a live secret.
- [ ] **Capability RPC (S28)**: capabilities are minted only at the loopback chokepoint carrying the caller's grant set; a returned capability stub is re-checked against the original caller and revoked ids are refused. Keep NDJSON/std.io as a degenerate single-capability mode and the C ABI stable.
- [ ] **Lean4 proof verification (S29)**: `prob_kernel::verify::verify_export` type-checks a `lean4export` NDJSON payload with `nanoda_lib` and reduces the proofs to a boolean (`ProofReport.verified`) — the proof-irrelevance analogue of `logos::deltanet`'s unique-normal-form hash. A rejected proof is `verified: false` by default; `LeanVerifySpec::strict` turns it into a hard `UK-4801`. Malformed/oversize payloads are `UK-4802` (`ProofExportInvalid`). Any new `uk_*` symbol must be added to `EXPECTED_SYMBOLS.txt`, the generated C header, `australVM`'s `UNFER_SYMBOLS`, and the `GrantSet.kernel` namespace; any new `KernelEvent` variant must be covered by the `handles.rs` event-type matchers.
- [ ] **Ultrafinitist liquid compiler (UL0/UL2/UL4b)**: `logos/mm0/ultrafinitist_usmk.mm{0,1}` is the `U-SMK` trusted theory (`mm0-rs`+`mm0-c` checked, no induction/`sorry`/`native_decide`/real completion; the bounded carrier has only the checked sum `bAddChecked`). `prob_kernel::usmk` is the rational witness layer (`Rat`/`Enclosure`, exact `O(m³)` `decide_gram`, outward-rounded `ln`, `ConditionalGap → CertifiedGap` under N4, the N6 guards); `whyml::trl_u_emit` turns those witnesses into integer-only WhyML goals discharged by `why3 prove -P alt-ergo` **as a subprocess**; `hwprofile` is the `MachineProfile`/`HostProfile` schema with `E6002`/`E6003`/`E6009`/`E6010` and the seam/register checks `E6029`/`E6033` over `prob_kernel/fleet_profiles/`; `whyml::hw_emit` re-checks the capacity/peak/seam bounds as ground 64-bit word goals (`bv.BV64`), while `bvcert` + `lrat` re-derive **every** code's obligations as a CNF whose RUP refutation is checked from its DIMACS/LRAT **texts** (never a solver verdict) — including the `E6002`/`E6003` mask bit tests, which `hw_emit` refuses by name because `bw_*` does not close at 64 bits (`arithmetic_obligations` is the view it emits); `buildgate::gate_build` is the pass that walks SIRK/PCNL placements and refuses a plan whose derived obligations do not certify (`E6034`). `scripts/check-ultrafinitist-usmk` requires `mm0-rs`/`mm0-c`/`why3`/`alt-ergo` (no silent skip) and fails on a tampered proof/certificate or a falsified witness; the CI job pins mm0 to `a955aca` (master uses unstable `u64::bit_width`), `buildgate::HardwareBoundsGate` gates the Austral backend's emission on `logos`' own footprint walk (`logos/src/austral_codegen/hardware.rs`), so an out-of-SKU module is never emitted — `emit_for(term, lane)` adds the SIRK/PCNL step-loop **seam** paths so `E6029` runs through the emitter, and `write_certificate` writes the DIMACS/LRAT pair next to the module (`lrat_check` re-verifies it from the files, which CI does, tamper control included); `../australVM`'s `lib/HardwareBoundsGate.ml` builds the plan from its monomorphic AST and `Compiler.ml` refuses a module `gate_build` does not admit (no seam claim from that side, no OCaml LRAT checker); UL1 and UL5–UL8 remain proposed. → `docs/ULTRAFINITIST_LIQUID_COMPILER.md`
- [ ] **Cadabra2 symbolic coupling (S30)**: Cadabra2 (GPL-3.0) is a **subprocess**, never linked; `verified` is the zero-detection verdict (`H - H† = 0`); engine-dependent tests **skip** without `cadabra2-cli`. Read `docs/CADABRA2_GOTCHAS.md` before touching a `.cdb` — the `@()` four-character rule and the `unwrap` trap are not discoverable from a failure message.
- [ ] **Faris–Lavine `N` (S30f/S30i)**: every numbered CHECK in the NS/QG modules reduces to 0, and the pressure constraint is SECOND-CLASS — eliminate it, do not BRST it. → `docs/VERIFY_FARIS_LAVINE_N.md`
- [ ] **NS Koopman–von Neumann generator (S30g)**: `H = π^i(u_j u_{i,j} + q_i − ν u_{i,jj}) + h.c.`; the literal `H²` is **not** a valid `N`. → `docs/VERIFY_FARIS_LAVINE_N.md`
- [ ] **Pressure Poisson equation (S30h)**: contracting `∂_i` with the momentum equation under `div u = 0` gives `Δp = −div[(u·∇)u] + div f`. → `docs/VERIFY_FARIS_LAVINE_N.md`
- [ ] **Jordan → Einstein frame (S30j)**: this is what makes `starobinskyV` *derived* rather than defined. → `docs/VERIFY_QG_STAROBINSKY_EINSTEIN_FRAME.md`
- [ ] **Core of `N` and the lift (S30k)**: `N` ESA on a **graph core**; `dΓ(N)` is a different operator, so ESA is reproved on the lifted core. → `docs/VERIFY_FARIS_LAVINE_N.md`
- [ ] **NS/QYM inner-operator audit (S30l)**: the proof's `nsFockSpace` is `L²(ℝ^{21n})`; the audit's `ℝ^{18n}` was stale and is fixed. → `docs/VERIFY_FARIS_LAVINE_N.md`
- [ ] **Standard Model `N` (S30m)**: historical CHECK 1–28 concern the old scalar comparison; they do not certify the live `SmFarisLavine.smFlN` or the full matter Hamiltonian. The 2026-11-09c engine runs passed all 49 Faris–Lavine and 19 SMGF CHECK rows within their documented scopes; CHECK 9c remains an unevaluated side condition. The complete E1 numerical dictionary and graded joint rational solver are implemented; see `docs/SM_FULL_IMPLEMENTATION.md`. Follow `docs/SM_HAMILTONIAN_AUDIT.md` N0–N5 and `../timepiece/SM_ESA_COMPLETION_PLAN.md` P0–P8; numerical acceptance must approximate the complete Hashimoto/nested-Fock operator. → `docs/VERIFY_SM_FARIS_LAVINE.md`
- [ ] **Logos CNL→UNF (S31)**: `verified` is a confluence self-check; proof terms must stay `rfl` — `native_decide` emits terms nanoda cannot reduce. → `docs/LOGOS.md`
- [ ] **Austral↔DeltaNet↔UNF↔TED (S37)**: `ted_hash` is the content-addressable *algebraic* hash on top of `unf_hash`. The conversion check is `uk_austral_defeq` (S29-registered; witness-carrying; a completed "not equivalent" verdict is success — only an untranslatable side is UK-4805) and australVM's `Deltanet_plugin` gates constants on it. → `docs/LOGOS.md`
- [ ] **WhyML compiler-extension cycle (S36)**: Why3 (LGPL) is **subprocess-only**; `check_with_grants` is pure so tests never mutate the process env. → `docs/WHYML_CYCLE.md`
- [ ] **QED validation (S32)**: the γ↔e⁺e⁻ vertex must list positron annihilation **before** electron creation. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **QCD validation (S33)**: colour factors are computed from the SU(3) structure constants, not hard-coded; `C_F·e²` multiplies the amplitude **square**. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **QG validation (S34)**: reproduces the Planck / redshift / perihelion / deflection / GPS anchors. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **NS validation (S35)**: `u = a†+a`, `π = i(a†−a)`, `H = {π,V}` — the symmetrization carries the factor 2. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **SR/nuclear + astro/plasma (S38)**: the charge cancels in `B = pc/(qρ)`. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Physics anchors II (S39)**: the Gaussian year is **365.2568983 days**. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Gauge-fixed program validation (S40)**: distinct inner occupations of one universe merge under `scale_and_add`. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **SIRK dynamics/constraints (S41)**: field amplitude `u = a†+a` is the decaying NS observable, not `N`. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Hashimoto Theorem 4.1 bands (S42)**: rigorous but **conservative** ceilings on unitary models. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Certified numerics (S43)**: the *sharp* tier is Rayleigh–Ritz residual certificates, not the envelope. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **QYM mass gap (S44)**: measured on the **Cadabra-derived gauge-fixed** Hamiltonian, not the lattice builder; the `g²/2` reading was a lattice-electric effect. → `docs/MASS_GAP_SPEC.md`
- [ ] **Outer-vacuum ground doctrine (S45)**: the outer vacuum has zero energy identically; ground status needs `h≥0`, and a gap above the unique vacuum needs an absolute `h≥mI`, `m>0`. QG retains its full R² vielbein exponential and interactions; scalaron/base-gravity builders remain comparisons until jointly identified. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Continuous-momentum SM kernel (2026-11-24)**: `nested_fock_algebra/src/sm_momentum.rs` is the only implementation of the continuous packet kernels — it reuses `sm_full`'s `su3_structure`/`higgs_real_generator`/`SmParameters`, keeps `2π i K` and `k−l` explicit, and the `Conventions` switches exist only for the mutation controls. `docs/fixtures/sm_momentum_kernel.json` is regenerated with `cargo run -p fock_sirk --example sm_momentum_kernel`, and `fock_sirk/tests/sm_momentum_validation.rs` binds it to the live module (it is in `scripts/run-sm-full-validation`). The result is measured packet entries, not a continuum/gauge-reduction claim.
- [ ] **Momentum-space convolution (S47)**: `f⋆g[n] = Σ_m f[m]g[(n−m) mod n]` — **not** `g[(n+m)]`. → `docs/NUMERICAL_VALIDATION_GUIDE.md`
- [ ] **Transformed-operator ESA charts (S30n)**: `docs/transformed_esa_charts.cdb` certifies the symbolic half of "a singularity does not decide ESA — the variables do": reciprocal chart of `x' = x²` (CHECK 1–6), Lagrangian completed square (CHECK 7), densitized absorption `1/e = 4(∂y/∂e)²` with its factor 4 (CHECK 8–9). CHECK 5's cleared identity is `½(px²+x²p) = H` — the label must not say `2H` (it did; the numerical suite caught it). Numerical suites: `fock_sirk/tests/transformed_esa_charts_validation.rs`, `qg_half_density_stone_flow_validation.rs` (half-density unitary Jacobian + `qgR2_stone_flow`), `ns_penalty_lyapunov_validation.rs` (NS-L-C.3 penalty + Lyapunov + the lifted `dΓ(N_L) + 1`). → `docs/VERIFY_TRANSFORMED_ESA_CHARTS.md`
- [ ] **Event-sourced Session (H3)**: `Session` is a write-ahead log — each mutating op appends a typed `SessionEvent` *before* it applies, and `restore` replays with strict-monotonic-seq + bracket-balance validation. **A compaction boundary must be a settled record — never `Evolve` (tool-pairing) and never `CompactStart`**; QFM sessions cannot be compacted at all. `debug_assert_reconstructable` replays the raw log after every op, so replay must stay deterministic. New `SessionEventSpec`/`SessionOp` variants keep the version marker, restore validation and the `PROTOCOL.md` row in sync. → `docs/PROTOCOL.md`, codes UK-1006..1009
- [ ] **Replicated job commands (D14/D15)**: `unfer_consensus::jobs::{JobCommand, JOB_COMMAND_SCHEMA}` is replicated through `net.rs`'s `job_outbox` and applied by schema in `append` to the committed `JobQueue`. `JobQueue::apply` must stay side-effect free on refusal (the refusal verdict is itself replicated), and `Fence`/`FenceTable`/`JobQueue`/`JobClaim`/`JobState` must stay serde-stable because they are part of `LedgerSnapshot`. `TakeOver` advances the epoch, `Reclaim` is the explicit restart takeover, and `Settle` maps to `mark_fired` (the sink-enforcing `settle` is unchanged).
- [ ] **Certificate ledger (Plan R)**: `unfer_consensus::certs`. Four invariants — conservation on transfer, no double-spend, owner-only spend, mint-authority check — and the whole ledger is a pure function of the log. `MintAuthority::Threshold` makes minting a t-of-n Arctic/Shine check, verified identically on submit and on replay. → `docs/CONSENSUS_LEDGERS.md`
- [ ] **Unified auction (Plan R)**: clearing is a pure function of the bids (highest `price_per_unit`, ties to earliest `seq`), so every node converges on the same winner; escrow is conserving and its face value equals the bid total. → `docs/CONSENSUS_LEDGERS.md`
- [ ] **Math catastrophe bond (Plan R)**: the trigger is a nanoda proof run deterministically inside `apply_op` — no human oracle; a live bond cannot settle early and the id commits the full terms. → `docs/CONSENSUS_LEDGERS.md`
- [ ] **Bond probability market (Plan R)**: buys mint at the **post-trade** marginal price; **resolution is not a caller choice** — it is a pure function of the trigger signal, and a forged resolve is refused. → `docs/CONSENSUS_LEDGERS.md`
- [ ] **Attribution carbon credits (Plan R)**: the ledger takes the **consensus-log** seq, not the op seq, so a replayed approval keeps its badge date; badges are byte-identical across services. → `docs/CONSENSUS_LEDGERS.md`
- [ ] **Test locks (X-F7)**: `unfer_ffi`'s test mutexes are per-store, not one global lock, and one test takes them in the opposite order from the majority — so several tests are known-intermittent under parallel execution. The inventory of which test holds which lock, and the one completed store, are in `docs/TEST_LOCKS.md`. **Never reorder or merge these locks without measuring over enough runs**: two mechanical attempts already made things worse.

## Crate Layout

Per-crate detail: **`docs/ARCHITECTURE.md`**. What is load-bearing here:

- **`unfer_protocol` is the contract** six other repos speak — types, UK-#### codes,
  repair hints, the op registry (`ops.rs`), the symbol registry (`symbols.rs`), and
  the G1/G3 board + cooperation vocabulary. A change here is a change everywhere.
- **`unfer_ffi` owns the `uk_*`/`uz_*` C ABI.** Its authoritative census is the
  generated `EXPECTED_SYMBOLS*.txt` — **never a count written in prose**; the H1 gate
  fails the build if a hand-maintained number appears in this file.
- **`unfer_consensus` carries five ledgers** (`certs`, `auction`, `mathbond`,
  `mathbond_market`, `attribution`); `unfer_taler` settles them against GNU Taler.
  All must stay deterministic — same log, same root, no wall-clock or randomness in
  the state machine; the verify-invariants H1.15 gate greps production paths for
  clock/RNG reads (`signing.rs` keygen is the documented exception).
- **`unfer_edge`** is a Pingora proxy in front of `unfer_agent`; `admin.rs` is the
  S22 console. Ops: [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

**Path-dependency hazards.** A green run here says nothing about whether these
still fit — they compile against a *sibling's working tree*, which is what the
`cross-repo` CI job exists to check:

| dependent | path-deps |
|---|---|
| `unfer_consensus` | `../dynamic-arctic` (`default-features = false`) |
| `../velysterm/crates/{kernel_client,mathed_core,mathed_mini}` | `unfer_ffi`, `unfer_protocol` |
| `../australVM/safestos/cranelift` | `unfer_ffi`, `unfer_protocol`, `unfer_consensus`, `unfer_identity`, `unfer_data` **and** `../dynamic-arctic` — `unfer-kernel` on by **default** |

The australVM bridge is the most tightly coupled crate in the workspace. Siblings:
`../australVM`, `../velysterm` (also hosts the `unfer_agent` binary),
`../dynamic-arctic`, `../timepiece`. See `PROJECT_PLAN.md`.

## Resolved Limitations

Stages S1–S6 all closed (CUDA optional, Gram whitening, BRST projection,
explosion bounds, NS test, restarted Krylov) — detail:
**[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** §Resolved limitations. The
QFM star-topology findings (rank saturation, the `m ≥ 3` floor, the `λ₀` sweet
spot, anti-learning at `m = 3`, no generalization in single-mode-per-input
encoding) and the `compile_channels` `per_mode_weights` API note:
**[`docs/QFM_STAR_TOPOLOGY.md`](docs/QFM_STAR_TOPOLOGY.md)**.

## Core Dependencies
`candle-core` (GPU), `mathhook` (LaTeX), `nalgebra` (reduced subspace),
`quantrs2-symengine-pure` (symbolic AST).

---
*Note: This project targets the Millennium Prize requirements for Yang-Mills and Navier-Stokes existence by resolving dynamics over discrete Fock-basis boundaries.*
