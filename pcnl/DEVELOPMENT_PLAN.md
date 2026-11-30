# pcnl development plan — R15: distillation generalization, categorical KL, shell geometry, and transformer RL

Current work order: **2026-11-30 (R15)**. Read the active specification **R15** in
[RESEARCH_PLAN.md](RESEARCH_PLAN.md), the executed R14 record in
[PCNL_STATUS.md](../docs/PCNL_STATUS.md) §R14 and
[logs/pcnl_r14_gates/README.md](../logs/pcnl_r14_gates/README.md), the P6 written review in
[PCNL_P6_REVIEW.md](../docs/PCNL_P6_REVIEW.md), the landed Lean 4 suite **S0–S6** in
[timepiece/pcnl.md](../../timepiece/pcnl.md), and the conceptual syntheses in
[aligned-deep-learning.md](../../test/the-program/aligned-deep-learning.md) and
[ngpt.md](../../test/unfer/ngpt.md). This is a plan; no R15 code, tests, experiments, or
new Lean proofs are claimed by writing it. All `R15.0–R15.6` artifacts below are proposed
until implemented and recorded.

## Present Project State & Track Disposition (2026-11-30)

| Track / Modules | Status (`42ceeed` / `6961d7c` / `ba734fa`) | Disposition in active plan |
|---|---|---|
| **R15 (`R15.0–R15.6`)** | **Active (proposed 2026-11-30)** | Close the P4(a) vector distillation generalization/coverage gap (`0.388 → ~0.090` RMSE, `0.178 → ≥0.80` cov), execute P4(b) categorical sequence KL, build subspace-preconditioned hit-and-run for curved shells, scale `H = 2` return-aware RL to `src/policy_model.rs`, run binding shift streams, and pin Lean `S0–S6` parity. |
| **R14 (`P0–P7`)** (`src/{satisficing,swa,ensemble,ensemble_diag,distill,rl_track,constrained}.rs`, `tests/r14.rs`, 12 `r14_*.rs` examples, `scripts/check-pcnl-r14-gates`) | **Executed & CI-gated (2026-11-27..30)** | `P0–P3` (21/21 tests), `P1` quadrature (PASS), `P4(a)` declared ID/OOD/stream & serving, `P5` synthetic + `H = 2` return-aware + constrained + Edge0 stress tests executed; `P6` width heterogeneity negative (`0.778` in-region, promotion blocked); `P7` CI live (5 fast + 3 slow rows). `P4(b)` deferred to `R15.2`. |
| **Lean 4 `S0–S6`** (`timepiece` `6961d7c`: 9 new modules in `BookProof/MCMC/`, `Book/AlignedDeepLearning.lean`) | **Landed & audited (2026-11-27)** | All 9 `S0–S6` modules (`SatisficingTarget`, `PriorRefreshDoeblin`, `GaussianProductGap`, `IntraBasinSWA`, `PacBayesBasin`, `PosteriorDistillation`, `PolicyDistillationReturn`, `PredictiveErrorFromGap`, `ApproximateKernelError`) are in `BookProof.lean` and `evidence/axiom-ledger.tsv` (`246` ledger rows, `0` `sorry`, standard axioms only; `36` total `BookProof/MCMC/` modules). |
| **Conceptual Docs (`../test/`)** (`aligned-deep-learning.md`, `consciousness-entropy-learning.md`, `ngpt.md`) | **Synced (2026-11-29)** | Reworks `book.tex` aligned-sampling chapter with compute-budget priors, depth-induced redundancy, and Delétang et al. coding-efficiency reconciliation (`R15.1`/`R15.2` test out-of-sample NLL). Follow-up doc sync scheduled in `R15.6` for executed R14 numbers and landed `S0–S6`. |
| **R13** (`src/vector_model.rs`, `logs/pcnl_r13_gates/`, `scripts/check-pcnl-gates`) | Executed baseline | 34-dim readout conditional passes (`R̂ < 1.01`, `ESS >= 400`); 57k sharp Gibbs hits wall; `0.158` / `pilot-calibrated` memorization diagnosis resolved. Retained as regression gates. |
| **R8 (`D0–D6`)** (`certificate.rs`, `dim_benchmark.rs`, `approx_pricing.rs`, `linear_gaussian.rs`, `operator_cert.rs`, `evidence_enclosure.rs`, `policy_readout.rs`, `dt_subspace.rs`) | Executed mechanics | Retained as reusable verification primitives (`D0–D6` support `R15.0`–`R15.5`). |
| **R9 / Edge0-RLCD (`E0–E5`)** (`src/edge0_*.rs`, `tests/edge0_rlcd.rs`, `EDGE0_RLCD_PLAN.md`) | **Retired (2026-11-25)** | Frozen historical record; no further RLCD development (`r14_rl_edge0_*` remains frozen legacy-checkpoint stress evidence only). |
| **R0–R7, R10–R12** (`model.rs`, `sampler.rs`, `task.rs`, `mdp.rs`, `policy_model.rs`, `continual.rs`, `rotation_head.rs`) | Historical record + reusable core | `model.rs`, `sampler.rs`, `task.rs`, `mdp.rs`, `policy_model.rs`, and `continual.rs` carry directly into `R15.2`, `R15.4`, and `R15.5` (`rotation_head.rs` frozen historical). |

## R15.0 — Lean `S0–S6` parity tests and transfer-manifest upgrade

Reuse `src/{satisficing,swa,ensemble_diag,distill,rl_track,manifest}.rs` and add
proposed `tests/r15_parity.rs`:
- Pin numerical parity checks directly corresponding to the landed Lean `S0–S6` theorems in
  `timepiece` (`6961d7c`):
  - `S0` (`SatisficingTarget.lean`): `plateau_odds_bound` and `huberSatPot_eq_zero_of_le`
    across softplus and Huberized hinges;
  - `S2` (`IntraBasinSWA.lean`): `satPot_swa_le`, `swaMeanSq_le`, and
    `relu_swap_midpoint_error` barrier checks;
  - `S3` (`PacBayesBasin.lean`): `klDens_gibbs` variational identity, `klDens_conditioning`,
    and `pacBayes_bound`;
  - `S4` (`PosteriorDistillation.lean`): `tvFin_sq_le_kl`, `mean_plus_minus` variance
    collapse, and squared-error ambiguity;
  - `S5` (`PolicyDistillationReturn.lean`): `distilled_return_bound` alongside empirical
    visitation-weighted KL/TV.
- Extend `src/manifest.rs` to version distillation **transfer-pool provenance** (labeled
  train vs. unlabeled domain vs. mixup/jittered pool; test split strictly excluded) and
  **student training mode** (point-fit vs. knee-stopped vs. SWA vs. joint NLL).

**Acceptance:** `cargo test --release -p pcnl --test r15_parity` passes all parity checks;
manifest identity changes whenever transfer-pool provenance or student mode changes.

## R15.1 — Closing the P4(a) vector distillation generalization & calibration gap

Extend `src/distill.rs` and add proposed `examples/r15_distill_gap.rs` on the full 240/120
(`VectorShapes::new(768, 2)`, `57,378` parameters) split and held-out-class OOD pair:
- Implement three interventions against the `0.090` RMSE / `0.900` coverage teacher:
  1. **Unlabeled / neighborhood transfer pool:** distill $(\bar f(x), \hat s^2(x))$ on
     unlabeled domain embeddings and convex-mixup / small-noise neighborhood inputs (never
     exposing test labels or writing teacher outputs into evidence prefixes);
  2. **Moderate-entry (knee + SWA) student training:** stop student fitting at a dev
     slowdown knee or discrepancy plateau and apply intra-basin SWA to the student itself,
     preventing $T \to 0$ memorization on 240 transfer points;
  3. **Joint heteroscedastic Gaussian-NLL head + compressed width-12 evaluation:** train mean
     and log-variance jointly by Gaussian NLL, and measure **both accuracy and 90% coverage**
     for the `25,618`-parameter compressed student (`serving_bench.log`'s `5.8×–8.0×`
     speedup candidate) alongside the full `57,378`-parameter student.
- Report out-of-sample predictive NLL (coding length), RMSE, 50/80/90/95% coverage, $z^2$,
  teacher–student transfer/ID/OOD fidelity, and serving latency/memory against equal-budget
  label-trained controls.

**Acceptance:** Predeclared promotion rule: student closes the `0.388 → 0.090` RMSE gap to
within `+0.025` of the teacher on ID, achieves 90% coverage $\ge 0.80$, beats the
equal-budget label control on out-of-sample NLL (coding length), and preserves
$\ge 2.5\times$ serving speedup; negative/inconclusive arms are reported verbatim.

## R15.2 — Executing P4(b): categorical sequence transformer & real-label KL

Add proposed `examples/r15_categorical_kl.rs` reusing `src/model.rs`, `src/task.rs`,
`src/distill.rs`, and `src/ensemble_diag.rs`:
- Execute the deferred P4(b) track on both (a) nGPT-lite cosine vs. standard sequence tasks
  (`src/model.rs`, `src/task.rs`) and (b) real-label 4-class text classification (AG News
  and 20 Newsgroups frozen embeddings, replacing synthetic-teacher-only tests).
- Score the full matched-compute comparator suite (radical single, radical deep,
  knee-stopped, SGD-SWA, satisficing hit-and-run, KL-distilled student, label-trained
  student control, temperature-scaled single point), reporting held-out cross-entropy
  (coding length), Brier, ECE, Jensen–Shannon dark-knowledge gap, SWA weight-vs-output
  mean gaps, straight-line barriers, and ID/OOD teacher–student KL/TV.

**Acceptance:** Paired uncertainty intervals across $\ge 3$ seed families; every comparator
and dark-knowledge metric is reported verbatim, including any regime where temperature
scaling or label-trained controls match distillation.

## R15.3 — Curved-shell boundary-layer scaling & subspace hit-and-run

Extend `src/satisficing.rs` and `src/ensemble.rs` with proposed
`examples/r15_shell_geometry.rs`:
- Quantify boundary-layer excess $\mathbb{E}[\max(0, L-\tau)]$ across $\kappa \in [20, 2\times 10^6]$
  and dimensions/widths to test how shell thickness scales with $d$.
- Implement **subspace-preconditioned hit-and-run**: form an orthonormal low-rank tangent
  basis from warm-entry trajectories or member differences, and propose rays mixing
  tangent-subspace directions with isotropic prior-whitened complement rays while
  preserving symmetric proposal law and exact 1-D conditional slice invariance.
- Benchmark against plain hit-and-run (`κ = 2e6`) and knee-stopped + SWA ensembles on
  the declared ID and class-holdout OOD splits (`r14_supervised_declared`), specifically
  testing whether subspace preconditioning removes R14's `+0.001978 ± 0.000275` OOD
  deficit.

**Acceptance:** Slice-symmetry unit test passes; multi-seed ID/OOD paired deltas vs.
knee-stopped and plain hit-and-run are reported verbatim, recording honestly if knee + SWA
remains preferable on OOD.

## R15.4 — Non-RLCD transformer RL policies & multi-step return-aware distillation

Extend `src/rl_track.rs`, `src/constrained.rs`, and `src/policy_model.rs` with proposed
`examples/r15_transformer_rl.rs` (**non-RLCD**: no Edge0 latent-MoE, no four-path
REINFORCE Brier U-statistic):
- Lift `RlReturnTarget::with_multistep` (`H = 2, γ = 0.95`, or Monte Carlo / truncated
  lookahead where $5^H$ enumeration is replaced by policy-model rollouts) and
  hard-constrained diagnostics (`src/constrained.rs`, explicitly labeled
  optimization-not-MCMC) from the 15-param linear policy to **transformer policies**
  (`src/policy_model.rs`) on `src/mdp.rs`.
- Distill the per-step ensemble policy $\pi_{\text{ens}}(a\mid s)$ into a transformer
  student policy $\pi_{\text{stu}}(a\mid s)$ (same and compressed widths).
- Report: RL training-loss satisfaction ($L_{\text{RL}} \le \tau$), action diversity TV,
  **state-visitation-weighted** empirical KL/TV alongside the worst-case Pinsker bound, and
  trajectory-clustered (`src/policy_readout.rs`) nominal and shifted rollout returns (also
  distinguishing per-step BMA vs. once-per-episode draws in `src/dt_subspace.rs`).

**Acceptance:** Multi-step return-aware transformer hit-and-run beats plain satisficing and
matches or beats knee-stopped ensembles on nominal and shifted trajectory-clustered return
while retaining $\ge 0.90$ in-region policies and faithful student KL/TV.

## R15.5 — Binding shift continual streams & prior carry

Extend `src/continual.rs` with proposed `examples/r15_shift_stream.rs`:
- Construct a multi-domain / document-shift continual stream where warm-entry budgets
  genuinely bind (avoiding R14's non-binding class-incremental regime where `36/36` hit the
  ceiling stop), comparing `ensemble-carried` (warm-started + `DiagonalPosterior` prior
  carry) against fresh `ensemble-joint`, `point-prefix`, and `batch-only` across prefix
  rounds.
- Report per-slice RMSE/NLL, forgetting, in-region satisfaction, actual warm-entry steps
  saved, and wall-clock compute.

**Acceptance:** Paired intervals over $\ge 3$ seed families; honest reporting of whether
prior carry + warm continuation outperforms fresh joint refits under binding compute caps.

## R15.6 — Verification, R15 CI gates, cross-repo doc sync & RLCD hygiene

- Run targeted tests and checks:
  `cargo test --release -p pcnl --locked` (requiring sibling path-deps such as
  `../australVM/safestos/gpu`), `cargo test --release -p pcnl --test r14`,
  `cargo test --release -p pcnl --test r15_parity`,
  `./scripts/check-pcnl-gates --check-manifest`,
  `./scripts/check-pcnl-r14-gates --check-manifest`,
  `./scripts/check-pcnl-p6-gate --check`,
  `nix-shell -p python3 --run "python3 scripts/check-links pcnl/RESEARCH_PLAN.md pcnl/DEVELOPMENT_PLAN.md"`,
  and `./scripts/check-attribution --repo-only`.
- Add proposed `scripts/check-pcnl-r15-gates` and `logs/pcnl_r15_gates/` only after R15 runs
  exist (leaving `logs/pcnl_r13_gates/` and `logs/pcnl_r14_gates/` undisturbed), using
  portable `--band 0.2` / `--structure` CI lanes for cross-host float sensitivity and exact
  equality for host-local replay of deterministic/slow rows.
- Record executed `R15.0–R15.5` outcomes in [PCNL_STATUS.md](../docs/PCNL_STATUS.md) §R15
  only after runs exist, and schedule a follow-up doc sync for
  [ngpt.md](../../test/unfer/ngpt.md) (updating executed R14 numbers and landed `S0–S6`)
  and [timepiece/pcnl.md](../../timepiece/pcnl.md) (marking `S0–S6` landed and adding
  R15 formal targets: hit-and-run invariance, $\kappa$-boundary-layer scaling, multi-step
  return floors, and transfer-to-population distillation bounds).
- Keep **P6 heterogeneity closed as a negative result** (`docs/PCNL_P6_REVIEW.md`) and keep
  legacy RLCD removal (`src/edge0_*.rs`, `tests/edge0_rlcd.rs`,
  `examples/{edge0_campaign,r9_campaign,r9_secondary}.rs`) deferred under separate approval.

---

## Appendix — Historical Packet Disposition (`P0–P7`, `D0–D6`, `E0–E5`)

Existing Rust source comments in `pcnl/src/`, `pcnl/tests/`, and `pcnl/examples/` cite
`P0–P7` (R14), `D0–D6` (R8), and `E0–E5` (R9). Their disposition as of 2026-11-30 is:

- **`P0–P7` (R14 satisficing, SWA & distillation packets):** Executed and CI-gated in
  `src/{satisficing,swa,ensemble,ensemble_diag,distill,rl_track,constrained}.rs`,
  `tests/r14.rs` (21/21), 12 `examples/r14_*.rs`, `scripts/check-pcnl-r14-gates`,
  `scripts/check-pcnl-p6-gate`, `docs/PCNL_P6_REVIEW.md`, and `logs/pcnl_r14_gates/`
  (see [PCNL_STATUS.md](../docs/PCNL_STATUS.md) §R14). `P4(b)` (categorical sequence /
  real-label KL) and closing the `P4(a)` student generalization gap carry forward into
  `R15.1`–`R15.2`; §P6 heterogeneity is closed negative and promotion remains blocked.
- **`D0–D6` (R8 sampler/certificate packets):** Implemented and tested in
  `src/{certificate,dim_benchmark,approx_pricing,linear_gaussian,operator_cert,evidence_enclosure,policy_readout,dt_subspace}.rs`
  and `tests/{r8_certificates,d_track}.rs`. Retained as reusable verification machinery
  supporting `R15`.
- **`E0–E5` (R9 Edge0-RLCD packets):** Mechanics implemented in `src/edge0_*.rs` and
  executed on 2026-11-15..16 (see [PCNL_STATUS.md](../docs/PCNL_STATUS.md)). **Retired
  on 2026-11-25** per project direction; `E6–E7` are closed without further work.
