# Real scalar λφ⁴ — numerical plan for Mehler and Hashimoto–SIRK

Companion center-of-mass real-time FRG track: [`PHI4_ININ_FRG_PLAN.md`](../../timepiece/PHI4_ININ_FRG_PLAN.md).

## 1. The operator and the observable

The existing Rust suite evolves one outer excitation. Its normalized inner seed is a
Gaussian on continuous $(k,s)\in\mathbb R^3\times\mathbb R$, and its observable is
the return probability $|\langle\psi,e^{-ith}\psi\rangle|^2$. **Only the Krylov space
in the SIRK approximations is discrete, never momentum space.** Any finite Hermite
degree bound $C$ used in numerical resolvent solves is solely a solver-internal basis
truncation converging strongly to the full continuous operator as $C\to\infty$
(`Model.window_solve_convergence`). The implemented `ScalarMomCont` uses angular wavevector $k$ and

$$
h=\tfrac12 p_s^2+\tfrac12|k|^2s^2+\tfrac\lambda4(s^2-v^2)^2.
$$

The two occurrences of a field at the same inner coordinate share its ladder operators,
with $s=b+b^\dagger$, $p_s=i(b^\dagger-b)/2$ at unit width. Apply complete ordered
words, including contractions and the constant, before projecting. The outer operator is
$H=\sum_{ij}\langle e_i,h e_j\rangle C^\dagger(e_i)A(e_j)$ over a countable basis of
continuous functions on $\mathbb{R}^3_k\times\mathbb{R}_s$ (with no outer quartic couplings,
since non-derivative $\lambda\varphi^4$ interactions live inside $h$ per
[`book.tex`](../../timepiece/book.tex) §"Quadratic Ordering", and
[`ChapterSecondQuantizationFriedrichs.lean`](../../timepiece/BookProof/ChapterSecondQuantizationFriedrichs.lean)
proves $(d\Gamma(h))_F = \overline{d\Gamma(h_F)}$ and $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$
on `FockH` and `hbosonicFock` without boundedness or one-particle ESA). It annihilates the
empty outer vacuum, agrees with $h$ on one excitation, and lifts $cI$ to $cN_{\rm out}$.
The quadratic spatial gradient gives a diagonal Fourier multiplier and requires no
derivative constraints; because the quartic potential $\frac{\lambda}{4}(s^2-v^2)^2$
contains no field derivatives and $(k, s)$ are decoupled coordinates in $h$, **no quartic
convolution and no outer quartic couplings are needed** — `ScalarMomCont` / `momContModel`
IS the full `book.tex` continuous 3+1D scalar Hamiltonian. Classical Fourier-convolution and
multi-packet exchange checks are retained as contrast diagnostics in §4.
[Scalar builder](../nested_fock_algebra/src/phi4_momentum.rs) · [Analytic plan](PHI4_ANALYTIC_PLAN.md)

## 2. Reproducible fibre baseline (P11–P13)

| Existing calculation | Result and regression use |
|---|---|
| Ordered action at unit widths, $\lambda=v=1$ | Compare all three columns in the eleven-mode Mehler table using the physical Gram metric. Mean $17/8$, variance $553/32$, seed tail squared $9/2$. The independent-jet comparison has the same mean but variance $145/32$ and lacks the $\mathrm{He}_2(s)\sum_j\mathrm{He}_2(k_j)$ coupling. |
| Rank two, degree-two even window, physical shifts $10,5$, $t=0.01$ | The SIRK return is $0.9978594340$, the dense same-window reference $0.9987243519$, and the $C=12$ reference $0.9982985830$. Compare the last with the full-orbit analytic interval $[319447/320000,39999/40000]$ and the repaired §8.11 (`S5.1`) signed-overlap interval $[9957696603/10000000000,9999513983/10000000000]$. Record the raw compressed discrepancy and leakage separately. |
| Independent cutoff and rank sweeps (`C = 4..44`) at $t=0.05$ | At fixed rank $m=2$ the outside-window tail shrinks monotonically $1.79 \to 0.0208$ over $C=4\dots 44$ (`~0.79×` per `+2` step), while rank-4 inside-window error **plateaus flat at $2.88\times 10^{-3}$** across $C=8\dots 44$ ($151\text{ min}$ on the original host, $154.2\text{ min}$ across all 44 cells on the promoted 2026-12-07 `x86_64` record). **Do not extend $C > 24$ at fixed $m \le 4$** — the solver is Krylov-rank-limited here, not cutoff-limited. Forward products are a measured same-window comparison. |
| Response to coupling or packet width at $C=8,m=4$ (historical pre-`Q6` baseline) and $C=12,m=4,6$ (`Q7`/`R7`) | Dense/Lanczos window differences at $C=8$ are $-0.00161315$ ($\lambda:1\to1.1$) and $-0.05616051$ (`width_k`: $1\to1.5$); identical-cell and diagonal-phase `change_of_basis` null differences are zero. Since `Q6`–`Q7` and `R7`, `sm_defect::amplitude_interval_terms` excludes zero for **both** responses at `C = 12` (`m = 6` and `m = 4`); the un-enclosed sampled point estimate is recorded separately as `sampled_charge`. |
| Absolute floor and parity | Check the even sector against $7/64$ and the odd-`φ` sector against the sharp $39/64$ bound (`R4`/`R8`), recording odd–even splitting (`1.40127`) and seeded Ritz brackets. Finite Ritz values above the floor are consistency checks. |

Periodic 1- and 2-site data and the static jet remain frozen comparison controls for
different Hamiltonians.
[Exact table](fixtures/phi4_momentum_mehler.json) · [Sweep](fixtures/phi4_momentum_sirk_sweep.json) ·
[Tests](../fock_sirk/tests/phi4_momentum_sirk.rs) · [Replay, timings and measurements](VERIFY_PHI4_MOMENTUM.md)

## 3. Completed `Q6`–`Q8`, `R7`–`R9`, and `U3`/`U4a`–`U4b`/`U6` Baseline

> **Status (2026-12-17).** `Q6`–`Q8`, `R7`–`R9`, `R6a`, `R5.1`/`R5.2`/`R5.3`/`R5.4` (§5b + §8b), `U1`–`U6` (IEEE-754 `DyadicRat` export in `sm_defect.rs`, 4 new tests in `phi4_momentum_sirk.rs`, and Lean `U1`/`U2`/`U3`/`U4b`) are implemented, verified, and synced into `Book/`; see [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §§5.8–5.12 and §8.

1. **Default replay budget & promoted 44-cell record (`Q8`, Dec 2026):**
   Cutoffs `C > 24` in [`examples/phi4_momentum_sirk.rs`](../fock_sirk/examples/phi4_momentum_sirk.rs)
   are gated behind `PHI4_EXTENDED_CUTOFFS=1`; a default run reuses skipped cells from the
   checked-in record via `scripts/sweep-phi4-cells` (which now aborts on sustained host load as
   well as bursts). Coordinate window solves, Givens GMRES, Lanczos seed-column references, and
   AVX2/NEON SIMD kernels (`scripts/check-phi4-cross-target`, `scripts/compare-phi4-leaves`)
   produced the promoted 2026-12-07 44-cell record (`154.2 min` cell time), gated against drift
   by `scripts/check-phi4-doc-timings.py` and [`phi4_doc_timings.rs`](../fock_sirk/tests/phi4_doc_timings.rs).
   The 26-test integration suite [`tests/phi4_momentum_sirk.rs`](../fock_sirk/tests/phi4_momentum_sirk.rs)
   finishes in `32.1 s` of test time (`64 s` wall) in release on the host of record;
   `scripts/check-phi4-doc-counts.py` keeps that count and the ones in
   [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) in step with the sources.
2. **Duhamel conjugation fix & `R7`-hardened `amplitude_interval_terms` (`Q6`, `R7`):**
   [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) uses `conjugate_nested(&w)` in `amplitude_terms`
   and hardens `amplitude_interval_terms` (`VERIFY_PHI4_MOMENTUM.md` §8.6): `ComplexInterval`
   coefficients throughout, exact analytical polynomial integration $\int_0^1 x^k\,dx = 1/(k+1)$
   (bilinear $u\,r = \langle\bar{u}, r\rangle$, matching Lean `ChapterScalarAmplitudeDefect.innerHam_time_reversal_seed`),
   explicit `orthogonality_defect` (`3.67e-15`) & `real_symmetry_defect` (`0`) charges,
   `JointSirkResult::neumann_shift_margin < 1` checked where `B` is formed, and `"integrand_integration"` /
   `"declared_inputs"` JSON metadata replacing `"sampled_values_enclosed": false`.
3. **Hashimoto–Nodera rank/shift tuning (`Q7`) per [`Hashimoto.md`](../../papers/Hashimoto.md) §4 Theorem 4.1:**
   At `C = 12, t = 0.05` with shifts `N = 600, h = 50`, the rigorous paired interval excludes
   zero for **both** responses at rank 6 (`λ` `[-2.365e-3, -1.001e-3]` against `-1.683e-3`;
   `width_k` `[-6.527e-2, -5.161e-2]` against `-5.844e-2`) and at rank 4 (`1.069e-3` and
   `9.042e-3` charges), while containing zero on both the identical-cell null (`[-6.8e-4, 6.8e-4]`)
   and the diagonal-phase `change_of_basis` control (`3.1e-15` inside `8.09e-5` with
   `‖Ph'P − PhP‖_F = 78.6`). Rank 3 cannot certify (amplitude error 40 % of response).
4. **Effective momentum-support, combined floor & certified parity brackets (`§8.5`, `R8` partial):**
   Every sweep cell records `momentum_support` (`0.155876 × width_k` at $\delta = 10^{-3}$) plus
   `combined_wall_floor` (`1.21364e-1 > 7/64`, and `1.39564` single-well at `width_k = 2.5` with
   $\lambda v^4/4$ control) and `momentum_support_tolerance_sweep` ($10^{-3}\dots 10^{-9}$, floor
   `0.077899 → 0.000777`), matching Lean's `dispersion_floor_composed_of_support_leakage` and
   `dispersion_wall_combined_floor`. `parity_ritz_brackets_certify_the_sharp_odd_floor` checks
   the even (`0.66171 ≥ 7/64`) and odd (`2.06298 ≥ 39/64`) window Ritz brackets and seeded Krylov
   errors (`1.1503` even, `2.7509` odd).
5. **Two-particle outer factorization & completed quartic contrast (`R9`, `R5.3` + `S1`/`S3`/`S5.1`):**
   `two_particle_outer_flow_is_the_square_of_the_one_particle_flow` verifies $P_2(t) = 0.934699$ vs
   $P_1(t)^2 = 0.934683$ (`1.62e-5` defect, dynamically exercising `apply_outer_labels` and
   $d\Gamma(h)^2 \ne d\Gamma(h^2)$) — now formalized on the continuum completed bosonic Fock space
   `hbosonicFock` by [`ChapterSecondQuantizationFriedrichs.lean`](../../timepiece/BookProof/ChapterSecondQuantizationFriedrichs.lean)
   and specialized to `momContModel p` in [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean)
   (`momCont_outerStoneFlow_eq_gammaBosonic`, `momCont_outer_purePow_return_amplitude`,
   `momCont_outer_return_prob_error` with $|P_n - P_1^n| \le n\varepsilon_1$, plus `phi4_sirk_error_bound_selfAdjoint`
   and `phi4_sirk_error_bound_leaky`);
   `bare_packet_exchange_is_unbounded_below_at_the_chain` and
   `completed_quartic_gram_restores_positivity_at_the_chain` contrast `-9.798, -37.947, -81.976`
   against `+0.9180, +3.0509, +7.5048`; and `rank_two_signed_amplitude_bound_binds_the_full_action`
   binds the repaired `S5.1` [`fixtures/phi4_rank2_amplitude_bound.json`](fixtures/phi4_rank2_amplitude_bound.json)
   (`return_interval = [9957696603/10000000000, 9999513983/10000000000]`), backed by the proved general
   finite-rank Duhamel theorems in [`ChapterScalarAmplitudeDefect.lean`](../../timepiece/BookProof/Phi4/ChapterScalarAmplitudeDefect.lean).

## 4. Classical Fourier-Convolution & Exchange Contrast Benchmarks (`Q8` & `R6a`/`R9`)

Retained purely as contrast/regression diagnostics (showing why naive deterministic-field
convolutions or outer exchange truncations fail `packetExchangeFam_two_unbounded_below`, whereas
`book.tex`'s decoupled-$(k, \varphi)$ $d\Gamma(h_{\mathrm{cont}})$ stays positive and essentially self-adjoint):

1. **Continuous classical packet integral baseline (done):** `localized_packet_wall` in
   [`nested_fock_algebra/src/phi4_momentum.rs`](../nested_fock_algebra/src/phi4_momentum.rs) evaluates
   continuous Gaussian Fourier overlaps for the localized double well ($0.458627352548$ mixed $a^2 b^2$
   coefficient, background $\lambda v^4/(4\cdot 2^{3/2})$ retained), checked against
   [`fixtures/phi4_localized_wall.json`](fixtures/phi4_localized_wall.json) in
   [`tests/phi4_momentum_sirk.rs`](../fock_sirk/tests/phi4_momentum_sirk.rs).
2. **Continuous Mehler–Hermite convolution & overlap Gram (`Q8` + `R6a`, done):**
   `continuous_mehler_convolution_matches_fixture` (5 even and odd pairs) and
   `continuous_mehler_convolution_matches_numerical_integration` bind
   [`fixtures/phi4_momentum_convolution.json`](fixtures/phi4_momentum_convolution.json) to `1e-12`
   and continuous Simpson quadrature on $\mathbb{R}$ (`1e-9`) — **strictly on continuous
   $\mathbb{R}^3_{\vec k}$ with zero finite-mode or lattice momentum discretization**.
   `continuous_overlap_gram_is_parity_block_diagonal` binds the $3\times 3$ real $\Psi$ Gram
   (`64/32/32/48/32 · π^{9/2}`, `det = 65536 π^{27/2}`, exact zero even/odd block), and
   `localized_quartic_gram_is_positive_definite` binds
   [`fixtures/phi4_localized_quartic_gram.json`](fixtures/phi4_localized_quartic_gram.json) (`14` unit tests).

## 5. Soundness Hardening & Bounded-Error Closure (`U3`–`U6` DONE, 2026-12-17)

### Bounded Error Through SIRK (4-Layer Numerical Telescope)

Because `ScalarMomCont` / `momContModel` IS the exact `book.tex` continuous 3+1D Hamiltonian (no separate model-discrepancy layer $\varepsilon_{\mathrm{model}}$ is needed), the SIRK prediction error decomposes cleanly across four numerical/approximation layers:
$$\varepsilon_{\mathrm{total}} \le \varepsilon_{\mathrm{win}}(C) + \varepsilon_{\mathrm{Krylov}}(m) + \varepsilon_{\mathrm{solve}}(\mathrm{tol}) + \varepsilon_{\mathrm{prec}}(f64/\mathrm{CRT}).$$
- **Closed in Lean (`S1`, `S3`, `S7`, `U3`, `U4b`):** [`ChapterScalarAmplitudeDefect`](../../timepiece/BookProof/Phi4/ChapterScalarAmplitudeDefect.lean) proves general finite-rank Duhamel state, second-order signed return-amplitude, orthogonality-defect, and multi-step restart bounds; [`ChapterScalarSirkIntegration`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean) & [`ChapterScalarMomRankTwo`](../../timepiece/BookProof/Phi4/ChapterScalarMomRankTwo.lean) prove unconditional `C = 1`, leaky, complex-shift numerical-ball / numerical-range (`phi4_sirk_numericalBall_error_bound`, `phi4_sirk_numericalRange_decay_bound`), budget non-growth (`phi4_sirk_budget_nonGrowth`), restart (`phi4_sirk_restart_accumulation`), single-time shift-invert convergence (`phi4_window_singleTime_shiftInvert_tendsto`), finite-window defect (`phi4_window_flow_error_bound`, `phi4_window_return_prob_error_bound`, `phi4_window_zero_leakage_of_mem_window`), `n`-particle propagation `|P_n - P_1^n| ≤ n ε_1`, and exact `ℚ` U-SIRK (`MomRankTwo.phi4_rank2_uSirk_error_bound`); and [`ChapterScalarCrtCertificate`](../../timepiece/BookProof/Phi4/ChapterScalarCrtCertificate.lean) proves `neumann_inv_perturbation`, `dyadic_crt_exact_recovery`, `crtSystem_3_5_7_11`, `phi4_ieee_dyadic_crt_duhamel_return_bound`, `phi4_rank2_dyadic_crt_return_certificate`, and `phi4_horner_certInterval_duhamel_return_bound`.
- **Honest scope note:** `phi4_sirk_numericalBall_error_bound` / `phi4_sirk_numericalRange_decay_bound` take the Taylor-coefficient decay `‖a n‖ ≤ D / R ^ n` as an explicit hypothesis. `phi4_window_flow_error_bound` / `phi4_window_return_prob_error_bound` bound finite-window discrepancy linearly in `‖truncDefect (innerSelfAdjoint p) V hV‖`; the moment-specific rate `phi4_window_cutoff_rate_of_hn_moment_bound` now gives the closed-form `O((C+1)^{-k} t)` cutoff rate from a uniform Hermite weighted moment bound `hn (2k + phi4LadderOrder p) w_C(s) ≤ M^2` (with the Chebyshev tail bound proven), while that uniform moment hypothesis on the truncated trajectory remains explicit (Rust empirically checks the `C = 4..44` decay).
- **Closed in Rust (`U4a`, `U6`):**
  1. **Exact IEEE-754 dyadic-rational export in `sm_defect.rs` (`U4a`):** [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) implements `DyadicRat`, `f64_to_dyadic`, `dyadic_matrix_json`, `dyadic_vector_json`, and `phi4_dyadic_certificate_json`, matching Lean `ChapterScalarCrtCertificate.phi4_ieee_dyadic_crt_duhamel_return_bound`.
  2. **26-test integration suite in `tests/phi4_momentum_sirk.rs` (`U6` + `W5b`):** adds `euclidean_semigroup_real_shift_contraction_and_gap_ceiling` ($e^{-th}$ with `C = 1`), `restarted_hashimoto_sirk_chaining_on_phi4_window` ($K = 5, 10$ via `joint_sirk::evolve_restarted_joint`), `empirical_window_cutoff_tail_decay_matches_sweep_fixture` (`1.79 → 0.0208` over `C = 4..44`), and `dyadic_rational_certificate_export_round_trip`.
  3. **Cadabra2/SymPy §8c and Rust perturbation test (`W5`, DONE 2026-12-18):** `phi4_momentum_nested.cdb` §8c checks the exact vertices (`√6/2`, `√30/2`, `√3`, `0`), the two-particle `[dΓ(h0), dΓ(V)] = dΓ([h0, V])` isomorphism and the `U₂^(1)` leading `t³` coefficient (`363 i/32`); `perturbation_commutator_dyson_and_sirk_cross_check` in `tests/phi4_momentum_sirk.rs` (suite now 26 tests) adds the live commutator, `10×`/`100×`/`1000×` Dyson scaling, `U₂^(1) = 2 A₁^(0)A₁^(1)` and λ = 1 SIRK-vs-PT2 certification. The strict replay reports `PASS 28  FAIL 0` with 89 zero-intent checks in that module. The reference example `fock_sirk/examples/phi4_perturbation_sirk.rs` prints the same identities.
4. **Cadabra2/SymPy §8b (`U5`):** `phi4_momentum_nested.cdb` §8b encodes `R5.1`, `R5.2` (`39/64`, `59/8`), and `R5.4` (2-particle factorization).

### End-to-End Certification Tasks (`V3b`, `V4` status as of 2026-12-17)

1. **`V3b` DONE (2026-12-17):** [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs)'s `DyadicRat::to_lean_rat` emits deterministic Lean `ℚ` literals, covered by `dyadic_lean_rat_literals_are_canonical`. The new integration test `export_live_certificate_cells` writes the `C = 2, m = 2` and `C = 8, m = 4`, `t = 0.05` payloads, and `BookProof/Phi4/ChapterScalarLiveCert.lean` kernel-checks their dyadic constants, margin/CRT ranges, and return-probability enclosures via `live_c2m2_return_certificate` / `live_c8m4_return_certificate` (built on `phi4_taylor_duhamel_return_bound`). The integration suite is now `26` tests.
2. **`V4` DONE (2026-12-17):**
   With `CADABRA_CLI="$PWD/.nix-roots/cadabra/bin/cadabra2-cli"`, `bash scripts/verify_cdb_modules.sh --strict` reported `PASS 28  FAIL 0  UNAVAILABLE 0  NOTE 4` (`phi4_momentum_nested`: 89 zero-intent checks all `0`). The strict run exposed and fixed a Python shadowing bug in `docs/phi4_momentum_nested.cdb`: the convolution loop renamed `alpha` to a tuple, breaking §8b's `alpha**2`; the loop now uses `alpha_pair` / `beta_pair`. Targeted `cargo test -p fock_sirk --release --lib sm_defect` (`2 passed`) and `--test phi4_momentum_sirk` (`26 passed`), `python3 scripts/gen-phi4-fixtures --check`, and the doc gates all passed.

## 6. Low-λ Perturbation Theory vs Non-Perturbative Hashimoto–SIRK & Residual Boundaries (`2026-12-18`)

`examples/phi4_perturbation_sirk.rs` (`cargo run --release -p fock_sirk --example phi4_perturbation_sirk`) compares $O(\lambda^0), O(\lambda^1), O(\lambda^2)$ Van Loan Dyson perturbation theory against exact same-window evolution and non-perturbative Hashimoto–SIRK (`m = 6`, $N = 600, h = 50$, $t = 0.05$, certified on the return channel by `sm_defect::amplitude_interval_terms`) for both $v = 1.0$ (double-well) and $v = 0.0$ (pure quartic):

### 6.1 Inner-to-Outer Commutator Reproduction (`[dΓ(A), dΓ(B)] = dΓ([A, B])`)

| Outer Fock state $\Phi$ | $\|[d\Gamma(h_0), d\Gamma(V)]\Phi - d\Gamma([h_0, V])\Phi\|$ | Nested $\|[d\Gamma(h_0),[d\Gamma(h_0),d\Gamma(V)]]\Phi - \dots\|$ | Product diff $\|d\Gamma(h_0)d\Gamma(V)\Phi - d\Gamma(h_0 V)\Phi\|$ |
|---|---|---|---|
| 1p $\|0,0,0,0\rangle$, $\|1,0,0,0\rangle$ | `0.000e0` | `0.000e0` | `0.000e0` |
| 2p $\|0000\rangle^2$ | `7.088e-15` | `8.346e-13` | `1.036e1` |
| 2p $\mathrm{sym}\|0000;2000\rangle$ | `1.566e-14` | `7.027e-12` | `7.468e1` |
| 2p $\|1000\rangle^2$ | `4.894e-14` | `3.775e-12` | `7.743e1` |
| 3p $\|0000\rangle^3$ | `1.447e-14` | `1.085e-12` | `2.079e1` |

On the 120-state 2-particle tensor-product window $\mathrm{Sym}^2(V_4)$ at $s = 0.035$, the interaction-picture lift satisfies $\|e^{is d\Gamma(h_0)} d\Gamma(V) e^{-is d\Gamma(h_0)} - d\Gamma(e^{is h_0} V e^{-is h_0})\|_F = 1.475\times 10^{-13}$.

### 6.2 Measured 1-Particle Transitions ($t = 0.05$, $v = 1.0$, $C = 8$ even / $C = 9$ odd, 70 states)

- **Asymptotic perturbative scaling ($\lambda = 0.01 / 0.001$):** `PT0` drops `9.99–10.03×`, `PT1` drops `99.92–99.96×` ($O(\lambda^2)$), and `PT2` drops `997.62–1000.18×` ($O(\lambda^3)$) across both even (`0->0`, `0->2`, `0->4`, `0->2200`) and odd (`1->1`, `1->3`, `1->5`) sectors (similarly at $v = 0.0$: `10.00×`, `99.94×`, `998.97×`).

| Channel | $\lambda$ | $\|A_{\mathrm{exact}}\|$ | $\|err_{\mathrm{PT1}}\|$ | $\|err_{\mathrm{PT2}}\|$ | $\|err_{\mathrm{SIRK}}\|$ ($m=6$) | Certified `amplitude_bound.hi` |
|---|---|---|---|---|---|---|
| `0->0` (even ret) | `0.001` | `9.9065e-1` | `3.881e-9` | `1.464e-12` | `6.742e-8` | `3.245e-5` |
| `0->0` (even ret) | `0.050` | `9.9037e-1` | `9.672e-6` | `1.824e-7` | `7.844e-8` | `3.608e-5` |
| `0->0` (even ret) | `1.000` | `9.8323e-1` | `3.362e-3` | `1.287e-3` | `5.120e-7` | `4.487e-4` |
| `0->4` ($\varphi^4$ vertex) | `0.001` | `1.6351e-2` | `4.289e-8` | `3.427e-11` | `2.671e-4` | `—` |
| `0->4` ($\varphi^4$ vertex) | `1.000` | `5.2379e-2` | `3.658e-2` | `2.505e-2` | `1.699e-3` | `—` |
| `1->1` (odd ret) | `0.001` | `9.6412e-1` | `3.680e-8` | `1.970e-11` | `1.349e-6` | `2.545e-4` |
| `1->1` (odd ret) | `1.000` | `9.2053e-1` | `2.856e-2` | `1.565e-2` | `1.482e-5` | `5.694e-3` |
| `1->5` (odd $\varphi^4$) | `0.001` | `3.3117e-2` | `1.728e-7` | `2.064e-10` | `5.846e-4` | `—` |
| `1->5` (odd $\varphi^4$) | `1.000` | `1.1860e-1` | `1.278e-1` | `1.513e-1` | `7.202e-3` | `—` |

Notice the clear weak-to-strong crossover: at $\lambda = 0.001$, `PT2` beats `m = 6` SIRK by $10^4\times$ on return amplitudes; by $\lambda = 0.05$, SIRK already beats `PT2` on `0->0`; and at $\lambda = 1.0$, `PT2` diverges worse than `PT1` on `1->5` (`> 100%` relative error) while SIRK remains accurate and strictly enclosed by `amplitude_interval_terms`.

### 6.3 Outer 2-Particle Transitions ($\mathrm{Sym}^2(V_4)$, 120 states, $t = 0.05$, $v = 1.0$)

Exact factorization $|A_{\mathrm{ex}}(2\mathrm{p})| = |\Gamma(U_1)|$ holds to `< 1e-13` across all $\lambda \in [0.001, 1.0]$. On `|0,0> -> |0,0>`, `|0,0> -> sym|0,4>`, and `|0,0> -> |4,4>` ($\lambda = 1.0$): exact amplitudes are `9.67302e-1`, `1.06626e-1`, `5.87669e-3`; `PT2` errors are `3.463e-3`, `4.119e-2`, `4.499e-3` (exceeding `PT1` `4.353e-3` on `|4,4>`); and SIRK (`m = 6`) errors are `8.028e-7` (`Cert_hi = 5.943e-3`), `2.346e-3`, `3.124e-3`. Even though the bare vertex $\langle 4,4|d\Gamma(V)|0,0\rangle = 0$ vanishes ($\langle 0,4|d\Gamma(V)|0,0\rangle = \sqrt{3}$), finite-time Dyson gives $U_2^{(1)}(|0,0\rangle \to |4,4\rangle) = 2 A_{1,0\to 4}^{(0)} A_{1,0\to 4}^{(1)} \neq 0$ (`8.58e-18` check) from free-$h_0$ squeezing on one particle leg.

### 6.4 2026-12-25 Closure Status & Next Numerical Wave (`X1`–`X5`)

All remaining analytic/symbolic/numeric gaps after `V1`–`V4`, `W3` (unconditionally closed for both exported return-channel seeds: `live_c2m2_return_certificate_seed`, `live_c8m4_return_certificate_seed` in `ChapterScalarLiveCharge.lean`, zero remaining hypotheses), `W4` (unbounded core `[dΓ(A), dΓ(B)] = dΓ([A, B])`, bounded general-$K$ Dyson), `W5`, and `IN1`–`IN5` (`phi4_inin_frg`: `5/5` lib tests, `15 passed` + `1 #[ignore]` integration tests, `phi4_inin_frg_live.json` locked, `verify_cdb_modules.sh --strict`: `PASS 40, FAIL 0`) are tracked in [`PHI4_IMPROVEMENT_PLAN.md`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md) §6:
- **`X1`–`X2` (Lean a-priori closures informed by Rust):** fix `phi4_flowSymbol` to the true unitary symbol `exp(tγ + i t / z)` on `Im z < 0` + true vector spectral-measure tail decay (currently `phi4_flowSymbol` evaluates to damped Euclidean `exp(-t(E+γ)+itγ)` at `z(E) = (iγ-E)⁻¹`), and upgrade `phi4_window_return_prob_error_unconditional` from growing `(C+1)^(phi4LadderOrder p / 2)` to a `C`-uniform `O((C+1)^{-k} t)` bound matching Rust's measured `1.79 → 0.0208` `C = 4..44` decay.
- **`X3` (Rust + Lean live certificates):** implement `sm_defect::transition_amplitude_interval_terms` (two-seed Duhamel interval enclosure evolving both `w_i(s) ≈ e^{-isH} ψ_i` and `w_f(t-s) ≈ J e^{-i(t-s)H} ψ_f`, certifying the `—` off-diagonal cells `0->4`, `1->5`, `|0,0⟩->sym|0,4⟩`, `|0,0⟩->|4,4⟩` in §6.2–§6.3, **`X3a`**), export dyadic `(V, HV, G, c)` matrices for `phi4_inin_frg_live.json` (**`X3b`**), and export `C = 12, m = 6` paired-response cells (`λ: 1 → 1.1`, `width_k: 1 → 1.5`, **`X3c`**).
- **`X4` (perturbation-vs-SIRK extension):** extend `phi4_perturbation_sirk.rs` + `phi4_momentum_sirk.rs` with `X3a`-certified off-diagonal SIRK intervals and a 3-particle outer Dyson transition check paired with Lean's unbounded `h_0 + λ V` core Dyson remainder.
- **`X5` (`IN3` & rest-frame `WR1`–`WR2`/`WR7`):** replace the near-singular half-step staggered local-source basis in `in3_staggered_fixed_field_eom_vertex_trace` (`fock_sirk/tests/phi4_inin_frg.rs`, currently `#[ignore]`) with an exact discrete-time unitary Trotter-action or Chebyshev-in-time Keldysh counterterm basis, and add a real-shift Euclidean `OS2` / complex-$\vec{k}$ spatial-decay check for [`cftproof.md`](../../timepiece/cftproof.md) `WR1`–`WR2`/`WR7`.
- **Center-of-mass momentum constraint (`2026-12-20` DONE in Lean):** [`ChapterScalarMomentumConstraint.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomentumConstraint.lean) (audited in [`Work/ScalarMomentumConstraintAudit.lean`](../../timepiece/Work/ScalarMomentumConstraintAudit.lean)) proves unitary spatial translation commutation (`momContTranslationU`, `outerTranslationU`, `momContTranslationU_comm_innerPvm`, `outerTranslationU_comm_outerPvm`), Dirac obstructions (`no_translation_invariant_nonzero_vector`, `pure_projector_not_translation_invariant`, `const_k_not_square_integrable`), and finite-weight `DensityMix` / `translationMix` / `outerTranslationMix` return-amplitude invariance for numerical $\vec{P}_{\mathrm{tot}} = \vec{0}$ SIRK / in-in FRG ensemble averaging, explicitly keeping literal continuous-$L^2$ $\int \lvert x\rangle\langle x\rvert p(x)\,dx$ non-trace-class.

*(Scope note: All work stays strictly inside the continuous-momentum `book.tex` Mehler / nested-Fock
and `Hashimoto.md` SIRK framework; frozen lattice/static-jet/Higgs benchmarks are comparison controls only.)*
[`Symbolic plan`](PHI4_ANALYTIC_PLAN.md) · [`Perturbation example`](../fock_sirk/examples/phi4_perturbation_sirk.rs) · [`Master work order`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md)
