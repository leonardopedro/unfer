# Real scalar λφ⁴ — numerical plan for Mehler and Hashimoto–SIRK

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
continuous functions on $\mathbb{R}^3_k\times\mathbb{R}_s$. It annihilates the
empty outer vacuum, agrees with $h$ on one excitation, and lifts $cI$ to $cN_{\rm out}$.
The quadratic spatial gradient gives a diagonal Fourier multiplier and requires no
derivative constraints. Continuous momentum-convolution integrals beyond fibrewise $h$ are
checked in §4.
[Scalar builder](../nested_fock_algebra/src/phi4_momentum.rs) · [Analytic plan](PHI4_ANALYTIC_PLAN.md)

## 2. Reproducible fibre baseline (P11–P13)

| Existing calculation | Result and regression use |
|---|---|
| Ordered action at unit widths, $\lambda=v=1$ | Compare all three columns in the eleven-mode Mehler table using the physical Gram metric. Mean $17/8$, variance $553/32$, seed tail squared $9/2$. The independent-jet comparison has the same mean but variance $145/32$ and lacks the $\mathrm{He}_2(s)\sum_j\mathrm{He}_2(k_j)$ coupling. |
| Rank two, degree-two even window, physical shifts $10,5$, $t=0.01$ | The SIRK return is $0.9978594340$, the dense same-window reference $0.9987243519$, and the $C=12$ reference $0.9982985830$. Compare the last with the full-orbit analytic interval $[319447/320000,39999/40000]$. Record the raw compressed discrepancy and leakage separately. |
| Independent cutoff and rank sweeps (`C = 4..44`) at $t=0.05$ | At fixed rank $m=2$ the outside-window tail shrinks monotonically $1.79 \to 0.0208$ over $C=4\dots 44$, while rank-4 inside-window error **plateaus flat at $2.88\times 10^{-3}$** across $C=8\dots 44$ ($151\text{ min}$ on the original host, $150.3\text{ min}$ across all 44 cells on the 2026-12-02 `x86_64` record). **Do not extend $C > 24$ at fixed $m \le 4$** — the solver is Krylov-rank-limited here, not cutoff-limited. Forward products are a measured same-window comparison. |
| Response to coupling or packet width at $C=8,m=4$ (historical pre-`Q6` baseline) and $C=12,m=4,6$ (`Q7`) | Dense/Lanczos window differences at $C=8$ are $-0.00161315$ ($\lambda:1\to1.1$) and $-0.05616051$ (`width_k`: $1\to1.5$); identical-cell and diagonal-phase `change_of_basis` null differences are zero. On the historical `C = 8` sampled-amplitude sweep, `width_k` excluded zero while $\lambda$ still included it (`0.001786` charge vs `0.001613` shift). Since `Q6`–`Q7`, the `certified` tier uses `sm_defect::amplitude_interval_terms` with `conjugate_nested(&w)` and excludes zero for **both** responses at `C = 12` (`m = 6` and `m = 4`); the un-enclosed sampled point estimate is recorded separately as `sampled_charge`. |
| Absolute floor and parity | Check each sector against the unit fibre lower bound $7/64$ (and after `R4`/`R8`, the odd-`φ` sector against the sharp $39/64$ bound) and record the odd–even splitting separately. Finite Ritz values above the floor are consistency checks. |

Periodic 1- and 2-site data and the static jet remain frozen comparison controls for
different Hamiltonians.
[Exact table](fixtures/phi4_momentum_mehler.json) · [Sweep](fixtures/phi4_momentum_sirk_sweep.json) ·
[Tests](../fock_sirk/tests/phi4_momentum_sirk.rs) · [Replay, timings and measurements](VERIFY_PHI4_MOMENTUM.md)

## 3. Completed `Q6`–`Q8` & Dec 2026 Numerical Baseline

> **Status (2026-12-04).** `Q6`–`Q8` and the Dec 2026 solver/verification campaign are
> implemented and measured; see [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §§5.8–5.12 and §8.

1. **Default replay budget & promoted 44-cell record (`Q8`, Dec 2026):**
   Cutoffs `C > 24` in [`examples/phi4_momentum_sirk.rs`](../fock_sirk/examples/phi4_momentum_sirk.rs)
   are gated behind `PHI4_EXTENDED_CUTOFFS=1`; a default run reuses skipped cells from the
   checked-in record via `scripts/sweep-phi4-cells`. Coordinate window solves, Givens GMRES,
   Lanczos seed-column references, and AVX2/NEON SIMD kernels (`scripts/check-phi4-cross-target`,
   `scripts/compare-phi4-leaves`) produced the promoted 2026-12-07 44-cell record (`154.2 min`
   cell time), gated against drift by `scripts/check-phi4-doc-timings.py`. The 20-test
   integration suite [`tests/phi4_momentum_sirk.rs`](../fock_sirk/tests/phi4_momentum_sirk.rs)
   finishes in `32.1 s` of test time (`64 s` wall) in release on the host of record;
   `scripts/check-phi4-doc-counts.py` keeps that count and the ones in
   [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) in step with the sources.
2. **Duhamel conjugation fix & rigorous `amplitude_interval_terms` (`Q6`):**
   [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) uses `conjugate_nested(&w)` for
   $e^{+i(t-s)H}\psi = \overline{e^{-i(t-s)H}\psi}$ (tested by
   `adjoint_flow_is_the_conjugate_of_the_forward_flow`) and step-wise degree-24 Taylor
   interval arithmetic (`h‖G‖ ≤ 1/2`, signed overlap integration, piecewise Cauchy–Schwarz
   $F(\tau)$, and interval sup of $\|r\|$) in `amplitude_interval_terms`. Heuristic sampled runs
   were renamed cleanly (`response_cell` / `sampled_charge`).
3. **Hashimoto–Nodera rank/shift tuning (`Q7`) per [`Hashimoto.md`](../../papers/Hashimoto.md) §4 Theorem 4.1:**
   At `C = 12, t = 0.05` with shifts `N = 600, h = 50`, the rigorous paired interval excludes
   zero for **both** responses at rank 6 (`λ` `[-2.365e-3, -1.001e-3]` against `-1.683e-3`;
   `width_k` `[-6.527e-2, -5.161e-2]` against `-5.844e-2`) and at rank 4 (`1.069e-3` and
   `9.042e-3` charges), while containing zero on both the identical-cell null (`[-6.8e-4, 6.8e-4]`)
   and the diagonal-phase `change_of_basis` control (`3.1e-15` inside `8.09e-5` with
   `‖Ph'P − PhP‖_F = 78.6`). Rank 3 cannot certify (amplitude error 40 % of response).
4. **Effective momentum-support & tolerance sweep (§8.5):**
   Each sweep cell records `momentum_support` from
   [`vacuum_momentum_support_radius`](../nested_fock_algebra/src/phi4_momentum.rs) (`0.155876 × width_k`
   at $\delta = 10^{-3}$), plus `momentum_support_tolerance_sweep` ($10^{-3}\dots 10^{-9}$, floor
   `0.077899 → 0.000777` at factor $\approx 0.464$ per decade), instantiating Lean's
   `dispersion_floor_composed_of_support_leakage`.

## 4. Continuous momentum-convolution verification (`Q8` & `R6a`/`R9`)

1. **Continuous classical packet integral baseline (done):** `localized_packet_wall` in
   [`nested_fock_algebra/src/phi4_momentum.rs`](../nested_fock_algebra/src/phi4_momentum.rs) evaluates
   continuous Gaussian Fourier overlaps for the localized double well ($0.458627352548$ mixed $a^2 b^2$
   coefficient, background $\lambda v^4/(4\cdot 2^{3/2})$ retained), checked against
   [`fixtures/phi4_localized_wall.json`](fixtures/phi4_localized_wall.json) in
   [`tests/phi4_momentum_sirk.rs`](../fock_sirk/tests/phi4_momentum_sirk.rs).
2. **Continuous Mehler–Hermite convolution fixture test (`Q8`, done):**
   `continuous_mehler_convolution_matches_fixture` and
   `continuous_mehler_convolution_matches_numerical_integration` bind
   [`fixtures/phi4_momentum_convolution.json`](fixtures/phi4_momentum_convolution.json)
   (emitted by `phi4_momentum_nested.cdb` §7) to `1e-12` and against continuous Simpson
   quadrature on $\mathbb{R}$ (`1e-9`) — **strictly on continuous $\mathbb{R}^3_{\vec k}$
   with zero finite-mode or lattice momentum discretization**.
3. **Extension (`R6a`/`R9`) — odd parity, the overlap Gram and the localized quartic Gram `W` (done):**
   `docs/phi4_momentum_nested.cdb` §7 now admits the odd modes and the pairs
   `(1,0,0)∗(0,0,0)` and `(1,0,0)∗(0,1,0)`, and §7b forms the continuous
   $3\times 3$ $\Psi_{\alpha\beta}$ overlap Gram; both are bound by
   `nested_fock_algebra/src/phi4_momentum.rs` (`continuous_mehler_overlap`,
   `continuous_overlap_gram_is_parity_block_diagonal`) and recorded in
   [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.1/§8.9. Because this host has no
   `cadabra2-cli`, the section was executed by `scripts/gen-phi4-fixtures` under plain
   `sympy 1.13.3`; the `.cdb` gate still needs the engine for its Cadabra checks, but without
   it the gate now records an engine-free verdict — `[ENGINE-FREE] phi4_momentum_nested` from
   `scripts/gen-phi4-fixtures --check`, covering §2b/§4–§5b/§7/§7b and requiring all three
   fixtures byte-identical (`VERIFY_PHI4_MOMENTUM.md` §8.9/§8.11) — never counted as a Cadabra PASS. §2b computes the $2\times 2$ localized
   quartic Gram $W_{jk} = \lambda/4\int|\chi|^2 f_j^2 f_k^2$ (positive definite, entries verified
   against a direct 3-D Gaussian integral) and records the completed-chain forms in
   `docs/fixtures/phi4_localized_quartic_gram.json`; `localized_quartic_gram` and
   `completed_quartic_gram_restores_positivity_at_the_chain` bind them, so `R6a` is complete.

## 5. Next Numerical Experiments & Soundness Hardening (`R7`–`R9`)

Guided by Lean 4 theorems (`R1`–`R4`, `R6`) and the 2026-12-04 audit of `sm_defect.rs` and
`phi4_momentum_sirk.rs`, execute `R7`–`R9`.

**Status (2026-12-05):** `R7` and `R8` are implemented; the measured values, their
reproduction against the record, and the two new tests are recorded in
[`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.6 and §8.7. `R9` is implemented in full, including
both halves of `R6a`: the two-particle outer factorization (`R5.4`) and the bare
exchange form are measured in §8.8, the odd-parity convolutions and the `3×3` overlap Gram
in §8.9, and the localized quartic Gram $W_{jk}$ with the completed contrast in §8.10.

1. **Harden `sm_defect::amplitude_interval_terms` (`R7`, closing `B5` & matching `R1`):**
   - Assert/charge real symmetry of `(H, ψ)` (adding the imaginary-part defect if nonzero)
     and explicitly charge `orthogonality_defect` $\|V^*V - I\|$ inside `amplitude_interval_terms`
     instead of assuming an exact isometry.
   - Preserve `ComplexInterval` for `coefficients` when forming `residual` and
     `interval_coefficients` (removing the `.hi` collapse at line 832 of [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs)).
   - Replace plain-`f64` Newton `gauss_legendre` on the Taylor polynomials with **exact
     analytical interval polynomial integration** $\int_0^1 \sum_k c_k x^k\,dx = \sum_k c_k/(k+1)$
     in outward-rounded `Interval`/`ComplexInterval` arithmetic.
   - Verify $\|B^{-1}\| \|\Delta B\| < 1$ before applying Neumann-series shift-residual
     inflation, and clean up the stale `"sampled_values_enclosed": false` JSON metadata.
2. **Lean-motivated SIRK, parity, and floor probes (`R8`, matching `R3` & `R4`):**
   - **Real-shift Euclidean semigroup (`C = 1`):** solve $(h + \gamma)^{-1}$ at `C = 8..12`
     for $e^{-th}$ ($t = 0.05, 0.25$) and verify $\langle \psi, e^{-th}\psi\rangle \le e^{-\mathrm{contGap}\cdot t}$
     (`ChapterCrouzeixSelfAdjoint`).
   - **Restarted Hashimoto–SIRK:** run $K = 5, 10$ restarts of step $\Delta t = 0.05$ at
     `C = 12, m = 4..6` (`t = 0.25, 0.5`), keeping $\|G\|\Delta t$ moderate and chaining
     `amplitude_interval_terms` (`ChapterSirkRestart`).
   - **Certified odd/even parity Ritz brackets:** emit `ChapterSirkCertificateReader`-compatible
     even & odd parity Ritz + residual certificates asserting the sharp **`39/64`** odd-`φ`
     floor (`R4`) and the `phi4_seeded_ritz_error` bracket.
   - **Combined momentum+wall floor:** compute and record the `R4` combined floor beside
     `momentum_support` (showing it strictly exceeds `7/64` even at $\delta = 10^{-3}$), plus
     a high-`k` (`width_k = 2.5`) test checking the $\tfrac12\sqrt{k_{\mathrm{eff}}^2 - \lambda v^2} + \lambda v^4/4$
     single-well closure.
3. **Bind `R5`/`R6` fixtures, completed-quartic contrast, and 2-particle outer factorization (`R9`):**
   - Bind the `R5`/`R6` Cadabra2 extensions in [`phi4_momentum.rs`](../nested_fock_algebra/src/phi4_momentum.rs).
   - Add a numerical witness in [`tests/phi4_momentum_sirk.rs`](../fock_sirk/tests/phi4_momentum_sirk.rs)
     on $|2m, 2m\rangle - |2m - 2, 2m + 2\rangle$ contrasting bare exchange
     ($-2\,\mathrm{chainCoef}(m) < 0$) against the completed continuous-integral Gram quartic ($\ge 0$).
   - Add a **2-particle outer factorization** SIRK test evolving $|\psi, \psi\rangle$ under
     $d\Gamma(h)$, checking $P_2(t) = P_1(t)^2$ against `ChapterOuterSemigroupFactorization`
     and dynamically exercising `apply_outer_labels` and $d\Gamma(h)^2 \ne d\Gamma(h^2)$.

*(Scope note: All work stays strictly inside the continuous-momentum `book.tex` Mehler / nested-Fock
and `Hashimoto.md` SIRK framework; frozen lattice/static-jet/Higgs benchmarks are comparison controls only.)*
[`Symbolic plan`](PHI4_ANALYTIC_PLAN.md) · [`Master work order`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md)
