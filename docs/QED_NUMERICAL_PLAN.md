# Quantum Electrodynamics (U(1) Maxwell & charged-matter boundary) — numerical Hashimoto–SIRK plan

> **2026-12-19 FRAMEWORK & REMEDIATION NOTICE:** Any agent working on QED Rust numerics MUST enforce [`QED_ANALYTIC_PLAN.md`](QED_ANALYTIC_PLAN.md) §1: work strictly in [`book.tex`](../../timepiece/book.tex)'s continuous SIRK / Mehler / nested-Fock formalism (`L²(ℝ³_k × ℝ³_A)` `QedMomCont` and `L²(ℝ³_k × ℝ³_A) ⊗ ℂ⁴` continuous Majorana/Dirac–Maxwell inner operators, with **only the SIRK Krylov subspace discrete**). Legacy `solve_forward_sirk_with_opts` discrete-mode suites ([`tests/qed_validation.rs`](../fock_sirk/tests/qed_validation.rs), etc.) and discrete 4-mode `PairModel` in [`examples/qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs) are **mainstream comparison controls only**. Execute `DN6`–`DN10` (§4) to remediate overnight gaps and bind [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json) against the fixed `.cdb` derivation (`DA6`–`DA10`).

Companion cross-repo plans:
[QED analytic plan](QED_ANALYTIC_PLAN.md) ·
[PHI4 numerical plan](PHI4_NUMERICAL_PLAN.md) ·
[Nested-Fock verification note](VERIFY_NESTED_FOCK_ENCLOSURE.md) ·
[`PLAN_LEAN_SPECIALIST_QED_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QED_FLOW.md)

---

## 1. Hard Framework Contract & Anti-Mixing Guardrails

| Topic | **DO (Exact `book.tex` SIRK / Mehler / Nested-Fock Numerics)** | **DO NOT (Forbidden Mainstream / Discretized Mixing)** |
|---|---|---|
| **Continuous arena vs Krylov truncation** | Run Shift-Invert Hashimoto–SIRK (`solve_joint_sirk`) on continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ ([`QedMomCont`](../nested_fock_algebra/src/qed_momentum.rs)) and continuous Dirac–Maxwell $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A) \otimes \mathbb{C}^4$; only the Krylov rank $m$ and Hermite cutoff $C$ (converging strongly as $C \to \infty$) are solver-internal parameters. | **NEVER** confuse discrete-mode `PairModel` (`photons = [1.0, 1.4, 1.9, 2.5]`), static `{1/2, 1, 3/2}` `qed_photon_energy_v1.json`, or legacy finite-mode `qed_validation` suites with `book.tex` continuous QED. |
| **Outer Quadratic Ordering** | Assemble every minimal-coupling and static-charge term inside `h` before a single outer lift `H = dΓ(h)`; `ChapterSecondQuantizationFriedrichs.lean` guarantees $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$ unconditionally. | **NEVER** introduce outer cubic $e(e^\dagger p^\dagger b + b^\dagger p e)$ creation-annihilation terms as the `book.tex` QED Hamiltonian, and **NEVER** replace $d\Gamma(B^2)$ by $d\Gamma(B)^2$. |
| **Mehler CCR & cross-check** | Pin untruncated unit-width Mehler column entries ($Q_m = b_m^\dagger + b_m$, $P_m = \frac{i}{2}(b_m^\dagger - b_m)$: vacuum mean `27/8`, variance `627/32`, `deg=4` tail `9`, `16` terms) between [`QedMomCont`](../nested_fock_algebra/src/qed_momentum.rs) and [`qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) via Rust tests. | **NEVER** leave Cadabra2 `.cdb` fixtures unbound from Rust (`Q = b†b` went undetected without a Rust cross-check!). |
| **Sound SIRK certificates** | Certify real-time evolutions (`QedMomCont`, `static_charge`, `QedDiracMomCont`) using `amplitude_interval_terms` (`.T` bilinear overlap + `neumann_shift_margin < 1` + `DyadicRat::to_lean_rat`), always asserting `|p_sirk - p_exact| <= duhamel_bound` against dense window truth and testing real-shift $C = 1$ Euclidean contraction $e^{-t h}$. | **NEVER** accept a certificate check that only tests `lo <= hi` without verifying enclosure of exact window evolution, and **NEVER** claim a photon mass gap (`photon_no_one_particle_gap`). |

---

## 2. Present Rust Implementation Census (`63` tests across `10` binaries + `src/qed_certificate.rs` + example)

| Test binary / module | Count | Current solver & role |
|---|---|---|
| [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | 10 tests | **Primary continuous track (`DN1`/`DN4`):** exact `yang_mills_hamiltonian(..., g=0)` reduction + `QedMomCont` continuous Gauss `[k·π_A, H] = 0`, transverse/longitudinal projectors, Shift-Invert SIRK `C = 4, 6` & `m = 4..8` sweeps, zero-excluding `width_k` & `e = 1` responses, and identical-cell / `change_of_basis` nulls. |
| [`tests/qed_live_certificate.rs`](../fock_sirk/tests/qed_live_certificate.rs) + [`src/qed_certificate.rs`](../fock_sirk/src/qed_certificate.rs) | 5 tests | Exports static `{1/2, 1, 3/2}` (`qed_photon_energy_v1.json`) and `g = 0` (`6×6`) cell (`qed_live_cert_g0n2.json`) for [`ChapterQedLiveCert.lean`](../../timepiece/BookProof/Qed/ChapterQedLiveCert.lean), plus dynamical `phi4-dyadic-crt-certificate/v1` payloads (`QedMomCont` `C = 8, m = 4`, 294 states, and displaced static charge, 441 states). |
| [`examples/qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs) | 1 example | Weak-coupling Van Loan `PT0/PT1/PT2` vs Shift-Invert SIRK for continuous `QedMomCont` static charge (`h_0 + e A_0`) + 1-/2-photon commutator & factorization, plus legacy discrete `PairModel` comparison control. |
| [`tests/qed_validation.rs`](../fock_sirk/tests/qed_validation.rs), [`qed_further_validation.rs`](../fock_sirk/tests/qed_further_validation.rs), [`qed_precision.rs`](../fock_sirk/tests/qed_precision.rs), [`qed_nuclear_astro.rs`](../fock_sirk/tests/qed_nuclear_astro.rs), [`qed_hong_ou_mandel.rs`](../fock_sirk/tests/qed_hong_ou_mandel.rs), [`qed_extended_validation.rs`](../fock_sirk/tests/qed_extended_validation.rs), [`qed_kerr_photon_blockade.rs`](../fock_sirk/tests/qed_kerr_photon_blockade.rs), [`qed_blockade_statistics.rs`](../fock_sirk/tests/qed_blockade_statistics.rs) | 48 tests (across 8 binaries) | **Frozen mainstream/discrete comparison controls only** (`solve_forward_sirk_with_opts` on discrete-mode cavity, $\gamma \leftrightarrow e^+e^-$ textbook diagonalization, Jaynes–Cummings, Hong–Ou–Mandel, Kerr blockade). Do not confuse with continuous `book.tex` QED. |

---

## 3. Forensic Audit of the 2026-12-18 `DN1`–`DN5` Execution (Fix in `DN6`–`DN10`)

| Defect ID | Exact Location | What Went Wrong | Required Fix |
|---|---|---|---|
| **QED-N1 (Mainstream discrete `PairModel` instead of `book.tex` Dirac–Maxwell)** | [`qed_perturbation_sirk.rs:189-274`](../fock_sirk/examples/qed_perturbation_sirk.rs#L189-L274) | `PairModel` modeled charged matter as a discrete 4-mode textbook cubic outer Hamiltonian $e(f_e^\dagger f_p^\dagger b + b^\dagger f_p f_e)$ (`photons = [1.0, 1.4, 1.9, 2.5]`), instead of assembling minimal-coupling Majorana/Dirac–Maxwell **inside** `h` on continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A) \otimes \mathbb{C}^4$. | **`DN7`–`DN8`**: Add continuous `QedDiracMomCont` (`book.tex` lines 5274–5300 Majorana matrices + $e\vec{A}\cdot\vec{\alpha}$ inside `h`) and run Van Loan Dyson vs Shift-Invert SIRK on it; label `PairModel` explicitly as a frozen comparison control. |
| **QED-N2 (Unpinned vacuum column & unbound `.cdb` fixture)** | [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | Did not verify the exact untruncated `QedMomCont::unit()` Mehler vacuum column (`mean = 27/8`, `var = 627/32`, `tail_deg4 = 9`, `16` terms) or bind [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json), allowing the `.cdb` `Q = b†b` bug (`DA3`) to pass CI undetected. | **`DN6`**: Add unit + integration assertions pinning the `16`-term untruncated column in `qed_momentum.rs` and binding every rational field of regenerated `qed_rank2_amplitude_bound.json` (`DA6`–`DA10`) in `qed_abelian_reduction.rs`. |
| **QED-N3 (Missing exact-vs-SIRK bound assertion & Euclidean contraction)** | [`tests/qed_live_certificate.rs:110-207`](../fock_sirk/tests/qed_live_certificate.rs#L110-L207) | `check_dynamic_payload` asserted `lo <= hi` and `DyadicRat` formatting without verifying `|p_sirk - p_exact| <= duhamel_bound` against dense window evolution or exercising real-shift $C = 1$ Euclidean contraction `e^{-t h_QED^cont}`. | **`DN9`**: Verify `|p_sirk - p_exact| <= duhamel_bound` in both `qed_dynamic_*_certificate_is_exact_and_transcribable` tests and add a real-shift $C = 1$ Euclidean contraction test on `QedMomCont`. |

---

## 4. PHI4 Numerical Architecture & Remediation Work Order (`DN6`–`DN10`)

- **Status (2026-12-19): `DN6`–`DN10` executed.** `QedDiracMomCont` lives in `qed_momentum.rs` with Clifford/Hermiticity tests; `qed_perturbation_sirk.rs` runs continuous Dirac–Maxwell Dyson vs SIRK, outer 2-photon Gauss invariance, and labels `PairModel` as legacy; `qed_live_certificate.rs` asserts exact-vs-SIRK bounds; `qed_abelian_reduction.rs` holds the real-shift Euclidean contraction test.
- **Done baseline (`DN1`–`DN5`, `2026-12-18`):** `QedMomCont` in [`qed_momentum.rs`](../nested_fock_algebra/src/qed_momentum.rs), [`qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs), dynamical exports in [`qed_certificate.rs`](../fock_sirk/src/qed_certificate.rs) / [`qed_live_certificate.rs`](../fock_sirk/tests/qed_live_certificate.rs), and continuous `QedMomCont` cutoff/rank/response sweeps in [`qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) across the 4-layer telescope ($\varepsilon_{\mathrm{win}}(C)$ with degree-`+2` quadratic boundary band, $\varepsilon_{\mathrm{Krylov}}(m)$, $\varepsilon_{\mathrm{solve}}(\mathrm{tol})$, $\varepsilon_{\mathrm{prec}}(\mathrm{CRT})$).

| ID | Target files | Implementation & acceptance criterion |
|---|---|---|
| **`DN6`** | [`nested_fock_algebra/src/qed_momentum.rs`](../nested_fock_algebra/src/qed_momentum.rs), [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | Pin the untruncated `QedMomCont::unit()` Mehler vacuum column (`mean = 27/8`, `var = 627/32`, `tail_deg4 = 9`, `16` terms, proving $[Q, P] = i$) in unit tests, and bind regenerated [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json) (`DA6`, `DA9`, `DA10`) to live `QedMomCont` + `static_charge` solves in `qed_abelian_reduction.rs`. |
| **`DN7`** | New `QedDiracMomCont` in [`nested_fock_algebra/src/qed_momentum.rs`](../nested_fock_algebra/src/qed_momentum.rs) | Implement continuous-momentum `book.tex` Majorana/Dirac–Maxwell inner operator on `L²(ℝ³_k × ℝ³_A) ⊗ ℂ⁴` (using [`book.tex`](../../timepiece/book.tex) lines 5274–5300 Majorana matrices and minimal coupling $\vec{\alpha}\cdot(\vec{k} - e\vec{A}) + \beta m$ inside `h` before a single outer `dΓ(h)` lift), asserting Hermiticity and spinor Clifford identities. |
| **`DN8`** | [`fock_sirk/examples/qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs) | Run low-`e` Van Loan Dyson (`PT0/PT1/PT2`) vs Shift-Invert `solve_joint_sirk` (`e ∈ {0.001, 0.01, 0.1, √(4πα) ≈ 0.3028, 1.0}`) on continuous `QedDiracMomCont`, add outer 2-photon Gauss invariance `[dΓ(h_QED^cont), dΓ(k·π_A)] = 0` check, and quarantine discrete `PairModel` explicitly as a legacy comparison control. |
| **`DN9`** | [`fock_sirk/tests/qed_live_certificate.rs`](../fock_sirk/tests/qed_live_certificate.rs), [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | Assert `|p_sirk - p_exact| <= duhamel_bound` against dense window evolution in all `qed_live_certificate.rs` dynamical tests (confirming target `ChapterQedDynamicLiveCert.lean` readiness) and add a real-shift $C = 1$ Euclidean contraction test on `QedMomCont`. |
| **`DN10`** | CI & verification gates | Keep targeted Cargo QED suites (`qed_abelian_reduction`, `qed_live_certificate`, `qed_validation`, `qed_extended_validation`), strict `.cdb` replay (`DA10`), `scripts/check-non-claims`, and link gates all green (`exit 0`). |

---

## 5. Honest Boundaries

- Certified return/energy intervals never claim a photon mass gap (`irPhoton` and `proca` remain regulator comparisons only), and [`book.tex`](../../timepiece/book.tex) defines continuous QED directly on $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A \times \dots)$ without lattice discretization or UV renormalization as an existence prerequisite (lines 4003–4008); perturbative UV renormalization only reproduces mainstream textbook series (`DA6`–`DA10` + `DN6`–`DN10` remediate the discrete/mainstream drift).
- All Cargo runs use targeted `-p fock_sirk --release --test ...` or `--example ...` invocations (never bare workspace `cargo test`).
