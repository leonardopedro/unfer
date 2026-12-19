# Quantum Electrodynamics (U(1) Maxwell & charged-matter boundary) — numerical Hashimoto–SIRK plan

This plan is the QED Rust numerical companion to
[QED analytic plan](QED_ANALYTIC_PLAN.md),
[VERIFY_NESTED_FOCK_ENCLOSURE.md](VERIFY_NESTED_FOCK_ENCLOSURE.md), and
[`PLAN_LEAN_SPECIALIST_QED_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QED_FLOW.md),
upgrading the QED numerical suites to the Shift-Invert Hashimoto–SIRK, signed Duhamel,
and live dyadic-CRT certification architecture of
[PHI4_NUMERICAL_PLAN.md](PHI4_NUMERICAL_PLAN.md).

---

## 1. Present Rust Implementation Census (`61` tests across `10` binaries + `src/qed_certificate.rs` + example)

| Test binary / module | Count | Current solver & scope |
|---|---|---|
| [`tests/qed_validation.rs`](../fock_sirk/tests/qed_validation.rs) | 9 tests | `solve_forward_sirk_with_opts` on discrete-mode QED builders: Casimir cavity $\omega_n = n\pi/d$, one-photon Coulomb law, exact $\gamma \leftrightarrow e^+e^-$ diagonalization vs $O(\alpha)$ vacuum polarization + strong-coupling departure, `[H, Q] = 0`, and Jaynes–Cummings collapse/revival. |
| [`tests/qed_further_validation.rs`](../fock_sirk/tests/qed_further_validation.rs) | 9 tests | `qed_further_validation` physical benchmarks (`solve_forward_sirk_with_opts`). |
| [`tests/qed_precision.rs`](../fock_sirk/tests/qed_precision.rs) | 8 tests | Precision/eigenvalue checks on discrete QED builders. |
| [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | 8 tests | Exact identity between `yang_mills_hamiltonian_with_colors(..., g=0)` (`n_colors = 1`) and free Maxwell, normal-ordered `qed_free_photon(ω)`, coherent phase rotation, static-charge `δE = -g²/ω`, continuous-momentum `QedMomCont` Gauss/projector/certified SIRK checks, and cutoff/rank/width/coupling response sweeps with null controls. |
| [`examples/qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs) | 1 example | Weak-coupling Van Loan `PT0/PT1/PT2` vs Shift-Invert SIRK for displaced static charge and `γ ↔ e⁺e⁻` pair production, plus commutator and 2-particle factorization checks. |
| [`tests/qed_nuclear_astro.rs`](../fock_sirk/tests/qed_nuclear_astro.rs) | 6 tests | Nuclear/astrophysical QED validation (`S38` anchors). |
| [`tests/qed_hong_ou_mandel.rs`](../fock_sirk/tests/qed_hong_ou_mandel.rs) | 5 tests | Two-photon Hong–Ou–Mandel interference (`2` outer bosons). |
| [`tests/qed_extended_validation.rs`](../fock_sirk/tests/qed_extended_validation.rs) | 4 tests | JC $\sqrt{n+1}$ ladder, Poisson statistics, $\zeta(-1) = -1/12$ 1D Casimir force. |
| [`tests/qed_kerr_photon_blockade.rs`](../fock_sirk/tests/qed_kerr_photon_blockade.rs) | 4 tests | Kerr nonlinearity / photon blockade comparison. |
| [`tests/qed_live_certificate.rs`](../fock_sirk/tests/qed_live_certificate.rs) + [`src/qed_certificate.rs`](../fock_sirk/src/qed_certificate.rs) | 5 tests | Exports static free-photon energies `{1/2, 1, 3/2}` (`qed_photon_energy_v1.json`), abelian `g = 0`, `n₀+n₁ ≤ 2` cell (`qed_live_cert_g0n2.json`) for `ChapterQedLiveCert.lean`, and dynamical `phi4-dyadic-crt-certificate/v1` payloads with `DyadicRat::to_lean_rat` literals for `QedMomCont` and displaced static charge (`t = 0.05`, `C = 8`, `m = 4`). |
| [`tests/qed_blockade_statistics.rs`](../fock_sirk/tests/qed_blockade_statistics.rs) | 3 tests | Photon blockade statistics. |

---

## 2. PHI4 Numerical Architecture Transferred to QED

1. **From discrete-mode forward SIRK to continuous-momentum Shift-Invert SIRK:**
   The legacy QED validation suites use `solve_forward_sirk_with_opts` on discrete-mode
   builders and only check static `qed_photon_energy_v1` in `qed_certificate.rs`. PHI4 proved
   that unifying **continuous-momentum Mehler-Hermite coordinates** (`ScalarMomCont` on $L^2(\mathbb{R}^3_k \times \mathbb{R}_\varphi)$), **Shift-Invert Hashimoto–SIRK** (`solve_joint_sirk`),
   and [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs)'s rigorous interval telescope
   $$\varepsilon_{\mathrm{total}} \le \varepsilon_{\mathrm{win}}(C) + \varepsilon_{\mathrm{Krylov}}(m) + \varepsilon_{\mathrm{solve}}(\mathrm{tol}) + \varepsilon_{\mathrm{prec}}(\mathrm{CRT})$$
   yields machine-checked dynamical certificates `ChapterQedDynamicLiveCert.lean` with no
   trusted `f64`. Note that because $h_{\mathrm{QED}}^{\mathrm{cont}}$ is **quadratic** in
   $(k, A)$ (total Hermite degree jump $+2$ instead of PHI4's $+4$), boundary-band window
   truncation $P_C$ only couples the 2-shell band `C - 1 ≤ deg ≤ C` and decays even faster in $C$.
2. **Low-$e$ perturbation theory vs non-perturbative SIRK (`e = √(4πα) ≈ 0.3028` and strong coupling):**
   By comparing Van Loan's $3n \times 3n$ Dyson series ($O(e^0), O(e^1), O(e^2)$) against
   non-perturbative `solve_joint_sirk` on displaced static-charge $h_0 + e\,\vec{A}\cdot\vec{J}$
   and $\gamma \leftrightarrow e^+e^-$, plus checking exact outer commutator reproduction
   $[d\Gamma(h_0), d\Gamma(\vec{A}\cdot\vec{J})] = d\Gamma([h_0, \vec{A}\cdot\vec{J}])$, we bridge
   textbook QED perturbation theory directly to certified Fock-space evolution.

---

## 3. Numerical Work Order (`DN1`–`DN5`)

| ID | Target files | Implementation & acceptance criterion |
|---|---|---|
| **`DN1`** | New `QedMomCont` in `nested_fock_algebra` + [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) | Implement continuous-momentum `QedMomCont` on $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ (`h_QED^cont = ½|π_A|² + ½(|k|²|A|² - (k·A)²)`), with exact coordinate-parity windows, verified continuous Gauss commutation `[k·π_A, H] = 0`, transverse/longitudinal projector split, and `solve_joint_sirk` + `sm_defect::amplitude_interval_terms` certification. |
| **`DN2`** | New `fock_sirk/examples/qed_perturbation_sirk.rs` (follow [`examples/phi4_perturbation_sirk.rs`](../fock_sirk/examples/phi4_perturbation_sirk.rs)) | Compute Van Loan `PT0/PT1/PT2` ($O(e), O(e^2), O(e^3)$ scaling) vs `solve_joint_sirk` (`m = 6`, `amplitude_interval_terms`) across $e \in \{0.001, 0.01, 0.1, \sqrt{4\pi\alpha} \approx 0.3028, 1.0\}$ for (a) displaced static-charge $h_0 + e\,\vec{A}\cdot\vec{J}$ and (b) $\gamma \leftrightarrow e^+e^-$ pair production, plus 2-photon commutator `[dΓ(h₀), dΓ(A·J)] = dΓ([h₀, A·J])` and outer factorization `< 1e-13`. |
| **`DN3`** | [`fock_sirk/src/qed_certificate.rs`](../fock_sirk/src/qed_certificate.rs) + [`tests/qed_live_certificate.rs`](../fock_sirk/tests/qed_live_certificate.rs) | Export live real-time `DyadicRat::to_lean_rat` dynamical certificates (`phi4_dyadic_certificate_json`) for `QedMomCont` and displaced static-charge evolution (`t = 0.05`, `C = 8, m = 4`), feeding Lean's `phi4_taylor_duhamel_return_bound` + `crtSystem_47` in `ChapterQedDynamicLiveCert.lean`. |
| **`DN4`** | [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) (or dedicated QED SIRK test) | Run independent cutoff (`C`), Krylov rank (`m`), and `width_k` / coupling `e` response sweeps on `QedMomCont`, plus identical-cell and diagonal-phase `change_of_basis` null controls, confirming strict zero-exclusion on physical responses via `amplitude_interval_terms`. |
| **`DN5`** | CI & verification gates | Keep targeted Cargo suites (`qed_validation`, `qed_extended_validation`, `qed_abelian_reduction`, `qed_live_certificate`), strict `.cdb` replay, `scripts/check-non-claims`, and link checks green (`exit 0`). |

---

## 4. Execution Status

`DN1`–`DN5` are implemented on the `unfer` side and checked with exit 0:

- `DN1`: `QedMomCont` in `nested_fock_algebra/src/qed_momentum.rs`, with unit tests and integration checks in `fock_sirk/tests/qed_abelian_reduction.rs` (Gauss commutator, transverse/longitudinal projectors, parity windows, certified SIRK).
- `DN2`: new example `fock_sirk/examples/qed_perturbation_sirk.rs`.
- `DN3`: dynamical certificate export in `fock_sirk/src/qed_certificate.rs`, tests in `fock_sirk/tests/qed_live_certificate.rs`, outputs in `../target/qed_dynamic_live_cert_fibre.json` and `../target/qed_dynamic_live_cert_static_charge.json`.
- `DN4`: cutoff/rank sweeps, `width_k` and coupling `e` zero-excluding responses, and identical-cell / diagonal-phase null controls in `fock_sirk/tests/qed_abelian_reduction.rs`.
- `DN5`: targeted QED suites, `qed_perturbation_sirk`, strict `scripts/verify_cdb_modules.sh --strict`, `scripts/check-non-claims`, and `scripts/check-links` are green.

The Lean file `ChapterQedDynamicLiveCert.lean` is outside this task scope (`../timepiece`).

## 5. Honest Boundaries

- Certified return/energy intervals never claim a photon mass gap (`irPhoton` and `proca` remain regulator comparisons only), and finite-window charged-matter benchmarks never claim continuum QED UV/renormalization closure.
- All Cargo runs use targeted `-p fock_sirk --release --test ...` or `--example ...` invocations (never bare workspace `cargo test`).
