# Quantum Yang–Mills (SU(3) Weyl gauge) — numerical Hashimoto–SIRK plan

This plan is the QYM Rust numerical companion to
[QYM analytic plan](QYM_ANALYTIC_PLAN.md),
[MASS_GAP_SPEC.md](MASS_GAP_SPEC.md),
[PLAN_MASS_GAP.md](../PLAN_MASS_GAP.md), and
[`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md),
applying the numerical verification architecture of
[PHI4_NUMERICAL_PLAN.md](PHI4_NUMERICAL_PLAN.md) (`V1`–`V4` and `W1`–`W5`).

---

## 1. Present Rust Implementation Census

| Suite / module | Count | What it presently tests |
|---|---|---|
| [`tests/qym_mass_gap.rs`](../fock_sirk/tests/qym_mass_gap.rs) | 10 tests | Gauge-fixed 2-mode `qcd_ym_hamiltonian(g)` nested-Fock structure, $R$-reflection purity, gapless $g=0$ decay (`0.336→0.190→0.122`), stable $g=1$ `N ≤ 8` truncated gap (`0.0912`), `forward_sirk` Ritz bounds, and `certified_mass_gap_parity` seam (`scripts/check-mass-gap-claims` 10↔10 bijection). |
| [`tests/qcd_mass_gap_certified.rs`](../fock_sirk/tests/qcd_mass_gap_certified.rs) | 5 tests | Forward-SIRK T6 certified enclosures `[lo, hi]` on `qcd_ym_hamiltonian(g)` and NDJSON emission (`certified_positive: false` because `δᵒ + δᵉ = 7.438` at `m = 12` exceeds `0.0912`). |
| [`tests/qym_magnetic_packet.rs`](../fock_sirk/tests/qym_magnetic_packet.rs) | 9 tests | Continuous 3-profile `qym_magnetic_packet` action (`23.62315084`), `solve_joint_sirk` + `JointKrylovMethod::ShiftInvert` at $C=3$, exact dense reference comparison (`0.996728`), cutoff tail/rank sweep, certified coupling and width responses, change-of-basis null control, real-shift contraction and continuous-fibre valley test. |
| [`examples/qym_perturbation_sirk.rs`](../fock_sirk/examples/qym_perturbation_sirk.rs) | 1 example | Weak-coupling $h_0 + g V_3 + g^2 V_4$ check for `weyl_expression` and `qym_magnetic_packet`: commutators, Gauss algebra, Van Loan `PT0/PT1/PT2`, SIRK certification and 2-particle outer factorization. |
| [`tests/qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs) + [`src/qym_certificate.rs`](../fock_sirk/src/qym_certificate.rs) | 4 tests | Exports deterministic `g = 0.5, n₀+n₁ ≤ 2` (`6×6`, `m = 3`) Gershgorin dyadics (`qym_live_cert_g05n2.json`) consumed by `ChapterYangMillsLiveCert.lean`; exports dynamical dyadic `phi4_dyadic_certificate_json` payloads and `DyadicRat::to_lean_rat` literals for `weyl_expression(0.5)` and `qym_magnetic_packet` at `t = 0.05`. |
| [`tests/qym_lattice_validation.rs`](../fock_sirk/tests/qym_lattice_validation.rs) | 7 tests | Frozen periodic lattice comparison control (`g²/2` electric-gap law) — kept strictly separate from continuum gauge-fixed QYM. |

---

## 2. Why PHI4 Numerical Lessons Change the QYM Pipeline

1. **Forward SIRK (`MASS_GAP_SPEC.md` §6a) vs Shift-Invert Hashimoto–SIRK (`solve_joint_sirk`):**
   On the deeply squeezed two-mode `qcd_ym_hamiltonian(g)` with unconstrained forward SIRK,
   [`MASS_GAP_SPEC.md`](MASS_GAP_SPEC.md) §6a measured that differencing two unconverged sector
   Ritz values yields `δᵒ + δᵉ = 7.44` (`lo = -8.01 < 0`) regardless of coupling or shift
   schedule. By contrast, PHI4's pipeline uses **Shift-Invert Hashimoto–SIRK (`solve_joint_sirk`)**
   with physical shifts $\gamma_j = (N - jd)/t$, window truncation $P_C$, and [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs)'s
   **4-layer numerical error telescope**:
   $$\varepsilon_{\mathrm{total}} \le \varepsilon_{\mathrm{win}}(C) + \varepsilon_{\mathrm{Krylov}}(m) + \varepsilon_{\mathrm{solve}}(\mathrm{tol}) + \varepsilon_{\mathrm{prec}}(\mathrm{CRT}),$$
   enclosing real-time dynamics $|\langle\psi, e^{-itH}\psi\rangle|^2$ and Euclidean contraction
   $e^{-tH}$ with zero sampled-point fragility (`amplitude_interval_terms` excludes 0 on
   physical coupling/width responses once Krylov rank `m ≥ 4`).
2. **Real-time dynamical live certificates beat constant-`rmax` infinite Gershgorin hypotheses:**
   Constant-`rmax` tail row sums cannot hold on the unbounded quartic `ymHamiltonian`; exporting
   Shift-Invert `(V, HV, G, c)` as `DyadicRat::to_lean_rat` payloads feeds Lean's
   `phi4_taylor_duhamel_return_bound` and `crtSystem_47` directly on finite-moment states.
3. **Weak-coupling Dyson cross-check + non-perturbative crossover:**
   Splitting $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ (where $h_0$ is free Maxwell QED) gives
   an exact quadratic-in-$g$ perturbation series up to $O(g^2)$ via a $3n\times 3n$ Van Loan
   block exponential. Comparing $O(g^0), O(g^1), O(g^2)$ perturbation theory against non-perturbative
   Shift-Invert SIRK separates perturbative 3-gluon/4-gluon kinematics from the strong-coupling
   non-perturbative regime (`g ~ 1..2`), while verifying outer commutator reproduction
   $[d\Gamma(A), d\Gamma(B)] = d\Gamma([A, B])$ vs $d\Gamma(A)d\Gamma(B) \neq d\Gamma(AB)$.

---

## 3. Numerical Work Order (`YN1`–`YN5`)

| ID | Target files | Implementation & acceptance criterion |
|---|---|---|
| **`YN1`** | New [`fock_sirk/examples/qym_perturbation_sirk.rs`](../fock_sirk/tests/qym_magnetic_packet.rs) (follow [`examples/phi4_perturbation_sirk.rs`](../fock_sirk/examples/phi4_perturbation_sirk.rs)) | Implement $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ for `weyl_expression(g)` and `qym_magnetic_packet`: (a) verify $\|[d\Gamma(h_0), d\Gamma(V_{3,4})]\Phi - d\Gamma([h_0, V_{3,4}])\Phi\| < 10^{-12}$ and $\|[d\Gamma(G_a), d\Gamma(G_b)]\Phi - i f_{abc}d\Gamma(G_c)\Phi\| < 10^{-12}$ on 1-, 2-, and 3-particle Fock states vs $O(10)$ product mismatches; (b) compare Van Loan `PT0/PT1/PT2` ($O(g), O(g^2), O(g^3)$ scaling from $g=0.01 \to 0.001$) against `solve_joint_sirk` (`m = 6`, `amplitude_interval_terms`) for $g \in \{0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0\}$; (c) verify 2-particle outer factorization $\|A_2 - \Gamma(U_1)\| < 10^{-12}$. |
| **`YN2`** | [`fock_sirk/tests/qym_magnetic_packet.rs`](../fock_sirk/tests/qym_magnetic_packet.rs) | Expand `qym_magnetic_packet.rs` with (a) `C`-cutoff tail decay & fixed-rank `m`-sweep (`m = 2..8`) establishing Krylov convergence, (b) `ΔP(g)` and `ΔP(width)` paired interval responses using `sm_defect::amplitude_interval_terms` (excluding 0) plus identical-cell and diagonal-phase `change_of_basis` null controls, and (c) real-shift `C = 1` Euclidean contraction `e^{-tH}` verification. |
| **`YN3`** | New `YangMillsMomCont` in `nested_fock_algebra` | Build the parity-even continuous-momentum QYM fibre on $L^2(\mathbb{R}^3_k \times \mathbb{R}^{3 N_c}_A)$ (`SU(2)` 12-coordinate benchmark with exact per-coordinate parity windows, mirroring `ScalarMomCont`), confirming nonabelian Simon-valley stabilization vs free-Maxwell limit at $g \to 0$. |
| **`YN4`** | [`fock_sirk/src/qym_certificate.rs`](../fock_sirk/src/qym_certificate.rs) + [`tests/qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs) | Add `DyadicRat::to_lean_rat` dynamical live certificate emission (`phi4_dyadic_certificate_json`) for `weyl_expression(0.5)` and `qym_magnetic_packet` at `t = 0.05`, targeting Lean `ChapterYangMillsDynamicLiveCert.lean` (`crtSystem_47` + `phi4_taylor_duhamel_return_bound`). *(Do **not** modify frozen `qym_live_cert_g05n2.json` or break `scripts/check-mass-gap-claims` §4 bijection on `qym_mass_gap.rs`.)* |
| **`YN5`** | CI & verification gates | Keep `bash scripts/check-mass-gap-claims`, `bash scripts/check-mass-gap-spec-parity`, `bash scripts/check-non-claims`, targeted release suites (`qym_mass_gap`, `qcd_mass_gap_certified`, `qym_magnetic_packet`, `qym_live_certificate`), and strict `.cdb` replay all green (`exit 0`). |

---

## 4. Execution Status

`YN1`–`YN5` are implemented on the `unfer` side and checked with exit 0:

- `YN1`: new example `fock_sirk/examples/qym_perturbation_sirk.rs`.
- `YN2`: new tests in `fock_sirk/tests/qym_magnetic_packet.rs`.
- `YN3`: new `YangMillsMomCont` in `nested_fock_algebra/src/yang_mills_momentum.rs` with unit tests.
- `YN4`: dynamical certificate export in `fock_sirk/src/qym_certificate.rs`, tested in `fock_sirk/tests/qym_live_certificate.rs`, with output files in `../target/` (`qym_dynamic_live_cert_weyl.json`, `qym_dynamic_live_cert_packet.json`).
- `YN5`: `scripts/check-mass-gap-claims`, `scripts/check-mass-gap-spec-parity`, `scripts/check-non-claims`, strict `scripts/verify_cdb_modules.sh --strict`, and the targeted release suites all pass.

The frozen fixture `docs/fixtures/qym_live_cert_g05n2.json` is unchanged.

## 5. Honest Boundaries

- Never upgrade truncated spectral gaps (`0.0912` on `N ≤ 8`), finite Gershgorin cells (`g = 0.5, n ≤ 2`), or packet floors into claims about the continuum Yang–Mills mass gap (`scripts/check-non-claims`).
- All Cargo runs use targeted `-p fock_sirk --release --test ...` or `--example ...` invocations (never bare workspace `cargo test`).
