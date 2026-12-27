# Quantum Gravity ($R + \alpha R^2$ Starobinsky) — Analytic and Numerical Plan

> **2026-12-26 FRAMEWORK & REMEDIATION NOTICE:** This plan applies the Dec 2026 PHI4 and QYM lessons strictly inside [`book.tex`](../../timepiece/book.tex)'s nested-Fock / Mehler / SIRK formalism for **Quantum Gravity with the quadratic $R^2$ Starobinsky potential**. Companion Lean formalization plan: [`PLAN_LEAN_SPECIALIST_QG_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QG_FLOW.md).

---

## 1. Hard Framework Contract (`DO / DO NOT`)

| Topic | **DO (Exact `book.tex` Nested-Fock / Mehler / SIRK Formalism)** | **DO NOT (Forbidden Mixing / Overclaim)** |
| :--- | :--- | :--- |
| **Exact Starobinsky exponential wall vs. comparisons** | Retain the exact Jordan→Einstein potential $V(\varphi) = \frac{M^4}{16\alpha}(1 - e^{-\sqrt{2/3}\,\varphi/M})^2$ (operator square $1 - 2E + E^2$) inside $h$ before lifting once as $d\Gamma(h)$ (preserving all inner scalar constants). Keep the unmodified plateau distinct from `WallPot.pot = φ²/4 + V(φ) + σ_a` (added in Lean for the Faris–Lavine comparison `N`, turning the plateau discrete). | **NEVER** substitute a quadratic Taylor truncation or constant mass $m = 1/\sqrt{12\alpha}$ as the full $R^2$ operator of record; **NEVER** hide the $\varphi^2/4 + \sigma_a$ modification. |
| **Continuous $\mathbb{R}^3_k$ vs. `ℤ³` box & direct-Fourier vs. convolution** | Distinguish linear torsion at **frozen** density $e$ (direct-Fourier, zero convolution) from nonlinear products with **dynamical** $e = \det e_i^a$, $1/e$, and $e\mathcal{T}^2$ (genuine momentum convolution inside $h$). Keep `Mom := Fin 3 → ℤ` periodic-box Lean instances distinct from continuous $\mathbb{R}^3_k$. | **NEVER** call frozen-density `qg3DDensity_esa` a theorem for dynamical multiplication $e = \det e_i^a$, or conflate `ℤ³` boxes with continuous $\mathbb{R}^3_k$. |
| **Four-tier QG mass-gap hierarchy** | Keep strictly separate: (1) empty $\Omega_{\mathrm{out}}$ ($d\Gamma(h)\Omega_{\mathrm{out}} = 0$); (2) unshifted 1-particle scalaron floor $E_0 > 0$ (`starobinskyEdge_form_gap`); (3) 1-Universe excitation gap $\lambda_1 - \lambda_0 > 0$ (below plateau $M^4/(16\alpha)$ or confining shear+scalaron, **OPEN**); (4) full indefinite-signature dynamical-$e$ QG (`-P²/(24e)`, **OPEN**). | **NEVER** present `starobinskyEdge_form_gap` or `scalaron_fock_mass_gap` as a proof of Tier 3 or Tier 4. |
| **Shift-Invert SIRK vs. legacy forward-Krylov** | Migrate QG tests to `JointKrylovMethod::ShiftInvert` with the 4-layer telescope ($\varepsilon_{\mathrm{win}} + \varepsilon_{\mathrm{Krylov}} + \varepsilon_{\mathrm{solve}} + \varepsilon_{\mathrm{prec}}$), bilinear `.T` signed Duhamel, and exact IEEE-754 `DyadicRat` JSON certificates. | **NEVER** describe `qg_starobinsky_vielbein_full_sirk` (currently legacy `solve_forward_sirk_with_opts`, **no certificate emitted**) as emitting certified numerical enclosures! |

---

## 2. Present Cadabra2 & Rust Census (2026-12-26)

### Cadabra2 (`docs/*.cdb` — all 6 pass `--strict`, **none SHA-256 locked yet**)
- [`qg_gauge_fixed_hamiltonian.cdb`](qg_gauge_fixed_hamiltonian.cdb) (CHECK 1–2; wired in `prob_kernel::symbolic::tests`)
- [`qg_densitized_hamiltonian.cdb`](qg_densitized_hamiltonian.cdb) (CHECK 1–2; [`VERIFY_QG_DENSITIZED.md`](VERIFY_QG_DENSITIZED.md))
- [`qg_unitarity_check.cdb`](qg_unitarity_check.cdb) (CHECK 1–3; frame-matrix scaling only, not full coordinate Jacobian)
- [`qg_starobinsky_hamiltonian.cdb`](qg_starobinsky_hamiltonian.cdb) (CHECK 1–14; metric-route ADM comparison)
- [`qg_starobinsky_vielbein_hamiltonian.cdb`](qg_starobinsky_vielbein_hamiltonian.cdb) (CHECK 1–5; [`VERIFY_QG_STAROBINSKY_VIELBEIN.md`](VERIFY_QG_STAROBINSKY_VIELBEIN.md))
- [`qg_starobinsky_einstein_frame.cdb`](qg_starobinsky_einstein_frame.cdb) (CHECK 1–10; [`VERIFY_QG_STAROBINSKY_EINSTEIN_FRAME.md`](VERIFY_QG_STAROBINSKY_EINSTEIN_FRAME.md)) — **no Rust test in `prob_kernel/src/symbolic.rs` yet**.

### Rust (`nested_fock_algebra/src/models.rs` & `fock_sirk/tests/`)
- **19 QG builders** in `models.rs` (lines 1705–2600). Notably, the two key pieces exist **only separately**: `qg3d_full_hamiltonian` has cross terms *without* the $R^2$ wall (and emits legacy `fock_sirk/tests/fixtures/qg3d_full_bands.ndjson`); `qg_starobinsky_vielbein_hamiltonian_full` has the exact $1 - 2E + E^2$ $R^2$ wall *without* cross couplings (and emits no certificate).
- **51 tests across 8 `qg_*.rs` files** (`qg_starobinsky_validation` 4, `qg_starobinsky_derivative_variable` 3, `qg_half_density_stone_flow_validation` 9, `qg_tegr_helicity` 3, `qg_action_predictions_validation` 3, `qg_cosmology_validation` 4, `qg_general_relativity_validation` 9, `qg_validation` 16). **0 of 51 tests use `JointKrylovMethod::ShiftInvert`**, **0** `qg_*` fixtures live in `docs/fixtures/`, and **0** dyadic-rational / signed-`.T`-Duhamel live certificate exporters exist.

---

## 3. Analytic / Cadabra2 Work Order (`QGA-1`–`QGA-2`)

| ID | Target files | Deliverable & acceptance criterion |
| :--- | :--- | :--- |
| **`QGA-1`** | `prob_kernel/src/symbolic.rs`, `scripts/verify_cdb_modules.sh` | Add a Rust test covering `qg_starobinsky_einstein_frame.cdb` (CHECK 1–10), and add section `0c` locking SHA-256 digests of all 6 QG `.cdb` modules and new QG fixtures under strict `cadabra2-cli` replay (`FAIL 0`). |
| **`QGA-2`** | `docs/qg_starobinsky_nested_sirk.cdb` *(new)* | Modeled on `phi4_momentum_nested.cdb` §5b/§8b/§8c: exact rational checks for (i) Hermite matrix elements of $e^{-\lambda(a+a^\dagger)}$ and $1 - 2E + E^2$, (ii) signed `.T` Duhamel overlap + outward `amp_floor` on the scalaron fiber, (iii) anharmonic perturbation split $V_{\mathrm{exact}} - \frac12 m^2\varphi^2$ and $[d\Gamma(h_0), d\Gamma(V_{\mathrm{anh}})] = d\Gamma([h_0, V_{\mathrm{anh}}])$, and (iv) exact Jordan→Einstein conformal-weight transformation of *coupled* shear + scalaron terms (tracking where $\psi$ cancels in $\mathcal{S}^2/(16e)$ and where $\partial\psi$ cross terms appear). |

---

## 4. Numerical / Rust Work Order (`QGN-1`–`QGN-4`)

| ID | Target files | Deliverable & acceptance criterion |
| :--- | :--- | :--- |
| **`QGN-1`** | `nested_fock_algebra/src/models.rs` | Build a **coupled full-exponential $R^2$-vielbein** operator combining exact $1 - 2E + E^2$ `starobinskyV` **and** shear/torsion/trace couplings (`eGram` + `eCoupling`) in one Hermite window. |
| **`QGN-2`** | `fock_sirk/src/qg_certificate.rs` *(new)*, `fock_sirk/tests/qg_live_certificate.rs` *(new)* | Migrate QG SIRK tests to `JointKrylovMethod::ShiftInvert` with Hashimoto physical shifts, signed `.T` Duhamel defect, orthogonality defect, Neumann shift margin, and exact IEEE-754 `DyadicRat` JSON export to `docs/fixtures/qg_live_cert_*.json` feeding Lean `ChapterQgLiveCert.lean`. |
| **`QGN-3`** | `fock_sirk/examples/qg_starobinsky_perturbation_sirk.rs` *(new)* | Compare small-field quadratic/quartic perturbation theory against exact-wall `ShiftInvert` SIRK across $\alpha \in [10^{-3}, 10^1]$ (verifying Taylor/perturbation breakdown when the wavepacket samples the exponential wall $\varphi < 0$ or plateau $\varphi > 0$, while SIRK remains certified). |
| **`QGN-4`** | `docs/fixtures/qg_scalaron_sirk_sweep.json` *(new)* | Measure cutoff tail decay $C = 4 \dots 32$ and rank convergence $m = 2 \dots 8$ for the full-exponential scalaron and coupled shear+scalaron models, bound to `docs/NUMERICAL_VALIDATION_GUIDE.md`. |

---

## 5. Honest Boundaries

- **Lean 4 (PROVED, audited strictly `[propext, Classical.choice, Quot.sound]`):**
  - Existing baseline: Tier-2 `starobinskyEdge_form_gap` ($E_0 > 0$), `qg3D_essentiallySelfAdjointOn_core`, `qgFull_esa_farisLavine`, `starobinsky_qgElimFull_esa`, and `vielbeinFock_esa`.
  - **2026-12-27 wave:** [`ChapterQgMomCont.lean`](../../timepiece/BookProof/Qg/ChapterQgMomCont.lean) and [`ChapterQgScalaronExcitationGap.lean`](../../timepiece/BookProof/Qg/ChapterQgScalaronExcitationGap.lean) ([`Work/QgFormalizationAudit.lean`](../../timepiece/Work/QgFormalizationAudit.lean), **26/26**): `QG-1` unconditional Friedrichs/Stone/PVM lift on unmodified `starobinskyEdgeHam`, `QG-2` direct-Fourier continuous-$\mathbb{R}^3_k$ triad/torsion model + `qgJoint_stone_flow` + honest `qg_dynamical_e_fourier_convolution` boundary, `QG-3a` sub-plateau bound state (`8 e α < 3 M⁶`, benchmark `M = 1, α = 1/12`), `QG-3b` confining scalaron discrete excitation gap, and `QG-4` `DensityMix` translation constraint + global spatial `SO(3)` invariance.
  - [`ChapterUnifiedSirkPerturbation.lean`](../../timepiece/BookProof/Sirk/ChapterUnifiedSirkPerturbation.lean) ([`Work/UnifiedSirkPerturbationAudit.lean`](../../timepiece/Work/UnifiedSirkPerturbationAudit.lean), **13/13**): Lean halves of `QG-5`/`QG-6` (4-layer Shift-Invert telescope, signed Duhamel, `[dΓ(A), dΓ(B)] = dΓ([A, B])`, bounded-resolvent Dyson bound).
- **Still OPEN:** `QGA-1`–`QGA-2` and `QGN-1`–`QGN-4` on the Cadabra/Rust side (incl. coupled $R^2$-vielbein model & live `ShiftInvert` dyadic JSON export), plus Lean hard boundaries `QG-7` (dynamical non-frozen $e = \det e_i^a$, exact Morse threshold $\sqrt{K}/a > 1/2$ vs. $8 e \alpha < 3 M^6$, concrete intertwining unitary $W$ onto `qgFlatCore n`, and indefinite-signature BRST spectrum).
- Every Cargo run uses targeted `-p fock_sirk --release --test ...` invocations (never bare workspace `cargo test`).
