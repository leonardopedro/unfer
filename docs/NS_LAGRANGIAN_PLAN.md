# Navier–Stokes (Lagrangian & Unconstrained Compressible) — Analytic and Numerical Plan

> **2026-12-26 FRAMEWORK & REMEDIATION NOTICE:** This plan applies the Dec 2026 PHI4 and QYM lessons strictly inside [`book.tex`](../../timepiece/book.tex)'s nested-Fock / Mehler / SIRK formalism for **Lagrangian Navier–Stokes** and the **most general unconstrained (compressible, no $\operatorname{div} u = 0$ / $\det F = 1$ constraint) Navier–Stokes theory**. Companion Lean formalization plan: [`PLAN_LEAN_SPECIALIST_NS_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_NS_FLOW.md) · [`NS_LAGRANGIAN_OUTER_FOCK_ESA.md`](../../timepiece/NS_LAGRANGIAN_OUTER_FOCK_ESA.md).

---

## 1. Hard Framework Contract (`DO / DO NOT`) — Four Separated NS Operators

| Topic | **DO (Exact `book.tex` Nested-Fock / Mehler / SIRK Formalism)** | **DO NOT (Forbidden Mixing / Stale Practices)** |
| :--- | :--- | :--- |
| **Unconstrained compressible vs. incompressible NS** | Treat **unconstrained compressible barotropic Lagrangian NS** as the general theory: $\rho \det F = \rho_0$ is kinematic, $W(J) = \rho_0 e(\rho_0/J)$ yields variational pressure $p = -dW/dJ = \rho^2 e'(\rho)$ and enthalpy $(1/\rho)\nabla p = \nabla h$, with shear $\mu$ + bulk $\zeta$ viscosity — **no $\det F = 1$ or $\operatorname{div} u = 0$ constraint and no pressure-Poisson inversion**. View finite-$\kappa$ $V_\kappa = \frac{\kappa}{2}\sum_q |(\det F - 1)^{(q)}|^2$ as a quadratic-in-$(J-1)$ weakly compressible special case. | **NEVER** conflate finite-$\kappa$ $V_\kappa$ with the $\kappa \to \infty$ incompressible limit; **NEVER** impose pressure-Poisson elimination on compressible NS; **NEVER** drop cavitation ($J = \det F \to 0^+$) or growth ($e(\rho) \ge c\rho^\gamma$, $\gamma > 1$) hypotheses. |
| **Outer quadratic ordering & constant preservation** | Assemble all kinetic, viscous, barotropic/penalty, and convolution terms **inside** the single inner operator $h$ (preserving all scalar terms per `AGENTS.md`), then lift once as $H = d\Gamma(h)$ (creation left, annihilation right). Empty outer vacuum annihilation $d\Gamma(h)\Omega_{\mathrm{out}} = 0$ comes from the right outer annihilator, never from deleting inner constants. | **NEVER** strip scalar terms to force $\langle 0|h|0\rangle = 0$ (fixes the stale `CHECK 17` claim in `ns_compressible_lagrangian.cdb`!); **NEVER** replace $d\Gamma(B^2)$ by $d\Gamma(B)^2$. |
| **Momentum-space convolution vs. direct-Fourier** | Unlike $\lambda\phi^4$, QED, QYM, and SM bosonic sectors (which are direct-Fourier with zero convolution), NS **genuinely requires momentum-space convolution** for advection $u_j \partial_j u_i$, Lagrangian $\det(I + \nabla\xi)$, and compressible $(1/\rho)\partial_i p = r \star (iqp)$ / $(\partial f)(\partial g)$. Label finite-mode torus $K$ Galerkin tests explicitly as discrete-$K$ regularizations vs. continuous-momentum `book.tex`. | **NEVER** mix same-momentum parcel polynomials (`spHam`) with full spatial momentum convolution without flagging the difference, and **NEVER** present rank-1 single-mode $\det(I + i\ell\otimes\xi) \mapsto 0$ collapse as a valid elimination. |
| **Four-tier mass-gap honesty** | Keep strictly separate: (1) empty $\Omega_{\mathrm{out}}$ ($n=0$); (2) unshifted floor $\lambda_0(h) \ge \mu > 0$ (only where confined, e.g. `lagCanData` harmonic $\nu Q^2$ with $\omega = \sqrt{2\nu}$); (3) excitation gap (compressible acoustic dispersion $\omega = c|k|$ is **gapless** as $k \to 0$!); (4) classical NS PDE regularity / shocks (`Contention D5`, **OPEN**). | **NEVER** call `lagCanData`'s harmonic oscillator gap $\sqrt{2\nu}$ a physical NS mass gap, and **NEVER** claim operator unitary-flow completeness proves classical Clay NS PDE global regularity. |
| **Shift-Invert SIRK vs. legacy forward-Krylov** | Migrate NS numerics to `JointKrylovMethod::ShiftInvert` with 4-layer telescope ($\varepsilon_{\mathrm{win}} + \varepsilon_{\mathrm{Krylov}} + \varepsilon_{\mathrm{solve}} + \varepsilon_{\mathrm{prec}}$), bilinear `.T` signed Duhamel (for real-symmetric $H_{\mathrm{sp}}/h_{\mathrm{lag}}(f=0)$; document the sign flip $C H_{\mathrm{NS}} C = -H_{\mathrm{NS}}$ for signed KvN!), and exact IEEE-754 `DyadicRat` JSON exports. | **NEVER** treat legacy `solve_forward_sirk_with_opts` float Ritz bands (which fail to capture $\kappa \ge 4$ at fixed depth!) or pure `f64` DFT algebraic tests as certified `ShiftInvert` SIRK enclosures. |

---

## 2. Present Cadabra2 & Rust Census (2026-12-26)

### Cadabra2 (`docs/*.cdb` — all pass `--strict`, **none SHA-256 locked yet**)
- [`ns_compressible_lagrangian.cdb`](ns_compressible_lagrangian.cdb) (CHECK 1–19): unconstrained barotropic compressible Lagrangian NS — **two stale defects to fix (`NSA-1`, `NSA-2`)**: cites missing `docs/VERIFY_NS_COMPRESSIBLE.md`, and CHECK 17 still states the superseded scalar-stripping rule.
- [`ns_lagrangian_hamiltonian.cdb`](ns_lagrangian_hamiltonian.cdb) (CHECK 1–19), [`ns_eulerian_to_lagrangian_hamiltonian.cdb`](ns_eulerian_to_lagrangian_hamiltonian.cdb) (CHECK 1–8), [`faris_lavine_n_ns_lagrangian.cdb`](faris_lavine_n_ns_lagrangian.cdb) (CHECK 1–6), [`ns_kvn_equation.cdb`](ns_kvn_equation.cdb) (CHECK 1–8), [`ns_pressure_constraint.cdb`](ns_pressure_constraint.cdb) (CHECK 1–6), [`ns_pressure_poisson.cdb`](ns_pressure_poisson.cdb) (CHECK 1–5), [`ns_qg_fourier_elimination.cdb`](ns_qg_fourier_elimination.cdb) (A1–E3).

### Rust (`nested_fock_algebra/` & `fock_sirk/`)
- **Library gap:** `nested_fock_algebra/src/` has only legacy Eulerian/BRST builders in `models.rs` — **no** `ns_lagrangian.rs` / `ns_compressible.rs`, and `fock_sirk/src/` has **no** `ns_certificate.rs`.
- **Test suites (all SIRK tests still use legacy `solve_forward_sirk_with_opts`):**
  - [`ns_compressible_lagrangian_validation.rs`](../fock_sirk/tests/ns_compressible_lagrangian_validation.rs) (**12 tests**): pure `f64` DFT/algebra checks of CHECK 1–19 (zero Fock, zero SIRK, cites missing `VERIFY_NS_COMPRESSIBLE.md`).
  - [`ns_lagrangian_sirk_certified.rs`](../fock_sirk/tests/ns_lagrangian_sirk_certified.rs) (**4 tests**): legacy forward-SIRK Ritz bands (documents fixed-depth failure for $\kappa \ge 4$).
  - [`ns_lagrangian_validation.rs`](../fock_sirk/tests/ns_lagrangian_validation.rs) (**7 tests**): canonical oscillator, `dΓ`, legacy forward-SIRK, Ehrenfest, `V_κ`.
  - [`ns_penalty_lyapunov_validation.rs`](../fock_sirk/tests/ns_penalty_lyapunov_validation.rs) (**10 tests**): 2D-interaction face of `NsLagrangianDetFL` on Galerkin Hermite $m = 0,1,2$ sectors (no SIRK).
  - [`ns_sm_qg_momentum_convolution_validation.rs`](../fock_sirk/tests/ns_sm_qg_momentum_convolution_validation.rs) (**6 NS tests**): discrete periodic-grid product↔convolution checks.

---

## 3. Analytic / Cadabra2 Work Order (`NSA-1`–`NSA-4`)

| ID | Target files | Deliverable & acceptance criterion |
| :--- | :--- | :--- |
| **`NSA-1`** *(DONE)* | [`docs/VERIFY_NS_COMPRESSIBLE.md`](VERIFY_NS_COMPRESSIBLE.md) | **DONE.** Documents CHECK 1–19, SHA-256 digests, strict replay command, Lean 4 correspondence, and honest boundaries ($e(\rho)$ growth, cavitation $J > 0$, non-barotropic extension). |
| **`NSA-2`** | [`docs/ns_compressible_lagrangian.cdb`](ns_compressible_lagrangian.cdb) | Repair stale `CHECK 17` scalar-stripping prose: preserve inner constants explicitly, verify $d\Gamma(h + cI) = d\Gamma(h) + c N_{\mathrm{out}}$ and $d\Gamma(h)\Omega_{\mathrm{out}} = 0$ from the right outer annihilator (label legacy scalar-stripping strictly as a comparison convention per `AGENTS.md`). |
| **`NSA-3`** | [`docs/ns_compressible_lagrangian.cdb`](ns_compressible_lagrangian.cdb) | Extend with: (i) general **non-barotropic** compressible thermodynamics ($e(\rho, s)$, $p = \rho^2\partial_\rho e$, $T = \partial_s e$, entropy production $\dot s = \Phi/(\rho T) \ge 0$); (ii) explicit **shear $\mu$ + bulk $\zeta$ viscous dissipation tensor** $\Phi \ge 0$ in material coordinates; (iii) quadratic $e(\rho) = \frac{\kappa}{2\rho_0}(J-1)^2$ / $c^2 \to \infty$ limit recovering `NsLagrangianDetFL`'s $V_\kappa$; and (iv) exact rational rank-2 `.T` signed Duhamel + perturbation vertex checks. |
| **`NSA-4`** | `scripts/verify_cdb_modules.sh` | Add section `0a-NS` locking SHA-256 digests of all 8 NS `.cdb` modules and new NS JSON fixtures under strict `cadabra2-cli` replay (`FAIL 0`). |

---

## 4. Numerical / Rust Work Order (`NSN-1`–`NSN-4`)

| ID | Target files | Deliverable & acceptance criterion |
| :--- | :--- | :--- |
| **`NSN-1`** | `nested_fock_algebra/src/ns_lagrangian.rs` *(new)* | Promote canonical 1-parcel, `V_κ` penalty, and **unconstrained compressible barotropic** Lagrangian inner Hamiltonians + `dΓ` enclosures out of ad-hoc test helpers into the library (preserving all inner scalar constants). |
| **`NSN-2`** | `fock_sirk/src/ns_certificate.rs` *(new)* | Migrate NS SIRK validation from legacy `solve_forward_sirk_with_opts` to `JointKrylovMethod::ShiftInvert`, exporting IEEE-754 `DyadicRat` JSON (`(V, HV, G, c)`, `neumann_shift_margin`, `orthogonality_defect`, `.T` signed Duhamel intervals) feeding Lean `ChapterNsLiveCert.lean` — curing the $\kappa \ge 4$ forward-Krylov failure. |
| **`NSN-3`** | [`fock_sirk/tests/ns_compressible_lagrangian_validation.rs`](../fock_sirk/tests/ns_compressible_lagrangian_validation.rs) | Add `dΓ(h_cmp)` outer enclosure, $n$-parcel return factorization $|A_n| = |A_1|^n$, acoustic-to-nonlinear barotropic crossover, and `ShiftInvert` SIRK assertions (`|p_sirk - p_exact| <= duhamel_bound`), distinguishing gapless acoustic $\omega = c|k|$ from confined oscillator $\omega = \sqrt{2\nu}$. |
| **`NSN-4`** | `fock_sirk/tests/ns_perturbation_sirk.rs` *(new)* | Low-$\mathrm{Re}$ / small-compressibility / small-$\kappa$ Dyson perturbation vs. non-perturbative `ShiftInvert` SIRK crossover, verifying $[d\Gamma(h_0), d\Gamma(V)] = d\Gamma([h_0, V])$ vs. $d\Gamma(h_0)d\Gamma(V) \neq d\Gamma(h_0 V)$ and 2-parcel `Sym²` factorization. |

---

## 5. Honest Boundaries

- In Lean 4, [`ChapterNsCompressibleLagrangian.lean`](../../timepiece/BookProof/Ns/ChapterNsCompressibleLagrangian.lean) ([`Work/NsCompressibleAudit.lean`](../../timepiece/Work/NsCompressibleAudit.lean), **32/32** strictly `[propext, Classical.choice, Quot.sound]`) now proves the unconstrained compressible barotropic Lagrangian NS thermodynamics, Legendre duality, cavitation barrier, $V_\kappa$ special case, unconditional `CompLagNsData` Koopman ESA & $d\Gamma$ lifts, gapless acoustic fiber with Friedrichs conservation, `DensityMix` translation invariance, Borel PVM, `nsSp_outerStoneFlow_eq_gammaBosonic`, and Schwartz density-weighted pressure & gradient-product convolutions; [`ChapterUnifiedSirkPerturbation.lean`](../../timepiece/BookProof/Sirk/ChapterUnifiedSirkPerturbation.lean) ([`Work/UnifiedSirkPerturbationAudit.lean`](../../timepiece/Work/UnifiedSirkPerturbationAudit.lean), **13/13**) proves the 4-layer Shift-Invert telescope, signed Duhamel remainder, KvN `.T` sign flip, and bounded-resolvent Dyson bound. `ChapterNsLagrangianComparisonEsa.lean` proves `lagComparison_esa` and `lagKoopman_esa` unconditionally at finite Galerkin mode set $K$ and finite $\kappa \ge 0$. **Still OPEN:** `NSA-2`–`NSA-4` and `NSN-1`–`NSN-4` on the Cadabra/Rust side (incl. live `ShiftInvert` dyadic JSON export fixtures).
- Unitary-flow completeness on a Hilbert space does **not** prove global smooth existence/uniqueness of the classical compressible or incompressible Navier–Stokes PDE (`Contention D5`), nor exclude cavitation ($J \to 0^+$) or shocks.
- Every numerical check uses targeted Cargo invocations (never bare workspace `cargo test`).
