# Quantum Yang–Mills (SU(3) Weyl gauge) — numerical Hashimoto–SIRK plan

> **2026-12-19 FRAMEWORK & REMEDIATION NOTICE:** Any agent working on QYM Rust code MUST follow [`QYM_ANALYTIC_PLAN.md`](QYM_ANALYTIC_PLAN.md) §1–§2: keep coordinate space and momentum space continuous with **only the SIRK Krylov subspace discrete**. Because spatial derivatives appear strictly in quadratic order on `book.tex`'s decoupled $L^2(\mathbb{R}^3_x \times \mathbb{R}^{3 N_c}_A)$ space (`[W_{ia}, U_{ia}] = 0`), a direct 3D Fourier transform maps $\partial_{x_j} \mapsto i k_j$ directly into momentum **without convolution** — making continuous-momentum `YangMillsMomCont` (`h_0 + g² V_4`) the **primary** continuous numerical benchmark, while continuous 3-profile `qym_magnetic_packet` (classical pullback with Fourier convolution) and 2-mode/lattice tests are comparison/contrast controls. Fix `YangMillsMomCont::window_labels` so it retains all `18` odd-pair degree-4 states, replace the fake 2-mode Schwinger-boson toy in `qym_perturbation_sirk.rs` with real continuous `Q_a^color` / `G_a^(0)` generators (`YN6`–`YN10`), and never conflate 2-mode/lattice diagnostic controls with `book.tex` QYM.

Companion cross-repo plans:
[QYM analytic plan](QYM_ANALYTIC_PLAN.md) ·
[MASS_GAP_SPEC.md](MASS_GAP_SPEC.md) ·
[PLAN_MASS_GAP.md](../PLAN_MASS_GAP.md) ·
[PHI4 numerical plan](PHI4_NUMERICAL_PLAN.md) ·
[`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md)

---

## 1. Hard Framework Contract & Anti-Mixing Guardrails

| Topic | **DO (Exact `book.tex` SIRK / Mehler / Nested-Fock Numerics)** | **DO NOT (Forbidden Mainstream / Discretized Mixing)** |
|---|---|---|
| **Continuous arena vs Krylov truncation** | Run Shift-Invert Hashimoto–SIRK (`solve_joint_sirk`) primarily on continuous direct-Fourier $L^2(\mathbb{R}^3_k \times \mathbb{R}^{3 N_c}_A)$ ([`YangMillsMomCont`](../nested_fock_algebra/src/yang_mills_momentum.rs), `h_0 + g² V_4`, zero convolution), keeping continuous 3-profile `qym_magnetic_packet` as a classical-pullback convolution contrast control; only the Krylov rank $m$ and Hermite cutoff $C$ (converging strongly as $C \to \infty$) are solver-internal parameters. | **NEVER** present periodic lattice tests (`qym_lattice_validation.rs`, $g^2/2$) or 2-mode `qcd_ym_hamiltonian` / `weyl_expression` as the continuous 3D QYM theory, and **NEVER** claim continuous-momentum QYM needs a cubic derivative convolution. |
| **True conserved parity sector** | For `YangMillsMomCont`, use even total-$k$ and even total-$A$ parity (or exact per-coordinate parity only where conserved): magnetic cross terms $-k_i k_j A_{i a} A_{j a}$ and nonabelian quartic cross terms flip coordinate parities in pairs (`18` odd-pair states carrying norm² $= 9 + 9 g^4$ in $h_{\mathrm{QYM}}^{\mathrm{cont}}|0\rangle$). | **NEVER** restrict `YangMillsMomCont::window_labels` to all-12-coordinates-even (`window_labels_of_parity(_, 0)`): it drops `18/67` of the vacuum action column (`33%` of the degree-4 tail norm²!). |
| **True physical generators vs toys** | Verify `[dΓ(Q_a^color), dΓ(h_QYM^cont)] = 0` and `[dΓ(Q_a^color), dΓ(Q_b^color)] = i ε_{abc} dΓ(Q_c^color)` using continuous $Q_a^{\mathrm{color}} = -\varepsilon_{abc} \sum_j A_{j b} \pi_{j c}$ and abelian $G_a^{(0)} = \vec{k}\cdot\vec{\pi}_a$. | **NEVER** substitute an uncoupled 2-mode Schwinger-boson spin-½ algebra (`gauss_generators` in `qym_perturbation_sirk.rs`) that does not commute with the Hamiltonian. |
| **Sound SIRK certificates** | Use [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) (`amplitude_interval_terms` with `.T` bilinear overlap + `neumann_shift_margin < 1` + `DyadicRat::to_lean_rat`) from actual `solve_joint_sirk` runs, asserting `|p_sirk - p_exact| <= duhamel_bound` against dense reference. | **NEVER** pass dense Frobenius Taylor bounds (`qym_dynamic_certificate_json`) off as Shift-Invert SIRK certificates, and **NEVER** validate a certificate without checking `|p_sirk - p_exact| <= duhamel_bound`. |

---

## 2. Present Rust Implementation Census & Forensic Audit of 2026-12-18 (`YN1`–`YN5`)

| Suite / module | Count | What it presently tests |
|---|---|---|
| [`tests/qym_mass_gap.rs`](../fock_sirk/tests/qym_mass_gap.rs) | 10 tests | Gauge-fixed 2-mode `qcd_ym_hamiltonian(g)` nested-Fock structure, $R$-reflection purity, gapless $g=0$ decay (`0.336→0.190→0.122`), stable $g=1$ `N ≤ 8` truncated gap (`0.0912`), `forward_sirk` Ritz bounds, and `certified_mass_gap_parity` seam (`scripts/check-mass-gap-claims` 10↔10 bijection). |
| [`tests/qcd_mass_gap_certified.rs`](../fock_sirk/tests/qcd_mass_gap_certified.rs) | 5 tests | Forward-SIRK T6 certified enclosures `[lo, hi]` on `qcd_ym_hamiltonian(g)` and NDJSON emission (`certified_positive: false` because `δᵒ + δᵉ = 7.438` at `m = 12` exceeds `0.0912`). |
| [`tests/qym_magnetic_packet.rs`](../fock_sirk/tests/qym_magnetic_packet.rs) | 9 tests | Continuous 3-profile `qym_magnetic_packet` action (`23.62315084`), `solve_joint_sirk` (`ShiftInvert`) at $C=3$, exact dense reference (`0.996728`), cutoff tail/rank sweep, certified `ΔP(g)`/`ΔP(width)`, change-of-basis null, real-shift contraction, and `YangMillsMomCont` quartic valley test. |
| [`examples/qym_perturbation_sirk.rs`](../fock_sirk/examples/qym_perturbation_sirk.rs) | 1 example | Weak-coupling $h_0 + g V_3 + g^2 V_4$ check for 2-mode `weyl_expression` and 3-profile `qym_magnetic_packet`: Van Loan `PT0/PT1/PT2` vs SIRK and 2-particle factorization. |
| [`tests/qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs) + [`src/qym_certificate.rs`](../fock_sirk/src/qym_certificate.rs) | 4 tests | Exports deterministic `g = 0.5, n₀+n₁ ≤ 2` (`6×6`, `m = 3`) Gershgorin dyadics (`qym_live_cert_g05n2.json`) for [`ChapterYangMillsLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsLiveCert.lean); exports dynamical `phi4-dyadic-crt-certificate/v1` payloads for `weyl_expression(0.5)` and `qym_magnetic_packet` at `t = 0.05`. |
| [`tests/qym_lattice_validation.rs`](../fock_sirk/tests/qym_lattice_validation.rs) | 7 tests | Frozen periodic lattice comparison control (`g²/2` electric-gap law) — kept strictly separate from continuum gauge-fixed QYM. |

### Forensic Audit of Overnight `YN1`–`YN4` Slips (Fix in `YN6`–`YN10`)

| Defect ID | Exact Location | What Went Wrong | Required Fix |
|---|---|---|---|
| **QYM-N1 (Odd-pair omission in `YangMillsMomCont`)** | [`yang_mills_momentum.rs:231-234`](../nested_fock_algebra/src/yang_mills_momentum.rs#L231-L234) | `YangMillsMomCont::window_labels(max_degree)` delegates to `window_labels_of_parity(max_degree, 0)` (requiring *every* coordinate even). SymPy verification proves `h_QYM^cont |0⟩` populates `18` odd-pair `deg=4` states with norm² $= 9 + 9 g^4$ (`1/3` of the entire degree-4 tail!), which `window_labels` silently drops! | **`YN6`**: Add exact conserved even-total-`k` / even-total-`A` window, pin the untruncated `67`-term vacuum column (`mean = 81/8 + 9 g²`, `var = 3033/32 + 63 g² + 99 g⁴`, `tail_deg4 = 27 + 27 g⁴`), and add continuous `color_charge(a)` / `abelian_gauss(a)`. |
| **QYM-N2 (Fake 2-mode Schwinger-boson toy)** | [`qym_perturbation_sirk.rs:73-101`](../fock_sirk/examples/qym_perturbation_sirk.rs#L73-L101) | `gauss_generators()` built a generic 2-mode Schwinger-boson $\mathfrak{su}(2)$ spin on modes `0, 1` — it does not commute with `weyl_expression` or `qym_magnetic_packet` and is unrelated to continuous gauge transformations. | **`YN7`**: Replace it on `YangMillsMomCont` with physical continuous $Q_a^{\mathrm{color}} = -\varepsilon_{abc}\sum_j A_{jb}\pi_{jc}$ and $G_a^{(0)} = \vec{k}\cdot\vec{\pi}_a$, proving $[d\Gamma(Q_a), d\Gamma(h_{\mathrm{QYM}}^{\mathrm{cont}})] = 0$ and $[d\Gamma(Q_a), d\Gamma(Q_b)] = i\varepsilon_{abc}d\Gamma(Q_c)$. |
| **QYM-N3 (12-coord fibre untested in perturbation & certs; non-SIRK Taylor cert)** | [`qym_perturbation_sirk.rs`](../fock_sirk/examples/qym_perturbation_sirk.rs), [`qym_certificate.rs:406`](../fock_sirk/src/qym_certificate.rs#L406), [`qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs) | Neither `qym_perturbation_sirk.rs` nor `qym_live_certificate.rs` ran on continuous `12`-coord `YangMillsMomCont`; `qym_dynamic_certificate_json` used dense 6×6 Taylor Frobenius bounds instead of SIRK; `qym_live_certificate.rs` never checked `|p_sirk - p_exact| <= duhamel_bound`. | **`YN7`–`YN8`**: Exercise `YangMillsMomCont` in both `qym_perturbation_sirk.rs` and `qym_live_certificate.rs`, assert `|p_sirk - p_exact| <= duhamel_bound`, and quarantine `weyl_expression` / `qym_dynamic_certificate_json` as 2-mode finite controls. |

---

## 3. Why PHI4 Numerical Lessons Change the QYM Pipeline

1. **Shift-Invert Hashimoto–SIRK (`solve_joint_sirk`) vs forward SIRK ([`MASS_GAP_SPEC.md`](MASS_GAP_SPEC.md) §6a):**
   Forward SIRK differencing two unconverged sector Ritz values hit `δᵒ + δᵉ = 7.44` (`lo = -8.01 < 0`). Shift-Invert `solve_joint_sirk` + [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs)'s 4-layer telescope $\varepsilon_{\mathrm{win}}(C) + \varepsilon_{\mathrm{Krylov}}(m) + \varepsilon_{\mathrm{solve}}(\mathrm{tol}) + \varepsilon_{\mathrm{prec}}(\mathrm{CRT})$ encloses real-time and Euclidean evolutions cleanly (`amplitude_interval_terms` excludes 0 on physical `ΔP(g)` and `ΔP(width)` responses).
2. **Real-time dynamical certificates beat constant-`rmax` infinite Gershgorin hypotheses:**
   Constant-`rmax` row bounds fail on unbounded quartic `ymHamiltonian`; dynamical `(V, HV, G, c)` dyadic exports feed [`ChapterYangMillsDynamicLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsDynamicLiveCert.lean) directly (`crtSystem_47` + `phi4_taylor_duhamel_return_bound`).
3. **Convolution-free continuous `h_0 + g² V_4` & comparison `h_0 + g V_3 + g² V_4` Van Loan Dyson + commutator homomorphism:**
   Because spatial derivatives appear strictly quadratically in `book.tex`'s decoupled $(x, A)$ inner operator, direct-Fourier $h_{\mathrm{QYM}}^{\mathrm{cont}}(g) = h_0 + g^2 V_4$ (`YangMillsMomCont`) is **convolution-free** and enters perturbation theory at $O(g^2)$; alongside it, the classical-pullback contrast `qym_magnetic_packet` and 2-mode `weyl_expression` carry $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ ($h_0$ = free Maxwell) + $3n \times 3n$ Van Loan exponential, while verifying $[d\Gamma(A), d\Gamma(B)] = d\Gamma([A, B])$ vs $d\Gamma(A)d\Gamma(B) \neq d\Gamma(AB)$.

---

## 4. Remediation & Next Numerical Work Order (`YN6`–`YN11`, Hybrid Analytic Floor + In-In FRG vs SIRK)

- **Done baseline (`YN1`–`YN5`, `2026-12-18`):** [`qym_perturbation_sirk.rs`](../fock_sirk/examples/qym_perturbation_sirk.rs), 5 new packet SIRK tests in [`qym_magnetic_packet.rs`](../fock_sirk/tests/qym_magnetic_packet.rs), `YangMillsMomCont` in [`yang_mills_momentum.rs`](../nested_fock_algebra/src/yang_mills_momentum.rs), dynamical exports in [`qym_certificate.rs`](../fock_sirk/src/qym_certificate.rs) / [`qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs), and green claim/parity/non-claim gates.

| ID | Target files | Implementation & acceptance criterion |
|---|---|---|
| **`YN6`** | [`nested_fock_algebra/src/yang_mills_momentum.rs`](../nested_fock_algebra/src/yang_mills_momentum.rs) | Fix `YangMillsMomCont::window_labels` to build the exact conserved `(n_k total) mod 2 = 0, (n_A total) mod 2 = 0` sector (retaining all `18` odd-pair `deg=4` states!), add unit tests pinning the untruncated `67`-term vacuum column (`mean = 81/8 + 9 g²`, `var = 3033/32 + 63 g² + 99 g⁴`, `tail_deg4 = 27 + 27 g⁴`, `odd_pair_norm2 = 9 + 9 g⁴`), and add `color_charge(a)` + `abelian_gauss(a)` verifying `[Q_a^color, h_QYM^cont] = 0` and `[Q_a^color, Q_b^color] = i ε_{abc} Q_c^color`. |
| **`YN7`** | [`fock_sirk/examples/qym_perturbation_sirk.rs`](../fock_sirk/examples/qym_perturbation_sirk.rs) | Make continuous direct-Fourier 12-coordinate `YangMillsMomCont` (`SU(2)`, `h_0 + g² V_4`, zero convolution!) the primary Van Loan Dyson vs non-perturbative `solve_joint_sirk` (`g ∈ {0.001..2.0}`) benchmark, compared against the classical-pullback convolution contrast `qym_magnetic_packet` (`h_0 + g V_3 + g² V_4`); replace the fake 2-mode Schwinger-boson toy with physical continuous `[dΓ(Q_a^color), dΓ(Q_b^color)] = i ε_{abc} dΓ(Q_c^color)` and `[dΓ(Q_a^color), dΓ(h_QYM^cont)] = 0` on 1-/2-particle Fock states, and label `weyl_expression` explicitly as a 2-mode comparison cell. |
| **`YN8`** | [`fock_sirk/tests/qym_live_certificate.rs`](../fock_sirk/tests/qym_live_certificate.rs) + [`src/qym_certificate.rs`](../fock_sirk/src/qym_certificate.rs) | Add a continuous `YangMillsMomCont` Shift-Invert dynamical live certificate export, assert `|p_sirk - p_exact| <= duhamel_bound` against dense window evolution on every dynamical certificate test (`weyl`, `packet`, and `YangMillsMomCont`), and mark `qym_dynamic_certificate_json` explicitly as a non-SIRK finite-cell comparison helper. |
| **`YN9`** | [`fock_sirk/tests/qym_magnetic_packet.rs`](../fock_sirk/tests/qym_magnetic_packet.rs) | Once `YA3` regenerates `docs/fixtures/qym_rank2_amplitude_bound.json`, bind every exact rational entry and return interval in Rust to live `qym_magnetic_packet` / `YangMillsMomCont` evaluations (preventing silent `.cdb` drift). |
| **`YN10`** | CI & verification gates | Keep `bash scripts/check-mass-gap-claims`, `bash scripts/check-mass-gap-spec-parity`, `bash scripts/check-non-claims`, targeted Cargo release suites (`qym_mass_gap`, `qcd_mass_gap_certified`, `qym_magnetic_packet`, `qym_live_certificate`), and strict `.cdb` replay all green (`exit 0`). |
| **`YN11`** | `YangMillsMomCont` + `solve_joint_sirk` + in-in FRG (`YA6`) | **Hybrid In-In FRG vs Shift-Invert SIRK Benchmark & Coercivity Floor Check:** (a) Verify the proved unconditional analytic lower bound $\lambda_{\min}(h_{\mathrm{QYM}}^{\mathrm{cont}}) \ge (g^2 / 32)^{1/3}$ on `YangMillsMomCont` ($SU(2)$, `su2MomCont_inner_gap` / `su2MomCont_closure_floor` / `su2MomCont_outer_gap` in [`ChapterYangMillsMomContGap.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsMomContGap.lean)) and general asymmetric `ymHamiltonian` across $g \in [0.1, 2.0]$ under Shift-Invert SIRK; (b) Compare center-of-mass real-time in-in FRG running coupling ($\beta(g) = -\frac{11 N_c}{48\pi^2}g^3$) and gauge-invariant composite glueball pole estimates against non-perturbative `solve_joint_sirk` eigenvalues (strictly benchmark/effective-theory validation; never conflated with the open Clay/OS 4D continuum mass gap). |

---

## 5. Honest Boundaries

- Never upgrade truncated spectral gaps (`0.0912` on `N ≤ 8`), finite Gershgorin cells (`g = 0.5, n ≤ 2`), classical-packet convolution floors, or continuous-momentum nested-Fock form bounds into claims about the open Clay/OS 4D continuum Yang–Mills mass gap (`scripts/check-non-claims`).
- All Cargo runs use targeted `-p fock_sirk --release --test ...` or `--example ...` invocations (never bare workspace `cargo test`).
