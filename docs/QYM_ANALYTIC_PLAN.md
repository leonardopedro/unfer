# Quantum Yang–Mills (SU(3) Weyl gauge) — analytic and Cadabra2 plan

> **2026-12-19 FRAMEWORK ENFORCEMENT:** Any agent executing QYM analytic/symbolic work MUST read **§1** before touching any `.cdb`, `.json`, or `.rs` file. All QYM derivations stay strictly inside [`book.tex`](../../timepiece/book.tex)'s continuous SIRK / Mehler / nested-Fock formalism (`L²(ℝ⁹⁹ × ℤ₂³¹)` jet space, continuous `L²(ℝ³_k × ℝ^{3 N_c}_A)` parity-even fibre, or continuous 3-profile `qym_magnetic_packet`) — **never** coordinate-space lattices (`qym_lattice_validation`, $g^2/2$), finite-difference curls, frozen single-point $\vec{k}$, 2-level qubit truncations (`range(2)`), wrong CCR operators (`Q = b† b`), or fake 2-mode Schwinger-boson toys.

Companion cross-repo plans:
[QYM numerical plan](QYM_NUMERICAL_PLAN.md) ·
[QED analytic plan](QED_ANALYTIC_PLAN.md) ·
[PHI4 analytic plan](PHI4_ANALYTIC_PLAN.md) ·
[MASS_GAP_SPEC.md](MASS_GAP_SPEC.md) ·
[PLAN_MASS_GAP.md](../PLAN_MASS_GAP.md) ·
[`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md) ·
[`book.tex`](../../timepiece/book.tex)

---

## 1. Hard Framework Contract & Anti-Mixing Guardrails (READ BEFORE TOUCHING ANY FILE)

| Topic | **DO (Exact `book.tex` SIRK / Mehler / Nested-Fock Formalism)** | **DO NOT (Forbidden Mainstream / Discretized Mixing)** |
|---|---|---|
| **Continuous coordinate & momentum arena** | Keep every coordinate continuous: (a) `L²(ℝ⁹⁹ × ℤ₂³¹)` jet core for `ymHamiltonian`, (b) `L²(ℝ³_k × ℝ^{3 N_c}_A)` continuous-momentum parity-even fibre `h_QYM^cont` (`12` coords for $SU(2)$, `27` for $SU(3)$, integrals $\int_{\mathbb{R}^3} d^3k\prod dA_{ja}$), and (c) continuous 3-profile packet convolution ([`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb)). **ONLY the Krylov subspace in SIRK is discrete — NEVER coordinate space and NEVER momentum space.** | **NEVER** use a spatial lattice or finite-difference curl `(A_{x+\hat r} - A_x)/a` (`qym_lattice_validation`, `g²/2`), **NEVER** freeze momentum to a single point $\vec{k} = (0,0,1)$, **NEVER** truncate Mehler modes to 2-level qubits `range(2)` where $[Q, P] \neq i$, and **NEVER** replace physical Gauss generators by a 2-mode Schwinger-boson toy. |
| **Mehler CCR & HO convention hygiene** | [`YangMillsMomCont`](../nested_fock_algebra/src/yang_mills_momentum.rs) and `qym_magnetic_packet` use unit-width continuous Mehler ladders $Q_m = b_m^\dagger + b_m$ and $P_m = \frac{i}{2}(b_m^\dagger - b_m) = -i\partial_{q_m}$ ($[Q_m, P_n] = +i\delta_{mn}$, $Q_m|0\rangle = |1_m\rangle \neq 0$). Keep clearly distinct the 2-mode diagnostic [`weyl_expression`](../fock_sirk/src/qym_certificate.rs#L91), which uses standard HO ladders $(b^\dagger+b)/\sqrt{2}$, $i(b^\dagger-b)/\sqrt{2}$ (`0.5` factor!). | **NEVER** define $Q$ as $b^\dagger b$ (the QED `qed_a3_coord` bug that zeroed the magnetic field on $|0\rangle$!), **NEVER** substitute classical commuting Poisson brackets for quantum Mehler commutators, and **NEVER** mix unit-width Mehler and $1/\sqrt{2}$ HO conventions inside the same calculation. |
| **Conserved parity sector of `h_QYM^cont`** | On $L^2(\mathbb{R}^3_k \times \mathbb{R}^{3 N_c}_A)$, cross terms $-k_i k_j A_{i a} A_{j a}$ and $-A_{j b} A_{k c} A_{k b} A_{j c}$ flip individual coordinate parities in **pairs** while conserving `(n_k total) mod 2` and `(n_A total) mod 2`! Always retain the `18` odd-pair states (`deg = 4`, norm² $= 9 + 9 g^4$) when analyzing the continuous fibre column. | **NEVER** restrict `h_QYM^cont` to an all-even-per-coordinate window (`window_labels_of_parity(_, 0)`): that silently drops one third of the entire degree-4 tail! |
| **Outer Quadratic Ordering** | Assemble EVERY electric, cubic cross, quartic magnetic, and Weyl-ordered term **inside** the single inner operator $h$, then apply a **single** outer quadratic lift $H = d\Gamma(h) = \sum_{ij} \langle e_i, h\,e_j\rangle C^\dagger(e_i) A(e_j)$ over continuous orthonormal functions. `ChapterSecondQuantizationFriedrichs.lean` proves $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$ unconditionally on `hbosonicFock`. | **NEVER** replace $d\Gamma(B^2)$ by $d\Gamma(B)^2$, **NEVER** add outer number-changing quartic terms, and **NEVER** identify ghost-vacuum decoupling with a physical BRST quotient `ker Ω / im Ω`. |
| **Mass-gap & continuum discipline** | [`book.tex`](../../timepiece/book.tex) (lines 4003–4008) defines the continuous field theory directly in `L²(ℝ⁹⁹ × ℤ₂³¹)` / `L²(ℝ³_k × ℝ^{3 N_c}_A)` without lattice spacing; what remains open for QYM is proving `0 < ritzInf (ymHamiltonian ...) (polyGaussCore (d := 99))` (`Y2`), `ℓ²(Conf) ≃ₗᵢ bosonicFock` (`Y3`), `HamControlsChargeOnCore` (`Y4`), and the continuum/OS mass-gap statement. | **NEVER** claim a truncated matrix gap (`0.0912` on `N ≤ 8`), finite Gershgorin cell (`g=0.5, n ≤ 2`), or packet floor proves the continuum Millennium mass gap (`scripts/check-non-claims`). |
| **SIRK signed Duhamel defect & Cadabra pin** | Follow PHI4 §5b / `sm_defect.rs` `R7`: `JointKrylovMethod::ShiftInvert`, `.T` bilinear pairing $\langle \overline{w(t-s)}, r(s)\rangle$, downward `amp_floor`, **full untruncated** $D = iVG - HV$ (including all odd-pair and degree-4 output modes!), and exact rational Mehler checks cross-referenced to Rust. | **NEVER** truncate $D$ to `hwin`, **NEVER** use `.H` on real-symmetric Duhamel overlaps or `amp_ceil` on lower bounds, and **NEVER** accept `[NOTE]` as a Cadabra PASS. |

---

## 2. Three Strictly Separated QYM Operators & Exact `h_QYM^cont` Mehler Column

Every document and module must keep these three nested-Fock QYM objects strictly distinct:

| Arena | Hilbert space & coordinates | Exact Hamiltonian & role | What is NOT permitted |
|---|---|---|---|
| **1. Full `book.tex` 3D Weyl-gauge jet model (`ymHamiltonian`)** | Graded Fock space over $L^2(\mathbb{R}^{99} \times \mathbb{Z}_2^{31})$ (`3` spatial + `24` fields $A_{k a}$ + `72` derivative coords $\partial_j A_{k a}$; `31` fermionic ghost/derivative factors). | $H_1 = \frac{1}{2}\sum \pi_{j a}^2 + \frac{1}{2}\sum B_{i a}^2$ (`book.tex` writes $-\frac{1}{2}\pi^2-\frac{1}{2}B^2$; [`ChapterYangMillsHermite.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsHermite.lean) fixes positive sum of squares with `weylProd`), $B_{i a} = \frac{1}{2}\varepsilon_{ijk}(\partial_j A_{k a} - \partial_k A_{j a} - g f_{abc} A_{j b} A_{k c})$. Because $\partial_j A_{k a}$ are independent polynomial coords, $-g(\nabla\times A)\cdot(A\times A)$ is local degree-3 polynomial. | Never drop $f_{abc}$, substitute abelian $f=0$, or claim $0 < \mathrm{ritzInf}$ without proof. |
| **2. Continuous-momentum parity-even QYM fibre (`h_QYM^cont`) — PHI4 `momContModel` peer** | $L^2(\mathbb{R}^3_k \times \mathbb{R}^{3 N_c}_A)$ (`12` continuous coords for $SU(2)$, `27` for $SU(3)$): modes `0..2` = $k_i$, modes `3 + 3j + a` = $A_{ja}$. | $h_{\mathrm{QYM}}^{\mathrm{cont}}(k, A) = \frac{1}{2}\sum_{j,a}\pi_{j a}^2 + \frac{1}{2}\sum_a |k \times A_a|^2 + \frac{g^2}{8}\sum_{i,a}\bigl(\varepsilon_{ijk} f_{abc} A_{j b} A_{k c}\bigr)^2$. On a parity-even real Hermite fibre, $\|i(k\times A) - \frac{g}{2}(A\times A)\|^2$ drops the pure-imaginary cross term and retains continuous dispersion + Simon quartic valley wall. | Never claim `h_QYM^cont` carries cubic $-g(\nabla\times A)\cdot(A\times A)$, never discretize $k \in \mathbb{R}^3$, and never drop odd-pair states! |
| **3. Continuous momentum-packet convolution (`qym_magnetic_packet`) & frozen controls** | Three continuous polarized spatial Gaussian packets (`f₁, f₂, x₁ f₃`) integrated over $\mathbb{R}^3_k$; plus two-mode `weyl_expression(g)` diagnostic & frozen lattice comparison (`qym_lattice_validation`). | Retains the real spatial/Fourier-convolution cubic cross term $g\cdot\mathrm{entry}\cdot XYZ$ alongside positive quartic walls; diagnostic two-mode reduction $H = \frac{1}{2}p_0^2 + \frac{1}{2}p_1^2 + \frac{1}{2}(A_0 - A_1 + \frac{g}{2}A_0 A_1)^2$ preserves $R:(A_0,A_1)\mapsto(-A_1,-A_0)$. | Never conflate two-mode/lattice diagnostic levels (`1.932`, `0.091`) with the open continuum Yang–Mills mass gap. |

- **SymPy-verified exact untruncated `SU(2)` 12-coordinate `h_QYM^cont(g) |0⟩` column (Mehler $Q = b^\dagger + b$, $P = \frac{i}{2}(b^\dagger - b)$):**
  - **Total nonzero components:** `67` (`49` all-even-per-coordinate + **`18` odd-pair `deg = 4` states** missed by an all-even window);
  - **Mean:** $\langle 0 | h_{\mathrm{QED}}^{\mathrm{cont}} | 0 \rangle$ summed across `3` colors plus quartic wall gives $\frac{81}{8} + 9 g^2$ ($\frac{153}{8}$ at $g = 1$; notice at $g = 0$, $\frac{81}{8} = 3 \times \frac{27}{8}$ from free QED!);
  - **Exact variance:** $\mathrm{Var}_0\bigl(h_{\mathrm{QYM}}^{\mathrm{cont}}(g)\bigr) = \frac{3033}{32} + 63 g^2 + 99 g^4$ ($\frac{8217}{32}$ at $g = 1$; notice at $g = 0$, $\frac{3033}{32}$ exceeds $3 \times \frac{627}{32} = \frac{1881}{32}$ by $36$ because the three colors share the continuous $\vec{k} \in \mathbb{R}^3$ multiplier!);
  - **Outside-`C=2` (`deg = 4`) tail squared norm:** $27 + 27 g^4$ (`54` at $g = 1$), of which $9 + 9 g^4$ (`18` at $g = 1$) lives in the **`18` odd-pair states**.
- **Exact physical symmetry & Gauss generators (never 2-mode Schwinger-boson toys):**
  - Continuous $SU(2)$ global color rotation charges $Q_a^{\mathrm{color}} = -\varepsilon_{abc}\sum_{j=0}^2 A_{jb}\pi_{jc}$ satisfy $[Q_a^{\mathrm{color}}, Q_b^{\mathrm{color}}] = i\varepsilon_{abc} Q_c^{\mathrm{color}}$ and $[Q_a^{\mathrm{color}}, h_{\mathrm{QYM}}^{\mathrm{cont}}(g)] = 0$ for all $g$;
  - At $g = 0$, the abelian longitudinal Gauss charges $G_a^{(0)} = \sum_{j=0}^2 k_j \pi_{ja}$ satisfy $[G_a^{(0)}, h_{\mathrm{QYM}}^{\mathrm{cont}}(0)] = 0$ cleanly in the 12-coordinate Mehler representation.

---

## 3. Present Cadabra2 Baseline & PHI4 Lessons Applied to QYM

- [`yang_mills_hamiltonian.cdb`](yang_mills_hamiltonian.cdb): Legendre derivation of $H_{\mathrm{final}} = \frac{1}{2}\pi^2 + \frac{1}{2}B^2$, BRST Gauss elimination, and 3D $\varepsilon$-identity checks.
- [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb): continuous 3-profile Weyl-gauge magnetic square, convolution-square identity, Parseval cross-term checks, and [`fixtures/qym_magnetic_packet.json`](fixtures/qym_magnetic_packet.json).
- [`mass_gap_norm_residual.cdb`](mass_gap_norm_residual.cdb), [`VERIFY_MASS_GAP_NORM_RESIDUAL.md`](VERIFY_MASS_GAP_NORM_RESIDUAL.md), [`nested_fock_enclosure.cdb`](nested_fock_enclosure.cdb), and [`fixtures/qym_live_cert_g05n2.json`](fixtures/qym_live_cert_g05n2.json) (6×6 Gershgorin cell for [`ChapterYangMillsLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsLiveCert.lean); strict replay `FAIL 0` under `cadabra2-cli 2.5.15 private`).
- **Why constant-`rmax` Gershgorin is finite-window only:** fixed `rmaxQ` in `hrow : ∀ i ≥ m, ∑ |entry i j| ≤ rmaxQ` fails on unbounded degree-4 `ymHamiltonian` ($O(\mathrm{deg}^2)$ row growth). Dynamical Shift-Invert certificates replace constant `rmax` with degree-`+4` boundary-band bounds + `.T` Duhamel enclosures + `crtSystem_47` ([`ChapterYangMillsDynamicLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsDynamicLiveCert.lean)).
- **Quadratic-in-$g$ Van Loan Dyson & commutator homomorphism:** $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ ($h_0$ = free Maxwell QED) expands exactly up to $O(g^2)$ via a $3n\times 3n$ Van Loan block exponential, while $[d\Gamma(A), d\Gamma(B)] = d\Gamma([A, B])$ lifts Gauss/color Lie algebras identically to all $n$-particle Fock sectors (`ChapterYangMillsFockAlgebra.lean`, `ChapterYangMillsDysonPerturbation.lean`).

---

## 4. Hardened Cadabra2 & Analytic Work Order (`YA1`–`YA5`)

*(Explicitly inoculated against every QED `DA1`–`DA4` pitfall: use true Mehler $Q = b^\dagger + b$, quantum operators not classical Poisson brackets, full 12-coordinate `h_QYM^cont` without frozen $\vec{k}$ or 2-level qubits, and all `67` terms including `18` odd-pair states!)*

| ID | Target module(s) | Exact deliverable & mandatory negative controls |
|---|---|---|
| **`YA1`** | [`docs/yang_mills_hamiltonian.cdb`](yang_mills_hamiltonian.cdb), [`docs/qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) | Encode exact rational $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ decomposition + untruncated Mehler ladder checks ($Q_m = b_m^\dagger + b_m$, $[Q_m, P_n] = i\delta_{mn}$, `Q_0 |0⟩ = |1_0⟩`) for continuous 3-profile `qym_magnetic_packet` (`mean`, `var`, `tail`) and 2-mode HO diagnostic `weyl_expression(g)` (explicitly keeping Mehler vs $1/\sqrt{2}$ HO conventions separate), with mutation controls dropping $V_3$ or $V_4$. |
| **`YA2`** | [`docs/qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) | Encode exact **quantum** Lie-bracket checks on untruncated continuous 12-coordinate `h_QYM^cont` and multi-particle outer Fock states: `[Q_a^color, Q_b^color] = i ε_{abc} Q_c^color`, `[Q_a^color, h_QYM^cont] = 0`, `[dΓ(h₀), dΓ(V_{3,4})] = dΓ([h₀, V_{3,4}])`, and 2-particle Dyson factorization vs `dΓ(A)dΓ(B) ≠ dΓ(AB)` (NO 2-level qubits, NO Schwinger-boson toy). |
| **`YA3`** | `docs/qym_magnetic_packet.cdb` → `docs/fixtures/qym_rank2_amplitude_bound.json` | Implement PHI4 §5b's exact rational rank-2 signed Duhamel amplitude enclosure (`.T` bilinear inner product, downward `amp_floor`, full untruncated `D = iVG − HV` including `deg > 2` and odd-pair tail modes) on `qym_magnetic_packet` at $g = 1, t = 0.01$ and on 12-coord `h_QYM^cont(g=1)`, pinned against live Rust `qym_magnetic_packet.rs` / `YangMillsMomCont`. |
| **`YA4`** | [`docs/qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) | Verify exact untruncated `67`-component `h_QYM^cont(g) |0⟩` column (`49` all-even + `18` odd-pair states): mean `81/8 + 9 g²`, variance `3033/32 + 63 g² + 99 g⁴`, degree-4 tail norm² `27 + 27 g⁴`, and odd-pair tail `9 + 9 g⁴`, plus continuous abelian Gauss `[G_a^(0), h_QYM^cont(0)] = 0` and mutation control dropping `-(k·A_a)²`. |
| **`YA5`** | [`VERIFY_MASS_GAP_NORM_RESIDUAL.md`](VERIFY_MASS_GAP_NORM_RESIDUAL.md), `scripts/verify_cdb_modules.sh` | Run `nix develop "git+file://$PWD#symbolic" -c bash scripts/verify_cdb_modules.sh --strict` (`PASS / FAIL 0`), lock `.cdb` and JSON fixture SHA-256 digests, and verify `bash scripts/check-non-claims` exits `0`. |

---

## 5. Honest Boundaries

- No claim is made of continuum Yang–Mills existence, $L^2(\mathbb{R}^{99} \times \mathbb{Z}_2^{31})$ full-spectrum form-gap closure (`ritzInf > 0` remains open in [`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md) `Y2`), or a continuum Millennium mass gap.
- Every truncated cell (`weyl_expression`, `N ≤ 8`, `1.932` lattice control), packet model (`qym_magnetic_packet`), or parity-even fibre (`h_QYM^cont`) certifies a theorem or bound strictly about its declared operator.
