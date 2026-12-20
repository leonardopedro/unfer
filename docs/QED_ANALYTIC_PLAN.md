# Quantum Electrodynamics (U(1) Maxwell & charged-matter boundary) — analytic and Cadabra2 plan

> **2026-12-19 CRITICAL CORRECTION:** The overnight `DA1`–`DA4` update to [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) drifted into **mainstream coordinate-discretized / finite-mode habits** (freezing $\vec{k} = (0,0,1)$, truncating modes to 2-level qubits, replacing quantum Mehler operators with classical Poisson brackets and 1-mode textbook oscillators, and **implementing `qed_a3_coord` as $b^\dagger b$ instead of Mehler $Q = b^\dagger + b$** — which zeroed out $|\vec{k}\times\vec{A}|^2$ on $|0\rangle$ and corrupted the `fibre` block of [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json)).
> **Work order `DA6`–`DA10` (§4) is mandatory remediation.** Any agent executing this plan MUST read **§1** before touching any `.cdb`, `.json`, or `.rs` file.

Companion cross-repo plans:
[QED numerical plan](QED_NUMERICAL_PLAN.md) ·
[PHI4 analytic plan](PHI4_ANALYTIC_PLAN.md) ·
[Nested-Fock verification note](VERIFY_NESTED_FOCK_ENCLOSURE.md) ·
[`PLAN_LEAN_SPECIALIST_QED_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QED_FLOW.md) ·
[`book.tex`](../../timepiece/book.tex)

---

## 1. Hard Framework Contract & Anti-Mixing Guardrails (READ BEFORE TOUCHING ANY FILE)

In [`book.tex`](../../timepiece/book.tex) (§"Free field parametrization in Statistical Field Theory", lines 3716–3755, 3880–4008; §"Quadratic Ordering", lines 4031–4059; §"Majorana, Dirac and Pauli Matrices and Spinors", lines 5204–5354; and §"Free electromagnetic field: an exact example", lines 7412–7442), continuous position/momentum $\vec{k}\in\mathbb{R}^3$ and field amplitudes $\vec{A}\in\mathbb{R}^3$ are **continuous, decoupled coordinates** of the inner Hilbert space $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ (with internal spinor/fermionic tensor factors $\otimes \mathbb{C}^4$ or $\times \mathbb{Z}_2^4$ for Dirac matter). **NEVER violate any row below:**

| Topic | **DO (Exact `book.tex` SIRK / Mehler / Nested-Fock Formalism)** | **DO NOT (Forbidden Mainstream / Discretized Mixing)** |
|---|---|---|
| **Continuous coordinate & momentum arena** | Work on continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ (`6` continuous coordinates $(k_0,k_1,k_2, A_0,A_1,A_2)$, Mehler measure $e^{-(\|\vec{k}\|^2+\|\vec{A}\|^2)/2}$ and integrals $\int_{\mathbb{R}^3\times\mathbb{R}^3} d^3k\,d^3A$). **ONLY the Krylov subspace in the SIRK approximations is discrete — NEVER coordinate space and NEVER momentum space.** Any Hermite degree cutoff $C$ is strictly a solver-internal basis truncation converging strongly as $C \to \infty$, never a physical box or grid. | **NEVER** discretize coordinate space onto a cubic lattice ($a$, finite-difference curl $(A_{x+\hat r}-A_x)/a$), **NEVER** freeze momentum to one point $\vec{k}=(0,0,1)$, **NEVER** replace $\mathbb{R}^3_k$ by a discrete mode list $p_k=(k+1)/2$ or finite `PairModel`, and **NEVER** truncate Mehler ladders to 2-level qubits `range(2)` where $[Q, P] \neq i$. |
| **Mehler CCR convention (fixes `Q = b†b` bug!)** | Use unit-width continuous Mehler ladders $Q_m = b_m^\dagger + b_m$ and $P_m = \frac{i}{2}(b_m^\dagger - b_m) = -i\partial_{q_m}$, satisfying $[Q_m, P_n] = +i\delta_{mn}$ and $Q_m|0\rangle = |1_m\rangle \neq 0$ (`qed_momentum.rs`, `exact_inner.rs`). Modes `0..2` carry continuous momentum multipliers $k_i = Q_i$ (no conjugate $p_k$ in $h_{\mathrm{QED}}^{\mathrm{cont}}$); modes `3..5` carry gauge amplitudes $A_i = Q_{3+i}$ and conjugate momenta $\pi_i = P_{3+i}$. | **NEVER** define $Q$ as $b^\dagger b$ (the number operator annihilates $|0\rangle$ and zeros out $|\vec{k}\times\vec{A}|^2$ on the vacuum!), **NEVER** substitute classical commuting Poisson brackets for quantum Mehler commutators, and **NEVER** replace $h_{\mathrm{QED}}^{\mathrm{cont}}$ by 1-mode $\omega a^\dagger a$. |
| **Outer Quadratic Ordering** | Assemble EVERY gauge, source, and Dirac/matter interaction **inside** the single inner operator $h$ on $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A \times \dots)$, then lift once via $H = d\Gamma(h) = \int d^3k\,d^3A\dots\,a^\dagger h\,a = \sum_{ij} \langle e_i, h\,e_j\rangle\,C^\dagger(e_i)A(e_j)$ over the countable orthonormal Mehler–Hermite basis $\{e_i\}$ of continuous functions. `ChapterSecondQuantizationFriedrichs.lean` proves $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$ unconditionally on `hbosonicFock`. | **NEVER** write mainstream cubic/quartic outer creation-annihilation Hamiltonians $e(e^\dagger p^\dagger b + b^\dagger p e)$ as the primary `book.tex` QED theory, **NEVER** replace $d\Gamma(B^2)$ by $d\Gamma(B)^2$, and **NEVER** lift number-changing quartic exchanges outside $h$ (`packetExchangeFam_two_unbounded_below`). |
| **Weyl-gauge local observables & Gauss law** | Start from continuous magnetic field $B_i \leftrightarrow i(\vec{k}\times\vec{A})_i$ and unitary-flow-generated $\nabla\times\vec{\pi} \leftrightarrow i(\vec{k}\times\vec{\pi}_A)$ ([`book.tex`](../../timepiece/book.tex) lines 7427–7442). Verify **quantum** Mehler commutation $[G, h_{\mathrm{QED}}^{\mathrm{cont}}] = 0$ and $[d\Gamma(G), d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}})] = 0$ for continuous $G = \vec{k}\cdot\vec{\pi}_A$. | **NEVER** promote non-local transverse fields or coordinate-space Gauss difference stencils, and **NEVER** drop the longitudinal subtraction $-(\vec{k}\cdot\vec{A})^2$. |
| **Continuum theory vs lattice UV renormalization** | [`book.tex`](../../timepiece/book.tex) (lines 4003–4008) defines the continuous field theory directly in `L²(ℝ³_k × ℝ³_A × ...)` without lattice discretization or UV renormalization as a prerequisite (optional perturbative renormalization only reproduces mainstream textbook series). | **NEVER** claim that QED existence in `book.tex`'s formalism awaits a continuum limit of a lattice/discrete cutoff model. |
| **SIRK signed Duhamel defect & Cadabra pin** | Follow PHI4 §5b / `sm_defect.rs` `R7`: `JointKrylovMethod::ShiftInvert`, real-symmetric `.T` bilinear pairing $\langle \overline{w(t-s)}, r(s)\rangle$, downward `amp_floor`, **full untruncated** $D = iVG - HV$ (including output modes outside the window!), and `neumann_shift_margin < 1`. Always cross-check exact rational Mehler column entries against Rust [`QedMomCont`](../nested_fock_algebra/src/qed_momentum.rs). | **NEVER** truncate $D$ to the inner window, **NEVER** use `.H` on real-symmetric Duhamel overlaps or `amp_ceil` on lower bounds, and **NEVER** accept a fixture without pinning exact Mehler entries against Rust `QedMomCont::unit()`. |

---

## 2. Exact `book.tex` QED Equations in the Nested-Fock Formalism

1. **Continuous-momentum free Maxwell fibre $h_{\mathrm{QED}}^{\mathrm{cont}}$ (exact QED peer of PHI4 `momContModel`):**
   On $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ (`6` continuous coordinates: `0..2` = $k_0,k_1,k_2$; `3..5` = $A_0,A_1,A_2$):
   $$h_{\mathrm{QED}}^{\mathrm{cont}}(\vec{k}, \vec{A}) = \frac{1}{2}|\vec{\pi}_A|^2 + \frac{1}{2}|\vec{k} \times \vec{A}|^2 = \frac{1}{2}\sum_{j=0}^2 \pi_j^2 + \frac{1}{2}\bigl(|\vec{k}|^2|\vec{A}|^2 - (\vec{k}\cdot\vec{A})^2\bigr),$$
   with $k_i = Q_i = b_i^\dagger + b_i$, $A_i = Q_{3+i} = b_{3+i}^\dagger + b_{3+i}$, and $\pi_i = P_{3+i} = \frac{i}{2}(b_{3+i}^\dagger - b_{3+i})$ at unit Mehler widths.
   - **Exact untruncated Mehler vacuum column ($|0\rangle = \bigotimes_{m=0}^5 |0_m\rangle$, `C = 2` support):**
     Using $Q_m^2 |0_m\rangle = |0_m\rangle + \sqrt{2}\,|2_m\rangle$, $P_m^2 |0_m\rangle = \frac{1}{4}|0_m\rangle - \frac{\sqrt{2}}{4}|2_m\rangle$, and $Q_m Q_n |0\rangle = |1_m, 1_n\rangle$ ($m \neq n$), every entry of $h_{\mathrm{QED}}^{\mathrm{cont}} |0\rangle$ is exact rational linear combination of $\sqrt{2}$ products across degree $\le 4$ states:
     - **Mean (`C = 0` diagonal):** $\langle 0 | h_{\mathrm{QED}}^{\mathrm{cont}} | 0 \rangle = 3\cdot\frac{1}{8} + \frac{1}{2}(9 - 3)\cdot 1 = \frac{27}{8}$ (vs `15/8` if $-(\vec{k}\cdot\vec{A})^2$ is dropped incorrectly, or `3/8` if $Q$ is bugged as $b^\dagger b$!).
     - **Within-`C=2` components:** kinetic $|2_{A_i}\rangle$ carry $-\frac{\sqrt{2}}{8}$ (`3` states); magnetic $(|k|^2|A|^2 - (k\cdot A)^2)$ couples $|2_{k_i}\rangle$ ($+1\cdot\sqrt{2}$) and $|2_{A_i}\rangle$ ($+1\cdot\sqrt{2}$), net $|2_{A_i}\rangle = +\frac{7\sqrt{2}}{8}$ (`3` states) and $|2_{k_i}\rangle = +\sqrt{2}$ (`3` states).
     - **Outside-`C=2` (`deg = 4`) tail (`9` states, tail norm squared $= 9$):** $6$ off-diagonal two-pair states $|2_{k_i}, 2_{A_j}\rangle$ ($i \neq j$, amplitude $+1$) plus $3$ mixed four-mode states $|1_{k_i}, 1_{k_j}, 1_{A_i}, 1_{A_j}\rangle$ ($i < j$, amplitude $-1$). Across all `16` nonzero components of $h_{\mathrm{QED}}^{\mathrm{cont}}|0\rangle$, the total norm squared is $\frac{1983}{64} = 30.984375$ and the exact variance is $\frac{627}{32} = 19.59375$.
   - **Exact quantum Gauss commutation & local Weyl observables:**
     $[G, h_{\mathrm{QED}}^{\mathrm{cont}}] = 0$, $[G, B_i] = 0$, and $[G, (\vec{k}\times\vec{\pi}_A)_i] = 0$ where $G = \vec{k}\cdot\vec{\pi}_A$.
   - **Exact IR no-gap theorem & outer lift:** transverse modes satisfy $\omega(\vec{k}) = |\vec{k}| \to 0$ as $|\vec{k}| \to 0$ (`photon_no_one_particle_gap`); outer time evolution is $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$ (`ChapterSecondQuantizationFriedrichs.lean`).
2. **Displaced static-charge inner operator on continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$:**
   $h_{\mathrm{QED}}^{\mathrm{static}}(\vec{k}, \vec{A}) = h_{\mathrm{QED}}^{\mathrm{cont}}(\vec{k}, \vec{A}) + e\,\vec{J}\cdot\vec{A}$ ([`QedMomCont::static_charge_hamiltonian`](../nested_fock_algebra/src/qed_momentum.rs#L172)), keeping the continuous momentum-field coupling intact while linearly displacing $\vec{A}$.
3. **Charged-matter Dirac–Maxwell inner operator in `book.tex`'s formalism (`L²(ℝ³_k × ℝ³_A) ⊗ ℂ⁴`):**
   Using the real Majorana matrices $i\gamma^\mu$ explicitly given in [`book.tex`](../../timepiece/book.tex) lines 5274–5300 ($\beta = i\gamma^0$ or $\gamma^0$, $\alpha^r = \gamma^0 \gamma^r$), assemble the inner minimal-coupling Dirac operator **inside** $h$ before lifting to the graded Fock space via Quadratic Ordering:
   $$h_{\mathrm{Dirac-Max}}(\vec{k}, \vec{A}) = \frac{1}{2}|\vec{\pi}_A|^2 + \frac{1}{2}|\vec{k}\times\vec{A}|^2 + \vec{\alpha}\cdot(\vec{k} - e\,\vec{A}) + \beta m,$$
   and compare its positive/squared spinor Pauli sector $(\vec{\alpha}\cdot(\vec{k} - e\,\vec{A}) + \beta m)^2 = |\vec{k} - e\,\vec{A}|^2 + m^2 - e\,\vec{\Sigma}\cdot\vec{B}_{\mathrm{eff}}$ (or Foldy–Wouthuysen diagonalization, [`book.tex`](../../timepiece/book.tex) lines 4654–4657) directly in the `6`-coordinate continuous Mehler + $4\times 4$ Clifford algebra. Notice $e\,\vec{A}\cdot\vec{\alpha}$ couples photon field amplitude $\vec{A}$ linearly to spinor velocity inside the one-particle inner operator $h$ — NO mainstream discrete 3-mode $e(e^\dagger p^\dagger b + b^\dagger p e)$ outer vertex is needed!
4. **3D `99`/`31` Weyl-gauge abelian specialization & 4D `164`/`39` context:**
   `ymHamiltonian (coreRepPoly 99) 0` ([`ChapterQedFreeFieldFlow.lean`](../../timepiece/BookProof/Qed/ChapterQedFreeFieldFlow.lean)) is the abelian $f_{abc} = 0$ specialization of the 99-coordinate jet model with nilpotent $\Omega^2 = 0$ ([`ChapterQedBrstScope.lean`](../../timepiece/BookProof/Qed/ChapterQedBrstScope.lean)); connecting the 3D `99`/`31` jet formulation to `book.tex`'s 4D `164`/`39` section (`qed_3d_4d_counts`) and to $h_{\mathrm{QED}}^{\mathrm{cont}}$ via a time-slice/Fourier intertwiner remains an explicit theorem target.

---

## 3. Forensic Audit of the 2026-12-18 `DA1`–`DA4` Implementation ([`qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb))

While strict `cadabra2-cli 2.5.15 private` replay, `DA5` SHA-256 locks (`verify_cdb_modules.sh` step `0a-QED`), and [`VERIFY_NESTED_FOCK_ENCLOSURE.md`](VERIFY_NESTED_FOCK_ENCLOSURE.md) infrastructure landed cleanly on `2026-12-18`, inspection of [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) shows **four concrete mainstream/coordinate-discretization defects** that invalidate its claim to faithfully test `book.tex` QED:

| Defect ID | Exact Location in [`qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) | What Went Wrong | Consequence / Required Fix |
|---|---|---|---|
| **Bug 1 (CRITICAL — wrong CCR operator `Q = b†b`)** | Lines `456–457` (`qed_a3_coord`) | Defined `qed_a3_coord(state, mode)` as `b† b` (the number operator!) instead of Mehler $Q = b^\dagger + b$, while lines `460–468` defined `qed_a3_mom` as $\frac{i}{2}(b^\dagger - b)$. | `[Q, P]` failed completely, $Q|0\rangle = 0$ annihilated the vacuum, and the entire magnetic term $\frac{1}{2}|\vec{k}\times\vec{A}|^2$ became zero on `|0⟩`! Every check involving `qed_rank2_amplitude_bound.json["fibre"]` (`[3906213/3906250, 9999969741/10000000000]`) measured **kinetic energy alone without the magnetic field**. Fixed in **`DA6`**. |
| **Defect 2 (Classical Poisson instead of quantum Mehler)** | Lines `93–123` (`qed_poisson`) | Checked classical commuting-symbol Poisson brackets of $(k, A, \pi)$ instead of the quantum Mehler–Hermite commutator $[G, h_{\mathrm{QED}}^{\mathrm{cont}}] = 0$ and untruncated vacuum column on $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$. | Missed operator ordering and exact rational Mehler column entries; upgraded in **`DA6`–`DA7`**. |
| **Defect 3 (Discrete $\vec{k}=(0,0,1)$ & 2-level qubits)** | Lines `126–203` (`qed_l3`) | Froze $\vec{k}$ to a single discrete momentum point $(0,0,1)$ and truncated `A_i` to 2-level occupation `range(2)` (where $[Q, P] \neq i$), mimicking a discrete spin/qubit lattice rather than continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$. | Replaced in **`DA8`** by exact untruncated `6`-coordinate continuous-momentum Mehler commutation $[d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}}), d\Gamma(A_0)] = d\Gamma([h_{\mathrm{QED}}^{\mathrm{cont}}, A_0])$ matching `qed_perturbation_sirk.rs`. |
| **Defect 4 (Mainstream 1-mode & discrete 3-mode toys)** | Lines `206–290, 509–548` (`DA3` static / `DA4`) | Used a mainstream 1-mode textbook oscillator $\omega a^\dagger a + e(a+a^\dagger)$ (`6` Fock levels, missing continuous $\vec{k}$) for `static_charge`, and a discrete 3-mode mainstream $e(e^\dagger p^\dagger b + b^\dagger p e)$ toy for `DA4`. | Quarantined to **§5 comparison controls**; **`DA9`** adds continuous `6`-coordinate `h_QED^cont + e J·A` rank-2 Duhamel bounds and `book.tex` Majorana/Dirac–Maxwell inner operator checks on $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A) \otimes \mathbb{C}^4$. |

---

## 4. Remediation & Next Cadabra2 / Analytic Work Order (`DA6`–`DA10`)

**Status (2026-12-19): `DA6`–`DA10` executed.**  [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) now has `76` zero-intent checks on the continuous unit-width Mehler arena; [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json) has the corrected fibre interval `[2494962987/2500000000, 10017103573/10000000000]` and continuous static-charge interval `[4989777161/5000000000, 5009983059/5000000000]`; `qed_momentum.rs` pins the 16-term vacuum column; `qed_abelian_reduction.rs` binds the fixture fields to live `QedMomCont`; and `scripts/verify_cdb_modules.sh` step `0a-QED` relocks the new SHA-256 digests.  The legacy discrete `PairModel`/1-mode oscillator remain comparison controls only.  The Rust numerical remediation `DN6`–`DN10` in [`QED_NUMERICAL_PLAN.md`](QED_NUMERICAL_PLAN.md) is also executed.

Every task below runs inside [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) (no coordinate discretization, no discrete momentum box, no untracked fixture edits):

1. **`DA6` — Fix `qed_a3_coord` to True Mehler `Q = b† + b`, Pin Untruncated `h_QED^cont |0⟩` Column, and Regenerate `qed_rank2_amplitude_bound.json` (`fibre`):**
   - **Fix lines `456–457`:** change `qed_a3_coord(state, mode)` to return the sum `b† |occ⟩ + b |occ⟩` (`Q_m = b_m^\dagger + b_m`), and immediately assert `[Q_m, P_n] = i \delta_{mn}` on $|0\rangle$ and $|1_m\rangle$, plus `Q_0 |0⟩ = |1_0⟩` (failing loudly if $Q = b^\dagger b$ ever returns!).
   - **Pin the exact untruncated Mehler vacuum column of $h_{\mathrm{QED}}^{\mathrm{cont}}$** (PHI4 §2/11-mode pattern): verify as `(0 = ok): 0` checks:
     - Mean $\langle 0 | h_{\mathrm{QED}}^{\mathrm{cont}} | 0 \rangle = \frac{27}{8}$;
     - Net amplitudes on `|2_{A_i}⟩` (`7√2 / 8`), `|2_{k_i}⟩` (`√2`), `|2_{k_i}, 2_{A_j}⟩` (`i≠j`, `1`), `|1_{k_i}, 1_{k_j}, 1_{A_i}, 1_{A_j}⟩` (`i<j`, `-1`), and total outside-`C=2`-window squared norm `= 9` (`16` nonzero components);
     - Total column norm squared $\frac{1983}{64}$ and variance $\frac{627}{32}$.
   - **Verify `qed_a3_H` Hermiticity and full-action `qed_rank2_bound`** on the `C = 2` invariant cell (`10`-state `QedMomCont::window_labels(2)` window or the `16`-state vacuum-column support + full output basis of `Vfull`, never truncating `D = iVG - HV` to `hwin`!).
   - **Cross-check in Rust (`qed_abelian_reduction.rs`):** assert that `QedMomCont::unit()`'s vacuum expectation (`27/8`), variance (`627/32`), outside-`C=2`-window tail norm squared (`9.0`), and exact `fibre` interval in [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json) match the `.cdb` derivation.

2. **`DA7` — Quantum Mehler Gauss Commutator & Local Weyl-Gauge Observables (`L²(ℝ³_k × ℝ³_A)`):**
   - Keep `qed_poisson` only as classical Poisson cross-check, and add exact **quantum Mehler–Hermite** operator checks on multi-degree occupation vectors of `L²(ℝ³_k × ℝ³_A)` using true `Q = b† + b`, `P = i(b† - b)/2`:
     - $[G, h_{\mathrm{QED}}^{\mathrm{cont}}] |\mathrm{occ}\rangle = 0$ for $G = \sum_{i=0}^2 Q_i P_{3+i} = \vec{k}\cdot\vec{\pi}_A$ on $|0\rangle$, $|1_{k_0}, 1_{A_1}\rangle$, and $|2_{k_0}, 1_{A_1}, 1_{A_2}\rangle$;
     - $[G, (\vec{k}\times\vec{A})_r] |\mathrm{occ}\rangle = 0$ and $[G, (\vec{k}\times\vec{\pi}_A)_r] |\mathrm{occ}\rangle = 0$ (verifying `book.tex` lines 7427–7442's local gauge-invariant magnetic and curl-electric fields on continuous `L²(ℝ³_k × ℝ³_A)`);
     - **Mutation control:** dropping $-(\vec{k}\cdot\vec{A})^2$ makes $[G, h_{\mathrm{mut}}] |1_{k_0}, 1_{A_0}\rangle \neq 0$.

3. **`DA8` — Untruncated 6-Coordinate Continuous-Momentum Inner-to-Outer Commutator Reproduction:**
   - Replace `DA2`'s frozen-`k=(0,0,1)` 2-level qubit `qed_l3` check with exact **untruncated** 6-coordinate continuous Mehler ladder actions (up to any finite polynomial seed without artificial level-2 capping):
     - $[d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}}), d\Gamma(A_0)] \Phi = d\Gamma([h_{\mathrm{QED}}^{\mathrm{cont}}, A_0]) \Phi$ and $[d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}}), d\Gamma(G)] \Phi = 0$ on 1-photon (`|0⟩`, `|1_{k_0}⟩`) and 2-photon (`|0, 0⟩`, `sym|0; 2_{A_0}⟩`) outer Fock states;
     - Negative control confirming $d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}}) d\Gamma(A_0) \Phi \neq d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}} A_0) \Phi$ on 2-photon states (reproducing `qed_perturbation_sirk.rs` Section A analytically in SymPy/Cadabra2!).

4. **`DA9` — Continuous-Momentum Static-Charge Rank-2 Bound & `book.tex` Nested-Fock Majorana/Dirac–Maxwell Inner Operator:**
   - Replace `DA3`'s discrete 1-mode `static_charge` block by the continuous `6`-coordinate `QedMomCont::static_charge_hamiltonian([1,0,0], 1/2)` ($h_{\mathrm{QED}}^{\mathrm{cont}} + \frac{1}{2}A_0$) rank-2 signed Duhamel bound on its invariant axial window + untruncated output tail (retaining exact $O(e^2)$ ground-shift comparison in `fixtures/qed_rank2_amplitude_bound.json["static_charge"]`).
   - Add a new **nested-Fock Majorana/Dirac–Maxwell** inner-operator section following [`book.tex`](../../timepiece/book.tex) lines 5274–5300 (`i\gamma^\mu` real orthogonal Majorana matrices on `L²(ℝ³_k × ℝ³_A) ⊗ ℂ⁴`):
     - Verify the 4-matrix Clifford anticommutator $(i\gamma^\mu)(i\gamma^\nu) + (i\gamma^\nu)(i\gamma^\mu) = -2\eta^{\mu\nu}$, $\alpha^r = \gamma^0 \gamma^r$ Hermiticity, and Dirac–Maxwell minimal-coupling symmetry $h_{\mathrm{Dirac-Max}}^\dagger = h_{\mathrm{Dirac-Max}}$;
     - Verify the exact Pauli square identity inside `h` (before any `dΓ` lift):
       $$\bigl(\vec{\alpha}\cdot(\vec{k} - e\,\vec{A}) + \beta m\bigr)^2 = |\vec{k} - e\,\vec{A}|^2 I_4 + m^2 I_4 + i e\,\vec{\Sigma}\cdot(\vec{\pi}_A\text{-free}\ \vec{k}\times\vec{A}\ \text{or}\ [\vec{\nabla}_k + \dots]),$$
       specifically checking both the static-`k` algebraic cross term $[A_r, A_s] = 0 \implies -e\,\Sigma_r (\vec{k}\times\vec{A})_r$ vs full $[\vec{p}_\varphi\text{-conjugate}]$ minimal-coupling curvature inside the Mehler–Clifford core;
     - Label the existing discrete `PairModel` (`qed_hf`, lines 206–280) and 1-mode displaced oscillator checks explicitly as **legacy mainstream comparison controls only**.

5. **`DA10` — Strict `cadabra2-cli` Replay, Digest Re-Lock & Rust Pinning (synced with `DN6`–`DN10` in [`QED_NUMERICAL_PLAN.md`](QED_NUMERICAL_PLAN.md)):**
   - Replay `nix develop "git+file://$PWD#symbolic" -c bash scripts/verify_cdb_modules.sh --strict` (`PASS / FAIL 0`, all `0`-checks pinned with zero `[NOTE]` treated as pass).
   - Update SHA-256 checksums for `docs/qed_abelian_maxwell.cdb` and `docs/fixtures/qed_rank2_amplitude_bound.json` in `scripts/verify_cdb_modules.sh` step `0a-QED` and [`VERIFY_NESTED_FOCK_ENCLOSURE.md`](VERIFY_NESTED_FOCK_ENCLOSURE.md).
   - Add a deterministic binding check in [`tests/qed_abelian_reduction.rs`](../fock_sirk/tests/qed_abelian_reduction.rs) verifying `docs/fixtures/qed_rank2_amplitude_bound.json` against live `QedMomCont::unit()` + `QedMomCont::static_charge_hamiltonian` (`DN6`), and verify `bash scripts/check-non-claims` + targeted Cargo tests pass (`exit 0`).

---

## 5. Frozen Mainstream / Comparison Benchmarks Only (Never Confuse With `book.tex` Continuous QED)

The following artifacts test textbook discrete-mode or mainstream perturbative reductions as **comparison controls only** — do not mistake them for `book.tex`'s continuous nested-Fock theory:
- Discrete 3-mode cubic `PairModel` ($e(e^\dagger p^\dagger b + b^\dagger p e)$ in [`qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) lines 206–280 and [`qed_perturbation_sirk.rs`](../fock_sirk/examples/qed_perturbation_sirk.rs));
- Discrete 1-mode displaced oscillator ($\omega a^\dagger a + e(a+a^\dagger)$ in `DA3` pre-`DA9`);
- Discrete 3-mode `{1/2, 1, 3/2}` table ([`fixtures/qed_photon_energy_v1.json`](fixtures/qed_photon_energy_v1.json)) and `n₀ + n₁ ≤ 2` cell ([`fixtures/qed_live_cert_g0n2.json`](fixtures/qed_live_cert_g0n2.json));
- Infrared-regulated (`irPhoton`), massive (`proca`), and forward-SIRK discrete validation suites ([`tests/qed_validation.rs`](../fock_sirk/tests/qed_validation.rs) etc.).

---

## 6. Honest Boundaries

- **No photon mass gap:** `photon_no_one_particle_gap` is proved; `irPhoton` and `proca` remain regulator controls only.
- **No continuum-discretization roadblock in `book.tex`:** continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A \times \dots)$ with Quadratic Ordering $H = d\Gamma(h)$ defines continuous QED directly without lattice spacing or UV renormalization as an existence prerequisite ([`book.tex`](../../timepiece/book.tex) lines 4003–4008).
- **What actually remains open in Lean/cross-repo verification:** (1) Lean formalization tasks `D6`–`D10` (continuous `qedMomContModel`, Borel PVMs, dynamical CRT–Taylor live certificate, and an explicit minimal-coupling Dirac–Maxwell `ChargedMatterQedInterface` inhabitant), (2) the 3D (`99`/`31`) $\leftrightarrow$ 4D (`164`/`39`) time-slice/BRST intertwiner, (3) physical `ker Ω / im Ω` BRST cohomology quotient, and (4) optional perturbative renormalization matching to mainstream textbook expansions.
