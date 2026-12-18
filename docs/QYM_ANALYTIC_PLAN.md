# Quantum Yang–Mills (SU(3) Weyl gauge) — analytic and Cadabra2 plan

This plan is the QYM analytic/symbolic companion to
[QYM numerical plan](QYM_NUMERICAL_PLAN.md),
[MASS_GAP_SPEC.md](MASS_GAP_SPEC.md),
[PLAN_MASS_GAP.md](../PLAN_MASS_GAP.md), and
[`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md),
applying the architectural, commutator, and certificate lessons learned from
[PHI4_ANALYTIC_PLAN.md](PHI4_ANALYTIC_PLAN.md) inside
[`book.tex`](../../timepiece/book.tex)'s nested-Fock formalism.

---

## 1. Three Strictly Separated QYM Operators in the Nested-Fock Formalism

Per [`book.tex`](../../timepiece/book.tex) (§"Pure SU(3) Yang-Mills theory", lines 7002–7120,
and §"Pure Yang-Mills theory", lines 7290–7410) and [`PHI4_ANALYTIC_PLAN.md`](PHI4_ANALYTIC_PLAN.md),
all self-interactions sit **inside** the one-particle operator $h$, lifted once via
$$H = d\Gamma(h) = \sum_{i,j} \langle e_i, h\,e_j\rangle\, C^\dagger(e_i) A(e_j),$$
with zero number-changing outer quartic couplings (`dΓ(B²) ≠ dΓ(B)²`, and
`ChapterSecondQuantizationFriedrichs.lean` proves `(dΓ(h))_F = clExt (dΓ(h_F))` and
`Γ(e^{-it h_F}) = e^{-it (dΓ(h))_F}` unconditionally on `hbosonicFock`). Every document and
module must keep these three QYM objects strictly distinct:

| Arena | Hilbert space & coordinates | Exact Hamiltonian & role | What is NOT permitted |
|---|---|---|---|
| **1. Full `book.tex` 3D Weyl-gauge jet model (`ymHamiltonian`)** | Graded Fock space over $L^2(\mathbb{R}^{99} \times \mathbb{Z}_2^{31})$ (`3` spatial + `24` fields $A_{k a}$ + `72` derivative coordinates $\partial_j A_{k a}$; `31` ghost/derivative fermionic factors). | $H_1 = \frac{1}{2}\sum \pi_{j a}^2 + \frac{1}{2}\sum B_{i a}^2$ (`book.tex` uses $-\frac{1}{2}\pi^2-\frac{1}{2}B^2$; Lean [`ChapterYangMillsHermite.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsHermite.lean) fixes positive sum of squares with Weyl-ordered `weylProd`), $B_{i a} = \frac{1}{2}\varepsilon_{ijk}(\partial_j A_{k a} - \partial_k A_{j a} - g f_{abc} A_{j b} A_{k c})$. Because $\partial_j A_{k a}$ are independent polynomial coordinates, $-g(\nabla\times A)\cdot(A\times A)$ is a local degree-3 polynomial. | Never drop $f_{abc}$, swap positive-vs-lattice models, or confuse ghost decoupling with a physical BRST quotient. |
| **2. Continuous-momentum parity-even QYM fibre (`h_QYM^cont`) — PHI4 `momContModel` peer** | $L^2(\mathbb{R}^3_k \times \mathbb{R}^{3 N_c}_A)$ (`12` continuous coords for $SU(2)$, `27` for $SU(3)$) with continuous momentum multipliers $\vec{k} \in \mathbb{R}^3$ and transverse/gauge field amplitude $A_{j a} \in \mathbb{R}$. | $h_{\mathrm{QYM}}^{\mathrm{cont}}(k, A) = \frac{1}{2}\sum_{j,a}\pi_{j a}^2 + \frac{1}{2}\sum_a |k \times A_a|^2 + \frac{g^2}{8}\sum_{i,a}\bigl(\varepsilon_{ijk} f_{abc} A_{j b} A_{k c}\bigr)^2$. On a parity-even real Hermite fibre, $\|i(k\times A) - \frac{g}{2}(A\times A)\|^2$ drops the pure-imaginary cross term and preserves the continuous Simon quartic valley wall + continuous dispersion. | Never pretend `h_QYM^cont` carries the full cubic gradient vertex $-g(\nabla\times A)\cdot(A\times A)$ (contrast 3), and never discretize $k \in \mathbb{R}^3$. |
| **3. Continuous momentum-packet convolution (`qym_magnetic_packet`) & frozen controls** | Three continuous polarized spatial Gaussian packets (`f₁, f₂, x₁ f₃`) integrated over continuous $\mathbb{R}^3_k$; plus two-mode `weyl_expression(g)` cell & frozen lattice comparison (`qym_lattice_validation`). | Retains the real position/Fourier-convolution cubic cross term $g\cdot \mathrm{entry}\cdot XYZ$ alongside the positive quartic magnetic walls; diagnostic two-mode reduction $H = \frac{1}{2}p_0^2 + \frac{1}{2}p_1^2 + \frac{1}{2}(A_0 - A_1 + \frac{g}{2}A_0 A_1)^2$ preserves $R:(A_0,A_1)\mapsto(-A_1,-A_0)$. | Never conflate two-mode/lattice diagnostic levels (`1.932`, `0.091`) with the open continuum Yang–Mills mass gap. |

---

## 2. Present Cadabra2/SymPy & Analytic Baseline

- [`yang_mills_hamiltonian.cdb`](yang_mills_hamiltonian.cdb): Legendre derivation of the Weyl-gauge inner Hamiltonian $H_{\mathrm{final}} = \frac{1}{2}\pi^2 + \frac{1}{2}B^2$, BRST Gauss term elimination, and 3D $\varepsilon$-identity checks.
- [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb): continuous three-profile Weyl-gauge magnetic square, convolution-square identity, Parseval cross-term checks, and [`fixtures/qym_magnetic_packet.json`](fixtures/qym_magnetic_packet.json).
- [`mass_gap_norm_residual.cdb`](mass_gap_norm_residual.cdb) and [`VERIFY_MASS_GAP_NORM_RESIDUAL.md`](VERIFY_MASS_GAP_NORM_RESIDUAL.md): normative residual identity supporting norm-residual bands.
- [`nested_fock_enclosure.cdb`](nested_fock_enclosure.cdb): finite CCR / `dΓ(h+cI) = dΓ(h) + cN_out` / `dΓ(B²) ≠ dΓ(B)²` baseline (`9` checks).
- [`fixtures/qym_live_cert_g05n2.json`](fixtures/qym_live_cert_g05n2.json): live `g = 0.5`, `n₀ + n₁ ≤ 2` (`6×6`, `m = 3`) dyadic Gershgorin cell consumed by [`ChapterYangMillsLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsLiveCert.lean).

All symbolic checks replay under `nix develop "git+file://$PWD#symbolic" -c bash scripts/verify_cdb_modules.sh --strict` (`cadabra2-cli 2.5.15 private`, `FAIL 0`).

---

## 3. PHI4 Analytic Lessons Applied to QYM

1. **Why constant-`rmax` Gershgorin is finite-window only (`Y1` scope vs `V1`–`V3`):**
   In `ym_fock_gap_of_matrix_certificate`, the tail row-sum hypothesis
   $\forall i \ge m,\ \sum_{j \neq i} |H_{ij}| \le r_{\max}$ with a fixed global constant $r_{\max}$
   cannot hold on the unbounded degree-4 `ymHamiltonian` on $L^2(\mathbb{R}^{99})$ (where
   off-diagonal quartic entries grow as $O(\mathrm{deg}^2)$). Therefore
   [`ChapterYangMillsLiveCert.lean`](../../timepiece/BookProof/Qym/ChapterYangMillsLiveCert.lean)
   remains a finite-window (`6×6`) Gershgorin arithmetic check. By contrast, PHI4's `V1`–`V3`
   pattern certifies **dynamical trajectories** (real-time unitaries $e^{-itH}\psi$ and Euclidean
   semigroups $e^{-tH}\psi$) using vector-specific degree-`+4` boundary-band truncation
   (`phi4_window_boundary_band_bound`), real-shift `C = 1` decay, and degree-`d` Taylor–Duhamel
   `.T` bilinear enclosures (`sm_defect::amplitude_interval_terms` + `crtSystem_47`).
2. **Quadratic-in-`g` Van Loan Dyson perturbation expansion:**
   Split the inner Weyl-gauge Hamiltonian as $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$, where
   $h_0 = \frac{1}{2}\pi^2 + \frac{1}{2}(\nabla \times A)^2$ is **exactly free Maxwell QED**,
   $V_3$ is the cubic nonabelian cross term, and $V_4$ is the quartic magnetic term. Because
   $h_{\mathrm{QYM}}(g)$ is quadratic in $g$, expanding $U(g, t) = U^{(0)}(t) + g U^{(1)}(t) + g^2 U^{(2)}(t) + O(g^3)$
   is computed without truncation or quadrature error inside any window by the exact
   $3n \times 3n$ block exponential:
   $$\exp\!\left(-i t \begin{pmatrix} H_0 & V_3 & V_4 \\ 0 & H_0 & V_3 \\ 0 & 0 & H_0 \end{pmatrix}\right) = \begin{pmatrix} U^{(0)}(t) & U^{(1)}(t) & U^{(2)}(t) \\ 0 & U^{(0)}(t) & U^{(1)}(t) \\ 0 & 0 & U^{(0)}(t) \end{pmatrix},$$
   capturing free propagation at $O(g^0)$, the 3-gluon vertex at $O(g^1)$, and both the iterated
   3-gluon exchange ($\int\int V_3(s)V_3(u)$) and the 4-gluon contact vertex ($\int V_4(s)$) at $O(g^2)$.
3. **Exact inner-to-outer Lie-bracket homomorphism:**
   Unlike products ($d\Gamma(A)d\Gamma(B) \neq d\Gamma(AB)$), commutators lift identically on
   every $n$-particle sector:
   $$[d\Gamma(A),\, d\Gamma(B)] = d\Gamma([A, B]),\qquad e^{is d\Gamma(h_0)} d\Gamma(V) e^{-is d\Gamma(h_0)} = d\Gamma(e^{is h_0} V e^{-is h_0}).$$
   Hence the inner Gauss-law algebra $[G_a, G_b] = i f_{abc} G_c$ and gauge invariance
   $[h_{\mathrm{QYM}}, G_a] = 0$ immediately lift to all outer multi-particle sectors, and the
   weak-$g$ outer Dyson series factors completely through one-particle amplitudes.

---

## 4. Cadabra2 & Analytic Work Order (`YA1`–`YA5`)

| ID | Target module(s) | Exact deliverable & negative controls |
|---|---|---|
| **`YA1`** | `docs/yang_mills_hamiltonian.cdb`, `docs/qym_magnetic_packet.cdb` | Encode exact rational $h_{\mathrm{QYM}}(g) = h_0 + g V_3 + g^2 V_4$ decomposition and Mehler-Hermite matrix columns (`weyl_expression(g)` + 3-profile `qym_magnetic_packet`) as `(0 = ok): 0` SymPy/Cadabra2 checks, with mutation controls dropping $V_3$ or $V_4$. |
| **`YA2`** | `docs/qym_magnetic_packet.cdb` (or `docs/nested_fock_enclosure.cdb`) | Encode exact Lie-bracket checks `[dΓ(G_a), dΓ(G_b)] = i f_{abc} dΓ(G_c)`, `[dΓ(h₀), dΓ(V_{3,4})] = dΓ([h₀, V_{3,4}])`, and 2-particle vertex factorization $U_2^{(1)} = U_1^{(0)} \vee U_1^{(1)} + U_1^{(1)} \vee U_1^{(0)}$ vs $d\Gamma(A)d\Gamma(B) \neq d\Gamma(AB)$. |
| **`YA3`** | `docs/qym_magnetic_packet.cdb` → `docs/fixtures/qym_rank2_amplitude_bound.json` | Implement PHI4 §5b's exact rational rank-2 signed Duhamel amplitude enclosure (`.T` bilinear inner product, downward `amp_floor`, orthogonality defect, Neumann margin) on `weyl_expression(0.5)` / `qym_magnetic_packet` at $t = 0.01$. |
| **`YA4`** | `docs/qym_magnetic_packet.cdb` | Add symbolic checks for the continuous-momentum parity-even QYM fibre $h_{\mathrm{QYM}}^{\mathrm{cont}}(k, A)$ (`SU(2)` 12-coordinate benchmark), verifying coordinate-parity decoupling, continuous momentum gradient positivity, and nonabelian quartic valley completion. |
| **`YA5`** | `VERIFY_MASS_GAP_NORM_RESIDUAL.md`, `scripts/verify_cdb_modules.sh` | Run strict `cadabra2-cli 2.5.15 private` replay (`PASS / FAIL 0`), lock `.cdb` / JSON SHA-256 digests, and verify `bash scripts/check-non-claims` passes with 0 overclaims. |

---

## 5. Honest Boundaries

- No claim is made of continuum Yang–Mills existence, $L^2(\mathbb{R}^{99} \times \mathbb{Z}_2^{31})$ full-spectrum form-gap closure (`ritzInf > 0` stays explicitly open in [`PLAN_LEAN_SPECIALIST_QYM_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QYM_FLOW.md) `Y2`), or a continuum Millennium mass gap.
- Every truncated cell (`weyl_expression`, `N ≤ 8` diagonalizations, `1.932` lattice control, `qym_magnetic_packet`) certifies a theorem or bound strictly about its declared finite/packet operator.
