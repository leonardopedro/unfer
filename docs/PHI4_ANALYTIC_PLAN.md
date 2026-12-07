# Real scalar λφ⁴ — analytic and Cadabra2 research plan

## 1. Which Hamiltonian enters the outer Fock space?

The implemented scalar has **one field-amplitude coordinate** $s$ and three continuous
momentum coordinates $k$. Its one-particle Hamiltonian acts fibre by fibre on
$L^2(\mathbb R^3_k\times\mathbb R_s)$,

$$
h_{\rm cont}=\tfrac12 p_s^2+\tfrac12 |k|^2s^2
             +\tfrac\lambda4(s^2-v^2)^2,\qquad \lambda,v>0.
$$

Here $k$ is angular wavevector. The Mehler basis consists of Hermite polynomials times
a Gaussian in the Lebesgue realization. The inner field and its conjugate momentum obey
$[s,p_s]=i$. The final Hamiltonian on the outer bosonic Fock space, written on the
finite-particle core in an orthonormal basis of complete inner states, is

$$
H=d\Gamma(h)=\sum_{i,j}\langle e_i,h e_j\rangle C^\dagger(e_i)A(e_j).
$$

The sum indexes basis states of a continuous Hilbert space. Form each ordered product
inside $h$ before taking its matrix element. The right annihilator kills the empty
outer vacuum, and the one-excitation sector evolves by $h$. Keeping the constant
$\lambda v^4/4$ matters because $d\Gamma(h+cI)=d\Gamma(h)+cN_{\rm out}$.
An absolute lower bound $h\ge bI$, $b>0$, gives $H\ge bN_{\rm out}$ for the
identified self-adjoint realization. An inner odd–even splitting measures a different energy.
[Manuscript](../../timepiece/book.tex) · [Scalar formalization plan](../../timepiece/PHI4_FORMALIZATION_PLAN.md)

**Where the spatial field enters.** For a real Schwartz field $f(x)$ use the Fourier
convention $\widehat f(\xi)=\int e^{-2\pi i x\cdot\xi} f(x)\,dx$, with $k=2\pi\xi$.
Plancherel turns the quadratic gradient energy into
$\tfrac12\int (2\pi)^2|\xi|^2|\widehat f(\xi)|^2\,d\xi$.
This accounts for the gradient through a multiplier and introduces no independent
spatial-derivative coordinates or constraints. A pointwise square in the potential gives

$$
\widehat{f^2}(Q)=\int \widehat f(p)\widehat f(Q-p)\,dp.
$$

Distinct momenta contribute to the same transfer $Q$. Multiplication by $(s^2-v^2)^2$
in a single fibre leaves its $k$ fixed. The spatially local interaction therefore requires
its own inner representation, form domain and operator identification. Section 3 gives
a test that distinguishes the two even before constructing quantum dynamics.
[Classical Fourier declarations](../../timepiece/BookProof/Phi4/ChapterScalarFourierIntegral.lean) ·
[Numerical plan](PHI4_NUMERICAL_PLAN.md)

## 2. Hashimoto–SIRK and the full-action defect

On the one-excitation sector take $A=-ith$ for a self-adjoint realization of $h$.
For $\gamma>0$ the bounded resolvent $X=(\gamma I-A)^{-1}$ satisfies
$\operatorname{Re}X=\gamma X^*X$. For decreasing shifts $\gamma_j=N-jd>0$,
the resolvent identity gives $X_j=(I+(m-j)dX_m)^{-1}X_m$. Successive shifted solves
generate a basis $V$ starting at the normalized seed. The finite-window implementation
solves with $h_C=P_C h P_C$ on the range of the Hermite projection $P_C$.
[Hashimoto and Nodera, §§2–4](../../papers/Hashimoto.md)

In physical time set $g=\gamma_m/t$, $R=(gI+i h_C)^{-1}$,
$B=V^+RV$ and $G=gI-B^{-1}$, where $V^+$ is the dual in the physical Gram metric.
The approximate state at time $t$ is $Ve^{tG}V^+\psi$. With $W$ the window metric,
$W_m=V^\dagger W V$ and $L=RVB^{-1}-V$, exact resolvent algebra yields

$$
G^\dagger W_m+W_mG=-2gL^\dagger W L.
$$

Thus $e^{sG}$ is contractive in $W_m$ for $s\ge0$. For the full error, evaluate
$D=iVG-hV$ with the *unprojected* action. When the basis lies in the operator domain
and $\psi=Vc$ exactly, Duhamel gives

$$
\|e^{-ith}\psi-Ve^{tG}c\|
\le \int_0^t\|De^{sG}c\|\,ds
\le t\|Dc\|+\tfrac12t^2\|D\|_{\rm HS}\|Gc\|_{W_m}.
$$

Use Hilbert–Schmidt norms in the physical metrics. For an inexact seed representation
add $\|\psi-Vc\|$. The identity explains why the three-mode window alone cannot price
the error: $hV$ has components in the other eight output modes of the exact fixture.

**Adjoint pairing symmetry for real symmetric $(h, \psi)$.** In the Duhamel return-amplitude
overlap, $\langle\psi, e^{-i(t-s)h} r(s)\rangle = \langle e^{+i(t-s)h}\psi,\, r(s)\rangle$.
Because $h$ and the Gaussian seed $\psi$ are real in the Mehler basis, complex conjugation
reverses the sign of time: $e^{+i(t-s)h}\psi = \overline{e^{-i(t-s)h}\psi}$. `Q6`
implemented `conjugate_nested(&w)` and the step-wise Taylor interval enclosure
`amplitude_interval_terms` in [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) (see
[`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.2–§8.3); `R1`, `R5`, and `R7`
next formalize this real-symmetric Duhamel amplitude bound in Lean 4 and harden the
remaining Rust interval-hygiene checks. The exact rational rank-2 signed-overlap
integral that `R5.3` asked for is evaluated (§4 item 3, §8.11).

## 3. Completed Symbolic, Analytic & Lean Baseline (`Q3`–`Q5`, `Q8`, Dec 2026)

The scalar Cadabra2 module [`phi4_momentum_nested.cdb`](phi4_momentum_nested.cdb)
already passes all **67** `(0 = ok): 0` checks under `scripts/verify_cdb_modules.sh --strict`
(`PASS 27 / FAIL 0`) and emits the exact/reference JSON fixtures below, the last two
from the `R6a` and `R5.3` sections:
- [`fixtures/phi4_momentum_mehler.json`](fixtures/phi4_momentum_mehler.json):
  continuous gradient check (6 expanded terms), retention of $\lambda v^4/4$ and all
  contractions, square completion for unit floor $7/64$, full 11-mode $S_3$ action of
  `unitMomCont` (mean $17/8$, variance $553/32$, outside-window tail $9/2$,
  `odd-seed-column` at `He₁(φ)`), rank-2 Hashimoto–SIRK at shifts $(10, 5)$ with return
  interval $[319447/320000, 39999/40000]$ at $t = 1/100$, outer shift
  $d\Gamma(h+cI) = d\Gamma(h)+cN_{\rm out}$ on occupations $0, 1, 2$, and four mutation controls.
- [`fixtures/phi4_localized_wall.json`](fixtures/phi4_localized_wall.json):
  continuous classical localized-wall checks for $\chi(x) = e^{-\pi|x|^2}$ and
  $f_j(x) = 2\chi(x)\cos(2\pi u_j\cdot x)$ with $u_0 = (1,0,0)$ and $u_1 = (0,2,0)$
  ($\lambda = v = 1$, $k = 2\pi\xi$), proving the $a^2 b^2$ coefficient of
  $\frac{\lambda}{4}\int_{\mathbb{R}^3} |\chi(x)|^2 ((a f_0 + b f_1)^2 - v^2)^2\,d^3x$ is
  $\frac{3}{2}\int_{\mathbb{R}^3} \chi^2 f_0^2 f_1^2 = (1+e^{-2\pi/3})(1+e^{-8\pi/3})/\sqrt{6} \approx 0.458627352548$,
  versus $0.152875784183$ without the mixed pair.
- [`fixtures/phi4_momentum_convolution.json`](fixtures/phi4_momentum_convolution.json) (`Q4`/`Q8`):
  §7 of `phi4_momentum_nested.cdb` computes closed-form **continuous** $\int_{\mathbb{R}^3} d^3p$
  and $\int_{\mathbb{R}^3} d^3Q$ momentum-convolution integrals of continuous Mehler–Hermite
  functions $g_\alpha(p) = \prod_{r=1}^3 \mathrm{He}_{\alpha_r}(p_r) e^{-p_r^2/4}$ for
  $(0,0,0)\!*\!(0,0,0)$, $(2,0,0)\!*\!(0,0,0)$, and $(2,0,0)\!*\!(0,2,0)$ with exact Plancherel
  norms ($64\pi^{9/2}$, $48\pi^{9/2}$, $36\pi^{9/2}$) and the `drop-cross-coordinate-factor`
  mutation control, verified in [`nested_fock_algebra/src/phi4_momentum.rs`](../nested_fock_algebra/src/phi4_momentum.rs)
  (`continuous_mehler_convolution_matches_fixture` and continuous Simpson quadrature).
- [`fixtures/phi4_localized_quartic_gram.json`](fixtures/phi4_localized_quartic_gram.json) (`R6a`):
  §2b's continuous spatial quartic Gram $W_{jk}$ of the localized packets and the
  completed-chain forms (see item 5 of §4).
- [`fixtures/phi4_rank2_amplitude_bound.json`](fixtures/phi4_rank2_amplitude_bound.json) (`R5.3`):
  §5b's exact rational signed Duhamel amplitude charge and the two-sided full-action
  return interval (see item 3 of §4 and [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.11).

**Throughout, only the Krylov space in SIRK approximations is discrete, never momentum space.**

**Lean 4 milestones landed (2026-11-28..2026-12-03, `Work/Phi4Audit.lean`):**
- [`ChapterScalarMomentumGap.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomentumGap.lean)
  and [`ChapterScalarParityL2.lean`](../../timepiece/BookProof/Phi4/ChapterScalarParityL2.lean):
  general-$(\lambda, v)$ `contGap`, `wall_completion`, `momCont_inner_gap`, `momCont_closure_floor`,
  `momCont_outer_gap`, and `L²(ℝ⁴)` parity unitaries `fieldParityL2` / `spatialParityL2`
  commuting with `clExt`.
- [`ChapterScalarZeroVacuum.lean`](../../timepiece/BookProof/Phi4/ChapterScalarZeroVacuum.lean),
  [`ChapterScalarSpectral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectral.lean),
  [`ChapterScalarInnerSpectral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarInnerSpectral.lean),
  [`ChapterScalarSpectralMeasure.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectralMeasure.lean),
  and [`ChapterScalarResolventIntegral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarResolventIntegral.lean):
  `momCont_vacuum_unique_ground`, orthogonal rank-1 `vacuumProj`, degenerate inner spectral
  gap, scalar Borel `outerSpectralMeasure`, zero atom at $z = 1$, and unconditional
  `outerSpectralMeasure_integral_resolvent_res`. On 2026-12-02..03,
  [`ChapterSpectralPvmGeneral.lean`](../../timepiece/BookProof/InducedSystems/ChapterSpectralPvmGeneral.lean)
  and [`ChapterBorelFunctionalCalculus.lean`](../../timepiece/BookProof/InducedSystems/ChapterBorelFunctionalCalculus.lean)
  landed non-cyclic `spectralPvmGeneral` and `borelCalculus`, ready to wire in `R2`.
- [`ChapterScalarPacketForm.lean`](../../timepiece/BookProof/Phi4/ChapterScalarPacketForm.lean)
  (continuous-$\mathcal{S}(V, \mathbb{C})$ packet substrate),
  [`ChapterScalarPacketFamily.lean`](../../timepiece/BookProof/Phi4/ChapterScalarPacketFamily.lean)
  (`packetFamily_friedrichs_extension_of_real`),
  [`ChapterScalarExchangeNegativity.lean`](../../timepiece/BookProof/Phi4/ChapterScalarExchangeNegativity.lean),
  and [`ChapterScalarExchangeChain.lean`](../../timepiece/BookProof/Phi4/ChapterScalarExchangeChain.lean)
  proved that the bare number-changing exchange term $T = \sum_{j \ne k}(a_k^\dagger)^2 a_j^2$
  is unbounded below (`-2 chainCoef m ≤ -2 m² → −∞` on $|2m, 2m\rangle - |2m-2, 2m+2\rangle$).
- [`ChapterScalarFourierIntegral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarFourierIntegral.lean)
  proved `fourier_grad_energy_eq`, `localizedWall_polarization`, and the unassumed continuous
  dispersion and leakage floors:

| theorem | statement |
|---|---|
| `dispersion_floor` / `dispersion_floor_of_frequency` | `(k₀/2)‖ψ‖² ≤ ½(‖p_φψ‖² + k₀²‖φψ‖²)` on `polyGaussCore (d := 4)`, sharp constant `½√c` |
| `dispersion_floor_composed` / `dispersion_floor_composed_of_support` | `(k₀/2)‖ψ‖² ≤ ½(‖p_φψ‖² + ⟨ψ, \|k\|²φ²ψ⟩)` from `‖k‖ < k₀ ⇒ ψ = 0` alone |
| `momentum_floor_of_fourier_support` / `grad_floor_of_support` | separate momentum-half (`k₀² ∫ ‖f‖² ≤ ∑_m ∫ ‖∂_{b_m} f‖²`) and field-half (`k₀²‖φψ‖² ≤ ⟨ψ, \|k\|²φ²ψ⟩`) support bounds |
| `multiplier_floor_of_ball_mass` / `dispersion_floor_composed_of_support_leakage` | effective-support leakage floor `(k₀√(1−δ)/2)‖ψ‖² ≤ ½(‖p_φψ‖² + ⟨ψ, \|k\|²φ²ψ⟩)` |
| `dispersion_floor_of_momentum_and_field_support` | `k₀²(‖ψ‖² + ‖φψ‖²) ≤ ‖p_φψ‖² + ⟨ψ, \|k\|²φ²ψ⟩` |
| `localizedWall_energy_nonneg` / `localizedWall_mixed_coefficient_nonneg` | `0 ≤ (λ/4) ∫ (χ (φ² − v²))²` and `0 ≤ ∫ (3/2) χ² f₀² f₁²` |

**Promoted 2026-12-07 numerical sweep record:** all 44 cells of
[`fixtures/phi4_momentum_sirk_sweep.json`](fixtures/phi4_momentum_sirk_sweep.json) were
re-measured on `x86_64` with AVX2 kernels (`154.2 min` total cell time via resumable
`scripts/sweep-phi4-cells`, cross-checked against `aarch64` NEON via
`scripts/check-phi4-cross-target` and `scripts/compare-phi4-leaves`), carrying `momentum_support`
(`0.155876 × width_k` at $\delta = 10^{-3}$) and `momentum_support_tolerance_sweep`
($10^{-3} \dots 10^{-9}$, floor `0.077899 → 0.000777`, factor $\approx 0.464$ per decade),
verified by [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.5 and
`scripts/check-phi4-doc-timings.py`.

## 4. Next Symbolic & Analytic Derivations (`R1`, `R4`, `R5`, `R6`)

Guided directly by the numerical findings in `VERIFY_PHI4_MOMENTUM.md` and the Lean 4
theorems in `BookProof/Phi4/`, the next Cadabra2 and analytic derivations close four gaps:

1. **Combined momentum+wall square completion (`R5.1`, feeding Lean `R4` & Rust `R8`):**
   In `VERIFY_PHI4_MOMENTUM.md` §8.5, the pure-dispersion leakage floor `0.077899` at
   $\delta = 10^{-3}$ sits below the unconditional $k = 0$ wall floor $7/64 = 0.109375$ because
   it omits $\frac{\lambda}{4}(\phi^2 - v^2)^2$. Extend `phi4_momentum_nested.cdb` to check
   the exact identity combining effective momentum floor $k_{\mathrm{eff}}^2 = k_0^2(1 - \delta)$
   with shifted square completion around $\phi^2 - v^2 - (\alpha^2 - k_{\mathrm{eff}}^2)/\lambda$
   in **both** regimes:
   - $k_{\mathrm{eff}}^2 < \lambda v^2$: combined floor strictly exceeds $\max(\mathrm{contGap}, k_{\mathrm{eff}}/2)$;
   - $k_{\mathrm{eff}}^2 \ge \lambda v^2$ (single-well closure, e.g. `width_k = 2.5`): choosing
     $\alpha = \sqrt{k_{\mathrm{eff}}^2 - \lambda v^2}$ eliminates the $\phi^2$ term and yields
     $\frac{1}{2}\sqrt{k_{\mathrm{eff}}^2 - \lambda v^2} + \frac{\lambda v^4}{4}$, with a
     `distinguish` mutation control verifying that dropping $\lambda v^4/4$ understates the
     high-$k$ floor by $\lambda v^4/4$.
2. **Odd-$\phi$-parity `3α/2` floor (`39/64`) and odd-seed variance (`R5.2`, feeding Lean `R4` & Rust `R8`):**
   `phi4_momentum_sirk.rs::parity_gap_and_comparison_contrast` measures `odd_ground > even_ground`
   (`2.7509` vs `1.1503`) while only checking against the even bound `7/64`. Extend
   `phi4_momentum_nested.cdb` (which already computes `act(He(1, x))` with mean `59/8`) to verify
   the odd-parity harmonic identity `(3α/2)‖ψ‖² ≤ ½(‖p_φψ‖² + α²‖φψ‖²)`, the sharp unit odd
   floor **`39/64`** ($\lambda = v = 1, \alpha = 1/2$), and the exact rational odd-seed variance.
3. **Exact rational rank-2 signed Duhamel amplitude-overlap bound (`R5.3`, feeding Lean `R1` & Rust `R7`):**
   Compute in exact rationals/Taylor polynomials on the 11-mode $S_3$ rank-2 benchmark ($t = 1/100$)
   the signed overlap integral $|\int_0^t \langle \overline{w(t-s)}, r(s)\rangle\,ds|$ and
   triangular replacement term $\int_0^t F(t-s)\|r(s)\|\,ds$, quantifying how much the signed
   amplitude route sharpens `[319447/320000, 39999/40000]` over the state-norm bound.
   **Done (2026-12-07).** `docs/phi4_momentum_nested.cdb` §5b integrates both terms exactly: the
   signed overlap is $-5.116341887\times10^{-4} - 4.869003555\times10^{-4}\,i$
   ($|S| = 7.062872\times10^{-4}$), the per-cell replacement is $3.078563\times10^{-4}$, and the
   charge $a = 1.014144\times10^{-3}$ (leakage exactly $0$). That is $10.0\times$ below the
   Cauchy–Schwarz overlap $7.092840\times10^{-3}$ and $26.2\times$ below the state-norm charge
   $2.654885\times10^{-2}$. The two-sided full-action return interval tightens the **ceiling**
   from $39999/40000$ to $4999432889/5000000000$ (slack $2.5\times10^{-5} \to 1.134\times10^{-4}$,
   a $4.54\times$ tightening) but not the floor: its low end $0.9958343474$ sits below
   `319447/320000`, because the second-moment floor is about the exact window while the rank-2
   flow is already $8.65\times10^{-4}$ below that window's return. Bound by
   `docs/fixtures/phi4_rank2_amplitude_bound.json` and the `fock_sirk` test
   `rank_two_signed_amplitude_bound_binds_the_full_action`; see
   [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.11.
4. **2-particle outer factorization check (`R5.4`, pairing with Lean `R3` & Rust `R9`):**
   Extend §6 of `phi4_momentum_nested.cdb` to verify exact `dΓ(h)` action on symmetric
   2-particle states $|\psi, \psi\rangle$ and confirm the $O(t^2)$ agreement of
   $(I - it\,d\Gamma(h) - \tfrac12 t^2 d\Gamma(h)^2)|\psi, \psi\rangle$ with the tensor product
   of one-particle flows, contrasting again with `dΓ(h²)` (`dΓ(h)² ≠ dΓ(h²)`).
5. **Completed continuous-integral quartic Gram matrix & odd-parity continuous convolutions (`R6a`, resolving `ChapterScalarExchangeChain`):**
   `ChapterScalarExchangeChain.lean` proved that the bare packet exchange term
   $T = \sum_{j \ne k} (a_k^\dagger)^2 a_j^2$ is unbounded below ($-2 m^2 \to -\infty$) because it
   omits the diagonal normal-ordered `:φ⁴:` self-terms. Extend `phi4_momentum_nested.cdb`:
   - Compute the continuous-integral $2\times 2$ localized quartic Gram matrix
     $W_{jk} = \frac{\lambda}{4}\int_{\mathbb{R}^3} |\chi(x)|^2 f_j(x)^2 f_k(x)^2\,d^3x$ for the
     localized Gaussian-cosine packets (`W ≻ 0`), verify $\langle \psi_m, Q_{\rm comp}\psi_m\rangle \ge 0$
     on $\psi_m = |2m, 2m\rangle - |2m - 2, 2m + 2\rangle$ ($m = 1, 2, 3$) using the completed
     quartic $Q_{\rm comp} = \sum_{j,k} W_{jk}(a_k^\dagger)^2 a_j^2$, and add a `distinguish`
     control deleting $W_{00}, W_{11}$ that recovers $-2\,\mathrm{chainCoef}(m) < 0$ (feeding Lean `R6b` & Rust `R9`).
     **Done (2026-12-05).** `docs/phi4_momentum_nested.cdb` §2b computes `W`
     (`[[0.11882777, 0.07643789], [0.07643789, 0.10209337]]`, `det = 6.2888e-3 > 0`), verified
     entry by entry against a direct 3-D Gaussian integral, and records
     `⟨ψ_m, Q_comp ψ_m⟩ = 0.9180, 3.0509, 7.5048` for `m = 1,2,3` against the bare
     `−9.798, −37.947, −81.976`. One correction was needed: the `j,k` sum already carries both
     orderings, so the off-diagonal part is `W₀₁·⟨ψ,Tψ⟩`, not `2W₀₁·⟨ψ,Tψ⟩`. Bound by
     `docs/fixtures/phi4_localized_quartic_gram.json`, `localized_quartic_gram` and the
     `fock_sirk` test `completed_quartic_gram_restores_positivity_at_the_chain`.
   - Extend §7 (`phi4_momentum_convolution.json`) to odd-parity continuous Mehler–Hermite
     convolutions $(1,0,0)\!*\!(1,0,0)$ and $(1,0,0)\!*\!(0,1,0)$ and verify positive-definiteness
     of the $3\times 3$ continuous overlap Gram matrix $\int_{\mathbb{R}^3} \Psi_{\alpha\beta}(Q)\Psi_{\gamma\delta}(Q)\,d^3Q$.
     **Done (2026-12-05).** §7 admits `He₁`/`He₃` and the odd pairs
     `(1,0,0)∗(0,0,0)` and `(1,0,0)∗(0,1,0)`; new §7b forms the `3×3` overlap Gram
     (`64/32/32/48/32 · π^{9/2}`, determinant `65536π^{27/2}`), whose mixed even/odd entries
     vanish exactly by parity. Positivity is certified by the two exact leading minors. The
     module was executed through `scripts/gen-phi4-fixtures` under `sympy 1.13.3`, because
     that host had no `cadabra2-cli`; the section has since been re-run under the flake's
     engine — see [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §8.9.

All new checks must print `(0 = ok): 0` and pass `scripts/verify_cdb_modules.sh --strict`.
[`Replay and checks`](VERIFY_PHI4_MOMENTUM.md) · [`Master work order`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md) · [`Numerical plan`](PHI4_NUMERICAL_PLAN.md)

## 5. Frozen Comparison Benchmarks Only (Do Not Extend)

The following earlier artifacts use different operators and are retained solely
as reproducible regression/contrast benchmarks:

- **Periodic lattice comparison (`docs/phi4_mehler.cdb`, `docs/fixtures/phi4_mehler.json`):**
  Finite-difference cubic grid with spacing $a$ and periodic neighbor links.
  - 1-site ($a = \lambda = v = 1$): mean $5/8$, variance $97/32$, return lower
    bound $1 - (97/32)t^2$ (`ChapterScalarSirk.lean`).
  - 2-site ($2\times 1\times 1$): uniform/staggered rotation gives mean $13/4$,
    variance $337/16$, aliased quartic $(u^4 + 6 u^2 w^2 + w^4)/2$, and rank-two
    analytic interval $[159663/160000,\; 39991/40000]$ at $t = 1/100$
    (`ChapterScalarTwoSite.lean`, `ChapterScalarRankTwo.lean`; 29 checks + 4
    mutation controls).
- **Auxiliary decoupled static-jet fibre (`BookProof/Phi4/ChapterScalarJet.lean`):**
  $h_{\mathrm{jet}} = \frac{1}{2}p_s^2 + \frac{1}{2}(j_1^2+j_2^2+j_3^2) + U(s)$
  with mean $17/8$ and variance $145/32$ (missing the continuous momentum–field
  coupling $\frac{1}{2}|\vec{k}|^2\phi^2$ of $h_{\mathrm{cont}}$).
- **Legacy Higgs & N12 scalar pilot:**
  [Higgs comparison](../fock_sirk/tests/sm_higgs_mechanism_sirk.rs) ·
  [Numerical program](PHI4_NUMERICAL_PLAN.md)
