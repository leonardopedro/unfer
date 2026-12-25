# Real scalar λφ⁴ — analytic and Cadabra2 research plan

Companion center-of-mass real-time FRG track: [`PHI4_ININ_FRG_PLAN.md`](../../timepiece/PHI4_ININ_FRG_PLAN.md).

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
inside $h$ before taking its matrix element. Because $\lambda\varphi^4$ contains no spatial
derivatives in its quartic potential, [`book.tex`](../../timepiece/book.tex) (lines 3731–3740
and §"Quadratic Ordering", lines 4030–4059) places all self-interactions inside the
one-particle operator $h$, keeping $H = d\Gamma(h)$ purely quadratic with **no outer quartic
couplings**. Furthermore, [`ChapterSecondQuantizationFriedrichs.lean`](../../timepiece/BookProof/ChapterSecondQuantizationFriedrichs.lean)
proves unconditionally—with no boundedness and no one-particle essential self-adjointness
hypothesis—that $(d\Gamma(h))_F = \overline{d\Gamma(h_F)}$ and $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$
on both `FockH` and `hbosonicFock`. The right annihilator kills the empty outer vacuum, and
the one-excitation sector evolves by $h$. Keeping the constant $\lambda v^4/4$ matters because
$d\Gamma(h+cI)=d\Gamma(h)+cN_{\rm out}$. An absolute lower bound $h\ge bI$, $b>0$, gives
$H\ge bN_{\rm out}$ for the identified self-adjoint realization. An inner odd–even splitting
measures a different energy.
[Manuscript](../../timepiece/book.tex) · [Scalar formalization plan](../../timepiece/PHI4_FORMALIZATION_PLAN.md)

**Why no quartic convolution or outer quartic coupling is needed (`book.tex` decoupling).**
In [`book.tex`](../../timepiece/book.tex) (§"Free field parametrization in Statistical Field Theory",
lines 3716–3755, 3880–4008, and §"Quadratic Ordering", lines 4031–4059), the scalar quantum field
is parametrized on the symmetric Fock space $\Gamma^s(L^2(\mathbb{R}^3_k \times \mathbb{R}_\varphi))$
over the direct product of position/momentum and field amplitude, so $k$ and $\varphi$ are **decoupled**
coordinates in the inner Hilbert space (coupled only through the diagonal quadratic gradient multiplier
$\tfrac12 |k|^2 \varphi^2$ after Plancherel on $\widehat{f}(\xi)$, $k = 2\pi\xi$). Because
$\tfrac{\lambda}{4}(\varphi^2 - v^2)^2$ contains **no field derivatives**, no jet constraints, no
cross-momentum quartic convolution, and no outer quartic couplings are needed: `momContModel` and
$H = d\Gamma(h_{\mathrm{cont}})$ already define the full 3+1D continuous $\lambda\varphi^4$ theory directly.
The classical Schwartz convolution $\widehat{f^2}(Q) = \int \widehat{f}(p)\widehat{f}(Q - p)\,dp$ and
multi-packet exchange checks retained in §3 serve purely as contrast/diagnostic benchmarks (showing why
naive outer exchange truncations hit `packetExchangeFam_two_unbounded_below` while `book.tex`'s
decoupled-coordinate $d\Gamma(h_{\mathrm{cont}})$ stays positive and essentially self-adjoint).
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
reverses the sign of time: $e^{+i(t-s)h}\psi = \overline{e^{-i(t-s)h}\psi}$. Lean 4 proves
this time-reversal identity on `L²(ℝ⁴)` (`innerHam_time_reversal_seed`) together with the
full general finite-rank Duhamel state, signed return-amplitude, orthogonality-defect, and
multi-step restart bounds in [`ChapterScalarAmplitudeDefect.lean`](../../timepiece/BookProof/Phi4/ChapterScalarAmplitudeDefect.lean)
(`S1` **DONE**, 2026-12-16), matching [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) `R7`'s
bilinear interval pairing $w(t-s)^T r(s)$. In Cadabra2/SymPy (§5b of
[`phi4_momentum_nested.cdb`](phi4_momentum_nested.cdb)), `S5.1` (**DONE**, 2026-12-16)
switched lines 462 and 469 from `.H` to `.T` and line 525 to `amp_floor` downward rounding,
yielding $|S| \le 1846747/2500000000 = 7.3870\times 10^{-4}$, amplitude charge
$a = 654097/625000000 = 1.0466\times 10^{-3}$ (still beating the $39999/40000$ threshold
$1.0583\times 10^{-3}$ by $1.1\%$), and return interval
$[9957696603/10000000000,\; 9999513983/10000000000]$.

## 3. Completed Symbolic, Analytic & Lean Baseline (`Q3`–`Q8`, `R1`–`R9`, `S1`–`S7` Wave through 2026-12-16)

The scalar Cadabra2 module [`phi4_momentum_nested.cdb`](phi4_momentum_nested.cdb)
passes all **89** `(0 = ok): 0` checks under `scripts/verify_cdb_modules.sh --strict`
(`PASS 28 / FAIL 0` under `cadabra2-cli` 2.5.15; deterministic engine-free verification via
[`../scripts/gen-phi4-fixtures`](../scripts/gen-phi4-fixtures) under `sympy 1.13.3`) and emits
five exact/reference JSON fixtures:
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
- [`fixtures/phi4_momentum_convolution.json`](fixtures/phi4_momentum_convolution.json) (`Q4`/`Q8` + `R6a`):
  §7 and §7b of `phi4_momentum_nested.cdb` compute closed-form **continuous** $\int_{\mathbb{R}^3} d^3p$
  and $\int_{\mathbb{R}^3} d^3Q$ momentum-convolution integrals of continuous Mehler–Hermite
  functions $g_\alpha(p) = \prod_{r=1}^3 \mathrm{He}_{\alpha_r}(p_r) e^{-p_r^2/4}$ for even and
  odd pairs $(0,0,0)\!*\!(0,0,0)$, $(2,0,0)\!*\!(0,0,0)$, $(2,0,0)\!*\!(0,2,0)$,
  $(1,0,0)\!*\!(0,0,0)$, $(1,0,0)\!*\!(0,1,0)$, exact Plancherel norms, and the $3\times 3$
  real $\Psi$ overlap Gram (`det = 65536 π^{27/2}`, exact zero even/odd block, `parity-blind-odd-mode`
  control), verified in [`nested_fock_algebra/src/phi4_momentum.rs`](../nested_fock_algebra/src/phi4_momentum.rs).
- [`fixtures/phi4_localized_quartic_gram.json`](fixtures/phi4_localized_quartic_gram.json) (`R6a`):
  §2b's continuous spatial quartic Gram $W_{jk} = \frac{\lambda}{4}\int_{\mathbb{R}^3} |\chi(x)|^2 f_j(x)^2 f_k(x)^2\,d^3x$
  (`W ≻ 0`, `det = 6.2888e-3`), positive completed-chain forms (`0.9180, 3.0509, 7.5048` vs bare
  `-9.798, -37.947, -81.976`), and exact off-diagonal check `W₀₁·⟨ψ,Tψ⟩` (not `2 W₀₁`).
- [`fixtures/phi4_rank2_amplitude_bound.json`](fixtures/phi4_rank2_amplitude_bound.json) (`R5.3` + `S5.1` fixed):
  §5b's rational rank-2 Duhamel amplitude charge with real bilinear `.T` pairing and downward
  `amp_floor` (`signed_overlap_upper = 1846747/2500000000`, `amplitude_charge = 654097/625000000`,
  `return_interval = [9957696603/10000000000, 9999513983/10000000000]`).

**Throughout, only the Krylov space in SIRK approximations is discrete, never momentum space.**

**Lean 4 milestones landed (2026-11-28..2026-12-16, `BookProof/Phi4/`, audited in [`Work/Phi4Audit.lean`](../../timepiece/Work/Phi4Audit.lean) with zero `sorry`, standard axioms only):**
- [`ChapterScalarMomentumGap.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomentumGap.lean),
  [`ChapterScalarOddGap.lean`](../../timepiece/BookProof/Phi4/ChapterScalarOddGap.lean), and
  [`ChapterScalarParityL2.lean`](../../timepiece/BookProof/Phi4/ChapterScalarParityL2.lean):
  general-$(\lambda, v)$ `contGap`, `wall_completion`, `momCont_inner_gap`, `momCont_closure_floor`,
  `momCont_outer_gap`, `dispersion_wall_combined_floor` + `dispersion_wall_single_well` ($k_2 > \lambda v^2$),
  unit odd-$\varphi$ floor **`39/64`** (`unitMomCont_inner_gap_odd`, lifted to full `clDom` in
  `unitMomCont_closure_floor_odd`) + `phi4_seeded_ritz_error`,
  and `L²(ℝ⁴)` parity unitaries `fieldParityL2` / `spatialParityL2` commuting with `clExt`.
- [`ChapterScalarZeroVacuum.lean`](../../timepiece/BookProof/Phi4/ChapterScalarZeroVacuum.lean),
  [`ChapterScalarSpectral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectral.lean),
  [`ChapterScalarInnerSpectral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarInnerSpectral.lean),
  [`ChapterScalarSpectralMeasure.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectralMeasure.lean),
  [`ChapterScalarResolventIntegral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarResolventIntegral.lean),
  [`ChapterScalarSpectralPvm.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectralPvm.lean), and
  [`ChapterScalarAmplitudeDefect.lean`](../../timepiece/BookProof/Phi4/ChapterScalarAmplitudeDefect.lean):
  `momCont_vacuum_unique_ground`, rank-1 `vacuumProj`, `outerSpectralMeasure`, zero atoms at $z = 1$
  (`innerCayley_spectralMeasure_singleton_one_eq_zero`, `innerBorelCalculus_indep_at_one`),
  non-cyclic Borel PVMs `outerPvm` / `innerPvm` (via [`ChapterSpectralPvmGeneral.lean`](../../timepiece/BookProof/InducedSystems/ChapterSpectralPvmGeneral.lean)
  and [`ChapterBorelFunctionalCalculus.lean`](../../timepiece/BookProof/InducedSystems/ChapterBorelFunctionalCalculus.lean)),
  spectral gap projections (`innerPvm_Iio_contGap_eq_zero`, `outerPvm_Iio_zero_eq_zero`,
  `outerPvm_Ioo_zero_contGap_eq_zero`, `outerPvm_singleton_zero_eq_vacuumProj`),
  `innerHam_time_reversal_seed`, and complete finite-rank Duhamel defect/amplitude/orthogonality/restart
  theorems (`duhamel_inner_eq_all`, `duhamel_state_error_bound`, `duhamel_signed_amplitude_bound`,
  `return_prob_error_of_amplitude_error`, `norm_sq_sub_of_orthogonality_defect`,
  `restarted_duhamel_state_error_bound`).
- [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean),
  [`ChapterScalarCrtCertificate.lean`](../../timepiece/BookProof/Phi4/ChapterScalarCrtCertificate.lean),
  and [`ChapterSirkCrtPrecision.lean`](../../timepiece/BookProof/Sirk/ChapterSirkCrtPrecision.lean):
  `window_flow_tendsto`, unconditional $C = 1$ self-adjoint & leaky SIRK bounds
  (`phi4_sirk_error_bound_selfAdjoint`, `phi4_sirk_error_bound_leaky`),
  `momCont_innerStoneFlow_eq_friedrichs`, `momCont_outerStoneFlow_eq_gammaBosonic`
  (`Γ(innerStoneFlow)`), $n$-particle return-amplitude factorization & error
  (`momCont_outer_purePow_return_amplitude`, `momCont_outer_return_prob_error`),
  inner & outer $\Gamma(P)$ parity Stone-flow commutation (`fieldParityL2_comm_innerStoneFlow`,
  `spatialParityL2_comm_innerStoneFlow`, `outerFieldParity_comm_outerStoneFlow`,
  `outerSpatialParity_comm_outerStoneFlow`), Neumann inverse perturbation (`neumann_inv_perturbation`),
  exact dyadic CRT recovery (`dyadic_crt_exact_recovery`, `dyadic_crt_matrix_exact_recovery`),
  and combined CRT–Duhamel return bounds (`phi4_crt_duhamel_return_bound`,
  `phi4_dyadic_crt_duhamel_return_bound`).
- [`ChapterScalarPacketForm.lean`](../../timepiece/BookProof/Phi4/ChapterScalarPacketForm.lean),
  [`ChapterScalarPacketFamily.lean`](../../timepiece/BookProof/Phi4/ChapterScalarPacketFamily.lean),
  [`ChapterScalarExchangeNegativity.lean`](../../timepiece/BookProof/Phi4/ChapterScalarExchangeNegativity.lean),
  [`ChapterScalarExchangeChain.lean`](../../timepiece/BookProof/Phi4/ChapterScalarExchangeChain.lean), and
  [`ChapterScalarFourierIntegral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarFourierIntegral.lean):
  continuous-`V` `packetFamily_friedrichs_extension_of_real`, bare-exchange unboundedness below
  (`packetExchangeFam_two_unbounded_below`), `fourier_grad_energy_eq`, `localizedWall_polarization`,
  and derived continuous dispersion/leakage floors (`dispersion_floor_composed_of_support_leakage` at $k_0\sqrt{1-\delta}/2$).
- [`ChapterSecondQuantizationFriedrichs.lean`](../../timepiece/BookProof/ChapterSecondQuantizationFriedrichs.lean) (`2026-12-16`):
  unconditional Friedrichs conservation `(dΓ(h))_F = clExt (dΓ(h_F))` and multiplicative unitary flow
  `Γ(e^{-it h_F}) = e^{-it (dΓ(h))_F}` on both `FockH` and `hbosonicFock` (`dGamma_friedrichs_eq_closure`,
  `gammaFock_stoneU_eq_friedrichs_stoneU`, `hbosonic_dGamma_friedrichs_eq_closure`,
  `gammaBosonic_stoneU_eq_friedrichs_stoneU` via `gammaBosonicCompleteCLM`) with **no boundedness and no
  one-particle ESA hypothesis**, synced into [`Book/Lambda4Scalar.lean`](../../timepiece/Book/Lambda4Scalar.lean),
  [`Book/SecondQuantizationEsa.lean`](../../timepiece/Book/SecondQuantizationEsa.lean),
  [`Book/FreeField.lean`](../../timepiece/Book/FreeField.lean),
  [`Book/ProofPlans.lean`](../../timepiece/Book/ProofPlans.lean),
  [`Book/SirkReliability.lean`](../../timepiece/Book/SirkReliability.lean),
  [`Book/EuclideanMomentHierarchy.lean`](../../timepiece/Book/EuclideanMomentHierarchy.lean), and
  [`Book/Glossary.lean`](../../timepiece/Book/Glossary.lean) (`8049` math snippets, `0` KaTeX failures).

**Promoted 2026-12-07 numerical sweep record:** all 44 cells of
[`fixtures/phi4_momentum_sirk_sweep.json`](fixtures/phi4_momentum_sirk_sweep.json) were
re-measured on `x86_64` (`154.2 min` total cell time via resumable `scripts/sweep-phi4-cells`),
with `momentum_support_tolerance_sweep` ($10^{-3} \dots 10^{-9}$, floor `0.077899 → 0.000777`),
`R7` exact analytical interval integration, `R8` parity brackets & combined floor, and `R9`
2-particle outer factorization & completed quartic contrast, verified in
[`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md) §§8.5–8.11 and gated by
`scripts/check-phi4-doc-timings.py` + `scripts/check-phi4-doc-counts.py`.

## 4. Symbolic & Analytic Results (`U1`–`U5` DONE, 2026-12-17)

### 4.1 Status of `R5`–`R6`, `S1`/`S5.1`, and `.cdb` §8b (`U5` DONE)

- **`R6a` (contrast benchmark), `S5.1` (fixed `.H`→`.T` & `amp_floor` in §5b), `S1` (general Duhamel in Lean), and `U5` (§8b):** **DONE** (2026-12-16..17; [`phi4_momentum_nested.cdb`](phi4_momentum_nested.cdb) SHA-256 `fee2c2e5e8ebd8eccd0d2a6ca45497b2c9cd0641839c5cbcb2596ff08e7773c6` tracked in [`VERIFY_PHI4_MOMENTUM.md`](VERIFY_PHI4_MOMENTUM.md)).
- **`U5a` (`R5.1` combined momentum+wall completion in §8b):** encodes Lean's `dispersion_wall_combined_floor` and `dispersion_wall_single_well` (`k_eff² > λv²`) as `(0 = ok): 0` checks in `phi4_momentum_nested.cdb`, plus a `distinguish` mutation control dropping $\lambda v^4/4$ at high $k$.
- **`U5b` (`R5.2` odd-`φ`-parity `3α/2` / `39/64` and odd-seed variance in §8b):** verifies `(3α/2)‖ψ‖² ≤ ½(‖p_φψ‖² + α²‖φψ‖²)`, `odd_unit_floor = (39/32) * alpha` (giving `39/64` at `α = 1/2`), and the exact rational odd-seed expectation `59/8`.
- **`U5c` (`R5.4` 2-particle outer factorization in §8b):** verifies exact `dΓ(h)` vs `dΓ(h²)` on symmetric 2-particle states and $O(t^2)$ factorization agreement.

### 4.2 Analytic & Certificate Anchors (`U1`–`U4` DONE)

- **`U4` (Rust-to-Lean dyadic-rational / CRT certificates):** [`sm_defect.rs`](../fock_sirk/src/sm_defect.rs) exports bit-exact IEEE-754 dyadic rationals (`DyadicRat`, `f64_to_dyadic`, `dyadic_matrix_json`, `dyadic_vector_json`, `phi4_dyadic_certificate_json`), matched in Lean [`ChapterScalarCrtCertificate.lean`](../../timepiece/BookProof/Phi4/ChapterScalarCrtCertificate.lean) by `dyadic_den_dvd_pow_two`, `crtSystem_3_5_7_11`, `phi4_ieee_dyadic_crt_duhamel_return_bound`, `phi4_rank2_dyadic_crt_return_certificate`, and `phi4_horner_certInterval_duhamel_return_bound`.
- **`U1`–`U3` (Borel Stone-flow/unbounded calculus, general odd gap, outer `Γ(conjL2)`, & corpus SIRK/U-SIRK):**
  Existence and uniqueness of `momContModel p` and $H = d\Gamma(h_{\mathrm{cont}})$ are proved in Lean 4 alongside [`ChapterScalarSpectralPvm.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSpectralPvm.lean) (`borelCalculus_exp_eq_stoneU`, `innerBorelCalculus_exp_eq_innerStoneFlow`, `outerBorelCalculus_exp_eq_outerStoneFlow`, `innerBorelCalculus_res_neg_one_eq`, `outerBorelCalculus_res_neg_one_eq`, `unboundedBorelDom`/`unboundedBorelApply`/`unboundedBorelApply_id`/`innerUnboundedBorel`/`outerUnboundedBorel`, `pvm_comm_of_comm_unitary`), [`ChapterScalarOddGap.lean`](../../timepiece/BookProof/Phi4/ChapterScalarOddGap.lean) (general-$(\lambda,v)$ `contGapOdd`, `momCont_closure_floor_odd`), [`ChapterScalarMomentumGap.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomentumGap.lean) & [`ChapterScalarFourierIntegral.lean`](../../timepiece/BookProof/Phi4/ChapterScalarFourierIntegral.lean) (`momCont_closure_dispersion_wall_floor`, `dispersion_wall_floor_of_ball_mass`), [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean) (`*parity*_comm_*Pvm`, `outerConj`/`outerConj_outerStoneFlow`, `phi4_sirk_numericalBall_error_bound`, `phi4_sirk_numericalRange_decay_bound`, `phi4_sirk_budget_nonGrowth`, `phi4_sirk_shifts_positive`, `phi4_sirk_restart_accumulation`, `phi4_window_singleTime_shiftInvert_tendsto`, `phi4_window_flow_error_bound`, `phi4_window_return_prob_error_bound`, `phi4_window_zero_leakage_of_mem_window`), and [`ChapterScalarMomRankTwo.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomRankTwo.lean) (`MomRankTwo.{hWinSymQ_lowerBounded, res5RealQ_isRatShiftInvert, res5RealQ_opBound, phi4_rank2_uSirk_error_bound}`).
  *(Honest scope: `phi4_sirk_numericalBall_error_bound` / `_decay_bound` take `‖a n‖ ≤ D / R ^ n` as an explicit hypothesis. `phi4_window_flow_error_bound` / `_return_prob_error_bound` express window error linearly in `‖truncDefect (innerSelfAdjoint p) V hV‖`, while `phi4_window_cutoff_rate_of_hn_moment_bound` gives the closed-form `O((C+1)^{-k} t)` rate from a uniform Hermite weighted moment bound; that uniform moment bound remains an explicit hypothesis, and Rust §5.2 checks the empirical `C = 4..44` decay.)*

### 4.3 `V1`–`V4` Status ([`../../timepiece/PHI4_IMPROVEMENT_PLAN.md`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md))

Existence and uniqueness of `momContModel p` and $H = d\Gamma(h_{\mathrm{cont}})$ inside
[`book.tex`](../../timepiece/book.tex)'s formalism are **complete**. What remains analytically for
*a-priori* SIRK error bounds and full machine-checked live certificates is:

1. **`V1` DONE (2026-12-17):** [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean) now proves `phi4_shiftInvert_numBall` ($W((H - i\gamma)^{-1}) \subseteq \overline{B}(c, r)$ with $r \le \frac{1}{2\gamma}$, compressed by `numBallLE_compress`), `phi4_sirk_apriori_realShift_decay` (via `ChapterSirkEndToEnd.geomMarker_rate` at $\rho = (\gamma + \mathrm{contGap}(p))^{-1}$), and `phi4_sirk_apriori_complexShift_decay` with explicit $(D, R, h)$ and `‖a n‖ ≤ D / R ^ n` on a shift disc excluding $0$ (`phi4_flowSymbol`, `phi4_flowSymbol_taylor_bound`); builds, audited.
2. **`V2` DONE (2026-12-17):** [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean) proves the state-specific Duhamel tail `phi4_window_duhamel_vector_tail`, the conditional cutoff rate `phi4_window_cutoff_rate_of_moment_bound` (`O((C+4)^2 (C-2)^{-k} t)` from a uniform residual), the number-moment cutoff rates `phi4_window_cutoff_rate_of_hn_moment_integral` (time-dependent moment `M(s)` integrated over `[0,t]`) and its uniform-moment corollary `phi4_window_cutoff_rate_of_hn_moment_bound` (`O((C+1)^{-k} t)` with explicit constant `√(phi4LadderConst p (2k))` from `hn (2k + phi4LadderOrder p) w_C(s) ≤ M^2`), and the return-probability error `phi4_window_return_prob_error_of_hn_moment_integral` with its uniform-moment corollary `phi4_window_return_prob_error_of_hn_moment_bound`. [`ChapterScalarWindows.lean`](../../timepiece/BookProof/Phi4/ChapterScalarWindows.lean) defines the degree window `polyWindow`, proves `polyWindow_finiteDimensional`, `pgLp_mem_polyWindow`, `polyWindow_le_core`, `polyWindow_le_domain`, `polyWindow_mono`, the basis identification `polyWindow_eq_galerkinSpan`, the coefficient split `coef_sub_projOp_polyWindow`, the Chebyshev tail bound `norm_sq_sub_projOp_polyWindow_le`, the boundary-band degree-shift lemma `phi4_window_boundary_band_bound` via `totalDegree_innerHam_poly_le` (degree shift at most `+4`), and `phi4_window_polyWindow_truncDefect_eq_zero` (the discarded block `(1 - P_C) H P_C` vanishes on degrees `≤ C - 4`, so the defect is supported on the four boundary shells). [`ChapterScalarSirkIntegration.lean`](../../timepiece/BookProof/Phi4/ChapterScalarSirkIntegration.lean) also proves `phi4PolyHam_ladderOrd`, `hn_phi4PolyHam_le`, and `phi4_window_residual_le_of_hn_moment`, so the Markov/Chebyshev passage itself is now formalized. *Honest scope: the uniform Hermite weighted moment bound on the truncated trajectory remains an explicit hypothesis; it is not derived from conservation of an initial moment.*
3. **`V3a`/`V3b` DONE (2026-12-17):** [`ChapterScalarCrtCertificate.lean`](../../timepiece/BookProof/Phi4/ChapterScalarCrtCertificate.lean) proves `norm_apply_exp_sub_taylor_le` and `phi4_taylor_duhamel_return_bound` linking exact $V e^{sG} c$ to degree-$d$ Taylor polynomials plus $\frac{(\|G\|t)^{d+1}}{(d+1)!} e^{\|G\|t}\|V\|\|c\|$, closing the semantic link to `sm_defect::amplitude_interval_terms`. For `V3b`, Rust `DyadicRat::to_lean_rat` and the `export_live_certificate_cells` integration test (suite now 26 tests) write the `C = 2, m = 2` and `C = 8, m = 4`, `t = 0.05` certificates, and [`ChapterScalarLiveCert.lean`](../../timepiece/BookProof/Phi4/ChapterScalarLiveCert.lean) kernel-checks their exact dyadic constants, margin/CRT ranges, and live return-probability enclosures with a 14-prime CRT system; builds, audited.
4. **`V4` DONE (2026-12-17):** with the GC-rooted engine `CADABRA_CLI="$PWD/.nix-roots/cadabra/bin/cadabra2-cli"`, `bash scripts/verify_cdb_modules.sh --strict` completed with `PASS 28  FAIL 0  UNAVAILABLE 0  NOTE 4`; `phi4_momentum_nested.cdb` passed all `89` zero-intent checks. The strict replay exposed and fixed a Python variable-shadowing bug in that module (the convolution loop now uses `alpha_pair` / `beta_pair`, preserving the `alpha` symbol used by §8b; fixture outputs are byte-identical).

### 4.4 Low-λ Perturbation Theory & Inner-to-Outer Commutator Reproduction (`W4`–`W5`)

For weak quartic coupling $\lambda \ll 1$, split the inner continuous Hamiltonian inside $L^2(\mathbb{R}^3_k \times \mathbb{R}_\varphi)$ as $h_{\mathrm{cont}}(\lambda) = h_0 + \lambda V$ with
$$h_0 = \tfrac{1}{2} p_\varphi^2 + \tfrac{1}{2}|k|^2\varphi^2,\qquad V = \tfrac{1}{4}(\varphi^2 - v^2)^2.$$
Whereas operator products **do not** commute with the second-quantization lift ($d\Gamma(h_0)d\Gamma(V) \neq d\Gamma(h_0 V)$ on $n \ge 2$ outer excitations), the **Lie bracket does** on the finite-particle Fock core:
$$[d\Gamma(A),\, d\Gamma(B)] = d\Gamma([A, B]),\qquad e^{is\,d\Gamma(h_0)} d\Gamma(V) e^{-is\,d\Gamma(h_0)} = d\Gamma\bigl(e^{is h_0} V e^{-is h_0}\bigr).$$
Consequently, the entire outer Fock-space Dyson / Baker–Campbell–Hausdorff perturbation series reproduces the inner commutator algebra sector-by-sector. Verified in [`phi4_perturbation_sirk.rs`](../fock_sirk/examples/phi4_perturbation_sirk.rs) (`t = 0.05`, `v = 1.0`, `Sym²(V₄)` 120-state two-particle window):
- **Commutator isomorphism (`0..4.89e-14`) vs product mismatch (`10.36..77.43`):** across `1p |0,0,0,0⟩`, `1p |1,0,0,0⟩`, `2p |0000⟩²`, `2p sym|0000;2000⟩`, `2p |1000⟩²`, and `3p |0000⟩³`, $\|[d\Gamma(h_0), d\Gamma(V)]\Phi - d\Gamma([h_0, V])\Phi\| \le 4.894\times 10^{-14}$ and nested $\|[d\Gamma(h_0), [d\Gamma(h_0), d\Gamma(V)]]\Phi - d\Gamma([h_0, [h_0, V]])\Phi\| \le 7.027\times 10^{-12}$, whereas $\|d\Gamma(h_0)d\Gamma(V)\Phi - d\Gamma(h_0 V)\Phi\| \in [10.358,\, 77.430]$ for $n \ge 2$; on `Sym²(V₄)` at $s = 0.035$, $\|e^{is d\Gamma(h_0)}d\Gamma(V)e^{-is d\Gamma(h_0)} - d\Gamma(V_I(s))\|_F = 1.475\times 10^{-13}$.
- **Van Loan Dyson cross-check & free-$H_0$ 2-particle squeezing subtlety:** the $3n\times 3n$ block exponential gives $U^{(0)}, U^{(1)}, U^{(2)}$ agreeing with eigenbasis spectral integration to $\le 8.66\times 10^{-14}$ and exact inner vertices $\langle 4,0,0,0|V|0,0,0,0\rangle = \sqrt{6}/2$ and $\langle 5,0,0,0|V|1,0,0,0\rangle = \sqrt{30}/2$. On 2 outer particles, the bare vertex $\langle 4,4|d\Gamma(V)|0,0\rangle = 0$ vanishes ($\langle 0,4|d\Gamma(V)|0,0\rangle = \sqrt{3}$), yet finite-time $U_2^{(1)}(|0,0\rangle\to|4,4\rangle) = 2 A_{1,0\to 4}^{(0)} A_{1,0\to 4}^{(1)} \neq 0$ (`8.58e-18` identity error) because free $h_0$ squeezing populates $|4\rangle$ on one leg while the single $V$-vertex acts on the other.
- **2026-12-25 cross-repo status & analytic follow-up (`X1`–`X5`, [`PHI4_IMPROVEMENT_PLAN.md`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md) §6):** `W3` is now **unconditionally closed** for both exported return-channel seeds (`live_c2m2_return_certificate_seed`, `live_c8m4_return_certificate_seed` in `ChapterScalarLiveCharge.lean`, zero remaining hypotheses); `W4` (unbounded core `[dΓ(A), dΓ(B)] = dΓ([A, B])`, interaction-picture lift, and bounded general-$K$ Dyson remainder) and `W5` (`phi4_momentum_nested.cdb` §8c, `89` checks; strict replay across all `.cdb` modules `PASS 40, FAIL 0` on `2026-12-25`) are DONE; and `IA1`–`IA5` (`phi4_inin_frg.cdb`, `66` zero-checks + `13` negative controls) + `IF1`–`IF5` + `IN1`–`IN5` (with `IN3` local-source vertex trace still `#[ignore]`) are landed. Next analytic/symbolic deliverables:
  - **`X1` (unitary shift-invert symbol fix):** symbolically verify the corrected **unitary** symbol `exp(tγ + i t / z)` at `z(E) = (iγ - E)⁻¹` (catching `phi4_flowSymbol`'s damped-Euclidean `exp(-t(E+γ) + itγ)` sign bug), lower-half-plane `Im z < 0` Cauchy majorants, and Chebyshev tail `‖H^k x‖² / M^{2k}`.
  - **`X2` (`C`-uniform moment bound):** derive a commutator/Grönwall energy-norm bound giving a `C`-uniform Hermite moment bound on `w_C(s)` (replacing `phi4_window_return_prob_error_unconditional`'s growing `(C+1)^(phi4LadderOrder p / 2)` factor).
  - **`X3a` / `X4` (Cadabra2 `§8d`):** encode two-seed bilinear transition-amplitude Duhamel identities (for `0->4`, `1->5`, `|0,0⟩->sym|0,4⟩`, `|0,0⟩->|4,4⟩`), a 3-particle outer Dyson transition check, and unbounded `h_0 + λ V` core Dyson remainder estimates.
  - **`X5` (`IN3` & rest-frame `WR1`–`WR2`/`WR7`):** derive an exact discrete-time Trotter-action / Chebyshev-in-time Keldysh counterterm matching the discrete Legendre transform for `IN3`, and connect the center-of-mass framework to [`cftproof.md`](../../timepiece/cftproof.md) `WR1`–`WR2`/`WR7` rest-frame `OS2` Reflection Positivity + $\phi^4$ complex-$\vec{k}$ Kato–Rellich exponential spatial clustering.

[`Replay and checks`](VERIFY_PHI4_MOMENTUM.md) · [`Master work order`](../../timepiece/PHI4_IMPROVEMENT_PLAN.md) · [`Numerical plan`](PHI4_NUMERICAL_PLAN.md)

### 4.5 Real-Time Center-of-Mass In-In FRG: Exact One-Loop Perturbation Theory & Renormalization

To cross-check non-perturbative Shift-Invert SIRK against mainstream 3+1D perturbative $\lambda\varphi^4$ inside [`PHI4_ININ_FRG_PLAN.md`](../../timepiece/PHI4_ININ_FRG_PLAN.md) (`IA3`), derive one-loop perturbation theory directly from the real-time **center-of-mass** in-in Wetterich equation ($\vec{P}_{\mathrm{tot}} = \vec{0}$, little group $SO(3)$ + real time $t$; **never** Euclidean spacetime $\tau = i t$):

- **Coupling dictionary & Keldysh convention (`c, q` basis):**
  Converting between textbook $V(\varphi) = \frac{m_0^2}{2}\varphi^2 + \frac{\lambda_{\mathrm{std}}}{4!}\varphi^4$ and `ScalarMomCont`'s $\frac{\lambda}{4}(\varphi^2 - v^2)^2$ fixes **$\lambda_{\mathrm{std}} = 6\lambda$** (with $m_0^2 = -\lambda v^2$ in the broken phase or $m_0^2 > 0$ symmetric). Under Keldysh rotation $\varphi_c = \frac{1}{2}(\varphi_+ + \varphi_-)$, $\varphi_q = \varphi_+ - \varphi_-$ (so $J_+\varphi_+ - J_-\varphi_- = J_q\varphi_c + J_c\varphi_q$), the bare real-time interaction on $[0,T]_+ \cup [T,0]_-$ is exact:
  $$S_{\mathrm{int}}[\varphi_c, \varphi_q] = -\frac{\lambda_{\mathrm{std}}}{24}\int dt\,d^3x\,\big(\varphi_+^4 - \varphi_-^4\big) = -\frac{\lambda_{\mathrm{std}}}{6}\int dt\,d^3x\,\left(\varphi_c^3\varphi_q + \frac{1}{4}\varphi_c\varphi_q^3\right).$$
  The exact real-time center-of-mass Wetterich flow for the nested-Fock 1-particle-irreducible effective action $\Gamma_\kappa[\varphi_c, \varphi_q]$ with Hermitian center-of-mass IR regulator $\Delta h_\kappa = \frac{1}{2}R_\kappa(|\vec{q}|)\varphi^2$ (causal `2×2` matrix $\mathcal{R}_\kappa = \mathrm{offdiag}(R_\kappa^A, R_\kappa^R)$ with $R_\kappa^{cc} \equiv 0$, $R_\kappa^K = 0$) is:
  $$\partial_\kappa \Gamma_\kappa[\varphi_c, \varphi_q] = \frac{i}{2}\,\operatorname{Tr}_{\mathcal{C},\,\vec{q}}\!\left[\partial_\kappa \mathcal{R}_\kappa \cdot \big(\Gamma_\kappa^{(2)}[\varphi_c, \varphi_q] + \mathcal{R}_\kappa\big)^{-1}\right].$$

- **One-loop truncation & exact real-time Schwinger–Keldysh propagators:**
  Substituting the classical Hessian $\Gamma_\kappa^{(2)} \to S_{\mathrm{cl}}^{(2)}$ makes the RHS a total $\kappa$-derivative $\partial_\kappa \Gamma_\kappa^{(1)} = \frac{i}{2}\partial_\kappa \operatorname{Tr}\ln(S_{\mathrm{cl}}^{(2)} + \mathcal{R}_\kappa)$. Integrating from UV scale $\Lambda$ to $\kappa = 0$ ($\mathcal{R}_0 = 0$) recovers the exact 1-loop effective action $\Gamma_0^{(1)} - \Gamma_\Lambda = \frac{i}{2}\operatorname{Tr}\ln S_{\mathrm{cl}}^{(2)} - \frac{i}{2}\operatorname{Tr}\ln(S_{\mathrm{cl}}^{(2)} + \mathcal{R}_\Lambda)$. With center-of-mass dispersion $\omega_\kappa(\vec{q}) = \sqrt{|\vec{q}|^2 + m^2 + R_\kappa(|\vec{q}|)}$ and initial-state mode occupation $n_{\mathrm{in}}(\vec{q}) \ge 0$, the exact real-time `(c, q)` propagator components are:
  $$G_{0,\kappa}^{R/A}(q_0, \vec{q}) = \frac{1}{(q_0 \pm i 0^+)^2 - \omega_\kappa(\vec{q})^2}, \qquad G_{0,\kappa}^{cc}(q_0, \vec{q}) = \frac{1}{2}G_{0,\kappa}^K(q_0, \vec{q}) = -i\pi\big(1 + 2 n_{\mathrm{in}}(\vec{q})\big)\delta\!\big(q_0^2 - \omega_\kappa(\vec{q})^2\big), \qquad G_{0,\kappa}^{qq} \equiv 0,$$
  satisfying $i\,G_{0,\kappa}^{cc}(t=0, \vec{q}) = \langle\varphi^2\rangle_\kappa = \frac{1 + 2 n_{\mathrm{in}}(\vec{q})}{2\omega_\kappa(\vec{q})}$.

- **Term-by-term identity with mainstream 3+1D one-loop $\lambda\varphi^4$ perturbation theory (verified in SymPy):**
  1. **One-loop self-energy (tadpole) & $\eta^{(1)} = 0$:** Differentiating the Wetterich equation once with respect to $\varphi_q$ at $\varphi_q = 0$ eliminates the quantum vertex $\Gamma_{\mathrm{bare}}^{qqq} = -\frac{\lambda_{\mathrm{std}}}{4}\varphi_c$ via $G_\kappa^{qq} \equiv 0$, isolating $\Gamma_{\mathrm{bare}}^{qcc} = -\lambda_{\mathrm{std}}\varphi_c$:
     $$\partial_\kappa \!\left.\frac{\delta \Gamma_\kappa^{(1)}}{\delta \varphi_q(t)}\right|_{\varphi_q=0} = -\frac{i}{2}\,\operatorname{Tr}\!\Big[\big(G_{0,\kappa}^A \partial_\kappa R_\kappa^A G_{0,\kappa}^{cc} + G_{0,\kappa}^{cc} \partial_\kappa R_\kappa^R G_{0,\kappa}^R\big)\big(-\lambda_{\mathrm{std}}\varphi_c\big)\Big] \implies \Sigma^{R,(1)} = \delta m^2 = \frac{\lambda_{\mathrm{std}}}{2}\int \frac{d^3 q}{(2\pi)^3}\!\left[\frac{1 + 2 n_{\mathrm{in}}(\vec{q})}{2\omega(\vec{q})} - \frac{1 + 2 n_{\mathrm{in}}(\vec{q})}{2\omega_\Lambda(\vec{q})}\right].$$
     At $n_{\mathrm{in}} = 0$, the $\kappa = 0$ integral equals the mainstream Feynman tadpole $\frac{\lambda_{\mathrm{std}}}{2}\int \frac{d^4q}{(2\pi)^4}\frac{i}{q^2 - m^2 + i0^+}$ identically and has no $p$-dependence, so the 1-loop anomalous dimension vanishes ($\eta^{(1)} = 0$, $Z_\varphi^{(1)} = 1$).
  2. **One-loop 4-point vertex ($s,t,u$ retarded bubbles) & Cutkosky optical theorem:** Taking three additional $\varphi_c$ derivatives (using $\partial_{\varphi_c}^2 S_{\mathrm{int}}^{(2)}|_{\varphi_c=\varphi_q=0} = -\lambda_{\mathrm{std}}\,\mathrm{offdiag}(1,1)$ or $M^2(\varphi_c) = m^2 + \frac{\lambda_{\mathrm{std}}}{2}\varphi_c^2$) gives the exact $s,t,u$-channel retarded bubble sum directly in real time:
     $$\Gamma_{1\text{-loop}}^{(4),R}(s, t, u) = -\lambda_{\mathrm{std}} + \frac{\lambda_{\mathrm{std}}^2}{2}\Big[B^R(s) + B^R(t) + B^R(u)\Big]\Big|_\Lambda^0, \qquad B^R(P_0, \vec{0}) = \int \frac{d^3 q}{(2\pi)^3}\,\frac{1 + 2 n_{\mathrm{in}}(\vec{q})}{\omega(\vec{q})\,\big((P_0 + i 0^+)^2 - 4\omega(\vec{q})^2\big)}.$$
     At $P_0 = 0, n_{\mathrm{in}} = 0$, $B^R(0,\vec{0}) = -\int\frac{d^3q}{(2\pi)^3}\frac{1}{4\omega(\vec{q})^3}$ yields $\delta\Gamma^{(4)}(0) = -\frac{3\lambda_{\mathrm{std}}^2}{8}\int\frac{d^3q}{(2\pi)^3}\omega(\vec{q})^{-3}$. Above the 2-particle threshold $P_0 > 2m$ ($n_{\mathrm{in}} = 0$), taking the retarded imaginary part recovers $\operatorname{Im} B^R(P_0, \vec{0}) = -\frac{1}{16\pi}\sqrt{1 - \frac{4m^2}{P_0^2}}\,\theta(P_0 - 2m)$, reproducing the mainstream Cutkosky optical theorem $\operatorname{Im}\mathcal{M}(s) = \frac{\lambda_{\mathrm{std}}^2}{32\pi}\sqrt{1 - 4m^2/s}$ without Euclidean continuation.
  3. **Universal, scheme-independent 1-loop $\beta$-function:** For **any** $SO(3)$-invariant 3-momentum regulator $R_\kappa(|\vec{q}|) = \kappa^2 r(|\vec{q}|/\kappa)$ ($r(0) > 0$, $u = |\vec{q}|/\kappa$), the massless 1-loop vacuum coupling flow is an exact total derivative:
     $$\kappa\,\partial_\kappa \lambda_{\mathrm{std}}\big|_{m=0} = \frac{3\lambda_{\mathrm{std}}^2}{16\pi^2}\int_0^\infty \frac{d}{du}\!\left[\frac{u^3}{\big(u^2 + r(u)\big)^{3/2}}\right] du = +\frac{3\lambda_{\mathrm{std}}^2}{16\pi^2} \qquad \left(\beta(\lambda) = \frac{9\lambda^2}{8\pi^2}\ \text{for}\ \lambda_{\mathrm{std}} = 6\lambda\right),$$
     reproduced identically by all three center-of-mass regulators in [`PHI4_ININ_FRG_PLAN.md`](../../timepiece/PHI4_ININ_FRG_PLAN.md):
     - *3D Litim* $R_\kappa^{\mathrm{Litim}} = (\kappa^2 - |\vec{q}|^2)\theta(\kappa^2 - |\vec{q}|^2)$: $\kappa\partial_\kappa m_\kappa^2 = -\frac{\lambda_{\mathrm{std}}\kappa^5}{24\pi^2(\kappa^2+m^2)^{3/2}}$, $\kappa\partial_\kappa\lambda_{\mathrm{std}} = \frac{3\lambda_{\mathrm{std}}^2\kappa^5}{16\pi^2(\kappa^2+m^2)^{5/2}}$;
     - *Callan–Symanzik* $R_\kappa^{\mathrm{CS}} = \kappa^2$: $\kappa\partial_\kappa\lambda_{\mathrm{std}} = \frac{3\lambda_{\mathrm{std}}^2\kappa^2}{16\pi^2(\kappa^2+m^2)}$;
     - *Smooth Mehler Gaussian* $R_\kappa^{\mathrm{G}} = \kappa^2 e^{-|\vec{q}|^2/\kappa^2}$: exact antiderivative $-\frac{3\lambda_{\mathrm{std}}^2}{16\pi^2}\frac{u^3}{(u^2+e^{-u^2})^{3/2}}$, giving $+\frac{3\lambda_{\mathrm{std}}^2}{16\pi^2}$.

- **How renormalization is included in the in-in FRG + nested-Fock formalism (`book.tex` lines 2063–2078, 4003–4008, 7491–7520):**
  1. *Non-perturbative finiteness vs uniform-trace UV divergences & center-of-mass $\vec{P}_{\mathrm{tot}} = \vec{0}$ ensembles:* For any normalizable cyclic Mehler initial state $\Psi_{\mathrm{in}} \in L^2(\mathbb{R}^3_k \times \mathbb{R}_\varphi)$, the Gaussian weight $e^{-|\vec{k}|^2/(2 w_k^2)}$ damps large $|\vec{k}|$ and $H = d\Gamma(h_{\mathrm{cont}})$ is essentially self-adjoint without UV counterterms (`PHI4_IMPROVEMENT_PLAN.md` §A). Furthermore, [`ChapterScalarMomentumConstraint.lean`](../../timepiece/BookProof/Phi4/ChapterScalarMomentumConstraint.lean) (audited in [`Work/ScalarMomentumConstraintAudit.lean`](../../timepiece/Work/ScalarMomentumConstraintAudit.lean)) proves unitary spatial translation commutation (`momContTranslationU`, `outerTranslationU`, `momContTranslationU_comm_innerPvm`, `outerTranslationU_comm_outerPvm`), Dirac's $L^2$ obstructions (`no_translation_invariant_nonzero_vector`, `pure_projector_not_translation_invariant`, `const_k_not_square_integrable`), and exact return-amplitude/expectation invariance for finite-weight position-diagonal / translation-averaged ensembles (`DensityMix`, `translationMix`, `outerTranslationMix`, `heisenberg_preserves_translation_invariant`), explicitly keeping literal continuous-$L^2$ $\int \lvert x\rangle\langle x\rvert p(x)\,dx$ non-trace-class. Perturbative UV divergences ($\Lambda^2$ tadpole, $\ln\Lambda$ bubble) enter only when evaluating the translation-invariant uniform trace $\int\frac{d^3q}{(2\pi)^3}$ (the $w_k \to \infty$ limit of the effective-action trace) around the perturbative Fock ground state.
  2. *UV-finite Wetterich flow + RG boundary renormalization (`book.tex` background parameter symmetry):* Because $\partial_\kappa R_\kappa(|\vec{q}|)$ suppresses $|\vec{q}| \gg \kappa$, every scale step $\partial_\kappa \Gamma_\kappa$ is strictly UV- and IR-finite at $\kappa > 0$. Fixing physical renormalized parameters $(m_R^2(\mu), \lambda_R(\mu))$ at scale $\mu$ determines the UV initial condition $\Gamma_\Lambda$ via $m_\Lambda^2 = m_R^2(\mu) - \int_\mu^\Lambda \frac{d\kappa}{\kappa}(\kappa\partial_\kappa m_\kappa^2)$ and $\lambda_\Lambda = \lambda_R(\mu) - \int_\mu^\Lambda \frac{d\kappa}{\kappa}(\kappa\partial_\kappa \lambda_\kappa)$, generating the exact counterterms $\delta m^2, \delta\lambda_{\mathrm{std}}$ and the $\Lambda$-independent renormalized 4-point vertex $\Gamma_{\mathrm{ren}}^{(4),R}(s,t,u;\mu) = -\lambda_R(\mu) + \frac{\lambda_R(\mu)^2}{2}\sum_{x\in\{s,t,u\}}(B^R(x) - B^R(x_0))$ — matching [`book.tex`](../../timepiece/book.tex) lines 7512–7518 (RG as a background symmetry of parameters leaving renormalized observables invariant).
  3. *Vacuum/medium UV separation:* In $1 + 2 n_{\mathrm{in}}(\vec{q})$, every UV divergence resides solely in the vacuum ($n_{\mathrm{in}} = 0$) piece and is absorbed by state-independent vacuum counterterms, whereas the medium integral $2 n_{\mathrm{in}}(\vec{q})$ from any normalizable Mehler cyclic state $\Psi_{\mathrm{in}}$ is **strictly UV-finite with zero state-dependent counterterms**.
  4. *Exact nested-Fock $n$-particle covariance:* Under Quadratic Ordering $H_\kappa = d\Gamma(h_\kappa)$, $\Gamma_\kappa^{(n)}[\varphi_c, \varphi_q] = n\,\Gamma_\kappa^{(1)}[\varphi_c/n, \varphi_q/n]$ carries the exact renormalized flow identically to every $n$-particle Fock sector.

- **Cadabra2/SymPy deliverables (`IA3a`–`IA3d` in `docs/phi4_inin_frg.cdb`):** encode `(0 = ok): 0` checks for (`IA3a`) 1-loop tadpole $\delta m^2$ and $\eta^{(1)} = 0$ with mutation control dropping `1/2`; (`IA3b`) zero-momentum bubble $-\frac{3\lambda_{\mathrm{std}}^2}{8\omega^3}$ and real-time Cutkosky $\operatorname{Im}B^R$; (`IA3c`) exact scheme-independent antiderivative identity yielding $\beta(\lambda_{\mathrm{std}}) = \frac{3\lambda_{\mathrm{std}}^2}{16\pi^2}$ for 3D Litim, CS, and Mehler Gaussian regulators; and (`IA3d`) $\Lambda$-cancellation of $\Gamma_{\mathrm{ren}}^{(4),R}$ + UV-finiteness of Gaussian-damped $n_{\mathrm{in}}(\vec{q})$.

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
