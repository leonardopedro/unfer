# A Pedagogical Guide to the Numerical Physics Validation Suites

> **What this document is.** Every validation suite in `fock_sirk/tests/` checks
> this project's numerical machinery against numbers the physics community has
> already measured or derived exactly. This guide explains, for every named
> test, **what quantity is being calculated** (the exact formula), **how it is
> computed** (which numerical route — SIRK Ritz values, matrix-element
> assembly, RK4 integration, Simpson quadrature, or a direct closed-form
> evaluation of published constants), **what setup** (modes, couplings,
> cutoffs) the computation runs with, and **what agreement is demanded** (the
> tolerance, and the class of comparison it encodes). It closes with the
> algorithmic core — the Hashimoto inverse-free rational-Krylov solver (SIRK)
> — its spectral-edge behaviour, and a study of its certified error bands.
>
> Math is written in GitHub-flavoured Markdown LaTeX: inline `$...$`, display
> `$$...$$`. Audience: a physics student who wants to know exactly what is
> being computed, or a developer who needs to know why an assertion carries a
> given tolerance.
>
> Two sections carry the programme's honesty sheet: §4.5 decomposes the claim
> "the 3D gauge-fixed Hamiltonians of NS / QG(R²) / QYM / QED are tested
> through SIRK/Hashimoto without further assumptions" into verifiable steps
> (and positions the unit-norm frame as an exact reparametrization, not a
> model change), and §5.25 gives the per-system match / fail / non-claim map:
> where the predictions agree with experiment or other approximations, where
> they fail and why, and which statements are explicitly not claimed.

> **Convention: what "the final Hamiltonian" means here (NS / QG(R²) / QYM /
> QED).**  For all four sectors the object of record is the **outer
> enclosure** of an inner one-particle Hamiltonian on the nested Fock space,
> $`H = \sum_{ij} h_{ij}\, C^\dagger(e_i)\, A(e_j) = d\Gamma(h)`, with
> **creation on the left and annihilation on the right**.  The inner operator
> enters verbatim, with all interactions. A specified shift obeys
> `dΓ(h+cI)=dΓ(h)+c N_out`: it changes the occupied outer sectors, so a
> positive shifted floor does not prove a gap for the unshifted record.
> The outer Hamiltonian is quadratic in the outer ladders
> for *any* $`h`, so a cubic/quartic nonlinearity or a full exponential wall
> lives entirely in the one-particle matrix elements and adds **no** outer
> vertex.  The nested space has two levels — the outer Fock space (ladders
> $`C^\dagger/A`) and the inner one-particle Hilbert space on which $`h`
> acts.
>
> **Vacuum and gap.** The enclosure gives `HΩ=0` for any inner `h`.
> It is a ground state when `h≥0`; uniqueness with a gap above that vacuum
> follows from an absolute `h≥mI`, `m>0`, on the entire inner space. Inner
> differences `E1-E0` and sector diagnostics are not that bound. If `h` has
> zero modes, their outer occupations also belong to the ground space.
> Products must be formed inside `h` first: `dΓ(B²)` generally differs from
> `dΓ(B)²`, which includes cross-particle terms.
>
> **QYM/QED/QG.** QYM retains the complete magnetic square, including cubic
> cross and quartic nonabelian terms. Unregulated QED retains its massless
> infrared no-gap boundary. QG means the full R² vielbein/TEGR operator with
> `V(φ)=M⁴/(16α)(1-exp(-sqrt(2/3)φ/M))²` and scalaron–vielbein interactions,
> without a Taylor expansion. A coupled base-gravity builder and an exact-wall
> scalaron fiber are separately labeled diagnostics until their full joint
> assembly and canonical/field-space transfer are established. In particular,
> neither `qg3d_full_hamiltonian` nor the fiber builder
> `qg_starobinsky_vielbein_hamiltonian_full` alone identifies that full record.
>
> **NS.**  The one-particle operator enclosed is the **positive**
> sum-of-squares generator $`H_{\rm sp} = H_{\rm visc} + H_{\rm advect}`
> on the Fourier-eliminated six-coordinate parcel
> (`ChapterNsOneBodyDGamma`; `nsSpDGamma_esa_farisLavine`).  The *mainstream*
> Navier–Stokes Hamiltonian — the Koopman–von Neumann (Liouville) generator
> $`\tfrac12\sum_m(\pi_m F_m + F_m\pi_m)` of $`\dot u = -\nu A u + B(u,u)` — is
> symmetric but **not bounded below** (`ChapterNsKoopman`,
> `nsKoopmanOp_not_bounded_below`), so it is *not* the operator that gets
> enclosed; its own leg carries the Leray-energy comparison
> $`N_E = 1 + \lVert u\rVert^2` instead (`commForm_kvn_energy_bound`).  The
> operator $`\tfrac12\pi^2 + \tfrac12(\mathrm{mulOp})^2` that some rows below
> call the "NS Hamiltonian" is in fact the *auxiliary* comparison
> (sum-of-squares) operator, not the generator of the equation.
>
> **Derivative variables (NS/QG only): eliminated by momentum-space
> convolution, not fixed by BRST.**  In the formal theory the variables representing the
> spatial derivatives of the fields are removed by a spatial Fourier
> substitution *inside* the squares of the Hamiltonian, so that in momentum
> space a product of fields with a spatial derivative becomes a
> **convolution** (`ChapterNsAdvectionConvolution`:
> `fourier_advection_convolution`, `fourier_advection_sum`;
> $`\mathcal F[u_j\,\partial_m u_i](Q) = \int 2\pi i\,\langle q,m\rangle\,
> \hat u_i(q)\,\hat u_j(Q-q)\,dq`).  The derivative-mode elimination is also
> what removes the twenty-seven vielbein derivative modes in QG
> (`ChapterQgFourierElimination`, `ChapterQgFullEliminated`).  The BRST
> charges and the `brst_charge` projection discussed below are therefore
> **optional numerical consistency checks** on the twin's operators — they
> verify the projection-invariance of a sector that the formal route simply
> eliminates — and are *not* the definition of the theory.

---

## Reading the new Lean certificates (source audit, 2026-11-15)

The new proof inventory is in `timepiece/BookProof/HAMILTONIAN_SCOPE.md` and
the 2026-11-15 entry of `timepiece/CONSOLIDATED_PLAN.md`. This editorial update
runs no tests or Lean build. Existing numbers below retain their finite-model
and historical test scope.

`ChapterResolventTransfer` reflects a justified inner resolvent to
$A'=\gamma^{-1}I-(h+\gamma)^{-1}$, with edge
$\lambda(e)=e/[\gamma(e+\gamma)]$. Temple's band
$[\theta-\varepsilon^2/(b-\theta),\theta]$ needs spectral separation and
$\theta<b$. Setting $b$ to the bottom edge is impossible for a unit trial
vector by Rayleigh–Ritz. The newer route uses a higher, second-edge level and
a form bound on the compression to the complementary subspace. A small
in-window residual supplies neither that separation nor a full-space tail bound.

With $\theta_m\le b-\delta$, $\delta>0$, and a proved full-space residual bound
$\varepsilon_m\le Cr^m$, $0<r<1$, the new theorem certifies width at most
$\eta>0$ from the sufficient natural order
$\lceil\log(\sqrt{\delta\eta}/C)/\log r\rceil$. The worked two-dimensional
example has sharp separation $1/6$ and exact order `1` at
`C=2/25`, `r=1/2`, `δ=1/10`, `η=1/50`. Its sequence becomes an exact
bottom eigenvector from order one; it is not measured QYM convergence.
Unified certificate rows carry scale `1` for an inner solve difference and
`γ²` for the reflected one-sided transfer. A two-sided energy difference
requires the extra energy upper bounds in `gap_interval_of_reflected_bands`.

For QYM the degree-compatible Gram–Schmidt/Hermite basis bridge is now proved.
The weighted row/column gates hold; the commutator gate still needs an actual
QYM coefficient analysis. The exact quartic entry and its gate obstruction
are model results until that identification and non-cancellation are proved.
Neither a gate obstruction nor an inner difference replaces the absolute
whole-inner-space lower bound needed for the outer-vacuum gap.

For NS/QG, a same-momentum derivative symbol does not account for a full
spatial product: retain every convolution leg and cross-mode term inside $h$.
The new NS box-grid proof identifies aliasing component by component on the
dual lattice. Its reconstruction assumes commensurate distinguishable labels
and constant residual data. Finite circular DFT and cutoff Galerkin sums need
separate normalization and aliasing conventions. These are not continuum
limits or new ESA proofs. QG keeps the full R² vielbein wall and interactions;
base-gravity and scalaron-only builders remain comparisons until jointly
identified with that operator on a common core.

The SM ghost-remainder and positive banded-covariance proofs are also separate
from numerical acceptance of a complete physical theory. A quartet still
needs a compatible metric positive on physical representatives. A positive
covariance kernel still needs a consistent law, reflection positivity and a
physical transfer-generator identification. No new empirical prediction or
physical mass-gap theorem is asserted by those source additions.

---

## 1. Why validate against published physics?

A quantum-field-theory numerics stack can be internally consistent and still
wrong (wrong sign conventions, wrong factors of $2\pi$, wrong units). The only
cure is to reproduce numbers that were obtained by *independent* methods:

1. **Exact theory** — closed-form results every textbook derives (the harmonic
   oscillator ladder, Kepler's third law). Agreement must be at machine or
   solver precision.
2. **Published constants** — CODATA/PDG/Planck-collaboration values. These
   anchor the constants plumbing (units, charge cancellation, mass
   differences).
3. **Experimental bands** — measurements with known spread (turbulence
   constants, neutrino survival dips). Agreement inside the published band.
4. **Solver cross-checks** — two *different* numerical routes to the same
   answer (RK4 integration vs closed form; series vs integration; CAS compile
   vs hand builder).

Every test in this repository declares which class it belongs to, and the
tolerance follows from the class — not from "whatever makes it pass".

---

## 2. Running the suites

```bash
# Fast anchors (seconds):
cargo test --release -p fock_sirk --test qed_validation \
    --test qcd_validation --test qg_validation \
    --test sr_nuclear_validation --test astro_plasma_validation \
    --test em_optics_validation --test statmech_validation \
    --test classical_dynamics_validation --test weak_neutrino_validation \
    --test coupled_oscillator_sirk --test ritz_edge_study \
    --test qym_mass_gap --test qed_extended_validation \
    --test qg_cosmology_validation --test ns_boundary_layer_validation \
    --test qed_further_validation --test qg_general_relativity_validation \
    --test qym_lattice_validation --test ng_newtonian_validation \
    --test ns_further_validation --test qed_kerr_photon_blockade \
    --test qed_hong_ou_mandel --test qed_blockade_statistics \
    --test qg_tegr_helicity --test qed_abelian_reduction \
    --test outer_vacuum_ground_validation --test sm_validation

# Heavy compiler-route compiles (minutes unoptimized, seconds in release):
scripts/run_heavy_tests.sh          # runs the #[ignore]d suites in --release
```

The heavy script uses `--release` deliberately: the symbolic CAS/LaTeX
expansion is $\sim 10^4\times$ slower unoptimized ($\sim 870\,\mathrm{s}
\rightarrow \sim 0.1\,\mathrm{s}$ per compile).

---

## 3. The engine being tested: inverse-free rational Krylov (SIRK)

### 3.1 What problem it solves

Given a Hamiltonian $H$ (here always a finite operator expression on a nested
Fock space) we need eigenvalues (spectra, ground states) and unitary dynamics
$\exp(-iHt)|\psi_0\rangle$. Dense diagonalization is impossible because the
Fock space is large; classical Krylov methods build a small subspace from
powers $v, Hv, H^2v, \dots$ but rational Krylov converges far faster per
dimension by admitting *shifted-and-inverted* information
$(H - z_k)^{-1}v$.

Inverting $(H - zI)$ is exactly what we refuse to do — the forward state
sequences explode combinatorially and the whole point of the architecture is
to stay in the sparse forward picture. **Hashimoto's inverse-free trick**
replaces each resolvent application with a *forward product*:

$$w_0 = |\psi_0\rangle, \qquad w_k = (H - z_k I)\, w_{k-1} \quad (k = 1 \dots m) \quad \text{(no inversion!)}$$

The span of $\{w_0, \dots, w_m\}$ is a *polynomial* Krylov subspace that
carries the same spectral information rational Krylov would extract, at the
price of needing a few more dimensions.

### 3.2 The projection identity

Because $H w_k = w_{k+1} + z_k w_k$, the projected Hamiltonian needs **no new
matrix elements** — it is assembled from the Gram matrix alone:

$$H_{jk} = \langle w_j | H | w_k \rangle = G_{j,k+1} + z_k G_{j,k}$$

This one line (`forward_sirk.rs`, step 4) is the heart of the method: spectral
information flows out of inner products the code already computes.

### 3.3 Gram whitening

The vectors $w_k$ are wildly non-orthogonal (norms grow like
$\|H\|^k$), so the generalized eigenproblem $H_{raw}\, c = \lambda G\, c$ is
solved by *rank-revealing whitening*: Hermitian eigendecomposition of $G$,
truncation of near-null directions ($\mathrm{rel\_tol} = 10^{-12}$), and
mapping into the orthonormal frame where an ordinary Hermitian eigensolver
runs. This replaced an earlier bare Cholesky that panicked on degenerate
sequences.

### 3.4 Restarted evolution and BRST projection

Long-time dynamics never runs one deep window (see §8: deep windows hit a
conditioning wall). Instead `evolve_restarted` advances through many short
optimal windows, reconstructing the state between them. Gauge-constrained
models carry a BRST charge $\Omega$; the flow periodically re-projects onto
the physical subspace $\ker\Omega$ by matrix-free conjugate gradient.

### 3.5 Frames, guards, and model fidelity

The implementation must BE the theoretical model. Two principles are now
enforced in code and pinned by test:

**Canonical default.** `SirkOpts::unit_norm_steps` defaults to `false`: the
stored sequence is the raw Hashimoto product $w_k = (H - z_k I)w_{k-1}$
exactly as theory defines it. No loops exist inside the spectral algorithm
(the forward pass is single-shot) and no renormalization occurs by default.

**Opt-in exact frame.** For deep spectral windows, `unit_norm_steps: true`
stores each vector rescaled to unit norm. This is a numerically EXACT basis
reparametrization of the same Krylov span (Rayleigh–Ritz invariant; the
projection identity becomes $H u_k = \tau_{k+1}u_{k+1} + z_k u_k$ with the
step norms $\tau$ folded back into $H_{raw}$). It exists because raw Gram
matrices grow like the Krylov depth cubed in norm and defeat whitening:
measured ground-error profiles for the displaced oscillator
(`ritz_edge_study` p2/p2b):

| $m$ | canonical err | unit-norm err |
|---|---------------|---------------|
| 4 | 6.2e-6 | 6.2e-6 (subspace-limited both) |
| 6 | 1.5e-9 | 1.5e-9 |
| 8 | 1.7e-6 | 2.0e-9 |
| 10 | 1.7e-3 | 1.6e-9 |
| 12 | 2.5e-1 | 2.6e-8 |
| 14 | 3.5 (diverged) | 2.2e-8 |

**No guard is on by default.** After the model-fidelity directive, ALL FOUR
deviations from the idealized sequence are opt-in: BRST projection
(`brst_charge: None`), adaptive truncation (`adaptive: false` errors instead),
the unit-norm frame (`unit_norm_steps: false`), and component pruning
(`prune_eps: 0.0`). Each remains available where its justification study
applies, and each is licensed quantitatively by
`fock_sirk/tests/guard_justification_study.rs`:

| Guard | Deviation | Justification (pinned by test) |
|---|---|---|
| `prune_eps` | drops tiny components every step | NOW DISABLED BY DEFAULT (`prune_eps: 0.0`) per model fidelity — memory-bounded runs OPT IN explicitly; Study A shows the opted-in value is invariant across eps = 1e-8..1e-14 (below solver noise floor) |
| mid-sequence BRST projection | replaces $w \leftarrow P(H-z)w$ | THEOREM: $[H,\Omega]=0$ makes $\ker\Omega$ invariant, so $P$ is the identity on exact physical sequences; verified inert on physical data (identical spectra, $\le 10^{-8}$ Ω-content). On contaminated data it enforces $\ker\Omega$ down to its documented contract or fails LOUDLY (`BrstNotConverged`) — silent pass-through is not an outcome (Study B) |
| adaptive truncation | hard component ceiling | already opt-in (`adaptive:false` default errors instead); at the suites' 50k budgets it NEVER engages — adaptive-on/off agree exactly and states sit ~500x below budget (Study C) |

**Theory-native dynamics.** The model needs ONE finite time $T$ and a deep
enough dimension $m$ — no time slicing. Restarts (`evolve_restarted`) remain
as an engineering alternative, but with the flat profile above a single $m=8$
window now reproduces the NS Newtonian decay rate to <2% directly
(`ns_sirk_laminar_decay_rate`, part d).

**Resolvedness is solver-enforced.** `ForwardSirkResult::ritz_residuals()`
computes TRUE relative residuals $\|H\psi - \theta\psi\|/\|H\psi\|$ for every
pair from the stored Gram matrix alone ($O(m^2)$, cancellation-free: the
residual vector $e$ has exactly one out-of-basis component,
$e_m = \tau_m c_{m-1}$). `resolved_ritz_values(tol)` returns the converged
set, replacing hand-maintained energy cutoffs. The measured residual ladder at
$m=8$ separates rungs cleanly: E0:1.5e-5, E1:2.6e-5, E2:2.0e-4 | E3:1.4e-3,
E4:7.3e-3, ...

---

## 4. The model zoo

| Builder | Hamiltonian / law | Exact spectrum or result tested |
|---|---|---|
| `qed_free_photon` | $\sum_k \omega_k N_k$ | massless dispersion $\omega=\|k\|$, additive multi-photon energies |
| `qed_cavity_frequencies` | conducting plates | $\omega_n = n\pi/d$ → Casimir $E/A = -\pi^2\hbar c/720d^3$ |
| `qed_static_charge_interaction` | displaced photon field | Coulomb $-\frac{e^2}{4\pi}\left(\frac{1}{r_1}-\frac{1}{r_2}\right)$ from one-photon exchange |
| `qed_pair_production` | $\gamma \leftrightarrow e^+e^-$ vertex | threshold $2\sqrt{m^2+(q/2)^2}$, $O(\alpha)$ self-energy, non-perturbative departure |
| `qed_charge_operator` | $Q = \sum N_e - \sum N_p$ | $[H,Q]=0$ (unbroken U(1)) |
| `qed_jaynes_cummings` | $\omega a^\dagger a + \omega_0 \sigma^\dagger\sigma + g(a\sigma^\dagger + a^\dagger\sigma)$ | vacuum-Rabi splitting $2g$, collapse–revival at $t_R = 2\pi\sqrt{\bar n+1}/g$ |
| `oscillator_beamsplitter` | $\omega(N_0+N_1)+J(a_0^\dagger a_1 + a_1^\dagger a_0)$ | sector spectrum $\{\omega-J, \omega+J\}$; swap $P=\sin^2(Jt)$ |
| `oscillator_displaced` | $\omega N + g(a^\dagger+a)$ | coherent displacement, $E_n = \omega n - g^2/\omega$ |
| `qcd_ym_hamiltonian` / `.cdb` | $h = \tfrac12\pi^2 + \tfrac12 B^2$, $B=(A_0-A_1)+\tfrac12 g A_0 A_1$ | Cadabra-derived Yang–Mills Hamiltonian, bounded-below spectrum |
| `yang_mills_lattice` | Kogut–Susskind-inspired **comparison** lattice (NOT the Cadabra-derived gauge-fixed QYM — see `qcd_ym_hamiltonian`) | lattice strong-coupling gap $\approx g^2/2$ — a benchmark for the SIRK machinery, NOT a Millennium-positivity claim for this project's model |
| `qg_free_graviton` | $\sum c\|k\| N_k$ | GW speed $= c$ (GW170817 constraint) |
| `qg_starobinsky_*` | scalaron $\sum m N + \tfrac12\sum g^2$, $m^2=M^2/12\alpha$ — the **quadratic / small-field** realization; the record QG(R²) operator is the vielbein form with the **full exponential** Einstein-frame wall (no Taylor truncation) and the interaction terms (nine-component `qgElimFullModes` in Lean; the legacy base-gravity builder is a separate diagnostic), see §5.3 | massive dispersion, ESA/boundedness of $R^2$ gravity — for the full wall and couplings, the plan-of-record note of §5.6 applies |
| `ns_eulerian_fiber` | $H = K_0 + \{\pi_0, u\cdot\partial u\}$ | Euler advection; derivative variables eliminated by the spatial Fourier substitution (momentum-space convolution), the BRST projection being only an optional consistency check |
| `sm_higgs_hamiltonian` | $:\tfrac12\pi^2: + V(\phi)$, $V=-\tfrac12\mu^2\phi^2+\tfrac14\lambda\phi^4$ | Mexican-hat minima $\phi^*=\pm\sqrt{\mu^2/\lambda}$, $V(\phi^*)=-\mu^4/(4\lambda)$; bounded-below SIRK spectrum |
| `sm_yukawa_hamiltonian` | Higgs + $m_f\,\psi^\dagger\psi + y\,\phi\,\psi^\dagger\psi$ | $[H,N_f]=0$ (fermion-number superselection), vacuum 0, Hermitian |
| `sm_reduced_hamiltonian` | $h_{\rm Gauge}+h_{\rm Higgs}+h_{\rm Yukawa}$ (modes 0–5 + fermion 0) | Combined sector structure: gauge + quartic + Yukawa terms, $[H,N_f]=0$ |
| `sm_ckm_cabibbo` / `sm_pmns_pontecorvo` | real orthogonal 2×2 mixing | $VV^T=UU^T=I$, biunitary $(VD)^T(VD)=D^2$, $|V_{ij}|,|U_{ij}|\le 1$ (Cadabra CHECK 17–19, 25–27) |
| `sm_comparison_n` | Historical two-mode Wick-ordered quartic comparison | Not the proved `smFlN`; probe expectations do not establish a comparison bound or annihilation |
| `SmModeBudget` / `sm_full_free_field_*` | full field-ladder budget $D_B=163$ (160 ladder modes + base $x$) | arithmetic pin $3{+}96{+}36{+}12{+}16=163$; free quadratic $H=\sum\omega_i :n_i:$ on all 160 modes |
| `sm_brst_charge` | $\Omega=\sum_f P_f\,c^\dagger_f-\tfrac{i}{2}f_{abc}\psi^\dagger_a\psi^\dagger_b\psi_c$ | 12 Faddeev–Popov ghosts ($8{+}3{+}1$) in $\mathbb{Z}_2^{D_F}$; $\Omega^2=0$ on ghosted probes |
| `sm_weak_boson_hamiltonian` | electroweak polarizations $H=\sum_{\rm pol} m_{\rm pol}:n_{\rm pol}:$ | $W^\pm$ (2×3) + $Z$ (3) + $\gamma$ (2) = 11 modes; PDG masses; transverse degeneracy |

The Cadabra2 connection: several Hamiltonians are not transcribed by hand but
**derived** — the classical action is varied, Legendre-transformed, and
gauge-fixed symbolically in `docs/*.cdb` notebooks, canonicalized into the CAS
dialect, and compiled to Fock operators. The single source of truth for each
derived expression lives in one function (e.g. `qcd_ym_expression`); tests
derive their fixtures from it so compiler routes cannot drift apart.

### 4.5 The claim decomposition: what "without further assumptions" means

The headline claim — *the 3D gauge-fixed Hamiltonians of NS / QG(R²) / QYM /
QED are tested through SIRK/Hashimoto without further assumptions* —
decomposes into four verifiable steps, each pinned by tests:

1. **Action → Hamiltonian (Cadabra2).** Each `docs/*.cdb` module starts from
the classical action, varies it (polymomentum), Legendre-transforms, and
gauge-fixes to produce $H_{\rm final}$: NS the quantized Euler generator
$\sum_i\{\pi_i, A_i\}$, $A_i = \sum_j u_j u_{ij} - \nu u_{12+i}$ (in the formal
theory the *inner one-particle* operator enclosed in the outer ladders is the
positive sum-of-squares $H_{\rm sp} = H_{\rm visc} + H_{\rm advect}$ of
`ChapterNsOneBodyDGamma`, and the derivative variables $u_{ij}$ are eliminated
by the spatial Fourier substitution — the advection becoming a momentum-space
convolution — not fixed by a gauge symmetry); QG(R²) the
scalar sector $\tfrac12\pi^2 + \tfrac12(\nabla\phi)^2 + V(\phi)$ with the
scalaron mass $m^2 = M^2/12\alpha$; QYM $h = \tfrac12\pi^2 +
\tfrac12 B^2$ with $B$ a genuine function of $A$; QED the $U(1)$
specialization. The compiler-route suites (§5.23) verify the numerical
builders ARE these Hamiltonians — term-by-term for QYM/NS, structurally for
the QG kinetic forms, and through both the LaTeX→Fock and CAS→Fock compilers.

2. **Hamiltonian → numerics: no physical approximation is added.** The only
steps between $H$ and the numbers are (i) restriction to the nested-Fock
sector spanned by the start state, (ii) normal ordering ($\langle 0|H|0\rangle
= 0$), (iii) the Krylov projection itself. There is no renormalization input,
no perturbative expansion, no mean field, no fitted parameter. The canonical
solver is the raw Hashimoto sequence $w_k = (H - z_kI)w_{k-1}$ — the
projection of $H$ onto the Krylov span — and EVERY numerical guard is off by
default (§3.5): BRST projection (`brst_charge: None`), adaptive truncation
(`adaptive: false` errors instead), component pruning (`prune_eps: 0.0`),
unit-norm frame (`unit_norm_steps: false`).
`assumption_ledger.rs::raw_canonical_sequence_no_guards_exact_predictions`
runs the four gauge-fixed Hamiltonians through the RAW sequence with every
guard off and no component budget, and recovers their exact predictions
(vacuum 0, $\omega=|k|$, additivity, scalaron mass) at $10^{-6}$.

3. **The one admitted numerical device: the unit-norm frame.** The unit-norm
frame is an EXACT basis reparametrization of the same Krylov subspace
(Rayleigh–Ritz invariant — the projection identity becomes $H u_k =
\tau_{k+1}u_{k+1} + z_k u_k$ with the step norms folded back into $H_{raw}$).
In the infinite-precision limit it changes NOTHING about the predictions; it
only removes the finite-precision conditioning wall that makes raw Gram
matrices numerically singular at depth (§8; §9.1). It is therefore not a
modelling assumption — it is the same model evaluated in better-conditioned
coordinates. Pinned by
`assumption_ledger.rs::unit_norm_frame_is_exact_reparametrization_not_model_change`
and `sirk_consistency_validation.rs::frame_invariance_swap_and_ground`:
canonical and unit-norm frames agree to $10^{-9}$ on resolved rungs, and at
depth the unit-norm frame resolves what the raw Gram matrix cannot
(canonical err 2.5e-1 vs unit-norm err 2.6e-8 at $m=12$ on the displaced
oscillator) — the wall is conditioning, not physics.

4. **Prediction with uncertainty.** Every spectral prediction is a Ritz value
with a certified error bar: the sharp Rayleigh–Ritz residual certificate
$|\theta-\lambda| \le \|r\|$ (measured widths $\le 10^{-6}$–$10^{-9}$ on
resolved rungs) and, as a conservative ceiling, the Theorem 4.1 envelope
(§9). Dynamics predictions carry the same machinery: unitary evolution
conserves norm/energy to $10^{-9}$, and frequencies (Rabi, beats, phases) are
compared to closed forms.

The honest boundaries of the programme — where the predictions match, where
they fail, and which statements are explicitly NOT claimed — are collected in
the assumption ledger (§5.25).

---

## 5. Suite-by-suite, test-by-test walkthrough

Reading convention. Each entry gives the four facts a reader needs:

- **computes** — the exact quantity/formula;
- **method** — the numerical route (SIRK = Ritz values of the projected
  Hamiltonian from a forward Krylov sequence; *matrix elements* = direct
  $\langle 1_i|H|0\rangle$ assembly; *closed form* = evaluating a published
  formula with CODATA constants; *ODE* = RK4 integration; *quadrature* =
  Simpson/Newton on an integral or root);
- **setup** — the concrete parameters (modes, couplings, cutoffs);
- **asserts** — the comparison and its tolerance.

### 5.1 QED machinery — `qed_validation.rs`

The Fock/SIRK machinery itself against exact QED results (the precision
constants suite is §5.8). Two framework conventions matter throughout: the
**inner construction** — an $n$-quanta state is ONE universe with inner
occupation $\{i:n\}$, so $\langle 0|H|0\rangle=0$ automatically (normal
ordering strips the $[a,a^\dagger]=1$ zero-point) and $n|n\rangle = n\omega|n\rangle$
at any occupation; and the **fermion ordering** at the pair vertex (positron
annihilation listed before the electron, else $H\ne H^\dagger$).

- **`qed_free_photon_dispersion_and_casimir_cavity`** — computes: vacuum
  energy (must be 0), one-photon energy (must equal $\omega_k$), $n$-photon
  additivity $E(n\cdot k)=n\omega_k$, Casimir-cavity levels
  $\omega_n = n\pi/d$, and the resolution of a two-mode superposition.
  *Method*: SIRK ground Ritz values, $m=4$, from inner-vacuum / $n$-photon
  starts; cavity modes generated by `qed_cavity_frequencies`. *Setup*:
  $k\in\{0.5,1.0,1.5,2.0\}$, cavity $d=1.5$ with 3 modes. *Asserts*:
  $|E - E_{\rm exact}| < 10^{-6}$ (exact-theory class).

- **`qed_one_photon_exchange_coulomb_law`** — computes: the exchange vertex
  amplitudes $g_i(r) = \sqrt{\frac{e^2 \Delta k\, k\,(1 + \sin(kr)/(kr))}{2\pi^2}}$
  (checked mode-by-mode), the displaced-oscillator shift
  $\delta E(r) = -\sum_i g_i(r)^2/\omega_i$ assembled from framework matrix
  elements, and the $r$-dependent difference
  $\delta E(r_1)-\delta E(r_2) \to -\frac{e^2}{4\pi}\left(\frac{1}{r_1}-\frac{1}{r_2}\right)$
  (Coulomb's law from one-photon exchange, Zee §I.3). *Method*: direct inner
  products $\langle 1_i|H|0\rangle$; plus a small SIRK solve ($m=6$, 15
  radial modes) of the genuine interacting Hamiltonian whose ground state
  must reproduce the exact shift. *Setup*: 2000 radial-shell modes
  ($k \in [0.01, 200]$, $\Delta k = 0.1$), $e=1$, $r_1=0.7$, $r_2=1.0$.
  *Asserts*: vertex to $10^{-9}$; Coulomb law to 2% (discretization class —
  the mode grid is finite); SIRK shift to $10^{-3}$.

- **`qed_pair_production_threshold_and_scaling`** — computes: the exact
  dressed-photon energy of the $\gamma\leftrightarrow e^+e^-$ sector
  (SIRK diagonalizes it non-perturbatively), the one-loop benchmark
  $\delta E = \sum_p \frac{c_p^2}{\omega - E_p - E'_p}$ (vacuum polarization),
  the $e^2$ (O($\alpha$)) scaling near the perturbative regime, the
  non-perturbative departure at strong coupling, and the minimum pair energy
  $2\sqrt{m^2+(q/2)^2}$. *Method*: SIRK ground Ritz value minus the bare
  photon energy $\omega$; vertex $c_p = e(2p-q)\sqrt{\Delta p/(2\omega\cdot4E_pE'_p)}$.
  *Setup*: $m=1$ (electron mass), $q=0.5$ photon momentum, $\Delta p=0.25$
  over $p\in[-3,3]$ (25 modes), Krylov $m=6$ (larger $m$ wanders into higher
  pair states and loses the isolated dressed rung). *Asserts*: weak-coupling
  SIRK vs one-loop to $10^{-3}$; doubling $e$ quadruples $\delta E$ to 5%;
  strong coupling ($e=1$) departs >10% from the one-loop sum; kinematics
  exact to $10^{-9}$.

- **`qed_u1_charge_conservation`** — computes: the commutator
  $[H,Q]|\psi\rangle$ with $Q = \sum e^\dagger e - \sum p^\dagger p$ on the
  vacuum, one-photon, and pair states. *Method*: operator application
  $HQ|\psi\rangle$ vs $QH|\psi\rangle$, norm of the difference. *Setup*: 2
  electron + 2 positron modes, vertex $\{0.3, 0.2\}$, $\omega=1$. *Asserts*:
  $\|[H,Q]|\psi\rangle\| < 10^{-9}$ (exact symmetry).

- **`qed_unitary_evolution_energy_conservation`** — computes: norm
  $\|\psi(t)\|$ and energy $\langle\psi(t)|H|\psi(t)\rangle$ after restarted
  Krylov evolution of a photon superposition. *Setup*: $\omega=\{1,2,3\}$,
  amplitudes $\{1, 0.5, 0.25\}$, $t=3$, 4 restarts of $m=6$. *Asserts*:
  $|\Delta\| \psi\|| < 10^{-9}$, $|\Delta\langle H\rangle| < 10^{-9}$
  (unitarity + closed-system energy, exact class).

- **`qed_jaynes_cummings_vacuum_rabi_and_detuned_spectrum`** — computes: the
  exact dressed-state energies of the closed $2\times2$ sectors — on
  resonance $\omega\pm g$ (vacuum Rabi splitting $2g$), the $n=1$ doublet
  $2\omega\pm g\sqrt2$, detuned
  $\frac{\omega+\omega_0}{2}\pm\sqrt{g^2+\delta^2/4}$, the bare ground 0, and
  $[H,N]=0$ for the total excitation $N=a^\dagger a + e^\dagger e$. *Method*:
  SIRK Ritz values from `jc_state(n, excited)` starts — the Krylov space IS
  the closed sector, so Ritz values are exact. *Setup*: $\omega=1$, $g=0.3$,
  $\omega_0=\omega$ (resonance) and $\omega_0=0.6$ ($\delta=0.4$), $m=4$.
  *Asserts*: $10^{-9}$ on every level and on $[H,N]$ (exact class).

- **`qed_jaynes_cummings_rabi_oscillation_and_revival`** — computes: the Rabi
  oscillation $P_e(t) = \cos^2(gt)$ (de-excitation at $t=\pi/2g$, return at
  $t=\pi/g$), the one-photon-sector $\sqrt2\,g$ frequency, and the coherent
  field collapse–revival against the exact Poisson-weighted sum
  $P_e(t) = \sum_n p_n \cos^2(g\sqrt{n+1}\,t)$, $p_n = e^{-\bar n}\bar n^n/n!$,
  with revival at $t_R = 2\pi\sqrt{\bar n+1}/g$. *Method*: restarted-Krylov
  unitary evolution for the single-excitation sectors (machine-precision
  verification there); the wide-spectrum coherent state ($\alpha=4$,
  $\bar n=16$) is outside the stable regime of the restarted solver (the
  geometric sequence growth defeats Gram whitening), so the revival is
  verified against the exact closed-form sum — the prediction itself.
  *Asserts*: $P_e(\pi/2g) < 0.05$, $P_e(\pi/g) > 0.95$, $\sqrt2\,g$
  de-excitation < 0.05, collapse $P_e(10)<0.6$, revival $>0.72$ and
  $> P_e(10)+0.2$.

- **`qed_static_charge_driven_field_oscillation`** — computes: the coherent
  displaced-oscillator response
  $\langle B_i + B_i^\dagger\rangle(t) = -\frac{2g_i}{k_i}(1-\cos k_i t)$ and
  energy conservation. *Method*: ONE single-shot SIRK solve ($m=8$) from the
  vacuum, then `time_evolve(t)` reads the state at any time (the restarted
  loop is the wrong tool here — small $g$ against the imaginary shifts makes
  forward vectors nearly parallel and whitening drops the physics after a few
  restarts). *Setup*: modes $k=\{1,2\}$, $e=0.5$, $r=1$; amplitudes $2g/k$
  read from the framework's own matrix elements; $t \in \{0.5, 1.5, 2.5,
  \pi, 2\pi\}$. *Asserts*: $|\langle x\rangle_{\rm SIRK} - \text{exact}| <
  5\times10^{-3}$; $\langle H\rangle$ and norm conserved to $10^{-6}$.

- **`qed_self_energy_linear_uv_divergence_and_finite_r_part`** — computes:
  the cutoff growth of the one-photon-exchange self-energy
  $\delta E(K) = -\sum_{k<K} g_i^2/\omega_i \to -\frac{e^2}{2\pi^2}K$ (the QED
  mass-renormalization statement) — while the $r$-dependent part stays finite
  (Coulomb, previous test). *Method*: direct matrix-element assembly for two
  cutoffs. *Setup*: $K=50$ and $K=100$ (1000/2000 modes), $e=1$, $r=0.7$.
  *Asserts*: $\delta E(100)-\delta E(50)$ vs $-(e^2/2\pi^2)\cdot 50$ to 2%.

### 5.2 QCD — `qcd_validation.rs`

- **`qcd_su3_color_factors`** — computes: $C_F = \frac{N_c^2-1}{2N_c} = 4/3$,
  $C_A = N_c = 3$, $T_R = 1/2$ **from the SU(3) structure constants**
  (never hard-coded), plus the identity $\sum_{bc} f_{0bc}^2 = C_A = 3$.
  *Method*: direct evaluation of the group-theoretic traces/sums over the 8
  generators. *Asserts*: $10^{-12}$ (exact class).

- **`qcd_one_gluon_exchange_coulomb`** — computes: the one-gluon exchange
  amplitudes $\langle 1_i|H|0\rangle = \sqrt{C_F}\,g_i$ (colour factor enters
  INSIDE the amplitude square, so $\delta E$ carries $C_F$, not $\sqrt{C_F}$
  on the linear coefficient), the assembled shift
  $\delta E(r_1)-\delta E(r_2) = -C_F\,\alpha_s\left(\frac{1}{r_1}-\frac{1}{r_2}\right)$
  (the Coulomb part of the Cornell potential, P&S §16.2), and a small-SIRK
  check. *Setup*: 2000 radial modes, $g=1$ so $\alpha_s = 1/4\pi$, $r_1=0.7$,
  $r_2=1.0$; small instance 15 modes, $m=6$. *Asserts*: amplitudes $10^{-9}$;
  Coulomb to 2%; SIRK shift $10^{-3}$.

- **`qcd_beta_function_asymptotic_freedom`** — computes:
  $\beta_0 = \frac{33-2N_f}{3}$ for $N_c=3$ (Gross–Wilczek–Politzer): 11
  (pure glue), 9 ($N_f=3$), 7 ($N_f=6$); that $\beta_0>0$ makes $\alpha_s(Q^2)$
  decrease; and that $N_f=17$ (i.e. $>33/2$) flips the sign and makes the
  coupling grow. *Method*: closed-form coefficients + one-loop running
  coupling integration. *Asserts*: $10^{-9}$ on coefficients; monotonicity
  assertions on the running.

- **`qcd_brst_gauge_invariance`** — computes: $H=H^\dagger$ (term-count
  equality and real interaction energy), and $C_A=3$. *Method*: `h.adjoint()`
  vs `h`, inner product reality. *Asserts*: imaginary part $<10^{-12}$.

- **`qcd_two_loop_beta_and_running`** — computes: the two-loop coefficients
  $\beta_1 = 102$ (pure glue), 64 ($N_f=3$), 26 ($N_f=6$) (Jones, Caswell
  1974); and the two-loop running coupling turning the PDG world average
  $\alpha_s(M_Z) = 0.1179$ into $\alpha_s(M_\tau)$ — the published
  $0.314 \pm 0.030$ (the one-loop formula gives only ~0.27, so this
  discriminates the perturbative order). *Method*: fixed-step RK4 integration
  of $d\alpha_s/d\ln Q$ with a crude single-flavour-threshold approximation
  (hence the generous window), deterministic — no wall-clock/random.
  *Setup*: $M_Z = 91.1876$ GeV, $M_\tau = 1.777$ GeV, 200,000 RK4 steps.
  *Asserts*: $|\alpha_s(M_\tau) - 0.314| < 0.05$; determinism $<10^{-15}$;
  round-trip $M_Z \to M_\tau \to M_Z$ recovers 0.1179 to $10^{-3}$.

- **`qcd_r_ratio_parton_model`** — computes: $R = N_c \sum_f Q_f^2$ for
  $e^+e^- \to$ hadrons: 2 (u,d,s), 10/3 (u,d,s,c), 11/3 (u,d,s,c,b), 5 (six
  flavours). *Method*: closed form. *Asserts*: $10^{-9}$ (exact parton model;
  PDG confirms experimentally to ~10%).

- **`qcd_gluon_dispersion_sirk`** — computes: the free-gluon field
  Hamiltonian **enclosed at the outer level**, $H = \sum_{i,j} h_{ij}
  C_i^\dagger A_j$ (creation left, annihilation right), and diagonalized by
  SIRK. The outer vacuum is exactly $0$ and the one-quanton energies come from
  the inner one-particle operator $h$: one-gluon Ritz $= |k|$ per mode, with
  $n$-gluon additivity. *Setup*: $k \in \{0.5, 1.0, 1.5, 2.0\}$, $m=4$.
  *Asserts*: $10^{-6}$ (exact class).

- **`qcd_mass_gap_sirk`** — computes: the contrast between the massless free
  gluon ($E \to 0$ as $k\to 0$) and the finite Cadabra-derived gauge-fixed
  inner QYM diagnostic `qcd_ym_hamiltonian(g)` (kinetic plus magnetic square,
  with its compiler ordering/constant convention recorded). The final physical
  shape is $H_{\rm final}=d\Gamma(h)$; the diagnostic resolves inner
  excitation differences:
  its SIRK R-reflection sector solves (R-even vacuum start, R-odd
  one-quantum start, unit-norm frame, $m=12$) give Rayleigh–Ritz upper
  bounds consistent with the exact truncated levels $E_1-E_0 = 0.091$ at
  $g=1$ (see §5.24a). *Method*: SIRK sector solves vs the exact N ≤ 8
  window. *Setup*: $g=1$, $m=12$; soft free-gluon mode $k=0.01$. *Asserts*:
  $E_{\rm soft} < 0.02$ (massless); gauge-fixed gap positive and consistent
  with the exact $E_1-E_0$. (Supersedes the lattice-based contrast — the
  lattice's $g^2/2$ electric gap is a comparison-model effect, not the
  gauge-fixed H's gap — and the earlier “no positive gap opens” reading,
  which missed the gap because a vacuum-start Krylov cannot resolve the
  R-odd first excitation. The $B^2$ pair terms lower the INNER one-particle
  reference below its unshifted zero — $E_0 = -2.74$ at $g=1$ on N ≤ 8 —
  while any shifted outer-ground test concerns its explicitly chosen shift.
  Such a shift changes occupied sectors by $cN_{out}$ and supplies no absolute
  lower bound for the unshifted record.)

- **`qcd_ym_hamiltonian_outer_fock_sirk`** — computes: the structural facts
  of the CAS inner diagnostic $h = \tfrac12\pi^2 + \tfrac12 B^2$,
  $B = (A_0-A_1) + \tfrac12 g A_0 A_1$, under that compiler's scalar
  convention: zero inner reference expectation and resolved finite excitation
  differences. The final outer operator is $H_{\rm final}=d\Gamma(h)$;
  its zero vacuum energy follows from enclosure independently of this test. *Method*:
  direct vacuum expectation + SIRK Ritz values ($m=8$) from the inner vacuum.
  *Setup*: $g=0.5$. *Asserts*: $|\langle 0|H|0\rangle| < 10^{-9}$; projected
  Hamiltonian Hermitian; $\ge 3$ resolved levels; $\lambda_0 > -10$;
  first three gaps $>0$. (Positivity here is bounded-below positivity of the
  Cadabra-derived gauge-fixed model in its finite truncation — a model-level
  statement, not a proof of the Millennium problem.)

- **`qcd_unitary_evolution_energy_conservation`** — same structure as the QED
  photon-field conservation test, on gluon modes $\omega=\{1,2,3\}$,
  amplitudes $\{1,0.5,0.25\}$, $t=3$, 4×$m=6$ restarts; norm and energy
  conserved to $10^{-9}$.

- **`qcd_gluon_self_energy_nonperturbative`** — computes: the exact
  (non-perturbative, SIRK) gluon self-energy of the gluon↔$q\bar q$ sector,
  the weak-coupling reduction to the perturbative quark loop
  $\delta E = T_R \sum_j \frac{c_j^2}{\omega - E_j - E'_j}$, the colour ratio
  gluon/photon $= T_R = 1/2$ (from $\mathrm{Tr}(T_aT_b) = T_R\delta_{ab}$),
  and the strong-coupling departure. *Method*: two SIRK solves — gluon sector
  (vertex carries $\sqrt{T_R}$ colour amplitude) vs photon sector (amplitude
  1) — $m=6$; one-loop benchmark computed from the same vertex data.
  *Setup*: $m=1$, $\omega=0.5$, $\Delta p = 0.25$ over 25 pair modes; weak
  $e=0.05$, strong $e=1.5$. *Asserts*: weak SIRK vs $T_R\times$one-loop to
  $10^{-4}$; ratio to $T_R$ within 2%; strong departure >10%.

### 5.3 Quantum gravity (classical + graviton) — `qg_validation.rs`

The semiclassical/Newtonian limit of the TEGR/teleparallel Hamiltonian derived
in `docs/qg_gauge_fixed_hamiltonian.cdb`. Constants: `QG_G`, `QG_HBAR`,
`QG_C` (CODATA); `GM_SUN = 1.32712440018e20`, `GM_EARTH = 3.986004418e14`
(m³/s²).

**The QG final Hamiltonian is the one-particle Hamiltonian enclosed in
creation (on the left) and annihilation (on the right) operators acting on the
nested Fock space**: $H = \sum h_{ij} C^\dagger(e_i)A(e_j)$. **The one-particle
operator of record is the R² (Starobinsky) vielbein form in full**: the
vielbein/torsion kinetic together with the *exact* exponential Einstein-frame
scalaron wall $V(\varphi) = (M^4/16\alpha)(1-e^{-\sqrt{2/3}\varphi/M})^2$ —
**exponential included, with no Taylor truncation** — and the
scalaron–vielbein interaction terms, all inside $h$; in Lean that is the
nine-component eliminated operator (`qgElimFullModes`, ESA proved as
`qgElimFull_esa_farisLavine` / `starobinsky_qgElimFull_esa`), and in the twin
the legacy base-gravity builder `qg3d_full_hamiltonian` is a separately labeled
diagnostic until its full R² wall/coupling and domain transfer are established.
Two *scalar-fiber* realizations are used where their smaller
content suffices, and both are comparison models rather than the record:
`qg_starobinsky_vielbein_hamiltonian`, the enclosure of the quadratic
$h = h_{\rm TEGR}\oplus(m)$ — the TEGR one-particle kinetic
$(1/16)\mathcal S^2$ plus the scalaron one-particle energy
$m = \sqrt{V''(0)} = 1/\sqrt{12\alpha}$, i.e.
$H = \sum_i :(1/16)\mathcal S_i^2: + m\,N_\psi$, which is the small-field
(quadratic) limit of the full wall — and
`qg_starobinsky_vielbein_hamiltonian_full`, the truncated-Hermite enclosure of
the full-exponential fiber $h = \tfrac12\pi^2 + V(\hat\varphi)$ with the wall
used as-is; the second decouples the fiber from the vielbein cross terms the
record operator carries. The nested Fock space has TWO levels: the
outer Fock space (whose ladders are the $C^\dagger/A$ of the enclosure) and the
inner one-particle Hilbert space on which $h$ acts. The outer Hamiltonian is a
QUADRATIC (free-particle-like) form in the outer ladders for ANY one-particle
operator $h$ — so the FULL Einstein-frame scalaron potential
$V(\varphi) = (M^4/16\alpha)(1-e^{-\sqrt{2/3}\varphi/M})^2$, exponential
included, may live *inside* $h$ (in the one-particle matrix elements
$\langle e_i, h e_j\rangle$), with NO 3-/4-particle vertices at the outer
level — which is exactly why the record operator can carry the full wall and
the interaction terms without any outer vertex. The one-particle spectrum of
the isolated exact-wall scalaron fiber is the Schrödinger spectrum of
$\tfrac12\pi^2 + V(\hat\varphi)$ (essential self-adjointness proved at first
quantization in BookProof — `starobinskyWall_esa`,
`starobinskyV_essentiallySelfAdjoint` on the compactly supported smooth core). Consequences
verified in the tests below: every term is creation-left/annihilation-right;
$\langle 0|H|0\rangle = 0$; $H = H^\dagger$; n-particle energies are exact sums
of one-particle eigenvalues (one-scalaron $m$, two-scalaron $2m$; one-graviton
$1/16$, two-graviton $2/16$); spectrum bounded below with positive gaps (the
αR² stabilization).

> **Scope of the numerical builders.** `qg3d_full_hamiltonian` is the
> legacy coupled base-gravity realization of `qg3DHamiltonian` (the
> `book.tex 8190` expression, including the Weyl-ordered cross terms).
> `qg3d_full_operator_sirk` solves that supplied operator; its pinned bands
> resolve an indefinite diagnostic and carry no mass-gap assembly.
> `qg_starobinsky_vielbein_hamiltonian` supplies a quadratic scalaron
> comparison, while its `_full` sibling retains the exact scalaron wall
> in a fiber comparison. Neither supplies a joint identification of all
> coupled R² vielbein terms. That transfer must retain the full exponential
> and interactions, with domains and canonical/frame conventions proved.
> A decoupling or disappearance of interactions does not follow from BRST
> closure alone. The numbers here remain statements about their labeled
> numerical models, not a gap theorem for the full physical record.
>
> **BRST gauge fixing on the full QG operator — closed under the promoted
> `x̂_e` (2026-11-10 audit; corrected the same day).** The premise the
> builder does satisfy is the documented one: the promoted derivative-variable
> sector `e` (mode 2 — the 64 `idxDE` derivative coordinates) enters
> `qg3d_full_hamiltonian` only through its **position**, never a `p_e`.  The
> operator is a *second-quantized* one-particle matrix, so `x̂_e` must be
> promoted the same way:
>
> ```text
>   H = Σ h[i][j] C†(e_i) A(e_j),    X = Σ x[ie][je] C†(e_i) A(e_j).
> ```
>
> Because `h` is a function of the one-particle position matrix `x_e` alone,
> `[h, x_e ⊗ 1] = 0`, hence `[H, X] = 0` exactly — measured `‖[H,X]ψ‖ = 0.0`
> (bit-exact) on three sector-diagonal probes and on a cross-sector
> superposition.  With `Ω = X·c₉`: `Ω² = 0`, `‖Ωψ‖ = √(3/2)`,
> `‖[H,Ω]ψ‖ = 0`, so the charge is nilpotent, closed and non-trivial, and the
> orthogonal projector genuinely fires from an off-`ker Ω` start:
> `P(0.6|phys⟩ + 0.8|ghost⟩) = 0.6|phys⟩` with `‖Ω(Pw)‖ = 0`, in one CG step
> (test `qg3d_full_operator_is_brst_closed_under_the_promoted_x_e`).
>
> The audit's first reading — "not closed" — came from two operators that are
> **not** `X`, and both are now recorded in the test as counter-measurements:
> the top-level `InnerBosonCreate(2) + a₂`, which acts on the empty-universe
> level of the nesting rather than on the `e` coordinate inside each outer
> sector (`‖[H,·]ψ‖ = 3.237154099925839`, `3.2945662334618`,
> `9.633924433998846`), and a single outer ladder pair
> `C†({2:1})A(vac) + h.c.`, which reproduces only the `(0,1)` matrix element
> of `X` (`1.37286766478055` on the one-mode probe, `0` where that step cannot
> change the `e`-occupation).  The original check asserted
> `i⟨p|[H,Ω]|p⟩ = 0`, which is zero in **every** state whatever the
> commutator (`Ω` carries the ghost lowering and `H` conserves ghost number,
> so the expectation pairs orthogonal sectors) — it could not have detected
> either the closure or the failure, so the whole reading hung on which
> representative was plugged in.
>
> **BRST gauge-fixing consequence (Numerical) — Navier–Stokes parallel.**
> The same projection-invariance statement holds for the FULL NS operator:
> the promoted derivative-variable fields `u_{i,j}` (modes 3–14, the
> `u_{i,j} = ∂_j u_i` coordinates) carry no momenta — the Eulerian
> block structure, `[H, u_{i,j}] = 0` — and the BRST divergence charge
> `Ω = Σ_j u_{j,j} c_j` (`navier_stokes_brst`) is nilpotent with the full
> `navier_stokes_hamiltonian` BRST-closed.  Test
> `ns_brst_projection_invariance_physical_flow` (in `ns_validation.rs`)
> verifies Ω² = 0 and `[H, Ω] = 0` on ghost probes and — the
> projection-invariance consequence — that the solve with the orthogonal
> projector onto ker Ω riding along (`Some(&brst)`) resolves the SAME Ritz
> spectrum and the SAME conserved derivative-field `⟨u_{0,0}⟩` as the bare
> solve: the fixing is BRST-exact, zero impact on physical expectation
> values.  The projector itself is now exercised on the full NS charge:
> `Ω = Σ_j u_{j,j} c_j` is ghost-lowering, so the orthogonal projection is
> `P w = w − c†c w` and `project_ghost_free` computes it exactly
> (`Ω(Pw) = 0` identically, `P² = P`, measured on a mixed state).  The CG
> route is not usable here and no budget fixes it: `ΩΩ† = −A²⊗P₀` with
> `A = Σ_j √2 x_j` having continuous spectrum, so the solve chases
> `A⁻¹c w`, which has no Fock-space representation, while `A` cancels from
> the answer.  Measured trajectory: `‖Ω(Pw)‖` 1.388 → 0.306 over 115
> iterations with the iterate's support growing 3 → 9861 components.
> (Scope: in the **formal** theory the NS derivative variables
> `u_{i,j}` are not gauge-fixed but eliminated by the spatial Fourier
> substitution, with the advection becoming a momentum-space convolution
> (`ChapterNsAdvectionConvolution`); this projection is a numerical
> consistency check on the twin's operator, not the route the proof takes,
> and the operator enclosed in the full theory is the positive
> `H_sp = H_visc + H_advect`, never the unbounded-below mainstream generator.)
> Krylov depth m=4 (the tractable depth for the 168-term full NS
> operator — the raw Hashimoto frame explodes combinatorially at deeper
> windows, the bare matvec at depth 4 already spanning ~2×10⁵ components).

- **`qg_planck_scale`** — computes: $\ell_P = \sqrt{\hbar G/c^3}$,
  $t_P = \sqrt{\hbar G/c^5}$, $m_P = \sqrt{\hbar c/G}$, $E_P = m_P c^2$ from
  CODATA, plus the dimensional identities $\ell_P m_P = \hbar/c$ and
  $\ell_P = c\,t_P$. *Method*: closed form. *Asserts*: each scale to
  $10^{-3}$ relative (CODATA constants class); identities to $10^{-12}$
  (exact class).

- **`qg_gravitational_redshift_pound_rebka`** — computes:
  $z = g\,\Delta h/c^2$ with $g = GM_\oplus/R_\oplus^2$ computed from CODATA
  and the Harvard tower height $\Delta h = 22.5$ m. *Method*: closed form.
  *Asserts*: $|z - 2.5\times10^{-15}| < 2\%$ (experimental class — measured to
  ~1%).

- **`qg_mercury_perihelion_precession`** — computes:
  $\Delta\phi = \frac{6\pi GM}{c^2 a(1-e^2)}$ per orbit, scaled to
  arcsec/century with Mercury's 88-day period. *Setup*: $a = 5.7909\times10^{10}$ m,
  $e = 0.205630$. *Asserts*: within $0.5''$ of the published $43.0''$/century
  (observed $43.1\pm0.5$).

- **`qg_light_bending_eddington`** — computes: $\delta = \frac{4GM}{c^2 b}$
  at the Sun's limb ($b = R_\odot = 6.96\times10^8$ m). *Asserts*: within
  $0.02''$ of $1.75''$ (Eddington 1919).

- **`qg_gps_time_dilation`** — computes: the gravitational rate
  $\frac{GM}{c^2}\left(\frac{1}{R}-\frac{1}{R+h}\right)$ at orbital altitude
  $h = 2.02\times10^7$ m, and the per-day accumulation. *Asserts*: rate to 1%
  of $5.29\times10^{-10}$; offset $45.8\pm1$ µs/day (published ~45.9).

- **`qg_tegr_gr_equivalence`** — computes: for matter-dominated FLRW
  ($a\propto t^{2/3}$, $H = 2/3t$, $\dot H = -2/3t^2$) the Ricci scalar
  $R = 6(\dot H + H^2)$ and the TEGR torsion scalar $T = -6H^2$; that both
  give the same Friedmann equation $3H^2 = 8\pi G\rho$; and the boundary-term
  identity $R + T = 6\dot H$ (i.e. $eR = e\cdot T + \text{divergence}$ — the
  project's central TEGR=GR claim). *Method*: closed form on the FLRW
  geometry. *Asserts*: all identities to $10^{-12}$/$10^{-9}$.

- **`qg_newtonian_limit`** — computes: $\Phi = -GM_\oplus/R_\oplus =
  -6.26\times10^7$ m²/s² and the Earth's Schwarzschild radius
  $r_s = 2GM/c^2 = 8.87$ mm. *Asserts*: 1% relative.

- **`qg_graviton_dispersion_sirk`** — computes: the free graviton field
  the one-particle graviton Hamiltonian is enclosed as
  $H = \sum_{i,j} h_{ij} C_i^\dagger A_j$ and diagonalized by SIRK — outer
  vacuum 0, one-graviton Ritz
  $= c|k|$, group velocity $d\omega/dk = c$ exactly (GW170817 constraint
  $|\Delta v/c| < 10^{-15}$), and the structural point that a massive
  dispersion $\omega = \sqrt{c^2k^2 + m^2}$ would have an increasing slope
  (non-linear). *Setup*: $k\in\{0.5,1.0,1.5,2.0\}$, energies $c k$ with
  $c = 299792458$; $m=4$. *Asserts*: $10^{-3}$ on energies (SI scale);
  group velocity to $10^{-12}$.

- **`qg_tegr_hamiltonian_outer_fock_sirk`** — computes structural facts of
  the final outer-Fock realization of the Cadabra2-derived TEGR one-particle
  kinetic Hamiltonian: $H = \sum h_{ij}C_i^\dagger A_j$, with creation left
  and annihilation right,
  $\mathcal H_{\rm kin} \propto \frac{1}{16e}\mathcal S^2$ (book.tex 8190):
  $\langle 0|H|0\rangle = 0$; Hermiticity of the projected Hamiltonian
  (self-adjoint in the truncation); bounded-below spectrum with positive gaps
  — the ESA property derived via Strichartz for the densitized d'Alembertian.
  *Method*: direct vacuum expectation + SIRK $m=6$ from the vacuum.
  *Asserts*: $\langle 0|H|0\rangle$ to $10^{-9}$; $\|H-H^\dagger\| < 10^{-3}$
  (small-model Gram precision); $\ge 2$ levels; $\lambda_0 > -10$; gaps > 0.

- **`qg_starobinsky_scalaron_sirk`** — computes: the quantized scalaron
  $H = \sum m\,N_i$ ($m^2 = M^2/12\alpha$ from the Starobinsky potential
  curvature): vacuum 0, one-scalaron $= m$ per mode, additivity $2m$,
  doubling $m$ doubles the spacing, Hermitian bounded-below positive-gap
  spectrum (no conformal-mode $-\infty$ — the αR² stabilization). *Method*:
  SIRK ground Ritz values from inner `n_scalaron` states; the spectral check
  starts from a 0+1+2 superposition (an eigenstate start collapses the Krylov
  rank). *Setup*: $m=1$ and $m=2$, 3 modes, $m_{\rm krylov}=4$ / $8$.
  *Asserts*: $10^{-6}$ on the ladder; $10^{-6}$ Hermiticity; boundedness +
  positive gaps.

- **`qg_starobinsky_vielbein_sirk`** — computes structural facts of the NEW
  QG module, the vielbein (tetrad) Starobinsky Hamiltonian
  (`docs/qg_starobinsky_vielbein_hamiltonian.cdb`), the one-particle
  enclosure $H = \sum h_{ij}C_i^\dagger A_j$ with
  $h = h_{\rm TEGR}\oplus(m)$: the ENCLOSURE FORM term-by-term (creation
  left, annihilation right — the defining property of the final Hamiltonian);
  $\langle 0|H|0\rangle = 0$; the one-scalaron state an EXACT eigenstate of
  energy $m$ and the two-scalaron expectation additive $2m$ (the mass gap of
  the Starobinsky sector); the one-graviton TEGR kinetic expectation exactly
  $1/16$ and the two-graviton expectation additive $2/16$ (Bose additivity of
  the enclosure); Hermitian bounded-below spectrum with positive gaps (the
  R²-stabilized, ESA quantized theory). *Method*: term-structure inspection +
  direct expectations + SIRK $m=8$ from a vacuum+scalaron-ladder
  superposition. *Setup*: $n_{\rm grav}=2$, $m=1$. *Asserts*: enclosure form
  on every term; $\langle 0|H|0\rangle$ to $10^{-9}$; ladder $10^{-9}$;
  graviton kinetic $10^{-9}$; $\|H-H^\dagger\| < 10^{-3}$ (Gram-whitening
  precision of this model — the operator is exactly Hermitian by
  construction, term-level $H = H^\dagger$ unit check); $\ge 2$ levels;
  boundedness + positive gaps.

- **`qg_starobinsky_vielbein_full_sirk`** — the FULL-exponential realization
  (the answer to "use the full Hamiltonian if possible"):
  `qg_starobinsky_vielbein_hamiltonian_full` puts the whole Einstein-frame
  scalaron potential $V(\varphi) = (1/16\alpha)(1-e^{-\sqrt{2/3}\varphi})^2$
  ($M=1$) INSIDE the one-particle operator $h = \tfrac12\pi^2 + V(\hat\varphi)$
  on the truncated Hermite basis, enclosed in creation-left/annihilation-right
  ladders — the outer Hamiltonian is still a quadratic (free-particle-like)
  form in the outer ladders (the outer-Fock/inner-Fock distinction: the
  exponential lives in the one-particle matrix elements $\langle n|h|m\rangle$,
  no 3-/4-particle vertices at the outer level). *Computes*: enclosure form
  term-by-term; $\langle 0|H|0\rangle = 0$; the one-particle sector of the
  enclosure is the matrix $h$ (one-scalaron diagonal $\langle 1|h|1\rangle$
  above the pure-oscillator $m(n+\tfrac12)$, the anharmonic shift from
  $V\ge 0$); Hermitian bounded-below spectrum with positive gaps (the gap is
  $E_0>0$, the Schr\"odinger ground of $\tfrac12\pi^2+V$ — ESA proved at first
  quantization, `starobinskyWall_esa`); norm and energy conservation of
  restarted-Krylov unitary evolution with the full model. *Method*: term
  inspection + direct expectations + SIRK $m=8$ + `evolve_restarted`
  (unit-norm steps) at $t\in\{0.3,0.7,1.5\}$. *Setup*: $n_{\rm grav}=2$,
  $\alpha=1/12$ ($m=1$, $\lambda=1/\sqrt{3}$), $n_{\rm levels}=4$.
  *Asserts*: enclosure form; $\langle 0|H|0\rangle$ to $10^{-9}$;
  $\langle 1|h|1\rangle > m$; $\|H-H^\dagger\| < 10^{-3}$ (Krylov precision;
  the operator is exactly Hermitian by construction, symmetrized bit-exactly
  in the builder); $\ge 2$ levels; boundedness + positive gaps; energy to
  $10^{-6}$ at each $t$.

- **`qg_unitary_evolution_energy_conservation`** — restarted-Krylov
  conservation on graviton modes $\omega = \{1,2,3\}$ (natural units isolate
  the conservation physics; SI energies would wrap the phase in a finite
  subspace). Norm and energy to $10^{-9}$.

- **`qg_gravitational_wave_phase_sirk`** — computes: the phase advance of a
  single graviton eigenstate, $\phi = \omega t = c|k|t$ — the GW oscillates at
  the massless frequency (the quantum content of the LIGO/Virgo frequency
  evolution). *Method*: restarted-Krylov evolution, overlap
  $\langle \psi_0|\psi(t)\rangle$ read for modulus and phase. *Setup*:
  $\omega=2$, $t\in\{0.1, 0.25, 0.5\}$. *Asserts*: $|\langle\psi_0|\psi(t)\rangle|$
  to $10^{-6}$; phase to $10^{-6}$.

### 5.4 Starobinsky classical content — `qg_starobinsky_validation.rs`

- **`qg_starobinsky_newtonian_limit_yukawa`** — computes: the linearized
  weak-field potential of the R² theory,
  $\Phi(r) = -\frac{GM}{r}\left(1 + \tfrac13 e^{-mr}\right)$ (the published
  f(R) Yukawa form; the $\tfrac13$ fifth-force coefficient from the trace
  equation): Newtonian at $r \gg 1/m$ (deviation exactly
  $\tfrac13 e^{-10}$ at $r = 10/m$) and the $4/3$ short-range force
  enhancement at $r \ll 1/m$. *Method*: closed-form potential evaluation.
  *Asserts*: the $1/3$ coefficient, the $e^{-10}$ suppression, the $4/3$
  ratio — exact.

- **`qg_starobinsky_solar_system_gr`** — computes: with a Planck-heavy
  scalaron ($m = 1/\sqrt{12\alpha}$, $\alpha = O(1)$, Compton wavelength
  $\approx 5\times10^{-36}$ m so $e^{-mr} < 10^{-30}$ at any macroscopic
  distance — R² gravity passes solar-system tests), the same GR anchors as
  §5.3: perihelion 43.0″/century, GPS 5.29e-10 (~45.9 µs/day), Pound–Rebka
  2.46e-15, Sun-limb deflection 1.75″, Earth-surface $\Phi = -6.26\times10^7$
  m²/s². *Asserts*: the published values with their published tolerances.

- **`qg_starobinsky_scalaron_massive_dispersion_sirk`** — computes: the
  **numerical Hashimoto algorithm** diagonalizing the free scalaron
  $H = \sum\sqrt{k^2+m^2}\,N_k$ (inner ladder operators): the Ritz values
  reproduce the massive Klein–Gordon dispersion $\omega = \sqrt{k^2+m^2}$
  (unlike the massless graviton), the vacuum is 0, and the $m\to 0$ limit
  recovers the massless dispersion. *Setup*: $k$ grid with $m=0.55$ and
  $m\to0$. *Asserts*: Ritz values on $\sqrt{k^2+m^2}$ to solver precision;
  group velocity $d\omega/dk = k/\omega < 1$ rising monotonically to $c$
  (subluminal massive propagation).

- **`qg_starobinsky_derivative_variable_brst`** — computes: the BRST
  structure of the promoted spatial-gradient variables $g_i = \partial_i\phi$
  (the Navier-Stokes pattern, book.tex §4159-4197): the charge
  $\Omega = \sum_i g_i c_i$ is nilpotent ($\Omega^2 = 0$, first-class),
  $[H, g_i] = 0$ (the derivative variables are constants of the motion — no
  momenta on those modes, Eulerian block structure), $[H, \Omega] = 0$
  (BRST-closed), and the bare truncated flow from a genuinely unphysical
  ghost-carrying state GROWS the Ω-content ($\|\Omega\psi_0\| = \sqrt3 \to
  \|\Omega\psi(t)\| > \sqrt3$ under aggressive Krylov truncation) — the
  physical subspace is not invariant under the truncated dynamics, which is
  why the BRST projector rides along in the solve. *Method*: operator
  commutator norms + SIRK flows with/without projection. *Asserts*: exact
  identities on $\Omega^2$, $[H,g_i]$, $[H,\Omega]$; the Ω-growth contrast
  under truncation.

### 5.4b Starobinsky derivative-variable observables — `qg_starobinsky_derivative_variable.rs`

> **Plan-of-record note (2026-09-18).** The strategy of record for the derivative
> variables is *elimination*, not gauge fixing: the vielbein derivative modes are
> removed by the definition-time substitution $\sigma(D_{\mu\nu}^i(k)) = k_\mu e_\nu^i(k)$,
> on the physical modes alone (`ChapterQgFourierElimination`,
> `ChapterQgFullEliminated` in `../timepiece`), so the extended space never enters
> the domain and no ghost sector is needed. The BRST/promoted-variable suites below
> are the regression tests of that machinery in the numerical twin; they are
> consistency checks of the same physical content, never the definition. The final
> QG Hamiltonian of record is the *nine*-component one-particle operator enclosed
> in outer creation-left/annihilation-right operators — the R² vielbein form with
> the **full exponential** Einstein-frame wall and the interaction terms, with no
> Taylor truncation.

While §5.4 covers the *BRST structure* of the promoted spatial-gradient
variables (nilpotence, commutation, Ω-growth under truncation), this suite
checks what the **remaining physical observables** do while the gauge
conditions hold — the gravity analogue of §5.6's NS pattern (book.tex
§4159-4197): the scalaron's spatial gradients $g_i = \partial_i\phi$ are
promoted to independent canonical fields, and the Hamiltonian
$H = m\,N_0 + \tfrac12\sum_i g_i^2$ carries their products exactly as the NS
Hamiltonian carries $u_j\,u_{i,j}$. All three tests build the gauge condition
**by construction** (physical initial wave-function with $\langle g_m \rangle
= 2(m{+}1)\langle\phi_{m+1}\rangle$) and verify the remaining physics is
consistent and calculable.

- **`qg_starobinsky_derivative_variable_physical_observables_1d`** — computes:
  with the single derivative variable fixed
  ($\langle g_0 \rangle = 2\langle\phi_1 \rangle = 2/3$, `[H, C_0] = 0`
  making it a constant of the motion, $\Omega = g_0 c_0$ nilpotent and
  BRST-closed), the **consistent, calculable observables**: the composite
  $\langle\phi_0 g_0\rangle = 2\langle\phi_0\phi_1\rangle$ (promoted variable =
  actual derivative operator $D_0 = 2\phi_1$), the pointwise profile
  $\langle g(x)\rangle = \partial_x\langle\phi(x)\rangle$ at every $x$, the
  gradient content frozen, $\langle H\rangle$ and $\|\psi\|$ conserved by the
  unitary solver, bare and BRST-projected SIRK flows giving IDENTICAL
  observables, and the gauge-condition drift a controlled quadratic-in-$dt$
  solver artifact ($d(0.05) < 10^{-3}$, $d(0.025) < d(0.05)/4$). *Method*:
  operator commutator norms + restarted-Krylov flows. *Asserts*: exact
  identities at $t = 0$ (1e-9), flow conservation to solver precision, drift
  $\propto dt^2$.

- **`qg_starobinsky_derivative_variable_higher_hermite_modes`** — computes:
  the FULL multi-level fiber $\phi_1, \phi_2, \phi_3$ with promoted
  $g_0 = 2\phi_1, g_1 = 4\phi_2, g_2 = 6\phi_3$: the derivative profile
  $\langle g(x)\rangle = \sum\langle g_m\rangle H_m(x) = \partial_x\langle\phi(x)\rangle$
  is a **genuine polynomial** (a quadratic in $x$ — the curvature
  $\partial_x^2\langle\phi\rangle = 8\langle\phi_2\rangle +
  48\langle\phi_3\rangle x$ varies with $x$, not the flat 1D constant
  $2\phi_1$); promoted composites $\langle\phi_m g_m\rangle =
  2(m{+}1)\langle\phi_m\phi_{m+1}\rangle$ match field-only values; all three
  constraints $[H, C_m] = 0$ and $[H, g_i] = 0$ hold; $\Omega^2 = 0$,
  $[H,\Omega] = 0$; and the SIRK checks (energy/norm conservation, bare =
  gauge-fixed flow, drift $\propto dt^2$) extend to the full fiber. *Method*:
  Hermite-basis pointwise evaluation + SIRK flows. *Asserts*: pointwise
  identity at 1e-9, genuine-polynomial curvature, flow conservation.

- **`qg_starobinsky_derivative_variable_unphysical_data_inconsistent`** —
  computes: what happens when the gauge condition does NOT hold — unphysical
  data ($\langle g_0 \rangle \neq 2\langle\phi_1\rangle$) is **detected**, makes
  the composite observable INCONSISTENT (the promoted $\langle\phi_0 g_0\rangle$
  no longer equals $2\langle\phi_0\phi_1\rangle$), carries Ω-content, and is
  **conserved** (not self-fixed) by the bare flow — gauge fixing is genuinely
  required, exactly the book.tex pattern. *Method*: comparison of composite
  expectations on physical vs unphysical states. *Asserts*: the inconsistency
  is detected and stable.

### 5.5 Navier–Stokes classical fluid mechanics — `ns_numerical_validation.rs`

- **`ns_kolmogorov_scales_and_spectrum`** — computes: the dissipation
  microscale $\eta = (\nu^3/\varepsilon)^{1/4}$ (0.1 mm for water at
  $\varepsilon = 10^{-2}$ W/kg), the identity $\mathrm{Re}_\eta = 1$
  (definition of the microscale), the experimental constant
  $C_K \in [1.4, 1.7]$ (Sreenivasan & Antonia 1997) with the exponent check
  $E(8)/E(2) = 2^{-10/3}$ (the $-5/3$ law), the exact 4/5 law
  $\langle\delta u_L^3\rangle = -\frac45\varepsilon r$, and the Taylor
  dissipation relation $\varepsilon = 15\nu\langle(\partial u_1/\partial
  x_1)^2\rangle$. *Method*: closed form (the 4/5 and Taylor relations are
  identities by construction; the spectrum is an evaluation). *Asserts*:
  exact to $10^{-9}$-$10^{-15}$; $C_K$ inside the measured band.

- **`ns_hagen_poiseuille_pipe_flow`** — computes: the parabolic pipe-flow law
  $Q = \frac{\pi R^4\Delta p}{8\mu L}$ (≈ 1.23 mL/s for the setup), mean
  velocity $V = \frac{R^2\Delta p}{8\mu L}$, and the laminar Darcy–Weisbach
  friction $f = 64/\mathrm{Re}$ (the Moody-chart line, valid for
  $\mathrm{Re} < 2300$). *Setup*: water $\mu = 10^{-3}$ Pa·s, $\rho = 1000$
  kg/m³, $R = 5$ mm, $L = 2$ m, $\Delta p = 10$ Pa. *Asserts*: $Q$ vs the
  published relation to 1%; $f = 64/\mathrm{Re}$ exact; laminar regime check.

- **`ns_stokes_drag_osseen`** — computes: Stokes' law $F = 6\pi\mu rU$ (the
  Millikan oil-drop base; ≈ 3.4e-14 N for a 1 µm droplet), the Oseen
  correction $1 + \frac{3}{16}\mathrm{Re}$ (≈ 2% at $\mathrm{Re}=0.1$), and
  the $r^3$ scaling of terminal-velocity balance (radius ratio 2 → force
  ratio 8). *Asserts*: 1% on $F$; exact on the correction and scaling.

- **`ns_blasius_boundary_layer`** — computes: the exact Blasius similarity
  constants — 99% thickness $\delta = 5x/\sqrt{\mathrm{Re}_x}$, displacement
  $\delta^* = 1.7208\,x/\sqrt{\mathrm{Re}_x}$, momentum $\theta =
  0.6641\,x/\sqrt{\mathrm{Re}_x}$, shape factor $H = \delta^*/\theta =
  2.5916$, skin friction $C_f = 0.664/\sqrt{\mathrm{Re}_x}$, wall shear
  $\tau_w = 0.332\rho U^2/\sqrt{\mathrm{Re}_x}$ — against wind-tunnel
  measurements (~3%). *Setup*: air $\nu = 1.5\times10^{-5}$ m²/s, $U = 10$
  m/s, $x = 0.5$ m. *Asserts*: 1% on $\delta$, $C_f$, $\tau_w$; $10^{-3}$ on
  $H$ and the ratios.

- **`ns_transition_reynolds_strouhal`** — computes: the experimental
  transition Reynolds numbers — pipe $\mathrm{Re}_c \approx 2300$ (measured
  2000–2400), plane Poiseuille $\mathrm{Re}_c = 5772.22$ (Orszag 1971, exact
  linear stability), flat plate $\mathrm{Re}_{x,c} \approx 5\times10^5$ — and
  the vortex-shedding Strouhal number $\mathrm{St} = fD/U \approx 0.2$
  (Roshko 1954; measured 0.19–0.21) giving $f \approx 10$ Hz for the setup.
  *Asserts*: inside the published windows; Orszag value exact.

- **`ns_lamb_oseen_vortex_core`** — computes: the Lamb–Oseen vortex (exact
  2D-NS solution for diffusing a point vortex): core radius
  $r_c(t) = \sqrt{4\nu t}$ with the $\sqrt{t}$ scaling (8 cm at $t=100$ s for
  a large-aircraft wake), peak vorticity $\omega_{\max}(t) = \Gamma/4\pi\nu t$
  with the invariant $\omega_{\max}\cdot t = \Gamma/4\pi\nu$ and the $1/t$
  decay. *Setup*: $\nu = 1.5\times10^{-5}$, $\Gamma = 5$ m²/s. *Asserts*: 1%
  on $r_c(100\text{ s})$ and $\omega_{\max}(100\text{ s})$; exact on the
  scalings.

- **`ns_sirk_laminar_decay_rate`** — the machinery test. *Computes*: the
  Ehrenfest identity $d\langle u\rangle/dt = i\langle[H,u]\rangle =
  4\kappa\langle u\rangle + 4c$ of the Eulerian affine fiber
  $V(u) = \kappa u + c$ (with $u = a^\dagger + a$, $\pi = i(a^\dagger - a)$,
  $H = \{\pi, V\}$ — the symmetrization carries the factor 2); calibrated
  $\kappa = -\nu k^2/4$ this is the Newtonian free decay of a laminar Fourier
  mode $du/dt = -\nu k^2 u$, and the SIRK-restarted evolution must measure the
  rate. *Method*: (a) exact commutator identity on the probes
  $|0\rangle+|1\rangle$, $|1\rangle$, $|2\rangle$; (b) calibrated-rate
  identity; (c) small-$t$ slope of $\langle u(t)\rangle$ from a restarted
  solve ($t=0.05$, 2×$m=2$); (d) THEORY-NATIVE single-shot: one $m=8$ window
  in the unit-norm frame reproduces the same rate (no time slicing).
  *Setup*: $\nu = 10^{-4}$, $k = 2\pi$ ($\nu k^2 \approx 3.95\times10^{-3}$).
  *Asserts*: identities $10^{-9}$; measured slope to 1% (restarted) and 2%
  (single-shot).

### 5.6 NS derivative-variable observables — `ns_derivative_variable_fixing.rs`

> **Plan-of-record note (2026-09-18).** The derivative variables of the field are
> **eliminated**, not gauge-fixed: the substitution $u_{i,j} \mapsto i k_j u_i$,
> $w_i \mapsto -|k|^2 u_i$, $y_j \mapsto 0$ is applied inside the squares that make
> up the Hamiltonian (`ChapterNsFourierElimination`), and the one-particle
> Hamiltonian of record is the resulting **positive** sum of squares
> $H_{\rm sp} = H_{\rm visc} + H_{\rm advect}$ on the reduced six-coordinate parcel
> (`ChapterNsOneBodyDGamma`), whose final Hamiltonian is its outer enclosure
> $H = \sum_{ij} h_{ij} C_i^\dagger A_j = d\Gamma(H_{\rm sp})$ — creation left,
> annihilation right. The *mainstream* Navier–Stokes generator (the
> Koopman–von Neumann / Liouville operator $\tfrac12\sum_m(\pi_mF_m + F_m\pi_m)$) is
> symmetric but **unbounded below** (`ChapterNsKoopman`,
> `nsKoopmanOp_not_bounded_below`), so it is **not** the operator that is enclosed;
> the mainstream leg carries its own comparison operator, the Leray energy
> $N_E = 1 + \|u\|^2$. The suites below are the regression tests of the twin's
> promoted-variable/BRST machinery and of the affine-fiber hopping structure — a
> consistency check of the same one-particle datum, and a *check* only.

The promoted-derivative-variable formalism (book.tex §4159-4197): the field
$u(x) = \sum_n u_n H_n(x)$ with physicists' Hermite polynomials
($\partial_x H_n = 2n H_{n-1}$) has the derivative operator
$\partial_x u = \sum_m 2(m+1)u_{m+1}H_m(x)$, i.e. mode-$m$ derivative
$D_m = 2(m+1)u_{m+1}$. The promoted variable $g_m$ (its own ladder mode) is
fixed to the derivative value; because the derivative modes carry no momenta,
$[H, C_m] = 0$ for $C_m = g_m - D_m$ — the gauge condition is a constant of
the motion **by construction**, not what these tests check. They check that
the REMAINING observables are consistent and calculable while it holds.

- **`ns_derivative_variable_physical_observables_1d`** — computes: with the
  Euler fiber $H = K_0 + \{\pi_0, u_0 g_0\}$ (normal-ordered kinetic + the
  promoted form of $u\,\partial_x u$): frozen gradient content; energy
  $\langle H\rangle$ conserved by the unitary solver to machine precision;
  bare and BRST-projected flows giving IDENTICAL physical observables; the
  Ehrenfest equation $d\langle u_0\rangle/dt = \langle i[H,u_0]\rangle =
  2\langle\pi_0\rangle + 4\langle u_0 g_0\rangle = 8\langle u_0\rangle
  \langle u_1\rangle$ (the velocity is advected by its own spatial
  derivative); and the gauge-condition drift being a controlled
  $\propto dt^2$ artifact (2.8e-3 at $dt=0.05$ → 5.7e-5 at $dt=0.025$).
  *Method*: SIRK restarted flows, bare vs BRST-projected, at decreasing
  $dt$. *Asserts*: energy conservation and bare=projected agreement to solver
  precision; the Ehrenfest identity at $t=0$; drift shrinks quadratically.

- **`ns_derivative_variable_physical_observables_2d`** — the same with
  $g_x = 2u_{1,0}$, $g_y = 2u_{0,1}$,
  $H = K_0 + \{\pi_0, u_0(g_x+g_y)\}$: $d\langle u_0\rangle/dt =
  8\langle u_0\rangle(\langle u_1\rangle + \langle u_2\rangle)$.

- **`ns_derivative_variable_higher_hermite_modes`** — the FULL multi-level
  fiber: content $u_1, u_2, u_3$ with promoted $g_0 = 2u_1$, $g_1 = 4u_2$,
  $g_2 = 6u_3$, so the derivative profile $\langle g(x)\rangle =
  \sum_m \langle g_m\rangle H_m(x) = \partial_x\langle u(x)\rangle$ is a
  GENUINE polynomial (a quadratic in $x$, not the constant $2u_1$); the
  pointwise identity holds at every $x$; the promoted composites
  $\langle u_m g_m\rangle = 2(m+1)\langle u_m u_{m+1}\rangle$ match the
  field-only values; the SIRK checks (energy conservation, bare =
  gauge-fixed, drift $\propto dt^2$) extend to the full fiber.

- **`ns_derivative_variable_unphysical_data_inconsistent`** — computes: what
  happens when the promoted variable is NOT set to the derivative value —
  $\langle C_0\rangle \ne 0$ is detected, the physical observable is
  INCONSISTENT ($4\langle u_0 g_0\rangle \ne 8\langle u_0 u_1\rangle$: the
  dynamics the Hamiltonian generates disagrees with the value read off the
  velocity field alone), the violation carries Ω-content, and it is conserved
  (no self-fixing) — gauge fixing is genuinely required, exactly the NS
  pattern.

### 5.7 NS formalization — `ns_validation.rs`

The Fock/SIRK machinery against the Lean-formalization thread
(`../timepiece/CONSOLIDATED_PLAN.md`, NS items): the Eulerian
derivatives-as-fields picture, the affine-fiber hopping structure, the
Hashimoto shift-invert selection theorem, and the BRST divergence constraint.

The derivative variables are **eliminated**, not fixed, in the plan of record (see
the note at §5.6); the **final Hamiltonian** these suites are checked against when
a full-theory or ground-state statement is made is the outer enclosure
$H = \sum_{ij} h_{ij} C_i^\dagger A_j$ of the positive, Fourier-eliminated
one-particle generator $H_{\rm sp} = H_{\rm visc} + H_{\rm advect}$
(`ChapterNsOneBodyDGamma`, `ChapterNsKoopman` in `../timepiece`). The BRST
objects below are the twin's consistency checks of the same datum: the divergence
constraint $\Omega = \sum_j u_{j,j}\,c_j$, its nilpotency and its commutator with
the Hamiltonian.

- **`ns_derivative_fields_constant_of_motion`** — computes:
  $[H, u_{i,j}] = [H, u_{i,jj}] = 0$ **exactly** (derivative modes carry no
  momenta — the block-diagonalisation statement) and
  $\langle u_{i,j}\rangle$ conserved under SIRK evolution. *Asserts*:
  commutator norms $< 10^{-9}$; expectation conserved to solver precision.

- **`ns_affine_fiber_hopping_structure`** — computes: the analytic content of
  the affine fiber $V(u) = \kappa u + c$: exactly the $\pm2$-hopping
  $2\kappa\sqrt{(n+1)(n+2)}$ (advection) plus the $\pm1$-hopping
  $2c\sqrt{n+1}$ (viscous offset), with all other matrix elements zero.
  *Method*: direct matrix-element evaluation of the fiber Hamiltonian.
  *Asserts*: every nonzero element matches the formula; every other element is
  zero.

- **`ns_three_component_vorticity_hopping`** — computes: the 3-component
  affine fiber with an ARBITRARY non-symmetric gradient matrix $A$: the 24
  hopping terms per component; the number-conserving vorticity hopping
  $\langle 1_k|H|1_i\rangle = 2i(A_{ki} - A_{ik})$ whose amplitude is not
  monotone along the shift; and the $\pm2$ pair-creation/annihilation
  hopping. *Asserts*: exact agreement with the closed forms.

- **`ns_sirk_esa_truncation`** — computes: the truncated NS operator via
  SIRK: projected Hamiltonian Hermitian (the finite shadow of essential
  self-adjointness on the finite-mode core), real spectrum bounded below,
  $\langle 0|H|0\rangle = 0$. *Asserts*: Hermiticity, boundedness, vacuum
  rule.

- **`ns_hashimoto_shift_invert_selection`** — computes: the Hashimoto
  shift-invert selection theorem numerically: for a non-real shift $\gamma$
  the resolvent $R = (\gamma I - A)^{-1}$ exists, is bounded by
  $\|R\| \le 1/|\mathrm{Im}\,\gamma|$ (`ChapterHashimotoComplexShifts`),
  satisfies the resolvent identity, and its eigenvalues $1/(\gamma-\lambda_j)$
  recover the NS spectrum — the resolvent determines the operator (the
  selection behind the SIRK algorithm). *Asserts*: the bound, the resolvent
  identity, and the spectral recovery.

- **`ns_unitary_evolution_conservation`** — restarted-Krylov dynamics of the
  interacting NS Hamiltonian: norm, energy, and the derivative-field
  expectation $\langle u_{i,j}\rangle$ conserved (unitarity + Eulerian block
  structure).

- **`ns_brst_projection_physical_subspace`** — computes: the BRST divergence
  constraint $\Omega = \sum_j u_{j,j}\,c_j$: nilpotency $\Omega^2 = 0$
  (first-class), gauge invariance $[H,\Omega] = [H_f,\Omega] = 0$
  (BRST-closed NS and fiber Hamiltonians), the non-invariance of the
  physical subspace under the bare flow (Ω-content of an unphysical
  ghost-carrying state grows) — the reason the projector rides along in the
  solve — and now the **projection itself** on the full charge:
  `project_ghost_free` returns exactly the ghost-free part
  ($\Omega(Pw) = 0$ identically, $P^2 = P$, residual `0.0` against the
  expected state), while `project_physical`'s CG route on the same state
  returns `BrstNotConverged` — the unbounded Gauss generator, not a budget
  (see §5.19).

### 5.8 Precision QED constants — `qed_precision.rs`

Published QED numbers vs measured values (no Fock machinery — the constants
plumbing). Constants: $\alpha = 1/137.035999084$, $m_e c^2 = 0.51099895000$
MeV, Ry $= 13.605693122994$ eV, $h = 4.135667696\times10^{-15}$ eV·s,
$\hbar = 6.582119569\times10^{-16}$ eV·s, $c = 299792458$ m/s.

- **`qed_electron_anomalous_moment_g_minus_2`** — computes: the Schwinger term
  $\alpha/2\pi$; the two-loop prediction
  $a_e = \frac{\alpha}{2\pi} + \left(\frac{\alpha}{\pi}\right)^2 A_2$ with
  $A_2 = -0.32847896557919378$; and $A_2$ extracted back from CODATA
  $a_e = 0.00115965218059$. *Asserts*: Schwinger to 0.2% (leading order);
  two-loop to $3\times10^{-5}$ (the residual is the $O(\alpha^3)$
  contribution); derived $A_2$ to 1%.

- **`qed_compton_kinematics_and_thomson_limit`** — computes: the Compton
  wavelength $\lambda_C = h/mc = 2.42631023867$ pm; the shift
  $\Delta\lambda = \lambda_C(1-\cos\theta)$; the Cs-137 662 keV backscatter
  peak $E' = E/(1 + (E/mc^2)(1-\cos\theta)) = 184$ keV at 180°; the Thomson
  cross-section $\sigma_T = \frac{8\pi}{3}r_e^2$ with
  $r_e = \alpha\hbar c/mc^2$; and the Klein–Nishina limits (→ Thomson as
  $\varepsilon\to0$, → $\frac{\pi r_e^2}{\varepsilon}(\ln 2\varepsilon +
  \tfrac12)$ as $\varepsilon\to\infty$). *Asserts*: $10^{-6}$ on $\lambda_C$
  and $r_e$; $10^{-4}$ on $\sigma_T$; 0.5% on the backscatter peak; 1.2%/2%
  on the KN limits.

- **`qed_positronium_spectrum_and_lifetimes`** — computes: ground binding
  $E = -\mathrm{Ry}/2 = -6.80$ eV (reduced mass $m_e/2$); hyperfine splitting
  $\nu = \frac{7}{12}\alpha^4 mc^2/h = 204.4$ GHz vs measured 203.392 GHz
  (the $-0.5\%$ shift is radiative/recoil corrections); para-Ps lifetime
  $\tau = 2\hbar/\alpha^5 mc^2 = 124.5$ ps vs 125.14 ps; ortho-Ps
  $\tau = \hbar/(\frac{2(\pi^2-9)}{9\pi}\alpha^6 mc^2) = 138.7$ ns, with the
  $O(\alpha)$ correction $\times(1 + 10.286\,\alpha/\pi)$ → 142.0 ns vs the
  measured 142.05 ns. *Asserts*: 0.1% on $E$; 1% on HFS and para; 3%
  (leading) / 1% (corrected) on ortho.

- **`qed_uehling_vacuum_polarization_component`** — computes:
  $\Delta E_{\rm VP}(nS) = -\frac{4}{15}\frac{\alpha}{\pi}\frac{(Z\alpha)^4
  mc^2}{n^3}$: for hydrogen $Z=1, n=2$, $\Delta\nu = -27.1$ MHz — the
  published VP component of the 2S Lamb shift (self-energy +1085 MHz; the sum
  with relativistic corrections is the 1057.8 MHz total). *Asserts*: 2%.

- **`qed_hydrogen_lamb_shift_bethe_estimate`** — computes: Bethe's 1947
  non-relativistic self-energy
  $\Delta E_n = \frac{8}{3\pi}\frac{\alpha^3}{n^3}\,\mathrm{Ry}\,
  \ln(mc^2/\bar\varepsilon)$ with the Bethe average $\bar\varepsilon =
  16.6\,\mathrm{Ry}$: 2S → 1048 MHz vs 1057.845 MHz measured; the $1/n^3$
  scaling gives the 3S shift ~310 MHz. *Asserts*: 2% on both.

- **`qed_hydrogen_fine_structure_and_rydberg_spectrum`** — computes: the
  Rydberg ladder $E_n = -\mathrm{Ry}/n^2$ (1S–2S $= \tfrac34\mathrm{Ry} =
  10.2043$ eV) and the Dirac fine-structure splitting
  $\Delta E(2P_{3/2}-2P_{1/2}) = \alpha^2\mathrm{Ry}/16 = 10.95$ GHz vs
  measured 10.969 GHz (the $2S_{1/2}-2P_{1/2}$ degeneracy Dirac theory
  predicts is the one QED breaks with the 1057.8 MHz Lamb shift). *Asserts*:
  $10^{-3}$ eV on the ladder; 1% on the splitting.

- **`qed_casimir_energy_and_force`** — computes: the zeta-regularized sums
  $\sum n\,e^{-\delta n} - 1/\delta^2 \to \zeta(-1) = -1/12$ and
  $\sum n^3 e^{-\delta n} - 6/\delta^4 \to \zeta(-3) = 1/120$ (smooth-cutoff
  regularization); the published $E/A = -\pi^2\hbar c/720d^3$ and
  $F/A = -\pi^2\hbar c/240d^4$ — at $d = 1\,\mu$m, $F = -1.30$ mN/m²
  (Lamoreaux 1997, 5%); the derivative identity $F = 3E/d$ (from $E\propto
  d^{-3}$: 3/720 = 1/240 exactly); and the 1D scalar cavity
  $E = -\pi\hbar c/24d$. *Method*: direct finite sums (200k terms) with the
  cutoff subtraction; closed forms. *Asserts*: $10^{-3}$ on the zeta values;
  1% on the force/energy; $10^{-12}$ on the derivative identity.

- **`qed_blackbody_photon_gas_planck_spectrum`** — computes: the photon-gas
  internal-energy integral $\int_0^\infty \frac{x^3}{e^x-1}dx = \pi^4/15$
  (Simpson quadrature, 2M points, $x \in [0,60]$); the Stefan–Boltzmann
  constant $\sigma = \pi^2 k^4/60\hbar^3 c^2 = 5.670374419\times10^{-8}$
  W/m²K⁴; Wien's displacement law — the frequency root of
  $x = 3(1-e^{-x})$ (2.821439) and the wavelength root of
  $x = 5(1-e^{-x})$ (4.965114) giving $\lambda_{\max}T = hc/4.965114\,k =
  2.897771955\times10^{-3}$ m·K, both roots found by fixed-point iteration;
  and the photon number coefficient $2\zeta(3)/\pi^2 = 0.24357$.
  *Asserts*: $10^{-4}$ on the integral; $10^{-6}$ on $\sigma$; $10^{-5}$ on
  the Wien constants; $10^{-3}$ on the number coefficient.

### 5.9 QED as abelian Yang–Mills — `qed_abelian_reduction.rs`

Makes precise that QED is the $U(1)$ specialization of QYM ($n_{\rm colors} =
1$, $f_{abc} = 0$): the full Weyl-gauge QYM Hamiltonian
$H = -\tfrac12\sum\pi^2 - \tfrac12\sum B^2$,
$B_{ia} = \varepsilon_{ijk}(\partial_j A_k^a + \tfrac12 g f_{abc} A_j^b A_k^c)$
reduces to free Maxwell $B_i = (\nabla\times A)_i$; on a transverse mode
$\tfrac12\pi^2 + \tfrac12\omega^2 A^2$ is the oscillator whose normal-ordered
second quantization is exactly `qed_free_photon`.

- **`qed_free_photon_is_normal_ordered_abelian_qym_free_sector`** — computes:
  the exact operator identities
  $2\cdot\texttt{qed\_free\_photon}(1) + I = \tfrac12\pi^2 + \tfrac12 A^2$
  (unit frequency, zero-point stripped) and the general-$\omega$ identity
  $\tfrac12\pi^2 + \tfrac12\omega^2 A^2 =
  \frac{1+\omega^2}{\omega}\,\texttt{qed\_free\_photon}(\omega) +
  \tfrac12(1+\omega^2)I + \tfrac12(\omega^2-1)(a^2 + a^{\dagger 2})$; plus the
  photon ladder $\{0, \omega, 2\omega\}$. *Method*: operator matrix elements
  on a truncated Fock basis. *Asserts*: $10^{-9}$.

- **`abelian_specialization_of_full_qym_is_free_maxwell`** — computes: the
  SAME QYM builder with $n_{\rm colors}=1$, $g=0$ produces only quadratic
  terms (no $A^3$/$A^4$) and equals an independently built Maxwell
  Hamiltonian $-\tfrac12\sum\pi^2 - \tfrac12\sum(\nabla\times A)^2$ exactly on
  the truncated Fock space. *Asserts*: matrix equality to $10^{-9}$.

- **`qed_free_photon_coherent_phase_rotation`** — computes: free-photon
  dynamics — each Fock component rotates by $e^{-i\omega nt}$; the overlap
  $|\langle\psi_0|\psi(t)\rangle|^2 = |1 + e^{-i\omega t} + e^{-2i\omega
  t}|^2/9$ checked at the half-period, the anti-period and the revival.
  *Method*: closed-form phase factors vs SIRK evolution. *Asserts*: exact.

- **`qed_static_charge_displaced_oscillator_exact_ground`** — computes: the
  QED matter coupling (the abelian analogue of the QYM interaction) is the
  linear $A\cdot J$ term $g(B^\dagger + B)$; the model is an exactly solvable
  displaced oscillator with ground state $-g^2/\omega$, reproduced by SIRK.
  *Asserts*: high precision on the ground Ritz value.

- **`qym_abelian_two_mode_two_photon_sector_exact_quadratic_form`** —
  computes: the two-mode abelian gauge-fixed Hamiltonian
  `qcd_ym_hamiltonian(0)` (Cadabra-derived $h = \tfrac12\pi^2 +
  \tfrac12 B^2$, $B = A_0 - A_1$) is exactly the quadratic boson form
  $N_0+N_1 + \tfrac12(a^{\dagger 2}+a^2 \text{ per field mode}) -
  (a_0^\dagger a_1^\dagger + a_0^\dagger a_1 + a_1^\dagger a_0 + a_0 a_1) +
  (N_2-\tfrac12(a_2^{\dagger 2}+a_2^2)) + (N_3-\tfrac12(a_3^{\dagger
  2}+a_3^2))$ over the four Weyl-gauge ladder modes — verified as an exact
  matrix identity against the Cadabra builder. The $B^2$ cross-term carries
  the photon-**pair** operators: $\langle\mathrm{vac}|H|1,1\rangle = -1$
  exactly (pair creation/annihilation — vacuum squeezing). SIRK (unit-norm
  frame) resolves the coupled two-photon sector from $|1,1\rangle$: the
  lowest Ritz value is negative and converges down toward the analytic
  continuum floor $-2$ as $m$ grows ($-1.547$, $-1.618$ at $m = 10, 12$),
  and the coincidence flow conserves norm and energy. *Asserts*: matrix
  identity and pair matrix element to $10^{-9}$; Ritz negative, above $-2$,
  monotone in $m$; norm/energy to $10^{-6}$.

- **`qym_abelian_vacuum_polarization_one_loop_vs_sirk`** — computes: the
  vacuum-polarization structure of the abelian gauge-fixed Hamiltonian on
  the Cadabra builder itself. The one-loop shift
  $\delta E^{(2)} = \sum_n |\langle n|H|\mathrm{vac}\rangle|^2 /
  (E_{\rm vac} - E_n)$ over the five double-quanta intermediate states is
  $-\tfrac32$ exactly (the photon-pair analogue of the published
  $\sum c^2/(\omega - E_p - E'_p)$ benchmark that `qed_pair_production`
  checks — pair creation from the field strength, here of photon pairs).
  SIRK–Hashimoto on the full gauge-fixed $H$ reproduces the one-loop value
  at moderate Krylov depth ($-1.566$ at $m=8$, within $0.1$) and, being
  exact, converges monotonically DOWN toward the analytic continuum floor
  $-2$ ($-1.566 \to -1.640 \to -1.692 \to -1.731$ at $m = 8..14$) — the
  same perturbative-match + non-perturbative-departure structure the
  $\gamma \leftrightarrow e^+e^-$ test measures. *Asserts*: one-loop sum
  $= -\tfrac32$ to $10^{-9}$; $|E(m{=}8) - \delta E^{(2)}| < 0.1$;
  monotone decrease in $m$; $E(m{=}14) < \delta E^{(2)} - 0.1$ and
  $> -2.01$.

### 5.9a QED live exact certificate — `qed_live_certificate.rs`

Deterministic exact export for the QED Lean live certificate
(`BookProof/Qed/ChapterQedLiveCert.lean`), using dyadic rationals and exact
decimal output, with no trusted `f64`:

- **`qed_free_photon_energy_interval_is_exact_and_deterministic`** — exports the
  free-photon energy interval for `p_k = (k+1)/2`: `ω₀ = 1/2`, `ω₁ = 1`,
  `ω₂ = 3/2`, interval `[1/2, 3/2]`. Writes
  `docs/fixtures/qed_photon_energy_v1.json` (SHA-256
  `68bede68a4488379b5cdcf565503d090270a72f4fb63d7073a1bd0dfc046873f`).
  *Asserts*: exact dyadic mantissas/exponents, ordering, deterministic
  one-line output. This is a finite energy interval, not a physical photon gap.
- **`qed_live_cell_is_abelian_and_closes_the_exact_seam`** — the abelian
  `g = 0` two-mode Weyl-gauge cell `H = ½p₀² + ½p₁² + ½(A₀ − A₁)²` on
  `n₀ + n₁ ≤ 2`, `m = 3`, is Hermitian and its exact seam bounds close
  `0 ≤ eps < mu ≤ dmin − rmax`.
- **`qed_live_cell_export_is_deterministic_and_printed`** — deterministic export
  to `docs/fixtures/qed_live_cert_g0n2.json` (SHA-256
  `7209c3c3e72fff77a4970076cba91900f1aaac4b548aa9396aaba8ed901f25cc`).
- **`qed_dynamic_fibre_certificate_is_exact_and_transcribable`** and
  **`qed_dynamic_static_charge_certificate_is_exact_and_transcribable`** —
  continuous `QedMomCont` dynamic payloads (`C = 8, m = 4`, 294 states, and the
  displaced static charge, 441 states). Both tests check
  `|p_sirk - p_exact| <= duhamel_bound` against dense exact-window evolution
  (`DN9`), and the exported interval contains that exact probability.

### 5.10 Special relativity & nuclear — `sr_nuclear_validation.rs`

- **`sr_mass_energy_anchors`** — computes: PDG rest energies $m_e c^2 =
  0.511$ MeV, $m_\mu c^2 = 105.658$ MeV, $m_p c^2 = 938.272$ MeV,
  $1\,\mathrm{u}\,c^2 = 931.494$ MeV. *Method*: closed form. *Asserts*:
  published values.

- **`sr_two_body_decay_kinematics`** — computes: the exact two-body decay
  momentum $|p_\mu| = \frac{m_\pi^2 - m_\mu^2}{2m_\pi} = 29.788$ MeV/c
  ($\pi^+\to\mu^+\nu$, the PDG value) and $\pi^0\to\gamma\gamma$ giving
  exactly $m_{\pi^0}/2 = 67.488$ MeV per photon. *Asserts*: published values.

- **`sr_breit_wheeler_and_gzk_thresholds`** — computes: the $\gamma\gamma\to
  e^+e^-$ head-on threshold $2m_e c^2 = 1.022$ MeV; with a soft CMB photon
  ($\varepsilon \approx kT_{\rm CMB}$) the high-energy threshold
  $(m_e c^2)^2/\varepsilon$; the $p+\gamma\to\Delta(1232)$ GZK threshold
  landing in the published $\sim10^{20}$ eV attenuation window. *Asserts*:
  the published windows.

- **`sr_cosmic_ray_muon_survival_frisch_smith`** — computes: the Frisch–Smith
  contrast — without time dilation a 4 GeV muon survives 15 km of atmosphere
  at the $e^{-23}$ level; with dilation ($\gamma \approx 38$) it arrives at
  the ~0.3 level. *Method*: relativistic decay-law evaluation. *Asserts*: the
  contrast ratio ($>10^9$).

- **`sr_lhc_dipole_field_and_revolution_frequency`** — computes:
  $B = pc/(q\rho)$ for a 7 TeV proton on $\rho = 2804$ m gives 8.33 T (the
  LHC design field) and $f_{\rm rev} = c/C = 11245$ Hz. *Bug caught here*: the
  charge in $B = pc/(q\rho)$ cancels — $p = E/c$ already carries it; an extra
  $q$ gave $10^{-18}$ instead of 8.33 T. *Asserts*: published values.

- **`nuc_semf_binding_per_nucleon_peak_near_iron`** — computes: the
  Weizsäcker mass formula's volume/surface/Coulomb/symmetry competition puts
  the peak of $B/A$ in the iron group ($A\in[50,70]$) and drives heavy nuclei
  toward fission ($B/A$ falling by $A\approx240$). *Asserts*: the qualitative
  content (robust to coefficient choices).

- **`nuc_q_values_from_atomic_masses`** — computes: deuteron binding from
  atomic masses $^2\mathrm{H} - \mathrm{H} - n = 2.224566$ MeV (measured);
  neutron $\beta$-decay $Q = 0.782$ MeV; tritium endpoint 18.6 keV (KATRIN).
  *Asserts*: published values.

### 5.11 Astro, plasma, metrology — `astro_plasma_validation.rs`

- **`astro_black_hole_anchors`** — computes: Hawking temperature of a
  solar-mass black hole $T_H = \hbar c^3/8\pi GMk = 6.17\times10^{-8}$ K;
  Schwarzschild radii (Sun 2.953 km, Sgr A* 1.27e10 m); ISCO GW frequency
  4397 Hz per solar mass (the LIGO ringdown scale). *Asserts*: published
  values (derived-constants class).

- **`astro_chandrasekhar_mass_from_constants`** — computes:
  $M_{\rm Ch} = \frac{\pi(\hbar c/G)^{3/2}}{(\mu_e m_p)^2}$ with
  $\mu_e = 2$: 1.44 $M_\odot$ — the white-dwarf limit. *Asserts*: $10^{-3}$
  relative.

- **`astro_eddington_luminosity_solar_mass`** — computes:
  $L_{\rm Edd} = 4\pi GM m_p c/\sigma_T = 1.26\times10^{31}$ W per $M_\odot$
  from $G$, $m_p$, $c$ and the Thomson cross-section alone (*needs the
  electron radius* — a caught bug). *Asserts*: published value.

- **`astro_critical_density_and_baryons_planck2018`** — computes:
  $\rho_c = 3H_0^2/8\pi G$ at $H_0 = 67.66$ km/s/Mpc gives
  $8.5\times10^{-27}$ kg/m³; $\Omega_b\rho_c \approx 0.049\rho_c$ matches the
  BBN baryon density. *Asserts*: published values.

- **`astro_cmb_photon_gas_numbers`** — computes: at $T = 2.7255$ K,
  $n_\gamma \approx 411$ cm⁻³ and $u = 4.17\times10^{-14}$ J/m³
  $\approx 0.26$ eV/cm³. *Asserts*: the measured CMB thermal content.

- **`plasma_ionosphere_frequency_and_debye_length`** — computes:
  $f_p = \frac{1}{2\pi}\sqrt{ne^2/\varepsilon_0 m_e} = 8.98$ MHz for
  $n = 10^{12}$ m⁻³; $\lambda_D$ from two independent expressions must agree
  to $10^{-12}$ and sits in the mm range. *Asserts*: two-route agreement
  (solver cross-check class).

- **`plasma_alfven_speed_solar_wind`** — computes:
  $v_A = B/\sqrt{\mu_0\rho}$ with $B = 5$ nT, $n = 5$ cm⁻³: ~48 km/s — the
  measured solar-wind Alfvén speed scale. *Asserts*: the published band.

- **`si_quantum_metrology_triangle`** — computes: $R_K = h/e^2 =
  25812.80745\,\Omega$, $K_J = 2e/h = 483597.8484$ GHz/V,
  $\Phi_0 = h/2e = 2.067833848\times10^{-15}$ Wb — exact by SI definition —
  and $K_J\cdot R_K = 2/e$ closes the metrology triangle. *Asserts*:
  $10^{-12}$ (exact class).

- **`bcs_weak_coupling_gap_ratio`** — computes: $\Delta/k_BT_c = 1.764$
  (BCS), i.e. $2\Delta(0)/k_BT_c = 3.53$, the universal weak-coupling
  tunneling value. *Asserts*: published value.

- **`inspiral_chirp_ode_matches_closed_form`** — computes: the Peters chirp
  $df/dt$ integrated by RK4 against the closed-form coalescence time —
  agreement to $<10^{-4}$ across a decade in $f$; the $\mathcal M^{-5/3}$
  scaling exponent verified numerically; and the GW150914-scale system
  ($\mathcal M = 30\,M_\odot$) sweeping the LIGO band 35 → 150 Hz in the
  published sub-second-to-few-seconds regime. *Asserts*: integrator
  cross-check class.

### 5.12 Electromagnetism & optics — `em_optics_validation.rs`

- **`em_cyclotron_frequencies`** — computes: $f = qB/2\pi m$ at 1 T: proton
  15.245 MHz, electron 27.992 GHz (ESR/NMR calibration anchors). *Asserts*:
  published values.

- **`em_waveguide_brewster_critical_skin`** — computes: WR-90 TE₁₀ cutoff
  6.557 GHz ($f_c = c/2a$); Brewster angle 56.31° and critical angle 41.81°
  for $n = 1.5$ glass; Cu skin depth 9.3 mm at 50 Hz
  ($\delta = \sqrt{2/\mu_0\sigma\omega}$). *Asserts*: published/engineering
  values.

- **`em_dipole_radiation_resistance`** — computes: the short-dipole
  $80\pi^2(l/\lambda)^2$ and the thin half-wave dipole's exact 73.129 Ω.
  *Asserts*: exact class.

- **`em_rayleigh_blue_sky_ratio`** — computes: the $\lambda^{-4}$ law:
  $(650/450)^4 \approx 4.35$ — why the sky is blue. *Asserts*: exact.

- **`em_larmor_collapse_of_classical_hydrogen`** — computes: integrating
  $dr/dt = -\frac{e^4 k}{3\pi\varepsilon_0 c^3 m^2 r^2}$ from $r = a_0$ gives
  $\tau \approx 1.6\times10^{-11}$ s — the classical Rutherford atom spirals
  into the nucleus in tens of picoseconds (the published textbook value that
  forced quantum mechanics). *Method*: ODE integration (closed-form
  integral). *Asserts*: the published collapse time.

### 5.13 Statistical mechanics — `statmech_validation.rs`

- **`sm_maxwell_speed_identities`** — computes: the exact
  Maxwell–Boltzmann ratios $v_{\rm rms} : \langle v\rangle : v_p = \sqrt3 :
  \sqrt{8/\pi} : \sqrt2$. *Asserts*: exact class.

- **`sm_gas_constant_identity`** — computes: $R = N_A k_B$ (exact SI closure)
  and the STP molar volume 22.414 L. *Asserts*: exact.

- **`sm_sackur_tetrode_argon_stp`** — computes: the absolute entropy of argon
  at STP via Sackur–Tetrode: theory ≈ 153 J/(mol·K) vs the measured
  $154.8 \pm 0.2$ — quantum indistinguishability measured on a bench.
  *Asserts*: inside the measured band (experimental class).

- **`sm_bec_ideal_gas_helium`** — computes: ideal-gas $T_c$ for $^4$He at
  saturated-vapour density ($\rho = 145$ kg/m³): 3.1 K — the interacting
  liquid condenses at the $\lambda$-point 2.17 K (interactions lower it — the
  published contrast). *Asserts*: both temperatures.

- **`sm_vdw_critical_universality`** — computes: the vdW critical point by
  Newton root-finding on the combined stationarity condition
  $\frac{2}{v-b} = \frac{3}{v}$ (obtained by dividing $\partial p/\partial
  v = 0$ by $\partial^2 p/\partial v^2 = 0$), recovering $P_cV_c/RT_c = 3/8$
  for arbitrary $a, b$ — the law of corresponding states. *Bug caught here*:
  the original double-Newton solve was ill-conditioned to NaN and replaced.
  *Asserts*: 3/8 to solver precision.

- **`sm_photon_gas_pressure_and_adiabatic_indices`** — computes: photon gas
  $p = u/3$; $\gamma = 5/3$ monatomic and $7/5$ rigid diatomic. *Asserts*:
  exact.

### 5.14 Classical dynamics — `classical_dynamics_validation.rs`

- **`dyn_foucault_pantheon_rate`** — computes:
  $\Omega = 360^\circ\sin(\text{lat})/T_{\rm sidereal}$ at the Panthéon's
  latitude: ≈11.3°/h — the measured precession of the 1851 pendulum.
  *Asserts*: published value (after fixing a units slip in the Gaussian year
  — 365.2568983 **days**, not seconds).

- **`dyn_kepler_third_law_planets`** — computes: $T = 2\pi\sqrt{a^3/GM_\odot}$
  reproducing the sidereal years of Earth/Mars/Jupiter. *Asserts*: published
  periods.

- **`dyn_escape_and_circular_velocity_earth`** — computes: 11.19 km/s escape,
  7.91 km/s circular, ratio exactly $\sqrt2$. *Asserts*: exact ratio.

- **`dyn_roche_limit_moon`** — computes: $d = 2.44R(\rho_\oplus/\rho_\text{Moon})^{1/3}
  \approx 18{,}400$ km. *Asserts*: published value.

- **`dyn_pendulum_finite_amplitude_series_vs_rk4`** — computes: the series
  $T/T_0 = 1 + \theta_0^2/16 + 11\theta_0^4/3072 + \cdots$ against a direct
  RK4 integration of $\ddot\theta = -\sin\theta$: agreement $<10^{-5}$ at
  $\theta_0 = 0.5$ rad. *Method*: series vs integrator cross-check (the time
  window must exceed one period — the first version failed because it
  didn't). *Asserts*: $<10^{-5}$.

- **`sr_doppler_z_one_is_beta_three_fifths`** — computes: $z = 1 \iff
  \beta = 3/5$ exactly (relativistic Doppler). *Asserts*: exact.

- **`gw150914_chirp_mass_combination`** — computes:
  $\mathcal M = (m_1m_2)^{3/5}/(m_1+m_2)^{1/5}$ for (36, 29) $M_\odot$:
  ≈ 28.1 $M_\odot$ — the LIGO source-frame chirp mass. *Asserts*: published
  value.

### 5.15 Weak interactions & neutrinos — `weak_neutrino_validation.rs`

- **`weak_muon_lifetime_from_gf`** — computes: the tree-level lifetime
  $\tau = \frac{192\pi^3\hbar}{G_F^2 m_\mu^5 c^4} = 2.199\,\mu$s vs the
  measured 2.1969811 µs — the tree value is UNDER the measured one because
  the measured $G_F$ absorbs loop corrections (the direction itself is
  asserted). *Asserts*: the published value and the direction.

- **`neutrino_atmospheric_first_maximum`** — computes: the Super-K
  disappearance band — first oscillation maximum at $L/E \approx 495$
  km/GeV for $|\Delta m^2_{23}| = 2.5\times10^{-3}$ eV². *Asserts*: the
  published band.

- **`neutrino_reactor_and_theta13`** — computes: KamLAND's baseline sits
  beyond the first maximum (deep-suppression lobe), and at its own first
  maximum the $\theta_{13}$ survival is exactly
  $1 - \sin^2(2\theta_{13}) \approx 0.915$ (the Daya Bay value). *Asserts*:
  the published windows.

### 5.16 Coupled-oscillator SIRK machinery — `coupled_oscillator_sirk.rs`

The exactly-solvable models that pin the SIRK machinery itself.

- **`sirk_beamsplitter_spectrum_exact`** — computes: the two-mode
  beamsplitter $H = \omega(N_0+N_1) + J(a_0^\dagger a_1 + a_1^\dagger a_0)$:
  the number-conserving one-photon sector $\{|10\rangle, |01\rangle\}$ has
  the exact spectrum $\{\omega-J, \omega+J\}$; the SIRK Ritz values reproduce
  both to solver precision and the projected $H$ is Hermitian. *Asserts*:
  solver precision.

- **`sirk_beamsplitter_swap_dynamics`** — computes: a photon injected in mode
  0 swaps into mode 1 as $P(t) = \sin^2(Jt)$: $\langle N_1\rangle = 1/2$ at
  $Jt = \pi/4$ and complete swap at $Jt = \pi/2$ (restarted-Krylov unitary
  evolution, norm conserved). *Asserts*: the swap curve.

- **`sirk_displaced_oscillator_exact_shift`** — computes: the displaced
  oscillator realized as the **Cadabra-derived QED gauge-fixed sector**
  (`docs/yang_mills_hamiltonian.cdb`, abelian $h = \tfrac12\pi^2
  + \tfrac12 B^2$ with the static-charge $A\cdot J$ coupling,
  `qed_static_charge_interaction`): $H = kN + g(B^\dagger+B)$ has the exact
  spectrum $E_n = kn - g^2/k$; the SIRK ground energy is $-g^2/k$ and every
  resolved Ritz value sits on an exact level (solver-enforced via
  `resolved_ritz_values`). *Asserts*: solver precision.

### 5.17 The gauge-fixed program suites — `gauge_fixed_program_validation.rs`

Ten SIRK tests confined to the research program proper — the 3D gauge-fixed
Hamiltonians of NS / QYM / QED / QG(R²), `gauge_fixed_program_validation.rs`:

- **`qg_scalaron_quartic_selfinteraction_pt_vs_sirk`** — computes:
  $V(\phi) = \tfrac12 m^2\phi^2 + \lambda\phi^4$: the CAS-normal-ordered
  $:x^4:/4$ term shifts $E_n$ by $\frac{3\lambda}{2}n(n-1)$ EXACTLY at
  $O(\lambda)$ — the vacuum and one-scalaron levels stay put (the nested-Fock
  vacuum rule, to ALL orders), the second gap moves by $3\lambda$; a measured
  genuine $O(\lambda^2)$ shift ($+0.0997$ at $\lambda = 0.05$) on $E_2$;
  parity superselection ($:x^4:$ has $\Delta n$ even); large-$\lambda$
  DEPARTS from perturbation theory (non-perturbative SIRK). *Method*: SIRK
  spectra vs the perturbation formula.

- **`qg_scalaron_dispersion_band_light_limit`** — computes: the massive KG
  band $\omega(k) = \sqrt{k^2+m^2}$ resolved from ONE multi-rung window:
  $k\to0$ gap $= m$; $\omega/k < 1$ rising monotonically toward $c$
  (subluminal scalaron — the causal statement is the GROUP velocity).

- **`qg_densitized_hyperbolic_evolution_conserves`** — computes: the flat
  d'Alembertian $H_0 = \frac{1}{16}\Delta_{\mathcal S} - \frac{1}{24}
  \partial_y^2$ (ESA by Strichartz) evolved unitarily through an INDEFINITE
  spectrum: Hermitian projection, norm + energy conservation. *Asserts*:
  conservation to solver precision.

- **`qg_tegr_kinetic_bounded_below_positive_gaps`** — computes: the TEGR
  $\mathcal S$-sector kinetic: rank saturation (~6), normal-ordered ground 0,
  positive excitation gaps (the ESA boundedness statement).

- **`qym_gauss_law_conserved_by_flow`** — computes: the abelian Gauss
  generator $D = N_2 - N_3$ commutes with $H$; a charge-carrying start keeps
  its $D$-sector through the SIRK flow (with AND without mid-sequence BRST
  projection), and a wrong-charge component is NOT mixed in — charge
  superselection as a solver-level observable.

- **`qym_spectrum_even_in_g`** — computes: $B(g)^2$ spectra at $+g$ and $-g$
  coincide ($A^1 \to -A^1$ reparametrization) at finite coupling.

- **`qym_interacting_real_bounded_positive_gaps`** — computes: at $g\ne0$ the
  cubic/quartic magnetic terms keep the projected Hamiltonian Hermitian,
  bounded below (normal-ordered vacuum 0) with positive gaps — positivity
  enters only via the constraint projection (the bare truncated kinetic
  $-\tfrac12:\pi^2:$ is INDEFINITE — book.tex convention).

- **`qed_multimode_energy_additivity_resolved_band`** — computes: the free
  photon field over four modes: ONE window resolves the whole band
  $\{\omega_i\}$; two-quanta additivity holds in the SAME mode ($2\omega$) and
  across modes ($\omega_i + \omega_j$).

- **`ns_full_efold_laminar_decay_single_shot`** — computes: the Newtonian
  decay $du/dt = -\nu k^2 u$ reproduced over a FULL e-folding by ONE deep
  window (theory-native: one finite $T$, convergence in $m$ alone; raw-SI
  stiffness would demand restarts — the engineering path remains available).

- **`ns_advective_energy_norm_conservation`** — computes: 2D advection fiber:
  unitarity and $\langle H\rangle$ conservation through the restarted flow.

Framework gotchas encoded (details in AGENTS.md S40): distinct inner
occupations of one universe MERGE under `scale_and_add` (sector superpositions
must keep separate universes); eigenstate starts collapse the Krylov rank; the
truncated gauge-fixed kinetic is indefinite.

### 5.18 SIRK dynamics across sectors — `sirk_dynamics_validation.rs`

Observables measured from the UNITARY FLOW rather than spectra:

- **`qg_scalaron_beat_note_group_velocity`** — computes: a two-momentum
  scalaron superposition oscillates at the beat frequency
  $\Delta\omega = \omega(k') - \omega(k)$; the measured $\Delta\omega/\Delta k$
  IS the group velocity, verified subluminal and equal to $k/\omega$ (the
  dynamics-level version of the band test). The observable is inter-sector
  COHERENCE via a transfer operator (populations are frozen under a diagonal
  band Hamiltonian — a recurring trap).

- **`qg_graviton_vs_scalaron_speed_split`** — computes: same-$k$ graviton and
  scalaron Ritz values from one window each: massless $\omega = k$ vs massive
  $\sqrt{k^2+m^2}$ — the GW170817-vs-scalaron contrast inside one framework.

- **`qym_gap_stiffening_with_coupling`** — computes: the resolved abelian QYM
  gap grows monotonically with $g$: the positive-definite $\tfrac12 B^2$
  magnetic self-interaction repels levels upward — the nonperturbative
  signature of the $g^2 A^4$ term.

- **`ns_combined_decay_advection_rate`** — computes: a fiber with BOTH
  diagonal $\kappa$ (viscous) and off-diagonal advection: norm conserved,
  $\langle H\rangle$ decays at the analytic viscous rate for an eigenmode
  start; the advected pair backfeeds into the viscous sector by $t\approx1$
  (full-window factorization is NOT claimed — the fiber is one coupled
  system).

- **`qed_jc_detuned_dressed_oscillation`** — computes: Jaynes–Cummings at
  detuning $\delta$: $P_e(t)$ oscillates at the exact dressed frequency
  $\Omega = \sqrt{4g^2 + \delta^2}$ measured from the flow against the closed
  form.

### 5.19 Constraints & superselection — `brst_constraint_validation.rs`

- **`qym_abelian_brst_nilpotent_and_invariant`** — computes: the first abelian
  YM BRST charge in the repo, $\Omega = P\cdot b_{\rm ghost}$ (the ghost
  *lowering*; the raise only under a filled-sea convention, so $\Omega$
  vanishes identically on ghost-free states by construction), on ghost-carrying
  probes: $\Omega^2 = 0$ (nilpotent by Pauli), and $[H(g=0), \Omega] = 0$ as
  an **operator** — $\|H\Omega\psi\| = 4.472135955$, $\|\Omega H\psi\| =
  4.472135955$, $\|[H,\Omega]\psi\| = 0$ — because $B = A_0 - A_1$ is the
  difference and $P = \sum \Pi$ the sum of the two momenta, so
  $[B, P] = i - i = 0$. The earlier form of this check was
  $i\langle\psi|[H,\Omega]|\psi\rangle$, which is zero for every state
  regardless of the commutator ($\Omega$ flips ghost number, $H$ conserves
  it), so it could not fail.

- **`qym_brst_projection_is_identity_on_ker_q`** — computes: what the
  mid-sequence projection actually does. On the ghost-free flow
  $Q = P\cdot b$ is *exactly* zero ($\|Qw\| = 0$), so `project_physical`
  short-circuits and returns its input bit-for-bit ($\|Pw - w\| = 0$); the
  projected and unprojected solves agree because the switch never fires, which
  is plumbing, not a theorem. Off $\ker Q$ — a ghost-carrying state with
  $\|Qw\| = 2.0$ — the *normal-equation* solve does **not** converge:
  `BrstNotConverged { residual: 0.3904082323117846 }` at `brst_tol = 1e-10`
  and 50 CG iterations. That is not a singularity and not a budget: instrumented
  CG gives $\|Q(Pw)\|$ falling $1.388 \to 0.306$ over 115 iterations (algebraic,
  not geometric) while the iterate's support grows $3 \to 9861$ components, and
  the structure explains it — $\Omega = A\cdot c$ with $A = \sum_m i(a^\dagger_m
  - a_m) = \sum_m p_m$ the total momentum, so $\Omega\Omega^\dagger = -A^2
  \otimes P_0$ has continuous spectrum and the solve chases $A^{-1}c\,w$, which
  has no Fock-space representation. The projector's **answer** is trivial
  ($A$ cancels: $Pw = w - c^\dagger c\,w$), and `project_ghost_free` computes
  it exactly in $O(\mathrm{len}\,w)$ — asserted here: $\Omega(Pw) = 0$
  identically, $P^2 = P$, and the ghost-carrying probe projects to exactly
  zero. The precondition — each bosonic co-factor $A_g$ injective — is now
  **checked** per charge rather than assumed (`cofactor_is_injective`): it is
  proved for a constant plus a Hermitian (or anti-Hermitian) degree-1 ladder
  combination, which is by a metaplectic rotation a constant plus a multiple
  of one quadrature $x$, and $c + \mu x$ has no $L^2$ kernel. Both charges that
  need the path pass ($\sum_m \pi_m$ for YM, the real $\sum_k A_{jk}u_k$ for
  NS); a co-factor *with* a kernel — a bare $a$, or $a^\dagger a$ — is declined
  and the caller keeps the numeric path. Measured by the unit test: $Q = a_0
  c_9$ annihilates the ghost-carrying $|{\rm vac}\rangle\otimes|g\rangle$, and
  the structural path correctly refuses it instead of silently deleting a
  state that lies in $\ker Q$.

- **`qed_jc_total_excitation_superselected`** — computes: $N_{\rm tot} =
  a^\dagger a + e^\dagger e$ commutes with the detuned JC Hamiltonian; mean
  AND variance of $N_{\rm tot}$ are flow constants (Rabi exchange moves quanta
  BETWEEN subsystems only) while the quantum shuttles between cavity and
  atom.

- **`qg_densitized_two_level_beat_matches_analytic_splitting`** — computes, on
  a **two-level comparison model** (`c_s = 1/16`, `c_y = -1/24` hand-entered;
  `qg_densitized_kinetic` is not solved here): each sector's Ritz value
  reproduces the closed form, the splitting is therefore exactly
  $5/48$, and `evolve_restarted` puts the transfer-coherence node where that
  splitting requires ($t^* = \pi/(2\Delta E) = 15.0796$, coherence $0.0000$
  against $2.0$ at $t = 0$). Formerly titled "beat predicted by spectrum" —
  on two levels the node follows from *any* splitting, so this is solver
  self-consistency, not a physical prediction. A mapping from
  `qg_densitized_kinetic` onto these two number operators is not established.

### 5.20 Action→spectrum chains — `qg_action_predictions_validation.rs`

- **`qg_scalaron_mass_chain_action_to_band`** — computes: the α-scaling
  chain — $m(\alpha) = 1/\sqrt{12\alpha}$ verified, then re-measured as the
  exact $k\to0$ SIRK gap for each $\alpha$ (action parameter → spectral
  prediction).

- **`qg_weak_field_yukawa_limits`** — computes: $\Phi(r) = -\frac{GM}{r}(1 +
  \tfrac13 e^{-mr})$: Newtonian to $10^{-30}$ at $r\gg1/m$; exactly $4/3$ at
  $r\ll1/m$ (the published f(R) short-range enhancement).

- **`qg_tegr_densitized_common_subsector`** — computes: the two independent
  QG kinetic builders (TEGR $\mathcal S$-form vs densitized flat form) agree
  on their common $\mathcal S$ sector within documented truncation bands
  (cross-builder consistency).

### 5.21 Solver consistency — `sirk_consistency_validation.rs`

- **`ns_restarts_agree_with_single_shot`** — computes: time-sliced restarted
  windows vs one deep window on the laminar decay (engineering vs
  theory-native): both land on the same physics and sit on $e^{-t}$.
- **`qg_scalaron_band_paths_full_state_overlap`** — computes: two slicing
  choices land on the same evolved state (full-state overlap ≈ 1) plus
  unitarity.
- **`frame_invariance_swap_and_ground`** — computes: canonical vs unit-norm
  frames: mathematically exact reparametrization ⇒ observables equal to
  $10^{-6}$ on resolved rungs.
- **`resolved_set_frame_stable`** — computes: the residual-certified rung SET
  is frame-stable (same members, not just same count), with per-level floors
  that reproduce the ritz_edge_study wall tail ($E_1\sim10^{-4}$,
  $E_2\sim3\times10^{-3}$, $E_3\sim4\times10^{-2}$); the unit-norm frame
  certifies at least as many rungs as canonical.

### 5.22 Certified numerics — `bands_program_gauge_fixed.rs`

Theorem 4.1 bands promoted from validation tool to DELIVERABLE, with the two
tiers kept apart (S43). The **envelope** (Cauchy–Schwarz, $|\langle O\rangle_{\rm
SIRK} - \langle O\rangle_{\rm exact}| \le 2\|O\|\cdot\text{band}\cdot\|v\|$) is
rigorous but its half-widths on these models are $1.1\times10^4$ to
$5.5\times10^{15}$: nothing in reach can fall outside it, so it is **printed**
in every test as the a-priori ceiling and carries no assertion. The **sharp**
tier is the Rayleigh–Ritz residual certificate ($|\theta-\lambda| \le \|r\|$,
Parlett, from `certified_ritz_values`), and every assertion now sits there.
Six certifications:

- **`qg_scalaron_gap_certified_contains_analytic`** — the $k\to0$ scalaron
  gap: analytic $m(\alpha)$ inside the sharp gap interval at every depth
  (widths $2.7\times10^{-15}$ at $m=6$, $7.3\times10^{-8}$ at $m=9$), and
  successive intervals intersect. They do **not** nest: the $m=9$ zero rung
  carries a $7.3\times10^{-8}$ residual, so its interval is wider — the old
  "next as $m$ grows" claim was an artifact of the envelope.
- **`qym_g0_bottom_is_the_proven_square_sum_not_a_rung`** — abelian QYM at
  $g=0$ has **no lowest eigenvalue**. $H+2 = \tfrac12 X^2 + \tfrac12\pi_2^2 +
  \tfrac12\pi_3^2$ with $X = A_0 - A_1$, checked on all 81 product states with
  occupations $\le 2$ per mode (max deviation `0.0`; for a degree-2 polynomial
  those matrix elements pin every coefficient, so this is complete). Each
  square is of an unbounded self-adjoint operator, so $\mathrm{spec}(H+2) =
  [0,\infty)$ and the bottom $-2$ is a **limit point, not an eigenvalue**:
  $X$ and each $\pi_m$ are injective, so no unit vector has $\langle S\rangle =
  0$ (measured $\min\|S\psi\| = 2.0$ on the same family). Measured: every Ritz
  value stays above $-2$ and the lowest descends $-1.354\to-1.546\to-1.649$ at
  $m = 6,9,12$, while its residual width stays $O(1)$ ($1.104\to0.929\to0.819$)
  — there is no level for it to converge to. This replaces the former
  `qym_g0_spectrum_certified_nesting`, which asserted three "rungs", their
  overlap and their shrinking widths: on a dense spectrum Parlett's interval
  contains *a* spectral point and nothing more, so "the same rung at every
  depth" was not a well-defined object.
- **`qym_gpairs_symmetry_certified_overlap`** — the $A^1\to-A^1$ symmetry,
  asserted exactly as the operator identity $H(-g) = \Pi H(g)\Pi$ with
  $\Pi = (-1)^{n_0+n_1}$ (max deviation `0.0` over 18 product states). The
  sharp-spectrum overlap is kept only as a numerical corollary, with its
  strength stated: the certificate width is $3.3$–$11$ while the $\pm g$ rung
  differences are $2.0\times10^{-2}$–$8.8\times10^{-1}$, so it certifies
  agreement *to the width*, not the symmetry.
- **`ns_decay_amplitude_certified_interval`** — NS laminar amplitude after
  one e-folding: there is no sharp *state*-error certificate, so this is an
  accuracy bar with its measured values ($5.453\times10^{-2}$ at $m=10$,
  $2.313\times10^{-2}$ at $m=12$, $9.954\times10^{-3}$ at $m=14$; the paper
  ladder needs $m < N/h = 16$) against a $6\times10^{-2}$ tolerance, plus the
  convergence assertion that the error shrinks strictly with depth.
  A defect (leakage) bound was implemented, measured and **removed as
  vacuous**: $\|\psi(t)-v(t)\| \le \eta\,|t|\,\|\psi_0\|$ with $\eta =
  \|(1-WW^\dagger)HW\|_F = 1.023\times10^{1}$ at $m=10$ gives a bound of
  $1.4\times10^{1}$ against a measured $|\Delta| = 5.45\times10^{-2}$. The
  reason is structural: this generator is a dilation/squeeze with continuous
  spectrum, so no Krylov span is nearly invariant — every basis vector leaks
  $O(1)$ — and the three-digit accuracy of the amplitude comes from
  cancellation between the leaks, which an invariance-based bound cannot see.
  (The trial also measured $\|W^\dagger G W - I\|$ growing $1.9\times10^{-7}\to
  8.6\times10^{-6}$ with depth, i.e. the deep rational-Krylov Gram is
  ill-conditioned; that number is the accuracy of any Gram-assembled
  residual at this rank.)
- **`qg_graviton_scalaron_certified_disjoint`** — same-$k$ graviton vs
  scalaron levels: DISJOINT sharp intervals ($\omega_{\rm grav} = 0.9$,
  $\omega_{\rm scal} = 1.054751$, widths at the roundoff floor) — the
  massive/massless speed split established by the residual bound alone.
- **`qed_casimir_cavity_band_dispersion`** — Casimir cavity $\omega_n =
  n\pi/d$: reproduced to $2.99\times10^{-9}$ ($m=6$) and $1.40\times10^{-10}$
  ($m=8$). Not a containment claim: several rungs are *exact* eigenpairs of
  the truncated operator (residual $0$, $\delta = 1.0\times10^{-13}$) while
  still differing from $n\pi/d$ by $3\times10^{-9}$, so that residue is the
  model truncation and Parlett's bound cannot cover it.

### 5.23 Compiler-route equivalence — `cdb_hamiltonian_match.rs`, `latex_cas_hamiltonian_match.rs`

The numerical-test Hamiltonians must BE the full Cadabra2-derived Hamiltonians
— checked structurally and numerically, and (in the latex/CAS file) compiled
**through the symbolic engine** (`compile_latex` via mathhook, and
`compile_to_fock` on the CAS dialect that
`prob_kernel::symbolic::normalize_to_cas_dialect` produces from Cadabra2
output), per the user directive that the term-matching tests flow through the
LaTeX→Fock compiler:

- **`qym_su3_terms_match_cdb_h_final`** — the full SU(3) builder verified
  term-by-term against the expansion of $h = \tfrac12\pi^2 +
  \tfrac12 B^2$, $B = \varepsilon(\partial A + \tfrac12 g f A A)$: quadratic
  $-1/2$, cubic $-(g/2)\varepsilon f$ (from $-L\cdot NL$), quartic
  $-(g^2/8)\varepsilon\varepsilon' ff'$ (from $-\tfrac12 NL^2$), with the
  exact SU(3) structure constants; the book.tex sign convention
  ($H_W = -\tfrac12\pi^2 - \tfrac12 B^2$, the negative of the Legendre
  $H_{\rm final}$) verified explicitly.
- **`qym_su3_vacuum_zero_point_matches_cdb`** — the vacuum zero-point
  structure matches the Cadabra derivation.
- **`qg_starobinsky_potential_and_conformal_parabola_match_cdb`** — the
  Einstein-frame scalaron potential
  $V(\phi) = \frac{M^4}{16\alpha}(1 - e^{-\sqrt{2/3}\,\phi/M})^2$ ($V(0)=0$,
  plateau $M^4/16\alpha$, $V\ge0$, $V''(0) = M^2/12\alpha$ = scalaron mass²)
  and the conformal-mode parabola $V_3(R_c) = -\frac{M^2}{2}R_c + \alpha R_c^2$
  (minimum $-M^4/16\alpha$ at $R_c = M^2/4\alpha$).
- **`qg_starobinsky_gauge_fixed_scalaron_frozen_derivatives`** — the
  gauge-fixed scalar sector $m\,N_0 + \tfrac12\sum g_i^2$ has frozen
  derivative variables ($[H, g_i] = 0$, BRST closed).
- **`qg_densitized_kinetic_hyperbolic_spectrum`** — the densitized kinetic
  $H_0 = \frac{1}{16}\Delta_{\mathcal S} - \frac{1}{24}\partial_y^2$: the
  $1/16$ / $-1/24$ coefficients and the hyperbolic (two-signed) spectrum.
- **`qg_densitized_jacobian_unitarity_y5`** — the unitarity kernel $J = y^5$
  (`docs/qg_unitarity_check.cdb`).
- **`ns_hamiltonian_matches_euler_advection`** — the builder vs the quantized
  Euler generator $\sum_i\{\pi_i, A_i\}$, $A_i = \sum_j u_j u_{ij} -
  \nu u_{12+i}$: 168 Hermitian terms, advection $\pm i$, viscosity $\mp i\nu$;
  plus the Ehrenfest equation $d\langle u_i\rangle/dt = i\langle[H,u_i]\rangle
  = 4\langle A_i\rangle$.
- **`qym_abelian_limit_cas_photon_structure`** / **`..._sirk`** — the U(1)
  specialization ($g=0$): purely quadratic, normal-ordered ($\langle 0|H|0
  \rangle = 0$), free lattice photon — structurally and via SIRK.
- **`qg_tegr_kinetic_matches_cdb_h_final_sector`** — the TEGR
  $\frac{1}{16e}\mathcal S^2$ kinetic sector vs the Cadabra $H_{\rm final}$
  (outer normal-ordered realization; the equivalence is spectral).
- **`ns_eulerian_fiber_matches_quantized_euler_generator`** — the affine
  fiber equals the quantized Euler generator on the shared modes.

And the LaTeX/CAS file (`latex_cas_hamiltonian_match.rs`):

- **`qym_number_operator_latex_dagger_is_exact`**, **`cross_mode_latex_dagger_pairs`**,
  **`double_creation_latex_dagger`** — pin the LaTeX dagger mapping
  (the AGENTS.md maintenance item fixed in `latex.rs`): `a_0^{\dagger}`
  compiles to the creation operator, so $a^\dagger a$ is the number operator
  — never zero (the pre-fix mathhook power-misparse) and never $a\cdot a$
  (the pre-fix `map_to_annihilation` bug).
- **`qym_abelian_b2_cas_matches_builder`** — $B^2$ with $B = A_0 - A_1$
  (U(1) lattice difference) compiled through the CAS dialect equals the
  `qcd_ym_hamiltonian(0)` builder term-for-term (compiler-vs-compiler).
- **`qym_abelian_b2_latex_dagger_structure`** — the same expression through
  the LaTeX route (structure check — the full compile is slow, `#[ignore]`d).
- **`qg_tegr_kinetic_cas_structure`**, **`qg_densitized_kinetic_cas_structure`**,
  **`qg_scalaron_mass_term_cas`** — the CAS compiles of the $(1/16)\mathcal
  S^2$, $(1/16)\Delta_{\mathcal S} - (1/24)\partial_y^2$ and scalaron mass
  term: 4 raw quadratic terms per mode, the exact $1/16$ / $-1/24$
  coefficients, no cubic/quartic.
- **`ns_euler_fiber_cas_matches_builder`** — the Euler fiber
  $\{\pi_i, A_i\}$, $A_i = \sum_k A_{ik}u_k + c_i$ via the CAS dialect —
  term-for-term equal to the builder on the shared modes.

### 5.24 Engine studies — `ritz_edge_study.rs`, `hashimoto_error_bands.rs`, `guard_justification_study.rs`, `heavy_krylov.rs`

**Ritz edge study** (`ritz_edge_study.rs`) — what the Ritz values ABOVE the
resolved window are: unconverged estimates of higher rungs, pinned by five
properties (see §8 for the full study): P1 bracketing (every Ritz value lies
inside $[E_0, E_m]$ of the reachable ladder — the Fock basis IS the
eigenbasis, so Rayleigh quotients are convex means); P2 the conditioning wall
(err vs $m$: 6e-6, 1e-9, 2e-6, 2e-3 — NOT monotone); P2b the unit-norm frame
flattens the wall; P3 the topmost Ritz climbs with $m$; P4 the top vector is a
high-occupation mixture whose Rayleigh quotient reproduces the Ritz value
while the ground vector reproduces the exact coherent-state content
$\langle N\rangle = \alpha^2 = (g/\omega)^2$; P5 residuals separate converged
from unconverged pairs; P6 Gram-only residuals match reconstruction and
select the resolved set.

**Hashimoto error bands** (`hashimoto_error_bands.rs`) — see §9: the measured
SIRK state error vs the paper's a-priori envelope
$\|\varphi_0(A)v - \mathrm{SIRK}_m(v)\| \le 2C\|v\|e^{-hm}E_m$, $C\in[2,
11.08]$, on four bounded models with closed-form evolutions (QED free photon,
QED Jaynes–Cummings Rabi, QG scalaron band, QG free graviton), with the
paper's own shift ladder $\gamma_j = N - hj$ mapped to $z_j = i\gamma_j/t$,
the literal denominator $q(z) = \prod_j(1+hjz)$, and $E_m$ computed by
Lawson's iteratively-reweighted minimax on a hulled $\Sigma$.

**Guard justification** (`guard_justification_study.rs`) — the quantitative
licence for every deviation from the idealized sequence: Study A (prune
invariance below the noise floor on spectral/dynamical/dissipative models),
Study B (BRST projection is the identity on physical sequences — the theorem
— and enforces $\ker\Omega$ on contaminated ones), Study C (adaptive
truncation never engages at the documented 50k budgets).

**Heavy Krylov** (`heavy_krylov.rs`) — the wall-time Yang-Mills lattice
drivers split out of the unit suite: `adaptive_l4_completes_under_budget`
(~11 s), `adaptive_l5_completes_under_budget` (~41 s) exercising the bounded
direct-construction path that keeps the quartic plaquette under a fixed
component budget, and `yang_mills_l3_mass_gap_demo` (the central empirical
mass-gap deliverable).

### 5.24a QYM mass gap — the gauge-fixed formalization — `qym_mass_gap.rs`

Executes the observable of `MASS_GAP_CERTIFIED.md` §3.3–§3.5 (see also
`docs/MASS_GAP_SPEC.md`) on the **Cadabra-derived 3D gauge-fixed QYM
inner diagnostic `qcd_ym_hamiltonian(g)`**, with kinetic plus magnetic
square and the compiler's recorded ordering/constant convention. The final
outer Hamiltonian is $H_{\rm final}=d\Gamma(h)$; the object to identify is
the complete gauge-fixed inner operator, not `yang_mills_lattice`. The exact Z₂ symmetry
is the reflection R: $(A_0,A_1)\to(-A_1,-A_0)$ (exact for ALL $g$ — the
lattice's occupation parity is not a symmetry at $g>0$). The measured
**signed inner inter-reflection difference**, in the resolved window, is
$\theta^o_0(m) - \theta^e_0(m)$
with the certified interval $[\theta^o_0-\theta^e_0-(\delta^o+\delta^e),
\theta^o_0-\theta^e_0+(\delta^o+\delta^e)]$. All solves run the
SIRK-Hashimoto algorithm (unit-norm frame, `--release`). This signed
sector difference is an excitation gap only after the sector ordering and the
first-excitation identification have been established in that window. It is
not the absolute floor of the inner operator. The negative inner floors below
belong to the diagnostic scalar convention; a positive sum of unmodified
operator squares could not have such a floor. Preserve and identify the exact
inner constants before transferring any numerical statement to the record.
10 tests:

- **`qym_gauge_fixed_hamiltonian_nested_fock_structure`** — computes:
  the diagnostic's inner scalar-ordering convention
  ($\langle 0|h|0\rangle = 0$), Hermiticity
  ($\|H-H^\dagger\| < 10^{-9}$), the pair coupling $\langle
  \mathrm{vac}|H|1,1\rangle = -1$ at $g=0$, and the appearance of genuine
  3-/4-operator nonabelian terms **inside** $h$ at $g>0$. These are
  not outer 3-/4-particle vertices; the full magnetic square precedes enclosure.
- **`qym_gauge_fixed_reflection_symmetry_sector_purity`** — computes:
  $[H,R] = 0$ to $10^{-16}$ for $g \in \{0,1,2\}$ and the R-even/R-odd SIRK
  chains are disjoint (max mutual overlap $10^{-16} < 10^{-8}$) — §3.3 item
  1 on the gauge-fixed H.
- **`qym_gauge_fixed_low_window_reflection_alternation`** — computes: the
  low spectrum at $g=1$ alternates R-parity exactly (R-parities
  [+1, −1, +1, −1] of $E_0..E_3$) — the first excitation is the
  reflection-odd partner of the ground, so the gap is the inter-sector gap.
- **`qym_gauge_fixed_spectral_gap_positive_stable`** — computes: the gap
  $E_1-E_0 = 0.0911$ (N ≤ 6) / $0.0912$ (N ≤ 8) at $g=1$ — positive and
  stable across truncations — with the SIRK Ritz values Rayleigh–Ritz upper
  bounds on the exact levels at every solved m.
- **`qym_gauge_fixed_abelian_limit_gapless`** — computes: at $g=0$ the
  truncated gap shrinks with depth (0.336 → 0.190 → 0.122 at N ≤ 4/6/8
  toward the $(X_0-X_1)$ continuum floor −2) and the R-sector grounds
  coincide at every m — the massless order parameter.
- **`qym_gauge_fixed_gap_grows_with_coupling`** — computes: $E_1-E_0$ (N≤8)
  = 0.0305 ($g=0.5$) < 0.0912 ($g=1$) < 1.2436 ($g=2$) — monotone growth
  in the coupling (the §3.5 statement for the gauge-fixed H; the lattice's
  $g^2/2$ electric law is superseded).
- **`qym_gauge_fixed_one_particle_ground_sector_structure`** — computes the
  inner one-particle squeezed reference; it does not identify the full nested
  ground state with that reference:
  $\langle 0|H|0\rangle = 0$ but the ground is pair-squeezed below it:
  $E_0 = -2.744$ ($g=1$, R-even) and $-7.755$ ($g=2$, R-odd on N ≤ 8) — the
  strong-coupling crossing breaks the lattice-era “even ground = vacuum”
  identification completely.
- **`qym_gauge_fixed_sirk_ritz_monotone_stable_in_m`** — computes: the
  sector-ground Ritz values tighten monotonically with m ($\theta^e_0$:
  −1.349 → −1.599; $\theta^o_0$: −1.839 → −2.206 at m = 8..14). Honest form
  of §3.3 item 3: SIRK subspaces at different m use different shift sets, so
  the honest statement is monotone tightening, not strict nesting.
- **`qym_gauge_fixed_certified_enclosure_of_exact_gap`** — computes: the
  certified interval $[\theta^o_0-\theta^e_0 \pm (\delta^o+\delta^e)]$ from
  the two sector solves encloses the exact truncated gap at $g \in \{1,2\}$
  ($g=1$: $[-8.009, 6.866] \ni 0.0912$). The lattice's tight $lo > 0$
  stopping rule is NOT reachable here — the squeezed ground's Krylov
  residuals ($\delta \approx 4$) honestly widen the interval; what is
  certified is the enclosure.
- **`qym_gauge_fixed_proof_facing_seam_agrees_manual_assembly`** —
  computes: the proof-facing seam `certified_mass_gap_parity` (solves the
  R-sectors + precondition enforcement + T6 assembly) agrees with the manual
  two-solve path to $10^{-12}$ and fires the spec predicates. *Asserts*:
  equality, enclosure, chain disjointness.

### 5.24b The mass-gap spec seam — `mass_gap_spec.rs` + `docs/MASS_GAP_SPEC.md`

The spec seam itself is unchanged; the regression-level statement of §3.5 is
now made on the gauge-fixed H (the lattice's $g^2/2$ electric law and the
strong-coupling $c/g^6$ fit were lattice-electric effects and are
superseded — see the gap-growth and certified-enclosure tests in §5.24a).

The non-Lean half of the `MASS_GAP_CERTIFIED.md` §4–§5 formalization route:
`fock_sirk::mass_gap_spec` is the **pure, dependency-free core** (plain
`f64`; no `nalgebra`, no I/O) that a translation tool (Aeneas/Verus, §5.3)
or a proof specialist can attach theorems to. Each function carries its exact
contract (precondition/postcondition/identity); `certified_mass_gap_parity`
(`forward_sirk.rs`) is the proof-facing seam that *runs* the two R-sector
solves (R-even vacuum start, R-odd one-quantum start) on the gauge-fixed H,
enforces the checkable preconditions at runtime (`debug_assert`: sector
purity via the chain-overlap witness — the lattice-era “even ground =
vacuum” precondition is dropped: the gauge-fixed R-even inner reference is
pair-squeezed and is not the empty outer Fock vacuum), and assembles the T6
certificate. `docs/MASS_GAP_SPEC.md` is the spec of record:
code → math mapping, the theorem statement, the three width terms, andthe numerically-pinned claims (the measured gap values and certified
windows).

- **`parlett_bound_holds_on_explicit_matrix`** — computes: the a-posteriori
  bound $|\theta-\lambda| \le \|H\psi-\theta\psi\|/\|\psi\|$ on the explicit
  $2\times2$ matrix $[[2,1],[1,2]]$ with known eigenpairs; zero for an exact
  eigenpair. *Asserts*: the inequality, exactness.
- **`certified_width_matches_certificate_delta`** — computes: the spec
  width agrees with `certificate::Certificate::delta()` (single source of
  truth). *Asserts*: $10^{-20}$.
- **`gap_assembly_and_interval_contracts`** — computes: the T6 lower bound,
  the gap interval, containment, and the stopping rule on synthetic
  certificates. *Asserts*: the formulas.
- **`parity_and_vacuum_preconditions`** — computes: the disjointness and
  vacuum predicates on synthetic witnesses. *Asserts*: truth tables.

### 5.24c QED extended — `qed_extended_validation.rs`

- **`qed_jc_dressed_splitting_scales_as_sqrt_n_plus_1`** — computes: at
  resonance the (n+1)-excitation JC sector $\{|n,e\rangle,|n+1,g\rangle\}$
  splits by exactly $2g\sqrt{n+1}$ with mean $\omega(n+1)$ (normal-ordered)
  — the photon-number-dependent Rabi frequency $\Omega_n = g\sqrt{n+1}$, the
  $\sqrt n$ ladder behind collapse/revival. *Asserts*: $10^{-8}$, and the
  ratio ladder $\sqrt 2, \sqrt 3, 2$.
- **`qed_coherent_state_poisson_statistics`** — computes: a truncated
  coherent state of the free field satisfies $\langle N\rangle =
  \mathrm{Var}(N) = |\alpha|^2$ and Mandel $Q = 0$ — the shot-noise floor.
  (Convention note pinned in the test: the framework's $|n\rangle =
  (a^\dagger)^n|0\rangle$ carries $\sqrt{n!}$, so the amplitudes are
  $\alpha^n/n!$.) *Asserts*: $10^{-6}$, $Q$.
- **`qed_zeta_minus_one_casimir_energy`** — computes: the Abel-regularized
  zero-point sum $\sum n\,e^{-n\varepsilon}$ extracts $\zeta(-1) = -1/12$,
  which assembles the 1D Casimir energy $E = -\pi/(24d)$ and force
  $F = -\pi/(24d^2)$ ($\hbar=c=1$) — the seed of the 3D
  $E/A = -\pi^2/(720d^3)$. *Asserts*: the extraction, the assembly.
- **`qed_photon_additivity_and_multimode_vacuum`** — computes: $|n\rangle$
  has energy $n\omega$ exactly ($n \le 5$); a multi-mode vacuum is exactly
  zero; one photon in mode $i$ has $\omega_i$; two photons in distinct modes
  add. *Asserts*: $10^{-9}$.

### 5.24d QG cosmology & black-hole thermodynamics — `qg_cosmology_validation.rs`

- **`qg_friedmann_matter_and_radiation_closed_forms`** — computes: the
  scale-factor equation $\dot a = H_0\sqrt{\Omega_m/a + \Omega_r/a^2 +
  \Omega_\Lambda a^2}$ integrated with RK4 matches the closed forms for the
  pure matter ($a \propto t^{2/3}$), pure radiation ($a \propto t^{1/2}$)
  and pure $\Lambda$ ($a \propto e^{H_0t}$) universes, and radiation
  dominates at early $a$. *Asserts*: $10^{-5}$.
- **`qg_lcdm_universe_age`** — computes: the closed-form flat $\Lambda$CDM
  age $t_0 = (2/(3H_0\sqrt{\Omega_\Lambda}))\,\mathrm{arcsinh}
  (\sqrt{\Omega_\Lambda/\Omega_m})$ at $H_0 = 67.66\,\mathrm{km/s/Mpc}$,
  $\Omega_m = 0.31$, $\Omega_\Lambda = 0.69$ is $\approx 13.8$ Gyr
  (Planck 2018: 13.787 ± 0.020), and the numerical integration reproduces
  it. *Asserts*: 0.1 Gyr; 0.5%.
- **`qg_starobinsky_efolds`** — computes: the slow-roll e-folds
  $N_e(\varphi) = \int V/V'\,d\varphi'$ for the R² scalaron potential
  $V = (1-e^{-k\varphi})^2$ ($k = \sqrt{2/3}$, $M = 1$) match the closed
  form $(3/4)(e^{k\varphi} - e^{k\varphi_{\mathrm{end}}} - k(\varphi -
  \varphi_{\mathrm{end}}))$; at $\varphi = 10$ the asymptotic
  $N_e \approx (3/4)e^{k\varphi}$ holds to $<1\%$ (at $\varphi = 6$ the
  $-k\varphi$ term is still 4.5%). *Asserts*: $10^{-6}$; 1%.
- **`qg_schwarzschild_black_hole_thermodynamics`** — computes: with the
  CODATA constants, the Smarr identity $Mc^2 = 2TS$, the Bekenstein–Hawking
  entropy $S = A/(4\ell_P^2) = 4\pi GM^2/(\hbar c)$ ($\approx 1.05\times
  10^{77}\,k_B$ for the Sun), and the saturation of the Bekenstein bound
  $S = 2\pi r_s Mc/\hbar$ — all exact identities. *Asserts*: $10^{-9}$;
  2%.

### 5.24e NS boundary layer & turbulence scales — `ns_boundary_layer_validation.rs`

- **`ns_blasius_shooting_reproduces_published_profile`** — computes: the
  Blasius similarity equation $f''' + \tfrac12 ff'' = 0$, $f(0)=f'(0)=0$,
  $f'(\infty)=1$ solved numerically (RK4 + bisection shooting on
  $f''(0)$): the published constants $f''(0) = 0.33206$, the shape factor
  $H = \delta^*/\theta = 2.5916$, the 1% thickness $\delta_{99} \approx
  4.92$, and $C_f\sqrt{Re_x} = 2f''(0) = 0.664$. *Asserts*: 0.5%–3%.
- **`ns_turbulent_length_scale_identities`** — computes: the exact
  consequences of the Kolmogorov/Taylor relations $\lambda/\eta =
  15^{1/4}\sqrt{Re_\lambda}$ and $L/\lambda = Re_\lambda/15$, consistent
  with the same $\varepsilon, \nu, u'$; the inertial-range ordering
  $L > \lambda > \eta$. *Asserts*: $10^{-9}$.

### 5.24f QED perturbative & Schwinger sector — `qed_further_validation.rs`

- **`qed_anomalous_moment_leading_schwinger_term`** — computes: the
  one-loop electron anomaly $a_e^{(1)} = \alpha/2\pi = 0.001161409733$.
  *Asserts*: $10^{-10}$.
- **`qed_anomalous_moment_two_loop_matches_codata`** — computes: the series
  $a_e = \alpha/2\pi - 0.3284789656(\alpha/\pi)^2 + 1.181234017(\alpha/\pi)^3$
  against CODATA 2018 $a_e = 0.00115965218$ (Schwinger 1948, Petermann–
  Sommerfield, Laporta–Remiddi). *Asserts*: $10^{-9}$ — including the sign
  and magnitude of each individual term.
- **`qed_schwinger_critical_field_pin`** — computes: $E_c = m_e^2c^3/(e\hbar)$
  = $1.323\times10^{18}$ V/m. *Asserts*: 0.1%.
- **`qed_schwinger_rate_exponential_barrier`** — computes: the vacuum-pair
  suppression $\Gamma \propto (eE)^2\exp(-\pi E_c/E)$; the log of the rate is
  exactly linear in $E_c/E$ with slope $-\pi$, so a factor-2 field increase
  buys $e^{-5\pi} = 1.5\times10^{-7}$ in rate, while the polynomial
  prefactor contributes only $\times4$. *Asserts*: $10^{-6}$.
- **`qed_fine_structure_runs_upwards_leptonic`** — computes: the 1-loop
  leptonic screening $\alpha(M_Z) = \alpha/(1 - (\alpha/3\pi)\sum_Q
  \ln(M_Z/m_Q))$, giving $1/\alpha_{\rm lept}(M_Z) \approx 134.6$ — the
  charge *increases* with energy (vacuum polarization screens), and the gap
  to the full $1/\alpha(M_Z) = 128.9$ is the hadronic $\Delta\alpha_{\rm had}
  \approx 0.028$, which is *not* included here and is asserted to be
  missing. *Asserts*: $\pm0.3$ on the leptonic value, $\alpha(M_Z) >
  \alpha(0)$.
- **`qed_bessel_series_matches_known_values`** — pins the shared Bessel
  implementation (also used by the QYM lattice suite) to known $I_n(1)$
  values. *Asserts*: $10^{-8}$.
- **`qed_casimir_three_dimensional_coefficient`** — computes: the famous
  3D Casimir energy density $E/A = -\pi^2\hbar c/(720d^3)$: the exact
  coefficient $\pi^2/720$, the $d^{-3}$ law (doubling $d$ ÷8), the numeric
  pin $E/A(1\,\mu\mathrm{m}) = -4.334\times10^{-10}$ J/m², and the pressure
  relation $F/A = -d(E/A)/dd = -\pi^2\hbar c/(240d^4)$ with
  $F\cdot d = 3(E/A)$ exactly. (The 1D seed $E = -\pi/(24d)$ is pinned in
  §5.24c.) *Asserts*: $10^{-9}$–$10^{-12}$.
- **`qed_fine_structure_from_si_constants`** — computes: the metrology
  triangle $\alpha = e^2/(4\pi\varepsilon_0\hbar c)$ from the SI-defining
  constants — it returns the CODATA fine-structure constant.
  *Asserts*: $10^{-8}$ relative.
- **`qed_rydberg_and_hydrogen_ionization`** — computes: $R_\infty =
  \alpha^2m_ec/(2h) = 1.09737\times10^7$ m⁻¹, the hydrogen ionization
  $E = \tfrac12\alpha^2m_ec^2 = 13.6057$ eV, and the Compton wavelength
  $\lambda_C = h/(m_ec) = 2.42631\times10^{-12}$ m — three atomic scales
  built from the same four constants. *Asserts*: $10^{-7}$–$10^{-8}$.

### 5.24g QG general relativity — `qg_general_relativity_validation.rs`

- **`qg_mercury_perihelion_precession_43_arcsec`** — computes: the GR excess
  $\Delta\varphi = 6\pi GM/(c^2a(1-e^2))$ per orbit = 0.1036″, × 415.2
  orbits/century = **43.0″/century** — the historical anchor of GR.
  *Asserts*: $\pm0.5$″/century, per-orbit $\pm0.001$″.
- **`qg_hawking_temperature_solar_mass`** — computes: $T_H =
  \hbar c^3/(8\pi GMk_B) = 6.17\times10^{-8}$ K for $M_\odot$, and the exact
  $T_H \propto 1/M$ scaling (a 10 $M_\odot$ hole is 10× colder).
  *Asserts*: 1% + $10^{-12}$.
- **`qg_black_hole_evaporation_time_and_m3_scaling`** — computes:
  $\tau = 5120\pi G^2M^3/(\hbar c^4) = 6.6\times10^{74}$ s for $M_\odot$
  (≈ $2\times10^{67}$ yr), and the exact $\tau \propto M^3$ scaling
  (doubling $M$ ×8 the lifetime). *Asserts*: 5% + $10^{-9}$.
- **`qg_gravitational_redshift_weak_field_limit`** — computes: exact
  $z = 1/\sqrt{1-r_s/r} - 1$ vs the weak-field $z \approx r_s/(2r)$; the
  limit sharpens from 0.75% at $100\,r_s$ to $7.5\times10^{-5}$ at
  $10^4\,r_s$, and $z \to \infty$ as $r \to r_s^+$. *Asserts*: relative
  $10^{-2}$ / $10^{-4}$ at the two stations.
- **`qg_geodesic_constants_photon_sphere_and_isco`** — computes: $r_{\rm ph}
  = 1.5\,r_s$, ISCO $= 3\,r_s$, $r_s(M_\odot) = 2953$ m. *Asserts*: $10^{-12}$
  on the ratios.
- **`qg_gw_chirp_mass_and_f11_3_scaling`** — computes: the GW150914 chirp
  mass $M_c = (m_1m_2)^{3/5}/(m_1+m_2)^{1/5} = 28.1\,M_\odot$ (LIGO: 28.3)
  and the quadrupole scalings $\dot f \propto M_c^{5/3}f^{11/3}$:
  $2^{11/3} = 12.70$, $2^{5/3} = 3.17$. *Asserts*: $\pm0.5\,M_\odot$,
  $10^{-3}$.
- **`qg_peters_merger_time_a4_scaling`** — computes: the gravitational-
  radiation inspiral time $t_{\rm merge} = \frac{5}{256}\frac{c^5}{G^3}
  \frac{a^4}{m_1m_2(m_1+m_2)}$ (Peters 1964): ≈ $3.0\times10^{17}$ s
  (≈ 9.5 Gyr) for two 1.4 $M_\odot$ stars at $3\times10^9$ m — the same
  ballpark as the Hulse–Taylor inspiral — with the exact $a^4$ law
  (doubling $a$ ×16) and $t \propto 1/(m_1m_2(m_1+m_2))$ (×8 for the
  0.7+0.7 pair). *Asserts*: factor 2 on the value, $10^{-9}$ on the scalings.
- **`qg_shapiro_delay_sun_graze`** — computes: the radar-echo excess delay
  $\Delta t = (4GM/c^3)\ln(4r_1r_2/b^2)$ for a signal grazing the Sun's limb
  ($r_1 = r_2 = 1$ AU, $b = R_\odot$) = **239 µs** — the non-Newtonian time-
  metric test — plus the logarithmic growth $\Delta t(b/2)/\Delta t(b) = 1 +
  \ln 4/\ln(4r^2/b^2)$. *Asserts*: $\pm30$ µs, $10^{-9}$.
- **`qg_bekenstein_bound_saturated_by_schwarzschild`** — computes: for a
  Schwarzschild hole with $R = r_s$, the bound $S \le 2\pi k_BRE/(\hbar c)$
  equals $S_{BH} = 4\pi k_BGM^2/(\hbar c)$ **exactly** — saturation — while
  an ordinary 1 m, 1 kg system sits $>10^{20}$ below it. *Asserts*:
  $10^{-12}$.

### 5.24h QYM lattice gauge — strong coupling & running coupling — `qym_lattice_validation.rs`

- **`qym_polyakov_loop_confinement_order_parameter`** — computes: the
  single-site Polyakov loop $\langle L\rangle = I_1(\beta)/I_0(\beta)$ — the
  deconfinement order parameter: it vanishes at strong coupling (confined,
  center symmetry unbroken) and → 1 at weak coupling (deconfined), with the
  series $\langle L\rangle = \beta/2 - \beta^3/16 + \beta^5/96 -
  11\beta^7/6144$ and the $1 - \langle L\rangle \approx 1/\beta$ gap at
  large $\beta$. *Asserts*: $10^{-3}$ (series), qualitative (limits).
- **`qym_plaquette_bessel_closed_form_matches_series`** — computes: the exact
  single-plaquette SU(2) expectation $\langle P\rangle = I_2(\beta)/I_1(\beta)$
  (Haar-measure integral, modified Bessel functions) vs the strong-coupling
  series $\beta/4 - \beta^3/96 + \beta^5/1536 - \beta^7/24576$, plus the
  limits $\langle P\rangle \to 0$ as $\beta \to 0$ and $1 - \langle P\rangle
  \approx 3/(2\beta)$ as $\beta \to \infty$. *Asserts*: $10^{-6}$–$10^{-5}$
  on the series, 5% on the asymptotic.
- **`qym_two_dimensional_wilson_area_law_exact`** — computes: in 2D the
  Wilson loop is exactly $W(R,T) = \langle P\rangle^{RT} =
  \exp(-\sigma\,A)$ with $\sigma = -\ln\langle P\rangle$ — the *area* law,
  exactly, at every coupling: $W(2,2) = W(1,4)$ (same area, different
  shapes), and the perimeter guess $\langle P\rangle^8$ is smaller by the
  factor $\langle P\rangle^4 = 2.3\times10^{-4}$. *Asserts*: $10^{-12}$.
- **`qym_creutz_ratio_extracts_string_tension_exactly_in_2d`** — computes:
  the Creutz ratio $\chi(I,J) = -\ln[W(I,J)W(I-1,J-1)/(W(I,J-1)W(I-1,J))]$:
  under the exact 2D area law the corner loops cancel and it returns
  *exactly* $\sigma$ for every shape $(I,J)$ — the estimator is unbiased in
  the area-law regime, at every coupling. *Asserts*: $10^{-12}$.
- **`qym_string_tension_leading_strong_coupling`** — computes: the 4D
  strong-coupling string tension $\sigma a^2 = \ln(4/\beta)$ vs the 2D exact
  $-\ln\langle P\rangle$ (0.5% agreement at $\beta = 0.5$; the difference is
  the O($\beta^2$) term), and the vanishing $\sigma \to 0$ in the weak-
  coupling limit via $\sigma \approx 3/(2\beta)$. *Asserts*: 2% / 5%.
- **`qym_asymptotic_freedom_one_loop_running`** — computes: the 1-loop
  running $1/\alpha_s(Q_2) - 1/\alpha_s(Q_1) = (\beta_0/2\pi)\ln(Q_2/Q_1)$,
  $\beta_0 = 11 - 2n_f/3 = 23/3$ at $n_f = 5$, from the PDG
  $\alpha_s(M_Z) = 0.1179$: $\alpha_s(1\,\mathrm{TeV}) < \alpha_s(M_Z)$
  (asymptotic freedom in the UV) while $\alpha_s(1\,\mathrm{GeV}) > 0.3$
  (the infrared confinement side), with an exact round-trip back to
  $\alpha_s(M_Z)$. *Asserts*: $10^{-9}$ round-trip.
- **`qym_glueball_spectrum_literature_pin`** — pins the lattice
  $m_G/\sqrt\sigma = 3.55$ (lightest $0^{++}$ glueball) and cross-checks
  against the strong-coupling $\sigma$: $m_G a \approx 5.13$ at $\beta =
  0.5$. *Asserts*: $\pm0.3$ (literature anchor, not derived).

### 5.24i NG Newtonian gravity — `ng_newtonian_validation.rs`

- **`ng_kepler_third_law_earth_year`** — computes: $T^2 = 4\pi^2a^3/(GM_\odot)$
  for Earth → 365.25 d. *Asserts*: 0.1%.
- **`ng_kepler_t2_proportional_a3`** — computes: $T^2/a^3 = 4\pi^2/\mu$ with
  the *two-body* $\mu = G(M_\odot + m_{\rm planet})$ for Mercury, Earth and
  Jupiter — the planet-mass correction is visible at the $10^{-3}$ level for
  Jupiter; the residual is element precision, not the law. *Asserts*: 0.5%.
- **`ng_virial_theorem_circular_orbit`** — computes: circular orbit with
  $v = \sqrt{GM/r}$ has $2\langle T\rangle + \langle V\rangle = 0$ exactly.
  *Asserts*: $10^{-12}$.
- **`ng_shell_theorem_inside_and_outside`** — computes: the field of a
  uniform shell by 4000-point quadrature — exactly zero inside, $GM/r^2$
  outside. *Asserts*: $10^{-12}$ inside, $10^{-4}$ outside.
- **`ng_escape_velocity_earth`** — computes: $v_{\rm esc} = \sqrt{2GM/R}$ =
  11.19 km/s and the exact $\sqrt2$ ratio vs circular speed. *Asserts*:
  0.5% + $10^{-12}$.
- **`ng_uniform_sphere_binding_energy`** — computes: $U = 3GM^2/(5R)$ =
  $2.24\times10^{32}$ J for Earth. *Asserts*: 1%.
- **`ng_gravitational_parameter_plumbing`** — anchors the constants plumbing:
  $GM_\odot = 1.32712\times10^{20}$ m³/s² and $GM_\oplus =
  3.98600\times10^{14}$ m³/s² (IAU values), plus the Kepler consistency
  $GM_\odot = 4\pi^2\mathrm{AU}^3/\mathrm{yr}_{\rm sid}^2$.
  *Asserts*: $10^{-3}$.
- **`ng_roche_limit_earth_moon`** — computes: $d_{\rm Roche} = R\,(2\rho_p/
  \rho_s)^{1/3}$ = 9,500 km for the Moon about Earth (≈ 1.5 Earth radii —
  the reason Saturn's rings, inside Saturn's Roche limit, never coalesced),
  and the $d \propto (\rho_p/\rho_s)^{1/3}$ scaling. *Asserts*: 3% +
  $10^{-12}$.
- **`ng_tidal_acceleration_sun_moon_ratio`** — computes: the tidal
  acceleration $\propto M/d^3$ ratio Sun/Moon = **0.46** at Earth's surface
  — the Sun's tide is weaker than the Moon's despite its $2.7\times10^7$
  larger mass — and the exact $1/d^3$ law (doubling $d$ ÷8 the tide).
  *Asserts*: $\pm0.02$, $10^{-12}$.
- **`ng_hill_sphere_earth_moon`** — computes: $r_H = a(\frac{m}{3M})^{1/3}$ =
  61,500 km for the Moon about Earth (1/6.25 of the Earth–Moon distance),
  and the $r_H \propto a(m/M)^{1/3}$ scaling. *Asserts*: 3% + $10^{-12}$.
- **`ng_leapfrog_two_body_energy_conservation`** — computes: symplectic
  leapfrog integration of two equal masses on circular orbits for 100
  periods (1000 steps/orbit) — the energy stays within a bounded oscillation
  ($|\Delta E/E| < 10^{-4}$), the signature of a symplectic integrator.
  *Note*: the circular speed for separation $2r$ is $\sqrt{Gm/4r}$, not
  $\sqrt{Gm/2r}$ (that is the escape speed and gives exactly zero total
  energy). *Asserts*: $10^{-4}$.

### 5.24j NS exact laminar & dissipation-scale identities — `ns_further_validation.rs`

- **`ns_hagen_poiseuille_flow_rate_and_r4`** — computes: $Q =
  \pi R^4\Delta P/(8\mu L)$ with the exact $R^4$ scaling (doubling $R$ ×16
  the flow) and $v_{\max} = 2\bar v$. *Asserts*: 0.1% + $10^{-9}$.
- **`ns_kolmogorov_minus_5_3_spectrum`** — computes: $E(k) \propto k^{-5/3}$
  ⇒ $E(2k)/E(k) = 2^{-5/3} = 0.31498$ and $E(10k)/E(k) = 10^{-5/3} =
  0.0215$. *Asserts*: $10^{-4}$–$10^{-12}$.
- **`ns_kolmogorov_dissipation_scale_re_eta_identity`** — computes: at the
  dissipation scale $\eta = (\nu^3/\varepsilon)^{1/4}$, $u_\eta =
  (\nu\varepsilon)^{1/4}$, and $Re_\eta = u_\eta\eta/\nu \equiv 1$ exactly;
  consistent with the Taylor-scale identity $\varepsilon = 15\nu u'^2/
  \lambda^2$. *Asserts*: $10^{-12}$ / $10^{-9}$.
- **`ns_stokes_drag_linearity`** — computes: $F = 6\pi\mu Rv$ with exact
  linearity in $R$ and $v$, plus the terminal velocity
  $v_t = 2(\rho-\rho_f)gR^2/(9\mu)$. *Asserts*: 0.1% + $10^{-12}$, 0.5%.
- **`ns_reynolds_number_and_transition_pin`** — computes: $Re = \rho UD/\mu$
  dimensionless (water at 20 °C, 2 cm pipe, 0.1 m/s → $Re = 1992$), the
  exact scale invariance ($U,D \times2$, $\mu \times4$ leaves $Re$ fixed),
  and the laminar→turbulent transition pin $Re_c \approx 2300$ (Reynolds
  1883). *Asserts*: $10^{-3}$–$10^{-12}$.
- **`ns_blasius_pipe_friction_correlation`** — computes: the turbulent pipe
  friction factor $f = 0.3164\,Re^{-1/4}$ (Blasius correlation,
  $4\cdot10^3 < Re < 10^5$): $f(10^5) = 0.0178$, the exact $Re^{-1/4}$ law
  (×16 in $Re$ halves $f$), the wall shear $\tau_w = \tfrac12\rho fU^2$, and
  the Darcy–Weisbach head loss $\Delta P = f(L/D)\tfrac12\rho U^2$.
  *Asserts*: $10^{-3}$–$10^{-9}$.
- **`ns_couette_linear_profile_and_constant_shear`** — computes: plane
  Couette flow $u(y) = Uy/H$ — an exact NS solution — with no-slip at both
  plates and constant shear $\tau = \mu U/H$. *Asserts*: $10^{-12}$ on the
  profile, $10^{-3}$ on $\tau$.
- **`ns_bernoulli_venturi_pressure_drop`** — computes: continuity $A_1v_1 =
  A_2v_2$ + Bernoulli: a constriction to $A_2 = A_1/4$ gives $v_2 = 4v_1$
  and $\Delta P = \tfrac12\rho(v_2^2-v_1^2) = 7.5\rho v_1^2$, with full
  pressure recovery on re-expansion. *Asserts*: $10^{-12}$.
- **`ns_lamb_oseen_vortex_structure`** — computes: the diffusing vortex
  $\omega(r,t) = \frac{\Gamma}{4\pi\nu t}e^{-r^2/4\nu t}$: the total
  circulation $\int\omega\,dA = \Gamma$ exactly (Gaussian integral,
  conserved), the $\omega(0) \propto 1/t$ decay, and the irrotational tail
  $v_\theta \to \Gamma/(2\pi r)$. *Asserts*: $10^{-3}$–$10^{-12}$.
- **`ns_strouhal_vortex_shedding_pin`** — pins $St = fD/U = 0.2$ (cylinder
  shedding at $Re \approx 10^3$, per the §5.25 ledger's "Strouhal" content)
  and the definition $f = St\,U/D$ with $St$ dimensionless. *Asserts*:
  $10^{-12}$.
- **`ns_blasius_thicknesses_and_shape_factor`** — computes: $\delta^*/x =
  1.7208/\sqrt{Re_x}$, $\theta/x = 0.664/\sqrt{Re_x}$, $H = \delta^*/\theta =
  2.5916$, the $\sqrt x$ growth $\delta^*(4x)/\delta^*(x) = 2$, and the
  $\delta_{99}/\delta^* = 2.86$ consistency with the Blasius suite.
  *Asserts*: $10^{-3}$–$10^{-9}$.

### 5.24k Nuclear/astrophysical QED — `qed_nuclear_astro.rs`

Nuclear and astrophysical QED scenarios validated through the Fock/SIRK
machinery, using the same Hashimoto/SIRK solver as every other suite:

- **`qed_fermi_muon_decay_rate`** — the tree-level muon decay width
  $\Gamma = G_F^2 m_\mu^5 / (192\pi^3)$ from the four-fermion Fermi
  effective Hamiltonian.  Computes the lifetime $\tau = \hbar/\Gamma$
  and compares to the PDG value $2.197 \times 10^{-6}$ s.
  *Asserts*: relative error < 1%.
- **`qed_gzk_cutoff_threshold`** — the Greisen–Zatsepin–Kuzmin cosmic-ray
  cutoff: the threshold proton energy for $p + \gamma_{\text{CMB}} \to
  \Delta^+$ resonance, $E_p = (m_\Delta^2 - m_p^2)/(2\omega_{\text{CMB}})$.
  *Asserts*: $E_{\text{th}} \approx 6.8 \times 10^{17}$ eV (680 PeV).
- **`qed_lamb_shift_leading_order`** — the leading-order Lamb shift
  (2S$_{1/2}$–2P$_{1/2}$) of hydrogen: the $\alpha^5 m_e$ scale
  multiplied by $\ln(1/\alpha^2)$.  *Asserts*: estimate within 30% of PDG
  1.058 GHz (subleading terms account for the gap).
- **`qed_schwinger_anomalous_moment`** — the one-loop Schwinger term
  $a_e = \alpha/(2\pi) \approx 0.00116$, compared to CODATA
  0.0011597.  *Asserts*: relative error < 1%.
- **`qed_positronium_hyperfine`** — the leading-order QED prediction for
  the 1S triplet–singlet splitting $\Delta\nu = (7/6)\alpha^4 m_e c^2/h
  \approx 408.8$ GHz.  *Asserts*: exact match to the LO formula
  (higher-order corrections reduce this to the experimental 203 GHz).
- **`qed_schwinger_critical_field`** — the pair-production suppression
  factor $e^{-\pi} \approx 0.0432$ at the Schwinger critical field.

### 5.24l SU(2) confined-lattice gauge dynamics — `su2_gauge_dynamics.rs`

SU(2) Yang–Mills on the lattice, exercised through the
`yang_mills_lattice(2, g, 1)` Hamiltonian:

- **`su2_electric_flux_quantization`** — the even→odd energy gap is
  $\approx g^2/2$ at strong coupling.  Tested at $g \in \{2, 3, 4\}$;
  *asserts* relative error < 5%.
- **`su2_string_tension_scales`** — the log-log slope of the gap vs $g$
  is $\approx 2$ (the gap scales as $g^2$).  *Asserts*: slope in $[1.5,
  2.5]$ for each consecutive pair in $g \in \{2, 3, 4, 5\}$.
- **`su2_plaquette_expectation`** — the strong-coupling series
  $\langle P \rangle \approx \beta/2 - \beta^3/16 + 5\beta^5/768$
  with $\beta = 2/g^2$.  *Asserts*: $\langle P \rangle \in (0, 0.1)$ at
  $g = 4$, and the plaquette energy $1 - \langle P \rangle > 0.9$.
- **`su2_sector_purity`** — the maximal mutual overlap of even/odd Krylov
  chains vanishes (lattice parity is an exact symmetry).  *Asserts*:
  overlap < $10^{-6}$.
- **`su2_glueball_mass_ratio`** — the excitation gap (glueball mass)
  divided by $\sqrt{\sigma}$ (string tension from the even→odd gap).
  *Asserts*: ratio > 0.1 (positive, finite).
- **`su2_confinement_across_couplings`** — the even→odd gap is positive
  for all $g \in \{1.5, 2, 3, 4, 6\}$.  *Asserts*: gap > 0.

### 5.24m Quantum foam / Newtonian gravity overlap — `quantum_foam_ng_overlap.rs`

Graviton Fock-space tests at the boundary of quantum gravity and Newtonian
gravity:

- **`qf_ng_graviton_number_classical_limit`** — the graviton number
  eigenstates have energy $n\omega$: verified for $n = 0, 1, 2$.
  *Asserts*: $|E(n) - n\omega| < 0.1$.
- **`qf_ng_graviton_zero_point_energy`** — the Casimir energy difference
  $\Delta E = (\pi/2)(1/L - 1/L')$ for two graviton cavities.
  *Asserts*: $\Delta E > 0$.
- **`qf_ng_bohr_frequency_gravitational_orbit`** — the Bohr-frequency
  ratio $\omega_{21}/\omega_{32} = 27/5$ for gravitational orbits.
  *Asserts*: relative error < 1%.
- **`qf_ng_foam_fluctuation_scale`** — metric fluctuations $\delta g \sim
  (\ell_P/L)^2$: negligible at $L = 1$ m, $O(1)$ at $L = \ell_P$.
  *Asserts*: $\delta g(1\text{m}) < 10^{-50}$.
- **`qf_ng_graviton_number_conservation`** — the free graviton Hamiltonian
  is diagonal in the number basis; Ritz values include $n\omega$ for
  $n = 0, \ldots, 4$.  *Asserts*: each $n\omega$ is a Ritz value.
- **`qf_ng_coherent_state_classical_limit`** — the $|10\rangle$ Fock state
  has energy $10\omega$.  *Asserts*: $|E - 10\omega| < 0.1$.

### 5.24n Certified mass-gap suite — `qcd_mass_gap_certified.rs`

The proof-carrying half of the gauge-fixed formalization (replaces the
lattice-era Richardson/certified-table tests, superseded):

**What this suite does not establish** (2026-11-10 audit): the interval is
$14.88$ wide at $g=1$ ($\delta^o = 4.088$, $\delta^e = 3.350$) and $50.8$ wide at
$g=2$, against gaps of $0.0912$ and $1.244$. So $lo = -8.009 < 0$ — the T6
statement itself is **out of reach** here, and the emitter's own
`"certified_positive":false` says so. Two assertions that the earlier version
of this suite carried could not fail: "the certified window contains the exact
gap" (a 7.4-half-width window contains everything near zero) and
`contains_measured()` (true by construction — the width *is* the sum of the
sector widths, as the library's own doc says). They are replaced by the
assembly identity, an explicit non-resolution pin, and the dense computation.

- **`qcd_mass_gap_certified_enclosure`** — computes: the two R-sector SIRK
  solves (m = 12) at $g=1$ assemble into the T6 interval
  $[\theta^o_0-\theta^e_0 \pm (\delta^o+\delta^e)] = [-8.009, 6.866]$,
  which encloses the exact truncated gap $E_1-E_0 = 0.0912$. *Asserts*: the
  enclosure in both directions; the assembly identity $hi-lo = 2(\delta^o+\delta^e)$
  and $gap = \theta^o_0-\theta^e_0$ (a dropped term or swapped sector fails
  here); positivity of the exact gap; and the **non-resolution**
  ($\delta^o+\delta^e = 7.438 > 0.0912$, hence $lo \le 0$), pinned so the
  enclosure is never read as a certified gap — if it ever fails, the suite
  must assert `lo > 0` instead.
- **`qcd_mass_gap_window_cannot_resolve_the_gauge_fixed_gap`** — computes: the
  window across the truncation family (N ≤ 6, N ≤ 8) for $g \in \{1, 2\}$
  (0.0911 / 0.0912 at $g=1$; 0.850 / 1.244 at $g=2$). *Asserts*: containment at
  every (g, N); that the window **also contains the lattice value $g^2/2$**, so
  it cannot distinguish the two models; and the departure itself from the dense
  diagonalization ($|0.0912-0.5| = 0.41$ at $g=1$, $|1.244-2| = 0.76$ at $g=2$).- **`qcd_mass_gap_certificate_ndjson`** — computes:  `emit_gap_certificate_ndjson` emits three valid JSON lines (two Ritz
  certificates carrying $\theta$ and $\delta$, one assembly carrying gap and
  $\delta$) — the nanoda re-verification seam.
- **`the_certified_gap_lower_bound_needs_the_sector_ground`** — computes: SIRK
  driven on the **bounded** $P_N H P_N$ through the truncation-controlled entry
  point (`QuantumState::restrict_inner` + `solve_forward_sirk_truncated`) and
  the exact parity-resolved spectrum of that truncation. *Asserts*:
  the projected operator is self-adjoint ($10^{-12}$); at the gapless control
  $g = 0$, $N \le 6$, $m = 14$ both sector solves isolate their grounds and
  $lo = +0.189913 > 0$ against an exact gap of $0.189928$ — so positivity is a
  property of the **finite basis**, reachable at $g = 0$, and never evidence of
  a continuum gap; and with the odd start orthogonal to that sector's ground
  (overlap $7.5\times10^{-16}$) the solve converges ($\delta^o = 1.2\times10^{-7}$)
  to the odd *second* level and the assembly returns $lo = +0.526380$ against a
  true gap of $0.189928$. The second half is the measured counterexample to
  treating $lo > 0$ as a proof: Parlett's bound places *some* eigenvalue within
  $\delta$, not the lowest, so $\delta$ measures "converged", not "lowest" —
  a rigorous lower bound on a minimum needs an exclusion argument. T6 is now
  stated as conditional on that ground resolution (`mass_gap_spec`
  precondition 3, `certificate.rs` `GapCertificate::lo`); full table and the
  orientation caveat in `docs/MASS_GAP_SPEC.md` §6b.
- **Exclusion + Kato–Temple** (`certificate::certify_spectrum`,
  `mass_gap_spec::temple_lower_bound`, `certified_gap_lower_bound_with_exclusion`)
  — the way to *get* that witness. For an explicit finite matrix the Parlett
  intervals of all `n` eigenpairs are merged into disjoint clusters; `n`
  eigenvalues in `n` intervals makes each cluster's count exact, so its lower
  edge is rigorous and `second_eigenvalue_lower_bound()` is a `λ₂` bound (`None`
  for a degenerate ground). Temple then turns one Ritz pair into
  `λ₁ ≥ θ − r²/(β − θ)`, valid under `θ < β ≤ λ₂` and `r < β − θ`. Measured on
  the truncated gauge-fixed QYM (`g = 0`, `N ≤ 6`, `m = 14`): certified gap
  `0.189927960` against an exact `0.189927963`, versus `0.189913148` from the
  Parlett-width assembly — a *valid* positive gap for `H_N`, and only for
  `H_N` (the witness is an explicit dense matrix, so this cannot reach the
  continuum). See `docs/MASS_GAP_SPEC.md` §6c.
- **The campaign under that certificate**
  (`fock_sirk/tests/mass_gap_exclusion_campaign.rs`) certifies **4 of 15** grid
  rows (`g ∈ {0,0.5,1,2,3}`, `N ∈ {6,8,10}`, `m = 12`) when fed the truncated SIRK
  solve, and **10 of 15** when the identical certificate is fed matvec-only
  Lanczos on the same `H_N` (`certificate::lanczos_ritz`, 60 steps, same sector
  starts) — the three `g = 0` rows are the control, certifying a positive gap on a
  theory with no continuum gap. (The 60-step count is not cosmetic: at 40 the
  even residual was `8.5e-7` at `N ≤ 10`, which broke last-digit agreement with
  the exact gap — `0.036340485` against `0.036341228`.) In the Lanczos column every bound equals the
  exact truncated gap to the last printed digit (`r²/(β−θ) = O(1e-14)`), so the
  remaining slack is gone rather than merely small. The SIRK rows lose on the
  even-side Rayleigh quotient (`θᵉ₀` sits `9e-3…2.3` above `λ₀(even)` at
  `m = 12`), and **depth does not fix it**: the excess is `3.71e-1 → 3.97e-1 →
  3.99e-1` at `m = 12, 24, 40` with the residual flat at `8e-1`, because the
  forward chain's span stops growing (the `rank 10 of m+1 = 15` collapse). The
  five remaining rows are **not** a convergence problem: the odd ground sits
  *below* the even one inside `H_N` there, so `θᵒ₀ − θᵉ₀` is the negative of the
  truncated gap to machine precision and T6's orientation (odd above even) does
  not hold at all. Temple's inequality is sector-local, so the same assembly with
  the sectors **exchanged** (`temple(θᵉ₀, rᵉ, β_even) − θᵒ₀`, the odd side then
  needing no witness at all, since `λ₁(odd) ≤ θᵒ₀` is Rayleigh–Ritz) certifies
  `λ₀(even) − λ₁(odd)` in exactly those cells: **5 more rows**, each equal to the
  exact gap to the last printed digit (`0.030457603`, `1.243646566`,
  `0.022040554`, `0.956255682`, …), so **15 of 15** grid cells carry a
  certified gap and the sector that owns the ground is reported with it (asserted
  per cell that no odd level lies between the two grounds, which is what makes
  the bound the gap of `H_N` rather than a separation of two ground states). The
  tests pin each half: an orientation certifies exactly the cells whose ordering
  matches it, and the two counts sum to the grid. The matvec-only `λ₂` bounds are
  sound but **useless** here: `β = d₂ − ‖V‖_F`
  (`certificate::DiagonalExclusion`) gives `−552.8` against `θᵒ₀ = −2.825` at
  `N ≤ 12` (`n = 1820`), and the tightest count-free variant
  (`certificate::MatchingExclusion`, an edge-coloured matching split whose slack
  is degree-bounded rather than `√n`) gives `−312.5` there and `−41.7` / `−91.6`
  at `N ≤ 6` / `8` — *looser* than the Frobenius split at small `n`, 1.8× tighter
  by `N ≤ 12`, and never within an order of magnitude of the window
  `β ∈ (θ, λ₂]`. The reason is structural: `d₂ = 1` while `θ ≈ −2.8 … −1.9`, so
  the whole off-diagonal budget is `d₂ − θ < 4`, and any splitting bound charges
  at least one entry per class against a degree of 13–28. A `λ₂` bound is an
  eigenvalue *count*, and no choice of split substitutes for one. The count
  itself is reachable without a diagonalization: `certificate::inertia_below`
  eliminates the sparse `H − βI` under Sylvester's law of inertia, using each
  pivot's sign only when a running error bound cannot mistake it, and the
  campaign brackets the gap with no dense step at all — at `g = 1` the count is
  decided for every sector through `N ≤ 20` (`n = 4840`, fill 379, `4.0 s`), the
  bracket closes to all printed digits, and at `N ≤ 10` it equals the exact gap
  (`0.091073200`, `0.091161224`, `−0.273337089`). The rows past the old `N ≤ 16`
  cut now read: `N ≤ 18` **certifies** (`0.144512829`, `1.3 s`) and `N ≤ 20` is
  *not positive* (`−0.134821665`) — the odd ground sits above the even one in
  that truncation, the same orientation crossing the `N ≤ 10` row shows, reported
  as a verdict rather than as a refusal. The campaign's own 15 rows
  now run on it rather than on `certify_spectrum`: `β` is a bisection on the
  count (start at `θ + r`, grow until the count passes ``λ₂``, then 30 bisections
  to the largest deciding `β`), and the verdicts come out **identical**
  (4/5/6, 10/5/0, `+5` = 15/15) with the same bounds to the printed digits — so
  `O(n³)` is no longer anywhere on the certification path. `β` must be probed
  over a ladder of margins: a `1e-9` margin leaves one pivot undecidable at the
  last index, since the shift is then that close to an eigenvalue.
  **The bound, not the matrix, used to stop it — and that was an arithmetic
  bug (2026-11-10c).** The same elimination in plain `f64`, with no bounds at
  all, decides every size to `N ≤ 22`: smallest pivot `6.162, 7.147, 7.491` at
  `N ≤ 18, 20, 22`, one count below `β` each time, matching the dense count. The
  interval version refused because one `f64` per entry lets each step charge
  `u ≈ 1.1e-16` of its own value, and the elimination multiplies that charge
  along the fill: traced per step the pivots stayed in `10…38`, multipliers below
  `0.6`, no value above `1e2`, while the tracked error went `1e-14 → 1e-6 →
  1.96e3` and reached `4.1e16` at `N ≤ 22`. `certificate::Bounded` now carries
  its value as an unevaluated sum of two `f64`s (`hi + lo`, renormalized through
  `two_sum`/`quick_two_sum`/`two_prod` via `fma`), folding in only the
  `8u²·|value|` its renormalization can leave, so one step injects `u² ≈ 1.2e-32`
  instead of `u`; the interval bookkeeping and the refusal rule are unchanged,
  and the extra flops are invisible (`BTreeMap` insertion into the fill
  dominates: 1.95 s at `N ≤ 22` against 2.16 s before). The same trace now ends
  at `7.6e-15` against pivots of `10…38`, the worst bound-to-pivot ratio in the
  grid is `4.7e-10`, and **nothing in the campaign grid refuses**: both orderings
  decide through `N ≤ 24` (`n = 9464`, fill 534 RCM / 485 ND). The `#[ignore]`d
  reach and wall tests go further (2026-11-10d): `N ≤ 26 / 28 / 30`
  (`n = 21760`, fill 961 RCM / 927 ND) all decide under both orderings, with
  RCM at `bound/pivot = 1.6e-9 / 1.2e-6 / 2.0e-2` there and nested dissection at
  `1.2e-22 / 3.5e-21 / 2.9e-19`; nested dissection decides `N ≤ 33`
  (`n = 31161`, fill 1212, 52 s, `8.0e-13`), RCM **refuses** `N ≤ 32` after 216 s
  (last deciding size 30), and both refuse `N ≤ 34`. The refusal is still the
  bound, not the clock: at `N ≤ 34` nested dissection gives up 725 pivots from
  the end, where the trailing dense separator's own relative errors run from `0`
  (median `3.3e5`) to `1e15`. So the reach now differs by ordering
  (`30` RCM / `33` ND), and what ends it is the same accumulated rounding the
  two-term value made negligible at the grid's sizes. Symmetric power-of-two
  equilibration of `H − βI` (`D = diag(2ᵏ)`, an exact congruence, count
  unchanged at every size) is a measured **no-op**: the ratios come out identical
  to the printed digits (`4.689e-10 → 4.689e-10` at `N ≤ 24`, `1.248e-6 →
  1.248e-6` at `N ≤ 28`), so the growth is in the update chain's rounding, not in
  the matrix's scaling. Reaching past `N ≤ 30` first failed in the *harness*:
  `fock_state` normalized by `scale_and_add(1/‖ψ‖ − 1)`, whose coefficient rounds
  to `−1` once `‖ψ‖ = √(n!) ≥ 2⁵³` (occupation 30), silently capping every `N`
  this harness could build at 30; the amplitudes are divided out directly now.
  The two ranges are distinct *at that threshold*: `below == 1` only through
  `N ≤ 30`; at `N ≤ 32 / 33` the count still decides but reports three and four
  eigenvalues below `β`, because the 60-step Ritz value put `β` above `λ₂` as
  well as above `λ₁`. A `2×2` block-pivot fallback (used when no diagonal in the
  trailing block has a decidable sign, with its inertia from `det` and the trace)
  now counts `[[0,1],[1,0]]` instead of refusing, but it did **not** move the
  wall: at `N ≤ 34` at the loose `β` no determinantal sign was decidable either
  and the refusal still landed on the same index `34159`. **The wall was the
  shift, not the block (2026-11-11)**: every refusal above used `β = θ₀ + 0.5`
  from 60 Lanczos steps, and 60 steps is unconverged here (residual `0.05` odd
  `N ≤ 20`, `0.58` even `N ≤ 20`, `2.60` odd `N ≤ 30`), so `θ₀` was a loose
  upper bound on `λ₁` (`−11.8546` against the converged `−13.6716` at `N ≤ 34`)
  and the count was asked to factor `H + 11.35·I`, `1.8` above the ground rather
  than `0.5`. Doubling the step count until the Ritz *residual* is below `1e-9`
  (`converged_ground`, which asserts rather than falling back to a looser value)
  every one of those sizes decides with `below == 1` — odd `N ≤ 34` (fill 1298,
  `9.0e-13`, 70 s, `3.8e-19`), odd `N ≤ 36` (`n = 43320`, fill 1494, 129 s,
  `8.0e-18`), even `N ≤ 36` (`n = 48070`, fill 1604, 172 s, `5.2e-15`), odd
  `N ≤ 38` (`n = 53200`, `θ₀ = −15.447014`, 320 steps, 230 s, `2.0e-17`), even
  `N ≤ 38` (`n = 58730`, `θ₀ = −15.447425`, 295 s, `9.1e-18` — near-degenerate
  with the odd ground, the two `4.1e-4` apart), odd `N ≤ 40` (`n = 64680`,
  `θ₀ = −16.341870`, 394 s, fill 2080, `8.8e-17`), odd `N ≤ 42`
  (`n = 77924`, `θ₀ = −17.237774`, 620 s, fill 2309, `5.0e-14`) and odd
  `N ≤ 44` (`n = 93104`, `θ₀ = −18.138131`, 978 s, fill 2675, `1.5e-14`),
  `N ≤ 46` (`n = 110400`, `θ₀ = −19.039563`, 1552 s, fill 3120, `5.8e-14`) and
  `N ≤ 48` (`n = 130000`, `θ₀ = −19.944042`, 2390 s, fill 3458, `5.9e-14`);
  the even block under its **own** `β` reports `below == 1` from `N ≤ 20`
  (`n = 5786`, `θ₀ = −7.512462`, fill 358) up through `N ≤ 40` (`n = 71071`,
  fill 2218, 479 s, `6.4e-17`), `N ≤ 42` (`n = 85261`, fill 2460, 795 s,
  `1.3e-14`) and `N ≤ 44` (`n = 101476`, `θ₀ = −18.137463`, 1214 s, fill 2958,
  `8.4e-15`). So the reach is `48` in the odd block and `44` in the even one —
  **the ladder has not stopped, it has become expensive**: the last rows still
  carry fourteen orders of headroom to the refusal rule, and the ratio is *flat*
  (`5.8e-14` → `5.9e-14`) while the price climbs — the certified-witness range is
  at least that rather than `30`. The `562 s` even refusal was that matrix at the
  *odd* threshold. What grows is the price: in the odd block the count alone goes
  `70 → 129 → 230 → 394 → 620 → 978 → 1552 → 2390 s` (~1.6× a shell) with fill
  `1960 → 2080 → 2309 → 2675 → 3120 → 3458`, the even curve runs
  `295 → 479 → 795 → 1214 s` with fill `1960 → 2218 → 2460 → 2958`, so the next
  odd shell is ~`3800 s` and is left unrun rather than unwalled. The
  ordering split survives the correction
  and is now **pinned rather than bracketed**: RCM decides `N ≤ 32` at its own
  converged `β` (fill 1141, `θ₀ = −12.777793`, residual `7.6e-13` in 320 steps,
  ratio `2.6e-2`, 198 s — the largest ratio in the campaign, but still below
  one, so a valid witness) and refuses `N ≤ 34` — asserted by
  `the_converged_shift_does_not_rescue_rcm_at_34`, which hands RCM the same
  `θ₀ = −13.671622` (residual `9.0e-13`) and requires `None` back — while nested
  dissection decides `44`; so RCM's reach is bracketed to `(32, 34]` and the
  even block at `N ≤ 30` decides under RCM only at ratio `1.8e-2` against nested
  dissection's `5.3e-18`.
  `the_converged_shift_decides_where_the_loose_one_refused` (`#[ignore]`d, 707 s,
  rows 32 RCM / 34 / 36 odd / 36 even),
  `the_converged_shift_reaches_38_in_both_blocks` (623 s),
  `the_converged_shift_reaches_40_in_the_odd_block` (454 s),
  `the_converged_shift_reaches_42_in_the_odd_block` (689 s) and
  `the_converged_shift_reaches_44_in_the_odd_block` (1061 s) and
  `the_converged_shift_reaches_46_in_the_odd_block` (1715 s) and
  `the_converged_shift_reaches_48_in_the_odd_block` (2532 s) pin the odd rows
  above (all print their step count),
  `the_even_block_reaches_42_in_its_own_sector` (1413 s for both) and
  `the_even_block_reaches_44_in_its_own_sector` (1323 s) pin the even `40`/`42`/
  `44` rows,
  `the_converged_shift_does_not_rescue_rcm_at_34` (461 s) pins the refusal, and
  `the_even_block_certifies_a_witness_in_its_own_sector` (`N ≤ 20`) pins that 60
  steps leaves the residual above `1e-3` there, that the threshold needs more
  than 60 steps, and that it then lands under `1e-9` with a tighter `θ`.
  Nested dissection (`certificate::Ordering`) cuts the fill by 6–27 % on the grid
  and is 2–2.5× faster at the top, and it buys two sizes of reach; past the grid
  its fill advantage fades (652 vs 653 at `N ≤ 26`, 961 vs 927 at `N ≤ 30`),
  which is why fill is asserted only on the campaign's sizes. The permutation check on that ordering is a
  `debug_assert`, and it hid a real bug until this round: the recursive cut
  dropped the component it had just walked (`60 of 80` vertices at `N ≤ 6`), so
  every earlier nested-dissection number was measured on a truncated matrix and
  its `N ≤ 16` refusal was an artifact. The fix orders that component with the
  others, and `nested_dissection_orders_every_vertex_of_a_split_graph` now checks
  the permutation in release. Scratch the
  truncation hierarchy as a shortcut too: min–max makes
  `λ₂(H_N) ≤ λ₂(H_{N'})`, so a shallower truncation bounds `λ₂` from **above**.
  Two traps to keep in mind:
  `(n₀+n₁)` parity is **not** the reflection sector (its eigenvectors are the
  ±pair combinations, and at `g > 0` the three-operator terms break that parity
  entirely), and a leak check must be formed as an explicit residual —
  subtracting `Σdot²` from `‖Hu‖²` reports a spurious `2e-8` leak on an exactly
  invariant sector. The `g = 0`-only `truncated_parity_block` helper now takes
  the coupling, refuses `g ≠ 0` (pinned by a `#[should_panic]` test) and measures
  its own `H`-invariance (`‖(1−P) H P‖_F < 1e-10`), so it cannot be reused as a
  reflection sector where the three-operator terms break that parity. The
  crossing set is **not monotone in `N`** (`g = 2` crosses at `N ≤ 8` and not at
  `N ≤ 10`; `g = 1` the other way round), so a crossing cell is an oscillation
  of the truncation, not a size that a deeper `N` repairs — and the parity of
  the truncated ground must not be read as the vacuum's.
  → `docs/MASS_GAP_SPEC.md` §6d.

**No coupling certifies it** (measured sweep, 2026-11-10; full table in
`docs/MASS_GAP_SPEC.md` §6a). The interval is `[gap ± δ]`, so a stronger
coupling could in principle grow the gap past the width — it does not: `lo`
$= -8.01, -27.70, -61.99, -107.3, -210.4, -361.1, -783.4$ at
$g = 1, 2, 3, 4, 6, 8, 12$, i.e. $lo \approx -6.9 g^2$ against an exact gap
$\approx 0.09\,g^{3.8}$. Three further measurements say why this is the wrong
lever:

* the interval's **centre is negative at every coupling** ($\theta^o_0 <
  \theta^e_0$ although $E_1 > E_0$): the assembly differences two separately
  unconverged sector Ritz values, and the even (vacuum-start) one is the worse
  of the two;
* **depth does not fix it**: at $g=1$, $m = 12 \to 20$ moves $\delta^e$
  $3.35 \to 4.09$ and $lo$ $-8.01 \to -9.92$;
* **shift design cannot fix it**: `w_k = (H − z_k)w_{k−1}` spans
  $\{\psi_0, H\psi_0, \dots\}$ for *any* shift sequence, so $\theta$ and
  $\delta$ are shift-independent — five very different designs return
  $\theta_0 = -1.450523$, $\delta = 3.159$, pinned by
  `sirk_consistency_validation::shift_sequence_cannot_move_the_krylov_subspace`.

A pair-squeezed even-sector start lowers $\theta^e_0$ ($-1.531 \to -1.742$ at
$\alpha = 1$) but raises $\delta^e$ ($3.35 \to 4.27$), so $lo$ worsens. The
ground residual stays $O(1)$ at every depth tried, consistent with there being
no normalizable ground before truncation — the same continuum situation as the
$g=0$ case in §5.22 — and the SIRK solve has no `N` knob to truncate at.

### 5.24o Direct SIRK drive of the project's Hamiltonians — `sirk_hamiltonian_drive.rs`

The purest form of the program's numerics: every test runs the
Hashimoto/SIRK solver directly against a Hamiltonian from
`nested_fock_algebra::models` and checks that the *solver output itself* is
physically consistent.  No external formulas, no analytic shortcuts — just
SIRK on the gauge-fixed Hamiltonians.  This is the suite that validates the
engine end-to-end across all four systems.

- **`sirk_drive_ym_lattice_gap`** — SIRK ground/odd-sector energies on
  `yang_mills_lattice(2, g, 1)`; the even→odd gap satisfies the strong-
  coupling law $g^2/2$ to within 5%.  *Asserts*: $|\Delta - g^2/2| < 0.05\,\cdot g^2/2$.
- **`sirk_drive_ym_krylov_convergence`** — the same gap converges
  monotonically as the Krylov dimension $m \in \{2,3,4,5\}$ grows, and the
  $m=5$ gap agrees with $g^2/2$ to 2%.  *Asserts*: $\Delta(m)$ non-
  increasing; final gap within 2%.
- **`sirk_drive_qed_multimode`** — SIRK on `qed_free_photon([0.5,1,2,4])`
  resolves each single-photon excitation exactly at its $\omega$.  *Asserts*:
  vacuum $\approx 0$; $|E_k - \omega_k| < 0.1$ for every mode.
- **`sirk_drive_qed_cavity`** — SIRK on the `qed_cavity_frequencies`
  modes resolves all $n_{\max} = 4$ cavity modes at their analytic
  frequencies.  *Asserts*: $|E_k - \omega_k| < 0.1$.
- **`sirk_drive_qed_pair_production`** — SIRK on the `qed_pair_production`
  Hamiltonian yields a finite vacuum energy (non-normal-ordered structure).
  *Asserts*: $E_0$ finite.
- **`sirk_drive_qg_graviton`** — SIRK on `qg_free_graviton([0.5,1,2])`
  resolves each helicity mode at $\omega$.  *Asserts*: vacuum $\approx 0$;
  $|E_k - \omega_k| < 0.1$.
- **`sirk_drive_qg_3d`** — SIRK on the 3D gauge-fixed `gravity_hamiltonian`
  returns a finite vacuum (the cosmological-constant term).  *Asserts*:
  $E_0$ finite.
- **`sirk_drive_ng_chain`** — SIRK on `harmonic_chain(3, 1.5)` resolves the
  first excitation at $\omega$.  *Asserts*: vacuum $\approx 0$; $|E_1 - \omega| < 0.1$.
- **`sirk_drive_ns`** — SIRK on `navier_stokes_hamiltonian(0.01)` returns a
  finite outer-enclosed vacuum (viscous damping terms).  *Asserts*: outer
  vacuum $E_0=0$ for the final enclosure and finite inner-sector diagnostics.
- **`sirk_drive_ym_residual_decay`** — the leading Ritz residual on the YM
  lattice strictly decreases as $m$ grows — the certified-interval
  convergence the gap theorem depends on.  *Asserts*: $r_0(m)$ non-increasing.
- **`sirk_drive_qg_ng_crosscheck`** — cross-system coherence: SIRK on the
  graviton Hamiltonian and on the harmonic chain at the same $\omega$ gives
  the *same* gap, connecting QG and NG at the free level.  *Asserts*:
  $|\Delta_{QG} - \Delta_{NG}| < 0.1$.

This suite is the definition of done for the engine: if any of these fail,
the SIRK implementation on that system's Hamiltonian is broken, regardless
of what the analytics claim.

### 5.24p Kerr photon blockade — `qed_kerr_photon_blockade.rs`

Cavity-QED nonlinear optics on the new builder `qed_kerr_cavity(ω, χ)`
(`H = ωa†a + χa†a†aa`), the canonical single-photon-source model. Because
`[H, N] = 0` each photon-number sector is 1-dimensional, so every SIRK
solve is exact and the assertions are to solver precision:

- **`qed_kerr_anharmonic_ladder_exact`** — the Ritz value in each sector
  $|n\rangle$ lands on the closed-form anharmonic ladder
  $E_n = \omega n + \chi n(n-1)$ ($n = 0..4$, three $(\omega, \chi)$
  settings).  *Asserts*: $|E - E_n| < 10^{-7}$.
- **`qed_kerr_photon_blockade_detuning`** — the transition energies are
  $\Delta_1 = E_1 - E_0 = \omega$, $\Delta_2 = E_2 - E_1 = \omega + 2\chi$,
  $\Delta_3 = E_3 - E_2 = \omega + 4\chi$: the first photon is resonant
  while the second is detuned by $2\chi$, the **photon blockade**
  (Imamoğlu–Schmidt–Woods–Deutsch 1997).  *Asserts*: each spacing to
  $10^{-7}$; the two-photon detuning $\Delta_2 - \Delta_1 = 2\chi$;
  resolvable ($> 10^{-3}$).
- **`qed_kerr_photon_number_conservation`** — real-time restarted-SIRK
  evolution of $|2\rangle$ conserves the norm, $\langle N \rangle = 2$
  (the $\chi$ term preserves photon number) and the energy
  $E_2 = 2\omega + 2\chi$ at every time.  *Asserts*: all to $10^{-7}$.
- **`qed_kerr_chi_zero_is_free_photon_sector`** — at $\chi = 0$ the Kerr
  cavity is the Cadabra-derived abelian QED sector itself: both builders
  (`qed_kerr_cavity(ω, 0)` and `qed_free_photon(ω)`, the U(1) reduction of
  $h = \tfrac12\pi^2 + \tfrac12 B^2$) give the identical photon
  ladder $\{n\omega\}$.  *Asserts*: $|E_{\rm Kerr} - E_{\rm photon}| < 10^{-9}$.

### 5.24p′ Driven sector & blockade statistics — `qed_blockade_statistics.rs`

The photon *statistics* of the driven QED gauge-fixed sector, extracted from
**the SIRK ground eigenvector** (the lowest Ritz pair of the projected
Hamiltonian, reconstructed via `h_proj` + `reconstruct`):

- **`qed_static_charge_ground_is_coherent_poissonian`** — the abelian
  gauge-fixed QED sector with a static charge
  (`qed_static_charge_interaction`, `H = ωN + g(B†+B)` from
  `docs/yang_mills_hamiltonian.cdb`) has the exactly-solvable coherent
  ground state $|-g/\omega\rangle$: $\langle N \rangle = \mathrm{Var}(N) =
  (g/\omega)^2$ and the Fano factor is exactly 1 (Poissonian), across three
  couplings.  *Asserts*: Fano $= 1 \pm 10^{-4}$.
- **`qed_kerr_blockade_sub_poissonian_antibunched`** — the same sector with
  the cavity-Kerr nonlinearity (the driven-Kerr builder
  `qed_kerr_cavity_driven`): at $\chi > 0$ the drive at the first transition
  cannot absorb a second photon, so the ground state is sub-Poissonian and
  antibunched — Fano $< 1$, $g^{(2)}(0) = \langle N(N-1)\rangle/\langle N\rangle^2 < 1$
  — and the Fano factor decreases monotonically as $\chi$ grows (stronger
  blockade).  *Asserts*: Fano $< 1 - 10^{-3}$, monotone in $\chi$.
- **`qed_kerr_statistics_return_to_poissonian_as_chi_vanishes`** — as
  $\chi \to 0$ the driven-Kerr ground returns monotonically to the coherent
  state (Fano $\to 1$): continuity with the abelian gauge-fixed sector.
  *Asserts*: $|\mathrm{Fano}(\chi = 10^{-6}) - 1| < 10^{-3}$; monotone.

### 5.24q Hong–Ou–Mandel bunching — `qed_hong_ou_mandel.rs`

Two-photon quantum-optics statistics on the existing `oscillator_beamsplitter`
with $\omega = 0$: the beamsplitter $H = J(a^\dagger_0 a_1 + a^\dagger_1 a_0)$
is twice the Schwinger SU(2) generator $J_x$, so evolution by $t$ rotates by
$\theta = 2Jt$; $\theta = \pi/2$ is the ideal 50:50 beamsplitter. All
predictions are exact quantum-optics results measured in photonics
laboratories:

- **`qed_hong_ou_mandel_bunching`** — two indistinguishable photons in the
  coincidence state $|1,1\rangle$ exit a 50:50 beamsplitter *bunched*:
  the spin-1 rotation has $d^1_{00}(\pi/2) = 0$, so
  $|1,1\rangle \to (|2,0\rangle - |0,2\rangle)/\sqrt2$.  *Asserts*:
  coincidence $P_{11} < 10^{-5}$ (the HOM dip), $P_{20} = P_{02} = \frac12$
  to $10^{-5}$, norm conserved.
- **`qed_beamsplitter_balanced_splitting`** — a single photon $|1,0\rangle$
  splits evenly at $\theta = \pi/2$: $P_{10} = P_{01} = \frac12$
  (spin-$\frac12$ rotation) and $\langle N_1 \rangle = \frac12$.  *Asserts*:
  all to $10^{-5}$.
- **`qed_beamsplitter_unitarity_energy`** — the $|1,1\rangle$ Krylov space is
  the *symmetric* $N = 2$ subspace $\mathrm{span}\{|1,1\rangle,
  (|2,0\rangle{+}|0,2\rangle)/\sqrt2\}$ where
  $H = \begin{smallmatrix}0 & 2J\\ 2J & 0\end{smallmatrix}$: exact spectrum
  $\{-2J, +2J\}$ reproduced by SIRK, and evolution along the full rotation
  conserves the norm and the energy $\langle H \rangle = 0$.  *Asserts*:
  spectrum to $10^{-8}$, norm/energy to $10^{-7}$.
- **`qed_hom_coincidence_curve_cos2_theta`** — the full coincidence curve of
  the HOM interferometer: $P_{11}(\theta) = |d^1_{00}(\theta)|^2 =
  \cos^2(\theta)$ at $\theta \in \{0, \tfrac\pi4, \tfrac\pi3, \tfrac\pi2,
  \tfrac{2\pi}3, \tfrac{3\pi}4, \pi\}$ — full coincidence at 0 and $\pi$,
  the dip to zero at the 50:50 point, half-way in between.  *Asserts*:
  $|P_{11} - \cos^2\theta| < 10^{-5}$ at every angle.
- **`qed_hom_bunching_from_abelian_gauge_fixed_hopping`** — computes: the
  same HOM physics predicted from the **Cadabra-derived abelian gauge-fixed
  Hamiltonian** instead of the separate beamsplitter builder: the
  beamsplitter generator is identified INSIDE `qcd_ym_hamiltonian(0)` as
  the number-conserving hopping sector of the $B^2$ cross-term
  ($-(a^\dagger_0 a_1 + a^\dagger_1 a_0)$, coefficient $-1$ per direction,
  asserted by filtering the builder's terms), and SIRK–Hashimoto on that
  sector (one solve + `time_evolve`, $m=10$) reproduces the full
  $P_{11}(\theta) = \cos^2\theta$ curve, the dip with
  $P_{20} = P_{02} = \tfrac12$, and norm conservation.  *Asserts*:
  hopping coefficients $-1$ to $10^{-9}$; $|P_{11} - \cos^2\theta| < 10^{-8}$
  at every angle; $P_{20}, P_{02} = \tfrac12 \pm 10^{-8}$.

The beamsplitter hopping is the number-conserving cross-coupling of the
abelian gauge-fixed field strength $\tfrac12 B^2 = \tfrac12(A_0-A_1)^2$
($-A_0A_1 \supset a^\dagger_0 a_1 + a^\dagger_1 a_0$); the *full* gauge-fixed
$B^2$ sector — including the pair terms — is verified directly on the
Cadabra-derived builder in §5.9.

### 5.24r TEGR graviton polarization — `qg_tegr_helicity.rs`

The graviton sector of the TEGR 3D gauge-fixed Hamiltonian
(`docs/qg_gauge_fixed_hamiltonian.cdb`, book.tex line 8190), realized by
`qg_tegr_hamiltonian`: each mode carries the normal-ordered 𝒮-sector kinetic
$c(B^\dagger B - \tfrac12(B^{\dagger 2}+B^2))$ with $c = \tfrac{1}{16}$, which
is $c(P^2 - \tfrac12)$ in quadratures — a pure momentum-squared operator whose
spectrum is the half-line $[-\tfrac{1}{32}, \infty)$ (bounded below,
continuous): the finite shadow of the essential self-adjointness of the
densitized d'Alembertian (Strichartz 1973). Each mode is one polarization
direction of the tetrad momentum; the two modes of `qg_tegr_hamiltonian(2)`
are the two transverse polarizations of the graviton in the linearized
theory (the helicity-±2 pair):

- **`qg_tegr_polarizations_degenerate`** — the two polarizations carry
  IDENTICAL 𝒮-kinetics, so the SIRK spectrum from $|1_0\rangle$, from
  $|1_1\rangle$ and from the symmetric one-quantum superposition coincide to
  solver precision — the helicity degeneracy of the graviton (one $|k|$, one
  frequency for both helicities).  *Asserts*: spectra identical to $10^{-6}$.
- **`qg_tegr_kinetic_continuum_edge_bounded_below`** — the exact sharpening
  of the loose “bounded below” band of §5.17: the ground from the vacuum
  never falls below the continuum edge $-c/2 = -\tfrac{1}{32}$ per mode
  (and $-\tfrac{1}{16}$ for two modes), is genuinely *negative* (the
  normal-ordered kinetic's ground is $-\tfrac{1}{32}$, not 0), and the
  resolved window keeps positive gaps.  *Asserts*: edge inequalities to
  $10^{-6}$, gaps positive.
- **`qg_tegr_flow_conserves_norm_energy`** — the 𝒮 pair terms populate both
  polarization ladders (each mode's $:\mathcal S^2:$ creates/annihilates
  pairs), yet the restarted-SIRK flow is unitary: norm and $\langle H \rangle$
  are conserved exactly.  *Asserts*: norm/energy to $10^{-7}$.

### 5.24s The outer-vacuum ground-state doctrine — `outer_vacuum_ground_validation.rs`

**Unified final-Hamiltonian convention.** For QYM, QED, QG, and NS, the final
Hamiltonian of record is the corresponding inner one-particle Hamiltonian `h`
(or its allowed scalar shift `h+cI`) enclosed at the outer Fock level:
`H = Σᵢⱼ hᵢⱼ C†(eᵢ) A(eⱼ)`. Creation is on the left and outer annihilation is
on the right. Thus the full final Hamiltonian, including inner pair terms,
annihilates the outer vacuum exactly. Inner pair-squeezed states are diagnostics
of `h`, never replacements for the outer-Fock ground state.


The **ground-state doctrine** of the nested Fock space, pinned for the four
program sectors. The full final Hamiltonian on the nested space is the
corresponding ONE-PARTICLE Hamiltonian $h$ (the sector's Hamiltonian on the
inner Fock space) **enclosed in creation (on the left) and annihilation (on the
right) operators**. This applies uniformly to QYM, QED, QG, and NS; the
one-particle operator is not replaced by an inner-only final Hamiltonian.

$$H = \sum_{i,j} h_{ij}\, C^\dagger(e_i)\, A(e_j),$$

with $e_i$ the inner one-particle basis — the outer second quantization
$d\Gamma(h)$. The one-particle Hamiltonian enters **verbatim**: no
normal-ordering modification of it; the only allowed change is **adding a
constant** (for QYM, to make the truncated one-particle spectrum positive).
Three structural clauses follow, each tested:

- **`outer_vacuum_annihilated_by_full_hamiltonian_all_sectors`** — the FULL
  Hamiltonian annihilates the outer vacuum $|\Omega\rangle$ identically:
  every term carries an outer annihilation operator rightmost, and
  $A|\Omega\rangle = 0$. *Asserts*: $\|H|\Omega\rangle\| < 10^{-12}$ for QYM
  at $g \in \{0,1,2\}$, QED (free photon), QG (scalaron field, gauge-fixed
  scalaron, densitized kinetic) and NS (Eulerian fiber).
- **`qym_outer_vacuum_ground_and_gap_at_all_couplings`** — with the constant
  $c$ lifting the one-particle floor to a fixed margin ($\lambda_{\min}(h +
  c) = 0.1$), the truncated nested matrix (vacuum ⊕ one-quanton ⊕
  two-quanton sectors) has the outer vacuum as its EXACT ground ($E_0 = 0$),
  the first excitation exactly at the margin (the mass gap measured from the
  vacuum), the two-quanton floor at exactly twice the margin (the
  symmetrized-sum structure), and the one-quanton sector equal to $h + c$
  verbatim. *Asserts*: sector equality $10^{-9}$; gap and floor to $10^{-6}$.
- **`qg_ns_outer_enclosure_vacuum_ground_structure`** — the same battery for
  QG and NS: the FINAL test Hamiltonian is the outer enclosure, and the
  vacuum-ground structure holds uniformly (scalaron field needs no constant;
  the gauge-fixed scalaron, the hyperbolic densitized kinetic and the NS
  fiber each need exactly one).
- **`sirk_vacuum_start_rank_collapse_and_gapped_one_quanton_ritz`** — the
  solver-level signatures. From the vacuum the forward Krylov sequence
  collapses to **rank 1** with all Ritz values exactly $0$ (the SIRK sees the
  exact eigenstate); from a one-quanton species superposition the window is
  a genuine cyclic space (rank $\ge 2$) whose Rayleigh–Ritz values all bound
  the sector levels from above and converge DOWN toward the gap. *Asserts*:
  rank-1/Ritz-0 at $10^{-8}$; Ritz floors above $\lambda_{\min} - 10^{-6}$
  (window length kept strictly inside the cyclic dimension — a dependent
  forward sequence's whitening produces ghost rungs, measured at $m = 8$).
- **`qym_one_particle_floor_requires_the_constant`** — the honest statement
  of what the constant compensates: the un-shifted one-particle floors are
  negative (the pair-squeezed levels), bounded below by the restored
  zero-point $-\mathrm{zp}(g)$ with $\mathrm{zp}(g) = 2 + g^2/8$ (from
  $\|B|0\rangle\|^2 = 2 + g^2/4$, halved by the $\tfrac12 B^2$).

*Reframing*: the inner-level "squeezed grounds" of §5.24a are one-particle
statements — what the constant shifts — not the ground state of the nested
theory. Its outer vacuum is a ground state when the specified inner
operator is nonnegative; strict absolute positivity gives uniqueness and a gap.
The shifted tests check that chosen model, not the unshifted physical edge. This same outer enclosure is
required for QED, QG, and NS final-Hamiltonian tests; their inner one-particle
operators are never presented as standalone full-theory Hamiltonians.

### 5.24t Full Standard Model through joint rational SIRK — `sm_full_hashimoto.rs`

The standalone scalar suite evolves one outer excitation of the continuous-momentum
fibre Hamiltonian. At unit widths and λ = v = 1, its Gaussian has mean 17/8 and
variance 553/32. The independent-jet comparison has variance 145/32. The exact
Mehler table and Rust shift-invert sweep cover the fibre operator. The response
charges in the sweep use sampled integrals. Validated full-action response intervals
and the spatial quartic coupling distinct momenta are separate research targets.
[Scalar Cadabra2 derivation](PHI4_ANALYTIC_PLAN.md) ·
[Scalar Hashimoto experiments](PHI4_NUMERICAL_PLAN.md).

**Current work order (2026-11-15):** [SM_RESEARCH_PLAN.md](SM_RESEARCH_PLAN.md), N6–N14,
and [the proof plan](../../timepiece/SM_ESA_COMPLETION_PLAN.md), SM0–SM9. The implemented
complete E1 operator and rational method are the baseline. Next work is an identified
physical/Mehler dictionary, full-action defect/rounding certificates, controlled basis/cutoff
studies and the actual joint physical constraint. Historical 37/41-test sweeps do not
establish a current passing total: source now declares 13 exact-action, 7 dictionary and
13 primary joint-SM tests, plus supporting suites. This update runs none of them.

The electric-only and matter-density Q probes are not the full joint BRST charge; the
44-state longitudinal band leaks under H. A Coulomb block/penalty spectrum is diagnostic
until the physical constraint reduction is derived. Total matter fermion number is distinct
from electromagnetic charge. Keep these scopes when interpreting the recorded values;
small finite-matrix errors and zero first-image tails do not certify unbounded full flow.

The complete independent-coordinate inner operator is implemented in
`nested_fock_algebra/src/sm_full.rs` and enclosed once on the joint inner
boson–fermion basis. It retains all 163 bosonic coordinates, 40 field momenta,
49 squared forms, spatial Dirac derivatives, dynamical gauge–matter couplings,
and all four Higgs/Yukawa matrices on 96 complex CAR coordinates (192 real
Majorana components). No Majorana mass or duplicate antiparticle coordinate is
added. The actual manuscript Majorana spin frame has an executable matrix bridge.

Cadabra2 independently derives all components and exports 1,241 LaTeX expressions.
The mathhook import checks every coefficient against the native dictionary
before constructing the operator. The complete symbolic pipeline and the older
SM scalar templates were executed; `scripts/check-sm-symbolic` checks their
zero identities and exact fixture regeneration. See
[SM_FULL_IMPLEMENTATION.md](SM_FULL_IMPLEMENTATION.md) for the dictionary and commands.

`fock_sirk/src/joint_sirk.rs` uses actual resolvent vectors and the paper's
bounded-resolvent function formula. Hamiltonian Ritz compression is kept
separate. Finite basis/occupation windows compress this same full operator;
complete-image caching accelerates their shifted solves while preserving
outside-window action. Actual sparse vectors are reorthogonalized after Gram
whitening. No hidden amplitude threshold or interaction deletion enters this path.

| Primary test | What is checked |
|---|---|
| `sm_full_hashimoto_inner_outer_action` | Complete inner/outer one-particle action |
| `sm_full_hashimoto_sector_structure` | Outer vacuum, occupied Krylov action and two-particle sum |
| `sm_full_hashimoto_ritz_residual_enclosure` | Full residuals, independent shifted solves and bounded-resolvent function projection |
| `sm_full_hashimoto_budget_refinement` | Rational budgets, solve tolerances and occupation/window refinement |
| `sm_full_hashimoto_restarted_evolution` | Restart/time refinement, norms, energies and error diagnostics |
| `sm_full_hashimoto_interaction_mutations` | Missing sectors and action/cache resource failures |
| `sm_full_energy_is_conserved_along_the_sirk_evolution` | $\langle H\rangle$ drift of the compressed flow; every energy real |
| `sm_full_canonical_field_velocity_matches_momentum` | Ehrenfest $d\langle q\rangle/dt=\langle p\rangle$ plus the analytic $\langle q\rangle,\langle p\rangle$ |
| `sm_full_gauss_law_measures_the_electric_zero_point` | Electric-only probe $Q$, its nilpotency, the $Q^\dagger Q$ spectrum ($9$, $9.5$, $10$) and the zero-point reading of the gauge-fixing penalty |
| `sm_full_coulomb_gauge_eliminates_the_longitudinal_zero_point` | $Q^\dagger Q=6\cdot\tfrac12\sum_g(\Pi_L^g)^2$, the exact longitudinal/transverse/Higgs split of the electric zero-point, and $H_C$ on the longitudinal vacuum |
| `sm_full_gauss_with_matter_charge_is_content_sensitive` | $\rho^a$'s exact window values in the four diagonal sectors, the content-sensitive penalty spectrum, and the gauge algebra on the density |
| `sm_full_fermion_number_superselected` | $[H,N]=0$ over five matter-number sectors, zero cross-sector matrix element, and $N=2$ on the window |
| `sm_full_interaction_energy_is_a_nonzero_bounded_share` | Free/interaction split of $H$, the Higgs/quark share of the window energy |

These are full-operator numerical implementation tests, with all nonzero gauge
couplings and fully populated complex generation matrices. Finite-reference
accuracy is reported separately from full-operator projection tails. The tests
are not ESA, infinite-mode, cutoff-removal or mass-gap certificates, and the
gauge-sector entries report the electric constraint's zero-point floor, the
matter density's effect on it, the Coulomb elimination of the longitudinal mode
and the matter-number superselection that survives, without constructing a physical
sector. Pruning is disabled; resource limits abort
instead of changing the Hamiltonian.

**Physics anchors on the recorded window.** Three of these tests ask what the
complete operator does rather than whether the solver is self-consistent.
Unitarity fixes $\langle H\rangle$: at $t=0.02$ on the 70-state window the
reference energy is `51.32175249999999` and the drift of the compressed flow is
`3.2670754990249407e-11` after one step and `5.186961971048731e-13` after two,
with every energy real to `1e-9`. Ehrenfest's theorem for $q=a+a^\dagger$, with
the canonical momentum of this dictionary $p=i(a^\dagger-a)/2$, gives
$d\langle q\rangle/dt=\langle p\rangle$. The test starts from the two-universe
state $(|0\rangle+e^{i\pi/4}|1\rangle)/\sqrt2$ on `coord::g(0,0)`, whose analytic
values $\langle q\rangle=\cos(\pi/4)=0.7071067811865475$ and
$\langle p\rangle=\sin(\pi/4)/2=0.3535533905932737$ are asserted to `1e-12` (the
second pins the momentum normalization that $[q,p]=i$ requires). The measured
velocity converges to $\langle p\rangle$ as the window closes — defect
`2.0395e-1` (cutoff 1, 72 states), `2.8678e-2` (cutoff 2, 325 states),
`4.3185e-3` (cutoff 3, 936 states, opt-in as below) — while the reported leading
action tail falls `9.93 -> 7.55 -> 3.09`: the residual is the window's omitted
action, not the solve.

**Gauss's law measures the electric zero-point.** The BRST charge of this
representation is $Q=\sum_g G_g c_g^\dagger$, with $G_g$ the three spatial gauge
momenta of one temporal-gauge sector. The ladder matters: `sm_brst_charge` writes
`InnerFermionAnnihilate`, which is the ghost *raise* in the filled-sea convention
of `ym_brst_charge` and is zero on a ghost-free state, so with it $Q$ annihilates
every state of this dictionary and says nothing about Gauss. The ghost reference
here is the empty set, where the raise is `FermionCreate`; with that ladder
$Q|\psi\rangle=0$ *is* Gauss's law, and the test measures the verdict:
$\|Q|{\rm gs}\rangle\|=3.005099133178078$ at $\theta_0=49.7633053378465$, while
$Q^2=0$ exactly and $\|Q{\rm gs}\|^2=\langle{\rm gs}|Q^\dagger Q|{\rm gs}\rangle
=9.030620800227668$ to `1e-9`.

That is the *electric* constraint. The other half is `-g_a rho^a` with
`rho^a = psi^dagger T^a psi`, and the window is not matter-frozen: it holds 23
distinct matter contents with `N = 2`, so the density is a genuine operator.
`sm_full_gauss_with_matter_charge_is_content_sensitive` adds it, with the
generator matrices and couplings of the Hamiltonian's own covariant derivative.
On the window `rho^a` is diagonal in all twelve sectors and non-vanishing only
in the four that act diagonally on definite matter content — colour `T^3` and
`T^8`, weak `T^3`, hypercharge — with the dictionary's values exactly:
`0.3*{-1/2,0,1/2}`, `0.3*{-1/\sqrt3,1/(2\sqrt3)}`, `0.2*{0,1/2,1}`,
`0.15*{-5/6,-1/3,1/6}`. The eight off-diagonal generators compress to exactly
zero, i.e. the window is not closed under gauge rotations.

The constraint then changes character rather than shifting by a constant. The
penalty floor drops from `9` to `8.937718492951`, *below* the electric
zero-point, its spectrum spreads from three values to ten (multiplicities
1/1/2/4/4/9/10/12/12/15), and the ground state's violation rises from
`9.030620800228` to `9.232585715293` (`\|Q|{\rm gs}\rangle\|` from `3.005` to
`3.038517025671`). A lower floor with a higher ground state is what a
content-sensitive functional looks like: the least-violating state is no longer
the gauge vacuum. `\|Q{\rm gs}\|^2=\langle{\rm gs}|P|{\rm gs}\rangle` still
holds to `1e-12`. Nilpotency does *not*: with one ghost mode per sector and no
antighost or cubic term, `\|Q^2{\rm gs}\|=0.139204403714`. What is checked
instead is the algebra the matter term brings,
`[rho^0,rho^1]=0.045i=i g_s^2/2` and `[rho^8,rho^9]=0.04i=i g_w^2` on the
seed, with `[rho^2,rho^{10}]=0` for the two Cartan directions; the cubic ghost
is what would cancel `[G_g,G_h]=i g_{gh}f^{ghk}\rho_k`.

The compressed $Q^\dagger Q$ is positive semidefinite with floor
$9.0=12\text{ sectors}\times3\text{ components}\times\tfrac14$ — the free
electric zero-point of the gauge vacuum — and its spectrum takes exactly three
values, `9`, `9.5`, `10`, with multiplicities `44/12/14`. It therefore *counts
gauge quanta* on top of a constant, by half a quantum per excited component, and
the floor is a zero-point rather than a constraint gap: $H+\lambda Q^\dagger Q$
shifts every energy by $\lambda\cdot 9$ (measured `9.0226`, `90.0697`, `900.089`
for $\lambda=1,10,100$, relative excess `2.5e-3`, `7.7e-4`, `9.9e-5`) and selects
no state. $\langle{\rm gs}|Q^\dagger Q|{\rm gs}\rangle=9.0306$ is the ground
state's small excited-component population above the floor, not a charge
violation. The structural reason a normalizable $G|\psi\rangle=0$ does not exist
is separate: the generator is a field momentum, and $p=i(a^\dagger-a)/2$ has
continuous spectrum on the oscillator. Note what this does *not* mean — the
missing piece is not a matter current. Adding the charge density (a bounded
bilinear) to $G$ leaves it a Fock operator with continuous spectrum and therefore
still no kernel; the local constraint is not imposed on states but **solved**, and
this dictionary quantizes the gauge fields `coord::g/w/b` (24+9+3 coordinates)
with their canonical momenta but carries neither ghost nor matter charge, so its
$Q$ measures the electric constraint only.

**Coulomb gauge: the eliminated mode is a constant on the longitudinal vacuum.**
Solved is the operative word, and the next test does it. With
$G_g=\sqrt3\,\Pi_L^g$ and $\Pi_L^g=\sum_i\Pi_i^g/\sqrt3$, the penalty is the
longitudinal electric energy up to a factor, $Q^\dagger
Q=6\cdot\tfrac12\sum_g(\Pi_L^g)^2$ (checked to `1e-12`) — which is why its floor
is a zero-point and not a constraint functional. With $\rho=0$ the constraint
determines $\Pi_L=0$, and the Coulomb-gauge Hamiltonian is
$H_C=H-\tfrac12\sum_g(\Pi_L^g)^2$. The electric zero-point splits exactly:
$12\cdot\tfrac18=1.5$ longitudinal $+12\cdot2\cdot\tfrac14\cdot\tfrac12=3$
transverse $+4\cdot\tfrac18=0.5$ Higgs $=5=40\cdot\tfrac14$. On the
44-dimensional $P=9$ eigenspace $\tfrac12\sum_g(\Pi_L^g)^2=1.5\cdot I$ to
`1e-12`, so $H_C$ reproduces those window energies shifted by exactly
`1.5000000000000782` (`49.85526760389873 -> 48.35526760389865`), and that
restricted minimum lies above $\theta_0$ — the ground state is not in the
longitudinal vacuum. Off that sector the elimination is not a constant: the ground
state has $\langle\tfrac12\sum(\Pi_L)^2\rangle=1.5051034667046121$, so $H_C$
gives it `48.258201871141885` rather than $\theta_0-1.5=48.2633053378465$. The
same-energies statement holds exactly on the sector the gauge-fixed theory keeps,
and fails by `5.1e-3` where it does not apply.

**The whole 44-state band, and why it is a block.** The same test resolves the
sector completely rather than at its minimum. $H_C$ shifts every one of the 44
energies by `1.5` (worst `1.35e-13`, so the identity is not a statement about
the lowest level alone); the band's floor `49.85526760389873` lies
`0.09196226605223` *above* $\theta_0=49.7633053378465$ — the ground state buys
that `0.092` with a longitudinal excess of `1.5051 > 1.5`; the band's width is
`3.0218401376237907`, and its splitting from the floor is `1.4664848961` (x4),
`1.738019`, `1.738985`, `1.900696`, `1.916485` (x5), `2.197540`, `2.256485`
(x5), `2.361189`, `2.374360` (x23), `3.021840`. Two further measurements stop
that band from being read as the theory's transverse spectrum. First, $H$ does
not preserve the sector: $\|(1-P)HP\|=0.6234981956669964$, so Coulomb gauge
cannot be imposed by *restricting states* — the longitudinal mode has to be
eliminated from the operator, which is what $H_C$ does, and the block is the
right object only through that construction. Second, the transverse zero point
is not fixed on the band: $\|\tfrac12\sum_T p^2-3\|=3.984344362627306$ across
the sector (the Higgs analogue is `1.224744871391589` $=\sqrt{3/2}$), so the
spacings are not a free transverse ladder. The seed's exact `3.0` is a seed
expectation, not a sector constant.

**Charge superselection is the statement that survives, and it is an operator
statement.** The recorded window is a single charge sector: all 70 states carry
the seed's two matter fermions, so $N=2\cdot I$ there and no charge-variance
assertion inside it could fail. The anchor is therefore off-window, on probes with
$N=0,\dots,4$: $[H,N]$ vanishes with relative defect `9.059259100241536e-16`, and
$H$ has zero matrix element between different sectors (20 ordered pairs, worst
exactly `0.0`). This is what makes the fixed-charge truncation
`project_occupation` exact rather than approximate, and it is the only gauge- and
charge-sector claim this record supports.

**The interaction share of the window energy.** Each form contributes
$w(\sum\text{monomials})^2$ in operator order, so splitting the ordered monomial
pairs by total degree reproduces $H$ exactly (checked on the seed to `1e-10`) and
separates the free part (degree $\le 2$, including the canonical $\tfrac12P^2$)
from the interaction part (degree $\ge 3$, which contains every gauge–matter and
Yukawa coupling). On the window ground state $\langle H\rangle=49.7633053378465$,
where the interactions contribute `2.8394046237857826` (**+5.706%**) and the
Higgs/quark Yukawa block alone `-1.4425259347888656e-2` (**-0.029%**): present,
nonzero and far from dominating, inside the truncated-reference scope of this
section.

**Cost.** The primary block runs in **113.62 s** (`--test-threads=1`, thirteen
tests) on the 2026-11-09 host, against 329.92 and 335.74 s for the earlier
eight-test block; the Gauss, matter-density, Coulomb-gauge, superselection and
interaction anchors cost `1.2`, `1.8`, `1.0`, `1.1` and `2.9` s. Two levers keep
it there without dropping evidence: the four occupation-cutoff tails are computed
directly from the first complete action image — the tail the solver reports *is*
the part of $H|\psi_0\rangle$ its window omits — with one 230-state solve
cross-checking that report, and the
936-state Ehrenfest point is opt-in via `SM_FULL_WIDE_CUTOFFS=1`, where it
reproduces `4.31846279135123e-3` and takes the block to 234.36 s. The wide tier
end to end exited 0 in **7:39.52** at a peak of **8.10 GB**, with the example
measured at 23.31 s / 2.19 GB (cutoff 2), 65.77 s / 5.19 GB (cutoff 3) and
111.72 s / 7.01 GB (cutoff 4). The rational budget grid keeps $m=2$ and $m=4$;
the tighter $m=5$ budget is *less* accurate (`5.9e-7` against `4.2e-7`) and is no
longer solved by default.

The older `sm_validation.rs` and Higgs-mechanism suites retain their reduced
comparison meanings. Independent field/momentum modes, contraction-dropping
ordering, fixed mass inputs and radial whole-line states in those APIs are not
the full-SM acceptance path. Construction checks in `sm_gauge_fixed_validation.rs`
and the exact-action suite support the primary rational tests.

### 5.24u Legacy SM inventory, ghost and input-mass checks — `sm_validation.rs`

Historical companion, separate from the complete implementation in §5.24t: the
collective-coordinate budget, the temporal-gauge BRST ghost sector, and the
complete electroweak polarization mode budget. Four tests (in the same
suite):

- **`sm_db_163_mode_budget`** — arithmetic pin of
  $D_B = 3_{(x)} + 96_{(\rm SU(3))} + 36_{(\rm SU(2))} + 12_{(\rm U(1))} +
  16_{(\phi)} = 163$ (`SmModeBudget::standard()`; book.tex $\mathbb{R}^{99}$
  convention applied to `faris_lavine_n_sm.cdb`): field-ladder modes tile
  $[0,160)$ disjointly; ghost budget $8{+}3{+}1=12$ lives in
  $\mathbb{Z}_2^{D_F}$ (**not** in $D_B$).
- **`sm_full_free_field_structure`** — free quadratic Hamiltonian
  $H=\sum_{i=0}^{159}\omega_i:n_i:$ on the full 160 field-ladder modes:
  160 terms, $\langle0|H|0\rangle=0$, one-quanton energy $=\omega$ on every
  sampled mode (including sector boundaries 24 / 96 / 148 / 159), three-quantum
  energy $=3\omega$.
- **`sm_brst_ghosts_nilpotent`** — `sm_brst_charge()` =
  $\sum_f P_f\,c^\dagger_f$ (Gauss × ghost-raise on disjoint color/gen
  blocks, `ym_brst_charge` pattern) plus the SU(3) cubic
  $f_{abc}\psi^\dagger_a\psi^\dagger_b\psi_c$ (book.tex:7089): all 12 ghosts
  appear; $\Omega^2=0$ on SU(3)/SU(2)/U(1) ghosted probes and a multi-ghost
  probe ($\|\Omega^2\psi\|<10^{-9}$); $\Omega$ maps ghost-free probes to zero —
  structural, since every term carries a ghost leg, and **not** a Gauss-law
  statement (see the ladder caveat below).
- **`sm_weak_boson_polarizations`** — full electroweak polarization budget
  $W^\pm(2\times3)+Z(3)+\gamma(2)=11$ modes (`sm_weak_polarization_table`):
  PDG masses $m_W=80.377$, $m_Z=91.1876$, $m_\gamma=0$; one longitudinal
  mode each for $W^+,W^-,Z$ (Goldstone-dressed, same mass as the transverse
  pair); exact transverse degeneracy; gap $m_Z-m_W$; vacuum energy 0; SIRK
  Ritz spectrum on a $W$–$Z$ superposition Hermitian, finite, bounded below.

*Non-claims for §5.24u*: the 163-coordinate interacting Hamiltonian is
inventory + free realization only — **not** diagonalized; the BRST charge is
the residual Gauss × ghost form (abelian nilpotency exact; the cubic SU(3)
piece is emitted with the standard $f_{abc}$ generating set, Lean
`ChapterGhostField` / `GaugeSymmetry` own the full nilpotency proof); PDG
$W/Z$ masses are tree-level benchmarks.

*Ladder caveat (2026-11-09).* `sm_brst_charge` writes its ghost leg as
`InnerFermionAnnihilate`, which is $\psi^\dagger$ only in the filled-sea
encoding (ghost states are holes, "annihilate" removes a hole). On an
**empty**-ghost reference — the one the complete-implementation dictionary
uses — that operator is zero on every state, so $\Omega|\psi\rangle=0$ is true
of everything and certifies nothing. Read the annihilation of ghost-free probes
in §5.24u as the structure of the charge, not as confinement to a physical
sector; the same charge with `InnerLadder::FermionCreate` on the empty
reference measures the Gauss violation instead (§5.24t, measured $3.005$ against
$0$).

### 5.25 The assumption ledger: match / fail / non-claim per system

This is the honesty sheet. For each of the four systems it states: what is
tested through SIRK **without further assumptions**, what the predictions are
(with uncertainty), where they MATCH experiment or other approximations, and
where they FAIL or are NOT claimed — and why. The rule (pinned by
`assumption_ledger.rs::perturbation_theory_scope_map`): a failure is never
hidden by loosening a tolerance or changing the model; the regime and the
reason are documented, because no model or approximation method is good or
efficient for every problem (perturbation theory is great for QED, not for
the strong force).

| System | Gauge-fixed Hamiltonian (from the action) | Tested WITHOUT further assumptions | Predictions (with uncertainty) | Matches | Fails / not claimed | Why |
|---|---|---|---|---|---|---|
| **QED** | inner photon $h$ (including the abelian reduction), enclosed as $H=\sum h_{ij}C_i^\dagger A_j$ | outer vacuum 0; raw canonical sequence (all guards off) reproduces dispersion $\omega=\|k\|$, additivity, Rabi doublets exactly (§5.1, §5.24, `assumption_ledger`) | dispersion; Rabi splitting $2g$; collapse–revival $t_R = 2\pi\sqrt{\bar n+1}/g$; Coulomb $\delta E(r_1)-\delta E(r_2)$; UV-linear self-energy; driven-vacuum coherent statistics Fano $= 1$; blockade sub-Poissonian Fano $< 1$ (§5.24p′) | exact theory at machine precision; $g{-}2$, positronium, Lamb shift, Casimir, blackbody via the constants suite (§5.8) | wide-spectrum coherent-state revival under the RESTARTED solver loses ~9%/restart — the exact Poisson sum is the prediction, not the truncated solver; PT fails at strong coupling (SIRK departs — correctly, it is non-perturbative) | Gram-whitening conditioning over a huge eigenvalue range (solver regime, not a model limit); PT is the wrong tool at strong coupling |
| **QYM** | inner $h_{\rm final}=\tfrac12\pi^2+\tfrac12 B^2$, $B=(A_0-A_1)+\tfrac12 g A_0 A_1$, enclosed as $H=\sum h_{ij}C_i^\dagger A_j$ | outer vacuum 0; Hermiticity; bounded-below spectrum with positive gaps; $\pm g$ symmetry; Gauss-law superselection; BRST charge $\Omega = P\,b^\dagger$ nilpotent with $[H,\Omega]=0$ at $g=0$ (§5.2, §5.17, §5.19) | mass-gap signal $\approx g^2/2$ on the lattice truncation; abelian limit $=$ free Maxwell exactly (§5.9) | Cadabra-derived operator structure; $U(1)$ reduction to QED | the continuum mass gap is NOT claimed — $g^2/2$ is the strong-coupling lattice/truncation result; the brute-force full SU(3) form (76K terms, indefinite $-\tfrac12\pi^2$ in the $H_W$ convention) is NOT SIRK-tractable — the reduced $B(A)$ form is | confinement is a non-perturbative, truncation-sensitive statement; the abstract/indefinite forms are not a positive-definite Fock-mode basis |
| **QG(R²)** | inner scalaron/graviton/TEGR/densitized one-particle $h$, enclosed as $H=\sum h_{ij}C_i^\dagger A_j$ | outer vacuum 0; massive dispersion $\omega = \sqrt{k^2+m^2}$; group velocity $k/\omega < 1$; bounded-below positive-gap spectra (the ESA finite shadow); derivative-variable BRST fixing (§5.3, §5.4, §5.17, §5.20) | scalaron mass gap $m(\alpha)$ at $k\to0$ with certified intervals; classical content: perihelion 43.0″/cy, GPS 45.9 µs/day, Pound–Rebka 2.46e-15, deflection 1.75″, Yukawa $\tfrac13 e^{-mr}$ correction | CODATA/GR/experiment within published bands (§5.3, §5.4, §5.20) | the full TEGR $H_{\rm final}$ in abstract $\mathcal S/E/T$ variables is NOT SIRK-tractable — only the kinetic/quadratic forms are realized; one-particle ESA on the Hermite dense core is a Lean-formalization claim (`../timepiece`), the numerics see only the finite truncation | the abstract variables are not a Fock-mode ladder; ESA is an operator-domain statement, numerically only its finite shadow is visible |
| **NS** | inner quantized Euler one-particle generator enclosed as $H=\sum h_{ij}C_i^\dagger A_j$; | quantized Euler generator $\sum_i\{\pi_i, A_i\}$, $A_i = \sum_j u_j u_{ij} - \nu u_{12+i}$; Eulerian affine fiber with promoted derivative variables | Ehrenfest identity $i\langle[H,u]\rangle = 4\kappa\langle u\rangle + 4c$ exact; Newtonian decay $du/dt = -\nu k^2 u$; gauge condition $C_m = g_m - 2(m+1)u_{m+1}$ a constant of motion BY CONSTRUCTION ($[H,C_m]=0$); $\Omega^2=0$, $[H,\Omega]=0$ (§5.5–5.7, §5.17) | decay rate $\nu k^2$ to <2%; advection identity $d\langle u_0\rangle/dt = 8\langle u_0\rangle\langle u_1\rangle$; the classical fluid laws (K41, Poiseuille, Stokes, Blasius, Strouhal, Lamb–Oseen) as the fiber's classical content | experimental fluid-dynamics bands (§5.5) | the truncated flow LEAKS Ω-content (the bare flow from a ghost-carrying state grows $\|\Omega\psi\|$) — the BRST projector is required in the solve; gauge-condition drift $\propto dt^2$ under truncation; raw-SI stiffness demands restarts for full e-folds | Krylov truncation + finite precision — the exact flow conserves $C_m$ identically (verified: drift → 0 as $dt \to 0$) |

**How to read the "Fails / not claimed" column.** None of these are failures
of the model or the algorithm — they are the honest boundaries every method
has. Perturbation theory is great for QED but not for the strong force;
the restarted Krylov solver is exact in its stable regime and characterized
outside it; the abstract gauge-fixed forms are not Fock-mode ladders. The
unit-norm frame is admitted precisely because it changes no prediction in
the infinite-precision limit — it only addresses finite numerical precision
(§4.5, §5.24). Where an approximation IS the right tool (weak coupling, the
classical limits, the solvable sectors), the suites reproduce it to the
quoted precision; where it is not, the departure is asserted as the
non-perturbative content, not papered over.

---

### 5.26 NS/QG derivative convolutions and general SM product checks — `ns_sm_qg_momentum_convolution_validation.rs`

The spatial-derivative elimination applies to NS and QG only. SM rows
below test the general product identity; they do not extend that physical
elimination convention. Quartic inner products remain inside `h` before
outer enclosure, not four physical outer ladders or a new outer pair sector.

Ten pure-algebra tests pinning the discrete Fourier / convolution identities
that the derivative-variable elimination (Cadabra E1–E3, Lean
`BookProof.NsAdvectionConvolution`) and the SM Faris–Lavine degree split
depend on. No SIRK solve, no experimental bands — exact discrete identities on
small mode grids, tolerance class **exact arithmetic** (§6). DFT convention:
unnormalized forward `𝓕f(Q)=Σ f(x)e^{−2πiQx}`, product theorem
`𝓕(f·g)=(1/n)·(F⋆G)` with circular convolution `(f⋆g)[n]=Σ_m f[m]g[(n−m) mod n]`.

1. **`ns_product_to_convolution_theorem`** — `𝓕(f·g) = (1/n)(F ⋆ G)` on a
   16-point periodic grid (the Lean `fourier_mul_eq_convolution` form).
2. **`ns_advection_is_momentum_convolution`** — real-space `u·∂u` equals the
   mode sum `Σ_q i k(q) Û(q) Û(Q−q)/n` (Eulerian substitution `u′→iku`,
   the `fourier_advection_convolution` identity).
3. **`ns_momentum_conservation_p_eq_k_plus_q`** — check **E1**: sparse
   spectra on `{k1,k2}×{q1,q2}` convolve only on the sumset `{k+q}` mod n;
   outside support < 1e-12, explicit value at `p=k1+q1` matches the sum.
4. **`ns_transfer_weight_linear_in_q`** — check **E2**: the transfer symbol
   `q_j` is linear — homogeneous scaling `w(2q)/2=w(q)` and additivity
   `w(q1)+w(q2)=w(q1+q2)` on in-band modes.
5. **`ns_advection_integrand_degree_three`** — check **E3**: the integrand
   `q_j Û_j Û_i` scales as `t³` under simultaneous field+momentum scaling
   (degree order viscosity(1) < quadratic(2) < advection(3)).
6. **`ns_viscosity_diagonal_vs_advection_convolution`** — viscous `ν|k|²u_k`
   is strictly diagonal (perturbing `u[j≠m]` leaves `F[m]` unchanged to
   1e-15); advective convolution couples most output modes (CHECK 3d/7).
7. **`qg_fourier_elimination_degree_split`** — free graviton
   `qg_free_graviton`: vacuum 0, one-quanton energy exactly `|k|`,
   inter-mode hopping `⟨1|H|0⟩=0`, and the degree split diag(1) vs
   convolution-weighted(3).
8. **`sm_yukawa_momentum_vertex_and_quartic_split`** — **SM**: momentum
   triples with `a+b≡c (mod n)` are exactly `n²` of `n³`; `:φ⁴:` degree 4,
   `:π²:` degree 2; commutator coefficient degree 3 for `m=4`; reduced SM
   has a Yukawa three-leg vertex and a quartic term.
9. **`sm_free_field_modes_diagonal_in_momentum`** — full free SM field on
   160 modes: energy exactly `ω·n` for multi-mode Fock states; off-diagonal
   `|⟨9|H|3⟩|=0`.
10. **`sm_gauge_higgs_reduced_has_convolution_vertices`** — reduced SM has
    nonzero off-diagonal one-quanton couplings (mode mixing), ≥1 degree-4
    term, and comparison `N` has zero vacuum expectation.

*Non-claims*: these are discrete algebra identities, not continuum limits;
the DFT is O(N²) naive (no FFT crates); SM tests use sector realizations
(`sm_reduced_hamiltonian`, `sm_full_free_field_uniform`), not the full
`D_B=163` interacting Hamiltonian (§5.24u). Symbolic companions:
`docs/ns_qg_fourier_elimination.cdb` (E1–E3), `docs/VERIFY_FARIS_LAVINE_N.md`
CHECK 3/7.

---

## 6. The tolerance taxonomy

| Class | Typical tolerance | Examples |
|---|---|---|
| Exact identities | $10^{-9}$ – $10^{-12}$ | metrology triangle, Breit–Wheeler product, $\sqrt2$ velocity ratio |
| Derived constants | $10^{-3}$ – $10^{-6}$ relative | Chandrasekhar 1.44 $M_\odot$, ISCO 4397 Hz, LHC 8.33 T |
| Experimental bands | quoted windows | Sackur–Tetrode 153 vs 154.8, KamLAND suppression band, Alfvén band |
| Solver bands | documented profiles | displaced-oscillator levels, chirp RK4 <$10^{-4}$, Sackur quadrature $10^{-4}$ |
| **Theorem 4.1 certified bands** | measurement below a-priori envelope | `hashimoto_error_bands.rs` (§9); propagated certified intervals in the program suites |

A tolerance is never chosen to make an assertion pass; it encodes which of
these classes the quantity belongs to. Where a prediction FAILS to fall in
its class, the case is not hidden — it is carried in the assumption ledger
(§5.25) with its reason (solver regime, truncation, wrong approximation
tool).

---

## 7. Reading the Fock-space tests correctly

Two framework conventions matter when writing new tests:

1. **Inner vs outer construction.** A multi-occupation state must be ONE
   universe with correct inner occupation (`modes:{i:2}`), not two outer
   universes — otherwise number-operator additivity breaks. The inner-ladder
   construction gives $\langle 0|H|0\rangle = 0$ automatically (normal
   ordering strips the $[a,a^\dagger]$ zero-point).
2. **Derived fixtures, not transcriptions.** When a test compares compiler
   routes (CAS vs LaTeX vs builder), all fixtures must derive from the single
   source expression. A hand-transcribed LaTeX fixture once drifted from the
   Cadabra-derived Yang–Mills Hamiltonian and failed 19-vs-22 terms — the fix
   was structural (`qcd_ym_expression` as the sole source), not editorial.

---

## 8. Study: Ritz values above the resolved window (`ritz_edge_study.rs`)

**Question.** The shifted projection of the displaced oscillator returns Ritz
values *above* every physical level in the resolved window. Are they garbage?

**Answer: no — they are unconverged estimates of higher rungs, and their
behaviour is fully characterized by five properties now pinned by test:**

*P1 Bracketing.* In this model the Fock basis IS the eigenbasis, so any
normalized vector has Rayleigh quotient $\theta = \sum_n |c_n|^2 E_n$ — a
convex mean. Hence every Ritz value lies inside $[E_0, E_m]$, where $m$ is
the reachable occupation. No value can exceed the highest reachable rung.
*(Verified.)*

*P2 Conditioning wall.* Ground-level error vs window depth $m$ (measured):
$\mathrm{err}(4)\approx6\times10^{-6}$, $\mathrm{err}(6)\approx10^{-9}$,
$\mathrm{err}(8)\approx2\times10^{-6}$, $\mathrm{err}(10)\approx2\times10^{-3}$.
Convergence is NOT monotone: past the optimum, $\|w_k\| \sim \|H\|^k$ wrecks
the Gram conditioning and whitening truncation injects noise faster than the
bigger subspace helps. This wall is the reason long evolutions use restarted
short windows rather than one deep solve. *(Verified, profile pinned.)*

*P3 Climbing.* $\sup(\mathrm{Ritz})$ increases strictly with $m$ — the
topmost value moves up the ladder toward ever-higher rungs. *(Verified.)*

*P4 Mixture content.* Reconstructing the top-Ritz vector gives mean
occupation $\langle N\rangle$ well above the resolved window (mixed high-$n$
support), while its direct Rayleigh quotient reproduces the Ritz value — the
small-basis eigenpair genuinely represents a big-space vector with that
energy mean. For contrast, the ground vector reproduces the EXACT
coherent-state content $\langle N\rangle = \alpha^2 = (g/\omega)^2$ — the
machinery recovers dressing physics quantitatively. *(Verified.)*

*P5 Residual separation.* $\|H\psi-\theta\psi\|/\|\psi\|$ is tiny for
converged pairs and orders of magnitude larger at the top — they are
approximate eigenvectors of convergence-related quality, not noise.
*(Verified.)*

**Practical rule.** Filter Ritz values above $E_{\rm top\_resolved} +
\mathrm{gap}/2$ before level-placement assertions; treat the survivors near
the window edge as higher-rung estimates whose convergence improves with
deeper windows *up to* the conditioning wall.

**Follow-up (solver-enforced resolution).** The practical rule is now an API:
`resolved_ritz_values(tol)` selects pairs by true residual (see 3.5), and the
unit-norm frame removes the wall entirely for deep windows — so the edge
values can also be *converged away* by extending $m$, which is the theory's
own convergence knob. The displaced-oscillator suite now runs one $m=8$
window and asserts exactly the first three rungs resolve.

---

## 9. Theorem 4.1 error bands (`hashimoto_error_bands.rs`)

The paper this project implements (Hashimoto–Nodera, *Shift-invert Rational
Krylov method for an operator φ-function of an unbounded linear operator*,
JJIAM 2019 — mirrored at `../timepiece/Hashimoto.md`) proves the a-priori
SIRK approximation-error envelope (Theorem 4.1, Eq. 12):

$$\|\varphi_k(A)v - \mathrm{SIRK}_m(v)\| \le 2C\|v\|\, e^{-hm}\, E_m, \qquad C \in [2, 11.08]$$

with

- shifts $\gamma_j = N - hj > 0$ (the paper's ladder, NOT
  `shifts_for_range`);
- the SIRK rational family $R^{\mathrm{SIRK}}_{m-1} = \{p/q : \deg p \le m,\,
  q(z) = \prod_{j=1..m}(1 + hj\,z)\}$;
- $\Sigma$ = convex hull of the resolvent numerical ranges $W(X_j)$,
  $X_j = (\gamma_j I - A)^{-1}$;
- $f_{k,N}(z) = e^N \varphi_k(-z^{-1})$;
- $E_m = \min_r \|f_{k,N} - r\|_{\infty,\Sigma}$ — the best uniform
  approximation error of the target function by the whole SIRK family over
  $\Sigma$.

**How the tests realize it.**

1. *Faithful shifts.* With $A = -iHt$, the paper's resolvent maps as
   $\gamma_j I - A = it(H - i\gamma_j/t)$, so the solver is fed
   $z_j = i\gamma_j/t$ — the Krylov span equals the theorem's $Q_m$ exactly
   (inverse-free equivalence).
2. *$\Sigma$.* For Hermitian $H$ the numerical range of each $X_j$ is the
   segment through $1/(\gamma_j + it\lambda)$ for $\lambda$ over the spectral
   extent; hulling those segments over $j$ and padding to a rectangle gives a
   conservative box (sup over box $\supseteq$ sup over $\Sigma$ ⇒ band stays
   VALID).
3. *$E_m$.* Factoring out the fixed denominator turns the minimax into a
   weighted polynomial problem $\min_p \|(f\cdot q - p)/q\|_\Sigma$, solved by
   Lawson's iteratively-reweighted least squares (30 iterations) on a
   $240\times40$ grid in a Chebyshev tensor basis.
4. *Band edges.* $C \in [2, 11.08]$ gives (lo, hi); the measured relative
   state error $\|\psi_{\rm SIRK} - \psi_{\rm exact}\|/\|v\|$ against
   CLOSED-FORM evolutions must lie below `hi`.

**Models.** QED free-photon field (4 modes), QED Jaynes–Cummings
one-excitation Rabi manifold, QG Starobinsky scalaron band (two momenta), QG
free graviton (three modes) — all bounded, all with exact references.

**Representative output** ($N=8$, $h=0.5$, $t=0.8$):

```text
QG free graviton:  m=4  err 3.5e-3   hi(C) 1.78e4
                   m=6  err 7.2e-11  hi     6.53e3
                   m=8  err 8.3e-11  hi     2.08e3
                   measured decay slope c = 4.39  (theorem h = 0.500)
```

### 9.1 Why the ceiling is so large when the error decays exponentially in $m$

This is the most-asked question about the certified bars, so it gets its own
section. The measured error column DOES decay exponentially in $m$ — 3.5e-3 →
7.2e-11 → 8.3e-11 in the table above (the last step is already at the
solver's precision floor). The **ceiling** column also decays exponentially —
look at the ratios: $1.78\times10^4 \to 6.53\times10^3 \to 2.08\times10^3$,
each factor $\approx e^{-h\cdot2} = e^{-1} \approx 0.37$, exactly the
theorem's $e^{-hm}$ with $h=0.5$ and $\Delta m = 2$. The exponential decay is
IN the bound and working. What is enormous is the **prefactor**
$2C\|v\|E_m$ sitting in front of $e^{-hm}$. It is large for these particular
models for four structural reasons:

1. **The theorem's constants are tuned for the DISSIPATIVE regime.** The
   paper's sharp regime is $\mathrm{Re}\,\Lambda(A) \le 0$ (decaying
   semigroups), where the resolvents $X_j = (\gamma_j I - A)^{-1}$ have
   bounded numerical ranges that the SIRK rational family approximates
   tightly. Our models are UNITARY: $A = -iHt$ has its spectrum on the
   imaginary axis, the least favourable location for the paper's
   approximation argument. The bound remains valid (it is a theorem) but it
   is loose *by construction* — a rigorous ceiling, not an estimate.
2. **The hulled $\Sigma$ is a conservative box.** The theorem's $E_m$ is the
   uniform error over the convex hull of ALL resolvent numerical ranges,
   padded to a rectangle so that the sup over the box is $\ge$ the sup over
   $\Sigma$ (validity is never compromised). The box contains points far from
   the actual spectrum, where the rational approximant is poor, so $E_m$ is
   inflated — sometimes by orders of magnitude — relative to the error over
   the true spectrum.
3. **The $e^N$ normalization and the $k=0$ target.** For $\varphi_0$ (the
   propagator, $k=0$) the target is $f_{0,N}(z) = e^N e^{-z^{-1}\cdot(-1)}$-type
   — an oscillatory function of $z$ over the box — which the rational family
   approximates only to $O(1)$ uniformly; and the normalization $e^N$ with
   $N=8$ multiplies it. The constant $C$ can be as large as 11.08.
4. **The ceiling decays with the same exponential, so it shrinks toward the
   measurement as $m$ grows** — but the prefactor gap (here $\sim10^{7}$)
   means the ceiling only becomes numerically interesting at depths far
   beyond what unitary problems need.

**Why this does not matter for the certifications.** The guide reports BOTH
tiers deliberately:

- **A-priori tier (Theorem 4.1):** valid for every model and every $m$,
  requires no reference state, but on unitary problems its constants make it
  a loose ceiling — useful as a rigorous envelope, useless for separating
  nearby levels.
- **Sharp tier (Rayleigh–Ritz residual certificate):** $|\theta - \lambda|
  \le \|r\|$ (Parlett), computed from `ForwardSirkResult::ritz_residuals`
  from the stored Gram matrix alone. This is the tier that certifies the
  *actual* widths — $\le 10^{-9}$ (residual) in the table — and its power is
  what makes DISJOINT graviton/scalaron certified intervals possible.

**Production rule:** report both; separate levels with residuals, quote
envelopes as ceilings. The measured decay slope $c \ge h$ on every model that
has not saturated machine precision ($c = 0.70$, $0.75$, $4.39$ against
$h = 0.5$) is itself the empirical verification of the paper's central
qualitative claim — EXPONENTIAL decay in $m$ (vs polynomial for
Arnoldi/SIA/RK, Theorems 3.2/3.3) — and it is typically FASTER than the
guaranteed rate, because the true approximation error over the actual
spectrum is far smaller than over the conservative box.

### 9.2 Results: numerics + bands vs expected

All values are actual outputs of the suites ($N=8$, $h=0.5$ unless noted;
$t=0.8$ for evolution rows). The EXPECTED column quotes the mainstream value
TOGETHER WITH ITS SOURCE UNCERTAINTY BAND (experimental bar or declared
theory status), keyed as [E#] into the bibliography of §9.3.

**(a) Certified spectral predictions**

| Quantity | SIRK value | Certified bar (tier) | Expected ± source uncertainty [key] |
|---|---|---|---|
| QG scalaron gap, $k\to0$ ($\alpha=1$) | **0.800000** | ±2839 (T4.1 ceiling); ≤$10^{-9}$ (residual) | 0.800000 ± 0 — theory input $\alpha=1$ fixes it exactly [E1] |
| QG graviton $\omega(k=0.9)$ ⇒ speed $v_g$ | **$\omega/k = 1.000000$** | width ≲$10^{-6}$ (residual) | $c\cdot(1+\varepsilon)$, $\varepsilon \in [-3, +7]\times10^{-15}$ [E2] |
| QG scalaron $\omega(k=0.9)$, $m=0.55$ | **+1.054751** | width ≲$10^{-6}$ (residual) | $\sqrt{k^2+m^2}=1.054751 \pm 0$ — exact KG relation [E3] |
| QED Casimir cavity, worst level distance to $\omega_n=n\pi/d$ | **1.2×$10^{-10}$** ($m=8$) | inside band_hi 5.4×$10^3$ | levels exact in ideal cavity; plate interaction verified to ±1% [E4] |
| QYM abelian $\theta_0(g=+0.35)$ vs $\theta_0(g=-0.35)$ | −1.382280 vs −1.402071 | intervals OVERLAP (certified) | identical ± 0 — $A^1\to-A^1$ residual symmetry [E5] |
| QYM abelian low rungs $g=0$ ($\theta_0,\theta_1,\theta_2$) | −1.546148, −0.137582, +2.348642 ($m=9$) | nested certified windows | deepest-window reference; its own certified widths are the uncertainty band [E6] |

**(b) Theorem 4.1 envelope performance** (state error vs a-priori ceiling)

| Model | $m$ | Measured err | band_hi ($C=11.08$) | Measured slope $c$ | theorem $h$ |
|---|---|---|---|---|---|
| QED free photon (4 modes) | 4 / 6 / 8 | 3.5×$10^{-3}$ / 8.2×$10^{-9}$ / 8.3×$10^{-11}$ | 1.8×$10^4$ / 6.4×$10^3$ / 2.4×$10^3$ | **c=4.39** | 0.5 |
| QG free graviton (3 modes) | 4 / 6 / 8 | 3.6×$10^{-10}$ / 7.2×$10^{-11}$ / 2.2×$10^{-11}$ | 2.1×$10^4$ / 6.5×$10^3$ / 3.7×$10^3$ | **c=0.70** | 0.5 |
| QG scalaron band (2 modes) | 4 / 6 / 8 | 2.0×$10^{-12}$ / 0 / 0 | 1.7×$10^4$ / 7.3×$10^3$ / 3.1×$10^3$ | **c=0.75** | 0.5 |
| QED Jaynes–Cummings (Rabi) | 6 / 9 / 12 | 1.03×$10^{-2}$ (flat — reference convention offset, see note) | 8.2×$10^2$ / 7.7×$10^2$ / 1.7×$10^2$ | — (floor-limited) | 1.0 |

**(c) Certified dynamics**

| Observable | SIRK value | Certified bar | Expected ± source uncertainty [key] |
|---|---|---|---|
| NS laminar $\langle u\rangle$ after one e-fold | **+0.745713** ($m=14$) | ±8511 (T4.1 ceiling) | $u_0 e^{-1} = 0.735759 \pm 0$ theory-exact; laminar-decay experiments reproduce the $\nu k^2$ law to ≲2% [E7] |
| JC vacuum-Rabi angular freq. ($\delta=-0.35$, $g=0.18$) | node confirmed at predicted $t^*$ | — | $\Omega = 2\sqrt{g^2+\delta^2/4} = 0.5022 \pm 5\%$ — Brune-type cavity-QED precision [E8] |

Reading guide: the T4.1 bars are RIGOROUS CEILINGS whose constants are
tuned for dissipative problems — on these unitary models they are loose by
construction (see §9.1), while the SHARP residual tier (widths ≤$10^{-6}$
here) carries the separation power. Where an EXPERIMENTAL anchor exists it
comes with the published uncertainty band ([E2], [E4], [E7], [E8]); purely
theoretical expectations are marked ± 0 and their citations are to the
standard derivation.

### 9.3 Sources & uncertainty provenance for expected values

- **[E1]** Starobinsky, *Phys. Lett.* **B91**, 99 (1980): $f(R)=(M^2/2)R+\alpha
  R^2$ ⇔ scalaron mass $m^2=M^2/(12\alpha)$. With $\alpha$ a free Lagrangian
  parameter the dimensionless gap is exact; observational bounds on $r$
  constrain the physical $M$ but are irrelevant to this normalized check.
- **[E2]** Abbott et al. (LIGO/Virgo/Fermi-GBM/INTEGRAL), *Phys. Rev. Lett.*
  **119**, 161101 (2017): GW170817/GRB170817A gives
  $-3\times10^{-15} \le (v_g-c)/c \le +7\times10^{-15}$ — THE published
  uncertainty band used.
- **[E3]** Klein–Gordon dispersion $\omega^2 = k^2+m^2$: exact; textbook
  derivation in Peskin & Schroeder, *An Introduction to QFT*, ch. 2.
- **[E4]** Spectrum $\omega_n = n\pi/d$: Casimir, *Proc. K. Ned. Akad. Wet.*
  **51**, 793 (1948). Experimental status of the plate interaction: Lamoreau,
  *Phys. Rev. Lett.* **78**, 5 (1997) (~5%); Decca et al., *Phys. Rev. D*
  **75**, 077101 (2007) (±1%) — the ±1% band quoted.
- **[E5]** Residual symmetry $A^1\to-A^1$ of the Weyl-gauge
  Legendre-transformed abelian Hamiltonian: this project's Cadabra2 derivation
  (`docs/yang_mills_hamiltonian.cdb`; book.tex §8182 convention note).
- **[E6]** Bosonic Bogoliubov diagonalization of $:x^2:$ blocks: Bogoliubov,
  *Bull. Acad. Sci. USSR* **11**, 77 (1947); practical algorithm per Colpa,
  *Physica A* **134**, 377 (1986). Reference uncertainty = deepest-window
  certified width (self-consistency tier).
- **[E7]** Newtonian viscous decay $du/dt = -\nu k^2 u$: Landau & Lifshitz,
  *Fluid Mechanics* §15 (exact for Newtonian fluids); laminar spin-down
  measurements agree within ≲2% (standard viscous-flow benchmarks compiled in
  White, *Viscous Fluid Flow*, 3rd ed., ch. 3).
- **[E8]** Vacuum Rabi splittings: Brune et al., *Phys. Rev. Lett.* **76**,
  1800 (1996); review: Haroche, *Rev. Mod. Phys.* **85**, 1083 (2013)
  (Nobel 2012). Measured frequencies track the Jaynes–Cummings prediction
  within the ~5% experimental band quoted.

---

## 10. Sources

- CODATA 2018 fundamental constants; SI-2019 exact definitions ($h$, $e$,
  $k_B$, $N_A$).
- PDG 2024 review (masses, lifetimes, $\alpha_s$ world average).
- Zee, *QFT in a Nutshell* §I.3 (one-photon exchange → Coulomb).
- Peskin & Schroeder ch. 16 (running coupling, colour factors).
- Greisen (1966); Zatsepin & Kuzmin (1966) — GZK cutoff.
- Shapiro & Teukolsky, ch. 3 (Chandrasekhar mass).
- Peters (1964) — gravitational-radiation inspiral.
- Kolmogorov (1941); Blasius (1908); Roshko (1954); Schlichting,
  *Boundary-Layer Theory* (Blasius profile constants).
- Planck Collaboration 2018 (cosmological parameters: $H_0$, $\Omega_m$,
  $\Omega_\Lambda$, age 13.787 Gyr).
- Starobinsky (1980) — $R+R^2$ inflation; the e-fold count
  $N_e \approx \frac34 e^{\sqrt{2/3}\varphi}$.
- Bekenstein (1973); Hawking (1975) — black-hole entropy, temperature,
  Smarr identity; Bardeen, Carter & Hawking (1973).
- Jaynes & Cummings (1963); Glauber (1963) — coherent states, Poisson
  statistics, $\sqrt{n+1}$ Rabi ladder.
- Casimir (1948) — zero-point energy; $\zeta(-1) = -1/12$ (Abel
  regularization).
- Huang, *Statistical Mechanics* (Sackur–Tetrode, BEC, vdW).
- Abbasi et al. IceCube / Super-K; An et al. (Daya Bay); Ahn et al. (RENO).
- LIGO Scientific & Virgo, PRL 116, 061102 (2016) — GW150914 (chirp mass,
  $f^{11/3}$ scaling).
- Einstein (1915) — perihelion precession $6\pi GM/(c^2a(1-e^2))$.
- Schwinger (1951) — pair production; critical field $E_c = m^2c^3/(e\hbar)$.
- Petermann (1957); Sommerfield (1957) — the $(\alpha/\pi)^2$ anomaly
  coefficient; Laporta & Remiddi (1996) — the $(\alpha/\pi)^3$ term; CODATA
  2018 $a_e$.
- Creutz (1980) — Wilson loops, string tension, strong-coupling
  expansion; Wilson (1974) — lattice gauge theory; Bessel-function
  plaquette integral (e.g. Creutz, *Quarks, Gluons and Lattices*).
- Pagels & Stokar / PDG 2022 — $\alpha_s(M_Z) = 0.1179$, 1-loop running,
  $\Lambda_{\overline{\mathrm{MS}}}$; Morningstar & Peardon (1999) —
  $m_G/\sqrt\sigma = 3.55$ (lightest $0^{++}$ glueball).
- Hawking (1974) — evaporation $\tau = 5120\pi G^2M^3/(\hbar c^4)$;
  Bekenstein (1981) — the entropy bound $S \le 2\pi k_BRE/(\hbar c)$.
- Newton (1687), *Principia* — Kepler's laws, shell theorem, escape
  velocity; Chandrasekhar, *An Introduction to the Study of Stellar
  Structure* (uniform-sphere binding energy $3GM^2/5R$).
- Hagen (1839); Poiseuille (1840) — laminar pipe flow; Stokes (1851) —
  drag $6\pi\mu Rv$; Kolmogorov (1941) — $k^{-5/3}$, dissipation scale.
- Project docs: `AGENTS.md` maintenance checklist (S29–S39 entries map 1:1
  to suites).
