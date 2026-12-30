# Evidence — `||H\phi||` mass-gap estimator

Verified by Cadabra2 through the repo's subprocess seam (`prob_kernel::symbolic`).
Module: `mass_gap_norm_residual.cdb`. Tests: `prob_kernel/tests/mass_gap_norm_residual.rs`.

**A skip is not a pass.** All five tests `return` early with a `SKIP` message when
`cadabra2-cli` is absent. On a machine without the engine this file has verified
nothing. Get the engine with `nix-shell -p cadabra2`, or `cadabra2-cli` on `PATH`
(or `CADABRA_CLI`).

## The claim

Hermitian `H`, ground `E_0`, first excited `E_1`. Shift `H -> H - E_0 I`, so the
ground is at `0` and the gap **is** `E_1`. With `v` a normalized `E_1`-eigenvector
and `w = v + d`, `v ⟂ d`:

```text
  ||H w||^2  =  E_1^2 + ||H d||^2                                       (G)
```

## Witness

`H = [[1,1],[1,1]]`, acting as `H(x) = (x1+x2, x1+x2)`. Eigenvalues `0` (ground)
and `2` (first excited). `v = (1,1)` gives `H v = (2,2) = 2v` exactly, `|v|^2 = 2`.
`d = (a,b)` arbitrary. All rational — no radical cancellation inside the CAS.

## Transcript (`cadabra2-cli -q -l docs/mass_gap_norm_residual.cdb`)

```text
> canonicalise(G1);0     general identity, no orthogonality assumed
> canonicalise(G2);0     cross term dies under v _|_ d
> canonicalise(G3);0     ||Hv||^2 = E^2|v|^2 exactly (d = 0)
> canonicalise(G4);0     sqrt(E^2+q^2) - E = q^2/(sqrt(E^2+q^2) + E), mod. X^2 = E^2+q^2
> canonicalise(G5);q^{2} the bias remainder — non-negative, and NOT zero
```

`G5` is the informative one: it is *supposed* to be `q^2`, and `q^2 >= 0` is
exactly the one-sidedness guarantee.

House-style rows (`cadabra2-cli -q -n`), current labels — CHECK 5's label states its expectation
honestly (the remainder is `q^2`, not zero):

    CHECK 4  MGNR error identity modulo X^2 = E^2 + q^2 (0 = ok): 0
    CHECK 5  MGNR one-sidedness ||H w||^2 - E^2 = q^2 >= 0 (expect q^2, the non-negative remainder): q^2

## Engine limitation, recorded because it will bite again

This Cadabra build (2.5.14) does **not** open a polynomial power of a sum:

```text
expand(Ex("(2 + a + b)^{2}"))            ->  (2 + a + b)^{2}          # unchanged
expand(Ex("2*(2 + a + b)^{2}"))          ->  2(2 + a + b)^{2}        # unchanged
distribute(Ex("2*(2 + a + b)^{2} - ...")) ->  4(1)^{2} - 8 - ...    # WRONG
```

So the `.cdb` supplies the binomial via `substitute(..., repeat=True)` and lets CAS
reduce the remainder. The `.cdb` must be run with `-l` (line-by-line Cadabra);
`prob_kernel::symbolic` drives the CLI *without* `-l`, and applies
`VerifySubstitution` with `repeat` **not** set, so the Rust tests hand the already
expanded forms to a single pass instead. Net effect: the Rust tests verify the
Hermitian expansion relation term by term, and the `.cdb` verifies the same thing
with the binomial supplied by substitution. Both transcripts are zero.

`distribute` actively *corrupts* the binomial here — do not reach for it.

## Reachability ledger — how much exponential decay is actually needed

`error ≤ ‖H‖²‖d‖²/(2E)` with `E = 0.091`, so an exponential `‖d‖ ~ C·ρᵐ` always
eventually wins against the prefactor; the prefactor only sets **how many** orders.

**Correction (2026-10-06).** An earlier version of this file put `‖H‖ ≈ 3.4e2`.
That was read off the 8×8 `h_proj`, which is one small projection, not the operator.
`τ₄₈ = scales[48] = 6.010e+3` and `τ_m = ‖(H − z_k)u_k‖ ≤ ‖H − z_k‖`, so
**`‖H‖ ≥ 6.0e3`** — an order of magnitude larger. Every prefactor below reflects that.

| digits on the gap | target relative error | required `q = ‖Hφ − Eφ‖` | required `‖d‖` (via `‖H‖ ≥ 6.0e3`) |
|---|---|---|---|
| 3 | 1e-3 | 4.1e-3 | 6.8e-7 |
| 6 | 1e-6 | 4.1e-4 | 6.8e-8 |

**But the `q` column is the one to use.** `q` is a matvec — directly measurable.
`‖H‖` enters only on the `‖d‖ → q` inference route, so measuring `q` and using
`relative error ≈ ½(q/E₁)²` avoids the prefactor entirely. From `q = 2.98`
(measured, `m = 8`) that is a **~730× reduction**, versus the `≈ 4e8` reduction the
`‖d‖` route would demand. **Measure the residual; do not bound it from the
eigenvector error.**

## Why the near-degeneracy does not block this construction

The old framing — "the blocker is that `E₁ − E₀ = 0.091` sits in a 340-wide band" —
is wrong for `‖Hφ‖`, and right only for the difference estimator. Retracted:

| route | how error enters | conditioning |
|---|---|---|
| `θ₁ − θ₀` | **linearly**, `≈ 2‖r‖` | bad twice: linear amplification *and* subtracting two values `≈ −1.7`, `≈ −0.4` of size `‖H‖` |
| `‖Hφ‖`, `φ` = first excited | **quadratically**, `≈ ½(q/E₁)²` | good: no difference of large energies, and `φ`'s Krylov rate is set by its separation from the **rest** of the spectrum (`≈ 1.0`), *not* by the tiny `E₁ − E₀` |

The `0.091` splitting is the hard quantity for the *difference*; it is not the
binding constraint here.

## The remaining open question

Not the prefactor — whether the exponential regime is ever **entered**. Measured
`q` is `2.98` at `m = 8` and rises monotonically to `9.13` at `m = 128` (no
turnover, fixed window; rank has already collapsed by `m = 128` — see the sweep
below). Target is `≈ 4e-3`. Given exponential decay at
rate `ρ` from `q ≈ 3`, the extra orders needed are `log(730)/|log ρ|` — roughly
10–20 for `ρ ≈ 0.5…0.7`, i.e. feasible. But it has not been observed to arrive by
`m = 128`, nor by `m = 256` (the sweep below closes that measurement,
negatively). See `PLAN_MASS_GAP.md` for the two placement experiments that rule out
the easy explanations.

### The sweep past `m = 128` — A3, measured 2026-10-07

Does `q` turn over somewhere past `m = 128` and enter the exponential regime the
Hashimoto rate predicts for the φ-function error? **No.**
`fock_sirk/tests/zz_turnover.rs` (`#[ignore]`, run under
`cargo test --release -p fock_sirk --test zz_turnover -- --ignored --nocapture`,
7 291 s total for the sweep) ran harmonic shifts `γ_k = γ_0 + kh`, `h = 2/(m−1)`,
fixed window width 2:

| m | rank | θ₀ | q₀ | τ_m | q_pos | rel_err | flags |
|---:|---:|---:|---:|---:|---:|---:|:--|
| 4 | 4 | −0.98074334 | 2.7289e0 | 6.4063e1 | 6.5438e0 | 3.8711e0 | |
| 8 | 8 | −1.34864876 | 2.9790e0 | 2.2386e2 | 5.7489e0 | 2.4396e0 | |
| 16 | 16 | −1.65823907 | 3.7455e0 | 7.8547e2 | 6.5641e0 | 2.5509e0 | |
| 32 | 24 | −1.66243272 | 4.8228e0 | 2.8161e3 | 8.4154e0 | 4.2081e0 | |
| 64 | 35 | −1.65809798 | 6.5067e0 | 1.0336e4 | 1.1370e1 | 7.6997e0 | |
| 128 | 50 | −1.65248000 | 9.0861e0 | 3.7267e4 | 1.6065e1 | 1.5117e1 | rank < m/2 |
| 192 | 61 | −1.63573825 | 1.1219e1 | 7.5845e4 | 1.9785e1 | 2.3522e1 | rank < m/2 |
| 256 | 71 | −1.65042383 | 1.2941e1 | 1.2390e5 | 2.2505e1 | 3.0739e1 | rank < m/2 |

```text
completed m: [4, 8, 16, 32, 64, 128, 192, 256]
first degenerate m (rank < m/2): Some(128)
```

Three findings, ordered by how much they change:

1. **No turnover.** `q₀` rises monotonically `2.73 → 12.9` across the entire
   sweep and `rel_err` climbs `3.87 → 30.7` against a target of `≈ 4e-3`. For
   this configuration (harmonic shifts, window width 2) the exponential regime
   is never entered; more `m` buys residual, not convergence. The question above
   is answered **negatively here** — which bounds the *configuration*, not the
   construction: window placement and width are untouched by this sweep
   (`PLAN_MASS_GAP.md`'s two placement experiments remain the other axes).
2. **Rank collapse begins at `m = 128` and does not recover** (`50 < 64`,
   `61 < 96`, `71 < 128`). The flagged rows are therefore **not** measurements
   of the window's convergence — that is exactly what the probe's `DEGENERATE`
   flag means — so they bound the trend but must not be quoted as the window's
   own residual. The "full rank" assumption behind the earlier note held only
   through `m = 64` (rank 35).
3. **θ₀ stays ≈ −1.65 throughout** (−1.6357 at the degenerate `m = 192`),
   consistent with a converged extremal value: the residual is the problem, not
   the eigenvalue estimate.

Consequence for the programme: this is a closed, negative measurement. The
escape has to come from a different construction (window placement/width, or the
gap-specific eigenvalue bound of `PLAN_MASS_GAP.md` §M4.6), not from extending
this sweep. Reporting any of these rows as progress toward the gap would be the
kind of claim `scripts/check-non-claims` exists to catch.

1. **No cancellation.** `||H w||` never forms `E_1 - E_0` as a difference of two
   energies of size `||H||`. Measured for the gauge-fixed QYM Hamiltonian: two
   lowest energies `≈ -1.66` and `≈ 0.39`, `||H||` up to `≈ 3.4e2`. A
   difference-based estimator is the badly conditioned one.
2. **One-sided bias, after the shift only.** `||H w||^2 - E_1^2 = ||H d||^2 >= 0`,
   so `||H w|| >= E_1`, giving a lower bound on the gap from the estimator's value.
   This needs `H` positive semidefinite, i.e. the shift to a ground at zero. Before
   shifting, `H` has negative spectrum and the argument does not apply.
3. **Quadratic error in the residual.** With `q = ||H d||`,
   `error = q^2/(sqrt(E^2+q^2) + E) <= q^2/(2E)` for `q <= E`. No linear amplification.
4. **No offset.** Exact at `d = 0` (CHECK 3).

## Conditionality — CHECK 5 needs the positivity shift (2026-10-06)

CHECK 5 shows the bias remainder is `q^2 >= 0`, giving `||H w|| >= E`. **That
inference requires `H` positive semidefinite**, i.e. the ground at zero. It is
**currently conditional in this repository**, because `qcd_ym_hamiltonian(g)`
applies no positivity shift:

```text
  g = 0.5   theta_0 = -1.601101   even_sector_is_vacuum(tol=1e-6) = false
  g = 1.0   theta_0 = -1.695953   even_sector_is_vacuum(tol=1e-6) = false
  g = 2.0   theta_0 = -3.009018   even_sector_is_vacuum(tol=1e-6) = false
```

`mass_gap_spec.rs:135` requires the one-particle `h` to be "shifted if needed for
positivity" before enclosure; the builder is a bare `compile_to_fock`. Unshifted,
`||H\phi||^2 = E^2 + ||Hd||^2` still holds as an **identity**, but the conclusion
bounds only `|E|`, never its sign — and the sign is what a gap claim needs.

Two consequences for this file:

- `||H|| >= 6.0e3` was measured **unshifted**; it changes under the shift
  (`+3.009` at `g = 1`).
- For the **physical** gap this is moot: `AGENTS.md` S45 makes the outer vacuum the
  exact ground at `E_0 = 0`, so the estimate applies with **no shift at all**. The
  shift is only missing on the one-particle *diagnostic*, which is a different
  quantity — see `PLAN_MASS_GAP.md` §7 (§M4.9).

See also: the rows emitted today are that one-particle diagnostic, not the
physical gap. `PLAN_MASS_GAP.md` §7 is the work order that fixes it.

## What it does NOT buy — the open part

`q = ||H d||` is the **residual**, not the eigenvector error `||d||`, and `H` is
unbounded on the Fock space. Small `||d||` does **not** bound `q`. On a truncated
space only `q <= ||H|| ||d||` holds, at the price of a `||H||^2` prefactor — here
`≈ 2e8` (with `||H|| >= 6.0e3`), against a gap of `0.091`.

Preferable, and what the ledger above recommends: **measure `q` directly** and use
`relative error ≈ ½(q/E₁)²`, which carries no `||H||` prefactor at all.

So this is a **well-conditioned estimator, not a certificate.** The Lean gap table
(`CONSOLIDATED_PLAN.md` §M4.6) still needs an independent bound on `q`. Reporting
`||H\phi||` as if it certified the gap would be exactly the kind of claim
`scripts/check-non-claims` exists to catch.

## QYM analytic replay and digest lock (2026-12-18, `YA1`–`YA5`)

The QYM analytic plan (`docs/QYM_ANALYTIC_PLAN.md`) added exact SymPy/Cadabra2
checks to `docs/yang_mills_hamiltonian.cdb` and `docs/qym_magnetic_packet.cdb`.
All checks are about the declared finite cells and continuous-packet operators;
they do not claim a continuum Yang–Mills mass gap or a full-spectrum gap.

- **`YA1`:** two-mode Weyl cell `h(g) = h0 + g V3 + g^2 V4` decomposition,
  exact `n0 + n1 <= 2` Mehler–Hermite matrices and seed column; the
  three-profile packet decomposition and seed column; mutation controls that
  drop `V3` or `V4` and fail as expected.
- **`YA2`:** SU(2) Gauss algebra `[G_a, G_b] = i f_abc G_c`, lifted
  `[dΓ(A), dΓ(B)] = dΓ([A, B])` on 2-particle states, a nonzero
  `dΓ(A)dΓ(B) != dΓ(AB)` control (172 entries), and the `O(g)` two-particle
  vertex factorization `U_2^(1) = U_1^(0) ∨ U_1^(1) + U_1^(1) ∨ U_1^(0)` at
  series degree 4.
- **`YA3`:** exact rational rank-2 signed Duhamel amplitude enclosure on the
  finite 6-state `weyl_expression(1/2)` cell at `t = 1/100`, shifts `(4, 2)`,
  with `.T` bilinear pairing, downward `amp_floor`, zero orthogonality defect,
  and Neumann shift margin `2.947856455774656e-11 < 1`.  Charge
  `64517/5000000000`; return interval
  `[9999726309/10000000000, 2000048489/2000000000]` (the raw upper exceeds 1
  by a conservative fixed allowance and is trivially capped at 1).  Fixture:
  `docs/fixtures/qym_rank2_amplitude_bound.json`.  A second fixture,
  `docs/fixtures/qym_rank2_amplitude_bound_cont.json`, covers the untruncated
  continuous SU(2) 12-coordinate `YangMillsMomCont(g=1)` on the two-state
  window `[vacuum, k0²]`, shifts `(4, 2)`, `t = 1/1000`: `H` is quartic, so
  `H|window>` has finite support (`degree <= 6`), and `D = i V G - H V` is
  formed from that full support with no cell truncation. It records charge
  `61561/500000000`, return interval
  `[1249669717/1250000000, 10002282573/10000000000]`,
  `shift_norm_upper = 600`, and Neumann shift margin
  `8.461514808905562e-10 < 1`.
- **`YA4`:** continuous-momentum parity-even SU(2) fibre with 12 coordinates:
  magnetic expansion, odd cross term under `A -> -A` and `k -> -k`,
  even-fibre compression, momentum-gradient positivity identity, and the
  diagonal quartic valley completion and zero point. The exact untruncated
  quantum vacuum column `h_QYM^cont(g)|0>` on the 12-mode unit-width Mehler
  space has `67` nonzero components (`49` all-even per coordinate plus `18`
  odd-pair degree-4 states), degree counts `1/12/54`, mean `81/8 + 9g²`,
  variance `3033/32 + 63g² + 99g⁴`, degree-4 tail norm² `27 + 27g⁴`, and
  odd-pair norm² `9 + 9g⁴`.
- **`YA6(a)`:** `31` symbolic checks (3 × 4 `SU(N)` Gell-Mann closure,
  trace orthogonality, antisymmetry and Jacobi for `N = 2, 3, 4`; SU(2)/SU(3)
  `commForm` and 99-coordinate `magPoly` bilinear slice decompositions with
  derivative-free remainders and `(g²/32)^{1/3}` SU(2) floor coefficient;
  `SU(3)` global colour invariance of the two-direction magnetic potential for
  all 8 colour charges; abelian local-Gauss commutation versus nonabelian
  local-shift non-commutation with a crossForm-only mutation control).
- **`YA8` / `Y16b` symbolic support:** `13` checks on the 2-mode Weyl cell for
  the Hermite degree-band structure of the even `h_0 + g² V_4` operator
  (entries outside total-degree shifts `{-4,-2,0,2,4}` vanish, odd shifts
  vanish), `h_0` degree band `{-2,0,2}`, the vacuum `→ (2,2)` degree-`+4`
  quartic tail `1/16`, the zero quartic-tail control without `V_4`, a cubic
  `V_3` parity-breaking mutation control, the weighted-moment Mehler
  commutators `[N, A_0] = -i P_0`, `[N, P_0] = i A_0` away from the truncation
  top, and the exact untruncated `V_4` vacuum column
  `1/32 |0,0> + (√2/32)(|0,2> + |2,0>) + 1/16 |2,2>` with total action norm²
  `9/1024`, degree-4 tail norm² `1/256`, and tail ratio `4/9`.
- **`YA8(c)` / `YA8(d)` symbolic support:** `13` checks. `YA8(c)` verifies the
  exact Schur-complement block inverse and the compression correction
  `R_PP - K⁻¹ = K⁻¹ B (KC - Bᵀ K⁻¹ B)⁻¹ Bᵀ K⁻¹` on a generic `2+2`
  symmetric block matrix, a nonzero mutation control showing the naive
  compression `(V* K_g V + κI)⁻¹` fails when the coupling block `B` is
  nonzero, a zero-coupling control, and the concrete rational `4×4` block
  instance with mismatch `[[39/187,-9/187],[-9/187,6/187]]` (mirrors the
  `ChapterYangMillsResolventBudget` identity). `YA8(d)` verifies on the
  positive two-band fibre `H(k) = [[k², ck], [ck, Δ² + k²]]` that the
  fibrewise shift `h_phys(k) = h(k) - λ₀(k) I` has characteristic polynomial
  `t(t - G(k))` with `G(k) = √(Δ⁴ + 4c²k²)`, `λ₀(0) = 0`, constant-shift
  invariance, the gap minimum at `k = 0` (`∂G²/∂k = 8c²k`), a global
  subtraction mutation control, and the fibre-wise direct-sum shift.
- **`YA8` / `Y16b` continuous 12-coordinate symbolic support:** `25` checks.
  On the full 12-mode unit-width Mehler algebra of `h_QYM^cont = h_0 + g² V_4`,
  the exact moment commutators `[N, Q_m] = -2i P_m` and `[N, P_m] = (i/2) Q_m`
  hold for all 12 modes; `h_0`, the quartic `V_4`, and the total operator have
  only even total-degree shifts inside `{-4,-2,0,2,4}` with nonzero `±4`
  shifts; all three are Hermitian (after canonically sorting commuting modes),
  and satisfy the exact double-commutator degree identity
  `[N, [N, O]] = 4 O_{±2} + 16 O_{±4}`. The truncation-free vacuum column splits exactly by degree:
  mean `81/8 + 9g²` with `h_0` part `81/8` and `V_4` part `9g²`, degree-2
  norm² `2169/32 + 63g² + 72g⁴` (`h_0` part `2169/32`, `V_4` part `72g⁴`,
  cross term `(63/2)g²`), and degree-4 tail norm² `27 + 27g⁴` (`h_0` part
  `27`, `V_4` part `27g⁴`, zero cross term). The degree-4 odd-pair share is
  exactly `1/3`, there is no degree-6 leakage, and a nonzero mutation control
  drops the quartic tail.
- **`YA8(a)` / `YA8(b)` further symbolic support:** `16` checks. `h_0` is
  written as a sum of Hermitian squares (the nine field momenta and the
  magnetic dispersion squares), and `V_4` is the exact sum of nine squares
  `(g^2/8) sum_{i,a} B_{i,a}^2` with `B_{i,a}` in the degree band
  `{-2, 0, 2}`. Thus `h_0 >= 0` and `V_4 >= 0` on the full untruncated Fock
  space, so `R = (h/s + kappa I)^(-1)` obeys `||Q R Q|| <= ||R|| <= 1/kappa`
  for every Hermite tail `Q = I - P_C` (the scalar identity
  `(1/kappa - 1/(lambda/s + kappa)) kappa (lambda + kappa s) = lambda` is
  verified). A negative-quartic vacuum control gives `-207/8 < 0` at `g = 2`.
  The degree-`+4` boundary positive band is exactly `{2, 4}`, and the
  degree-4 odd-pair channels split as `||P_odd h_0 |0>||^2 = 9` and
  `||P_odd V_4 |0>||^2 = 9 g^4`. Using the proved `U4` floor
  `lambda_0(h_g) >= mu = (g^2/32)^(1/3)` gives the stronger `C`-independent
  bound `||Q R_g Q|| <= s/(mu + kappa s) < 1/kappa` (the gain identity and
  the zero-floor control are checked). This is still a coarse infinite-space
  tail resolvent upper bound, not a sharp `C`-dependent tail floor and not a
  closure of `SM7`.
- **`YA10(b)` symbolic support:** `12` checks. The true complex-shift symbol
  `S = exp(t gamma - i t / x)` satisfies `conj(S) S = exp(2 t gamma)` and
  `|S| = 1` at `gamma = 0`; the Euclidean symbol `exp(t/x)` gives
  `conj(E) E = exp(2 t/x)` and a nonzero `e^2 - 1` mutation at `t = x = 1`.
  The degree-2 and degree-3 Taylor remainders of `exp(u)` have their exact
  derivative recurrences, the `.T` symmetric bilinear polarization identity
  holds symbolically, and a `.T` versus `.H` pairing mismatch is nonzero.
  The geometric degree-`m` remainder factor is also checked: the degree-2
  partial-sum identity, the tail recurrence `T = q^m + q T`, the monomial
  factor `T/q^m = 1/(1-q)`, and the rational tail `q = 1/2, m = 4 -> 1/8`.
  This is symbolic support only; the Lean-side `Y16a` / `Y16d`
  formalizations remain in the sibling `timepiece` tree.
- **`YA6(b)` symbolic support:** `12` checks. The one-loop pure-YM beta
  `beta(g) = -(11 N_c / 48 pi^2) g^3` satisfies the flow identity
  `-2/g^3 beta = 11 N_c/(24 pi^2)`, is negative for `SU(2)` at `g = 1`,
  and has the colour ratio `beta(8)/beta(3) = 8/3`. The running coupling
  `g(mu) = (1/g0^2 + (11 N_c/(24 pi^2)) ln(mu/mu0))^(-1/2)` has the
  correct `mu dg/dmu = beta(g)` and inverse-coupling slope. The real-time
  Wetterich factor is pure imaginary (`Re(i/2) = 0`) with a nonzero
  Euclidean mutation; the CS vacuum shift at `SU(2)` is `(9/2) kappa^2 w_A^2`;
  the Gaussian regulator obeys the `rho^(3/2)` identity and reduces to CS
  at zero width; and the finite-weight translation-mixture expectation is
  invariant with a nonzero non-normalized-weight mutation.
- **`YA8(b)` / `YN13`-`SM7` symbolic support:** `16` checks. For
  `A = h/s + kappa I` split into `P` (`degree <= C`) and `Q = I - P`,
  the factorized off-diagonal resolvent identities
  `R_QP = -R_QQ A_QP A_PP^(-1)` and `R_PQ = -A_PP^(-1) A_PQ R_QQ` hold on a
  symbolic `2x2` block matrix and a concrete rational `4x4` matrix (with a
  nonzero off-diagonal control). Hence the coarse boundary-leakage bound
  `||Q R P|| <= ||Q h P|| * s / (mu + kappa s)^2` (and
  `||Q h P||/(s kappa^2)` at `mu = 0`); the total positive degree band of
  `h` is `{2, 4}`. The `YN13` / `SM7` budget checks verify
  `e_R = tail + leakage + schur + crt` and the exact mass-margin
  factorization `eta = s(mu0 - mu1 - 2 e_R)/((mu1 + e_R)(mu0 - e_R))`,
  its zero at `mu0 - mu1 = 2 e_R`, a concrete positive margin `8/35`, a
  sign mutation, and the `2^-20` CRT budget value. The sharp `C`-dependent
  infinite-space tail floor remains open.

**Scope note (2026-12-30):** The qualitative mass gap of QYM in the nested-Fock/Mehler/`book.tex` version is already proved in `../timepiece`: `ChapterYangMillsK0FreeResolvent.lean` and `ChapterYangMillsK0MassGap.lean` (audited in `Work/YangMillsK0MassGapAudit.lean`, 18/18 theorems, zero `sorry`) prove the positive rest-frame `k = 0` excitation mass gap `M_phys(g) = lambda_1(h(0)) - lambda_0(h(0)) > 0`, its global `SU(N)` colour-singlet inheritance, and the PVM spectral gap. The phrase "remains open" in the QYM progress entries above refers only to the quantitative infinite-space SIRK/Hermite-tail lower bound and the sharp `C`-dependent `k = 0` core tail floor, not to the existence of the mass gap. The separate Clay Millennium / Osterwalder-Schrader 4D continuum mass gap also remains open.

Replay on this tree (`cadabra2-cli 2.5.15 private`):

```text
cadabra2-cli -q -n docs/yang_mills_hamiltonian.cdb   # 8 zero-intent checks
cadabra2-cli -q -n docs/qym_magnetic_packet.cdb      # 529 zero-intent checks
bash scripts/verify_cdb_modules.sh --strict          # PASS 41  FAIL 0  UNAVAILABLE 0  NOTE 4
python3 scripts/check_qym_magnetic_packet.py         # pass
python3 scripts/check_qym_packet_floor.py            # pass
bash scripts/check-non-claims                        # PASS, 0 overclaims
```

| file | SHA-256 |
|---|---|
| `docs/yang_mills_hamiltonian.cdb` | `fddbde176d5b0906d0f1572a3b49b3a2bbf22d6f052808f6e8afb402be004fc6` |
| `docs/qym_magnetic_packet.cdb` | `24d6d215a76927e7c661eb132ac971f5bb7d739fc9698d9a972c637a086915c3` |
| `docs/fixtures/qym_magnetic_packet.json` | `d66d41bf13008fd0a87d10e4dde7eb6fc1ba29c5d8fc34351e71233e8a82fc42` |
| `docs/fixtures/qym_rank2_amplitude_bound.json` | `6ddbc923042c4038c46defdf491708b7aeab52912ef50b60d80c7ce8d1c027ee` |
| `docs/fixtures/qym_rank2_amplitude_bound_cont.json` | `f2add756da93a96d46803e18c8b53d0e8dd96eb55977e9a7a622ef52f3366528` |

`scripts/verify_cdb_modules.sh` checks these five digests in step `0a`; an
intentional change to a `.cdb` module or JSON fixture must update both the
digest block and this table.
