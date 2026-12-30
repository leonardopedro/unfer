# QYM `YA10` blueprint notes (`Y16a`, `Y16d`)

> Scope: this note records the requested analytic blueprint for the open
> `YA10(a)` positivity-improving and `YA10(b)` unitary-symbol / two-seed
> Duhamel items of `docs/QYM_ANALYTIC_PLAN.md`.  It is a proof sketch, not a
> new Lean formalization in this repository.  The existing Lean results and
> audits live in the sibling `timepiece` tree; the infinite-space quantitative
> tail bounds (`YA8(a)-(b)` / `Y16b`) remain open.

## 1. Positivity improving for the `k = 0` core (`Y14`)

On the continuous field inner space \(L^2(\mathbb{R}^{3N_c}_A)\), the `k = 0`
inner operator is

\[
h(\vec{0}) = -\tfrac12 \sum_{j,a} \partial_{A_{ja}}^2
  + V(A),\qquad
V(A) = \frac{g^2}{8}\sum_{i,a}
  \left(\varepsilon_{ijk} f_{abc} A_{jb} A_{kc}\right)^2 \ge 0 .
\]

1. **Beurling–Deny (diamagnetic) inequality.**  For every \(u\) in the form
   domain, \(Q(|u|) \le Q(u)\), because the kinetic form is
   \(\frac12\sum \|\partial_{A_{ja}} u\|^2\) and
   \(\partial |u| = \mathrm{Re}(\bar u \partial u)/|u|\) pointwise off the zero
   set.  This gives a positivity-preserving Friedrichs semigroup
   \(e^{-t h(\vec{0})}\).
2. **Strict positivity.**  For \(t > 0\), Trotter–Kato approximates
   \(e^{-t h(\vec{0})}\) by products of the free Gaussian convolution
   \(G_s = e^{s\Delta/2}\) (strictly positive integral kernel on all of
   \(\mathbb{R}^{3N_c}\)) and multiplication by
   \(e^{-tV} \ge 0\) (strictly positive where \(V < \infty\)).  The finite
   product has a strictly positive kernel on every bounded compact set; taking
   the strong limit gives strict positivity of the semigroup, hence of the
   resolvent \((h(\vec{0}) + 1)^{-1}\) (the `K0SemigroupPositivityImproving`
   input).  Equivalently, the Feynman–Kac representation is strictly positive
   on compacts because \(V\) is locally finite.
3. **One-step colour-singlet inheritance.**  Let \(U\) be a unitary colour
   rotation.  The potential \(V\) and the kinetic form are \(U\)-invariant, so
   \(U\) commutes with the semigroup.  If \(\psi_0\) is a simple real ground
   state and `ymK0_simpleGround_real_colorInvariant` gives
   \(U\psi_0 = \pm\psi_0\), uniqueness of the positive ground state forces the
   phase to be \(+1\); hence the physical one-Universe ground state is a global
   colour singlet.  Excited colour-singlet states follow by restricting the
   same semigroup to the closed \(SU(N)\)-invariant subspace.

## 2. True unitary complex-shift symbol and two-seed Duhamel (`Y16a`, `Y16d`)

For a Shift-Invert Krylov step with shift \(z \in \mathbb{C}\setminus\mathbb{R}\)
and a damping rate \(\gamma \ge 0\), the true unitary symbol is

\[
S_{t,z}(x) = e^{t\gamma - it/x}
\quad\text{(not the damped-Euclidean } e^{t/x}\text{)} ,
\]

with explicit degree-\(m\) remainder \(|S_{t,z}(x) - S^{(m)}_{t,z}(x)|\)
bounded by the geometric factor \((r/R)^m\) on the spectral arc around the
shift.  Replacing `ym_flowSymbol t z = exp(t/z)` by this symbol restores
unitarity in the Duhamel boundary term.

For two seeds \(\psi_i,\psi_f\), write the SIRK paths
\(w_i(s)=V_i e^{sG_i}c_i\), \(w_f(s)=V_f e^{sG_f}c_f\) and defects
\(r_i(s) = iV_iG_i - HV_i\).  The off-diagonal Duhamel identity is

\[
\langle \psi_f, e^{-itH}\psi_i\rangle
 - \langle \psi_f, w_i(t)\rangle
 = -i\int_0^t
   \bigl\langle \overline{w_f(s)}, r_i(s)\bigr\rangle\,ds
 + \text{(initial/final leakage and residual terms)} ,
\]

with the `.T` bilinear pairing \(\langle \bar a, b\rangle\).  Polarization and
Cauchy–Schwarz give the four-term bound

\[
\bigl|\text{off-diagonal error}\bigr|
 \le \varepsilon_i \|\psi_f\|
   + \|r_i\|_{L^1}\|r_f\|_{L^1}
   + \|\psi_f - w_f(0)\|\,\cdots ,
\]

which is the two-seed enclosure exported by
`qym_transition_certificate` in `fock_sirk/src/qym_certificate.rs` (`YN15`).
Symbolic support for this item is in `docs/qym_magnetic_packet.cdb`
(`qym-y10b-*`: unit-modulus complex-shift symbol, Euclidean mutation,
degree-2/3 remainder recurrences, `.T` polarization identity, `.T`/`.H`
mismatch, and the geometric degree-`m` remainder factor). Formalizing the exact symbol and remainder in Lean (`Y16a`) and the
infinite-space version of the two-seed bound (`Y16d`) remains the open
`YA10(b)` item.

## 3. Coarse infinite-space tail resolvent bound (`YA8(a)`)

On the full untruncated 12-coordinate Fock space the `h_0` kinetic and
magnetic-dispersion terms are sums of Hermitian squares, and
`V_4 = (g^2/8) sum_{i,a} B_{i,a}^2`.  Thus `h_0 >= 0`, `V_4 >= 0`, so
`h = h_0 + g^2 V_4 >= 0`.  For `s > 0`, `kappa > 0`,
`R = (h/s + kappa I)^(-1)` is bounded with `||R|| <= 1/kappa`; hence every
Hermite tail `Q = I - P_C` obeys `||Q R Q|| <= 1/kappa`.  The symbolic
sum-of-squares, scalar bound identity, boundary degree band, and odd-pair
channel checks are in `docs/qym_magnetic_packet.cdb` (`qym-y8a-*`,
`qym-y8b-*`).  The proved `U4` floor `lambda_0(h_g) >= mu = (g^2/32)^(1/3)`
upgrades this to `||Q R_g Q|| <= s/(mu + kappa s) < 1/kappa`.  Both bounds
are coarse and `C`-independent; neither is the sharp `C`-dependent tail
floor needed to close `SM7` / `YN13`, and the infinite-space quantitative
problem remains open.  The factorized off-diagonal resolvent identity
`R_QP = -R_QQ A_QP A_PP^(-1)` gives the related coarse leakage bound
`||Q R P|| <= ||Q h P|| * s / (mu + kappa s)^2` (checks `qym-y8b-*`); the
total positive degree band of `h` is `{2, 4}`.  The `YN13` stopping-rule
budget `e_R = tail + leakage + schur + crt` and the mass-margin
factorization `eta = s(mu0 - mu1 - 2 e_R)/((mu1 + e_R)(mu0 - e_R))` are
verified algebraically (`qym-y13-*`); bounding `||Q h P||` sharply and the
analytic infinity-space tail floor remain open.  The weighted Hermite
number-operator commutator algebra behind the uniform-in-time moment bound
`||(N+1) U(s) psi||` is checked in `qym-y16b-*` (commutator band
`{-4,-2,2,4}`, sharp constants `4` and `16`, Lagrange shift projectors
`P_k` with `[N, P_k] = k P_k` and `[N, h] = sum_k k P_k`); it is algebraic
support only and does not close the infinite-space floor.  The finite
`k = 0` core test `finite_core_hermite_commutator_identities` in
`fock_sirk/tests/qym_excitation_gap_cert.rs` checks the same shift and
resolvent commutator identities numerically on the `SU(2)` degree-`<= 4`
window (`541` states, full shift band `{-4,-2,0,2,4}`) and the `SU(3)`
degree-`<= 2` window (`301` states).  The test
`finite_core_weighted_moment_dynamical_bound` in the same file checks the
moment identity `d/ds <psi, (N+1)^2 psi> = -i <psi, [(N+1)^2, h] psi>` and
its integrated bound by midpoint quadrature at `s = 0.02` from the vacuum
probe.  It runs on both the `k = 0` core and the full continuous operator
(dispersion included).  Core: identity error `1.4e-9` / `9.1e-9`, `delta =
0.4501` / `1.1900` against bounds `2.8653` / `3.1870`.  Full: identity error
`7.5e-10` / `2.8e-8`, `delta = 0.7319` / `2.0573` against bounds `3.4134` /
`4.2955`.  The test
`finite_core_leakage_factorized_bound` checks the exact block identity
`R_QP = -A_QQ^{-1} A_QP R_PP` and the coarse leakage bound
`||Q R P|| <= ||Q h P|| * s / (mu + kappa s)^2` on the dense window blocks
(`SU(2)` degree `<= 4`: `||Q h P|| = 9.5016` at `C = 0` and `19.737` at
`C = 2`, a finite-window value; `||Q R P||` is `0.044` to `0.38` of the
coarse bound).

The test `infinite_space_leakage_numerator` in the same file computes the
exact infinite-space boundary numerator `||Q h P||` without a Fock-space
cutoff.  Because `h` has Mehler degree `<= 4` and `P` is the finite
field-degree `<= C` sector, `Q h P` is supported on the finite shells
`{C + 2, C + 4}`, so its norm is a finite Gram-matrix eigenvalue of the
untruncated action on `P`.  Measured `SU(2)` `C = 0`: `9.501645`;
`SU(2)` `C = 2`: `21.30087` versus `19.73741` in the degree-`<= 4` window
(`1.0792x`, the missing degree-6 leakage); `SU(3)` `C = 0`: `23.63789`
versus `19.91858` in the degree-`<= 2` window (`1.1867x`, the missing
degree-4 leakage).  With the proved `h >= 0` (`mu = 0`) form of the
factorized bound, this gives the rigorous infinite-space leakage bound
`||Q R P|| <= ||Q h P|| / (s kappa^2)` (`152.03`, `340.81`, `378.21` at
`g = 1, kappa = 1/4`).  The symbolic checks `qym-y16b-inf-*` in
`docs/qym_magnetic_packet.cdb` pin the `k = 0` core `h_core = (1/2) sum
pi^2 + (g^2/8) sum B^2` as the `k`-free block, its Hermiticity and shift
band, the exact vacuum non-vacuum norm squared `9/32 - 9 g^2 + 99 g^4`
(`2889/32` at `g = 1`), the finite boundary shells `{C+2, C+4}`, and the
`mu = 0` bound square `23112`.  The bound is still coarse, and the sharp
`C`-dependent infinite-space tail floor needed by `SM7` / `YN13` remains
open.

The test `full_operator_infinite_space_tail_bound` in the same file extends
the exact infinite-space numerator to the full continuous Hamiltonian
`h = h_0 + g^2 V_4` (dispersion included) on the `k`-free field window.
`Q h P` still sits in the finite shells `{C + 2, C + 4}`.  At `C = 0` the
squared numerator is the exact `SU(2)` vacuum variance `3033/32 + 63 g^2 +
99 g^4`, which is `8217/32 = 256.78125` at `g = 1` and exceeds the `k = 0`
core value `2889/32` by the dispersion part `333/2`; the Rust test checks
this exact value.  Measured full-operator numerators: `SU(2)` `C = 0`
`16.02440`, `SU(2)` `C = 2` `30.23347` versus `28.28590` in the degree-`<= 4`
window (`46` states), `SU(3)` `C = 0` `36.58893` versus `33.23778` in the
degree-`<= 2` window.  Because the full `h` has the proved `U4` floor `mu =
(g^2/32)^{1/3} = 0.314980` at `g = 1`, the infinite-space bounds sharpen to
`||Q R Q|| <= s/(mu + kappa s)` and `||Q R P|| <= ||Q h P|| s/(mu + kappa
s)^2`.  The `qym-y16b-full-*` checks pin the exact `C = 0` squared value,
the dispersion gain `333/2`, and the denominator gain `mu(2 kappa s + mu)`.
The `k = 0` core has no proved positive infinite-space floor, so its bound
stays at `mu = 0`.  This sharpens the constant factors only; the sharp
`C`-dependent infinite-space tail floor stays open.

The factorized identity `R_QP = -R_QQ A_QP A_PP^(-1)` also gives a
`C`-dependent boundary-leakage bound.  The `P` factor uses the finite
compression floor `alpha_C = lambda_min(P h P)` instead of the global floor
`mu`, so
`||Q R P|| <= ||Q h P|| * s / ((mu + kappa s)(alpha_C + kappa s))`.
At `C = 0` the window `P` is the single vacuum state, so
`alpha_0 = <0|h|0> = 81/8 + 9 g^2 = 153/8` at `g = 1` exactly.  The gain over
the U4 leakage bound is the exact factor
`(alpha_C + kappa s)/(mu + kappa s)`.  The Rust test
`full_operator_infinite_space_tail_bound` computes `alpha_C` as the smallest
eigenvalue of the dense window compression `P h P`, verifies `alpha_C >= mu`,
and asserts the sharpened bound is below the U4 bound.  At `g = 1, kappa =
1/4` the observed values are: `SU(2)` `C = 0` `alpha_0 = 19.125`, sharp
leakage bound `1.464` versus the U4 bound `50.201`; `SU(2)` `C = 2`
`alpha_2 = 12.649`, sharp leakage bound `4.148` versus `94.716`; `SU(3)`
`C = 0` `alpha_0 = 63.000`, sharp leakage bound `1.024` versus `114.63`.  The checks `qym-y16b-full-compression-*`
in `docs/qym_magnetic_packet.cdb` pin `alpha_0 = 153/8`, the gain
factorization, the `alpha != mu` mutation, and the ordering.  `alpha_C` is a
finite-window eigenvalue, not a certified analytic bound; this sharpens the
leakage constant only, and the sharp `C`-dependent infinite-space tail floor
stays open.

The Schur-complement correction in `YA8(c)` now has a quantitative bound.
With `A = h/s + kappa I` split into `P` and `Q`, blocks `K = A_PP`, `A_QQ`,
`B = A_PQ`, and `S2 = A_QQ - B^T K^(-1) B`, the exact compression correction
is `R_PP - K^(-1) = K^(-1) B S2^(-1) B^T K^(-1)`.  Because `h >= 0`, the
Schur complement obeys `S2 >= kappa I`; using `||K^(-1)|| <=
s/(alpha_C + kappa s)` and `||B|| = ||Q h P||/s` gives
`||R_PP - K^(-1)|| <= ||Q h P||^2 / (kappa (alpha_C + kappa s)^2)`.
The new Rust test `full_operator_schur_compression_correction` verifies the
exact identity and this bound on the finite full-operator window (`SU(2)`
degree `<= 4` and `SU(3)` degree `<= 2`).  At `g = 1, kappa = 1/4` the
observed norms are: `SU(2)` `C = 0` `0.017915` against bound `2.736150`;
`SU(2)` `C = 2` `0.019704` against bound `21.97344`; `SU(3)` `C = 0`
`0.002423` against bound `1.338562`; identity errors are `<= 5.8e-17`.  The
at `C = 0` bound value is exactly `65736/24025` (using `alpha_0 = 153/8` and
`||Q h P||^2 = 8217/32`).  The checks `qym-y8c-*` in
`docs/qym_magnetic_packet.cdb` pin the scalar correction identity, the Schur
floor split, a rational point (`1/6` correction against the `1/4` bound),
the bound factorization, and the `C = 0` value.  `alpha_C` is still the
exact finite-window floor, not an analytic infinite-space bound, and the
sharp `C`-dependent infinite-space tail floor stays open.

The same test also checks the `k = 0` core at `C = 0`.  The single vacuum
window has compression floor `alpha_0^core = <0|h_core|0> = 81/8` at
`g = 1` and exact infinite-space numerator squared `2889/32`, so the Schur
bound at `kappa = 1/4`, `s = 1` is exactly `23112/6889 = 3.354914`, above
the full-operator value `65736/24025`.  The measured finite-window core
correction is `0.045665` against the bound, with identity error
`6.9e-18`.  The checks `qym-y8c-core-*` in
`docs/qym_magnetic_packet.cdb` pin `alpha_0^core = 81/8`, the exact bound
`23112/6889`, the denominator gain, the ordering above the full bound, a
nonzero quartic-drop mutation, and the kinetic-plus-quartic split
`81/8 = 9/8 + 9`.  `alpha_0^core` remains a finite-window floor, and the
sharp `C`-dependent infinite-space tail floor stays open.

The Schur bound also sharpens with the proved `U4` floor `mu =
(g^2/32)^{1/3}` on the full `h`.  Since `A = h/s + kappa I >= (mu/s +
kappa) I` on `Q`, `||R_QQ|| <= s/(mu + kappa s)`, and the identity
`R_PP - K^(-1) = K^{-1} B R_QQ B^T K^{-1}` gives
`||R_PP - K^(-1)|| <= ||Q h P||^2 s / ((mu + kappa s)(alpha_C + kappa s)^2)`.
This equals the old bound times `kappa s/(mu + kappa s)`, with exact gain
`old - sharp = ||Q h P||^2 mu / (kappa (mu + kappa s)(alpha_C + kappa s)^2)`.
At `g = 1, kappa = 1/4` the sharp bounds are `SU(2)` `C = 0` `1.210728`
versus old `2.736150`; `SU(2)` `C = 2` `9.723102` versus `21.97344`; `SU(3)`
`C = 0` `0.592305` versus `1.338562`.  For the `k = 0` core (`mu = 0`) the
sharp and old bounds agree.  The checks `qym-y8c-sharp-*` in
`docs/qym_magnetic_packet.cdb` pin the difference identity, equality at
`mu = 0`, a rational point `1/8`, a nonzero mutation, the `C = 0` ratio,
and the core `mu = 0` equality.  `alpha_C` remains a finite-window floor,
and the sharp `C`-dependent infinite-space tail floor stays open.

The core Schur check now covers three windows at `g = 1, kappa = 1/4`:
`SU(2)` `C = 0` (`541` states) has `||R_PP - K^(-1)|| = 0.045665 <= 3.354914`
with exact `alpha_0^core = 81/8`, `||Q h_core P||^2 = 2889/32`, and
`23112/6889`; `SU(2)` `C = 2` (`541` states) has `0.041683 <= 42.84439`
with `alpha_2^core = 6.258491`, `||Q h_core P||^2 = 453.7270`; `SU(3)`
`C = 0` (`301` states) has `0.005406 <= 1.450769` with exact
`alpha_0^core = 39`, `||Q h_core P||^2 = 2235/4`, and `35760/24649`.
The core has no proved positive infinite-space floor, so its bound stays
at `mu = 0`.  No `.cdb` change; the sharp `C`-dependent infinite-space tail
floor remains open.

The `.cdb` now also derives the exact `SU(3)` `C = 0` vacuum column from
the Gell-Mann structure constants `qym_y6_su3_f` on the 27-mode continuous
operator (`qym-y16e-su3-*`, 12 checks).  The exact results are: core mean
`3 + 36 g^2`, core numerator squared `3/4 - 36 g^2 + 594 g^4`; full mean
`27 + 36 g^2`, full numerator squared `1971/4 + 252 g^2 + 594 g^4`.  At
`g = 1` these give core floor `39`, core numerator squared `2235/4`, core
Schur bound `35760/24649`; full floor `63`, full numerator squared `5355/4`,
full old bound `85680/64009`, and dispersion gain `780`.  The Rust test
`full_operator_infinite_space_tail_bound` now asserts the exact full `SU(3)`
`C = 0` squared numerator `5355/4`.  The sharp `C`-dependent infinite-space
tail floor remains open.

The `.cdb` also pins the algebraic U4-sharpened exact `C = 0` Schur
bounds (`qym-y16f-*`, 6 checks).  At `g = 1, kappa = 1/4, s = 1`, the
exact old-to-sharp ratio is `old/sharp = 1 + 4 mu = 1 + 2^(1/3)` with
`mu = (g^2/32)^(1/3)`, so `(old/sharp - 1)^3 = 64 mu^3 = 2` exactly.
This pins the sharp exact `C = 0` full bounds `old/(1 + 2^(1/3))` for
`SU(2)` (`65736/24025`) and `SU(3)` (`85680/64009`).  The Rust test
`full_operator_schur_compression_correction` asserts the exact old bounds
and the cube relation.  The sharp `C`-dependent infinite-space tail floor
remains open.

The `.cdb` also pins the exact `C = 0` sharp tail and compression leakage
values (`qym-y16g-*`, 8 checks).  At `g = 1, kappa = 1/4, s = 1`, the
sharp tail bound is `4/(1 + c)` with `c = 4 mu = 2^(1/3)`.  The squared
compression leakage bound `leak2 = q / ((mu + kappa s)^2 (alpha + kappa
s)^2)` satisfies `leak2 = schur_sharp/(mu + kappa s)` and
`leak_u4^2/leak2 = ((alpha + kappa s)/(mu + kappa s))^2`.  For the exact
`C = 0` windows (`SU(2)` `q = 8217/32`, `alpha = 153/8`; `SU(3)` `q = 5355/4`,
`alpha = 63`) `leak2 (c + 1)^2` equals the rational constant
`16 q / (alpha + 1/4)^2`.  The Rust test
`full_operator_infinite_space_tail_bound` asserts the exact compression
floors and both relations.  The sharp `C`-dependent infinite-space tail
floor remains open.

The `.cdb` also pins the general-`g` scale invariance of these sharp U4
bounds (`qym-y16h-*`, 10 checks).  With `s(g) = g^(2/3)` and
`mu(g) = (g^2/32)^(1/3)`, one has `mu^3 = g^2/32`, `s^3 = g^2`,
`(mu/s)^3 = 1/32`, and `mu/s = 2^(1/3)/4`.  Thus
`old/sharp = (mu + kappa s)/(kappa s) = 1 + mu/(kappa s)` satisfies
`(old/sharp - 1)^3 = 1/(32 kappa^3)`, and the sharp tail bound
`tail = s/(mu + kappa s)` satisfies `(1/tail - kappa)^3 = 1/32`.
Both are independent of `g`.  At `kappa = 1/4`, `(old/sharp - 1)^3 = 2`
and `(4/tail - 1)^3 = 2` for every `g > 0`.  A nonzero mutation checks
the ratio cube.  The sharp `C`-dependent infinite-space tail floor
remains open.

The Rust test `full_operator_general_g_exact_c0_polynomials` binds these
exact general-`g` `C = 0` vacuum-column formulas to the live
`YangMillsMomCont` operator at fixed unit Mehler widths for `SU(2)` and
`SU(3)` over `g in {0.25, 0.5, 1.0, 2.0}`.  It checks both the `k = 0`
core and the full continuous `h = h_0 + g^2 V_4`:
`SU(2)` core mean `9/8 + 9 g^2`, core `||Q h_core P||^2 =
9/32 - 9 g^2 + 99 g^4`, full mean `81/8 + 9 g^2`, full `||Q h P||^2 =
3033/32 + 63 g^2 + 99 g^4`; `SU(3)` core mean `3 + 36 g^2`, core
`||Q h_core P||^2 = 3/4 - 36 g^2 + 594 g^4`, full mean `27 + 36 g^2`,
full `||Q h P||^2 = 1971/4 + 252 g^2 + 594 g^4`.  It also checks
`old/sharp = 1 + mu/(kappa s)`,
`(old/sharp - 1)^3 = 1/(32 kappa^3)`, and `(1/tail - kappa)^3 = 1/32` at
every `g`.  This is exact `C = 0` and finite-window support only; the
sharp `C`-dependent infinite-space tail floor remains open.

The Rust test `finite_window_complement_tail_floor` adds an empirical
diagnostic for the sharp `C`-dependent infinite-space tail floor
(`YN16` / `YA8(a)`).  On the finite field window of field degree `<= D`
it measures the smallest eigenvalue of the compressed complement block
`Q h Q` (`degree > C`).  At `g = 1` with `mu = (g^2/32)^{1/3} =
0.3149803`: `SU(2)` core `C = 0`, `D = 4` gives `lambda_min = 10.45040`
(`33.2 mu`) and `C = 2` gives `23.12500` (`73.4 mu`); `SU(2)` full
gives `19.59573` (`62.2 mu`) at `C = 0` and `40.12500` (`127.4 mu`) at
`C = 2`; `SU(3)` `C = 0`, `D = 2` gives `48.5` core (`154.0 mu`) and
`76.5` full (`242.9 mu`).  The heuristic tail norm from the window
floor is `0.0935 / 0.0428` (`SU(2)` core, `C = 0/2`), `0.0504 / 0.0248`
(`SU(2)` full), and `0.0205 / 0.0130` (`SU(3)` core/full), against the
proved `C`-independent `U4` tail `1.76997`.  These are finite-window
eigenvalues, not infinite-space bounds; the sharp infinite-space floor
remains open.

The same test also checks the window-degree trend at `C = 0` for `SU(2)`: at
`D = 2` (`45` complement states) the core floor is `16.62500` (`52.8 mu`)
and the full floor is `29.62500` (`94.1 mu`); at `D = 4` (`540` states)
they drop to `10.45040` (`33.2 mu`) and `19.59573` (`62.2 mu`).  Thus the
finite-window floor falls as the window grows, so these values cannot be
read as an infinite-space floor; they only show that a complement floor
above `mu` is plausible.  The `D = 2` values are exact rationals: `133/8`
and `237/8` (`SU(2)` core/full), `97/2` and `153/2` (`SU(3)` core/full).
Because `Q_D` is a subspace of the infinite-space complement `Q`, the
finite-window minimum is an *upper* bound on `lambda_min(Q h Q)`, not a
lower bound, and it cannot increase with `D`.  The test asserts the exact
`D = 2` values and the `D = 4 <= D = 2` inequality.  The sharp
`C`-dependent infinite-space tail floor remains open.

The same test also checks the cutoff trend at fixed window `D = 4` for the
`SU(2)` operator.  As `C` grows the complement `Q` shrinks (`P_C` embeds
in `P_{C'}` for `C <= C'`), so the compressed complement minimum cannot
decrease with `C`.  At `g = 1`: the core floor is `10.45040` for `C = 0`
and `C = 1`, and `23.12500` for `C = 2` and `C = 3`; the full floor is
`19.59573` for `C = 0` and `C = 1`, and `40.12500` for `C = 2` and
`C = 3`.  The odd-cutoff plateaus occur because the `degree = 1` and
`degree = 3` states do not lower the complement minimum.  The test
asserts this monotonicity in `C`.  These remain finite-window upper
bounds on `lambda_min(Q h Q)`; the sharp `C`-dependent infinite-space
tail floor remains open.

The Rust test `finite_window_complement_degree_shells` resolves the
`SU(2)` `D = 4` window by field degree and checks the degree band of `h`.
The window has only even degrees: `d = 0` (`1` state), `d = 2` (`45`
states), and `d = 4` (`495` states); the odd shells are empty.  That is
why the cutoff plateaus occur: `Q_{C=0}` equals `Q_{C=1}` and `Q_{C=2}`
equals `Q_{C=3}` as subspaces.  The blocks of `h` vanish outside degree
offsets `{0, 2, 4}`, matching the quadratic (`+/-2`) and quartic (`+/-4`)
terms.  The exact diagonal shell minima are `133/8`, `185/8` (core) and
`237/8`, `321/8` (full) at `d = 2, 4`.  The `C = 2` complement is the
degree-4 shell, so its floor is `185/8` (`23.125`) core and `321/8`
(`40.125`) full.  The `C = 0` floor is lower than either shell minimum
(`10.45040` core, `19.59573` full), because the `(2, 4)` band coupling
lowers it by about `6.2` (core) and `10.0` (full).  This is a
finite-window diagnostic only; the sharp `C`-dependent infinite-space
tail floor remains open.

The Rust test `finite_window_complement_tail_floor` now pins the exact
`C = 2` floors: at `D = 4` the `SU(2)` complement is exactly the degree-4
shell, and the floor is `185/8` (core) and `321/8` (full).  The new test
`finite_window_complement_su3_degree_shells` resolves the `SU(3)` `D = 2`
window by field degree.  It has only the vacuum (`d = 0`, `1` state) and
the degree-2 shell (`d = 2`, `300` states); the `C = 0` complement is
exactly the degree-2 shell.  The exact diagonal shell minima are `97/2`
(core) and `153/2` (full), equal to the measured `C = 0` floors.  The
only nonzero off-diagonal block is `(0, 2)`, with norms `19.91858` (core)
and `26.84679` (full); the diagonal blocks are `(0, 0) = 39`, `(2, 2) =
57.5` (core) and `(0, 0) = 63`, `(2, 2) = 85.5` (full).  All other degree
blocks vanish.  This is a finite-window diagnostic only; the sharp
`C`-dependent infinite-space tail floor remains open.

The new Rust test `finite_window_complement_general_g_scaling` checks the
general-`g` scaling of the finite-window complement floor on the `SU(2)`
`C = 0`, `D = 2` window (`45` complement states).  With `width_a = g^{-1/3}`
the `k = 0` core obeys the exact dilation identity `h_core(g) = g^{2/3}
h_core(1)` (the `.cdb` `qym-y16h-*` checks), so the truncated core floor is
`(133/8) g^{2/3}`: the test asserts it at `g in {0.25, 0.5, 1, 2}` and
measures `16.625`, `16.625`, `16.625`, `16.625` after division by `g^{2/3}`.
The full operator adds the dispersion term with `g^{-2/3}`; its compressed
complement floor is `(133/8) g^{2/3} + 13 g^{-2/3}` to numerical precision:
`39.35558`, `31.10931`, `29.625`, `34.58003` at `g = 0.25, 0.5, 1, 2`, and
the test asserts the formula.  Thus the full floor is not monotone in `g`
(dispersion dominates at small `g`, the quartic at large `g`).  The test
also asserts `full >= core` and `full >= mu(g) = (g^2/32)^{1/3}` at every
`g`.  The same decomposition holds for `SU(3)` at `C = 0`, `D = 2`: the
core floor is `(97/2) g^{2/3}` and the full floor is `(97/2) g^{2/3} +
28 g^{-2/3}`; the test checks `g in {0.5, 1, 2}`, measuring full floors
`75.00031`, `76.5`, `94.62785`.  For `SU(2)` `C = 2`, `D = 4` (`Q = 495`),
the test checks `g in {0.5, 2}` and matches `(185/8) g^{2/3}` (core) and
`(185/8) g^{2/3} + 17 g^{-2/3}` (full); the measured full floors are
`41.55366` and `47.41798`.  For the `SU(2)` `C = 0`, `D = 4` window
(`Q = 540`), where the complement has degrees `2` and `4`, the core
floor still scales exactly (`10.45040` times `g^{2/3}`), but the simple
additive formula fails: measured full floors are `20.22060`, `19.59573`,
`22.68843` at `g = 0.5, 1, 2`, versus additive `21.1008`, `19.59573`,
`22.3502`.  Off-diagonal mixing breaks additivity away from the simple
shell cases; only `full >= core` and the U4 floor are asserted.  These
are finite-window upper bounds only; the sharp `C`-dependent
infinite-space tail floor remains open.  Symbolically,
`docs/qym_magnetic_packet.cdb` carries the new `qym-y16i-*` block.
It verifies that `F(s) = c s + d/s` has its unique minimiser at
`s0 = sqrt(d/c)` with value `2 sqrt(c d)`, the AM-GM square identity
`F - 2 sqrt(c d) = (sqrt(c s) - sqrt(d/s))^2`, the vanishing derivative
at `g0 = (d/c)^(3/4)`, and the U4 margin decomposition
`F - mu = (c - 2^(-5/3)) s + d/s`.

The new Rust assertions in `finite_window_complement_su3_degree_shells`
and `finite_window_complement_degree_shells` check that, on each field
degree shell `N`, the full operator block equals the core block plus the
scalar `g^{-2/3} (2N + M) I`, with `M = 3 n_color`.  At `g = 1` the shifts
are `13` on the `SU(2)` `d = 2` shell, `17` on `d = 4`, `24` on the `SU(3)`
vacuum shell, and `28` on the `SU(3)` `d = 2` shell.  This explains why the
full floor is additive exactly on single-degree complements: on one shell
the dispersion adds a constant to the core block, and the eigenvector does
not change.  For the `SU(2)` `C = 0`, `D = 4` complement, the two shells
remain coupled by the `(2, 4)` block, so the additive prediction fails.
Symbolically, the new `qym-y16j-*` block (`9` checks) in
`docs/qym_magnetic_packet.cdb` (`371` zero-intent checks, SHA-256
`c7b91dbe7543ec723afad04a48a240b831460e990ed8a818d8641f78e4021785`)
verifies the cross-product identity `|k x A|^2 = k^2 A^2 - (k.A)^2`, the
kinetic shell formula `g^{2/3}(2N + M)/8`, the dispersion scalar
`g^{-2/3}(2N + M)`, the ratio `8 g^{-4/3}`, and the four shell shift
values with one nonzero mutation.  These facts are finite-window and
algebraic support only; the sharp `C`-dependent infinite-space tail floor
remains open.

The new `qym-y16k-*` block (`8` checks) in
`docs/qym_magnetic_packet.cdb` (`379` zero-intent checks, SHA-256
`6c7050eafabe7f7c7cab0c9bc376fc7f7572bbeabcbcd6e590b445d281728683`)
proves the same shell scalar identity in the exact unnormalized monomial
Fock basis for `n_color = 1` and `2`: on the k-vacuum block of fixed
amplitude degree `d`, the dispersion block is `(2d + 3 n_color) I` for
`d = 0, 1, 2`.  The two nonzero mutations check a wrong scalar shift and
the nonzero off-shell action of `D` from the vacuum.  The new Rust test
`degree_shell_scalar_identity_beyond_window` verifies the live identity
outside the dense windows at `SU(2)` k-free degree `6` (`g = 0.5, 1, 2`)
and `SU(3)` k-free degree `4` (`g = 1`).  The identity is a block
statement on the k-free sector, not a full diagonalization; the sharp
`C`-dependent infinite-space tail floor remains open.

The new `qym-y16l-*` block (`8` checks) in
`docs/qym_magnetic_packet.cdb` (`387` zero-intent checks, SHA-256
`b92b149206a8c221135c375b6a113edb114a55eca2c6c5e297e4f8d155e27f7e`)
fixes the exact degree `+/-2` blocks of the k-vacuum dispersion operator
`P_k D P_k`.  The `d -> d+2` block is the raising operator
`sum_m (a_m^dag)^2` (`n_color = 1, 2`, `d = 0, 1`, four matrix checks),
the `2 -> 0` block is the lowering operator `sum_m a_m^2` with
coefficients `n (n - 1)` in the unnormalized monomial basis (two matrix
checks), and the `0 -> 4` block vanishes.  One nonzero mutation checks
that a wrong raising coefficient is detected.  Together with `qym-y16k`,
this fixes the exact block-tridiagonal structure of `P_k D P_k`.  The
new Rust test `dispersion_k_vacuum_offdiagonal_blocks` verifies the live
normalized-Fock blocks on the `SU(2)` degree-2 single-mode state for
`g in {0.5, 1, 2}`: the degree-4 components carry `sqrt(12)` (same mode)
and `sqrt(2)` (one pair in a different mode), and the degree-0 component
carries `sqrt(2)`.  This is finite-degree and algebraic support only;
the sharp `C`-dependent infinite-space tail floor remains open.

The new `qym-y16m-*` block (`6` checks) in
`docs/qym_magnetic_packet.cdb` (`393` zero-intent checks, SHA-256
`f0a637d35d8784fae15c7d84f1e54aa4765a046f9315c6e28822f885d03ea850`)
verifies the closed form of the k-vacuum dispersion block.  The epsilon
contraction `sum_{i,j} eps_{ijk} eps_{ijm} = 2 delta_{km}` together with
`<0|k_j k_l|0> = delta_{jl}` gives the exact identity
`P_k D P_k = sum_m (a_m^dag + a_m)^2` on the 3 n_color field modes.
The normalized single-mode matrix elements of `q^2` are diagonal
`2n + 1` and symmetric raising entry `sqrt((n + 1)(n + 2))`, checked on
a truncated 6-state ladder basis with two nonzero mutations.  Since
`q = sqrt(2) x`, `P_k D P_k` is multiplication by `2 |x|^2`.  This
gives a useful negative result for `YA8(a)`: for every fixed Hermite
cutoff `C`, the compression of this dispersion block to the tail
`degree > C` has infimum `0`.  Take a bump of width `epsilon` near the
origin and project it onto the orthogonal complement of all Hermite
functions of total degree `<= C`; the projection is `O(epsilon^{M/2})`
in norm, so the normalized state stays localized and has
`<x^2> = O(epsilon) -> 0`.  Thus the dispersion block alone cannot
give a sharp `C`-dependent positive tail floor, and any such floor must
use the full `h` with its field kinetic and quartic terms.  This is
algebraic and analytic support only; the sharp `C`-dependent
infinite-space tail floor remains open.

The new `qym-y16n-*` block (`12` checks) in
`docs/qym_magnetic_packet.cdb` (`405` zero-intent checks, SHA-256
`9c1ec40bf28312783c8c4457cb1c2109cff771775fec829d827b2a4f5d8ab4ce`)
gives an explicit infinite-space, `C`-dependent lower bound on the
k-vacuum block.  The single-mode quadratic part obeys
`(1/(2 wa^2)) p^2 + wa^2 Q^2 = A (2N + 1) + B (a^dag^2 + a^2)` with
`A = 1/(8 wa^2) + wa^2`, `B = wa^2 - 1/(8 wa^2)`, and
`A^2 - B^2 = 1/2`.  The positivity identities
`Q^2 = 2N + 1 + (a^dag^2 + a^2) >= 0` and
`4 p^2 = 2N + 1 - (a^dag^2 + a^2) >= 0` give
`H_quad >= (A - |B|)(2N + M)` with
`A - |B| = min(g^{2/3}/4, 2 g^{-2/3})`.  In the even-parity field sector
the tail degree `> C` starts at `N_min = 2 (floor(C/2) + 1)`, so the
bound is `min(g^{2/3}/4, 2 g^{-2/3})(2 N_min + M)`.  At `g = 1` this is
`(2 N_min + M)/4`: `13/4` (`SU(2)`, `C = 0`), `17/4` (`SU(2)`, `C = 2`),
and `7` (`SU(3)`, `C = 0`).  The new Rust test
`k_vacuum_quadratic_tail_floor_bound` verifies the live finite-window
full floors against this bound at `SU(2)` for `g in {0.25, 0.5, 1, 2}`
and `C in {0, 2}`, and at `SU(3)` `g = 1, C = 0`.  This is a rigorous infinite-space bound on the k-vacuum block only; k-excited states are not covered, so the full-space sharp `C`-dependent tail floor remains open.

The new `qym-y16o-*` block (`16` checks) in
`docs/qym_magnetic_packet.cdb` (`421` zero-intent checks, SHA-256
`9c933bdffb5598ce6311f415cc33916e0b386542f43030ae6e9470ca6b6bc695`)
generalizes the single-mode k-vacuum quadratic block to both widths `wk`,
`wa`: `(1/(2 wa^2)) p^2 + wk^2 wa^2 q^2 = A (2N + 1) + B (a^dag^2 + a^2)`
with `A = 1/(8 wa^2) + wk^2 wa^2`, `B = wk^2 wa^2 - 1/(8 wa^2)`, and
`A^2 - B^2 = wk^2/2 = s^2` with `s = wk/sqrt(2)`. The Bogoliubov mode
`b = u a + v a^dag` (`u^2 - v^2 = 1`) gives
`2 b^dag b + 1 = (u^2 + v^2)(2N + 1) + 2 u v (a^dag^2 + a^2)`, so each mode
equals `s (2 b^dag b + 1) >= s I`. Summed over `M = 3 n_color` field modes
this gives the infinite-space lower bound `M wk/sqrt(2)` on the k-vacuum
compression, independent of `g` and of the `width_a` squeeze: `9/sqrt(2)`
for `SU(2)` (`M = 9`) and `12 sqrt(2)` for `SU(3)` (`M = 24`) at `wk = 1`.
These improve on the `qym-y16n` bounds at `C = 0` and `C = 2`. The Rust test
`k_vacuum_quadratic_tail_floor_bound` checks the live finite-window full
floors against `M/sqrt(2)` as well. This remains a rigorous k-vacuum-block
bound; k-excited states are not covered, so the full-space sharp
`C`-dependent tail floor remains open.

The new `qym-y16p-*` block (`17` checks) in
`docs/qym_magnetic_packet.cdb` (`438` zero-intent checks, SHA-256
`81ee19b005928c30da08734fb6447d7aa976ed13c7d3cbdbfeccae9a3907f6e5`)
settles the k-excited gap in the negative direction. The dispersion
`D = (wk^2 wa^2 / 2) sum_{i,a} B_{i,a}^2` with
`B_{i,a} = sum_{j,k} eps_{ijk} Q_{k,j} q_{k a}` is a sum of squares of
Hermitian operators, so `D >= 0` and `h >= h_core (x) I_k`. The epsilon
contraction `sum_{i,j} eps_{ijk} eps_{ijl} = 2 delta_{kl}` and
`(Q_k^2)[0,0] = 1` reproduce the `qym-y16n` / `qym-y16o` k-vacuum
compression `wk^2 wa^2 sum_{k,a} q_{k a}^2`. A squeezed canonical pair
`b = cosh(r) a + sinh(r) a^dag` with `t = exp(-r)` obeys `Q = t Q_b`,
`P = P_b / t` and `<Q^2> = t^2 -> 0` in the squeezed vacuum, so the
dispersion expectation `c t^2` goes to zero at fixed field moments (with
a nonzero `t = 1/2` value and an opposite-squeeze mutation). Because
`D >= 0`, the full-space infimum and the field-degree tail infimum both
reduce to the `k = 0` core ones; the k-vacuum compression floor
`M wk / sqrt(2)` bounds the non-invariant compression `P_k h P_k`, not
the full space. The new Rust test
`k_squeeze_dispersion_reduction_and_core_floor` checks the squeezed
moment, the vanishing expectation, and the `SU(2) g = 1 C = 0 D = 4`
finite-window floors: core `10.4504` versus k-vacuum full `19.59573`.
The sharp full-space `C`-dependent tail floor therefore reduces to the
still-open `k = 0` core tail floor.

The new `qym-y16q-*` block (`16` checks) in
`docs/qym_magnetic_packet.cdb` (`454` zero-intent checks, SHA-256
`64c2bedf32419aca74fc1dc5b52118ce0a4a8a1e0a164e0e0944b05252a6c4a8`)
maps the SU(2) `k = 0` core quartic potential to the cofactor matrix of
the 3x3 field matrix `A_{j a}`: `B_{i a} = 2 C_{i a}`, so
`V_4 = (g^2/8) sum B^2 = (g^2/2) sum C^2 >= 0`. All 2x2 minors vanish
on the rank-1 cone `A_{j a} = s_j n_a`, a 5-parameter valley of zero
potential. With color 2 as Cartan (`A_{j 2}=a_j`, `A_{j 0}=u_j`,
`A_{j 1}=v_j`) the transverse pieces are `B_{i 0}=2(v x a)_i`,
`B_{i 1}=2(a x u)_i`, `B_{i 2}=2(u x v)_i`; the quadratic part of `V_4`
in `(u,v)` is `(g^2/2)(|u x a|^2+|v x a|^2)` with mass matrix
`M(a)=|a|^2 I - a a^T` obeying `M a = 0`, `M^2=|a|^2 M`,
`tr M=2|a|^2`, `det M=0`. Four transverse modes of frequency `g|a|`
give zero-point energy `2g|a|`, growing linearly along the valley. The
Rust test `su2_quartic_cofactor_and_rank1_valley` binds these identities
to `structure_constant`. This is symbolic support only; the sharp
`C`-dependent `k = 0` core Hermite-tail floor remains open.

The new `qym-y16r-*` block (`17` checks) in
`docs/qym_magnetic_packet.cdb` (`471` zero-intent checks, SHA-256
`08a45d3ff63831738a0c0009a8a9b1505d243659694371689dedf06a94cc676a`)
extends this to SU(3) in the `qym_y6_su3_f` basis (Cartan indices
6, 7). Since `f_{a 6 7} = 0`, `V_4` vanishes on the 6-parameter
Cartan slice. With `H_j = h_{j 6} T_6 + h_{j 7} T_7` the three root
vectors `h_1 = h_{j 6}`, `h_2 = h_{j 6}/2 + sqrt(3) h_{j 7}/2`,
`h_3 = -h_{j 6}/2 + sqrt(3) h_{j 7}/2` obey `h_2 = h_1 + h_3`.
Linearizing in the 18 transverse fields gives
`B_{i,su} = 2(v_r x h_r)_i`, `B_{i,sv} = -2(u_r x h_r)_i` for the
pairs `(0,3), (1,4), (2,5)`, zero Cartan components, and
`V_2 = (g^2/2) sum_r (|u_r x h_r|^2 + |v_r x h_r|^2)`. Each root
mass matrix has eigenvalues `(|h_r|^2, |h_r|^2, 0)`, giving 12
confined modes and 6 zero modes (`dim SU(3)/T^2`); zero-point energy
is `2 g |h_r|` per root. The Rust test
`su3_cartan_valley_root_quadratic_form` binds these identities to
`structure_constant` in the standard Gell-Mann basis (Cartan indices
2, 7). Symbolic support only; the sharp `C`-dependent `k = 0` core
Hermite-tail floor remains open.

The new `qym-y16s-*` block (`8` checks) in `docs/qym_magnetic_packet.cdb`
(`479` zero-intent checks, SHA-256
`e1ebf067af19f3cbe217c1d243e7fad752e1e190fae6cc0fe0d11160122a3e38`)
verifies the transverse valley commutator and scaling. For the reduced
two-coordinate block `(x, y)` with `A = p_y` and `B = g x y`,
`[p_y, x y] = -i x`, and `(p_y +- i g x y)^dag (p_y +- i g x y) =
p_y^2 + g^2 x^2 y^2 +- g x`; thus
`p_y^2 + g^2 x^2 y^2 >= g |x|`. The 1D operator `p_x^2 + g |x|` obeys
the scaling identity `p_x^2 + g |x| = g^{2/3} (p_xi^2 + |xi|)` under
`x = g^{-1/3} xi`, `p_x = g^{1/3} p_xi`. This is symbolic support for
the transverse zero-point confinement mechanism; it is a reduced
comparison model and not a proof of the full 9/24-coordinate core tail
floor, which remains open.

The new Rust test `finite_window_core_tail_floor_d6` in
`fock_sirk/tests/qym_excitation_gap_cert.rs` extends the SU(2) `k = 0` core
complement floor to the `D = 6` field window (`3544` states) with Lanczos
and full reorthogonalization (`300` steps). At `g = 1`, `C = 0` gives
`lambda_min = 7.724383` (down from `10.450400` at `D = 4`), `C = 2` gives
`14.50356` (down from `23.125` at `D = 4`), and `C = 4` gives `29.625` on
the degree-6 shell; the residual is at most `6.5e-16`. These remain
finite-window upper bounds only; the sharp `C`-dependent infinite-space
core tail floor remains open.

The new `qym-y16t-*` block (`6` checks) in `docs/qym_magnetic_packet.cdb`
(`485` zero-intent checks, SHA-256
`e480f4f57208800917a25c12921308f77932d5365047c83d0f3976d3dec1b34a`)
verifies an explicit positive lower bound for the reduced 1D operator
`p^2 + |x|`. For smooth `f`, `(p +- i f)^dag (p +- i f) = p^2 + f^2 +-
f'` gives `p^2 >= -f^2 + |f'|`. With `f(x) = b |x|^{1/2}`,
`a = 1 - b^2` and `r = |x|`, this gives `p^2 + |x| >= a r + b/(2
sqrt(r))`. At `b = 1/2`, `a = 3/4`, the minimum is at
`r* = (1/6)^{2/3}` and equals `c = 3 * 6^{1/3} / 8 > 0` with
`c^3 = 81/256`. Scaling gives `p_x^2 + g |x| >= c g^{2/3}`. This is an
explicit positive lower bound for the reduced 1D comparison operator
only, not a proof of the full 9/24-coordinate core tail floor, which
remains open.

**Progress (2026-12-30, optimized constant for the 1D comparison operator):** The new `qym-y16u-*` block (`10` checks) in [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) (`495` zero-intent checks total, SHA-256 `6cd3a46f9f1c5c6aa8a61d5604a4b64739a63c7984dc2e25afa8cfad7ae04dbf`) optimizes the `b` constant in the reduced 1D bound from `qym-y16t-*`. From `p^2 + |x| >= a r + b/(2 sqrt(r))` with `a = 1 - b^2`, the minimum over `r > 0` is `c(b) = 3 a^{1/3} b^{2/3} 2^{-4/3}`. Its derivative is `2^{2/3} (1/2 - b^2) / (b^{1/3} (1 - b^2)^{2/3})`, which vanishes at `b = 1/sqrt(2)` (`b^2 = 1/2`, `a = 1/2`); the second derivative there is `-4 < 0`, so this point is the maximum. At `b = 1/sqrt(2)` the constant is `c = 3/4` with `c^3 = 27/64`, and the minimum at `r* = (b/(4a))^{2/3}` equals `3/4`. The block checks these identities, the improvement `3/4 > 3 * 6^{1/3} / 8` over the `b = 1/2` value, and nonzero mutations. Scaling gives `p_x^2 + g |x| >= (3/4) g^{2/3}`. This is an explicit positive lower bound for the reduced 1D comparison operator only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Progress (2026-12-30, `D = 8` finite-window core tail floor):** The new Rust test `finite_window_core_tail_floor_d8` in `fock_sirk/tests/qym_excitation_gap_cert.rs` extends the SU(2) `k = 0` core complement floor to the `16414`-state `D = 8` field window with a sparse Hamiltonian (`533572` stored entries) and sparse Lanczos with full reorthogonalization (`300` steps; residual at most `6.9e-11`). At `g = 1`: `C = 0` gives `lambda_min = 6.477713` (down from `7.724383` at `D = 6`), `C = 2` gives `10.45009` (down from `14.50356` at `D = 6`), and `C = 4` gives `18.18699` (down from `29.625` at `D = 6`). The floors stay nonnegative, increase with `C`, and decrease from `D = 6` to `D = 8`. These are finite-window upper bounds only; the sharp `C`-dependent infinite-space core tail floor remains open.

**Progress (2026-12-30, `D = 10` finite-window core tail floor):** The new Rust test `finite_window_core_tail_floor_d10` in `fock_sirk/tests/qym_excitation_gap_cert.rs` extends the SU(2) `k = 0` core complement floor to the `60172`-state `D = 10` field window with a sparse Hamiltonian (`2592772` stored entries) and sparse Lanczos with full reorthogonalization (`300` steps; residual at most `2.7e-11`). At `g = 1`: `C = 0` gives `lambda_min = 5.975887` (down from `6.477713` at `D = 8`), `C = 2` gives `8.748853` (down from `10.45009` at `D = 8`), and `C = 4` gives `13.27117` (down from `18.18699` at `D = 8`). The floors stay nonnegative, increase with `C`, and decrease from `D = 8` to `D = 10`. These are finite-window upper bounds only; the sharp `C`-dependent infinite-space core tail floor remains open.

**Progress (2026-12-30, reduced valley block normalization):** The new `qym-y16v-*` block (`8` checks) in [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) (`503` zero-intent checks total, SHA-256 `64a7101fb8e68f639fdb8a568307707caf4ac3226caa56088da6167089d4d29b`) fixes the overall kinetic normalization of the reduced two-coordinate valley block: `H_red = (1/2)(p_x^2 + p_y^2 + g^2 x^2 y^2) = (1/2) p_x^2 + (1/2) p_y^2 + (g^2/2) x^2 y^2`. Combined with `qym-y16s-*` (`p_y^2 + g^2 x^2 y^2 >= g |x|`) and `qym-y16u-*` (`p_x^2 + g |x| >= (3/4) g^{2/3}`), this gives the reduced-block floor `H_red >= (3/8) g^{2/3}` with `(3/8)^3 = 27/512`. Under `x = g^{-1/3} xi`, `y = g^{-1/3} eta`, `p_x = g^{1/3} p_xi`, `p_y = g^{1/3} p_eta`, the block scales as `H_red = (g^{2/3}/2)(p_xi^2 + p_eta^2 + xi^2 eta^2)`. Nonzero mutations check a dropped factor `1/2` and a wrong cube. This is still a reduced comparison block only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Progress (2026-12-30, SU(3) `D = 4` sparse finite-window core tail floor):** The new Rust test `finite_window_core_tail_floor_su3_d4` in `fock_sirk/tests/qym_excitation_gap_cert.rs` computes the SU(3) `k = 0` core complement floor in the `17851`-state `D = 4` field window with a sparse Hamiltonian (`660463` stored entries) and sparse Lanczos with full reorthogonalization (`300` steps; residual at most `6.1e-17`). The dense path was infeasible at this size; the sparse path resolves it. At `g = 1`: `C = 0` gives `lambda_min = 31.38603` (down from `97/2 = 48.5` at `D = 2`, `Q = 17850`), and `C = 2` gives `58.0` (`Q = 17550`). These are finite-window upper bounds only; the sharp `C`-dependent infinite-space core tail floor remains open.

**Progress (2026-12-30, sharper explicit 1D bound with a two-term trial function):** The new `qym-y16w-*` block (`8` checks) in [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) (`511` zero-intent checks total, SHA-256 `6ed9076f223119d53dcf7ee749773648431052d150d0033227da596a92ac2de4`) improves the reduced 1D bound from `p^2 + |x| >= 3/4` to `p^2 + |x| >= 9/10`. With `r = |x| = s^2`, `s > 0`, it uses the trial function `f(x) = (s/2 + s^3)/(1 + s^2) = |x|^{1/2} (|x| + 1/2)/(1 + |x|)`. The square identity `p^2 >= -f^2 + |f'|` gives `p^2 + |x| >= R(s) = s^2 - f^2 + f'(r)` with `f'(r) = (df/ds)/(2s)`, and the block verifies `R(s) = (4 s^5 + 2 s^4 + 3 s^3 + 5 s^2 + 1)/(4 s (s^2 + 1)^2)`. For the rational bound `9/10`, `R(s) - 9/10 = P(s)/(20 s (s^2 + 1)^2)` with `P(s) = 2 s^5 + 10 s^4 - 21 s^3 + 25 s^2 - 18 s + 5`. Sturm root counting gives no root of `P` in `(0, inf)` and `P(1) = 3 > 0`, so `P(s) > 0` for all `s > 0`; the denominator is positive. Hence `p^2 + |x| >= 9/10`, and scaling gives `p_x^2 + g |x| >= (9/10) g^{2/3}`. Mutations check the failed `19/20` bound (two positive roots) and a dropped derivative term. This is still a reduced 1D comparison-model bound only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Progress (2026-12-30, reduced 1D bound improved to `14/15`):** The new `qym-y16x-*` block (`9` checks) in [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) (`520` zero-intent checks total, SHA-256 `1949255ed6c8f2da59b608b0e10345bee4f397546ff89f294d16b8a8c5693a9c`) improves the reduced 1D bound from `p^2 + |x| >= 9/10` to `p^2 + |x| >= 14/15`. With `r = |x| = s^2`, `s > 0`, it uses `f(x) = ((3/10) s + (3/2) s^3)/(1 + (3/2) s^2)`. The square identity `p^2 >= -f^2 + |f'|` gives `p^2 + |x| >= R(s) = s^2 - f^2 + f'(r)`, with `R(s) = (420 s^5 + 225 s^4 + 182 s^3 + 405 s^2 + 30)/(50 s (3 s^2 + 2)^2)`. The block verifies `R(s) - 14/15 = P(s)/(150 s (3 s^2 + 2)^2)` with the quartic `P(s) = 675 s^4 - 1134 s^3 + 1215 s^2 - 560 s + 90`. Sturm root counting gives no root of `P` in `(0, inf)` and `P(1) = 286 > 0`, so `P(s) > 0` for all `s > 0`; the denominator is positive. Hence `p^2 + |x| >= 14/15`, scaling gives `p_x^2 + g |x| >= (14/15) g^{2/3}`, and the reduced two-coordinate block has floor `H_red >= (7/15) g^{2/3}`. Mutations check the failed `19/20` bound (three positive roots) and the old `7/15` floor. This is still a reduced comparison-model bound only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Progress (2026-12-30, Rust binding for the reduced 1D/2D valley bounds):** The new unit test `reduced_valley_one_dimensional_bound_constants` in `nested_fock_algebra/src/yang_mills_momentum.rs` binds the `qym-y16x-*` witness to live code. It evaluates the trial function `f(s) = ((3/10) s + (3/2) s^3)/(1 + (3/2) s^2)`, its derivative `f'(r) = (df/ds)/(2s)`, and the remainder `R(s) = s^2 - f^2 + f'(r)` on a log grid in `s`. It checks `R(s) >= 14/15`, the numerator identity with `P(1) = 286`, the asymptotic approach to `14/15`, the ordering `14/15 > 9/10 > 3/4`, and the scaled floors `(14/15) g^{2/3}` and `(7/15) g^{2/3}` for `g in {0.25, 0.5, 1, 4}`. This binds the reduced comparison bounds only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Progress (2026-12-30, `D = 12` finite-window core tail floor):** The new Rust test `finite_window_core_tail_floor_d12` in `fock_sirk/tests/qym_excitation_gap_cert.rs` extends the SU(2) `k = 0` core complement floor to the `186142`-state `D = 12` field window with a sparse Hamiltonian (`9889906` stored entries) and sparse Lanczos with full reorthogonalization (`300` steps; residual at most `1.1e-10`). At `g = 1`: `C = 0` gives `lambda_min = 5.778417` (down from `5.975887` at `D = 10`), `C = 2` gives `7.778932` (down from `8.748853` at `D = 10`), and `C = 4` gives `10.66309` (down from `13.27117` at `D = 10`). The floors stay nonnegative, increase with `C`, and decrease from `D = 10` to `D = 12`. These are finite-window upper bounds only; the sharp `C`-dependent infinite-space core tail floor remains open.

**Progress (2026-12-30, reduced 1D bound improved to `1`):** The new `qym-y16y-*` block (`9` checks) in [`qym_magnetic_packet.cdb`](qym_magnetic_packet.cdb) (`529` zero-intent checks total, SHA-256 `24d6d215a76927e7c661eb132ac971f5bb7d739fc9698d9a972c637a086915c3`) improves the reduced 1D bound from `p^2 + |x| >= 14/15` to `p^2 + |x| >= 1`. With `r = |x| = s^2`, `s > 0`, it uses `f(x) = ((3/20) s + (171/50) s^3 + 5 s^5)/(1 + (297/50) s^2 + 5 s^4)`. The square identity `p^2 >= -f^2 + |f'|` gives `p^2 + |x| >= R(s) = s^2 - f^2 + f'(r)`, with `R(s) = (252000 s^9 + 125000 s^8 + 320872 s^7 + 360000 s^6 + 108540 s^5 + 215324 s^4 + 9775 s^3 + 46845 s^2 + 750)/(4 s (250 s^4 + 297 s^2 + 50)^2)`. The block verifies `R(s) - 1 = P(s)/(4 s (250 s^4 + 297 s^2 + 50)^2)` with the degree-9 `P(s) = 2000 s^9 + 125000 s^8 - 273128 s^7 + 360000 s^6 - 344296 s^5 + 215324 s^4 - 109025 s^3 + 46845 s^2 - 10000 s + 750`. Sturm root counting gives no root of `P` in `(0, inf)` and `P(1) = 13470 > 0`, so `P(s) > 0` for all `s > 0`; the denominator is positive. Hence `p^2 + |x| >= 1`, scaling gives `p_x^2 + g |x| >= g^{2/3}`, and the reduced two-coordinate block has floor `H_red >= (1/2) g^{2/3}`. Mutations check the failed `21/20` bound (three positive roots) and the old `7/15` floor. This is still a reduced comparison-model bound only; the sharp `C`-dependent `k=0` core Hermite-tail floor remains open.

**Scope note (2026-12-30):** The qualitative mass gap of QYM in the nested-Fock/Mehler/`book.tex` version is already proved in `../timepiece`: `ChapterYangMillsK0FreeResolvent.lean` and `ChapterYangMillsK0MassGap.lean` (audited in `Work/YangMillsK0MassGapAudit.lean`, 18/18 theorems, zero `sorry`) prove the positive rest-frame `k = 0` excitation mass gap `M_phys(g) = lambda_1(h(0)) - lambda_0(h(0)) > 0`, its global `SU(N)` colour-singlet inheritance, and the PVM spectral gap. The phrase "remains open" in the QYM progress entries above refers only to the quantitative infinite-space SIRK/Hermite-tail lower bound and the sharp `C`-dependent `k = 0` core tail floor, not to the existence of the mass gap. The separate Clay Millennium / Osterwalder-Schrader 4D continuum mass gap also remains open.
