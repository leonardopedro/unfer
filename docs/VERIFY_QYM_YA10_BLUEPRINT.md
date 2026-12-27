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
probe (identity error `2.2e-8` / `1.5e-7`, `delta = 0.4501` / `1.1900`
against bounds `2.8653` / `3.1870`).
