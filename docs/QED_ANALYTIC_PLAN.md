# Quantum Electrodynamics (U(1) Maxwell & charged-matter boundary) — analytic and Cadabra2 plan

This plan is the QED analytic/symbolic companion to
[QED numerical plan](QED_NUMERICAL_PLAN.md),
[VERIFY_NESTED_FOCK_ENCLOSURE.md](VERIFY_NESTED_FOCK_ENCLOSURE.md), and
[`PLAN_LEAN_SPECIALIST_QED_FLOW.md`](../../timepiece/PLAN_LEAN_SPECIALIST_QED_FLOW.md),
applying the architectural and certificate lessons of
[PHI4_ANALYTIC_PLAN.md](PHI4_ANALYTIC_PLAN.md) under
[`book.tex`](../../timepiece/book.tex).

---

## 1. Exact `book.tex` QED Hamiltonian & Continuous-Momentum Maxwell Fibre

Per [`book.tex`](../../timepiece/book.tex) (§"Quantization due to time-evolution", lines
6486–6530, 7014–7085, and §"Free electromagnetic field: an exact example", lines 7412–7442):

1. **Abelian limit of the 3D `99`/`31` Weyl-gauge arena (`qedOneParticleHamiltonian`):**
   Setting structure constants $f_{abc} = 0$ inside `ymHamiltonian (coreRepPoly 99) 0` drops
   all cubic/quartic gauge self-interactions, leaving the exact quadratic operator
   $h_{\mathrm{QED}} = \frac{1}{2}\sum_{m}\pi_m^2 + \frac{1}{2}\sum_m B_m^2$ with abelian curl
   $B_i = \varepsilon_{ijk}\partial_j A_k$ and nilpotent abelian BRST charge $\Omega^2 = 0$
   (`ChapterQedFreeFieldFlow.lean`, `ChapterQedBrstScope.lean`).
2. **Continuous-momentum Maxwell fibre (`h_QED^cont`) — exact QED analogue of PHI4 `momContModel`:**
   Just as PHI4 decouples continuous momentum $\vec{k} \in \mathbb{R}^3$ from the scalar field
   $\varphi \in \mathbb{R}$ on $L^2(\mathbb{R}^3_k \times \mathbb{R}_\varphi)$, the free
   electromagnetic field on continuous $L^2(\mathbb{R}^3_k \times \mathbb{R}^3_A)$ (`6` continuous
   coordinates $(k_1, k_2, k_3, A_1, A_2, A_3)$, zero static derivative coordinates and zero
   discrete momentum lattice) has the one-particle fibre operator
   $$h_{\mathrm{QED}}^{\mathrm{cont}}(\vec{k}, \vec{A}) = \frac{1}{2}|\vec{\pi}_A|^2 + \frac{1}{2}|\vec{k} \times \vec{A}|^2 = \frac{1}{2}\sum_{j=1}^3 \pi_j^2 + \frac{1}{2}\bigl(|\vec{k}|^2|\vec{A}|^2 - (\vec{k}\cdot\vec{A})^2\bigr).$$
   - **Exact continuous Gauss symmetry:** $[G(\vec{k}), h_{\mathrm{QED}}^{\mathrm{cont}}] = 0$ for the longitudinal generator $G(\vec{k}) = \vec{k}\cdot\vec{\pi}_A$, splitting $\vec{A} = \vec{A}_\perp \oplus \vec{A}_\parallel$ continuously fibre-by-fibre.
   - **Exact massless dispersion & IR no-gap obstruction:** on the two transverse polarizations $\vec{A}_\perp \perp \vec{k}$, the spectrum per fibre is $\omega(\vec{k})\bigl(n_{\perp,1} + n_{\perp,2} + 1\bigr)$ with $\omega(\vec{k}) = |\vec{k}|$, approaching $0$ as $|\vec{k}| \to 0$ (`photon_no_one_particle_gap` continues to hold identically).
   - **Outer quadratic lift:** $H_{\mathrm{QED}} = d\Gamma(h_{\mathrm{QED}}^{\mathrm{cont}})$ with $\Gamma(e^{-it h_F}) = e^{-it (d\Gamma(h))_F}$ unconditionally via [`ChapterSecondQuantizationFriedrichs.lean`](../../timepiece/BookProof/ChapterSecondQuantizationFriedrichs.lean) and $d\Gamma(h + cI) = d\Gamma(h) + c N_{\mathrm{out}}$.
3. **Charged-matter coupling doctrine (`D2` / `S32`):**
   Every matter/minimal coupling ($-e\,\vec{A}\cdot\vec{J}$, $\gamma \leftrightarrow e^+e^-$ Dirac spinor
   vertex, or static-charge source) must be assembled **inside** a single explicit inner $h$ on
   a specified core (with positron annihilation ordered **before** electron creation per
   `AGENTS.md` S32) and verified symmetric & lower-bounded before lifting to $d\Gamma(h)$.
   Lifting number-changing quartic exchanges outside $h$ is forbidden
   (`packetExchangeFam_two_unbounded_below`).

---

## 2. Present Cadabra2 & Certificate Baseline (`D1`–`D5`, `DA1`–`DA5` DONE, `2026-12-18`)

- [`qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb): passes all `45` zero-intent checks under strict `cadabra2-cli 2.5.15 private` (`PASS 36 / FAIL 0` workspace replay), covering the original 7 baseline checks plus `DA1`–`DA4`: continuous-momentum 6-coordinate Maxwell fibre/projectors/mutation control, inner-to-outer Lie/Gauss brackets on 1- and 2-photon states and product-lift mismatch control, the exact rational rank-2 signed Duhamel bound for both the fibre and displaced static-charge cells, charged-matter vertex ordering/hermiticity/$U(1)$ charge conservation, $O(e^2)$ one-loop vacuum polarization, displaced ground shift $\delta E=-e^2/\omega$, and the longitudinal zero-mode control.
- [`fixtures/qed_photon_energy_v1.json`](fixtures/qed_photon_energy_v1.json), [`fixtures/qed_live_cert_g0n2.json`](fixtures/qed_live_cert_g0n2.json) and [`fixtures/qed_rank2_amplitude_bound.json`](fixtures/qed_rank2_amplitude_bound.json): static free-photon energies `{1/2, 1, 3/2}`, the `g = 0`, `n₀ + n₁ ≤ 2` (`6×6`, `m = 3`) abelian cell consumed by [`ChapterQedLiveCert.lean`](../../timepiece/BookProof/Qed/ChapterQedLiveCert.lean), and the `qed-rank2-amplitude-bound/v1` record with fibre return interval `[3906213/3906250, 9999969741/10000000000]` and static-charge interval `[39999/40000, 9999750009/10000000000]` at `t = 1/100`.
- `DA5` lock: `scripts/verify_cdb_modules.sh` step `0a-QED` pins the SHA-256 digests of the QED `.cdb` and all three QED JSON fixtures; the record is also tabulated in [`VERIFY_NESTED_FOCK_ENCLOSURE.md`](VERIFY_NESTED_FOCK_ENCLOSURE.md).

---

## 3. Cadabra2 & Analytic Work Order (`DA1`–`DA5`)

| ID | Target module(s) | Exact deliverable & negative controls |
|---|---|---|
| **`DA1`** | [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) | Add exact symbolic checks for the continuous-momentum `6`-coordinate Maxwell fibre $h_{\mathrm{QED}}^{\mathrm{cont}}(\vec{k}, \vec{A}) = \frac{1}{2}|\vec{\pi}_A|^2 + \frac{1}{2}(|\vec{k}|^2|\vec{A}|^2 - (\vec{k}\cdot\vec{A})^2)$: exact Mehler–Hermite action, continuous Gauss commutation $[\vec{k}\cdot\vec{\pi}_A, h_{\mathrm{QED}}^{\mathrm{cont}}] = 0$, and transverse vs longitudinal projector split (with mutation control dropping $-(\vec{k}\cdot\vec{A})^2$). |
| **`DA2`** | [`docs/qed_abelian_maxwell.cdb`](qed_abelian_maxwell.cdb) | Encode exact inner-to-outer Lie-bracket reproduction `[dΓ(h₀), dΓ(A·J)] = dΓ([h₀, A·J])` and outer Gauss-law commutation `[dΓ(h_QED^cont), dΓ(k·π_A)] = 0` on 1- and 2-photon Fock states (contrasted against $d\Gamma(A)d\Gamma(B) \neq d\Gamma(AB)$). |
| **`DA3`** | `docs/qed_abelian_maxwell.cdb` → `docs/fixtures/qed_rank2_amplitude_bound.json` | Add PHI4 §5b's exact rational rank-2 signed Duhamel amplitude bound (`.T` bilinear overlap, downward `amp_floor`, orthogonality defect, Neumann margin) for real-time evolution of `h_QED^cont` and displaced static-charge $h_0 + e\,\vec{A}\cdot\vec{J}$ (`δE = -e²/ω`). |
| **`DA4`** | `docs/qed_abelian_maxwell.cdb` | Add charged-matter weak-coupling symbolic checks: (a) $\gamma \leftrightarrow e^+e^-$ vertex ordering (positron annihilation before electron creation, `[H, Q] = 0` $U(1)$ charge conservation) and $O(e^2) = O(\alpha)$ one-loop vacuum-polarization self-energy; (b) covariant vs Coulomb/Weyl longitudinal zero-mode control. |
| **`DA5`** | [`docs/VERIFY_NESTED_FOCK_ENCLOSURE.md`](VERIFY_NESTED_FOCK_ENCLOSURE.md) | Run strict `cadabra2-cli 2.5.15 private` replay (`PASS / FAIL 0`), pin SHA-256 checksums for all `.cdb` and JSON fixtures, and verify `bash scripts/check-non-claims` and link gates pass. |

---

## 4. Honest Boundaries

- There is **no photon mass gap** (`photon_no_one_particle_gap`); infrared-regulated (`irPhoton`) and Proca (`proca`) models remain comparison/regulator controls only.
- 3D (`99`/`31`) $\leftrightarrow$ 4D (`164`/`39`) BRST/time-slice equivalence, physical `ker Ω / im Ω` cohomology, interacting Dirac–Maxwell global existence, and QED continuum renormalization / Landau-pole analysis remain explicitly open and out of scope of finite/window certificates.
