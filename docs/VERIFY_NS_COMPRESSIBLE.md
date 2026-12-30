# Verification Record — Unconstrained Compressible Lagrangian Navier–Stokes

This note pairs the Cadabra2 symbolic module
[`ns_compressible_lagrangian.cdb`](ns_compressible_lagrangian.cdb) (CHECK 1–28 plus exact-rational rank-2 checks),
the Lean 4 formalization
[`ChapterNsCompressibleLagrangian.lean`](../../timepiece/BookProof/Ns/ChapterNsCompressibleLagrangian.lean)
(audited in [`Work/NsCompressibleAudit.lean`](../../timepiece/Work/NsCompressibleAudit.lean),
51/51 checks strictly `[propext, Classical.choice, Quot.sound]`), and the Rust
validation suite
[`ns_compressible_lagrangian_validation.rs`](../fock_sirk/tests/ns_compressible_lagrangian_validation.rs).

## Artifacts and SHA-256 digests

| Artifact | Path | SHA-256 |
| :--- | :--- | :--- |
| Cadabra2 symbolic module | `docs/ns_compressible_lagrangian.cdb` | `2df840f7e5c137d75c71b307d812e04897d673721b92d9aca434d0894b6bd6af` |
| Rust validation suite | `fock_sirk/tests/ns_compressible_lagrangian_validation.rs` | `c0c8955adb73bf16e9a24d9f5a680ed686825d83e276131c4375a4f505c34d7a` |
| Lean 4 formalization | `../timepiece/BookProof/Ns/ChapterNsCompressibleLagrangian.lean` | (see `timepiece` repo) |
| Lean 4 axiom audit | `../timepiece/Work/NsCompressibleAudit.lean` | (51/51 clean) |

## CHECK 1–28 and Rank-2 Correspondence

| CHECK | Symbolic statement (`ns_compressible_lagrangian.cdb`) | Lean 4 counterpart (`ChapterNsCompressibleLagrangian.lean`) |
| :--- | :--- | :--- |
| 1–3 | `detPoly(row 0) - det(F) = 0`; cofactor identity `(F · cof(F)^T)_{11} = det F`, `_{21} = 0` | `NsLagrangianDet` / `BarotropicEOS` |
| 4–7 | Kinematic mass conservation `d(det F)/dt = det F div u`, `d(ρ J)/dt = 0`, `ρ = ρ₀ / J`, `dρ/dJ = -ρ/J` | `BarotropicEOS.density`, `hasDerivAt_storedEnergy` |
| 8–10 | Barotropic pressure `p = -dW/dJ = ρ² e'(ρ)`, enthalpy `dp = ρ dh`, isothermal anchor `p = c² ρ` | `BarotropicEOS.pressure`, `hasDerivAt_enthalpy`, `polytropic_pressure`, `polytropic_soundSpeed_pos`, `polytropic_hasDerivAt_negPressure` |
| 11 | Acoustic dispersion `(ω - c k)(ω + c k) = ω² - c² k²` | `nsAcousticModel c`, `nsAcoustic_ir_no_gap` (provably gapless as `k → 0`) |
| 12–14 | Momentum-space convolution for advection / density-weighted pressure `r ⋆ (q p)` and gradient products | `fourier_densityWeightedPressure_convolution`, `fourier_gradProd_convolution` (`NS-C3`) |
| 15 | Diagonal viscosity `ν |k|² u` | `CompLagNsData` shear + bulk dissipation (`compLagFlux_eq`, `compLagDiv_eq`) |
| 16 | Legendre identity `H = π · v - L` at `π = ρ₀ v` | `BarotropicEOS.hamDensity_legendre` |
| 17 | Full normal ordering preserves the scalar, `u² = :u²: + 1`; `dΓ(h) Ω_out = 0` from the right outer annihilator; `dΓ(h + cI) = dΓ(h) + c N_out`; the scalar-stripped form is labelled legacy comparison convention only | Per `AGENTS.md`, the physical record preserves all inner scalar constants; outer vacuum annihilation `dΓ(h) Ω_out = 0` follows from the right outer annihilator (`nsAcousticOuterPvm_vacuum_fixed`), not from deleting inner constants. |
| 18–19 | Fiber Hamiltonian completed square and Faris–Lavine domination `N - h - square = 0` | `CompLagNsData.compLagComparison_esa`, `compLagKoopman_esa`, `compLagKoopman_inner_flow`, `compLagKoopman_dGamma_esa`, `compLagKoopman_hbosonicFock_esa` |
| 20–22 | Non-barotropic thermodynamics: `p = ρ² (∂e/∂ρ)_s`, Gibbs law `de = (p/ρ²) dρ + T ds` with `T = (∂e/∂s)_ρ`, entropy production `ρ T ṡ = Φ` | `NonBarotropicEOS.pressure_eq`, `gibbs_form_eq`, `entropy_production_eq` |
| 23–24 | Shear + bulk viscous tensor in material coordinates: `S_ij = duij + duji - (2/3)(div u)δ_ij` is trace-free, and `Φ = μ Σ S_ij² + ζ (div u)²` is a sum of squares (coeffs ≥ 0) | `shearTensor_symm`, `shearTensor_trace_zero`, `shearTensor_sum_sq_eq_six`, `viscousDissipation_nonneg` |
| 25–28 | Weakly compressible EOS `e = κ/(2ρ₀)(J-1)²`, `ρ₀ e = V_κ(J)`, `p = κ(1-J)`, `c²(ρ₀) = κ/ρ₀`, and `c² → ∞` fixes `J = 1 - p/κ` | `hasDerivAt_weaklyCompressibleEnergy`, `hasDerivAt_weaklyCompressiblePressure`, `weaklyCompressibleEnergyRho_stored`, `hasDerivAt_weaklyCompressiblePressureRho`, `weaklyCompressible_soundSpeed_at_rho0`, `weaklyCompressible_J_of_pressure`, `compLagData_of_penalty_pot`, `volPot` |
| K (`nscmp-rank2-*`, `nscmp-kvn-*`) | Exact rational rank-2 `.T` signed Duhamel residual and bilinear orthogonality, `V` dual check, KvN `.T` sign flip `H^T = -i A + S`, `H^H - H^T = 2iA`, perturbation vertex `dΓ(V)` and `Sym²` factorization | `ChapterUnifiedSirkPerturbation.lean` signed Duhamel and `ns_kvn_conjugation_sign_flip`; Rust `ns_perturbation_sirk.rs` |

## Additional Lean 4 Results (`NS-C1`–`NS-C3`, `NS-F1`, `NS-F2`)

- `polytropic_cavitation_tendsto_atTop`: `W(J) → +∞` as `J → 0⁺` for polytropic barotrope (`γ > 1`); `cavitation_barrier_of_tendsto_atTop` generalizes the barrier to any stored energy that diverges at `J → 0⁺`, and `polytropic_cavitation_barrier` is the polytropic corollary.
- `NonBarotropicEOS` proves the non-barotropic pressure law `p = ρ² ∂_ρ e|_s`, the Gibbs one-form identity, and entropy production `ρ T ṡ = Φ` (`pressure_eq`, `hasDerivAt_rho_pressure`, `hasDerivAt_s_temperature`, `gibbs_form_eq`, `hasDerivAt_energy_rhoOnly`, `hasDerivAt_energy_sOnly`, `entropy_production_eq`, `viscous_energy_rate`).
- `shearTensor` formalizes the trace-free material shear tensor and the sum-of-squares viscous dissipation identity (`CHECK 23–24`); sectorial bounds on `CompLagNsData` remain analytic.
- `hasDerivAt_weaklyCompressibleEnergy` and `compLagData_of_penalty_pot`: identifies `NsLagrangianDetFL`'s penalty `V_κ` as the quadratic-in-`(J - 1)` special case.
- `nsAcoustic_inner_esa`, `nsAcoustic_outer_esa`, `nsAcoustic_outerStoneFlow_eq_gammaBosonic`, `nsSp_outerStoneFlow_eq_gammaBosonic`: unconditional Friedrichs conservation `Γ(e^{-it h_F}) = e^{-it (dΓ(h))_F}`.
- `nsAcousticTranslationU_comm_innerStoneFlow`, `nsAcousticOuterTranslationU_comm_outerStoneFlow`, `nsAcoustic_no_translation_invariant_nonzero_vector`, `nsAcoustic_pure_projector_not_translation_invariant`, `nsAcoustic_const_k_not_square_integrable`, `nsAcousticTranslationMix_return_amplitude_eq`, `nsAcousticOuterTranslationMix_return_amplitude_eq`.
- `nsAcousticInnerPvm_singleton_zero_eq_zero`, `nsAcousticOuterPvm_vacuum_fixed`.

## Replay commands

The SHA-256 digest lock for the NS analytic record lives in
`scripts/verify_cdb_modules.sh` (§0a-NS). The strict Cadabra loop runs all
`docs/*.cdb` modules and requires every `(0 = ok)` check to read `0`.

```bash
# Digest lock and strict Cadabra2 replay (requires cadabra2-cli for the replay)
bash scripts/verify_cdb_modules.sh --strict
cadabra2-cli docs/ns_compressible_lagrangian.cdb

# Targeted Rust validation (pure-f64 DFT/algebra checks; symbolic additions are Cadabra/SymPy checks)
cargo test -p fock_sirk --test ns_compressible_lagrangian_validation

# Lean 4 axiom audit
cd ../timepiece && lake env lean Work/NsCompressibleAudit.lean
```

## Honest Boundaries

- Unconditional ESA holds for any nonnegative polynomial material potential `pot` at finite Galerkin mode set `K` and for the continuous-momentum acoustic fiber `nsAcousticModel c`.
- The acoustic dispersion `ω = |c| |k|` is provably **gapless** as `k → 0`; no physical NS mass gap is claimed.
- The Lean `NonBarotropicEOS` slice covers the thermodynamic identities (`CHECK 20–22`), not a non-polynomial ESA near cavitation, shocks, or the full non-barotropic PDE flow. The general barrier only says bounded-energy states stay away from `J = 0⁺` when `W(J) → +∞`; it does not prove global smoothness up to the boundary.
- Non-polynomial `e(ρ)` ESA near cavitation (`J → 0⁺`), shocks, and classical Clay Navier–Stokes PDE regularity (`Contention D5`) remain **OPEN**. The finite-mode nonlinear Eulerian comparison operator `N_NS` is covered in Lean (`ChapterNsSquareComparisonEsa.lean`, `nsSquareComparison_esa`, `nsKoopman_esa`). Operator-level parcel transport through `nsParcelSectorUnitary` is covered on pure Gauss-polynomial products (`ChapterNsParcelTransport.lean`, `nsParcelSectorUnitary_sectorOp_purePow_pgLp`, audited in `Work/NsParcelTransportAudit.lean`).
