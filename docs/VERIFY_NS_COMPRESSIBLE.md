# Verification Record — Unconstrained Compressible Lagrangian Navier–Stokes

This note pairs the Cadabra2 symbolic module
[`ns_compressible_lagrangian.cdb`](ns_compressible_lagrangian.cdb) (CHECK 1–19),
the Lean 4 formalization
[`ChapterNsCompressibleLagrangian.lean`](../../timepiece/BookProof/Ns/ChapterNsCompressibleLagrangian.lean)
(audited in [`Work/NsCompressibleAudit.lean`](../../timepiece/Work/NsCompressibleAudit.lean),
32/32 checks strictly `[propext, Classical.choice, Quot.sound]`), and the Rust
validation suite
[`ns_compressible_lagrangian_validation.rs`](../fock_sirk/tests/ns_compressible_lagrangian_validation.rs).

## Artifacts and SHA-256 digests

| Artifact | Path | SHA-256 |
| :--- | :--- | :--- |
| Cadabra2 symbolic module | `docs/ns_compressible_lagrangian.cdb` | `6e8756969ede686d7e509a9a76735a6845001d99c8cf75b361afc0387c78975e` |
| Rust validation suite | `fock_sirk/tests/ns_compressible_lagrangian_validation.rs` | `5a81b7d2c92e347ff53fd3a6b5ae8b2c0396fac2b1a0dc6bc1c43ec8b26f9315` |
| Lean 4 formalization | `../timepiece/BookProof/Ns/ChapterNsCompressibleLagrangian.lean` | (see `timepiece` repo) |
| Lean 4 axiom audit | `../timepiece/Work/NsCompressibleAudit.lean` | (32/32 clean) |

## CHECK 1–19 Correspondence

| CHECK | Symbolic statement (`ns_compressible_lagrangian.cdb`) | Lean 4 counterpart (`ChapterNsCompressibleLagrangian.lean`) |
| :--- | :--- | :--- |
| 1–3 | `detPoly(row 0) - det(F) = 0`; cofactor identity `(F · cof(F)^T)_{11} = det F`, `_{21} = 0` | `NsLagrangianDet` / `BarotropicEOS` |
| 4–7 | Kinematic mass conservation `d(det F)/dt = det F div u`, `d(ρ J)/dt = 0`, `ρ = ρ₀ / J`, `dρ/dJ = -ρ/J` | `BarotropicEOS.density`, `hasDerivAt_storedEnergy` |
| 8–10 | Barotropic pressure `p = -dW/dJ = ρ² e'(ρ)`, enthalpy `dp = ρ dh`, isothermal anchor `p = c² ρ` | `BarotropicEOS.pressure`, `hasDerivAt_enthalpy`, `polytropic_pressure`, `polytropic_soundSpeed_pos`, `polytropic_hasDerivAt_negPressure` |
| 11 | Acoustic dispersion `(ω - c k)(ω + c k) = ω² - c² k²` | `nsAcousticModel c`, `nsAcoustic_ir_no_gap` (provably gapless as `k → 0`) |
| 12–14 | Momentum-space convolution for advection / density-weighted pressure `r ⋆ (q p)` and gradient products | `fourier_densityWeightedPressure_convolution`, `fourier_gradProd_convolution` (`NS-C3`) |
| 15 | Diagonal viscosity `ν |k|² u` | `CompLagNsData` shear + bulk dissipation (`compLagFlux_eq`, `compLagDiv_eq`) |
| 16 | Legendre identity `H = π · v - L` at `π = ρ₀ v` | `BarotropicEOS.hamDensity_legendre` |
| 17 | Legacy diagnostic normal ordering `u² = :u²: + 1` *(scalar-stripping comparison convention)* | **Convention note:** per `AGENTS.md`, the physical record preserves all inner scalar constants; outer vacuum annihilation `dΓ(h) Ω_out = 0` follows from the right outer annihilator (`nsAcousticOuterPvm_vacuum_fixed`), not from deleting inner constants. |
| 18–19 | Fiber Hamiltonian completed square and Faris–Lavine domination `N - h - square = 0` | `CompLagNsData.compLagComparison_esa`, `compLagKoopman_esa`, `compLagKoopman_inner_flow`, `compLagKoopman_dGamma_esa`, `compLagKoopman_hbosonicFock_esa` |

## Additional Lean 4 Results (`NS-C1`–`NS-C3`, `NS-F1`, `NS-F2`)

- `polytropic_cavitation_tendsto_atTop`: `W(J) → +∞` as `J → 0⁺` for polytropic barotrope (`γ > 1`).
- `hasDerivAt_weaklyCompressibleEnergy` and `compLagData_of_penalty_pot`: identifies `NsLagrangianDetFL`'s penalty `V_κ` as the quadratic-in-`(J - 1)` special case.
- `nsAcoustic_inner_esa`, `nsAcoustic_outer_esa`, `nsAcoustic_outerStoneFlow_eq_gammaBosonic`, `nsSp_outerStoneFlow_eq_gammaBosonic`: unconditional Friedrichs conservation `Γ(e^{-it h_F}) = e^{-it (dΓ(h))_F}`.
- `nsAcousticTranslationU_comm_innerStoneFlow`, `nsAcousticOuterTranslationU_comm_outerStoneFlow`, `nsAcoustic_no_translation_invariant_nonzero_vector`, `nsAcoustic_pure_projector_not_translation_invariant`, `nsAcoustic_const_k_not_square_integrable`, `nsAcousticTranslationMix_return_amplitude_eq`, `nsAcousticOuterTranslationMix_return_amplitude_eq`.
- `nsAcousticInnerPvm_singleton_zero_eq_zero`, `nsAcousticOuterPvm_vacuum_fixed`.

## Replay commands

```bash
# Cadabra2 strict replay (requires cadabra2-cli)
cadabra2-cli docs/ns_compressible_lagrangian.cdb

# Targeted Rust validation (pure-f64 DFT/algebra checks of CHECK 1-19)
cargo test -p fock_sirk --test ns_compressible_lagrangian_validation

# Lean 4 axiom audit
cd ../timepiece && lake env lean Work/NsCompressibleAudit.lean
```

## Honest Boundaries

- Unconditional ESA holds for any nonnegative polynomial material potential `pot` at finite Galerkin mode set `K` and for the continuous-momentum acoustic fiber `nsAcousticModel c`.
- The acoustic dispersion `ω = |c| |k|` is provably **gapless** as `k → 0`; no physical NS mass gap is claimed.
- Non-polynomial polytropic cavitation (`J → 0⁺`), shocks, non-barotropic entropy production in Lean, the Eulerian nonlinear comparison operator `N_NS`, classical Clay Navier–Stokes PDE regularity (`Contention D5`), and live Rust `ShiftInvert` dyadic JSON export fixtures remain **OPEN**.
