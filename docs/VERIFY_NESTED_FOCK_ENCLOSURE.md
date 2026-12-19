# Nested-Fock symbolic contract and pending validation

This 2026-11-08 source audit aligns the Cadabra2 modules with the operator
contract in `../timepiece/CONSOLIDATED_PLAN.md`, entry 2026-11-08f. It does
**not** report a Cadabra run, Lean compilation or renewed numerical certificate.
Historical CHECK transcripts remain evidence for their earlier source versions.

The final physical QYM/QED/QG/NS Hamiltonian is

$$H=d\Gamma(h)=\sum_{ij}h_{ij}C^\dagger(e_i)A(e_j).$$

Keep every inner interaction inside `h`, with creation left and annihilation
right at the outer level. Form products before lifting: `dΓ(B²)` generally
differs from `dΓ(B)²`. A scalar inner shift gives `c N_out`, not a harmless
outer energy constant. Vacuum annihilation alone proves zero energy; a ground
state requires `h≥0`, and a gap above the unique vacuum requires an absolute
`h≥mI`, `m>0`, on the whole inner space. Inner zero modes give further outer
ground states. An inner excitation or reflection difference is a diagnostic.

QG means R² vielbein/TEGR with the full exponential wall and interactions.
The Jordan-frame vielbein, metric scalaron, coupled base-gravity and densitized
modules have different subjects. No shared `H_final` handle or builder name
identifies all of them. The exact scalaron wall and the full vielbein coupling
must coexist in the identified record. A Taylor model is comparison-only.
Fourier convolution for spatial derivative products belongs to NS/QG only,
inside `h`, with the symbol attached to the differentiated leg.

## Source changes and runtime status

All existing `.cdb` files now have a contract specifying their inner/chart/
comparison role. Existing extraction handles and printed markers remain.
The momentum-product comments no longer claim a physical outer pair-sector
Hamiltonian from commuting field identities. Densitized checks no longer
promote formal symmetry or frame determinant scaling to a unitary/ESA theorem.
In particular, `det(tilde e)=y³det(e)` is a frame-matrix identity, not the
Jacobian of a map of independent field coordinates. That Jacobian, its inverse,
measure, onto isometry, domains and graph-core transfer remain proof obligations.

`yang_mills_hamiltonian.cdb` adds checks 3–4 for the two-mode reflection and
its full cubic/quartic magnetic expansion. They refer to the diagnostic's inner
operator, not a physical full-spectrum gap. Execution is pending.

The new `nested_fock_enclosure.cdb` has assertion-bearing checks:

| Check | Expected | Purpose |
|---|---|---|
| 1 | 0 | Right outer annihilator kills a formal vacuum ket |
| 2 | 0 | Inner scalar shift lifts to a number term |
| 3 | 0 | CCR composition retains the two-body cross term |
| 4 | 0 | Inner composition agrees on the one-particle restriction |
| 5 | 0 | At occupation two the defect is `2 h k` |
| 6 | 2 | Negative control against false multiplicativity |
| 7 | -2 | Negative inner energy defeats vacuum-ground inference |
| 8 | 0 | Exact exponential and interaction matrix entries survive linear lifting |
| 9 | 1 | Independent probe retains the interaction entry |

This is finite formal CCR/scalar-entry algebra. The last checks do not model
noncommuting inner fields or prove the complete coupled QG Hamiltonian. None
proves positivity, ESA, an infinite-mode limit or a physical spectral gap.

## QED live certificate and scope (2026-12-17)

`fock_sirk/src/qed_certificate.rs` and `fock_sirk/tests/qed_live_certificate.rs`
(3 tests) export exact free-QED quadratic data with no trusted `f64`:

* the free-photon energy interval for `p_k = (k + 1)/2`: exact dyadic values
  `ω₀ = 1/2`, `ω₁ = 1`, `ω₂ = 3/2` and endpoints `[1/2, 3/2]`. Pinned fixture:
  `docs/fixtures/qed_photon_energy_v1.json`, SHA-256
  `68bede68a4488379b5cdcf565503d090270a72f4fb63d7073a1bd0dfc046873f`;
* the abelian `g = 0` two-mode Weyl-gauge cell
  `H = ½p₀² + ½p₁² + ½(A₀ − A₁)²` on `n₀ + n₁ ≤ 2` (`rows = cols = 6`, `m = 3`),
  with exact outward-rounded seam bounds. Pinned fixture:
  `docs/fixtures/qed_live_cert_g0n2.json`, SHA-256
  `7209c3c3e72fff77a4970076cba91900f1aaac4b548aa9396aaba8ed901f25cc`.

The Lean reader in `../timepiece/BookProof/Qed/ChapterQedLiveCert.lean`
parses the exact decimals, checks the interval predicates, and links the
recorded energies to `diagOnePart_quadForm_basis`.  `docs/qed_abelian_maxwell.cdb`
adds the abelian-limit, Maxwell-square, massless no-gap mutation control and
ghost-vacuum decoupling checks for strict replay.  The records are finite
quadratic/energy data, not a physical photon mass gap or an interacting
charged-matter QED construction.

## QED analytic replay and digest lock (2026-12-18, `DA1`–`DA5`)

The QED analytic plan (`docs/QED_ANALYTIC_PLAN.md`) added exact SymPy/Cadabra2
checks to `docs/qed_abelian_maxwell.cdb` and exported
`docs/fixtures/qed_rank2_amplitude_bound.json`.  All checks are about the
declared finite/packet cells and continuous-momentum fibre; they do not claim
a continuum QED construction, renormalized theory, or an interacting photon
mass gap.

- `docs/qed_abelian_maxwell.cdb`: `45` zero-intent checks reach `0` under
  strict `cadabra2-cli 2.5.15 private` replay.
- `docs/fixtures/qed_rank2_amplitude_bound.json` (`qed-rank2-amplitude-bound/v1`):
  fibre return interval `[3906213/3906250, 9999969741/10000000000]` and
  displaced static-charge interval `[39999/40000, 9999750009/10000000000]` at
  `t = 1/100`; the static-charge coherent shift is `-e^2/omega`.

| File | SHA-256 |
|---|---|
| `docs/qed_abelian_maxwell.cdb` | `4a29b76f34328ff321e1353e4296b515cf8ed9a0b3bc5894ceecff9964c192f1` |
| `docs/fixtures/qed_photon_energy_v1.json` | `68bede68a4488379b5cdcf565503d090270a72f4fb63d7073a1bd0dfc046873f` |
| `docs/fixtures/qed_live_cert_g0n2.json` | `7209c3c3e72fff77a4970076cba91900f1aaac4b548aa9396aaba8ed901f25cc` |
| `docs/fixtures/qed_rank2_amplitude_bound.json` | `fd285f167669453c96f72b89cc9fa88d6ba2965abd4563f8ae659f966a40b796` |

`scripts/verify_cdb_modules.sh` checks these four digests in step `0a-QED`; an
intentional change to the `.cdb` module or its JSON fixtures updates both
places.

## Next engine-equipped checks

From the `unfer` root, run (do not treat a missing engine as a pass):

```bash
cadabra2-cli -q -n docs/nested_fock_enclosure.cdb
cadabra2-cli -q -n docs/yang_mills_hamiltonian.cdb
cadabra2-cli -q -n docs/momentum_space_products.cdb
cadabra2-cli -q -n docs/ns_qg_fourier_elimination.cdb
cadabra2-cli -q -n docs/qg_starobinsky_vielbein_hamiltonian.cdb
```

Replay the remaining modules' CHECK rows and pinned sizes, then the appropriate
symbolic Rust extraction suites. Pin the transcript and engine version only
after a successful run. Read [the Cadabra gotchas](CADABRA2_GOTCHAS.md): preserve
`@()` names, `.copy()` semantics, integral wrappers and standalone comments on
assignment lines. A printed zero is not an operator-domain proof.

No Hamiltonian builder or numerical fixture is changed in this wave. If later
work changes an actual operator/solver/certificate, execute the full SIRK,
Aeneas, Lean-export and nanoda regeneration workflow before publishing status.
Vendored `timepiece/unfer_contracts` copies remain reference material and should
be synchronized deliberately after the engine validation, never executed by
the Lean specialist as an undocumented prerequisite.
