//! The QED Hamiltonian vs. the full QYM, abelian reduction, and more QED tests.
//!
//! Quantum Electrodynamics is the abelian (U(1)) specialization of Quantum
//! Yang–Mills: one color, vanishing structure constants `f_{abc}`.  The full
//! Weyl-gauge QYM Hamiltonian (`yang_mills_hamiltonian_with_colors`) is
//!
//!   H = −½ Σᵢₐ πᵢₐ² − ½ Σᵢₐ Bᵢₐ² ,   Bᵢₐ = ε_{ijk}(∂_j A_k^a + ½g f_{abc} A_j^b A_k^c) ,
//!
//! and the U(1) case (`n_colors = 1`, `g = 0`) kills every non-abelian term,
//! leaving the free-Maxwell operator
//!
//!   H = −½ Σᵢ πᵢ² − ½ Σᵢ Bᵢ² ,   Bᵢ = ε_{ijk} ∂_j A_k = (∇×A)ᵢ .
//!
//! On a transverse photon mode of frequency `ω`, the sector `½π² + ½ω²A²` is
//! the harmonic oscillator; its second quantization with `[a,a†] = 1` is
//! `ω(a†a + ½)`, whose normal-ordered form (vacuum energy stripped) is exactly
//! what the QED tests evolve with (`qed_free_photon`).  The tests here make
//! that reduction precise:
//!
//!   1. `qed_free_photon_is_normal_ordered_abelian_qym_free_sector` — the
//!      free-photon Hamiltonian used in the QED tests is the normal-ordered
//!      quantization of the abelian QYM free sector: exact operator identities
//!      `2·qed_free_photon(1) + I = ½π²+½A²` (unit frequency, zero-point
//!      stripped) and the general-`ω` identity
//!      `½π²+½ω²A² = ((1+ω²)/ω)·qed_free_photon(ω) + ½(1+ω²)I + ½(ω²−1)(a²+a†²)`,
//!      plus the photon ladder `{0, ω, 2ω}`.
//!   2. `abelian_specialization_of_full_qym_is_free_maxwell` — the *same*
//!      QYM builder with `n_colors = 1`, `g = 0` produces only quadratic terms
//!      (no A³/A⁴) and equals an independently built Maxwell Hamiltonian
//!      `−½Σπ² − ½Σ(∇×A)²` exactly, on the truncated Fock space.
//!   3. `qed_free_photon_coherent_phase_rotation` — free-photon dynamics:
//!      each Fock component rotates by `e^{−iωnt}`; the overlap
//!      `|⟨ψ₀|ψ(t)⟩|² = |1 + e^{−iωt} + e^{−2iωt}|²/9` is checked at the
//!      half-period, the anti-period and the revival.
//!   4. `qed_static_charge_displaced_oscillator_exact_ground` — the QED
//!      matter coupling (the abelian analogue of the QYM interaction) is the
//!      linear `A·J` term `g(B†+B)`; the model is an exactly solvable
//!      displaced oscillator with ground-state energy `−g²/ω`, reproduced by
//!      SIRK to high precision.

use fock_sirk::auto::shifts_for_range;
use fock_sirk::device::best_device;
use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use fock_sirk::sm_defect::amplitude_interval_terms;
use fock_sirk::{SirkOpts, solve_forward_sirk_with_opts};
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{ActionLimits, InnerExpr, JointOuterBasis, NestedVector};
use nested_fock_algebra::qed_momentum::{
    QedMomCont, longitudinal_projector, magnetic_potential, transverse_projector,
};
use nested_fock_algebra::{
    Hamiltonian, InnerBosonicState, Operator, QuantumState, qcd_ym_hamiltonian, qed_free_photon,
    qed_static_charge_interaction, yang_mills_hamiltonian, yang_mills_hamiltonian_with_colors,
};
use num_complex::Complex64;
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

// ─────────────────────────────────────────────
// Local mirrors of the QYM builder helpers (nested_fock_algebra/src/models.rs).
// These are reimplemented here so that the reduction check is an independent
// verification, not a re-call of the same code.
// ─────────────────────────────────────────────

/// A hermitian field `φ_mode = a†_mode + a_mode` as (coeff, op) pairs.
fn field_ops(mode: u32) -> Vec<(Complex64, Operator)> {
    vec![
        (Complex64::new(1.0, 0.0), Operator::InnerBosonCreate(mode)),
        (
            Complex64::new(1.0, 0.0),
            Operator::InnerBosonAnnihilate(mode),
        ),
    ]
}

/// The conjugate momentum `π_mode = i(a†_mode − a_mode)` as (coeff, op) pairs.
fn momentum_ops(mode: u32) -> Vec<(Complex64, Operator)> {
    vec![
        (Complex64::new(0.0, 1.0), Operator::InnerBosonCreate(mode)),
        (
            Complex64::new(0.0, -1.0),
            Operator::InnerBosonAnnihilate(mode),
        ),
    ]
}

/// The Levi-Civita symbol `ε_{ijk}` (0 unless a permutation of (0,1,2), then
/// the permutation parity).
fn epsilon3(i: usize, j: usize, k: usize) -> f64 {
    let v = [i as i64, j as i64, k as i64];
    let mut s = v;
    s.sort_unstable();
    if s != [0, 1, 2] {
        return 0.0;
    }
    let mut inversions = 0i64;
    for a in 0..3 {
        for b in (a + 1)..3 {
            if v[a] > v[b] {
                inversions += 1;
            }
        }
    }
    if inversions % 2 == 0 { 1.0 } else { -1.0 }
}

/// Add `coeff · A · A` terms for an operator list `A = Σ (c, op)` pairs.
fn add_quadratic(
    terms: &mut Vec<(Complex64, Vec<Operator>)>,
    coeff: f64,
    ops: &[(Complex64, Operator)],
) {
    for (ca, oa) in ops {
        for (cb, ob) in ops {
            let c = Complex64::new(coeff, 0.0) * ca * cb;
            if c.norm_sqr() > 1e-30 {
                terms.push((c, vec![oa.clone(), ob.clone()]));
            }
        }
    }
}

/// Independent build of the abelian (U(1), `g = 0`, `n_colors = 1`)
/// specialization of the QYM Hamiltonian:
///
///   `H = −½ Σᵢ πᵢ² − ½ Σᵢ Bᵢ²`,  `Bᵢ = Σ_{jk} ε_{ijk} ∂_j A_k`,
///
/// with the A-modes `0..3` and the derivative modes `3..12` (`∂_j A_k` ↦ mode
/// `3 + (i*3+j)`, where `k` is the third index of the `ε_{ijk}` triple) — the
/// same indexing the full QYM builder uses with `n_colors = 1`.
fn abelian_maxwell_direct() -> Hamiltonian {
    let n_colors = 1usize;
    let mut terms: Vec<(Complex64, Vec<Operator>)> = Vec::new();
    // Kinetic: −½ πᵢ² on the three A modes.
    for i in 0..3 {
        add_quadratic(&mut terms, -0.5, &momentum_ops(i as u32));
    }
    // Magnetic: −½ Bᵢ², Bᵢ the curl of the derivative modes.
    for i in 0..3 {
        let mut b_i: Vec<(Complex64, Operator)> = Vec::new();
        for j in 0..3 {
            for k in 0..3 {
                let eps = epsilon3(i, j, k);
                if eps == 0.0 {
                    continue;
                }
                let da_mode = (3 * n_colors + (i * 3 + j) * n_colors) as u32;
                for (c, op) in field_ops(da_mode) {
                    b_i.push((c * eps, op));
                }
            }
        }
        add_quadratic(&mut terms, -0.5, &b_i);
    }
    Hamiltonian { terms }
}

// ─────────────────────────────────────────────
// Fock-space state and matrix helpers
// ─────────────────────────────────────────────

/// The physical vacuum for **inner** operators: one empty inner universe.
fn inner_vacuum() -> QuantumState {
    QuantumState::vacuum().apply(&Operator::OuterBosonCreate(InnerBosonicState::vacuum()))
}

/// A Fock state with the given (mode, occupation) pairs (bosonic inner modes),
/// normalized: the framework's ladder algebra builds `|n⟩` with amplitude
/// `√(n!)` for `n > 1`, so multi-creation states are rescaled to unit norm
/// (the basis used for exact matrix checks must be orthonormal).
fn fock_state(occ: &[(u32, u32)]) -> QuantumState {
    let mut s = inner_vacuum();
    for &(m, n) in occ {
        for _ in 0..n {
            s = s.apply(&Operator::InnerBosonCreate(m));
        }
    }
    let norm = s.norm();
    if (norm - 1.0).abs() > 1e-12 {
        s.scale_and_add(&s.clone(), Complex64::new(1.0 / norm - 1.0, 0.0));
    }
    s
}

/// All Fock states with total occupation ≤ 2 over `n_modes` bosonic modes.
fn truncated_basis(n_modes: u32) -> Vec<QuantumState> {
    let mut basis = vec![fock_state(&[])];
    for m in 0..n_modes {
        basis.push(fock_state(&[(m, 1)]));
    }
    for m1 in 0..n_modes {
        for m2 in m1..n_modes {
            basis.push(fock_state(&[(m1, 1), (m2, 1)]));
        }
    }
    basis
}

/// The exact matrix of `h` on the (orthonormal) basis:
/// `M[i,j] = ⟨basis_i | h | basis_j⟩`.
fn matrix_of(h: &Hamiltonian, basis: &[QuantumState]) -> DMatrix<Complex64> {
    let n = basis.len();
    let mut m = DMatrix::<Complex64>::zeros(n, n);
    for (j, s) in basis.iter().enumerate() {
        let hs = h.apply(s);
        for (i, t) in basis.iter().enumerate() {
            m[(i, j)] = QuantumState::inner_product(t, &hs);
        }
    }
    m
}

fn shifts(m: usize) -> Vec<Complex64> {
    shifts_for_range((0, m))
}

fn sirk_ground(h: &Hamiltonian, v0: &QuantumState, m: usize) -> f64 {
    let opts = SirkOpts {
        prune_eps: 1e-14,
        max_components: Some(200_000),
        brst_tol: 1e-10,
        adaptive: false,
        // Unit-norm frame (exact basis reparametrization, see
        // ritz_edge_study p2/p2b): the raw frame's Gram wall caps usable m
        // once the Krylov vectors span a wide spectral window (m = 10 here).
        unit_norm_steps: true,
    };
    let res = solve_forward_sirk_with_opts(h, v0, &shifts(m), &best_device(), None, &opts)
        .expect("SIRK solve must complete");
    res.ground_state_energy().expect("ground-state Ritz value")
}

// ─────────────────────────────────────────────
// 1. qed_free_photon = normal-ordered abelian QYM free sector
// ─────────────────────────────────────────────

#[test]
fn qed_free_photon_is_normal_ordered_abelian_qym_free_sector() {
    // The Weyl-gauge QYM is ½Σπ² + ½ΣB².  In the abelian (U(1)) case, on a
    // transverse photon mode of frequency ω, B² = ω²A², so the free sector per
    // mode is the oscillator H_ω = ½π² + ½ω²A².  With the framework's inner
    // ladder operators (π = i(a†−a), A = a†+a) this expands exactly to
    //
    //   H_ω = ½(ω²−1)(a†²+a²) + (1+ω²)(a†a + ½I) ,           (*)
    //
    // while the QED test Hamiltonian is the *normal-ordered* photon energy
    // `qed_free_photon(ω) = ω·a†a` (vacuum energy stripped — the framework
    // vacuum rule ⟨0|H|0⟩ = 0).  We verify both the ladder spectrum and the
    // exact operator identity linking the two.
    for &omega in &[0.5, 1.0, 2.0, 3.7] {
        // H_ω = ½π² + ½ω²A² via the same ladder machinery the QYM builder uses.
        let mut terms = Vec::new();
        add_quadratic(&mut terms, 0.5, &momentum_ops(0));
        add_quadratic(&mut terms, 0.5 * omega * omega, &field_ops(0));
        let h_osc = Hamiltonian { terms };

        // The squeezing part S_ω = ½(ω²−1)(a†²+a²) of (*).
        let mut sq = Vec::new();
        let c_sq = Complex64::new(0.5 * (omega * omega - 1.0), 0.0);
        sq.push((
            c_sq,
            vec![Operator::InnerBosonCreate(0), Operator::InnerBosonCreate(0)],
        ));
        sq.push((
            c_sq,
            vec![
                Operator::InnerBosonAnnihilate(0),
                Operator::InnerBosonAnnihilate(0),
            ],
        ));
        let h_sq = Hamiltonian { terms: sq };

        let basis = vec![
            fock_state(&[]),
            fock_state(&[(0, 1)]),
            fock_state(&[(0, 2)]),
        ];
        let m_osc = matrix_of(&h_osc, &basis);
        let m_n = matrix_of(&qed_free_photon(&[omega]), &basis);
        let m_sq = matrix_of(&h_sq, &basis);
        let m_id = DMatrix::<Complex64>::identity(3, 3);

        // (a) The normal-ordered photon ladder {0, ω, 2ω} — what the QED tests
        //     actually evolve with (vacuum energy exactly 0). (`nalgebra`'s
        //     `symmetric_eigen` does NOT sort its eigenpairs, so the computed
        //     values are sorted explicitly before comparing to the ladder.)
        let mut vals_n: Vec<f64> = m_n
            .clone()
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .cloned()
            .collect();
        vals_n.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let expected_n = [0.0, omega, 2.0 * omega];
        for (v, e) in vals_n.iter().zip(expected_n.iter()) {
            assert!(
                (v - e).abs() < 1e-9,
                "ω={omega}: normal-ordered eigenvalue {v} must be {e}"
            );
        }

        // (b) The general-ω operator identity (*), as an exact matrix equality:
        //     H_ω = ((1+ω²)/ω)·qed_free_photon(ω) + ½(1+ω²)·I + ½(ω²−1)(a†²+a²).
        let rhs = m_n.clone() * Complex64::new((1.0 + omega * omega) / omega, 0.0)
            + m_id.clone() * Complex64::new(0.5 * (1.0 + omega * omega), 0.0)
            + m_sq;
        let diff = (m_osc.clone() - rhs).norm();
        assert!(
            diff < 1e-9,
            "ω={omega}: H_ω must satisfy the operator identity (*), ‖Δ‖={diff}"
        );

        // (c) Unit frequency: the squeezing vanishes, and (*) reduces to the
        //     clean normal-ordering statement ½π² + ½A² = 2·qed_free_photon(1)
        //     + I — the QED Hamiltonian is the abelian QYM free sector with the
        //     constant term stripped.  (The constant is the full `I`, not `½I`:
        //     the framework's inner `π = i(a†−a)`, `A = a†+a` are the
        //     unit-mass conventions, so ½π²+½A² = a†a + aa† = 2N + I.)
        if (omega - 1.0).abs() < 1e-12 {
            let rhs1 = m_n.clone() * Complex64::new(2.0, 0.0) + m_id.clone();
            let diff1 = (m_osc.clone() - rhs1).norm();
            assert!(
                diff1 < 1e-9,
                "ω=1: ½π²+½A² must be 2·qed_free_photon(1)+I, ‖Δ‖={diff1}"
            );
            let zero_point = m_id.clone();
            let diff2 =
                ((m_osc.clone() - zero_point) - m_n.clone() * Complex64::new(2.0, 0.0)).norm();
            assert!(
                diff2 < 1e-9,
                "ω=1: qed_free_photon(1) must be (½π²+½A²−I)/2, ‖Δ‖={diff2}"
            );
        }
    }
}

// ─────────────────────────────────────────────
// 2. The abelian specialization of the full QYM builder is free Maxwell
// ─────────────────────────────────────────────

#[test]
fn abelian_specialization_of_full_qym_is_free_maxwell() {
    // The U(1) specialization built by the *same* QYM machinery: one color and
    // no coupling.  The structure constants vanish (`f_{000} = 0`), so every
    // term must be quadratic (the non-abelian A³/A⁴ pieces of B² drop out
    // identically).
    let u1 = yang_mills_hamiltonian_with_colors(0.0, 1);
    assert!(!u1.terms.is_empty(), "U(1) QYM must be non-empty");
    for (c, ops) in &u1.terms {
        assert!(
            ops.len() == 2,
            "U(1) QYM must be purely quadratic, got a {}-operator term (coeff {c})",
            ops.len()
        );
    }
    // Kinetic: 3 A-modes × 4 products = 12; magnetic: each Bᵢ = (∇×A)ᵢ is a
    // 2-term curl, so Bᵢ² = 4² = 16 products; 3 components × 16 = 48.  Total 60.
    assert_eq!(
        u1.terms.len(),
        60,
        "U(1) QYM must have 60 quadratic terms (12 kinetic + 48 magnetic), got {}",
        u1.terms.len()
    );

    // The same property holds for the full 8-color model at g = 0 (the coupling
    // is what activates the f-terms; at g = 0 the model is just 8 decoupled
    // copies of the U(1) one: 8 × 60 = 480 quadratic terms).
    let g0_8 = yang_mills_hamiltonian(0.0);
    for (c, ops) in &g0_8.terms {
        assert!(
            ops.len() == 2,
            "QYM(g=0, 8 colors) must be purely quadratic, got a {}-operator term (coeff {c})",
            ops.len()
        );
    }
    assert_eq!(
        g0_8.terms.len(),
        480,
        "QYM(g=0, 8 colors) must be 8 × 60 = 480 quadratic terms, got {}",
        g0_8.terms.len()
    );

    // (c) The U(1) specialization equals, exactly, an independently built
    //     Maxwell Hamiltonian −½Σπ² − ½Σ(∇×A)² on the same 12-mode set.
    let direct = abelian_maxwell_direct();
    assert_eq!(
        u1.terms.len(),
        direct.terms.len(),
        "direct Maxwell build must have the same term count"
    );
    let basis = truncated_basis(12);
    let m_u1 = matrix_of(&u1, &basis);
    let m_dir = matrix_of(&direct, &basis);
    let diff = (m_u1.clone() - m_dir).norm();
    assert!(
        diff < 1e-9,
        "abelian QYM specialization must equal the direct Maxwell build on the truncated \
         Fock space, ‖Δ‖={diff}"
    );

    // Hermiticity of the abelian QYM Hamiltonian.
    let hdiff = (m_u1.clone() - m_u1.adjoint()).norm();
    assert!(
        hdiff < 1e-9,
        "abelian QYM Hamiltonian matrix must be Hermitian, ‖H−H†‖={hdiff}"
    );

    // The vacuum expectation of the *raw* quadratic Maxwell is the sum of the
    // (unrenormalized) oscillator zero-points: each of the 3 kinetic modes
    // contributes −½ and each of the 3 curl components −1, giving exactly
    // −4.5.  (The normal-ordered photon Hamiltonian of test 1 is the one with
    // ⟨0|H|0⟩ = 0.)
    let vac = fock_state(&[]);
    let hv = u1.apply(&vac);
    let ev = QuantumState::inner_product(&vac, &hv);
    assert!(
        (ev.re + 4.5).abs() < 1e-9 && ev.im.abs() < 1e-9,
        "U(1) QYM vacuum expectation must be the zero-point sum −4.5, got {ev}"
    );
}

// ─────────────────────────────────────────────
// 3. More QED tests: free-photon coherent phase rotation
// ─────────────────────────────────────────────

#[test]
fn qed_free_photon_coherent_phase_rotation() {
    // Free-photon evolution is exactly the phase rotation |n⟩ ↦ e^{−iωnt}|n⟩.
    // For the normalized superposition ψ₀ = (|0⟩ + |1⟩ + |2⟩)/√3,
    //   |⟨ψ₀|ψ(t)⟩|² = |1 + e^{−iωt} + e^{−2iωt}|² / 9,
    // which is 1/9 at t = π/ω (the odd component flips) and 1 at t = 2π/ω
    // (full revival).
    let omega = 1.0;
    let h = qed_free_photon(&[omega]);

    let mut v0 = fock_state(&[]);
    v0.scale_and_add(&fock_state(&[(0, 1)]), Complex64::new(1.0, 0.0));
    v0.scale_and_add(&fock_state(&[(0, 2)]), Complex64::new(1.0, 0.0));
    let norm = v0.norm();
    assert!((norm - 3.0f64.sqrt()).abs() < 1e-12, "seed norm must be √3");
    v0.scale_and_add(&v0.clone(), Complex64::new(1.0 / norm - 1.0, 0.0));
    assert!((v0.norm() - 1.0).abs() < 1e-12, "seed must be normalized");

    let opts = SirkOpts {
        prune_eps: 1e-14,
        max_components: Some(200_000),
        brst_tol: 1e-10,
        adaptive: false,
        unit_norm_steps: false,
    };
    let res = solve_forward_sirk_with_opts(&h, &v0, &shifts(8), &best_device(), None, &opts)
        .expect("SIRK solve must complete");

    // The whitened Krylov basis is orthonormal, so the overlap of the evolved
    // state with the initial state is ⟨b(0) | b(t)⟩ in whitened coordinates.
    let b0 = res.time_evolve(0.0);
    let ov0 = b0.conjugate().dot(&b0).norm_sqr();
    assert!(
        (ov0 - 1.0).abs() < 1e-8,
        "overlap at t=0 must be 1, got {ov0}"
    );

    // At ωt = π/2 the phases are 1, −i, −1 so the overlap is (1 − i − 1)/3 = −i/3
    // (|·|² = 1/9); at ωt = π they are 1, −1, +1 (overlap (1 − 1 + 1)/3 = 1/3,
    // |·|² = 1/9); at ωt = 2π all three realign (|·|² = 1, full revival).
    for &(t, expected_sq) in &[
        (std::f64::consts::PI / (2.0 * omega), 1.0 / 9.0),
        (std::f64::consts::PI / omega, 1.0 / 9.0),
        (2.0 * std::f64::consts::PI / omega, 1.0),
    ] {
        let bt = res.time_evolve(t);
        let ov = b0.conjugate().dot(&bt);
        let sq = ov.norm_sqr();
        assert!(
            (sq - expected_sq).abs() < 1e-6,
            "t = {t}: |⟨ψ₀|ψ(t)⟩|² must be {expected_sq}, got {sq}"
        );
    }

    // Explicitly: at t = π/ω the three components |0⟩,|1⟩,|2⟩ pick up phases
    // 1, −1, +1 so ⟨ψ₀|ψ(π/ω)⟩ = (1 − 1 + 1)/3 = 1/3 → |·|² = 1/9.
    let bpi = res.time_evolve(std::f64::consts::PI / omega);
    let ov_pi = b0.conjugate().dot(&bpi);
    assert!(
        (ov_pi.re - 1.0 / 3.0).abs() < 1e-6 && ov_pi.im.abs() < 1e-6,
        "⟨ψ₀|ψ(π/ω)⟩ must be 1/3 (real), got {ov_pi}"
    );
}

// ─────────────────────────────────────────────
// 4. More QED tests: the A·J coupling is an exactly solvable displaced
//    oscillator — the abelian analogue of the QYM interaction
// ─────────────────────────────────────────────

#[test]
fn qed_static_charge_displaced_oscillator_exact_ground() {
    // In QED the interaction with a static charge is the linear coupling
    // A·J ∝ g(B† + B) — the abelian analogue of the QYM cubic interaction,
    // which vanishes for U(1) (no A³ self-coupling).  The single-mode model
    //   H = ω N + g(B† + B)
    // is a displaced oscillator with the exact ground-state energy −g²/ω.
    // Verify SIRK reproduces it to high precision across couplings.
    let two_pi_sq = 2.0 * std::f64::consts::PI * std::f64::consts::PI;

    // (a) The interaction terms are linear in the photon field (1-operator),
    //     and the free part is the 2-operator number term — the abelian
    //     structure of the QED Hamiltonian.
    let h2 = qed_static_charge_interaction(&[(1.0, 0.01)], 1.0, 0.3);
    let n_linear = h2.terms.iter().filter(|(_, ops)| ops.len() == 1).count();
    let n_free = h2.terms.iter().filter(|(_, ops)| ops.len() == 2).count();
    assert_eq!(
        n_linear, 2,
        "A·J coupling must give 2 linear terms (B† and B)"
    );
    assert_eq!(n_free, 1, "the free photon must be the single number term");

    for &(k, dk, r, e) in &[
        (1.0, 0.01, 1.0, 0.3),
        (0.5, 0.05, 2.0, 0.9),
        (1.5, 0.1, 3.0, 1.2),
    ] {
        let h = qed_static_charge_interaction(&[(k, dk)], r, e);
        let kr = k * r;
        let g = (e * e * dk * k * (1.0 + kr.sin() / kr) / two_pi_sq).sqrt();
        let exact = -g * g / k;
        let e_gs = sirk_ground(&h, &QuantumState::vacuum(), 10);
        let err = (e_gs - exact).abs();
        assert!(
            err < 1e-9,
            "(k={k}, e={e}): displaced-oscillator ground energy must be −g²/ω = {exact:.12e}, \
             SIRK gave {e_gs:.12e} (err {err:.2e})"
        );
    }
}

// ─────────────────────────────────────────────
// 5. The abelian two-mode gauge-fixed sector: B² pair coupling & squeezing
// ─────────────────────────────────────────────

/// All 4-mode Fock states with total occupation ≤ `n_max` (one universe).
fn truncated4(n_max: u32) -> Vec<QuantumState> {
    let mut basis = Vec::new();
    for n0 in 0..=n_max {
        for n1 in 0..=n_max - n0 {
            for n2 in 0..=n_max - n0 - n1 {
                for n3 in 0..=n_max - n0 - n1 - n2 {
                    let mut occ = Vec::new();
                    if n0 > 0 {
                        occ.push((0, n0));
                    }
                    if n1 > 0 {
                        occ.push((1, n1));
                    }
                    if n2 > 0 {
                        occ.push((2, n2));
                    }
                    if n3 > 0 {
                        occ.push((3, n3));
                    }
                    basis.push(fock_state(&occ));
                }
            }
        }
    }
    basis
}

#[test]
fn qym_abelian_two_mode_two_photon_sector_exact_quadratic_form() {
    // The two-mode abelian gauge-fixed Hamiltonian `qcd_ym_hamiltonian(0)`
    // (from `docs/yang_mills_hamiltonian.cdb`: H_final = ½π² + ½B² with
    // B = A₀ − A₁ at g = 0) is a quadratic boson form over the four ladder
    // modes — fields A₀, A₁ (modes 0, 1) and the Weyl-gauge momenta
    // π₂, π₃ (modes 2, 3):
    //
    //   H = :½(A₀−A₁)²: + :½π₂²: + :½π₃²:
    //     = [N₀+N₁ + ½(a†₀²+a₀²+a†₁²+a₁²) − (a†₀a†₁+a†₀a₁+a†₁a₀+a₀a₁)]
    //       + [N₂ − ½(a†₂²+a₂²)] + [N₃ − ½(a†₃²+a₃²)] .
    //
    // The B² cross-term −:A₀A₁: carries the pair operators a†₀a†₁, a₀a₁
    // (photon-pair creation/annihilation — the vacuum squeezing of the
    // gauge-fixed field strength) alongside the number-conserving hopping.

    // (a) The exact quadratic form, built independently term by term.
    let mut terms: Vec<(Complex64, Vec<Operator>)> = Vec::new();
    let c = |m: u32| Operator::InnerBosonCreate(m);
    let a = |m: u32| Operator::InnerBosonAnnihilate(m);
    // N₀ + N₁.
    terms.push((Complex64::new(1.0, 0.0), vec![c(0), a(0)]));
    terms.push((Complex64::new(1.0, 0.0), vec![c(1), a(1)]));
    // ½(a†² + a²) per field mode.
    for m in [0u32, 1] {
        terms.push((Complex64::new(0.5, 0.0), vec![c(m), c(m)]));
        terms.push((Complex64::new(0.5, 0.0), vec![a(m), a(m)]));
    }
    // −:A₀A₁: = −(a†₀a†₁ + a†₀a₁ + a†₁a₀ + a₀a₁).
    terms.push((Complex64::new(-1.0, 0.0), vec![c(0), c(1)]));
    terms.push((Complex64::new(-1.0, 0.0), vec![a(0), a(1)]));
    terms.push((Complex64::new(-1.0, 0.0), vec![c(0), a(1)]));
    terms.push((Complex64::new(-1.0, 0.0), vec![c(1), a(0)]));
    // Momentum modes: N₂ − ½(a†₂²+a₂²), N₃ − ½(a†₃²+a₃²).
    for m in [2u32, 3] {
        terms.push((Complex64::new(1.0, 0.0), vec![c(m), a(m)]));
        terms.push((Complex64::new(-0.5, 0.0), vec![c(m), c(m)]));
        terms.push((Complex64::new(-0.5, 0.0), vec![a(m), a(m)]));
    }
    let h_quad = Hamiltonian { terms };

    let basis = truncated4(3); // all 4-mode states with ≤ 3 quanta
    let m_cdb = matrix_of(&qcd_ym_hamiltonian(0.0), &basis);
    let m_quad = matrix_of(&h_quad, &basis);
    let diff = (m_cdb.clone() - m_quad).norm();
    assert!(
        diff < 1e-9,
        "qcd_ym_hamiltonian(0) must equal the exact quadratic form, ‖Δ‖ = {diff}"
    );

    // (b) The vacuum pair coupling: ⟨(0,0)|H|(1,1)⟩ = −1 exactly — the B²
    //     field-strength term creates/annihilates photon pairs.
    let vac = fock_state(&[]);
    let two_ph = fock_state(&[(0, 1), (1, 1)]);
    let pair = QuantumState::inner_product(&vac, &qcd_ym_hamiltonian(0.0).apply(&two_ph));
    assert!(
        (pair.re + 1.0).abs() < 1e-9 && pair.im.abs() < 1e-9,
        "⟨vac|H|1,1⟩ must be −1 (pair creation/annihilation from ½B²), got {pair}"
    );

    // (c) The squeezing is real: the exact Hamiltonian matrix on a 4-quanta
    //     truncation has a NEGATIVE ground (the pair coupling lowers the
    //     two-photon sector below the free levels). The analytic continuum
    //     floor is −2: H = (X₀−X₁)² − 1 (field sector) + P₂² − ½ + P₃² − ½
    //     (momentum sector), each term ≥ its edge, so the ground never falls
    //     below −2.
    let mut exact_vals: Vec<f64> = matrix_of(&qcd_ym_hamiltonian(0.0), &truncated4(4))
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .cloned()
        .collect();
    exact_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let exact_ground = exact_vals[0];
    assert!(
        exact_ground < -0.5 && exact_ground > -2.01,
        "two-photon sector must dip below zero (squeezing) yet stay above the \
         continuum floor −2: E₀ = {exact_ground}"
    );

    // (d) SIRK resolves the coupled sector: the lowest Ritz value from |1,1⟩
    //     (unit-norm frame — the raw frame's Gram wall caps usable m) is
    //     negative, converges monotonically DOWN toward the continuum floor
    //     as m grows, never falls below −2, and already dips below the
    //     4-quanta truncation ground (its Krylov reaches beyond 4 quanta).
    let opts = SirkOpts {
        prune_eps: 1e-10,
        max_components: Some(200_000),
        brst_tol: 1e-10,
        adaptive: false,
        unit_norm_steps: true,
    };
    let mut prev = f64::NAN;
    let mut lows = Vec::new();
    for &m in &[10usize, 12] {
        let res = solve_forward_sirk_with_opts(
            &qcd_ym_hamiltonian(0.0),
            &two_ph,
            &shifts(m),
            &best_device(),
            None,
            &opts,
        )
        .expect("SIRK solve must complete");
        let low = res.ritz_values()[0];
        assert!(
            low < -0.5,
            "m={m}: lowest Ritz from |1,1⟩ = {low}, must be negative (squeezing)"
        );
        assert!(
            low > -2.01,
            "m={m}: lowest Ritz {low} must stay above the continuum floor −2"
        );
        if !prev.is_nan() {
            assert!(
                low < prev + 1e-6,
                "m={m}: lowest Ritz must converge down as m grows (prev {prev})"
            );
        }
        prev = low;
        lows.push(low);
        eprintln!("qym_abelian_two_photon: m={m}, lowest Ritz = {low:.8}");
    }
    assert!(
        lows[1] <= exact_ground + 1e-6,
        "SIRK (m=12) must resolve at least as low as the 4-quanta truncation: \
         {} vs {}",
        lows[1],
        exact_ground
    );

    // (e) The coincidence dynamics conserve norm and energy. A single solve
    //     + `time_evolve`/`reconstruct` stays inside the m=12 Krylov space
    //     (the restarted flow from the 4-mode |1,1⟩ start explodes the
    //     component count — the pair terms reach high occupations across all
    //     four modes — so the unitary check is done within one window).
    let h = qcd_ym_hamiltonian(0.0);
    let e0 = QuantumState::inner_product(&two_ph, &h.apply(&two_ph)).re;
    let res = solve_forward_sirk_with_opts(&h, &two_ph, &shifts(12), &best_device(), None, &opts)
        .expect("SIRK solve must complete");
    for &t in &[0.5_f64, 2.0] {
        let psi_t = res.reconstruct(&res.time_evolve(t));
        let norm = QuantumState::inner_product(&psi_t, &psi_t).re;
        let e_t = QuantumState::inner_product(&psi_t, &h.apply(&psi_t)).re;
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "t = {t}: norm = {norm} (pruned Krylov reconstruction)"
        );
        assert!(
            (e_t - e0).abs() < 1e-6,
            "t = {t}: ⟨H⟩ = {e_t}, must stay {e0}"
        );
    }
    eprintln!("qym_abelian_two_photon: coincidence flow conserves norm + ⟨H⟩ = {e0:.6}");
}

#[test]
fn qym_abelian_vacuum_polarization_one_loop_vs_sirk() {
    // The abelian gauge-fixed Hamiltonian `qcd_ym_hamiltonian(0)` couples the
    // vacuum to the double-quanta states through the B² pair/squeezing terms
    // — the photon-PAIR creation ⟨vac|H|1,1⟩ = −1 of the test above, the
    // field squeezing ½(a†²+a²), and the momentum-mode squeezing −½(a†²+a²).
    // In second-order perturbation theory the vacuum shift is the
    // vacuum-polarization sum
    //
    //   δE⁽²⁾ = Σₙ |⟨n|H|vac⟩|² / (E_vac − Eₙ) ,
    //
    // the exact analogue — on the Cadabra-derived gauge-fixed H — of the
    // published one-loop sum Σc²/(ω−E_p−E′_p) that `qed_pair_production`
    // checks (pair creation from the field strength, here of photon pairs
    // rather than e⁺e⁻). SIRK–Hashimoto on the FULL gauge-fixed H
    // reproduces the one-loop value at moderate Krylov depth and, being
    // exact, departs from it as m grows — converging monotonically DOWN
    // toward the analytic continuum floor −2, the same non-perturbative
    // departure the γ↔e⁺e⁻ test measures.
    let h = qcd_ym_hamiltonian(0.0);
    let vac = fock_state(&[]);
    // The five double-quanta intermediate states (bare energy Eₙ = 2 each).
    let intermediates = [
        fock_state(&[(0, 2)]),
        fock_state(&[(1, 2)]),
        fock_state(&[(0, 1), (1, 1)]),
        fock_state(&[(2, 2)]),
        fock_state(&[(3, 2)]),
    ];
    let e_one_loop: f64 = intermediates
        .iter()
        .map(|n| {
            let amp = QuantumState::inner_product(n, &h.apply(&vac));
            amp.norm_sqr() / (0.0 - 2.0)
        })
        .sum();
    assert!(
        (e_one_loop + 1.5).abs() < 1e-9,
        "one-loop vacuum shift must be −1.5, got {e_one_loop}"
    );

    // (a) Weak-coupling regime (moderate m): the exact SIRK ground reduces
    //     to the one-loop sum (m=8 sits within 0.1 of it).
    let e8 = sirk_ground(&h, &vac, 8);
    assert!(
        (e8 - e_one_loop).abs() < 0.1,
        "m=8: SIRK {e8:.6} must sit within 0.1 of the one-loop sum {e_one_loop:.6}"
    );

    // (b) Non-perturbative departure: higher orders are always negative for
    //     the quadratic form, so the exact values converge monotonically DOWN
    //     from the one-loop value toward the continuum floor −2 (never
    //     falling below it — the analytic bound of the sector test).
    let e10 = sirk_ground(&h, &vac, 10);
    let e12 = sirk_ground(&h, &vac, 12);
    let e14 = sirk_ground(&h, &vac, 14);
    assert!(
        e14 < e12 && e12 < e10 && e10 < e8,
        "vacuum ground must converge down monotonically: {e8} → {e10} → {e12} → {e14}"
    );
    assert!(
        e14 < e_one_loop - 0.1,
        "m=14 SIRK {e14:.6} must fall below the one-loop sum (exact vs perturbative)"
    );
    assert!(
        e14 > -2.01,
        "m=14 SIRK {e14:.6} must stay above the analytic continuum floor −2"
    );
    eprintln!(
        "qym_abelian_vacuum_polarization: one-loop {e_one_loop:.6}, SIRK m=8..14 \
         {e8:.6} {e10:.6} {e12:.6} {e14:.6}, floor −2"
    );
}

// ─────────────────────────────────────────────
// Continuous-momentum QED fibre (`DN1` / `DN4`)
// ─────────────────────────────────────────────

struct QedWindow {
    labels: Vec<JointOuterBasis>,
    set: BTreeSet<JointOuterBasis>,
    index: BTreeMap<JointOuterBasis, usize>,
}

impl QedWindow {
    fn build(set: BTreeSet<JointOuterBasis>) -> Self {
        let labels: Vec<JointOuterBasis> = set.iter().cloned().collect();
        let index: BTreeMap<JointOuterBasis, usize> = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, label)| (label, i))
            .collect();
        Self { labels, set, index }
    }

    fn matrix(&self, h: &InnerExpr) -> DMatrix<C> {
        let limits = ActionLimits::default();
        let mut matrix = DMatrix::<C>::zeros(self.labels.len(), self.labels.len());
        for (j, label) in self.labels.iter().enumerate() {
            let seed = NestedVector::from([(label.clone(), C::new(1.0, 0.0))]);
            let image = h.d_gamma(&seed, limits).expect("finite QED action");
            for (target, amplitude) in image {
                if let Some(&i) = self.index.get(&target) {
                    matrix[(i, j)] += amplitude;
                }
            }
        }
        matrix
    }

    fn initial_vacuum(&self, model: &QedMomCont) -> NestedVector {
        let label = model.one_particle_basis(&[0, 0, 0, 0, 0, 0]);
        assert!(
            self.index.contains_key(&label),
            "vacuum must be in the window"
        );
        NestedVector::from([(label, C::new(1.0, 0.0))])
    }
}

struct QedCell {
    result: JointSirkResult,
    p_sirk: f64,
    p_exact: f64,
    charge: f64,
}

fn qed_cell(
    h: &InnerExpr,
    window: &QedWindow,
    initial: &NestedVector,
    t: f64,
    rank: usize,
    budget: f64,
    spacing: f64,
) -> QedCell {
    let shifts = hashimoto_unitary_shifts(t, budget * t, spacing * t, rank)
        .expect("valid QED Hashimoto shifts");
    let options = JointSirkOptions {
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 100,
        },
        basis_window: Some(window.set.clone()),
        gram_relative_tolerance: 1e-14,
        ..JointSirkOptions::default()
    };
    let result = solve_joint_sirk(h, initial, &shifts, &options).expect("QED SIRK solve");
    let state = result
        .reconstruct(&result.time_evolve(t).expect("time evolve"))
        .expect("reconstruct");
    let p_sirk = joint_inner_product(initial, &state).norm_sqr();
    let matrix = window.matrix(h);
    let evolved = (&matrix * C::new(0.0, -t)).exp();
    let j = window.index[initial.keys().next().unwrap()];
    let p_exact = evolved[(j, j)].norm_sqr();
    let live = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    QedCell {
        result,
        p_sirk,
        p_exact,
        charge: live.probability_bound.hi,
    }
}

#[test]
fn qed_continuous_fibre_gauss_projector_and_certified_sirk() {
    let model = QedMomCont::unit();
    // Exact coordinate-parity windows and invariant sector sizes.
    assert_eq!(QedMomCont::window_labels_of_parity(2, 0).len(), 7);
    assert_eq!(QedMomCont::window_labels(2).len(), 7);
    assert_eq!(QedMomCont::window_labels(4).len(), 31);
    assert_eq!(QedMomCont::window_labels(6).len(), 105);
    // Exact continuous Gauss commutation and transverse projector split.
    let k = [0.9, -0.4, 0.7];
    let a = [0.2, 0.8, -0.3];
    let p_perp = transverse_projector(k);
    let p_par = longitudinal_projector(k);
    for i in 0..3 {
        for j in 0..3 {
            assert!((p_perp[i][j] + p_par[i][j] - f64::from(u8::from(i == j))).abs() < 1e-14);
        }
    }
    let a_perp: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| p_perp[i][j] * a[j]).sum());
    let a_par: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| p_par[i][j] * a[j]).sum());
    let k_sq = k.iter().map(|v| v * v).sum::<f64>();
    let a_perp_sq = a_perp.iter().map(|v| v * v).sum::<f64>();
    assert!((magnetic_potential(k, a) - 0.5 * k_sq * a_perp_sq).abs() < 1e-13);
    assert!(magnetic_potential(k, a_par).abs() < 1e-14);

    let h = model.hamiltonian();
    let limits = ActionLimits::default();
    let gauss = model.gauss_generator();
    let comm = InnerExpr::Sum(vec![
        InnerExpr::Product(vec![gauss.clone(), h.clone()]),
        InnerExpr::Product(vec![h.clone(), gauss]).scaled(C::new(-1.0, 0.0)),
    ]);
    let probe_occ = [1, 0, 0, 1, 0, 0];
    let probe = model.one_particle_basis(&probe_occ);
    let state = NestedVector::from([(probe, C::new(1.0, 0.0))]);
    let comm_img = comm.d_gamma(&state, limits).expect("finite commutator");
    let comm_norm = comm_img.values().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    assert!(comm_norm < 1e-12, "[G, H] norm {comm_norm}");

    // Certified Shift-Invert evolution on the C = 4 invariant window.
    let window = QedWindow::build(QedMomCont::window_labels(4));
    let initial = window.initial_vacuum(&model);
    let cell = qed_cell(&h, &window, &initial, 0.05, 4, 60.0, 5.0);
    assert_eq!(cell.result.rank(), 4);
    assert!(
        (cell.p_sirk - cell.p_exact).abs() <= cell.charge,
        "QED C=4 return error {} exceeds certified charge {}",
        (cell.p_sirk - cell.p_exact).abs(),
        cell.charge
    );
    eprintln!(
        "qed_continuous_fibre: C=4 labels={} rank={} p_exact={:.9} err={:.3e} charge={:.3e}",
        window.labels.len(),
        cell.result.rank(),
        cell.p_exact,
        (cell.p_sirk - cell.p_exact).abs(),
        cell.charge
    );
}

#[test]
fn qed_sirk_cutoff_rank_and_response_sweeps() {
    let t = 0.05;
    let model = QedMomCont::unit();
    let h0 = model.hamiltonian();

    // Independent cutoff sweep: certified charges shrink with the invariant
    // window size at fixed Krylov rank.
    let mut previous_charge = f64::INFINITY;
    let mut cutoff_cells = Vec::new();
    for cutoff in [4u32, 6] {
        let window = QedWindow::build(QedMomCont::window_labels(cutoff));
        let initial = window.initial_vacuum(&model);
        let cell = qed_cell(&h0, &window, &initial, t, 6, 80.0, 5.0);
        assert!((cell.p_sirk - cell.p_exact).abs() <= cell.charge);
        assert!(
            cell.charge < previous_charge,
            "charge must shrink from C={cutoff}: {} vs {previous_charge}",
            cell.charge
        );
        previous_charge = cell.charge;
        cutoff_cells.push((cutoff, window.labels.len(), cell));
    }
    for (cutoff, labels, cell) in &cutoff_cells {
        eprintln!(
            "qed_sweep C={cutoff} labels={labels} rank={} p_exact={:.9} charge={:.3e}",
            cell.result.rank(),
            cell.p_exact,
            cell.charge
        );
    }

    // Independent Krylov rank sweep on the C = 6 window.
    let window = QedWindow::build(QedMomCont::window_labels(6));
    let initial = window.initial_vacuum(&model);
    let mut previous_rank_error = f64::INFINITY;
    let mut base = None;
    for rank in [4usize, 6, 8] {
        let cell = qed_cell(&h0, &window, &initial, t, rank, 80.0, 5.0);
        assert!(cell.result.rank() <= rank && cell.result.rank() >= 4);
        let error = (cell.p_sirk - cell.p_exact).abs();
        assert!(error <= cell.charge);
        eprintln!(
            "qed_sweep rank={rank} p_sirk={:.9} p_exact={:.9} error={error:.3e} charge={:.3e}",
            cell.p_sirk, cell.p_exact, cell.charge
        );
        assert!(
            error <= previous_rank_error + 1e-11,
            "rank error must converge at m={rank}: {error} vs {previous_rank_error}"
        );
        assert!(cell.charge < 2e-3, "rank {rank} charge {}", cell.charge);
        previous_rank_error = error;
        if rank == 6 {
            base = Some(cell);
        }
    }
    let base = base.expect("rank 6 base cell");

    // Physical width_k response: base width_k = 1 vs width_k = 0.5.
    let narrow_h = QedMomCont::with_width_k(0.5).hamiltonian();
    let narrow = qed_cell(&narrow_h, &window, &initial, t, 6, 80.0, 5.0);
    let width_charge = base.charge + narrow.charge;
    let width_exact = narrow.p_exact - base.p_exact;
    let width_measured = narrow.p_sirk - base.p_sirk;
    assert!(width_exact.abs() > width_charge);
    assert!(
        (width_measured - width_exact).abs() <= width_charge,
        "width response exact {width_exact} vs measured {width_measured}, charge {width_charge}"
    );
    let width_span = (width_measured - width_charge, width_measured + width_charge);
    assert!(
        width_span.0 > 0.0 || width_span.1 < 0.0,
        "width response interval {width_span:?} must exclude zero"
    );
    eprintln!(
        "qed_response width_k=0.5 exact={width_exact:.3e} measured={width_measured:.3e} interval={width_span:?}"
    );

    // Physical static-charge coupling response: e = 0 vs e = 1, same window.
    let source_window = QedWindow::build(QedMomCont::window_labels_with_axial_source(6, 0));
    let source_initial = source_window.initial_vacuum(&model);
    let uncharged_h = model.static_charge_hamiltonian([1.0, 0.0, 0.0], 0.0);
    let charged_h = model.static_charge_hamiltonian([1.0, 0.0, 0.0], 1.0);
    let uncharged = qed_cell(
        &uncharged_h,
        &source_window,
        &source_initial,
        t,
        6,
        80.0,
        5.0,
    );
    let charged = qed_cell(&charged_h, &source_window, &source_initial, t, 6, 80.0, 5.0);
    let charge_charge = uncharged.charge + charged.charge;
    let charge_exact = charged.p_exact - uncharged.p_exact;
    let charge_measured = charged.p_sirk - uncharged.p_sirk;
    assert!(charge_exact.abs() > charge_charge);
    assert!((charge_measured - charge_exact).abs() <= charge_charge);
    let charge_span = (
        charge_measured - charge_charge,
        charge_measured + charge_charge,
    );
    assert!(
        charge_span.0 > 0.0 || charge_span.1 < 0.0,
        "coupling response interval {charge_span:?} must exclude zero"
    );
    eprintln!(
        "qed_response e=1 exact={charge_exact:.3e} measured={charge_measured:.3e} interval={charge_span:?}"
    );

    // Identical-cell null control: the response interval contains zero.
    let repeat = qed_cell(&h0, &window, &initial, t, 6, 80.0, 5.0);
    let null_charge = base.charge + repeat.charge;
    let null_measured = repeat.p_sirk - base.p_sirk;
    let null_span = (null_measured - null_charge, null_measured + null_charge);
    assert!(null_span.0 <= 0.0 && null_span.1 >= 0.0);
    assert_eq!(
        base.p_sirk, repeat.p_sirk,
        "identical cell is deterministic"
    );

    // Diagonal-phase change-of-basis null control: a canonical rotation
    // q ↦ c q + 2 s p, p ↦ c p − (s/2) q on all six coordinates leaves the
    // vacuum fixed, hence the exact return probability unchanged, while the
    // compressed matrix changes.
    let angles = [0.0_f64, 0.3, -0.45, 0.2, -0.1, 0.5];
    let mut q_trans = Vec::new();
    let mut p_trans = Vec::new();
    for (mode, &angle) in angles.iter().enumerate() {
        let (s, c) = angle.sin_cos();
        let qm = InnerExpr::coordinate(mode as u32);
        let pm = InnerExpr::momentum(mode as u32);
        q_trans.push(InnerExpr::Sum(vec![
            qm.clone().scaled(C::new(c, 0.0)),
            pm.clone().scaled(C::new(2.0 * s, 0.0)),
        ]));
        p_trans.push(InnerExpr::Sum(vec![
            pm.scaled(C::new(c, 0.0)),
            qm.scaled(C::new(-0.5 * s, 0.0)),
        ]));
    }
    let k_q: [InnerExpr; 3] = q_trans[0..3].to_vec().try_into().unwrap();
    let a_q: [InnerExpr; 3] = q_trans[3..6].to_vec().try_into().unwrap();
    let a_p: [InnerExpr; 3] = p_trans[3..6].to_vec().try_into().unwrap();
    let transported_h = model.hamiltonian_with_operators(&k_q, &a_q, &a_p);
    let base_matrix = window.matrix(&h0);
    let transported_matrix = window.matrix(&transported_h);
    let matrix_gap = (&base_matrix - &transported_matrix).norm();
    assert!(
        matrix_gap > 1e-4,
        "transport must change the compressed matrix: {matrix_gap}"
    );
    let transported = qed_cell(&transported_h, &window, &initial, t, 6, 80.0, 5.0);
    assert!(
        (base.p_exact - transported.p_exact).abs() < 1e-12,
        "exact change-of-basis response must vanish: {} vs {}",
        base.p_exact,
        transported.p_exact
    );
    let basis_charge = base.charge + transported.charge;
    let basis_measured = transported.p_sirk - base.p_sirk;
    assert!(
        basis_measured.abs() <= basis_charge,
        "compressed change-of-basis response {basis_measured} must be covered by {basis_charge}"
    );
    eprintln!(
        "qed_null change_of_basis matrix_gap={matrix_gap:.3e} measured={basis_measured:.3e} charge={basis_charge:.3e}"
    );
}
