//! Hybrid in-in FRG vs Shift-Invert SIRK benchmark, `SU(2)`/`SU(3)` coercivity
//! floor, closure, and general asymmetric `fabc` sweep (`YN11`).
//!
//! Everything here is a finite-window / continuous-fibre benchmark.  It is not
//! a proof of the open Clay / Osterwalder–Schrader 4D continuum mass gap, and
//! no truncated Ritz value is a physical glueball mass.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::qym_inin_frg::{
    GaussianRegulatedYangMills, qym_one_loop_beta, qym_one_loop_coupling, translation_mix,
};
use nested_fock_algebra::yang_mills_momentum::{
    SU2_COLORS, SU3_COLORS, YangMillsMomCont, field_mode, structure_constant,
};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn limits() -> ActionLimits {
    ActionLimits {
        max_components: 2_000_000,
        max_work: 200_000_000,
    }
}

fn eps3(a: u32, b: u32, c: u32) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

fn vacuum(model: &YangMillsMomCont) -> NestedVector {
    let occupations = vec![0u32; model.num_coordinates()];
    NestedVector::from([(
        model.one_particle_basis(&occupations),
        C::from(1.0),
    )])
}

fn apply(expr: &InnerExpr, state: &NestedVector) -> NestedVector {
    expr.d_gamma(state, limits()).expect("finite action")
}

fn norm(state: &NestedVector) -> f64 {
    joint_inner_product(state, state).re.sqrt()
}

fn coordinate(i: u32, a: u32, n_color: u32) -> InnerExpr {
    InnerExpr::coordinate(field_mode(i, a, n_color))
}

fn seed0pp_expr(n_color: u32) -> InnerExpr {
    let mut terms = Vec::new();
    for i in 0..3 {
        for a in 0..n_color {
            let q = coordinate(i, a, n_color);
            terms.push(InnerExpr::Product(vec![q.clone(), q]));
        }
    }
    InnerExpr::Sum(terms)
}

fn seed0pp(model: &YangMillsMomCont) -> NestedVector {
    let state = apply(&seed0pp_expr(model.n_color), &vacuum(model));
    assert!(norm(&state) > 0.0, "0++ seed must be nonzero");
    state
}

fn normalized(state: &NestedVector) -> NestedVector {
    let scale = norm(state);
    state
        .iter()
        .map(|(label, amplitude)| (label.clone(), *amplitude / scale))
        .collect()
}

fn window_for(n_color: u32, max_degree: u32) -> BTreeSet<JointOuterBasis> {
    YangMillsMomCont::window_labels_with_global_parity(max_degree, n_color, 0, 0)
}

fn dense_projected_matrix(h: &InnerExpr, labels: &BTreeSet<JointOuterBasis>) -> DMatrix<C> {
    let ordered: Vec<_> = labels.iter().cloned().collect();
    let index: BTreeMap<_, usize> = ordered
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, label)| (label, i))
        .collect();
    let mut matrix = DMatrix::<C>::zeros(ordered.len(), ordered.len());
    for (j, basis) in ordered.iter().enumerate() {
        let image = apply(h, &NestedVector::from([(basis.clone(), C::from(1.0))]));
        for (target, amplitude) in image {
            if let Some(&i) = index.get(&target) {
                matrix[(i, j)] += amplitude;
            }
        }
    }
    matrix
}

fn min_eigenvalue(h: &InnerExpr, labels: &BTreeSet<JointOuterBasis>) -> f64 {
    let matrix = dense_projected_matrix(h, labels);
    let mut max_imag = 0.0_f64;
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            if i != j {
                max_imag = max_imag.max((matrix[(i, j)] - matrix[(j, i)].conj()).norm());
            }
            max_imag = max_imag.max(matrix[(i, j)].im.abs());
        }
    }
    assert!(max_imag < 1e-9, "projected window matrix must be Hermitian/real, defect {max_imag}");
    let eig = matrix.symmetric_eigen();
    eig.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min)
}

fn shifts_for(time: f64, rank: usize) -> Vec<C> {
    hashimoto_unitary_shifts(time, 60.0 * time, 5.0 * time, rank)
        .expect("valid Hashimoto schedule")
}

fn solve_shift_invert(
    h: &InnerExpr,
    initial: &NestedVector,
    labels: &BTreeSet<JointOuterBasis>,
    time: f64,
) -> JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(labels.clone()),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 100,
        },
        action_limits: limits(),
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, &shifts_for(time, 6), &options).expect("Shift-Invert SIRK solve")
}

fn seed_rayleigh_forward(h: &InnerExpr, seed: &NestedVector, cutoff: u32) -> f64 {
    let options = JointSirkOptions {
        occupation_cutoff: Some(u64::from(cutoff)),
        method: JointKrylovMethod::ForwardProducts,
        gram_relative_tolerance: 1e-12,
        action_limits: limits(),
        ..JointSirkOptions::default()
    };
    let result = solve_joint_sirk(h, seed, &shifts_for(1.0, 3), &options).expect("forward SIRK");
    let rank = result.rank();
    let mut coefficients = nalgebra::DVector::<C>::zeros(rank);
    for j in 0..rank {
        coefficients[j] = joint_inner_product(&result.orthonormal_basis[j], seed);
    }
    let norm_sq = coefficients.norm_squared();
    let energy = (coefficients.adjoint() * (&result.h_proj * &coefficients))[(0, 0)] / norm_sq;
    assert!(energy.im.abs() < 1e-7 * energy.re.abs().max(1.0));
    energy.re
}

#[test]
fn coercivity_floor_holds_on_su2_and_su3_windows() {
    let couplings = [0.25_f64, 0.5, 1.0, 2.0];
    for &g in &couplings {
        let model = YangMillsMomCont::with_coupling(g);
        let labels = window_for(SU2_COLORS, 2);
        let min = min_eigenvalue(&model.hamiltonian(), &labels);
        let mu = (g * g / 32.0_f64).powf(1.0 / 3.0);
        eprintln!("SU2 floor g={g}: lambda_min={min:.9} >= mu={mu:.9}");
        assert!(min >= mu - 1e-8, "SU(2) g={g}: {min} < {mu}");
    }
    for &g in &[0.5_f64, 1.0, 2.0] {
        let model = YangMillsMomCont::su3_with_coupling(g);
        let labels = window_for(SU3_COLORS, 2);
        let min = min_eigenvalue(&model.hamiltonian(), &labels);
        let mu = (g * g / 32.0_f64).powf(1.0 / 3.0);
        eprintln!("SU3 floor g={g}: lambda_min={min:.9} >= mu={mu:.9}");
        assert!(min >= mu - 1e-8, "SU(3) g={g}: {min} < {mu}");
    }
}

#[test]
fn su3_global_colour_closure_and_local_shift_boundary() {
    let model = YangMillsMomCont::su3_with_coupling(1.0);
    let h = model.hamiltonian();
    let h_free = YangMillsMomCont::with_parameters(0.0, SU3_COLORS, 1.0, 1.0).hamiltonian();
    let mut probes = vec![vacuum(&model)];
    let mut occ = vec![0u32; model.num_coordinates()];
    occ[field_mode(0, 0, SU3_COLORS) as usize] = 2;
    probes.push(NestedVector::from([(
        model.one_particle_basis(&occ),
        C::from(1.0),
    )]));
    let mut occ = vec![0u32; model.num_coordinates()];
    occ[field_mode(0, 0, SU3_COLORS) as usize] = 1;
    occ[field_mode(0, 1, SU3_COLORS) as usize] = 1;
    probes.push(NestedVector::from([(
        model.one_particle_basis(&occ),
        C::from(1.0),
    )]));
    for (probe_index, probe) in probes.iter().enumerate() {
        for a in 0..SU3_COLORS {
            let qa = model.color_charge(a);
            let lhs = apply(&qa, &apply(&h, probe));
            let rhs = apply(&h, &apply(&qa, probe));
            let mut diff = lhs.clone();
            for (label, value) in rhs {
                *diff.entry(label).or_default() -= value;
            }
            let err = norm(&diff);
            assert!(
                err < 1e-9,
                "probe {probe_index} [Q_{a}, h] residual {err}"
            );
        }
    }
    let probe = &probes[1];
    for a in 0..SU3_COLORS {
        for b in 0..SU3_COLORS {
            let qa = model.color_charge(a);
            let qb = model.color_charge(b);
            let lhs = apply(&qa, &apply(&qb, probe));
            let rhs = apply(&qb, &apply(&qa, probe));
            let mut diff = lhs.clone();
            for (label, value) in rhs {
                *diff.entry(label).or_default() -= value;
            }
            let mut expected = NestedVector::new();
            for c in 0..SU3_COLORS {
                let f = structure_constant(a, b, c, SU3_COLORS);
                if f == 0.0 {
                    continue;
                }
                for (label, value) in apply(&model.color_charge(c), probe) {
                    *expected.entry(label).or_default() += C::new(0.0, f) * value;
                }
            }
            for (label, value) in expected {
                *diff.entry(label).or_default() -= value;
            }
            let err = norm(&diff);
            assert!(
                err < 1e-9,
                "probe 1 [Q_{a}, Q_{b}] residual {err}"
            );
        }
    }
    // Global colour rotations commute with h, but the abelian local Gauss shift
    // does not commute with the nonabelian g != 0 Hamiltonian (Lean's
    // `suNMomCont_local_shift_not_comm`), while it commutes with the free part.
    let mut max_nonabelian = 0.0_f64;
    for a in 0..SU3_COLORS {
        let gauss = model.abelian_gauss(a);
        for probe in &probes {
            let lhs = apply(&gauss, &apply(&h, probe));
            let rhs = apply(&h, &apply(&gauss, probe));
            let mut diff = lhs.clone();
            for (label, value) in rhs {
                *diff.entry(label).or_default() -= value;
            }
            max_nonabelian = max_nonabelian.max(norm(&diff));
            let lhs_free = apply(&gauss, &apply(&h_free, probe));
            let rhs_free = apply(&h_free, &apply(&gauss, probe));
            let mut diff_free = lhs_free.clone();
            for (label, value) in rhs_free {
                *diff_free.entry(label).or_default() -= value;
            }
            assert!(
                norm(&diff_free) < 1e-9,
                "[G_{a}, h(0)] residual {}",
                norm(&diff_free)
            );
        }
    }
    assert!(
        max_nonabelian > 1e-4,
        "local abelian Gauss shift must fail to commute at g = 1: {max_nonabelian}"
    );
    eprintln!("SU3 local-vs-global: max |[G_a, h(1)]| = {max_nonabelian:.6}");
}

#[test]
fn general_asymmetric_hamiltonian_shift_invert_sweep() {
    // A general real tensor whose symmetric part cancels in the quartic form.
    let general = |a: u32, b: u32, c: u32| eps3(a, b, c) + 0.7 * if b == c { 1.0 } else { 0.0 };
    let labels = window_for(SU2_COLORS, 2);
    let couplings = [0.1_f64, 0.25, 0.5, 1.0, 2.0];
    let mut energies = Vec::new();
    for &g in &couplings {
        let model = YangMillsMomCont::with_coupling(g);
        let standard = model.hamiltonian();
        let generalized = model.hamiltonian_with_fabc(&general);
        let probe = seed0pp(&model);
        let mut diff = apply(&generalized, &probe);
        for (label, value) in apply(&standard, &probe) {
            *diff.entry(label).or_default() -= value;
        }
        assert!(
            norm(&diff) < 1e-10,
            "symmetric-in-(b,c) fabc part must drop out at g={g}"
        );
        let seed = normalized(&seed0pp(&model));
        let result = solve_shift_invert(&generalized, &seed, &labels, 1.0);
        let residuals = result.ritz_residuals().expect("Ritz residuals");
        assert!(!residuals.is_empty());
        let smallest = residuals[0].0;
        let mu = (g * g / 32.0_f64).powf(1.0 / 3.0);
        assert!(
            smallest >= mu - 1e-7,
            "general asymmetric Ritz g={g}: {smallest} < floor {mu}"
        );
        let mut coefficients = nalgebra::DVector::<C>::zeros(result.rank());
        for j in 0..result.rank() {
            coefficients[j] = joint_inner_product(&result.orthonormal_basis[j], &seed);
        }
        let norm_sq = coefficients.norm_squared();
        let energy =
            (coefficients.adjoint() * (&result.h_proj * &coefficients))[(0, 0)].re / norm_sq;
        energies.push((g, energy, smallest, residuals[0].1));
        eprintln!(
            "GENERAL ASYM g={g}: seed_rayleigh={energy:.9} ritz_min={smallest:.9} \
             floor={mu:.9} residual={:.3e}",
            residuals[0].1
        );
    }
    for pair in energies.windows(2) {
        assert!(
            pair[1].1 > pair[0].1,
            "seed Rayleigh energy must increase with g: {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn in_in_frg_running_coupling_matches_sirk_scaling() {
    for n_color in [SU2_COLORS, SU3_COLORS] {
        let g0 = 0.5_f64;
        let g1 = 1.0_f64;
        assert!(qym_one_loop_beta(g0, n_color) < 0.0);
        let scale_ratio = {
            let exponent = (1.0 / (g1 * g1) - 1.0 / (g0 * g0))
                / (11.0 * n_color as f64 / (24.0 * std::f64::consts::PI.powi(2)));
            exponent.exp()
        };
        assert!(scale_ratio < 1.0, "IR scale ratio must be below 1: {scale_ratio}");
        let running = qym_one_loop_coupling(g0, 1.0, scale_ratio, n_color);
        assert!((running - g1).abs() < 1e-12, "running coupling {running} vs {g1}");
    }
    // SIRK k = 0 core energy obeys the exact g^{2/3} scaling; the FRG running
    // coupling maps the coupling ratio to the same energy ratio.
    let g_values = [0.5_f64, 1.0];
    let mut energies = Vec::new();
    for &g in &g_values {
        let width = g.powf(-1.0 / 3.0);
        let model = YangMillsMomCont::with_parameters(g, SU2_COLORS, 1.0, width);
        let h = model.k0_core_hamiltonian();
        energies.push(seed_rayleigh_forward(&h, &seed0pp(&model), 3));
    }
    let sirk_ratio = energies[1] / energies[0];
    let expected = (g_values[1] / g_values[0]).powf(2.0 / 3.0);
    assert!(
        (sirk_ratio - expected).abs() < 1e-6,
        "k=0 SIRK ratio {sirk_ratio} vs g^(2/3) {expected}"
    );
    eprintln!(
        "FRG running coupling: SIRK E(g=1)/E(g=0.5) = {sirk_ratio:.9}, g^(2/3) = {expected:.9}"
    );
}

#[test]
fn in_in_frg_pole_estimate_vs_sirk_and_density_mix() {
    let model = YangMillsMomCont::with_coupling(1.0);
    let labels = window_for(SU2_COLORS, 2);
    let seed = normalized(&seed0pp(&model));
    // Non-perturbative SIRK Ritz value of the 0++ seed inside its Krylov span.
    let base = solve_shift_invert(&model.hamiltonian(), &seed, &labels, 0.05);
    let mut seed_coefficients = nalgebra::DVector::<C>::zeros(base.rank());
    for j in 0..base.rank() {
        seed_coefficients[j] = joint_inner_product(&base.orthonormal_basis[j], &seed);
    }
    let norm_sq = seed_coefficients.norm_squared();
    let ritz_pole = (seed_coefficients.adjoint() * (&base.h_proj * &seed_coefficients))[(0, 0)].re
        / norm_sq;
    let time = 0.002_f64;
    let mut pole_estimates = Vec::new();
    for kappa in [0.0_f64, 0.5] {
        let h = model.hamiltonian_with_cs_regulator(kappa);
        let result = solve_shift_invert(&h, &seed, &labels, time);
        let evolved = result
            .reconstruct(&result.time_evolve(time).expect("finite time"))
            .expect("reconstruction");
        let return_amplitude = joint_inner_product(&seed, &evolved);
        let energy_estimate = -return_amplitude.arg() / time;
        pole_estimates.push((kappa, energy_estimate));
        eprintln!(
            "FRG pole κ={kappa}: return={return_amplitude:?} E_eff={energy_estimate:.9}"
        );
    }
    let unregulated = pole_estimates[0].1;
    assert!(
        (unregulated - ritz_pole).abs() < 5e-3,
        "real-time effective pole {unregulated} vs SIRK seed Ritz {ritz_pole}"
    );
    assert!(
        pole_estimates[1].1 > unregulated,
        "CS regulator must raise the pole: {:?}",
        pole_estimates
    );
    // Translation-averaged finite-weight DensityMix ensemble: expectation of
    // the translation-invariant Hamiltonian agrees with the single state.
    let shifts = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let weights = [0.4_f64, 0.3, 0.3];
    let mix = translation_mix(&model, &seed, &shifts, &weights, 8);
    let single = joint_inner_product(&seed, &apply(&model.hamiltonian(), &seed)).re;
    let mixed = mix.expectation(&model.hamiltonian(), limits()).re;
    eprintln!("DensityMix <H> = {mixed:.9} vs single = {single:.9}");
    assert!(
        (mixed - single).abs() < 1e-5,
        "DensityMix <H> {mixed} vs single {single}"
    );
    let gaussian = GaussianRegulatedYangMills {
        model,
        kappa: 0.5,
    };
    let gaussian_state = gaussian
        .apply(&seed, 6, limits())
        .expect("Gaussian regulated pole state");
    let gaussian_energy = joint_inner_product(&gaussian_state, &gaussian_state).re.sqrt();
    assert!(gaussian_energy.is_finite());
    eprintln!("Gaussian-regulated state norm = {gaussian_energy:.9}");
}
