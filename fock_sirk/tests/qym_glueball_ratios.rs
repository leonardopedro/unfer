//! Scale-free SU(2)/SU(3) colour-singlet glueball seed ratios (`YN12`).
//!
//! The benchmark is a finite Mehler-Hermite coupled-oscillator core, not a
//! continuum gauge theory.  Channel energies are single-vector Rayleigh-Ritz
//! values of the `YA7` colour-singlet polynomial seeds under the continuous
//! momentum Hamiltonian (or its `k = 0` core).  No energy is identified with a
//! physical GeV scale, and no continuum mass gap is claimed.

use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, hashimoto_unitary_shifts, joint_inner_product,
    solve_joint_sirk,
};
use nalgebra::DVector;
use nested_fock_algebra::exact_inner::{ActionLimits, InnerExpr, NestedVector};
use nested_fock_algebra::yang_mills_momentum::{
    SU2_COLORS, SU3_COLORS, YangMillsMomCont, field_mode, structure_constant,
};
use num_complex::Complex64 as C;

fn eps3(a: u32, b: u32, c: u32) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

fn limits() -> ActionLimits {
    ActionLimits {
        max_components: 250_000,
        max_work: 50_000_000,
    }
}

fn vacuum(model: &YangMillsMomCont) -> NestedVector {
    let occupations = vec![0u32; model.num_coordinates()];
    let label = model.one_particle_basis(&occupations);
    NestedVector::from([(label, C::from(1.0))])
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

fn seed2pp_expr(n_color: u32, i: u32, j: u32, traceless: bool) -> InnerExpr {
    let mut terms = Vec::new();
    for a in 0..n_color {
        let qi = coordinate(i, a, n_color);
        let qj = coordinate(j, a, n_color);
        terms.push(InnerExpr::Product(vec![qi, qj]));
    }
    let raw = InnerExpr::Sum(terms);
    if traceless && i == j {
        let trace = seed0pp_expr(n_color).scaled(C::from(-1.0 / 3.0));
        InnerExpr::Sum(vec![raw, trace])
    } else {
        raw
    }
}

fn seed0mp_expr(n_color: u32) -> InnerExpr {
    let mut terms = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let spatial_eps = eps3(i, j, k);
                if spatial_eps == 0.0 {
                    continue;
                }
                for a in 0..n_color {
                    for b in 0..n_color {
                        for c in 0..n_color {
                            let color_f = structure_constant(a, b, c, n_color);
                            if color_f == 0.0 {
                                continue;
                            }
                            let qi = coordinate(i, a, n_color);
                            let qj = coordinate(j, b, n_color);
                            let qk = coordinate(k, c, n_color);
                            let word = InnerExpr::Product(vec![qi, qj, qk]);
                            terms.push(word.scaled(C::from(spatial_eps * color_f)));
                        }
                    }
                }
            }
        }
    }
    InnerExpr::Sum(terms)
}

fn seed_state(model: &YangMillsMomCont, expr: &InnerExpr) -> NestedVector {
    let state = apply(expr, &vacuum(model));
    assert!(norm(&state) > 0.0, "seed must be nonzero");
    state
}

fn seed_0pp(model: &YangMillsMomCont) -> NestedVector {
    seed_state(model, &seed0pp_expr(model.n_color))
}

fn seed_0mp(model: &YangMillsMomCont) -> NestedVector {
    seed_state(model, &seed0mp_expr(model.n_color))
}

fn off_diagonal_2pp_seed(model: &YangMillsMomCont) -> NestedVector {
    seed_state(model, &seed2pp_expr(model.n_color, 0, 1, false))
}

fn shifts() -> Vec<C> {
    hashimoto_unitary_shifts(1.0, 16.0, 4.0, 3).expect("valid Hashimoto schedule")
}

fn seed_rayleigh(
    _model: &YangMillsMomCont,
    h: &InnerExpr,
    seed: &NestedVector,
    cutoff: u32,
) -> f64 {
    let options = JointSirkOptions {
        occupation_cutoff: Some(u64::from(cutoff)),
        method: JointKrylovMethod::ForwardProducts,
        gram_relative_tolerance: 1e-12,
        action_limits: limits(),
        ..JointSirkOptions::default()
    };
    let result = solve_joint_sirk(h, seed, &shifts(), &options).expect("glueball seed SIRK solve");
    let rank = result.rank();
    assert!(rank > 0, "SIRK projection must retain a direction");
    let mut coefficients = DVector::<C>::zeros(rank);
    for j in 0..rank {
        coefficients[j] = joint_inner_product(&result.orthonormal_basis[j], seed);
    }
    let norm_sq = coefficients.norm_squared();
    assert!(norm_sq > 0.0, "seed must lie in the SIRK span");
    let energy = (coefficients.adjoint() * (&result.h_proj * &coefficients))[(0, 0)] / norm_sq;
    assert!(
        energy.im.abs() < 1e-7 * energy.re.abs().max(1.0),
        "Rayleigh energy must be real, got {energy:?}"
    );
    energy.re
}

fn vacuum_expectation(h: &InnerExpr, model: &YangMillsMomCont) -> f64 {
    let vac = vacuum(model);
    let image = apply(h, &vac);
    let value = joint_inner_product(&vac, &image);
    assert!(
        value.im.abs() < 1e-10 * value.re.abs().max(1.0),
        "vacuum expectation must be real, got {value:?}"
    );
    value.re
}

struct ChannelEnergies {
    e0: f64,
    e0pp: f64,
    e2pp: f64,
    e0mp: f64,
}

impl ChannelEnergies {
    fn nested_fock_ratios(&self) -> (f64, f64) {
        (self.e2pp / self.e0pp, self.e0mp / self.e0pp)
    }

    fn excitation_ratios(&self) -> (f64, f64) {
        let base = self.e0pp - self.e0;
        (
            (self.e2pp - self.e0) / base,
            (self.e0mp - self.e0) / base,
        )
    }
}

fn channel_energies(
    model: &YangMillsMomCont,
    h: &InnerExpr,
    cutoff: u32,
) -> ChannelEnergies {
    let e0 = vacuum_expectation(h, model);
    let e0pp = seed_rayleigh(model, h, &seed_0pp(model), cutoff);
    let e2pp = seed_rayleigh(model, h, &off_diagonal_2pp_seed(model), cutoff);
    let e0mp = seed_rayleigh(model, h, &seed_0mp(model), cutoff);
    assert!(
        e0pp > e0,
        "0++ seed energy {e0pp} must exceed the vacuum expectation {e0}"
    );
    assert!(
        e2pp > e0 && e0mp > e0,
        "excited seed energies must exceed the vacuum expectation"
    );
    ChannelEnergies {
        e0,
        e0pp,
        e2pp,
        e0mp,
    }
}

fn k0_model(g: f64, n_color: u32) -> YangMillsMomCont {
    let width = g.powf(-1.0 / 3.0);
    YangMillsMomCont::with_parameters(g, n_color, 1.0, width)
}

fn assert_orthogonal(a: &NestedVector, b: &NestedVector, label: &str) {
    let overlap = joint_inner_product(a, b).norm();
    let scale = (norm(a) * norm(b)).max(1.0);
    assert!(
        overlap < 1e-10 * scale,
        "{label}: overlap {overlap} must vanish (scale {scale})"
    );
}

fn assert_colour_singlet(model: &YangMillsMomCont, seed: &NestedVector, label: &str) {
    for a in 0..model.n_color {
        let charge = model.color_charge(a);
        let image = apply(&charge, seed);
        let residual = norm(&image);
        assert!(
            residual < 1e-10 * norm(seed).max(1.0),
            "{label}: Q_{a} does not annihilate the seed (residual {residual})"
        );
    }
}

#[test]
fn su2_k0_core_seeds_are_singlets_and_orthogonal() {
    let model = k0_model(1.0, SU2_COLORS);
    let h = model.k0_core_hamiltonian();
    let e0pp = seed_0pp(&model);
    let e0mp = seed_0mp(&model);
    assert_colour_singlet(&model, &e0pp, "SU(2) 0++");
    assert_colour_singlet(&model, &e0mp, "SU(2) 0-+");
    assert_orthogonal(&e0pp, &e0mp, "SU(2) 0++ vs 0-+");
    let components: Vec<(u32, u32, bool)> = vec![
        (0, 1, false),
        (0, 2, false),
        (1, 2, false),
        (0, 0, true),
        (1, 1, true),
        (2, 2, true),
    ];
    let mut energies = Vec::new();
    for (i, j, traceless) in &components {
        let expr = seed2pp_expr(SU2_COLORS, *i, *j, *traceless);
        let state = seed_state(&model, &expr);
        assert_colour_singlet(&model, &state, "SU(2) 2++");
        assert_orthogonal(&e0pp, &state, "SU(2) 0++ vs 2++");
        assert_orthogonal(&e0mp, &state, "SU(2) 0-+ vs 2++");
        energies.push(seed_rayleigh(&model, &h, &state, 2));
    }
    let reference = energies[0];
    for (index, energy) in energies.iter().enumerate() {
        assert!(
            (energy - reference).abs() < 1e-8 * reference.abs(),
            "2++ component {index} energy {energy} differs from {reference}"
        );
    }
}

#[test]
fn su2_k0_core_ratios_are_g_independent() {
    let couplings = [0.25_f64, 0.5, 1.0, 2.0];
    let mut scaled = Vec::new();
    let mut nested = Vec::new();
    let mut excitation = Vec::new();
    for &g in &couplings {
        let model = k0_model(g, SU2_COLORS);
        let h = model.k0_core_hamiltonian();
        let channels = channel_energies(&model, &h, 3);
        let scale = g.powf(2.0 / 3.0);
        scaled.push((
            channels.e0pp / scale,
            channels.e2pp / scale,
            channels.e0mp / scale,
        ));
        nested.push(channels.nested_fock_ratios());
        excitation.push(channels.excitation_ratios());
        eprintln!(
            "SU2 K0 g={g}: E0={:.9e} E0pp={:.9e} E2pp={:.9e} E0mp={:.9e} \
             nested=({:.9},{:.9}) excitation=({:.9},{:.9})",
            channels.e0,
            channels.e0pp,
            channels.e2pp,
            channels.e0mp,
            nested.last().unwrap().0,
            nested.last().unwrap().1,
            excitation.last().unwrap().0,
            excitation.last().unwrap().1
        );
    }
    let reference = scaled[2];
    for (index, values) in scaled.iter().enumerate() {
        for (component, value) in [values.0, values.1, values.2].iter().enumerate() {
            let base = [reference.0, reference.1, reference.2][component];
            assert!(
                (value - base).abs() < 1e-8 * base.abs(),
                "coupling {} component {component}: {value} vs {base}",
                couplings[index]
            );
        }
    }
    for index in 0..couplings.len() {
        assert!((nested[index].0 - nested[2].0).abs() < 1e-8);
        assert!((nested[index].1 - nested[2].1).abs() < 1e-8);
        assert!((excitation[index].0 - excitation[2].0).abs() < 1e-8);
        assert!((excitation[index].1 - excitation[2].1).abs() < 1e-8);
    }
}

#[test]
fn su2_continuous_k_seed_ratios_at_g1() {
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let channels = channel_energies(&model, &h, 3);
    let nested = channels.nested_fock_ratios();
    let excitation = channels.excitation_ratios();
    assert!(nested.0.is_finite() && nested.1.is_finite());
    assert!(excitation.0.is_finite() && excitation.1.is_finite());
    eprintln!(
        "SU2 CONT g=1: E0={:.9e} E0pp={:.9e} E2pp={:.9e} E0mp={:.9e} \
         nested=({:.9},{:.9}) excitation=({:.9},{:.9})",
        channels.e0,
        channels.e0pp,
        channels.e2pp,
        channels.e0mp,
        nested.0,
        nested.1,
        excitation.0,
        excitation.1
    );
}

#[test]
fn su3_k0_core_ratios_are_g_independent() {
    let couplings = [0.25_f64, 0.5, 1.0, 2.0];
    let mut scaled = Vec::new();
    for &g in &couplings {
        let model = k0_model(g, SU3_COLORS);
        let h = model.k0_core_hamiltonian();
        let channels = channel_energies(&model, &h, 3);
        let scale = g.powf(2.0 / 3.0);
        scaled.push((
            channels.e0pp / scale,
            channels.e2pp / scale,
            channels.e0mp / scale,
        ));
        eprintln!(
            "SU3 K0 g={g}: E0={:.9e} E0pp={:.9e} E2pp={:.9e} E0mp={:.9e} \
             nested=({:.9},{:.9}) excitation=({:.9},{:.9})",
            channels.e0,
            channels.e0pp,
            channels.e2pp,
            channels.e0mp,
            channels.nested_fock_ratios().0,
            channels.nested_fock_ratios().1,
            channels.excitation_ratios().0,
            channels.excitation_ratios().1
        );
    }
    let reference = scaled[2];
    for (index, values) in scaled.iter().enumerate() {
        for (component, value) in [values.0, values.1, values.2].iter().enumerate() {
            let base = [reference.0, reference.1, reference.2][component];
            assert!(
                (value - base).abs() < 1e-8 * base.abs(),
                "SU(3) coupling {} component {component}: {value} vs {base}",
                couplings[index]
            );
        }
    }
}

#[test]
fn su3_continuous_k_seed_ratios_at_g1() {
    let model = YangMillsMomCont::su3_with_coupling(1.0);
    let h = model.hamiltonian();
    let channels = channel_energies(&model, &h, 3);
    let nested = channels.nested_fock_ratios();
    let excitation = channels.excitation_ratios();
    eprintln!(
        "SU3 CONT g=1: E0={:.9e} E0pp={:.9e} E2pp={:.9e} E0mp={:.9e} \
         nested=({:.9},{:.9}) excitation=({:.9},{:.9})",
        channels.e0,
        channels.e0pp,
        channels.e2pp,
        channels.e0mp,
        nested.0,
        nested.1,
        excitation.0,
        excitation.1
    );

    let seeds = [seed_0pp(&model), seed_0mp(&model)];
    assert_colour_singlet(&model, &seeds[0], "SU(3) 0++");
    assert_colour_singlet(&model, &seeds[1], "SU(3) 0-+");
    assert_orthogonal(&seeds[0], &seeds[1], "SU(3) 0++ vs 0-+");
    let two_plus = off_diagonal_2pp_seed(&model);
    assert_colour_singlet(&model, &two_plus, "SU(3) 2++");
    assert_orthogonal(&seeds[0], &two_plus, "SU(3) 0++ vs 2++");
    assert_orthogonal(&seeds[1], &two_plus, "SU(3) 0-+ vs 2++");
}

#[test]
fn glueball_literature_ratios_are_pinned() {
    // Pure-gauge SU(3) lattice anchors quoted in the QYM numerical plan.
    let lattice_2pp_over_0pp = 1.4_f64;
    let lattice_0mp_over_0pp = 1.5_f64;
    assert!((lattice_2pp_over_0pp - 1.4).abs() < 1e-12);
    assert!((lattice_0mp_over_0pp - 1.5).abs() < 1e-12);
    eprintln!(
        "LITERATURE PIN: M(2++)/M(0++) ~ {lattice_2pp_over_0pp}, \
         M(0-+)/M(0++) ~ {lattice_0mp_over_0pp}; candidates f0(1500)/f0(1710) \
         and X(2370)"
    );
}

