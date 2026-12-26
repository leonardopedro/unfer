//! Continuous three-profile Weyl-gauge form, before residual Gauss reduction.
use fock_sirk::joint_sirk::{
    JointKrylovMethod, JointSirkOptions, JointSirkResult, hashimoto_unitary_shifts,
    joint_inner_product, solve_joint_sirk,
};
use fock_sirk::qym_certificate::weyl_matrix;
use fock_sirk::sm_defect::{AmplitudeIntervalTerms, amplitude_interval_terms};
use nalgebra::DMatrix;
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::yang_mills_momentum::{YangMillsMomCont, su2_diagonal_valley_potential};
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

struct Packet {
    entry: f64,
    packet_action: Coefficients,
}

struct Coefficients {
    profile_metric: [f64; 3],
    curl_norm_squared: [f64; 3],
    wall_12_13: [f64; 2],
}

impl Packet {
    fn hamiltonian(&self, g: f64) -> InnerExpr {
        self.hamiltonian_with_width(g, 1.0)
    }

    /// Width-scaled packet action: the physical field amplitudes are scaled by
    /// `width` relative to the unit-width Mehler reference (`q → width q`,
    /// `p → p / width`).  A kinetic term carries `1/width²`, a quadratic
    /// magnetic term `width²`, the cubic cross term `width³`, and each quartic
    /// wall `width⁴`.
    fn hamiltonian_with_width(&self, g: f64, width: f64) -> InnerExpr {
        let quadratures = std::array::from_fn(|mode| InnerExpr::coordinate(mode as u32));
        let momenta = std::array::from_fn(|mode| InnerExpr::momentum(mode as u32));
        self.hamiltonian_with_quadratures(g, width, &quadratures, &momenta)
    }

    fn hamiltonian_with_quadratures(
        &self,
        g: f64,
        width: f64,
        quadratures: &[InnerExpr; 3],
        momenta: &[InnerExpr; 3],
    ) -> InnerExpr {
        assert!(width > 0.0, "packet width must be positive");
        let coeff = &self.packet_action;
        let w2 = width * width;
        let mut terms = Vec::new();
        for mode in 0..3 {
            let q = quadratures[mode].clone();
            let p = momenta[mode].clone();
            terms.push(
                InnerExpr::Product(vec![p.clone(), p])
                    .scaled(C::from(0.5 / (coeff.profile_metric[mode] * w2))),
            );
            terms.push(
                InnerExpr::Product(vec![q.clone(), q])
                    .scaled(C::from(0.5 * coeff.curl_norm_squared[mode] * w2)),
            );
        }
        let triple = vec![
            quadratures[0].clone(),
            quadratures[1].clone(),
            quadratures[2].clone(),
        ];
        let mixed = self.entry * width * w2;
        terms.push(InnerExpr::Product(triple).scaled(C::from(g * mixed)));
        for (index, wall) in coeff.wall_12_13.iter().enumerate() {
            let other = (index + 1) as u32;
            let words = [
                quadratures[0].clone(),
                quadratures[0].clone(),
                quadratures[other as usize].clone(),
                quadratures[other as usize].clone(),
            ];
            terms.push(
                InnerExpr::Product(words.to_vec()).scaled(C::from(0.5 * g * g * wall * w2 * w2)),
            );
        }
        InnerExpr::Sum(terms)
    }
}

fn label(x: u32, y: u32, z: u32) -> JointOuterBasis {
    let inner = JointInnerBasis::new([(0, x), (1, y), (2, z)], []).unwrap();
    JointOuterBasis::bosonic([(inner, 1)]).unwrap()
}

fn seed(label: JointOuterBasis) -> NestedVector {
    NestedVector::from([(label, C::from(1.0))])
}

fn window(cutoff: u32) -> BTreeSet<JointOuterBasis> {
    let mut result = BTreeSet::new();
    for x in 0..=cutoff {
        for y in 0..=cutoff - x {
            for z in 0..=cutoff - x - y {
                result.insert(label(x, y, z));
            }
        }
    }
    result
}

/// Occupations whose three mode parities are all equal (all even or all odd)
/// and whose total degree is at most `cutoff`.  This sector is exactly
/// invariant under the packet Hamiltonian: the quadratic and quartic terms
/// preserve each mode parity and the cubic term flips all three together.
fn parity_window(cutoff: u32) -> BTreeSet<JointOuterBasis> {
    let mut result = BTreeSet::new();
    for x in 0..=cutoff {
        for y in 0..=cutoff - x {
            for z in 0..=cutoff - x - y {
                let px = x % 2;
                if y % 2 == px && z % 2 == px {
                    result.insert(label(x, y, z));
                }
            }
        }
    }
    result
}

fn reference_packet() -> Packet {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../docs/fixtures/qym_magnetic_packet.json")).unwrap();
    let coeff = &fixture["packet_action"];
    Packet {
        entry: fixture["entry_decimal"].as_str().unwrap().parse().unwrap(),
        packet_action: Coefficients {
            profile_metric: serde_json::from_value(coeff["profile_metric"].clone()).unwrap(),
            curl_norm_squared: serde_json::from_value(coeff["curl_norm_squared"].clone()).unwrap(),
            wall_12_13: serde_json::from_value(coeff["wall_12_13"].clone()).unwrap(),
        },
    }
}

fn occupied_matrix(h: &InnerExpr, labels: &[JointOuterBasis]) -> DMatrix<C> {
    let limits = ActionLimits::default();
    let mut dense = DMatrix::<C>::zeros(labels.len(), labels.len());
    for (j, input) in labels.iter().enumerate() {
        let image = h.d_gamma(&seed(input.clone()), limits).unwrap();
        for (i, output) in labels.iter().enumerate() {
            dense[(i, j)] = image.get(output).copied().unwrap_or_default();
        }
    }
    dense
}

#[test]
fn mixed_entry_and_occupied_packet_flow() {
    let packet = reference_packet();
    let initial = seed(label(0, 0, 0));
    let final_state = seed(label(1, 1, 1));
    let limits = ActionLimits::default();
    let empty = seed(JointOuterBasis::bosonic([]).unwrap());
    let coefficient = packet.entry;
    for g in [0.0, 1.0, -1.0, 4.0] {
        let h = packet.hamiltonian(g);
        let forward = joint_inner_product(&final_state, &h.d_gamma(&initial, limits).unwrap());
        let reverse = joint_inner_product(&initial, &h.d_gamma(&final_state, limits).unwrap());
        assert!((forward - g * coefficient).norm() < 1e-14);
        assert!((reverse - forward.conj()).norm() < 1e-14);
        assert!(h.d_gamma(&empty, limits).unwrap().is_empty());
    }
    let h = packet.hamiltonian(1.0);
    let t = 0.01;
    for cutoff in [3, 4] {
        let basis = window(cutoff);
        let labels: Vec<_> = basis.iter().cloned().collect();
        let dense = occupied_matrix(&h, &labels);
        assert!((&dense - dense.adjoint()).norm() < 1e-11);
        let reference = (dense * C::new(0.0, -t)).exp();
        let i = labels.iter().position(|v| *v == label(0, 0, 0)).unwrap();
        let p = reference[(i, i)].norm_sqr();
        for rank in [2, 3] {
            let options = JointSirkOptions {
                method: JointKrylovMethod::ShiftInvert {
                    relative_tolerance: 1e-13,
                    max_iterations: 100,
                },
                basis_window: Some(basis.clone()),
                ..JointSirkOptions::default()
            };
            let shifts = hashimoto_unitary_shifts(t, 4.0, 0.5, rank).unwrap();
            let result = solve_joint_sirk(&h, &initial, &shifts, &options).unwrap();
            assert_eq!(result.rank(), rank);
            let flow = result.reconstruct(&result.time_evolve(t).unwrap()).unwrap();
            let probability = joint_inner_product(&initial, &flow).norm_sqr();
            let max_tail = result
                .projected_action_tail_norms
                .iter()
                .copied()
                .fold(0.0, f64::max);
            assert!(max_tail > 0.0 && max_tail.is_finite());
            assert!((probability - p).abs() < 0.01);
            println!(
                "C={cutoff} m={rank} return={probability:.10} dense={p:.10} max_column_tail={max_tail:.8}"
            );
        }
    }
}

#[test]
fn global_colour_singlet_cubic_entry() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../docs/fixtures/qym_magnetic_packet.json")).unwrap();
    let k: f64 = fixture["entry_decimal"].as_str().unwrap().parse().unwrap();
    let expected: f64 = fixture["global_colour_packet"]["singlet_entry_at_g1"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let mut singlet = NestedVector::new();
    let mut words = Vec::new();
    // For each cyclic choice of a, the two orders of b,c carry opposite signs.
    for a in 0..3 {
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        for (j, l, sign) in [(b, c, 1.0), (c, b, -1.0)] {
            let modes = [a, 3 + j, 6 + l];
            let occupation = JointInnerBasis::new(modes.map(|mode| (mode, 1)), []).unwrap();
            let outer = JointOuterBasis::bosonic([(occupation, 1)]).unwrap();
            singlet.insert(outer, C::from(sign / 6_f64.sqrt()));
            words.push(
                InnerExpr::Product(modes.map(InnerExpr::coordinate).to_vec())
                    .scaled(C::from(k * sign)),
            );
        }
    }
    let initial = seed(label(0, 0, 0));
    let cubic = InnerExpr::Sum(words);
    let image = cubic.d_gamma(&initial, ActionLimits::default()).unwrap();
    let adjoint = cubic.d_gamma(&singlet, ActionLimits::default()).unwrap();
    assert_eq!(image.len(), 6);
    assert!((joint_inner_product(&singlet, &singlet) - 1.0).norm() < 1e-14);
    assert!((joint_inner_product(&singlet, &image) - expected).norm() < 1e-14);
    assert!((joint_inner_product(&initial, &adjoint) - expected).norm() < 1e-14);
}

/// The bounded target is kept fixed across ranks; the basis comes from the rational solver.
#[test]
fn fixed_shift_whole_window_resolvent_errors() {
    let h = reference_packet().hamiltonian(2.0);
    let basis = window(3);
    let labels: Vec<_> = basis.iter().cloned().collect();
    let dense = occupied_matrix(&h, &labels);
    let identity = DMatrix::<C>::identity(labels.len(), labels.len());
    let gamma = 4.0;
    let shifted = &dense + &identity * C::from(gamma);
    assert!(shifted.clone().cholesky().is_some());
    let positive = shifted.clone().try_inverse().unwrap();
    let complex = (&identity * C::from(gamma) + &dense * C::i())
        .try_inverse()
        .unwrap();
    let options = JointSirkOptions {
        basis_window: Some(basis),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 100,
        },
        ..JointSirkOptions::default()
    };
    let operator_norm = |a: DMatrix<C>| a.singular_values().max();
    let mut initial_tails = None;
    let mut previous_projection: Option<DMatrix<C>> = None;
    let mut previous_error = f64::INFINITY;
    let mut initial_positive_error = None;
    for rank in 1..=3 {
        let result = solve_joint_sirk(
            &h,
            &seed(label(0, 0, 0)),
            &vec![C::i() * gamma; rank],
            &options,
        )
        .unwrap();
        assert_eq!(result.rank(), rank);
        let v = DMatrix::from_fn(labels.len(), rank, |i, j| {
            result.orthonormal_basis[j]
                .get(&labels[i])
                .copied()
                .unwrap_or_default()
        });
        let p = &v * v.adjoint();
        let q = &identity - &p;
        if let Some(previous) = &previous_projection {
            assert!(operator_norm(&q * previous) < 1e-10);
        }
        let rhs = v.adjoint();
        let galerkin = &v * (&rhs * &shifted * &v).cholesky().unwrap().solve(&rhs);
        let estimated_edge = operator_norm(galerkin.clone());
        let positive_error = operator_norm(&positive - galerkin);
        let positive_budget = *initial_positive_error.get_or_insert(positive_error);
        let mass_upper = 1.0 / estimated_edge - gamma;
        let mass_lower = 1.0 / (estimated_edge + positive_budget) - gamma;
        let exact_mass = dense.clone().symmetric_eigen().eigenvalues.min();
        assert!(mass_lower > 0.0 && mass_lower <= exact_mass + 1e-10);
        assert!(exact_mass <= mass_upper + 1e-10);
        println!(
            "absolute finite mass={exact_mass:.8} rank={rank} bracket=[{mass_lower:.8},{mass_upper:.8}]"
        );
        assert!(positive_error <= previous_error + 1e-11);
        previous_error = positive_error;
        previous_projection = Some(p);

        let head = result.projected_resolvent.as_ref().unwrap();
        let head_error = operator_norm(head - &rhs * &complex * &v);
        let complex_error = operator_norm(&complex - &v * head * rhs);
        let tail_sum = operator_norm(&q * &complex) + operator_norm(&complex * &q);
        let initial = *initial_tails.get_or_insert(tail_sum);
        assert!(head_error < 1e-10);
        assert!(tail_sum <= initial + 1e-10);
        assert!(complex_error <= initial + head_error + 1e-10);
        println!(
            "g=2 cutoff=3 rank={rank} positive={positive_error:.9} complex={complex_error:.9} initial_tails={initial:.9} head={head_error:.2e}"
        );
    }
}

// ---------------------------------------------------------------------------
// YN2: cutoff/rank sweeps, paired amplitude responses, and Euclidean control
// ---------------------------------------------------------------------------

fn packet_seed() -> NestedVector {
    seed(label(0, 0, 0))
}

fn packet_shifts(t: f64, budget: f64, spacing: f64, m: usize) -> Vec<C> {
    hashimoto_unitary_shifts(t, budget * t, spacing * t, m).expect("valid Hashimoto shifts")
}

fn packet_solve(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    shifts: &[C],
    gram_tolerance: f64,
) -> JointSirkResult {
    let options = JointSirkOptions {
        basis_window: Some(window.clone()),
        method: JointKrylovMethod::ShiftInvert {
            relative_tolerance: 1e-13,
            max_iterations: 200,
        },
        gram_relative_tolerance: gram_tolerance,
        ..JointSirkOptions::default()
    };
    solve_joint_sirk(h, initial, shifts, &options).expect("packet SIRK solve")
}

fn packet_return(result: &JointSirkResult, initial: &NestedVector, t: f64) -> f64 {
    let state = result
        .reconstruct(&result.time_evolve(t).expect("finite time"))
        .expect("reconstruction");
    joint_inner_product(initial, &state).norm_sqr()
}

struct PacketWindow {
    index: BTreeMap<JointOuterBasis, usize>,
    matrix: DMatrix<C>,
}

impl PacketWindow {
    fn build(h: &InnerExpr, window: &BTreeSet<JointOuterBasis>) -> Self {
        let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
        let index: BTreeMap<JointOuterBasis, usize> = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect();
        let mut matrix = DMatrix::<C>::zeros(labels.len(), labels.len());
        for (j, basis) in labels.iter().enumerate() {
            let image = h
                .d_gamma(
                    &NestedVector::from([(basis.clone(), C::from(1.0))]),
                    ActionLimits::default(),
                )
                .expect("finite packet action");
            for (target, amplitude) in image {
                if let Some(&i) = index.get(&target) {
                    matrix[(i, j)] += amplitude;
                }
            }
        }
        Self { index, matrix }
    }

    fn seed_index(&self, initial: &NestedVector) -> usize {
        assert_eq!(initial.len(), 1);
        let (lbl, _) = initial.iter().next().unwrap();
        self.index[lbl]
    }

    fn reference_return(&self, initial: &NestedVector, t: f64) -> f64 {
        let j = self.seed_index(initial);
        let evolved = (self.matrix.clone() * C::new(0.0, -t)).exp();
        let (_, amp) = initial.iter().next().unwrap();
        (evolved[(j, j)] * amp * amp.conj()).norm_sqr()
    }

    fn amplitude_gap(&self, result: &JointSirkResult, initial: &NestedVector, t: f64) -> f64 {
        let j = self.seed_index(initial);
        let evolved = (self.matrix.clone() * C::new(0.0, -t)).exp();
        let exact_amp = evolved[(j, j)];
        let state = result
            .reconstruct(&result.time_evolve(t).expect("finite time"))
            .expect("reconstruction");
        let sirk_amp = joint_inner_product(initial, &state);
        (exact_amp - sirk_amp).norm()
    }
}

struct ResponseCell {
    p_sirk: f64,
    p_exact: f64,
    interval: AmplitudeIntervalTerms,
    amplitude_gap: f64,
}

fn packet_response_cell(
    h: &InnerExpr,
    initial: &NestedVector,
    window: &BTreeSet<JointOuterBasis>,
    shifts: &[C],
    t: f64,
) -> ResponseCell {
    let result = packet_solve(h, initial, window, shifts, 1e-13);
    let interval = amplitude_interval_terms(
        &result.orthonormal_basis,
        &result.orthonormal_images,
        &result.function_generator,
        initial,
        t,
        &result.shift_solve_error_bounds,
        result.neumann_shift_margin,
    );
    let reference = PacketWindow::build(h, window);
    ResponseCell {
        p_sirk: packet_return(&result, initial, t),
        p_exact: reference.reference_return(initial, t),
        amplitude_gap: reference.amplitude_gap(&result, initial, t),
        interval,
    }
}

#[test]
fn cutoff_tail_decay_and_rank_convergence() {
    let packet = reference_packet();
    let initial = packet_seed();
    let t = 0.05;
    let h = packet.hamiltonian(1.0);

    // (a) Cutoff sweep at fixed rank: the full-action tail outside the parity
    // window shrinks as the window grows.
    let cutoffs = [2u32, 4, 6, 8];
    let shifts = packet_shifts(t, 60.0, 5.0, 2);
    let mut tails = Vec::new();
    for &cutoff in &cutoffs {
        let window = parity_window(cutoff);
        let result = packet_solve(&h, &initial, &window, &shifts, 1e-13);
        let tail = result
            .projected_action_tail_norms
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        tails.push(tail);
        eprintln!(
            "NOTE cutoff={cutoff} states={} max_tail={tail:.6e}",
            window.len()
        );
    }
    assert!(
        tails.windows(2).all(|w| w[1] < w[0]),
        "packet action tail must decay with cutoff: {tails:?}"
    );

    // (b) Fixed-window rank sweep m = 2..8: the inside-window return
    // probability approaches the exact dense evolution as rank grows.
    let window = parity_window(8);
    let reference = PacketWindow::build(&h, &window);
    let exact = reference.reference_return(&initial, t);
    let mut errors = Vec::new();
    for m in 2..=8usize {
        let shifts = packet_shifts(t, 80.0, 5.0, m);
        let result = packet_solve(&h, &initial, &window, &shifts, 1e-13);
        let p = packet_return(&result, &initial, t);
        let err = (p - exact).abs();
        errors.push(err);
        eprintln!(
            "NOTE rank={m} actual_rank={} return={p:.12} exact={exact:.12} err={err:.3e}",
            result.rank()
        );
    }
    assert!(
        errors.last().copied().unwrap() < 1e-3,
        "rank 8 must resolve the return probability to 1e-3: {errors:?}"
    );
    assert!(
        errors[4] < errors[0] && errors[5] < errors[1],
        "Krylov error must fall as rank grows: {errors:?}"
    );
}

#[test]
fn coupling_and_width_responses_are_certified() {
    let packet = reference_packet();
    let initial = packet_seed();
    let t = 0.05;
    let window = parity_window(12);
    let shifts = packet_shifts(t, 100.0, 5.0, 8);

    let cell = |g: f64, width: f64| {
        packet_response_cell(
            &packet.hamiltonian_with_width(g, width),
            &initial,
            &window,
            &shifts,
            t,
        )
    };
    let base = cell(1.0, 1.0);
    let null = cell(1.0, 1.0);
    let coupled = cell(5.0, 1.0);
    let spread = cell(1.0, 0.8);

    for (name, cell) in [
        ("base", &base),
        ("null", &null),
        ("coupled", &coupled),
        ("spread", &spread),
    ] {
        eprintln!(
            "NOTE {name} p_sirk={:.12} p_exact={:.12} amp_gap={:.3e} amp_hi={:.3e} prob_hi={:.3e}",
            cell.p_sirk,
            cell.p_exact,
            cell.amplitude_gap,
            cell.interval.amplitude_bound.hi,
            cell.interval.probability_bound.hi
        );
        assert!(
            cell.interval.amplitude_bound.hi >= cell.amplitude_gap,
            "{name}: amplitude interval must dominate the measured gap"
        );
    }
    let charge = |a: &ResponseCell, b: &ResponseCell| {
        a.interval.probability_bound.hi + b.interval.probability_bound.hi
    };
    let span = |a: &ResponseCell, b: &ResponseCell| {
        let measured = b.p_sirk - a.p_sirk;
        let c = charge(a, b);
        (measured - c, measured + c)
    };

    let (null_lo, null_hi) = span(&base, &null);
    assert!(
        null_lo <= 0.0 && null_hi >= 0.0,
        "identical-cell null interval [{null_lo:e},{null_hi:e}] must contain 0"
    );

    let (g_lo, g_hi) = span(&base, &coupled);
    let g_exact = coupled.p_exact - base.p_exact;
    assert!(
        g_lo <= g_exact && g_exact <= g_hi,
        "g response [{g_lo:e},{g_hi:e}] must contain exact {g_exact:e}"
    );
    assert!(
        g_lo > 0.0 || g_hi < 0.0,
        "g response interval [{g_lo:e},{g_hi:e}] must exclude 0 (exact {g_exact:e})"
    );

    let (w_lo, w_hi) = span(&base, &spread);
    let w_exact = spread.p_exact - base.p_exact;
    assert!(
        w_lo <= w_exact && w_exact <= w_hi,
        "width response [{w_lo:e},{w_hi:e}] must contain exact {w_exact:e}"
    );
    assert!(
        w_lo > 0.0 || w_hi < 0.0,
        "width response interval [{w_lo:e},{w_hi:e}] must exclude 0 (exact {w_exact:e})"
    );
}

#[test]
fn change_of_basis_diagonal_phase_is_a_null() {
    let packet = reference_packet();
    let t = 0.05;
    let initial = packet_seed();
    let window = parity_window(8);
    let shifts = packet_shifts(t, 60.0, 5.0, 6);
    let g = 1.0;
    let theta: [f64; 3] = [0.0, 0.3, -0.45];

    let h = packet.hamiltonian(g);
    let transported = {
        let mut q = Vec::new();
        let mut p = Vec::new();
        for (mode, &angle) in theta.iter().enumerate() {
            let (sin, cos) = angle.sin_cos();
            let qm = InnerExpr::coordinate(mode as u32);
            let pm = InnerExpr::momentum(mode as u32);
            q.push(InnerExpr::Sum(vec![
                qm.clone().scaled(C::from(cos)),
                pm.clone().scaled(C::from(2.0 * sin)),
            ]));
            p.push(InnerExpr::Sum(vec![
                pm.scaled(C::from(cos)),
                qm.scaled(C::from(-0.5 * sin)),
            ]));
        }
        let q: [InnerExpr; 3] = q.try_into().unwrap();
        let p: [InnerExpr; 3] = p.try_into().unwrap();
        packet.hamiltonian_with_quadratures(g, 1.0, &q, &p)
    };
    let base_ref = PacketWindow::build(&h, &window);
    let transported_ref = PacketWindow::build(&transported, &window);
    let matrix_gap = (&base_ref.matrix - &transported_ref.matrix).norm();
    assert!(
        matrix_gap > 1e-4,
        "the transported packet operator must change: {matrix_gap}"
    );

    // The diagonal phase fixes the vacuum seed (`theta·n = 0`).
    let transported_seed = initial.clone();
    let base = packet_response_cell(&h, &initial, &window, &shifts, t);
    let transported = packet_response_cell(&transported, &transported_seed, &window, &shifts, t);
    assert!(
        (base.p_exact - transported.p_exact).abs() < 1e-12,
        "the exact change-of-basis response must vanish: {} vs {}",
        base.p_exact,
        transported.p_exact
    );
    let charge = base.interval.probability_bound.hi + transported.interval.probability_bound.hi;
    let measured = transported.p_sirk - base.p_sirk;
    assert!(
        measured.abs() <= charge,
        "compressed change-of-basis response {measured} must be covered by {charge}"
    );
}

#[test]
fn real_shift_euclidean_contraction_on_cutoff_one_window() {
    let packet = reference_packet();
    let h = packet.hamiltonian(1.0);
    let window = window(1);
    let reference = PacketWindow::build(&h, &window);
    let j = reference.seed_index(&packet_seed());
    // The finite compression is a principal submatrix of the positive
    // sum-of-squares Hamiltonian, so it is Hermitian and positive semidefinite.
    assert!(
        (&reference.matrix - reference.matrix.adjoint()).norm() < 1e-11,
        "cutoff-1 packet matrix must be Hermitian"
    );
    let min_eig = reference.matrix.clone().symmetric_eigen().eigenvalues.min();
    assert!(
        min_eig > -1e-10,
        "cutoff-1 packet matrix must be positive semidefinite, min eig {min_eig}"
    );
    let mut previous = 1.0_f64;
    for &tau in &[0.1_f64, 0.5, 1.0] {
        let evolved = (reference.matrix.clone() * C::new(-tau, 0.0)).exp();
        let norm = evolved.column(j).norm();
        assert!(
            norm <= 1.0 + 1e-12 && norm < previous + 1e-12,
            "Euclidean contraction failed at tau={tau}: {norm} vs previous {previous}"
        );
        previous = norm;
        eprintln!("NOTE tau={tau} norm={norm:.12}");
    }
    assert!(previous < 1.0);
}

#[test]
fn continuous_fibre_parity_window_and_simon_valley() {
    // YN3/YN6: SU(2) 12-coordinate continuous-momentum fibre, exact even-total-k /
    // even-total-A window of total Hermite degree <= 2 (vacuum, 12 single pair
    // excitations, 3 odd k pairs, and 36 odd A pairs).
    let window = YangMillsMomCont::window_labels(2);
    assert_eq!(window.len(), 52);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let dense = |g: f64| {
        let h = YangMillsMomCont::with_coupling(g).hamiltonian();
        occupied_matrix(&h, &labels)
    };
    let free = dense(0.0);
    let weak = dense(0.1);
    let strong = dense(0.2);
    let identity = DMatrix::<C>::identity(labels.len(), labels.len());

    // The quartic difference is a sum of squares of Hermitian operators.
    let quartic = (&strong - &free) * C::from(25.0);
    let quartic_sym = (&quartic + quartic.adjoint()) * C::from(0.5);
    let quartic_min = quartic_sym.clone().symmetric_eigen().eigenvalues.min();
    assert!(
        quartic_min > -1e-9,
        "nonabelian quartic wall must be positive semidefinite, min {quartic_min}"
    );
    assert!((&free - free.adjoint()).norm() < 1e-10);

    // Simon-valley stabilization: the free-Maxwell window ground is lifted by
    // the nonabelian quartic term and rises quadratically in g.
    let min_eig = |m: &DMatrix<C>| m.clone().symmetric_eigen().eigenvalues.min();
    let e_free = min_eig(&free);
    let e_weak = min_eig(&weak);
    let e_strong = min_eig(&strong);
    assert!(
        e_weak > e_free && e_strong > e_weak,
        "nonabelian wall must lift the free-Maxwell ground: {e_free}, {e_weak}, {e_strong}"
    );
    let ratio = (e_strong - e_free) / (e_weak - e_free);
    assert!(
        (ratio - 4.0).abs() < 0.05,
        "g² lift scaling expected 4, got {ratio}"
    );

    // Closed-form diagonal valley: the Cartan ray b = c = 0 with k along the
    // 0-axis remains flat, while a non-Cartan diagonal amplitude is lifted.
    assert_eq!(
        su2_diagonal_valley_potential(2.0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        0.0
    );
    let flat = su2_diagonal_valley_potential(0.0, [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]);
    let lifted = su2_diagonal_valley_potential(2.0, [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]);
    assert!(lifted > flat + 1e-12);
    let _ = identity;
}

/// Two transverse, colour-complete profiles in the chart standardized to unit variance.
#[test]
fn transverse_gauss_trial_and_longitudinal_extension() {
    use std::f64::consts::PI;
    let initial = seed(label(0, 0, 0));
    let empty = seed(JointOuterBasis::bosonic([]).unwrap());
    let limits = ActionLimits::default();
    let metric = 1.0 / (2.0 * PI * 2_f64.powf(1.5));
    let curl = 5.0 * PI * metric;
    let wall = 5.0 / (512.0 * PI * PI);
    for length in [1_f64, 2.0, 4.0, 8.0] {
        let q = |j| InnerExpr::coordinate(j).scaled(C::from(1.0 / length));
        let p = |j| InnerExpr::momentum(j).scaled(C::from(length));
        let sq = |v: InnerExpr| InnerExpr::Product(vec![v.clone(), v]);
        for g in [0.0, 2.0] {
            let mut terms = Vec::new();
            for j in 0..6 {
                terms.push(sq(p(j)).scaled(C::from(0.5 / (metric * length.powi(3)))));
                terms.push(sq(q(j)).scaled(C::from(0.5 * curl * length)));
            }
            for a in 0..3 {
                let b = (a + 1) % 3;
                let c = (a + 2) % 3;
                let wedge = InnerExpr::Sum(vec![
                    InnerExpr::Product(vec![q(b), q(3 + c)]),
                    InnerExpr::Product(vec![q(c), q(3 + b)]).scaled(C::from(-1.0)),
                ]);
                terms.push(sq(wedge).scaled(C::from(0.5 * g * g * wall * length.powi(3))));
            }
            let h = InnerExpr::Sum(terms);
            let image = h.d_gamma(&initial, limits).unwrap();
            let energy = joint_inner_product(&initial, &image);
            let expected = (6.0 / (8.0 * metric) + 3.0 * curl + 3.0 * g * g * wall) / length;
            assert!((energy - expected).norm() < 1e-12);
            assert!(h.d_gamma(&empty, limits).unwrap().is_empty());
        }

        // For the gauge parameter w T¹ both transverse colour rows rotate with this overlap.
        let mut rotations = Vec::new();
        for base in [0, 3] {
            rotations.push(InnerExpr::Product(vec![q(base + 2), p(base + 1)]));
            rotations
                .push(InnerExpr::Product(vec![q(base + 1), p(base + 2)]).scaled(C::from(-1.0)));
        }
        let rotation = InnerExpr::Sum(rotations).scaled(C::from(2.0 * (2_f64 / 3.0).powf(2.5)));
        let projected = rotation.d_gamma(&initial, limits).unwrap();
        assert!(joint_inner_product(&projected, &projected).norm() < 1e-24);
        // The added profile is (grad w)(x/L) T¹. Its raw coefficient translates by 1/L.
        let enlarged = InnerExpr::Sum(vec![rotation, p(6).scaled(C::from(1.0 / length))]);
        let image = enlarged.d_gamma(&initial, limits).unwrap();
        assert!((joint_inner_product(&image, &image) - 0.25).norm() < 1e-14);
    }
}

// ---------------------------------------------------------------------------
// YN9: bind the QYM rank-2 signed Duhamel fixture to the live Weyl cell.
// ---------------------------------------------------------------------------

fn qym_parse_rat(text: &str) -> f64 {
    if let Some((a, b)) = text.split_once('/') {
        a.trim().parse::<f64>().expect("rational numerator")
            / b.trim().parse::<f64>().expect("rational denominator")
    } else {
        text.trim().parse::<f64>().expect("rational scalar")
    }
}

fn qym_ceil10(value: f64) -> f64 {
    (value * 1.0e10).ceil() / 1.0e10
}

fn qym_floor10(value: f64) -> f64 {
    (value * 1.0e10).floor() / 1.0e10
}

fn qym_abs_ceil10(value: C) -> f64 {
    qym_ceil10((value.re * value.re + value.im * value.im).sqrt())
}

fn qym_close(name: &str, got: f64, expected: f64, tol: f64) {
    assert!(
        (got - expected).abs() <= tol,
        "{name}: got {got:.15e}, fixture {expected:.15e}, diff {:.3e} > {tol:.1e}",
        (got - expected).abs()
    );
}

#[test]
fn qym_rank2_amplitude_bound_fixture_binds_live_weyl_cell() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../docs/fixtures/qym_rank2_amplitude_bound.json"
    ))
    .expect("QYM rank2 fixture is valid JSON");
    assert_eq!(
        record["schema"].as_str(),
        Some("qym-rank2-amplitude-bound/v1")
    );
    assert_eq!(record["orthogonality_defect"].as_str(), Some("0"));
    assert_eq!(record["leakage"].as_str(), Some("0"));

    // Live 6-state Weyl cell `n0 + n1 <= 2` at g = 1/2, reordered exactly as
    // the `.cdb` record: `order = [0, 1, 3, 2, 4, 5]`.
    let base = weyl_matrix(0.5, 2);
    assert_eq!(base.nrows(), 6);
    let order = [0usize, 1, 3, 2, 4, 5];
    let hfull = DMatrix::from_fn(6, 6, |i, j| base[(order[i], order[j])]);
    let hwin = DMatrix::from_fn(3, 3, |i, j| hfull[(i, j)]);

    let t = qym_parse_rat(record["t"].as_str().expect("t string"));
    qym_close("t", t, 0.01, 1e-15);
    let degree = record["taylor_degree"].as_u64().expect("degree") as usize;
    let steps = record["replacement_steps"].as_u64().expect("steps") as usize;
    assert_eq!(degree, 14);
    assert_eq!(steps, 32);
    let shift_b = 2.0_f64;
    let shift_a = 4.0_f64;
    let g_shift = qym_parse_rat(
        record["shift_norm_upper"]
            .as_str()
            .expect("shift norm upper"),
    );
    qym_close("shift_norm_upper", g_shift, 21.0, 1e-15);

    let eye2 = DMatrix::<C>::identity(2, 2);
    let eye3 = DMatrix::<C>::identity(3, 3);
    let i_scalar = C::new(0.0, 1.0);
    let ra = (hwin.clone() * i_scalar + eye3.clone() * C::new(shift_a, 0.0))
        .try_inverse()
        .expect("Ra invertible");
    let rb = (hwin.clone() * i_scalar + eye3.clone() * C::new(shift_b, 0.0))
        .try_inverse()
        .expect("Rb invertible");
    let mut seed3 = DMatrix::<C>::zeros(3, 1);
    seed3[(0, 0)] = C::new(1.0, 0.0);
    let v1 = &ra * &seed3;
    let mut vmat = DMatrix::<C>::zeros(3, 2);
    vmat[(0, 0)] = C::new(1.0, 0.0);
    for r in 0..3 {
        vmat[(r, 1)] = v1[r];
    }
    let mut vfull = DMatrix::<C>::zeros(6, 2);
    for r in 0..3 {
        for col in 0..2 {
            vfull[(r, col)] = vmat[(r, col)];
        }
    }
    let w2 = vmat.adjoint() * vmat.clone();
    let dual = w2.clone().try_inverse().expect("W2 invertible") * vmat.adjoint();
    let orthogonality = (&dual * &vmat - &eye2).norm();
    assert!(
        orthogonality < 1e-12,
        "live orthogonality defect {orthogonality:e}"
    );
    let cvec = DMatrix::<C>::from_column_slice(2, 1, &[C::new(1.0, 0.0), C::new(0.0, 0.0)]);
    let leakage = (&vmat * &cvec - &seed3).norm();
    assert!(leakage < 1e-12, "live seed leakage {leakage:e}");
    let b = dual * rb.clone() * vmat.clone();
    let b_inv = b.try_inverse().expect("B invertible");
    let g = eye2.clone() * C::new(shift_b, 0.0) - b_inv.clone();
    let l = rb * vmat.clone() * b_inv - vmat.clone();
    let d = (vfull.clone() * g.clone()) * i_scalar - hfull.clone() * vfull.clone();
    let m = vfull.transpose() * d.clone();

    let mut tay = vec![eye2.clone()];
    for j in 1..degree {
        let next = tay[j - 1].clone() * g.clone() * C::new(1.0 / j as f64, 0.0);
        tay.push(next);
    }
    let mut shift = vec![DMatrix::<C>::zeros(2, 2); degree];
    for kk in 0..degree {
        let mut binom = 1.0_f64;
        for j in 0..=kk {
            if j > 0 {
                binom = binom * (kk - j + 1) as f64 / j as f64;
            }
            let coeff = binom * (-1.0_f64).powi(j as i32) * t.powi((kk - j) as i32);
            shift[j] = shift[j].clone() + tay[kk].clone() * C::new(coeff, 0.0);
        }
    }
    let mut s_val = C::new(0.0, 0.0);
    let mut poly = vec![C::new(0.0, 0.0); 2 * degree - 1];
    for j in 0..degree {
        let left = (shift[j].clone() * cvec.clone()).transpose();
        for i in 0..degree {
            let right = tay[i].clone() * cvec.clone();
            let scalar = (left.clone() * m.clone() * right)[(0, 0)];
            let weight = t.powi((j + i + 1) as i32) / (j + i + 1) as f64;
            s_val += scalar * weight;
            poly[j + i] += scalar;
        }
    }
    let mut sq = vec![C::new(0.0, 0.0); 2 * poly.len() - 1];
    for a in 0..poly.len() {
        for b in 0..poly.len() {
            sq[a + b] += poly[a] * poly[b].conj();
        }
    }
    let u_sum: f64 = sq
        .iter()
        .enumerate()
        .map(|(mm, z)| z.re * t.powi((mm + 1) as i32) / (mm + 1) as f64)
        .sum();
    let u_bound = qym_ceil10(u_sum.max(0.0).sqrt());
    let mut factorial = 1.0_f64;
    for k in 2..=degree {
        factorial *= k as f64;
    }
    let rho = 1.0 / (1.0 - t * g_shift);
    let exp_tail = (t * g_shift).powi(degree as i32) / factorial * rho;
    let nv = (&vfull.adjoint() * &vfull).trace().re.max(0.0).sqrt();
    let dh_d = d.adjoint() * d.clone();
    let nd = dh_d.trace().re.max(0.0).sqrt();
    let overlap_tail = qym_ceil10(2.0 * nv * nd * t * exp_tail);
    let mut q = vec![C::new(0.0, 0.0); 2 * degree - 1];
    for i in 0..degree {
        let ci = tay[i].clone() * cvec.clone();
        for j in 0..degree {
            let cj = tay[j].clone() * cvec.clone();
            q[i + j] += (ci.adjoint() * dh_d.clone() * cj)[(0, 0)];
        }
    }
    let hstep = t / steps as f64;
    let mut cells = Vec::new();
    for nn in 0..steps {
        let smax = (nn + 1) as f64 * hstep;
        let q_bound: f64 = q
            .iter()
            .enumerate()
            .map(|(mm, z)| qym_ceil10((z.re * z.re + z.im * z.im).sqrt()) * smax.powi(mm as i32))
            .sum();
        let cell_val =
            q_bound.max(0.0).sqrt() + nd * (smax * g_shift).powi(degree as i32) / factorial * rho;
        cells.push(cell_val);
    }
    let mut r_sum = 0.0_f64;
    for nn in 0..steps {
        let tail_sum: f64 = cells[0..(steps - nn)].iter().sum();
        r_sum += cells[nn] * tail_sum;
    }
    let r_bound = qym_ceil10(hstep * hstep * r_sum);
    let charge = qym_abs_ceil10(s_val) + overlap_tail + r_bound;
    let mut a_mat = DMatrix::<C>::zeros(2, 2);
    for j in 0..degree {
        a_mat += tay[j].clone() * C::new(t.powi(j as i32), 0.0);
    }
    let a_val = (cvec.adjoint() * w2.clone() * a_mat * cvec.clone())[(0, 0)];
    let amod = (a_val.re * a_val.re + a_val.im * a_val.im).sqrt();
    let state_charge = 23.0 / 10.0 * t + 177.0 / 10.0 * g_shift * t * t / 2.0;
    let lo = qym_floor10((amod - charge).powi(2));
    let hi = qym_ceil10((amod + charge).powi(2));
    let neumann_margin = ((eye2.clone() * C::new(shift_b, 0.0) - g.clone()).adjoint()
        * (eye2 * C::new(shift_b, 0.0) - g))
        .trace()
        .re
        .max(0.0)
        .sqrt()
        * 2.0_f64.sqrt()
        * 1.0e-12;
    let _ = &l;

    // Bind every rational and floating field of the record to the live cell.
    qym_close(
        "signed_overlap_re",
        s_val.re,
        record["signed_overlap_re"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "signed_overlap_im",
        s_val.im,
        record["signed_overlap_im"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "signed_overlap_upper",
        qym_abs_ceil10(s_val),
        qym_parse_rat(record["signed_overlap_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "unsigned_overlap_upper",
        u_bound,
        qym_parse_rat(record["unsigned_overlap_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "overlap_taylor_tail",
        overlap_tail,
        qym_parse_rat(record["overlap_taylor_tail"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "replacement_upper",
        r_bound,
        qym_parse_rat(record["replacement_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "amplitude_charge",
        charge,
        qym_parse_rat(record["amplitude_charge"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "state_norm_charge",
        state_charge,
        qym_parse_rat(record["state_norm_charge"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "neumann_shift_margin",
        neumann_margin,
        record["neumann_shift_margin"].as_f64().unwrap(),
        1e-18,
    );
    qym_close(
        "compressed_amplitude_re",
        a_val.re,
        record["compressed_amplitude_re"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "compressed_amplitude_im",
        a_val.im,
        record["compressed_amplitude_im"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "compressed_return",
        amod * amod,
        record["compressed_return"].as_f64().unwrap(),
        1e-12,
    );
    let interval = record["return_interval"].as_array().unwrap();
    assert_eq!(interval.len(), 2);
    let lo_fix = qym_parse_rat(interval[0].as_str().unwrap());
    let hi_fix = qym_parse_rat(interval[1].as_str().unwrap());
    qym_close("return_interval_lo", lo, lo_fix, 2e-8);
    qym_close("return_interval_hi", hi, hi_fix, 2e-8);
    assert!(
        lo_fix < amod * amod && amod * amod < hi_fix,
        "compressed return {} outside fixture interval [{lo_fix}, {hi_fix}]",
        amod * amod
    );
    let fixed_cells = record["replacement_cells"].as_array().unwrap();
    assert_eq!(fixed_cells.len(), steps);
    for (n, (got, fixed)) in cells.iter().zip(fixed_cells).enumerate() {
        qym_close(
            &format!("replacement_cells[{n}]"),
            *got,
            fixed.as_f64().unwrap(),
            5e-8,
        );
    }
    eprintln!(
        "QYM_RANK2_BIND: charge={charge:.12e} interval=[{lo_fix}, {hi_fix}] \
         bound=[{lo}, {hi}] A=({:.9},{:.9})",
        a_val.re, a_val.im
    );
}

fn qym_occ_label(occ: &[u32; 12]) -> JointOuterBasis {
    let inner = JointInnerBasis::new(
        occ.iter()
            .enumerate()
            .map(|(mode, &n)| (mode as u32, n)),
        [],
    )
    .expect("valid 12-mode occupation label");
    JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic outer label")
}

fn qym_pair_occ(mode: usize) -> [u32; 12] {
    let mut occ = [0u32; 12];
    occ[mode] = 2;
    occ
}

#[test]
fn qym_rank2_amplitude_bound_fixture_binds_live_continuous_cell() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../docs/fixtures/qym_rank2_amplitude_bound_cont.json"
    ))
    .expect("QYM continuous rank2 fixture is valid JSON");
    assert_eq!(
        record["schema"].as_str(),
        Some("qym-rank2-amplitude-bound/v1")
    );
    assert_eq!(record["orthogonality_defect"].as_str(), Some("0"));
    assert_eq!(record["leakage"].as_str(), Some("0"));

    // Live untruncated continuous SU(2) 12-coordinate YangMillsMomCont(g=1)
    // on the two-state window [vacuum, k0^2].  H is quartic, so H|window>
    // has finite support (degree <= 6); its full columns are kept with no
    // cell truncation.
    let win = [
        qym_occ_label(&[0u32; 12]),
        qym_occ_label(&qym_pair_occ(0)),
    ];
    let model = YangMillsMomCont::with_coupling(1.0);
    let h = model.hamiltonian();
    let limits = ActionLimits::default();
    let hcols = [
        h.d_gamma(&seed(win[0].clone()), limits).expect("H|vacuum>"),
        h.d_gamma(&seed(win[1].clone()), limits).expect("H|k0^2>"),
    ];
    let hwin = DMatrix::from_fn(2, 2, |i, j| {
        hcols[j].get(&win[i]).copied().unwrap_or_default()
    });

    let t = qym_parse_rat(record["t"].as_str().expect("t string"));
    qym_close("t", t, 0.001, 1e-15);
    let degree = record["taylor_degree"].as_u64().expect("degree") as usize;
    let steps = record["replacement_steps"].as_u64().expect("steps") as usize;
    assert_eq!(degree, 14);
    assert_eq!(steps, 32);
    let shift_b = 2.0_f64;
    let shift_a = 4.0_f64;
    let g_shift = qym_parse_rat(
        record["shift_norm_upper"]
            .as_str()
            .expect("shift norm upper"),
    );

    let eye2 = DMatrix::<C>::identity(2, 2);
    let i_scalar = C::new(0.0, 1.0);
    let ra = (hwin.clone() * i_scalar + eye2.clone() * C::new(shift_a, 0.0))
        .try_inverse()
        .expect("Ra invertible");
    let rb = (hwin.clone() * i_scalar + eye2.clone() * C::new(shift_b, 0.0))
        .try_inverse()
        .expect("Rb invertible");
    let mut seed2 = DMatrix::<C>::zeros(2, 1);
    seed2[(0, 0)] = C::new(1.0, 0.0);
    let v1 = &ra * &seed2;
    let mut vmat = DMatrix::<C>::zeros(2, 2);
    vmat[(0, 0)] = C::new(1.0, 0.0);
    for r in 0..2 {
        vmat[(r, 1)] = v1[r];
    }
    let w2 = vmat.adjoint() * vmat.clone();
    let dual = w2.clone().try_inverse().expect("W2 invertible") * vmat.adjoint();
    let orthogonality = (&dual * &vmat - &eye2).norm();
    assert!(
        orthogonality < 1e-12,
        "live orthogonality defect {orthogonality:e}"
    );
    let cvec = DMatrix::<C>::from_column_slice(2, 1, &[C::new(1.0, 0.0), C::new(0.0, 0.0)]);
    let leakage = (&vmat * &cvec - &seed2).norm();
    assert!(leakage < 1e-12, "live seed leakage {leakage:e}");
    let b = dual * rb.clone() * vmat.clone();
    let b_inv = b.try_inverse().expect("B invertible");
    let g = eye2.clone() * C::new(shift_b, 0.0) - b_inv.clone();
    let l = rb * vmat.clone() * b_inv - vmat.clone();
    let dissipation = (g.adjoint() * &w2 + &w2 * &g
        + (&l.adjoint() * &l) * C::new(2.0 * shift_b, 0.0))
        .norm();
    assert!(dissipation < 1e-10, "live dissipation {dissipation:e}");
    // Exact untruncated defect columns D_k = i (V G)_k - sum_r V[r,k] H|window_r>.
    let mut dcols: [BTreeMap<JointOuterBasis, C>; 2] = [BTreeMap::new(), BTreeMap::new()];
    for col in 0..2 {
        for r in 0..2 {
            let vcoef = vmat[(r, col)];
            if vcoef.norm() == 0.0 {
                continue;
            }
            for (occ, val) in &hcols[r] {
                *dcols[col].entry(occ.clone()).or_insert(C::new(0.0, 0.0)) -= vcoef * val;
            }
        }
        for r in 0..2 {
            let mut vg = C::new(0.0, 0.0);
            for l in 0..2 {
                vg += vmat[(r, l)] * g[(l, col)];
            }
            *dcols[col].entry(win[r].clone()).or_insert(C::new(0.0, 0.0)) +=
                i_scalar * vg;
        }
    }
    let dtop = DMatrix::from_fn(2, 2, |i, j| {
        dcols[j].get(&win[i]).copied().unwrap_or_default()
    });
    let defect_h = (vmat.adjoint() * dtop.clone()).norm();
    let defect_t = (vmat.transpose() * dtop.clone()).norm();
    assert!(
        defect_h < 1e-10 && defect_t < 1e-10,
        "live defect orthogonality {defect_h:e} {defect_t:e}"
    );
    let m = vmat.transpose() * dtop;
    let dhd = DMatrix::from_fn(2, 2, |i, j| {
        let mut sum = C::new(0.0, 0.0);
        for (occ, val) in &dcols[i] {
            if let Some(other) = dcols[j].get(occ) {
                sum += val.conj() * other;
            }
        }
        sum
    });

    let n_g = (g.adjoint() * g.clone()).trace().re.max(0.0).sqrt();
    let shifted = eye2.clone() * C::new(shift_b, 0.0) - g.clone();
    let n_sh = (shifted.adjoint() * shifted).trace().re.max(0.0).sqrt();
    let expected_shift_bound = n_g.max(n_sh).ceil() + 1.0;
    qym_close(
        "shift_norm_upper",
        g_shift,
        expected_shift_bound,
        1e-12,
    );
    assert!(t * g_shift < 1.0, "t*shift_norm_upper must be below 1");

    let mut tay = vec![eye2.clone()];
    for j in 1..degree {
        let next = tay[j - 1].clone() * g.clone() * C::new(1.0 / j as f64, 0.0);
        tay.push(next);
    }
    let mut shift = vec![DMatrix::<C>::zeros(2, 2); degree];
    for kk in 0..degree {
        let mut binom = 1.0_f64;
        for j in 0..=kk {
            if j > 0 {
                binom = binom * (kk - j + 1) as f64 / j as f64;
            }
            let coeff = binom * (-1.0_f64).powi(j as i32) * t.powi((kk - j) as i32);
            shift[j] = shift[j].clone() + tay[kk].clone() * C::new(coeff, 0.0);
        }
    }
    let mut s_val = C::new(0.0, 0.0);
    let mut poly = vec![C::new(0.0, 0.0); 2 * degree - 1];
    for j in 0..degree {
        let left = (shift[j].clone() * cvec.clone()).transpose();
        for i in 0..degree {
            let right = tay[i].clone() * cvec.clone();
            let scalar = (left.clone() * m.clone() * right)[(0, 0)];
            let weight = t.powi((j + i + 1) as i32) / (j + i + 1) as f64;
            s_val += scalar * weight;
            poly[j + i] += scalar;
        }
    }
    let mut sq = vec![C::new(0.0, 0.0); 2 * poly.len() - 1];
    for a in 0..poly.len() {
        for b in 0..poly.len() {
            sq[a + b] += poly[a] * poly[b].conj();
        }
    }
    let u_sum: f64 = sq
        .iter()
        .enumerate()
        .map(|(mm, z)| z.re * t.powi((mm + 1) as i32) / (mm + 1) as f64)
        .sum();
    let u_bound = qym_ceil10(u_sum.max(0.0).sqrt());
    let mut factorial = 1.0_f64;
    for k in 2..=degree {
        factorial *= k as f64;
    }
    let rho = 1.0 / (1.0 - t * g_shift);
    let exp_tail = (t * g_shift).powi(degree as i32) / factorial * rho;
    let nv = (&vmat.adjoint() * &vmat).trace().re.max(0.0).sqrt();
    let dh_d = dhd.clone();
    let nd = dh_d.trace().re.max(0.0).sqrt();
    let overlap_tail = qym_ceil10(2.0 * nv * nd * t * exp_tail);
    let mut q = vec![C::new(0.0, 0.0); 2 * degree - 1];
    for i in 0..degree {
        let ci = tay[i].clone() * cvec.clone();
        for j in 0..degree {
            let cj = tay[j].clone() * cvec.clone();
            q[i + j] += (ci.adjoint() * dh_d.clone() * cj)[(0, 0)];
        }
    }
    let hstep = t / steps as f64;
    let mut cells = Vec::new();
    for nn in 0..steps {
        let smax = (nn + 1) as f64 * hstep;
        let q_bound: f64 = q
            .iter()
            .enumerate()
            .map(|(mm, z)| qym_ceil10((z.re * z.re + z.im * z.im).sqrt()) * smax.powi(mm as i32))
            .sum();
        let cell_val =
            q_bound.max(0.0).sqrt() + nd * (smax * g_shift).powi(degree as i32) / factorial * rho;
        cells.push(cell_val);
    }
    let mut r_sum = 0.0_f64;
    for nn in 0..steps {
        let tail_sum: f64 = cells[0..(steps - nn)].iter().sum();
        r_sum += cells[nn] * tail_sum;
    }
    let r_bound = qym_ceil10(hstep * hstep * r_sum);
    let charge = qym_abs_ceil10(s_val) + overlap_tail + r_bound;
    let mut a_mat = DMatrix::<C>::zeros(2, 2);
    for j in 0..degree {
        a_mat += tay[j].clone() * C::new(t.powi(j as i32), 0.0);
    }
    let a_val = (cvec.adjoint() * w2.clone() * a_mat * cvec.clone())[(0, 0)];
    let amod = (a_val.re * a_val.re + a_val.im * a_val.im).sqrt();
    let state_charge = qym_ceil10(10.0 * nv * (t * g_shift).exp());
    let lo = qym_floor10((amod - charge).powi(2));
    let hi = qym_ceil10((amod + charge).powi(2));
    let neumann_margin = ((eye2.clone() * C::new(shift_b, 0.0) - g.clone()).adjoint()
        * (eye2 * C::new(shift_b, 0.0) - g))
        .trace()
        .re
        .max(0.0)
        .sqrt()
        * 2.0_f64.sqrt()
        * 1.0e-12;
    let _ = &l;

    // Bind every rational and floating field of the record to the live cell.
    qym_close(
        "signed_overlap_re",
        s_val.re,
        record["signed_overlap_re"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "signed_overlap_im",
        s_val.im,
        record["signed_overlap_im"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "signed_overlap_upper",
        qym_abs_ceil10(s_val),
        qym_parse_rat(record["signed_overlap_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "unsigned_overlap_upper",
        u_bound,
        qym_parse_rat(record["unsigned_overlap_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "overlap_taylor_tail",
        overlap_tail,
        qym_parse_rat(record["overlap_taylor_tail"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "replacement_upper",
        r_bound,
        qym_parse_rat(record["replacement_upper"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "amplitude_charge",
        charge,
        qym_parse_rat(record["amplitude_charge"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "state_norm_charge",
        state_charge,
        qym_parse_rat(record["state_norm_charge"].as_str().unwrap()),
        2e-8,
    );
    qym_close(
        "neumann_shift_margin",
        neumann_margin,
        record["neumann_shift_margin"].as_f64().unwrap(),
        1e-18,
    );
    qym_close(
        "compressed_amplitude_re",
        a_val.re,
        record["compressed_amplitude_re"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "compressed_amplitude_im",
        a_val.im,
        record["compressed_amplitude_im"].as_f64().unwrap(),
        1e-12,
    );
    qym_close(
        "compressed_return",
        amod * amod,
        record["compressed_return"].as_f64().unwrap(),
        1e-12,
    );
    let interval = record["return_interval"].as_array().unwrap();
    assert_eq!(interval.len(), 2);
    let lo_fix = qym_parse_rat(interval[0].as_str().unwrap());
    let hi_fix = qym_parse_rat(interval[1].as_str().unwrap());
    qym_close("return_interval_lo", lo, lo_fix, 2e-8);
    qym_close("return_interval_hi", hi, hi_fix, 2e-8);
    assert!(
        lo_fix < amod * amod && amod * amod < hi_fix,
        "compressed return {} outside fixture interval [{lo_fix}, {hi_fix}]",
        amod * amod
    );
    let fixed_cells = record["replacement_cells"].as_array().unwrap();
    assert_eq!(fixed_cells.len(), steps);
    for (n, (got, fixed)) in cells.iter().zip(fixed_cells).enumerate() {
        qym_close(
            &format!("replacement_cells[{n}]"),
            *got,
            fixed.as_f64().unwrap(),
            5e-8,
        );
    }
    eprintln!(
        "QYM_RANK2_CONT_BIND: charge={charge:.12e} interval=[{lo_fix}, {hi_fix}] \
         bound=[{lo}, {hi}] A=({:.9},{:.9})",
        a_val.re, a_val.im
    );
}
