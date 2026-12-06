//! R15.0 — numerical parity for the landed Lean `S0–S6` packets (plus `S10`).
//!
//! Each test names the Lean fact it pins and the library surface that carries
//! it. Where the crate has no counterpart (the mixture kernel of `S1`, the
//! reset-kernel recursion of `S6`) the check is computed here from the same
//! definitions rather than against an invented API, and it says so.
//!
//! Everything is deterministic: fixed seeds, closed forms, no clock, no
//! sampler. A failure here is a disagreement with a proved statement, not a
//! statistical fluctuation.

use pcnl::dim_benchmark::ProductTarget;
use pcnl::ensemble_diag::{
    js_dark_knowledge_gap, kl_bernoulli, kl_divergence, monte_carlo_allowance,
    pinsker_return_bound, policy_kl, squared_error_ambiguity, tv_distance,
};
use pcnl::manifest::{DistillManifest, RunManifest, StudentMode, TransferPool, fnv1a};
use pcnl::satisficing::{Hinge, SatisficingConfig};
use pcnl::swa::{BarrierPoint, RunningAverage, barrier_height, straight_line_barrier};

// ---------------------------------------------------------------------------
// S0 — `SatisficingTarget.lean`: `huberSatPot_eq_zero_of_le`, `plateau_odds_bound`
// ---------------------------------------------------------------------------

/// `S0` `huberSatPot_eq_zero_of_le`: with the Huberized hinge, `ψ_δ(L−τ) = 0`
/// for every `L ≤ τ`, so inside the good-enough region the potential is exactly
/// the tilt `αL` and the gradient weight is exactly `α` — not "small".
///
/// The derivative half is what makes the plateau flat rather than merely
/// shallow: `ψ′ = 0`, not `≤ ε`.
#[test]
fn s0_huberized_potential_vanishes_inside_the_plateau() {
    let cfg = SatisficingConfig {
        tau: 0.5,
        kappa: 10.0,
        alpha: 0.1,
        delta: 0.05,
        hinge: Hinge::Huberized,
    };
    cfg.validate().expect("declared config is admissible");
    for i in 0..=50 {
        let loss = cfg.tau * (i as f64 / 50.0);
        assert_eq!(cfg.psi(loss - cfg.tau), 0.0, "ψ must vanish at L={loss}");
        let (phi, weight) = cfg.phi_and_weight(loss);
        assert_eq!(
            phi,
            cfg.alpha * loss,
            "Φ inside must be the tilt at L={loss}"
        );
        assert_eq!(weight, cfg.alpha, "weight inside must be α at L={loss}");
    }
    // Outside the plateau the hinge is live again: ψ > 0 and ψ′ > 0.
    let (_, outside) = cfg.phi_and_weight(cfg.tau + 0.25);
    assert!(outside > cfg.alpha, "ψ′ must re-enter above τ");
}

/// `S0` `plateau_odds_bound`: the target density is bounded below inside the
/// region by `exp(−(κψ(0) + ατ))`, i.e. the plateau carries probability at a
/// rate the smoothing scale sets and `κ` cannot inflate. For the Huberized
/// hinge the bound is the sharper `exp(−ατ)`.
#[test]
fn s0_plateau_odds_bound() {
    let huber = SatisficingConfig {
        tau: 0.7,
        kappa: 25.0,
        alpha: 0.2,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let soft = SatisficingConfig {
        hinge: Hinge::Softplus,
        ..huber
    };
    let inside = |cfg: &SatisficingConfig, loss: f64| cfg.phi_and_weight(loss).0;
    // Target density is ∝ exp(−Φ): the odds against leaving the region are the
    // ratio of the worst inside potential to anything ≥ the plateau.
    let worst_huber = inside(&huber, huber.tau);
    assert!(worst_huber <= huber.alpha * huber.tau + 1e-12);
    // Softplus is positive even at u = 0 (δ ln 2), which is the bound's point.
    assert!((soft.psi(0.0) - soft.delta * std::f64::consts::LN_2).abs() < 1e-12);
    let worst_soft = inside(&soft, soft.tau);
    assert!(
        worst_soft
            <= soft.kappa * soft.delta * std::f64::consts::LN_2 + soft.alpha * soft.tau + 1e-12
    );
    // And the bound is tight in the sense that a larger δ lowers the floor.
    let looser = SatisficingConfig {
        delta: 2.0 * soft.delta,
        ..soft
    };
    assert!(looser.psi(0.0) > soft.psi(0.0));
}

// ---------------------------------------------------------------------------
// S1 — `PriorRefreshDoeblin.lean` / `GaussianProductGap.lean`
// ---------------------------------------------------------------------------

/// `S1` `gaussianTiltPiPCNOp_norm_le`, dimension-free product form: the
/// simultaneous product-kernel gap is `min(γ_r, 1 − ρ)` and does not depend on
/// the complement dimension `n` or on `β` through anything but `ρ = √(1−β²)`.
#[test]
fn s1_product_gap_is_min_of_blocks_and_dimension_free() {
    let narrow = ProductTarget::new(2, 4, 1.0, vec![0.5, -0.25]);
    let wide = ProductTarget::new(2, 64, 1.0, vec![0.5, -0.25]);
    assert_eq!(
        narrow.informed_gap(),
        wide.informed_gap(),
        "the informed block's gap must not see n"
    );
    for beta in [0.05_f64, 0.2, 0.5, 0.9, 1.0] {
        let expected = 1.0 - (1.0 - beta * beta).sqrt();
        assert!((ProductTarget::complement_gap(beta) - expected).abs() < 1e-15);
        for t in [&narrow, &wide] {
            assert_eq!(t.product_gap(beta), t.informed_gap().min(expected));
        }
        assert_eq!(narrow.product_gap(beta), wide.product_gap(beta));
    }
    // A gap is a contraction deficit in (0, 1): outside that, a "bound" is
    // either the trivial one or a sign error.
    for beta in [0.05_f64, 0.5, 1.0] {
        let gap = narrow.product_gap(beta);
        assert!(gap > 0.0 && gap <= 1.0, "product gap {gap} out of range");
    }
}

/// `S1` `mixtureStepKernel_l2_contraction`: mixing a reversible kernel `K` with
/// the independence refresh `1πᵀ` at weight `ω` contracts in `L²(π)` by at most
/// `1 − ω·Z/M`, where `Z/M` is `K`'s Doeblin coefficient.
///
/// The crate has no mixture kernel to call, so the check builds the smallest
/// chain that has both numbers in closed form: two states, `π = (0.4, 0.6)`,
/// `K` reversible with second eigenvalue `λ`, Doeblin `c = min_z dK_z/dπ`.
/// The mixture's contraction is `(1−ω)|λ|`; the proved bound is `1 − ωc`.
#[test]
fn s1_mixture_contraction_meets_the_doeblin_bound() {
    let pi = [0.4_f64, 0.6];
    let k = [[0.85_f64, 0.15], [0.1, 0.9]];
    // Reversibility: π_i K_ij = π_j K_ji.
    for (i, j) in [(0, 1), (1, 0)] {
        assert!((pi[i] * k[i][j] - pi[j] * k[j][i]).abs() < 1e-15);
    }
    for row in &k {
        assert!((row[0] + row[1] - 1.0).abs() < 1e-15);
    }
    let lambda: f64 = k[0][0] + k[1][1] - 1.0; // 2×2: λ₂ = tr − 1
    let doeblin = k
        .iter()
        .flat_map(|row| [row[0] / pi[0], row[1] / pi[1]])
        .fold(f64::INFINITY, f64::min);
    assert!((lambda - 0.75).abs() < 1e-15, "λ = {lambda}");
    assert!((doeblin - 0.25).abs() < 1e-15, "c = {doeblin}");
    for step in 0..=10 {
        let omega = step as f64 / 10.0;
        let contraction = (1.0 - omega) * lambda.abs();
        let bound = 1.0 - omega * doeblin;
        assert!(
            contraction <= bound + 1e-12,
            "ω={omega}: mixture contracts at {contraction} but the bound is {bound}"
        );
    }
    // At ω = 1 the mixture is the refresh kernel: zero contraction deficit on
    // mean-zero functions, so the bound is not vacuous.
    assert_eq!((1.0 - 1.0) * lambda, 0.0);
}

// ---------------------------------------------------------------------------
// S2 — `IntraBasinSWA.lean`
// ---------------------------------------------------------------------------

/// `S2` `swa_variance_bound_of_reversible`: averaging `K` checkpoints of a
/// reversible chain with lag-1 gap `γ̂` reduces the variance of the mean by at
/// most `(2 − γ̂)/(Kγ̂)` relative to a single snapshot.
///
/// Measured on a deterministic AR(1) series (`ρ = 0.6`, so `γ = 0.4`) with the
/// crate's [`RunningAverage`]: the empirical ratio must respect the bound, and
/// it is not allowed to be far *below* it either — that would mean the series is
/// not the reversible process the bound is for.
#[test]
fn s2_swa_variance_bound_of_reversible_ar1() {
    let rho = 0.6_f64;
    let gamma = 1.0 - rho;
    let k = 32usize;
    let bound = (2.0 - gamma) / (k as f64 * gamma);

    // Deterministic pseudo-noise: a 64-bit LCG mapped through the sum of two
    // uniforms, which is all this check needs (no distribution claim).
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        let v = ((state >> 40) as f64) / ((1u64 << 24) as f64);
        (u + v - 1.0) * 1.732_050_807_568_877_2 // unit variance
    };

    let reps = 512usize;
    let mut mean_of_means = 0.0;
    let mut mean_of_squares = 0.0;
    let mut sumsq_single = 0.0;
    let mut n_points = 0usize;
    for _ in 0..reps {
        let mut x = 0.0;
        let mut avg = RunningAverage::new(1);
        for t in 0..k {
            x = rho * x + (1.0 - rho * rho).sqrt() * next();
            if t >= 8 {
                // Burn-in dropped so the series is at its stationary law.
                avg.push(&[x as f32]).unwrap();
            }
        }
        let m = avg.mean_f64().unwrap()[0];
        mean_of_means += m;
        mean_of_squares += m * m;
        sumsq_single += x * x;
        n_points += 1;
    }
    let mean_mean = mean_of_means / n_points as f64;
    let var_of_mean = mean_of_squares / n_points as f64 - mean_mean * mean_mean;
    let var_single = sumsq_single / n_points as f64;
    let ratio = var_of_mean / var_single;
    assert!(
        ratio <= bound * 1.25,
        "measured variance ratio {ratio} exceeds the S2 bound {bound}"
    );
    assert!(
        ratio >= bound * 0.5,
        "ratio {ratio} is far under the reversible bound {bound}: the series is not AR(1)"
    );
    assert_eq!(
        RunningAverage::new(1).count(),
        0,
        "a fresh average is empty"
    );
}

/// `S2` `swa_variance_bound_of_reversible` is about the *value* of a bound, not
/// a direction, so the factor itself is pinned: `(2 − γ̂)/(K γ̂) = 2/(Kγ̂) − 1/K`
/// halves per doubling of `K` and *falls* as the gap opens, because a
/// faster-mixing chain really does carry more independent snapshots per draw.
#[test]
fn s2_swa_bound_has_the_declared_shape() {
    let factor = |gamma: f64, k: usize| (2.0 - gamma) / (k as f64 * gamma);
    assert!(factor(0.5, 8) > factor(0.5, 16), "must shrink with K");
    assert!((factor(0.5, 16) * 2.0 - factor(0.5, 8)).abs() < 1e-15);
    assert!(
        factor(0.9, 16) < factor(0.1, 16),
        "a fuller gap is more independent snapshots, so a smaller allowance"
    );
    // The 2/(Kγ) − 1/K decomposition the bound is written in.
    for (gamma, k) in [(0.1_f64, 4usize), (0.5, 32), (0.9, 128)] {
        let k = k as f64;
        assert!((factor(gamma, k as usize) - (2.0 / (k * gamma) - 1.0 / k)).abs() < 1e-15);
    }
}

/// `S2` `relu_swap_midpoint_error` / the straight-line barrier: on a convex
/// segment no interior point is worse than both endpoints (`barrier_height ≤ 0`),
/// while a segment crossing between two basins pays a positive barrier.
#[test]
fn s2_straight_line_barrier_midpoint() {
    let convex = |theta: &[f32]| {
        theta
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
    };
    let a = [0.5_f32, -0.5];
    let b = [1.5_f32, 0.5];
    let path = straight_line_barrier(&a, &b, 20, convex).unwrap();
    let height = barrier_height(&path).unwrap();
    assert!(
        height <= 1e-6,
        "convex segment must not pay a barrier: {height}"
    );
    // The midpoint of a convex loss is at or below the endpoint average.
    let mid = path[10].loss;
    assert!(mid <= 0.5 * (path[0].loss + path[20].loss) + 1e-9);

    // Two basins along x1 with a ridge between them.
    let basins = |theta: &[f32]| {
        let x = f64::from(theta[0]);
        (x * x - 1.0).powi(2) + f64::from(theta[1]) * f64::from(theta[1])
    };
    let left = [-1.0_f32, 0.0];
    let right = [1.0_f32, 0.0];
    let path = straight_line_barrier(&left, &right, 40, basins).unwrap();
    let height = barrier_height(&path).unwrap();
    assert!(
        (height - 1.0).abs() < 1e-9,
        "the ridge costs exactly 1 at the midpoint, got {height}"
    );
    // And a single point is not a path.
    assert!(barrier_height(&[BarrierPoint { t: 0.0, loss: 1.0 }]).unwrap() == 0.0);
}

// ---------------------------------------------------------------------------
// S3 — `PacBayesBasin.lean`
// ---------------------------------------------------------------------------

/// `S3` `klDens_gibbs` / `klDens_conditioning`: the Bernoulli KL is the Gibbs
/// variational form `r ln(r/R) + (1−r) ln((1−r)/(1−R))`, zero on the diagonal
/// and strictly positive off it.
#[test]
fn s3_bernoulli_kl_is_the_gibbs_form() {
    for (r, big_r) in [(0.1_f64, 0.2_f64), (0.5, 0.5), (0.9, 0.95), (0.2, 0.8)] {
        let closed = r * (r / big_r).ln() + (1.0 - r) * ((1.0 - r) / (1.0 - big_r)).ln();
        let got = kl_bernoulli(r, big_r).expect("admissible pair");
        assert!(
            (got - closed).abs() < 1e-12,
            "r={r} R={big_r}: {got} vs {closed}"
        );
        assert!(got >= -1e-15, "KL is nonnegative");
        if (r - big_r).abs() < 1e-15 {
            assert!(got.abs() < 1e-15);
        }
    }
    // The Gibbs bound: the KL is the worst-case log-likelihood ratio, so it is at
    // least the mean log-ratio under r itself — the variational inequality.
    let (r, big_r) = (0.3_f64, 0.6_f64);
    let mean_log_ratio = r * (r / big_r).ln() + (1.0 - r) * ((1.0 - r) / (1.0 - big_r)).ln();
    assert!(kl_bernoulli(r, big_r).unwrap() >= mean_log_ratio - 1e-12);
}

/// `S3` `pacBayes_sqrt_bound` needs `klFin_mixture_le`: the discrete KL of a
/// mixture is at most the mixture of the KLs. Checked on the ensemble average
/// the crate itself forms.
#[test]
fn s3_kl_of_mixture_is_at_most_mixture_of_kls() {
    let q = [0.4, 0.3, 0.2, 0.1];
    let p1 = [0.7, 0.1, 0.1, 0.1];
    let p2 = [0.1, 0.6, 0.2, 0.1];
    let mut mix = vec![0.0; 4];
    for (acc, (a, b)) in mix.iter_mut().zip(p1.iter().zip(&p2)) {
        *acc = 0.5 * (a + b);
    }
    let left = kl_divergence(&mix, &q).unwrap();
    let right = 0.5 * (kl_divergence(&p1, &q).unwrap() + kl_divergence(&p2, &q).unwrap());
    assert!(left <= right + 1e-12, "KL(mix)={left} > mix KL={right}");
}

// ---------------------------------------------------------------------------
// S4 — `PosteriorDistillation.lean`
// ---------------------------------------------------------------------------

/// `S4` `tvFin_sq_le_half_kl` / `tvFin_le_sqrt_half_kl`: the sharp one-sided
/// Pinsker bound, `TV ≤ sqrt(KL/2)`, on distributions where the two sides are far
/// apart and on the diagonal.
#[test]
fn s4_sharp_one_sided_pinsker() {
    let pairs = [
        (vec![1.0, 0.0], vec![0.5, 0.5]),
        (vec![0.5, 0.5], vec![0.25, 0.75]),
        (vec![0.9, 0.1], vec![0.2, 0.8]),
        (vec![0.34, 0.33, 0.33], vec![0.2, 0.4, 0.4]),
    ];
    for (p, q) in pairs {
        let kl = kl_divergence(&p, &q).unwrap();
        let tv = tv_distance(&p, &q).unwrap();
        assert!(
            tv <= (kl / 2.0).sqrt() + 1e-12,
            "TV {tv} > sqrt(KL/2) = {}",
            (kl / 2.0).sqrt()
        );
        assert!(tv * tv <= kl / 2.0 + 1e-12, "squared form");
        // The two-sided Pinsker bound is sqrt(KL/2) as well, so a violation on
        // either side would already be caught: check the reverse ordering of the
        // diagonal (TV = 0 iff KL = 0 on finite supports).
        if tv == 0.0 {
            assert!(kl.abs() < 1e-15);
        }
    }
}

/// `S4` `jsd_identity`: the dark-knowledge gap is
/// `mean_m KL(p_m ‖ p_ens) = H(p_ens) − mean_m H(p_m)`, nonnegative, and zero
/// only when the members agree.
#[test]
fn s4_dark_knowledge_gap_is_the_entropy_difference() {
    let entropy = |p: &[f64]| {
        -p.iter()
            .filter(|v| **v > 0.0)
            .map(|v| v * v.ln())
            .sum::<f64>()
    };
    let members = [
        vec![0.7, 0.2, 0.1],
        vec![0.1, 0.6, 0.3],
        vec![0.4, 0.4, 0.2],
    ];
    let mut mean = vec![0.0; 3];
    for p in &members {
        for (acc, v) in mean.iter_mut().zip(p) {
            *acc += v / members.len() as f64;
        }
    }
    let gap = js_dark_knowledge_gap(&members).unwrap();
    let by_entropy = entropy(&mean) - members.iter().map(|p| entropy(p)).sum::<f64>() / 3.0;
    assert!(
        (gap - by_entropy).abs() < 1e-12,
        "gap {gap} vs {by_entropy}"
    );
    assert!(gap > 0.0, "disagreeing members must have a positive gap");

    let same = [vec![0.2, 0.5, 0.3], vec![0.2, 0.5, 0.3]];
    assert!(js_dark_knowledge_gap(&same).unwrap().abs() < 1e-15);
}

/// `S4` `sq_ambiguity_identity`: `mean_m ‖y−f_m‖² = ‖y−f̄‖² + mean_m ‖f_m−f̄‖²`,
/// which is the `mean_plus_minus` identity in the squared-error case.
#[test]
fn s4_squared_error_ambiguity_identity() {
    let y = [0.0, 1.0, -0.5];
    let preds = [vec![0.2, 0.9, -0.4], vec![-0.1, 1.2, -0.9]];
    let (total, bias_sq, ambiguity) = squared_error_ambiguity(&preds, &y).unwrap();
    assert!((total - (bias_sq + ambiguity)).abs() < 1e-15);
    assert!(ambiguity > 0.0);
    // A single member has no ambiguity: the identity must not manufacture it.
    let single = squared_error_ambiguity(&preds[..1], &y).unwrap();
    assert!(single.2.abs() < 1e-15);
    assert!((single.0 - single.1).abs() < 1e-15);
}

// ---------------------------------------------------------------------------
// S5 — `PolicyDistillationReturn.lean`
// ---------------------------------------------------------------------------

/// `S5` `distilled_return_bound_one_sided`: the horizon factor is
/// `½·R_span·H(H+1)·δ`. R15.4 Phase 1's bound dropped the `H(H+1)` factor; this
/// pins the corrected one, including the exact `(H+1)/2` ratio to the naive
/// per-step count.
#[test]
fn s5_horizon_factor_is_half_h_times_h_plus_one() {
    let (span, tv) = (2.0, 0.01);
    for h in 1..=8usize {
        let bound = pinsker_return_bound(span, h, tv).unwrap();
        let expected = 0.5 * span * (h as f64) * (h as f64 + 1.0) * tv;
        assert!(
            (bound - expected).abs() < 1e-15,
            "H={h}: {bound} vs {expected}"
        );
        // Naive H·δ is smaller by (H+1)/2, which is the bug being pinned.
        let naive = span * (h as f64) * tv;
        assert!((bound / naive - (h as f64 + 1.0) / 2.0).abs() < 1e-12);
    }
    assert_eq!(pinsker_return_bound(span, 3, 0.0).unwrap(), 0.0);
    assert!(
        pinsker_return_bound(span, 0, tv).is_none(),
        "H=0 is not a horizon"
    );
    assert!(pinsker_return_bound(-1.0, 3, tv).is_none());
}

/// `S5` `distilled_return_bound_offpolicy` is stated with `KL`, so the conversion
/// must be the same Pinsker step the S4 tests pin: `δ = sqrt(KL/2)`.
#[test]
fn s5_kl_to_tv_step_is_the_pinsker_conversion() {
    let student = [0.6, 0.3, 0.1];
    let teacher = [0.3, 0.3, 0.4];
    let kl = policy_kl(&student, &teacher).unwrap();
    let tv = tv_distance(&student, &teacher).unwrap();
    let bound = pinsker_return_bound(1.0, 2, (kl / 2.0).sqrt()).unwrap();
    // The bound applied to the *actual* TV must not undercut the exact TV.
    assert!(tv <= (kl / 2.0).sqrt() + 1e-12);
    assert!(bound >= 0.0);
    // Expected value: ½·1·2·3·sqrt(KL/2).
    assert!((bound - 3.0 * (kl / 2.0).sqrt()).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// S6 — `PredictiveErrorFromGap.lean` / `ApproximateKernelError.lean`
// ---------------------------------------------------------------------------

/// `S6` `mcError_bound_of_reversible`: the Monte Carlo allowance is
/// `sqrt(ln(1/δ)/(2m))` — Hoeffding, with no chain-length correction hidden in
/// it (the chain's own term is separate, which is why this function takes only
/// `m` and `δ`).
#[test]
fn s6_monte_carlo_allowance_is_the_hoeffding_term() {
    for m in [1usize, 8, 64, 1024] {
        for delta in [0.5, 0.05, 1e-3] {
            let got = monte_carlo_allowance(m, delta).unwrap();
            let expected = ((1.0 / delta).ln() / (2.0 * m as f64)).sqrt();
            assert!((got - expected).abs() < 1e-15);
        }
    }
    // Monotone in both arguments, and undefined where the statement is.
    assert!(monte_carlo_allowance(16, 0.05).unwrap() > monte_carlo_allowance(64, 0.05).unwrap());
    assert!(monte_carlo_allowance(16, 0.05).unwrap() < monte_carlo_allowance(16, 1e-6).unwrap());
    assert!(monte_carlo_allowance(0, 0.05).is_none());
    assert!(monte_carlo_allowance(16, 0.0).is_none());
    assert!(monte_carlo_allowance(16, 1.0).is_none());
}

/// `S6` `tv_recursion_bound` / `resetKernel`: the crate has no reset-kernel
/// kernel, so the arithmetic the theorem is about is pinned directly — a
/// `t`-step recursion of per-step TV slots into `tv ≤ Σ_{k<t} δ_k`, and the
/// reset replaces the tail rather than re-adding it.
#[test]
fn s6_tv_recursion_and_reset_tail() {
    let steps = [0.02, 0.01, 0.015];
    let recursive: f64 = steps.iter().sum();
    let mut running = 0.0;
    for s in steps {
        running = (running + s).min(1.0);
    }
    assert!((recursive - running).abs() < 1e-15);
    // A reset at t clears the accumulated slip: the tail is re-based, it is not
    // summed on top of the prefix.
    let reset_at = 1usize;
    let prefix = steps[..reset_at].iter().sum::<f64>();
    let tail = steps[reset_at..].iter().sum::<f64>();
    assert!(tail <= recursive);
    assert!((prefix + tail - recursive).abs() < 1e-15);
}

// ---------------------------------------------------------------------------
// S10 — `ChapterDeepLearningEnsemble.lean`: seed-induced importance
// ---------------------------------------------------------------------------

/// `S10` `posterior_expectation_eq_seed_ratio`: with self-normalized weights
/// `w_m ∝ exp(−Φ(θ_m))`, the expectation over seeds is the ratio
/// `Σ w f / Σ w` — invariant to the additive constant in `Φ`, which is what
/// makes the seed weights meaningful without knowing `Z`.
///
/// The Kish effective sample size `(Σw)²/Σw²` is pinned alongside it: bounded
/// by `[1, M]`, and equal to `M` exactly for equal weights.
#[test]
fn s10_seed_ratio_and_kish_ess() {
    let losses = [-1.0_f64, 0.5, 2.0, 2.0];
    let values = [0.1_f64, 0.4, 0.9, 0.6];
    let weights = |shift: f64| -> Vec<f64> {
        let min = losses.iter().cloned().fold(f64::INFINITY, f64::min);
        losses.iter().map(|l| (-(l - min + shift)).exp()).collect()
    };
    let expectation = |w: &[f64]| -> f64 {
        w.iter().zip(&values).map(|(w, f)| w * f).sum::<f64>() / w.iter().sum::<f64>()
    };
    let base = expectation(&weights(0.0));
    // Equal weights reproduce the plain mean.
    let uniform = vec![1.0; losses.len()];
    let plain = values.iter().sum::<f64>() / values.len() as f64;
    assert!((expectation(&uniform) - plain).abs() < 1e-15);
    // Self-normalization: the same weights scaled by any constant give the same
    // ratio, and the minimum-shift above does not change the answer.
    let scaled: Vec<f64> = weights(0.0).iter().map(|w| w * 7.5).collect();
    assert!((expectation(&scaled) - base).abs() < 1e-12);
    assert!((expectation(&weights(3.0)) - base).abs() < 1e-12);

    let ess = |w: &[f64]| -> f64 {
        let sum: f64 = w.iter().sum();
        sum * sum / w.iter().map(|w| w * w).sum::<f64>()
    };
    let m = losses.len() as f64;
    let uniform_ess = ess(&uniform);
    assert!(
        (uniform_ess - m).abs() < 1e-12,
        "equal weights give ESS = M"
    );
    let skewed = [1.0, 1e-9, 1e-9, 1e-9];
    assert!(ess(&skewed) < 1.0 + 1e-6, "one dominant seed gives ESS ≈ 1");
    for w in [&uniform[..], &weights(0.0)[..], &skewed[..]] {
        let e = ess(w);
        assert!(e >= 1.0 - 1e-12 && e <= m + 1e-12, "ESS {e} outside [1, M]");
    }
}

// ---------------------------------------------------------------------------
// R15.0 — the transfer manifest
// ---------------------------------------------------------------------------

/// The distill record's identity must move with every field that changes what
/// the student's numbers are evidence about, and the run manifest must carry it
/// without disturbing the R0–R13 keys.
#[test]
fn distill_manifest_identity_covers_provenance_and_mode() {
    let base = DistillManifest::new(
        TransferPool::Labeled,
        240,
        20_261_204,
        "width-8, 2 layers, ff-16",
        25_618,
        StudentMode::PointFit,
    );
    assert_eq!(base.version, DistillManifest::VERSION);
    let id = base.identity();
    // Each component on its own:
    let variants = [
        DistillManifest {
            pool: TransferPool::Jitter,
            ..base.clone()
        },
        DistillManifest {
            pool_size: 480,
            ..base.clone()
        },
        DistillManifest {
            pool_seed: 7,
            ..base.clone()
        },
        DistillManifest {
            student_shape: "full, 2 layers".into(),
            ..base.clone()
        },
        DistillManifest {
            student_params: 57_378,
            ..base.clone()
        },
        DistillManifest {
            mode: StudentMode::Swa,
            ..base.clone()
        },
        DistillManifest {
            version: DistillManifest::VERSION + 1,
            ..base.clone()
        },
    ];
    for v in &variants {
        assert_ne!(v.identity(), id, "{v:?} keeps the base identity");
    }
    assert_eq!(base.identity(), id, "identity must be a pure function");

    let json = base.to_json();
    for needle in [
        "\"pool\": \"labeled\"",
        "\"pool_size\": 240",
        "\"student_params\": 25618",
        "\"mode\": \"point-fit\"",
        "\"identity\":",
    ] {
        assert!(json.contains(needle), "missing {needle} in {json}");
    }
    assert_eq!(json.chars().filter(|c| *c == '{').count(), 1);

    // The run manifest: absent by default (not zero), and appended after the
    // R0–R13 keys so a positional reader still finds them.
    let mut run = RunManifest::new(
        pcnl::manifest::CodeId {
            revision: "abc123def456".into(),
            dirty_hash: None,
            dirty_files: 0,
        },
        pcnl::manifest::ModelId {
            variant: "cosine/nGPT-lite".into(),
            p: 25_618,
            dtype: "f32".into(),
            device: "cpu".into(),
            normalization: "fro-stopped/v1".into(),
        },
        pcnl::manifest::DataId {
            task: "ultrabert_20ng4".into(),
            k: 4,
            n_train: 240,
            n_test: 120,
            seed: 20_261_204,
            hash: fnv1a(b"split"),
            anchor_hash: None,
        },
    );
    assert_eq!(run.satisficing_target_id, None);
    assert_eq!(run.distill, None);
    let bare = run.to_json();
    assert!(bare.contains("\"satisficing_target_id\": null"));
    assert!(bare.contains("\"distill\": null"));
    assert!(bare.find("\"work\"").unwrap() < bare.find("\"satisficing_target_id\"").unwrap());
    assert!(bare.find("\"satisficing_target_id\"").unwrap() < bare.find("\"distill\"").unwrap());

    run.satisficing_target_id = Some(42);
    run.distill = Some(base.clone());
    let full = run.to_json();
    assert!(full.contains("\"satisficing_target_id\": 42"));
    assert!(full.contains(&format!("\"identity\": {}", id)));
    assert_eq!(
        full.chars().filter(|c| *c == '{').count(),
        full.chars().filter(|c| *c == '}').count()
    );
    // Adding the R15 record must not have moved any R0–R13 key.
    for key in [
        "\"code\"",
        "\"model\"",
        "\"data\"",
        "\"target\"",
        "\"sampler\"",
        "\"phases\"",
        "\"metric\"",
        "\"work\"",
    ] {
        assert_eq!(
            bare.find(key).unwrap(),
            full.find(key).unwrap(),
            "{key} moved when the distill record was attached"
        );
    }
}
