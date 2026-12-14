//! Stage 4 of `pcnl/RESEARCH_PLAN.md`: the `2×2` canary and the propositions
//! that the plane's three "exact" objects are exact for *different* declared
//! models.
//!
//! These are the numbers the plan fixes before any run. They are asserted here
//! so a refactor that "tidies" `q_exact` into an exponential tilt fails the
//! build instead of quietly changing what the run reports.

use pcnl::bayes::{
    EsConfig, counts, empirical, equal_weight_predictive, es_gradient, forward_kl, member_weights,
    q_dir, q_ent, q_exact, softmax, spu_logit_grad, spu_loss, total,
};

/// The declared canary: two members, uniform prior, one new label `y = 1`,
/// `κ = τ = 1`.
#[test]
fn the_declared_2x2_canary() {
    let p1 = [0.9, 0.1];
    let p2 = [0.1, 0.9];
    let w = [0.5, 0.5];
    let n = [0.0, 1.0];
    let p_prior = [0.5, 0.5];

    // Before any new data, the ensemble predictive is the equal-weight mean of
    // the members' probabilities (2026-12-11d) — the uniform prior `w` above,
    // with every member weighted `1/M` and no logit pooling anywhere.
    let prior_predictive = equal_weight_predictive(&[&p1, &p2]);
    assert_eq!(
        prior_predictive,
        p_prior.to_vec(),
        "p_prior = {prior_predictive:?}"
    );

    let ww = member_weights(&w, &[vec![p1.to_vec()], vec![p2.to_vec()]], &[n.to_vec()]);
    let exact = q_exact(&[&p1, &p2], &ww);
    assert!(
        (exact[0] - 0.18).abs() < 1e-12 && (exact[1] - 0.82).abs() < 1e-12,
        "q_exact = {exact:?}"
    );

    let dir = q_dir(&n, &p_prior, 1.0);
    assert!(
        (dir[0] - 0.25).abs() < 1e-12 && (dir[1] - 0.75).abs() < 1e-12,
        "q_dir = {dir:?}"
    );

    let ent = q_ent(&n, &p_prior, 1.0);
    let e = std::f64::consts::E;
    assert!((ent[0] - 1.0 / (1.0 + e)).abs() < 1e-12);
    assert!((ent[1] - e / (1.0 + e)).abs() < 1e-12);

    // The three answers differ on the observed label by 0.019–0.089 in
    // probability and by 0.0890/0.1147 nats of log score, as declared.
    let lse = |q: &[f64]| -q[1].ln();
    assert!((exact[1] - dir[1]).abs() > 0.019);
    assert!((ent[1] - exact[1]).abs() > 0.05);
    assert!((lse(&dir) - lse(&exact) - 0.0890).abs() < 5e-4);
    assert!((lse(&ent) - lse(&exact) - 0.1147).abs() < 5e-4);
}

/// P1: the gradient vanishes at `q_dir`, and only there on the simplex face.
#[test]
fn p1_the_dirichlet_mean_is_the_optimum() {
    let prior = [0.2, 0.5, 0.3];
    let n = [2.0, 0.0, 1.0];
    for kappa in [0.5, 1.0, 10.0, 100.0] {
        let q = q_dir(&n, &prior, kappa);
        let g = spu_logit_grad(&n, &prior, &q, kappa);
        assert!(g.iter().all(|v| v.abs() < 1e-12), "kappa {kappa}: {g:?}");
    }
    // off the optimum the gradient is nonzero and sums to zero
    let q = [0.4, 0.3, 0.3];
    let g = spu_logit_grad(&n, &prior, &q, 1.0);
    assert!(g.iter().any(|v| v.abs() > 1e-3));
    assert!(g.iter().sum::<f64>().abs() < 1e-12);
}

/// P2: the member-reweighted mixture is not the entropic tilt, and the canary
/// values are the certificate.
#[test]
fn p2_exact_is_a_reweighted_mixture_not_a_tilt() {
    let p1 = [0.9, 0.1];
    let p2 = [0.1, 0.9];
    let n = [0.0, 1.0];
    let ww = member_weights(
        &[0.5, 0.5],
        &[vec![p1.to_vec()], vec![p2.to_vec()]],
        &[n.to_vec()],
    );
    let exact = q_exact(&[&p1, &p2], &ww);
    let ent = q_ent(&n, &[0.5, 0.5], 1.0);
    let tv = 0.5 * (exact[0] - ent[0]).abs() + 0.5 * (exact[1] - ent[1]).abs();
    assert!(tv > 0.08, "TV(q_exact, q_ent) = {tv}");
}

/// P3: log weights add over inputs, so the weights are shared by every input.
/// A per-input update (reweighting on that input alone) is **not** the joint
/// posterior: the joint is strictly sharper, and there is no single weight
/// vector that reproduces all the per-input posteriors.
#[test]
fn p3_the_joint_weight_is_not_the_per_input_product() {
    let p1 = [0.9, 0.1];
    let p2 = [0.1, 0.9];
    // input 1 is labelled 1; input 2 is labelled 0.
    let n1 = [0.0, 1.0];
    let n2 = [1.0, 0.0];
    let w = [0.5, 0.5];
    // member 0 = [p1, p2]; member 1 = [p2, p1].
    let members = vec![
        vec![p1.to_vec(), p2.to_vec()],
        vec![p2.to_vec(), p1.to_vec()],
    ];

    // Per input: each single-input update prefers member 1 with weight 0.9.
    let w1 = member_weights(&w, &[vec![p1.to_vec()], vec![p2.to_vec()]], &[n1.to_vec()]);
    assert!((w1[1] - 0.9).abs() < 1e-12, "single-input weights {w1:?}");
    let indep_x1 = q_exact(&[&p1, &p2], &w1);
    assert!((indep_x1[1] - 0.82).abs() < 1e-12, "{indep_x1:?}");

    // Joint: the two inputs agree, so the evidence doubles and the weight is
    // the square of the per-input likelihood ratio, renormalised.
    let ww = member_weights(&w, &members, &[n1.to_vec(), n2.to_vec()]);
    assert!((ww[1] - 0.81 / 0.82).abs() < 1e-12, "joint weights {ww:?}");
    let joint_x1 = q_exact(&[&members[0][0], &members[1][0]], &ww);
    assert!(
        joint_x1[1] > indep_x1[1] + 0.05,
        "joint {} should be sharper than per-input {}",
        joint_x1[1],
        indep_x1[1]
    );

    // And no single weight vector reconciles the two per-input answers: the
    // per-input posterior at x1 implies w[1] = 0.9, the joint one w[1] = 0.9878.
    assert!((ww[1] - w1[1]).abs() > 0.05);
    let _ = total(&n1);
}

/// Edge cases the plan names: `N = 0`, `κ → 0/∞`, `M = 1`, identical members.
#[test]
fn edge_cases_stay_well_defined() {
    let prior = [0.5, 0.5];
    assert_eq!(q_dir(&[0.0, 0.0], &prior, 3.0), prior.to_vec());
    assert_eq!(q_ent(&[0.0, 0.0], &prior, 1.0), prior.to_vec());

    let n = [1.0, 0.0];
    let tiny = q_dir(&n, &prior, 1e-9);
    assert!((tiny[0] - 1.0).abs() < 1e-6);
    let big = q_dir(&n, &prior, 1e9);
    assert!((big[0] - prior[0]).abs() < 1e-6);

    // One member: the mixture is the member, whatever the counts.
    let m = [0.3, 0.7];
    let ww = member_weights(&[1.0], &[vec![m.to_vec()]], &[[4.0, 2.0].to_vec()]);
    assert!((ww[0] - 1.0).abs() < 1e-15);
    assert_eq!(q_exact(&[&m], &ww), m.to_vec());

    // Identical members: the likelihood cancels and the prior survives.
    let ww = member_weights(
        &[0.7, 0.3],
        &[vec![m.to_vec()], vec![m.to_vec()]],
        &[[1.0, 2.0].to_vec()],
    );
    assert!(
        (ww[0] - 0.7).abs() < 1e-12,
        "identical members keep the prior: {ww:?}"
    );
}

/// P5: the perturbation arm estimates the *smooth* gradient. Its direction
/// approaches the analytic one as σ falls; the measured cosines are recorded in
/// the assertion messages and the bound is the measured value with margin.
#[test]
fn p5_estimator_direction_converges() {
    let z = [0.3, -0.2, 0.1];
    let target = 2usize;
    let q = softmax(&z);
    let analytic: Vec<f64> = q
        .iter()
        .enumerate()
        .map(|(i, p)| p - if i == target { 1.0 } else { 0.0 })
        .collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let cos = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (norm(a) * norm(b))
    };
    let mut prev = -1.0f64;
    for sigma in [0.4, 0.1, 0.02] {
        let est = es_gradient(
            &z,
            target,
            &EsConfig {
                sigma,
                group: 4096,
                seed: 11,
            },
        );
        let c = cos(&est.scaled(), &analytic);
        assert!(c > 0.97, "σ={sigma}: cosine {c} (sd {})", est.score_sd);
        assert!(
            c >= prev - 0.02,
            "σ={sigma}: cosine {c} regressed from {prev}"
        );
        prev = c;
    }
    assert!(prev > 0.99, "small-σ cosine {prev}");
}

/// The estimator's scale is group-normalised, so its magnitude is not the
/// analytic magnitude; `scaled()` restores it. Recorded, not asserted tightly.
#[test]
fn p5_scale_normalisation_is_visible() {
    let z = [0.0, 0.0];
    let est = es_gradient(
        &z,
        1,
        &EsConfig {
            sigma: 0.05,
            group: 2048,
            seed: 3,
        },
    );
    let raw = est.grad.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scaled = est.scaled().iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(raw > 0.0 && scaled > 0.0);
    assert!(
        (scaled / raw - est.score_sd).abs() < 1e-12,
        "scaled() must be grad · sd"
    );
}

#[test]
fn forward_kl_of_the_canary_is_nonnegative() {
    let p = [0.18, 0.82];
    let q = [0.25, 0.75];
    let kl = forward_kl(&p, &q);
    assert!(kl > 0.0);
    // and the loss is nonnegative for every q on the simplex
    let n = counts(&[1], 2);
    assert_eq!(n, vec![0.0, 1.0]);
    assert_eq!(empirical(&n), vec![0.0, 1.0]);
    for eps in [0.0, 0.3, 1.0] {
        let q = [eps, 1.0 - eps];
        assert!(spu_loss(&n, &[0.5, 0.5], &q, 1.0) >= -1e-12);
    }
}
