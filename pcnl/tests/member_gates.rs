//! Stage 0–2 of `pcnl/RESEARCH_PLAN.md`: the gates that are unit-testable
//! without a campaign.
//!
//! A campaign gate (G1 capacity/diversity, G2 penalty gain, G3 student fidelity)
//! needs trained members on the fixtures and three seed families; none is
//! claimed here. What *can* be pinned now is the machinery those gates will
//! read:
//!
//! * the canonical gauge leaves a member's **predictions** unchanged (Stage 0
//!   item 2, prediction half — `adapters::tests` pins the pair, `d_W` and the
//!   subspace, this file pins the function);
//! * `d_f` is gauge-free by construction and still detects a real change;
//! * the readout-only latent control is identically zero (Stage 0 item 3): a
//!   nonzero latent penalty there would be a bug, not diversity;
//! * the ensemble predictive is one estimator in two modules —
//!   `bayes::equal_weight_predictive` and `distill::EnsemblePrior` at
//!   $\epsilon=0$ agree exactly (Stage 2, 2026-12-11d);
//! * $\epsilon$-smoothing is exactly the declared repair
//!   $(1-\epsilon)p+\epsilon/K$, flooring a zero probability at $\epsilon/K$
//!   and nothing else (Stage 2 item 3).

use nalgebra::{DMatrix, DVector};
use pcnl::adapters::{
    Adapter, canonical_pair, d_f, latent_cosine_distance, random_orthogonal, rotate,
};
use pcnl::bayes::equal_weight_predictive;
use pcnl::distill::EnsemblePrior;

/// A deterministic rank-`r` product `ΔW = L R` with no RNG state to seed.
fn delta(d_out: usize, d_in: usize, r: usize) -> DMatrix<f64> {
    let l = DMatrix::from_fn(d_out, r, |i, j| ((i * 3 + j * 7 + 1) as f64 * 0.37).sin());
    let rr = DMatrix::from_fn(r, d_in, |i, j| ((i * 5 + j * 2 + 3) as f64 * 0.53).cos());
    l * rr
}

fn base(d_out: usize, d_in: usize) -> DMatrix<f64> {
    DMatrix::from_fn(d_out, d_in, |i, j| ((i + j + 2) as f64 * 0.21).sin() * 0.5)
}

/// Member logits `(W0 + ΔW) x` for one adapter.
fn logits(w0: &DMatrix<f64>, ad: &Adapter, x: &DVector<f64>) -> Vec<f64> {
    ((w0 + &ad.delta()) * x).as_slice().to_vec()
}

#[test]
fn gauge_rotation_leaves_member_predictions_unchanged() {
    let (d_out, d_in, r) = (6usize, 9usize, 3usize);
    let w0 = base(d_out, d_in);
    let ad = canonical_pair(&delta(d_out, d_in, r), r);
    let q = random_orthogonal(r, 4242);
    let rotated = rotate(&ad, &q);
    for seed in 0..5 {
        let x = DVector::from_fn(d_in, |i, _| ((seed * 11 + i * 3 + 1) as f64 * 0.41).cos());
        let a = logits(&w0, &ad, &x);
        let b = logits(&w0, &rotated, &x);
        for (u, v) in a.iter().zip(&b) {
            assert!(
                (u - v).abs() < 1e-10,
                "prediction moved under gauge rotation: {u} vs {v}"
            );
        }
    }
    // and the canonical pair recovered from the rotated representative predicts
    // the same function again
    let again = canonical_pair(&rotated.delta(), r);
    let x = DVector::from_fn(d_in, |i, _| ((i + 2) as f64 * 0.3).sin());
    let a = logits(&w0, &ad, &x);
    let b = logits(&w0, &again, &x);
    let gap = a
        .iter()
        .zip(&b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f64, f64::max);
    assert!(
        gap < 1e-10,
        "re-canonicalised member predicts differently: gap {gap}"
    );
}

#[test]
fn function_distance_is_gauge_free_and_detects_a_real_change() {
    let (d_out, d_in, r) = (4usize, 7usize, 2usize);
    let w0 = base(d_out, d_in);
    let ad = canonical_pair(&delta(d_out, d_in, r), r);
    let rotated = rotate(&ad, &random_orthogonal(r, 99));
    let other = canonical_pair(&delta(d_out, d_in, r + 1), r + 1);
    let rows = |a: &Adapter| -> Vec<Vec<f64>> {
        (0..6)
            .map(|s| {
                let x = DVector::from_fn(d_in, |i, _| ((s * 7 + i + 1) as f64 * 0.33).sin());
                logits(&w0, a, &x)
            })
            .collect()
    };
    assert!(
        d_f(&rows(&ad), &rows(&rotated)) < 1e-12,
        "gauge rotation must not move the function"
    );
    assert!(d_f(&rows(&ad), &rows(&other)) > 0.0);
}

#[test]
fn readout_only_latent_control_is_identically_zero() {
    // Stage 0 item 3: with a readout-only adapter the latent proxy `z(x)` is the
    // frozen base's hidden state — the same vector for every member — so the
    // latent distance is 0 (cos = 1, repulsion factor 1) for every pair.
    let z = vec![0.3, -0.8, 0.5, 0.1];
    let members = [z.clone(), z.clone(), z.clone()];
    for i in 0..members.len() {
        for j in (i + 1)..members.len() {
            assert_eq!(latent_cosine_distance(&members[i], &members[j]), 0.0);
        }
    }
    // control sanity: a moved interface (a different proxy) is detected as such
    let moved = vec![0.3, -0.8, 0.5, -0.9];
    assert!(latent_cosine_distance(&z, &moved) > 0.0);
}

#[test]
fn the_two_equal_weight_implementations_agree_exactly() {
    // `bayes::equal_weight_predictive` (Stage 4 reference) and
    // `distill::EnsemblePrior` at epsilon = 0 (Stage 2) are the same estimator:
    // the uniform mean of member probabilities. If they ever disagree, one of
    // them has quietly become a weighted/logit pooling.
    let members: Vec<Vec<f64>> = vec![
        vec![0.7, 0.2, 0.1],
        vec![0.1, 0.8, 0.1],
        vec![0.25, 0.25, 0.5],
    ];
    let refs: Vec<&[f64]> = members.iter().map(|m| m.as_slice()).collect();
    let via_bayes = equal_weight_predictive(&refs);
    let prior = EnsemblePrior::new("base", vec![1, 2, 3], 0.0).unwrap();
    let via_distill = prior.predictive_from_probs(&members).unwrap();
    for (u, v) in via_bayes.iter().zip(&via_distill) {
        assert!(
            (u - v).abs() < 1e-12,
            "implementations disagree: {via_bayes:?} vs {via_distill:?}"
        );
    }
    assert!((via_bayes[0] - (0.7 + 0.1 + 0.25) / 3.0).abs() < 1e-15);
}

#[test]
fn smoothing_is_exactly_the_declared_repair() {
    let prior = EnsemblePrior::new("base", vec![1, 2], 0.01).unwrap();
    let members = vec![vec![1.0, 0.0], vec![1.0, 0.0]];
    let p = prior.predictive_from_probs(&members).unwrap();
    // the zero-probability class sits exactly at the floor eps/K = 0.005:
    // smoothing repairs the log-score singularity and nothing more.
    assert!((p[1] - 0.005).abs() < 1e-15, "{p:?}");
    assert!((p[0] - 0.995).abs() < 1e-15);
    // at eps = 0 there is no repair and the zero is preserved
    let raw = EnsemblePrior::new("base", vec![1, 2], 0.0)
        .unwrap()
        .predictive_from_probs(&members)
        .unwrap();
    assert_eq!(raw, vec![1.0, 0.0]);
}

#[test]
fn temperature_refit_moves_the_served_predictive() {
    // Stage 2b item 8's premise, at unit scale: an fp32-fitted temperature is
    // not the quantized predictive's, so the plan refits after quantization.
    // Here: refitting (or setting) T changes the predictive the record serves.
    let mut prior = EnsemblePrior::new("base", vec![5], 0.0).unwrap();
    let z = vec![vec![3.0, 0.0]];
    let cold = prior.predictive_from_logits(&z).unwrap();
    prior.set_temperatures(vec![3.0]).unwrap();
    let hot = prior.predictive_from_logits(&z).unwrap();
    assert!(cold[0] > hot[0], "T=3 must flatten: {cold:?} vs {hot:?}");
    assert!((cold.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    assert!((hot.iter().sum::<f64>() - 1.0).abs() < 1e-15);
}
