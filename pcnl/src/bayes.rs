//! Stage 3–4 of `pcnl/RESEARCH_PLAN.md`: the sequential posterior update (SPU)
//! and the three exact references it is measured against.
//!
//! The plan's correction is this module's reason to exist. For a forward anchor
//! `KL(p_prior ‖ q)` the per-input optimum is a **Dirichlet posterior mean**,
//! not an exponential tilt; the **member-reweighted mixture** is the exact
//! reference for the declared ensemble hypothesis space; and `p·e^{N P̂}` is
//! exact for a *count* reward, not for the log-score reward the external design
//! states. All three live here so a run can report their gaps instead of
//! asserting one of them as "the posterior".
//!
//! Every quantity is per input `x`; [`member_weights`] is the one place the
//! joint-over-inputs weight appears, because it is shared across inputs and
//! applying the per-input update independently is *not* the joint posterior.
//! The prior predictive the ensemble forms before any new data arrive is
//! [`equal_weight_predictive`]: the uniform mean of the members' probability
//! distributions, each weighted `1/M`. Logit-weighted and otherwise weighted
//! ensemble pooling is paused in the plan and appears nowhere here.
//!
//! The objective, with `q` a softmax over `Y` classes:
//!
//! ```text
//! L_SPU(φ) = Σ_x [ −Σ_y n_xy log q_φ(y|x) + κ KL(p_prior(·|x) ‖ q_φ(·|x)) ] ≥ 0
//! ```
//!
//! Both terms are nonnegative, and the logit gradient is
//! `(N_x + κ) q_y − (n_xy + κ p_prior(y|x))`, which vanishes exactly at [`q_dir`].
//! The estimator in [`EsEstimate`] is a declared comparator: it estimates the
//! gradient of a *smoothed* loss, and its bias is `O(σ²)`.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Label counts `n_xy` for one input: `counts[label] += 1`.
///
/// Panics on a label outside `0..classes` — a class index that the model cannot
/// represent is a caller bug, not a zero-probability event.
pub fn counts(labels: &[usize], classes: usize) -> Vec<f64> {
    let mut n = vec![0.0; classes];
    for &y in labels {
        assert!(y < classes, "label {y} outside 0..{classes}");
        n[y] += 1.0;
    }
    n
}

/// `N_x = Σ_y n_xy`.
pub fn total(n: &[f64]) -> f64 {
    n.iter().sum()
}

/// The empirical label frequency `P̂_y = n_y / N`, with `P̂ = 0` at `N = 0`.
///
/// At `N = 0` the empirical frequency is undefined; returning zero keeps
/// [`q_dir`] equal to the prior, which is the limit the closed form takes.
pub fn empirical(n: &[f64]) -> Vec<f64> {
    let s = total(n);
    if s == 0.0 {
        return vec![0.0; n.len()];
    }
    n.iter().map(|v| v / s).collect()
}

/// Numerically stable softmax over logits.
pub fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// `KL(p ‖ q) = Σ p log(p/q)`, with `0 log 0 = 0`.
pub fn forward_kl(p: &[f64], q: &[f64]) -> f64 {
    assert_eq!(p.len(), q.len(), "KL over different supports");
    p.iter()
        .zip(q)
        .map(|(&pi, &qi)| if pi > 0.0 { pi * (pi / qi).ln() } else { 0.0 })
        .sum()
}

/// `KL(p ‖ q)` written in the form the plan's derivation differentiates:
/// `−Σ p log q + Σ p log p`. Equal to [`forward_kl`] up to floating point; kept
/// separate because the two halves are separately useful (the cross-entropy is
/// the trained term, the `Σ p log p` is the `q`-independent constant).
pub fn cross_entropy_minus_entropy(p: &[f64], q: &[f64]) -> f64 {
    let mut ce = 0.0;
    let mut neg_ent = 0.0;
    for (&pi, &qi) in p.iter().zip(q) {
        if pi > 0.0 {
            ce -= pi * qi.ln();
            neg_ent += pi * pi.ln();
        }
    }
    ce + neg_ent
}

/// **Proposition 1 (exact).** The per-input optimum of the forward-anchored
/// objective, i.e. the Dirichlet posterior predictive mean
///
/// ```text
/// q_dir(y|x) = (N_x P̂_x(y) + κ p_prior(y|x)) / (N_x + κ).
/// ```
///
/// With `N = 0` this is the prior; with `κ → 0` it is the empirical frequency;
/// with `κ → ∞` it is the prior again. It is also the unique maximiser of
/// `J_x(q) = Σ P̂ log q − (κ/N) KL(p_prior ‖ q)` on the simplex.
pub fn q_dir(n: &[f64], p_prior: &[f64], kappa: f64) -> Vec<f64> {
    assert_eq!(
        n.len(),
        p_prior.len(),
        "counts and prior disagree on classes"
    );
    assert!(kappa > 0.0, "the anchor's pseudo-count must be positive");
    let ntot = total(n);
    n.iter()
        .zip(p_prior)
        .map(|(&ny, &py)| (ny + kappa * py) / (ntot + kappa))
        .collect()
}

/// **The external closed form.** `q_ent ∝ p_prior · exp(N P̂ / τ)`.
///
/// Exact for the linear/count reward `r(y) = N P̂(y)` (additive in logits by
/// `N P̂/τ`), and *not* the optimum of the log-score objective — see
/// [`q_exact`] and the `2×2` canary in `tests/update_exactness.rs`.
pub fn q_ent(n: &[f64], p_prior: &[f64], tau: f64) -> Vec<f64> {
    assert_eq!(
        n.len(),
        p_prior.len(),
        "counts and prior disagree on classes"
    );
    assert!(tau > 0.0, "the temperature must be positive");
    let ntot = total(n);
    let z: Vec<f64> = n
        .iter()
        .zip(p_prior)
        .map(|(&ny, &py)| {
            let phat = if ntot == 0.0 { 0.0 } else { ny / ntot };
            py.ln() + ntot * phat / tau
        })
        .collect();
    softmax(&z)
}

/// `L_SPU` at one input. Both terms are nonnegative, so the value is `≥ 0`.
pub fn spu_loss(n: &[f64], p_prior: &[f64], q: &[f64], kappa: f64) -> f64 {
    assert_eq!(n.len(), q.len());
    assert_eq!(p_prior.len(), q.len());
    let nll: f64 = n
        .iter()
        .zip(q)
        .map(|(&ny, &qy)| if ny > 0.0 { -ny * qy.ln() } else { 0.0 })
        .sum();
    nll + kappa * forward_kl(p_prior, q)
}

/// `∂L_SPU/∂z_y = (N + κ) q_y − (n_y + κ p_prior,y)`, which is zero exactly at
/// [`q_dir`]. Returned in class order; the sum is zero, as it must be for a
/// softmax parameterisation.
pub fn spu_logit_grad(n: &[f64], p_prior: &[f64], q: &[f64], kappa: f64) -> Vec<f64> {
    assert_eq!(n.len(), q.len());
    assert_eq!(p_prior.len(), q.len());
    let ntot = total(n);
    n.iter()
        .zip(p_prior)
        .zip(q)
        .map(|((&ny, &py), &qy)| (ntot + kappa) * qy - (ny + kappa * py))
        .collect()
}

/// The ensemble predictive as a statistical sample mean over members:
///
/// ```text
/// p_prior(y|x) = (1/M) Σ_i p_i(y|x)
/// ```
///
/// where each `p_i` is member `i`'s own calibrated **probability** distribution.
/// Every member enters with weight exactly `1/M`. This is the sole active
/// ensemble estimator in `pcnl/RESEARCH_PLAN.md` (2026-12-11d): member logits
/// are never averaged, and no member is weighted by fit, entropy or any other
/// score when this predictive is formed. Logit-averaged / logit-weighted
/// pooling and the exponential, Wilks and inverse-entropy weight rules are
/// **paused** in that plan — the functions implementing some of them remain in
/// the crate as history, but nothing here calls them.
///
/// This is distinct from [`q_exact`]: there the weights are a *posterior* over
/// members given new data (`w'_i`, starting from the uniform prior `1/M`), not
/// an estimator of the prior predictive from the ensemble sample.
pub fn equal_weight_predictive(members: &[&[f64]]) -> Vec<f64> {
    assert!(
        !members.is_empty(),
        "an ensemble predictive needs at least one member"
    );
    let classes = members[0].len();
    for m in members {
        assert_eq!(m.len(), classes, "members disagree on classes");
    }
    let inv_m = 1.0 / members.len() as f64;
    q_exact(members, &vec![inv_m; members.len()])
}

/// Member posterior weights over the **whole** new data set:
///
/// ```text
/// w'_i ∝ w_i · Π_x Π_y p_i(y|x)^{n_xy}
/// ```
///
/// `members[i][x][y]` is member `i`'s calibrated predictive at input `x`, and
/// `counts[x][y]` is that input's count vector. This is the exact Bayes
/// reweighting for the declared member hypothesis space; it is *not*
/// `p·e^{N P̂}` except in degenerate cases (`M = 1`, identical members).
/// In this plan the prior `w` fed in here is uniform (`w_i = 1/M`, matching
/// [`equal_weight_predictive`]); the non-uniform `w'_i` that comes out is a
/// posterior over members given `D_new`, never a weighting applied to members'
/// logits or to the prior predictive.
pub fn member_weights(w: &[f64], members: &[Vec<Vec<f64>>], counts: &[Vec<f64>]) -> Vec<f64> {
    assert_eq!(w.len(), members.len(), "one prior weight per member");
    let logw: Vec<f64> = members
        .iter()
        .zip(w)
        .map(|(rows, &wi)| {
            assert_eq!(rows.len(), counts.len(), "member rows and inputs disagree");
            let mut acc = wi.ln();
            for (probs, n) in rows.iter().zip(counts) {
                assert_eq!(probs.len(), n.len(), "member classes and counts disagree");
                for (&py, &ny) in probs.iter().zip(n) {
                    if ny > 0.0 {
                        acc += ny * py.ln();
                    }
                }
            }
            acc
        })
        .collect();
    let m = logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logw.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// The member-reweighted mixture `q_exact(y|x) = Σ_i w'_i p_i(y|x)`.
///
/// This is the exact Bayes posterior predictive for the declared member
/// hypothesis space. It is the object Stage 3's distilled update is measured
/// against — the prior student cannot carry `w'_i`, and that gap is the result.
/// With `w'_i = 1/M` it reduces to [`equal_weight_predictive`], the prior
/// predictive; the reweighting is a posterior statement about new data, not a
/// logit-weighting scheme (paused in the plan).
pub fn q_exact(members: &[&[f64]], w_prime: &[f64]) -> Vec<f64> {
    assert_eq!(members.len(), w_prime.len(), "one weight per member");
    let classes = members.first().map(|m| m.len()).unwrap_or(0);
    for m in members {
        assert_eq!(m.len(), classes, "members disagree on classes");
    }
    let mut q = vec![0.0; classes];
    for (m, &wi) in members.iter().zip(w_prime) {
        for (qy, &py) in q.iter_mut().zip(*m) {
            *qy += wi * py;
        }
    }
    q
}

/// One group-normalised score-function estimate of the **loss** gradient at
/// `logits`, i.e. of `∇_z E_ε[−log q(z+ε)(y*)]`.
///
/// The estimator draws `G` perturbations `z̃_g = z + ε_g`, scores the observed
/// label `target`, and averages `−(1/G) Σ A_g ε_g / σ²` with
/// `A_g = (R_g − R̄)/sd(R)` and `π(z̃|z) = N(z, σ²)`. Because
/// `∇_z log π(z̃|z) = ε/σ²` and `R = log q(z̃)(y*)`, the estimate points along
/// the **descent** direction of the log-score loss — it is `+∇` of the loss and
/// `−∇` of the log-likelihood. That is **not** the exact gradient of the
/// unsmoothed loss: its bias is `O(σ²)`, and group normalisation is a
/// baseline/scale heuristic that is consistent as `G → ∞` but biased at finite
/// `G`. Compare it with `q − e_y`, not with `e_y − q`
/// ([`loglik_logit_grad`] returns the latter).
///
/// [`EsEstimate::grad`] is the normalised direction; [`EsEstimate::scaled`]
/// multiplies it by the sample `sd(R)` so it can be compared with the analytic
/// gradient's magnitude.
#[derive(Clone, Debug)]
pub struct EsEstimate {
    /// Group-normalised gradient estimate (unit-free direction).
    pub grad: Vec<f64>,
    /// Sample standard deviation of the rewards, the scale group normalisation
    /// divided out.
    pub score_sd: f64,
    /// Mean reward (the baseline).
    pub mean_reward: f64,
}

impl EsEstimate {
    /// The estimate with the group-normalisation scale restored.
    pub fn scaled(&self) -> Vec<f64> {
        self.grad.iter().map(|g| g * self.score_sd).collect()
    }
}

/// Settings for [`es_gradient`]: declared per arm, never tuned on test rows.
#[derive(Clone, Copy, Debug)]
pub struct EsConfig {
    /// Perturbation standard deviation.
    pub sigma: f64,
    /// Group size `G`.
    pub group: usize,
    /// RNG seed (the crate is deterministic by policy).
    pub seed: u64,
}

/// Run the declared perturbation arm; see [`EsEstimate`] for what it is and is
/// not.
pub fn es_gradient(logits: &[f64], target: usize, cfg: &EsConfig) -> EsEstimate {
    assert!(cfg.sigma > 0.0, "σ must be positive");
    assert!(cfg.group > 1, "a group needs at least two samples");
    assert!(target < logits.len(), "target class outside the logits");
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let normal = StandardNormal;
    let mut rewards = Vec::with_capacity(cfg.group);
    let mut epsilons: Vec<Vec<f64>> = Vec::with_capacity(cfg.group);
    for _ in 0..cfg.group {
        let eps: Vec<f64> = (0..logits.len())
            .map(|_| cfg.sigma * <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng))
            .collect();
        let tilted: Vec<f64> = logits.iter().zip(&eps).map(|(z, e)| z + e).collect();
        let q = softmax(&tilted);
        rewards.push(q[target].ln());
        epsilons.push(eps);
    }
    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / rewards.len() as f64;
    let sd = var.sqrt();
    let mut grad = vec![0.0; logits.len()];
    if sd == 0.0 {
        return EsEstimate {
            grad,
            score_sd: 0.0,
            mean_reward: mean,
        };
    }
    let inv = 1.0 / (cfg.group as f64 * cfg.sigma * cfg.sigma);
    for (r, eps) in rewards.iter().zip(&epsilons) {
        let adv = (r - mean) / sd;
        for (g, e) in grad.iter_mut().zip(eps) {
            *g -= adv * e * inv;
        }
    }
    EsEstimate {
        grad,
        score_sd: sd,
        mean_reward: mean,
    }
}

/// Exact gradient of the log-likelihood of one observed label with respect to
/// the logits: `∂ log q(y*|z)/∂z = e_{y*} − softmax(z)`.
///
/// This is the analytic direction the perturbation arm is compared with (gate
/// G6). It is scale-free, so the comparison is a cosine and a projected
/// relative error, not an equality.
pub fn loglik_logit_grad(logits: &[f64], target: usize) -> Vec<f64> {
    assert!(target < logits.len(), "target class outside the logits");
    let p = softmax(logits);
    let mut g: Vec<f64> = p.iter().map(|v| -v).collect();
    g[target] += 1.0;
    g
}

// ── replay modes (Stage 3, gate G7) ───────────────────────────────────────

/// Which part of the member forward was frozen when the update was applied,
/// i.e. which part of the recorded rollout stays the served one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayMode {
    /// Base, interface adapter and readout frozen apart from the readout move.
    /// The recorded hidden states are still the served ones, so replay is exact.
    ReadoutOnly,
    /// The interface adapter moved with the readout. Hidden states change, the
    /// recorded ones are stale, and the drift is reported until a refresh.
    ReadoutAndInterface,
    /// The base or a full member moved. No replay is defined; the plan does not
    /// run this arm, and [`replay`] refuses it rather than pretending.
    FullMember,
}

/// The declared two-stage member forward of the plan: a frozen base
/// `h = W_b x`, a rank-`r` interface adapter `+ B A x`, and a readout
/// `z = h W_r`. All matrices are row-major.
#[derive(Clone, Debug)]
pub struct StagedHead {
    /// Input dimension.
    pub d_in: usize,
    /// Hidden (interface) dimension.
    pub d: usize,
    /// Adapter rank.
    pub r: usize,
    /// Number of classes.
    pub classes: usize,
    /// Frozen base `W_b`, `d × d_in`.
    pub base: Vec<f64>,
    /// Adapter `A`, `r × d_in`.
    pub a: Vec<f64>,
    /// Adapter `B`, `d × r`.
    pub b: Vec<f64>,
    /// Readout `W_r`, `classes × d`.
    pub readout: Vec<f64>,
}

impl StagedHead {
    fn matvec(m: &[f64], rows: usize, cols: usize, x: &[f64], out: &mut [f64]) {
        assert_eq!(m.len(), rows * cols, "matrix shape and storage disagree");
        assert_eq!(x.len(), cols, "input width and matrix disagree");
        assert_eq!(out.len(), rows, "output width and matrix disagree");
        for (i, o) in out.iter_mut().enumerate() {
            *o = m[i * cols..(i + 1) * cols]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum();
        }
    }

    /// `h = W_b x (+ B A x)`. The base term is deterministic; only the second
    /// term depends on `with_interface`.
    pub fn hidden(&self, x: &[f64], with_interface: bool) -> Vec<f64> {
        let mut h = vec![0.0; self.d];
        Self::matvec(&self.base, self.d, self.d_in, x, &mut h);
        if with_interface {
            let mut ax = vec![0.0; self.r];
            Self::matvec(&self.a, self.r, self.d_in, x, &mut ax);
            let mut bax = vec![0.0; self.d];
            Self::matvec(&self.b, self.d, self.r, &ax, &mut bax);
            for (hi, bi) in h.iter_mut().zip(&bax) {
                *hi += bi;
            }
        }
        h
    }

    /// `z = h W_r` for a given hidden state.
    pub fn logits_from_hidden(&self, h: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; self.classes];
        Self::matvec(&self.readout, self.classes, self.d, h, &mut z);
        z
    }

    /// The served logits at `x`.
    pub fn logits(&self, x: &[f64], with_interface: bool) -> Vec<f64> {
        self.logits_from_hidden(&self.hidden(x, with_interface))
    }

    /// The served predictive at `x`.
    pub fn proba(&self, x: &[f64], with_interface: bool) -> Vec<f64> {
        softmax(&self.logits(x, with_interface))
    }
}

/// A rollout recorded before the update: the inputs, the hidden states that
/// were served and the logits they produced.
#[derive(Clone, Debug)]
pub struct ReplayRecord {
    /// Inputs the rollout covers.
    pub inputs: Vec<Vec<f64>>,
    /// Hidden states at record time, one row per input.
    pub hidden: Vec<Vec<f64>>,
    /// Logits at record time, one row per input.
    pub logits: Vec<Vec<f64>>,
}

/// Snapshot the rollout of `head` on `inputs`.
pub fn record(head: &StagedHead, inputs: &[Vec<f64>], with_interface: bool) -> ReplayRecord {
    let hidden: Vec<Vec<f64>> = inputs
        .iter()
        .map(|x| head.hidden(x, with_interface))
        .collect();
    let logits = hidden.iter().map(|h| head.logits_from_hidden(h)).collect();
    ReplayRecord {
        inputs: inputs.to_vec(),
        hidden,
        logits,
    }
}

/// What a replay of a recorded rollout against the current head measured.
#[derive(Clone, Debug)]
pub struct ReplayReport {
    /// The mode that produced this report.
    pub mode: ReplayMode,
    /// `false` for [`ReplayMode::FullMember`], which has no defined replay.
    pub supported: bool,
    /// True iff every recorded hidden state is bit-identical to the current one.
    pub hidden_bit_identical: bool,
    /// `max |h_recorded − h_current|` over inputs and coordinates.
    pub max_hidden_drift: f64,
    /// `max |z_replayed − z_served|` over inputs and classes, where the replayed
    /// logits come from the recorded hidden state.
    pub max_logit_drift: f64,
    /// Mean `KL(served ‖ replayed)` over inputs.
    pub mean_kl: f64,
}

/// Replay a recorded rollout under `mode` and measure its staleness.
///
/// The reference is always the **current** served output on the same inputs:
/// the readout move is not staleness. Under [`ReplayMode::ReadoutOnly`] the
/// frozen hidden state is recomputed and compared bit for bit, and every drift
/// is exactly `0`; under [`ReplayMode::ReadoutAndInterface`] the adapter has
/// moved, the recorded hidden is stale, and the drift is measured. Refreshing
/// means recording again, after which the drift is `0` by construction.
pub fn replay(mode: ReplayMode, rec: &ReplayRecord, current: &StagedHead) -> ReplayReport {
    if mode == ReplayMode::FullMember {
        return ReplayReport {
            mode,
            supported: false,
            hidden_bit_identical: false,
            max_hidden_drift: f64::NAN,
            max_logit_drift: f64::NAN,
            mean_kl: f64::NAN,
        };
    }
    let with_interface = mode == ReplayMode::ReadoutAndInterface;
    let mut identical = true;
    let mut max_h = 0.0_f64;
    let mut max_z = 0.0_f64;
    let mut kl_sum = 0.0;
    for (i, x) in rec.inputs.iter().enumerate() {
        let h_now = current.hidden(x, with_interface);
        for (a, b) in rec.hidden[i].iter().zip(&h_now) {
            if a.to_bits() != b.to_bits() {
                identical = false;
            }
            max_h = max_h.max((a - b).abs());
        }
        let z_served = current.logits_from_hidden(&h_now);
        let z_replayed = current.logits_from_hidden(&rec.hidden[i]);
        for (a, b) in z_served.iter().zip(&z_replayed) {
            max_z = max_z.max((a - b).abs());
        }
        kl_sum += forward_kl(&softmax(&z_served), &softmax(&z_replayed));
    }
    ReplayReport {
        mode,
        supported: true,
        hidden_bit_identical: identical,
        max_hidden_drift: max_h,
        max_logit_drift: max_z,
        mean_kl: if rec.inputs.is_empty() {
            0.0
        } else {
            kl_sum / rec.inputs.len() as f64
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_empirical_agree() {
        let n = counts(&[1, 1, 0], 2);
        assert_eq!(n, vec![1.0, 2.0]);
        assert_eq!(empirical(&n), vec![1.0 / 3.0, 2.0 / 3.0]);
        assert_eq!(empirical(&[0.0, 0.0]), vec![0.0, 0.0]);
    }

    #[test]
    fn dirichlet_reduces_to_prior_and_frequency() {
        let prior = [0.3, 0.7];
        let n = [1.0, 3.0];
        let d = q_dir(&n, &prior, 1e-12);
        assert!((d[0] - 0.25).abs() < 1e-9);
        let d = q_dir(&n, &prior, 1e12);
        assert!((d[0] - prior[0]).abs() < 1e-9);
        let d = q_dir(&[0.0, 0.0], &prior, 5.0);
        assert!((d[0] - prior[0]).abs() < 1e-12);
    }

    #[test]
    fn gradient_vanishes_at_the_closed_form() {
        let prior = [0.4, 0.6];
        let n = [2.0, 1.0];
        let kappa = 3.0;
        let q = q_dir(&n, &prior, kappa);
        let g = spu_logit_grad(&n, &prior, &q, kappa);
        for v in &g {
            assert!(v.abs() < 1e-12, "gradient at the optimum: {v}");
        }
        assert!((g.iter().sum::<f64>()).abs() < 1e-12);
    }

    #[test]
    fn spu_loss_is_nonnegative() {
        let prior = [0.5, 0.5];
        let n = [0.0, 4.0];
        for eps in [0.0, 0.2, 0.9] {
            let q = [eps, 1.0 - eps];
            let l = spu_loss(&n, &prior, &q, 1.0);
            assert!(l >= -1e-12, "loss {l} at q={q:?}");
        }
    }

    #[test]
    fn kl_forms_agree() {
        let p = [0.2, 0.5, 0.3];
        let q = [0.1, 0.6, 0.3];
        let a = forward_kl(&p, &q);
        let b = cross_entropy_minus_entropy(&p, &q);
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    #[test]
    fn equal_weight_predictive_is_the_uniform_probability_mean() {
        // The plan's sole active ensemble estimator (2026-12-11d): probabilities
        // averaged with weight 1/M each — never logits, never fit/entropy weights.
        let a = [0.9, 0.1];
        let b = [0.1, 0.9];
        assert_eq!(equal_weight_predictive(&[&a, &b]), vec![0.5, 0.5]);
        let c = [0.25, 0.75];
        let p = equal_weight_predictive(&[&a, &b, &c]);
        assert!((p[0] - 1.25 / 3.0).abs() < 1e-15 && (p[1] - 1.75 / 3.0).abs() < 1e-15);
        // a single member is itself, and the mean of probabilities is a distribution
        assert_eq!(equal_weight_predictive(&[&a]), a.to_vec());
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // it is the uniform case of q_exact, not the posterior-reweighted one
        let w = member_weights(
            &[0.5, 0.5],
            &[vec![a.to_vec()], vec![b.to_vec()]],
            &[vec![0.0, 1.0]],
        );
        assert_ne!(equal_weight_predictive(&[&a, &b]), q_exact(&[&a, &b], &w));
    }

    fn toy_head() -> StagedHead {
        // d_in = 2, d = 3, r = 2, classes = 2.
        StagedHead {
            d_in: 2,
            d: 3,
            r: 2,
            classes: 2,
            base: vec![0.5, -0.2, 0.1, 0.7, -0.3, 0.4],
            a: vec![0.2, -0.1, 0.3, 0.25],
            b: vec![0.6, -0.4, 0.1, 0.5, -0.2, 0.3],
            readout: vec![0.4, -0.3, 0.2, -0.1, 0.5, -0.6],
        }
    }

    #[test]
    fn readout_only_replay_is_bit_identical() {
        // G7 (i): once the readout has moved, the frozen hidden state is still
        // the served one, so the replay has zero drift — exactly, bitwise.
        let mut head = toy_head();
        let inputs = vec![vec![0.3, -0.7], vec![1.0, 0.2], vec![-0.4, 0.9]];
        let rec = record(&head, &inputs, false);
        head.readout[0] += 0.35;
        head.readout[5] -= 0.15;
        let rep = replay(ReplayMode::ReadoutOnly, &rec, &head);
        assert!(rep.supported);
        assert!(rep.hidden_bit_identical);
        assert_eq!(rep.max_hidden_drift, 0.0);
        assert_eq!(rep.max_logit_drift, 0.0);
        assert_eq!(rep.mean_kl, 0.0);
    }

    #[test]
    fn interface_replay_drift_is_measured_and_refresh_clears_it() {
        // G7 (ii): the adapter move invalidates the recorded hidden state; the
        // drift is a positive number, and recording again clears it.
        let mut head = toy_head();
        let inputs = vec![vec![0.3, -0.7], vec![1.0, 0.2], vec![-0.4, 0.9]];
        let rec = record(&head, &inputs, true);
        head.b[0] += 0.8;
        let rep = replay(ReplayMode::ReadoutAndInterface, &rec, &head);
        assert!(rep.supported);
        assert!(!rep.hidden_bit_identical);
        assert!(rep.max_hidden_drift > 0.0);
        assert!(rep.max_logit_drift > 0.0);
        assert!(rep.mean_kl > 0.0);
        let rec2 = record(&head, &inputs, true);
        let rep2 = replay(ReplayMode::ReadoutAndInterface, &rec2, &head);
        assert!(rep2.hidden_bit_identical);
        assert_eq!(rep2.max_logit_drift, 0.0);
    }

    #[test]
    fn full_member_replay_is_refused() {
        let head = toy_head();
        let rec = record(&head, &[vec![0.1, 0.2]], true);
        let rep = replay(ReplayMode::FullMember, &rec, &head);
        assert!(!rep.supported);
        assert!(rep.max_logit_drift.is_nan());
    }

    #[test]
    fn loglik_gradient_is_e_minus_q() {
        let z = [0.2, -0.5, 0.9];
        let p = softmax(&z);
        for y in 0..3 {
            let g = loglik_logit_grad(&z, y);
            for (i, &gi) in g.iter().enumerate() {
                let want = if i == y { 1.0 - p[i] } else { -p[i] };
                assert!((gi - want).abs() < 1e-12, "y={y} i={i}: {gi} vs {want}");
            }
            assert!(g.iter().sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn single_member_is_the_member() {
        let m = vec![0.25, 0.75];
        let w = member_weights(&[1.0], &[vec![m.clone()]], &[vec![3.0, 1.0]]);
        assert!((w[0] - 1.0).abs() < 1e-15);
        let q = q_exact(&[&m], &w);
        assert_eq!(q, m);
    }
}
