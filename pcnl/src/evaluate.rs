//! Stage 7 of [`RESEARCH_PLAN.md`](../../RESEARCH_PLAN.md): cross-evaluation of
//! proposed answers and the joint "two or more correct" event.
//!
//! Each member keeps its proposal head and gains an evaluator head `e_k(x, a)`:
//! the probability that the candidate answer `a` to prompt `x` is correct. The
//! evaluator reads the prompt and the answer, never the proposer's identity or
//! logits, so it scores answers and not members.
//!
//! The load-bearing rule is structural: a member's evaluator is trained and
//! scored on answers proposed by **other** members only. [`Evaluator::fit_cross`]
//! refuses a self-pair by name ([`SelfEvaluation`]) instead of silently scoring
//! it, so no reward from member `k`'s own answer can reach `k`'s evaluator.
//!
//! The joint output is `J(S) = P(at least two answers in S are correct)`. It is
//! **not** a product of marginals: the declared estimator is a one-parameter
//! independence/comonotone mixture. With probability `1 - w` the answers are
//! independent; with probability `w` they are drawn from one common uniform
//! `V`, `correct_i = [V < p_i]` (the comonotone coupling), so every marginal is
//! exactly `p_i` in both components. `w` is fitted to the measured mean pairwise
//! co-correctness (`fit_dependence`). `w = 0` is the independence product, which
//! is the declared comparator. Every reported `J` is checked against its
//! marginals-only Fréchet interval (`frechet_bounds`, `coherent`): a value
//! outside it is incoherent and must not be reported.
//!
//! Training of the evaluator follows the plan's standing rule: direct backprop
//! on a proper score is primary (`fit_log_score`), and REINFORCE on the realized
//! decision reward is the declared comparator (`fit_decision`). Both read only
//! labelled rows; the evaluator is frozen at serving time.
//!
//! Stage 7b adds two declared feature sets over the same refusal and the same
//! mask: [`pair_features_with_belief`] appends the proposer's stated probability
//! for the answer it gave, and [`belief_features`] keeps that coordinate alone
//! (the recalibration-only comparator). Neither reads the judge's own answer.

/// A member was asked to evaluate its own answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelfEvaluation {
    /// The evaluator's member index.
    pub judge: usize,
    /// The proposer's member index, equal to `judge`.
    pub proposer: usize,
}

impl std::fmt::Display for SelfEvaluation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "UK-XEVAL-SELF: member {} may not evaluate its own answer (no judge in his own cause)",
            self.judge
        )
    }
}

impl std::error::Error for SelfEvaluation {}

/// Refuse a self-pair by name. This is the single gate every cross-evaluation
/// path goes through.
pub fn check_pair(judge: usize, proposer: usize) -> Result<(), SelfEvaluation> {
    if judge == proposer {
        Err(SelfEvaluation { judge, proposer })
    } else {
        Ok(())
    }
}

/// The off-diagonal `(judge, proposer)` pairs of an `n`-member ensemble, in a
/// fixed order. A pair is present only when `judge != proposer`.
pub fn cross_pairs(n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)));
    for judge in 0..n {
        for proposer in 0..n {
            if judge != proposer {
                out.push((judge, proposer));
            }
        }
    }
    out
}

/// The pair mask as a reusable object: `allows(judge, proposer)` is exactly
/// `judge != proposer`, and [`PairMask::pairs`] is [`cross_pairs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairMask {
    n: usize,
}

impl PairMask {
    pub fn new(n: usize) -> Self {
        Self { n }
    }

    pub fn members(&self) -> usize {
        self.n
    }

    pub fn allows(&self, judge: usize, proposer: usize) -> bool {
        judge < self.n && proposer < self.n && judge != proposer
    }

    pub fn pairs(&self) -> Vec<(usize, usize)> {
        cross_pairs(self.n)
    }
}

/// `[x, one_hot(answer)]`: the features an evaluator may read. The proposer's
/// identity and logits are deliberately absent.
pub fn pair_features(x: &[f64], answer: usize, classes: usize) -> Vec<f64> {
    let mut z = Vec::with_capacity(x.len() + classes);
    z.extend_from_slice(x);
    z.extend(std::iter::repeat(0.0).take(classes));
    if answer < classes {
        z[x.len() + answer] = 1.0;
    }
    z
}

/// The logit of a probability, clipped away from the two ends so a saturated
/// member predictive cannot produce an infinite feature.
pub fn safe_logit(p: f64) -> f64 {
    let q = p.clamp(1e-6, 1.0 - 1e-6);
    (q / (1.0 - q)).ln()
}

/// Stage 7b arm A: `[x, one_hot(answer), logit(p)]`, where `p` is the
/// proposer's stated probability for the answer it gave. The proposer's identity
/// and logits stay absent, and the judge's own answer never appears.
pub fn pair_features_with_belief(x: &[f64], answer: usize, classes: usize, p: f64) -> Vec<f64> {
    let mut z = pair_features(x, answer, classes);
    z.push(safe_logit(p));
    z
}

/// Stage 7b arm B: `[logit(p)]`, the recalibration-only comparator.
pub fn belief_features(p: f64) -> Vec<f64> {
    vec![safe_logit(p)]
}

/// Stage 7e arm C's feature selection: the `k` coordinates with the largest
/// absolute point-biserial correlation against any one-vs-rest class indicator
/// of the labelled rows, ties to the lower index. The rule is deterministic, so
/// a rerun selects the same coordinates.
pub fn select_by_correlation(x: &[Vec<f64>], labels: &[usize], k: usize) -> Vec<usize> {
    if x.is_empty() || labels.len() != x.len() || k == 0 {
        return Vec::new();
    }
    let dim = x[0].len();
    let n = x.len() as f64;
    let mean: Vec<f64> = (0..dim)
        .map(|d| x.iter().map(|row| row[d]).sum::<f64>() / n)
        .collect();
    let classes = labels.iter().copied().max().map_or(0, |m| m + 1);
    let mut score = vec![0.0f64; dim];
    for d in 0..dim {
        // Standard deviation of the coordinate, so the score is a correlation.
        let var = x
            .iter()
            .map(|row| (row[d] - mean[d]) * (row[d] - mean[d]))
            .sum::<f64>()
            / n;
        let sd = var.sqrt();
        if sd < 1e-12 {
            continue;
        }
        for c in 0..classes {
            let ind: Vec<f64> = labels.iter().map(|&l| f64::from((l == c) as u8)).collect();
            let m_ind = ind.iter().sum::<f64>() / n;
            let cov = x
                .iter()
                .zip(&ind)
                .map(|(row, i)| (row[d] - mean[d]) * (i - m_ind))
                .sum::<f64>()
                / n;
            let sd_ind = (ind.iter().map(|i| (i - m_ind) * (i - m_ind)).sum::<f64>() / n).sqrt();
            if sd_ind < 1e-12 {
                continue;
            }
            let r = (cov / (sd * sd_ind)).abs();
            if r > score[d] {
                score[d] = r;
            }
        }
    }
    let mut idx: Vec<usize> = (0..dim).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    idx.truncate(k.min(dim));
    idx
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// A linear logistic evaluator with separate bias. Deriving it from a seeded
/// initialisation keeps every campaign arm replayable.
#[derive(Debug, Clone)]
pub struct Evaluator {
    w: Vec<f64>,
    b: f64,
}

impl Evaluator {
    /// Deterministic small Gaussian initialisation.
    pub fn new(dim: usize, seed: u64) -> Self {
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let normal = StandardNormal;
        let w = (0..dim)
            .map(|_| 0.01 * <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng))
            .collect();
        Self { w, b: 0.0 }
    }

    pub fn dim(&self) -> usize {
        self.w.len()
    }

    pub fn weights(&self) -> &[f64] {
        &self.w
    }

    pub fn bias(&self) -> f64 {
        self.b
    }

    pub fn logit(&self, z: &[f64]) -> f64 {
        debug_assert_eq!(z.len(), self.w.len());
        self.w.iter().zip(z).map(|(w, x)| w * x).sum::<f64>() + self.b
    }

    pub fn prob(&self, z: &[f64]) -> f64 {
        sigmoid(self.logit(z))
    }

    /// Mean negative log score on `(features, correct)` items. Lower is better.
    pub fn log_score(&self, items: &[(Vec<f64>, bool)]) -> f64 {
        if items.is_empty() {
            return f64::NAN;
        }
        items
            .iter()
            .map(|(z, y)| {
                let e = self.prob(z).clamp(1e-12, 1.0 - 1e-12);
                if *y { -e.ln() } else { -(1.0 - e).ln() }
            })
            .sum::<f64>()
            / items.len() as f64
    }

    /// Mean Brier score on `(features, correct)` items.
    pub fn brier(&self, items: &[(Vec<f64>, bool)]) -> f64 {
        if items.is_empty() {
            return f64::NAN;
        }
        items
            .iter()
            .map(|(z, y)| {
                let e = self.prob(z);
                let t = f64::from(*y as u8);
                (e - t) * (e - t)
            })
            .sum::<f64>()
            / items.len() as f64
    }

    /// Full-batch logistic regression on the log score (proper score, direct
    /// gradient). Returns the final mean log score.
    pub fn fit_log_score(
        &mut self,
        items: &[(Vec<f64>, bool)],
        steps: usize,
        lr: f64,
        _seed: u64,
    ) -> f64 {
        if items.is_empty() {
            return f64::NAN;
        }
        let n = items.len() as f64;
        for _ in 0..steps {
            let mut gw = vec![0.0; self.w.len()];
            let mut gb = 0.0;
            for (z, y) in items {
                let r = self.prob(z) - f64::from(*y as u8);
                for (g, x) in gw.iter_mut().zip(z) {
                    *g += r * x;
                }
                gb += r;
            }
            for (w, g) in self.w.iter_mut().zip(&gw) {
                *w -= lr * g / n;
            }
            self.b -= lr * gb / n;
        }
        self.log_score(items)
    }

    /// Cross-fit: refuse any item whose proposer is `judge`, then fit on the
    /// rest. The refusal is the whole point of the method, so it is an error
    /// and not a silent filter.
    pub fn fit_cross(
        &mut self,
        judge: usize,
        items: &[(usize, Vec<f64>, bool)],
        steps: usize,
        lr: f64,
        seed: u64,
    ) -> Result<f64, SelfEvaluation> {
        for (proposer, _, _) in items {
            check_pair(judge, *proposer)?;
        }
        let flat: Vec<(Vec<f64>, bool)> = items.iter().map(|(_, z, y)| (z.clone(), *y)).collect();
        Ok(self.fit_log_score(&flat, steps, lr, seed))
    }

    /// REINFORCE on the realized decision reward: `+1` for accepting a correct
    /// answer or rejecting a wrong one, `-1` otherwise. A running mean reward is
    /// the baseline. This is the plan's declared RL comparator, not the primary
    /// fit: it optimises the decision, not the probability.
    pub fn fit_decision(
        &mut self,
        items: &[(Vec<f64>, bool)],
        steps: usize,
        lr: f64,
        seed: u64,
    ) -> f64 {
        use rand::Rng;
        use rand::SeedableRng;
        if items.is_empty() {
            return f64::NAN;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let n = items.len() as f64;
        let mut baseline = 0.0f64;
        let mut seen = 0.0f64;
        for _ in 0..steps {
            let mut gw = vec![0.0; self.w.len()];
            let mut gb = 0.0;
            for (z, y) in items {
                let e = self.prob(z);
                let accept: bool = rng.random::<f64>() < e;
                let r = if accept == *y { 1.0 } else { -1.0 };
                let adv = r - baseline;
                let score = (f64::from(accept as u8)) - e;
                for (g, x) in gw.iter_mut().zip(z) {
                    *g += adv * score * x;
                }
                gb += adv * score;
                baseline = 0.98 * baseline + 0.02 * r;
                seen += 1.0;
            }
            debug_assert!(seen > 0.0);
            // Ascent on the decision reward.
            for (w, g) in self.w.iter_mut().zip(&gw) {
                *w += lr * g / n;
            }
            self.b += lr * gb / n;
        }
        self.log_score(items)
    }
}

/// The shipped evaluator (Stage 7f): one weight and one bias on `logit(p)`, where `p`
/// is the proposer's stated probability for the answer it gave.
///
/// Stage 7 measured this object as the only evaluator that beats the proposer's own
/// number (7d's arm B): a peer's opinion of a labelled answer is a calibration map of
/// the number the proposer already emitted, not a prompt-conditioned judgement (7e's
/// G9i). The fit is a damped Newton solve of the one-coordinate logistic likelihood, so it
/// has no learning rate and no step budget that could change a recorded number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibrator {
    w: f64,
    b: f64,
}

impl Calibrator {
    /// Identity: returns the proposer's own probability unchanged.
    pub fn identity() -> Self {
        Self { w: 1.0, b: 0.0 }
    }

    pub fn weights(&self) -> (f64, f64) {
        (self.w, self.b)
    }

    /// Bytes on the wire: two `f64`.
    pub fn bytes(&self) -> usize {
        16
    }

    pub fn logit(&self, p: f64) -> f64 {
        self.w * safe_logit(p) + self.b
    }

    pub fn prob(&self, p: f64) -> f64 {
        1.0 / (1.0 + (-self.logit(p)).exp())
    }

    /// Mean negative log score on `(proposer probability, correct)` items.
    pub fn log_score(&self, items: &[(f64, bool)]) -> f64 {
        if items.is_empty() {
            return f64::NAN;
        }
        items
            .iter()
            .map(|(p, y)| {
                let e = self.prob(*p).clamp(1e-12, 1.0 - 1e-12);
                if *y { -e.ln() } else { -(1.0 - e).ln() }
            })
            .sum::<f64>()
            / items.len() as f64
    }

    /// Damped Newton on the log score; returns the final mean log score.
    pub fn fit(&mut self, items: &[(f64, bool)], iterations: usize, tol: f64) -> f64 {
        if items.is_empty() {
            return f64::NAN;
        }
        let z: Vec<f64> = items.iter().map(|(p, _)| safe_logit(*p)).collect();
        for _ in 0..iterations {
            // Gradient and information (Hessian) of the mean log score.
            let (mut g0, mut g1) = (0.0f64, 0.0f64);
            let (mut h00, mut h01, mut h11) = (0.0f64, 0.0f64, 0.0f64);
            for ((_, y), zi) in items.iter().zip(&z) {
                let e = sigmoid(self.w * zi + self.b);
                let r = e - f64::from(*y as u8);
                let s = e * (1.0 - e);
                g0 += r * zi;
                g1 += r;
                h00 += s * zi * zi;
                h01 += s * zi;
                h11 += s;
            }
            let n = items.len() as f64;
            let (g0, g1) = (g0 / n, g1 / n);
            let (h00, h01, h11) = (h00 / n, h01 / n, h11 / n);
            let det = h00 * h11 - h01 * h01;
            if det.abs() < 1e-18 {
                break;
            }
            // Information is negative definite for a likelihood, so the Newton step on
            // the *score* is H^{-1} g with H the information.
            let d0 = (h11 * g0 - h01 * g1) / det;
            let d1 = (h00 * g1 - h01 * g0) / det;
            // Backtracking keeps a bad start from overshooting the concave objective.
            let before = self.log_score(items);
            let mut step = 1.0f64;
            let (w0, b0) = (self.w, self.b);
            let mut applied = false;
            for _ in 0..40 {
                self.w = w0 - step * d0;
                self.b = b0 - step * d1;
                if self.log_score(items) <= before {
                    applied = true;
                    break;
                }
                step *= 0.5;
            }
            if !applied {
                self.w = w0;
                self.b = b0;
                break;
            }
            if d0.abs().max(d1.abs()) < tol {
                break;
            }
        }
        self.log_score(items)
    }
}

/// Marginals-only Fréchet interval for `P(at least two correct)`:
/// `max(0, max_{i!=j} p_i + p_j - 1) <= J <= min(1, sum_i p_i)`.
pub fn frechet_bounds(p: &[f64]) -> (f64, f64) {
    if p.is_empty() {
        return (0.0, 0.0);
    }
    let mut lower = 0.0f64;
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            lower = lower.max(p[i] + p[j] - 1.0);
        }
    }
    let upper = p.iter().sum::<f64>().min(1.0);
    (lower.max(0.0), upper.max(lower.max(0.0)))
}

/// True when `j` is inside its marginals-only Fréchet interval.
pub fn coherent(p: &[f64], j: f64) -> bool {
    let (lo, hi) = frechet_bounds(p);
    j.is_finite() && j >= lo - 1e-12 && j <= hi + 1e-12
}

/// `P(at least two correct)` under independence: `1 - P(0) - P(1)`.
pub fn independence_joint(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 0.0;
    }
    let mut p0 = 1.0f64;
    for &q in p {
        p0 *= 1.0 - q;
    }
    let mut p1 = 0.0f64;
    for (i, &q) in p.iter().enumerate() {
        let mut term = q;
        for (l, &r) in p.iter().enumerate() {
            if l != i {
                term *= 1.0 - r;
            }
        }
        p1 += term;
    }
    (1.0 - p0 - p1).clamp(0.0, 1.0)
}

/// The second-largest marginal. Under the comonotone coupling the event
/// "at least two correct" is exactly `V < p_(2)`.
fn second_largest(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 0.0;
    }
    let mut v = p.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[1]
}

/// Mean pairwise co-correctness under the mixture at weight `w`.
pub fn pair_moment(p: &[f64], w: f64) -> f64 {
    if p.len() < 2 {
        return 0.0;
    }
    let mut acc = 0.0;
    let mut count = 0usize;
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            acc += (1.0 - w) * p[i] * p[j] + w * p[i].min(p[j]);
            count += 1;
        }
    }
    acc / count as f64
}

/// `P(at least two correct)` under the mixture at weight `w`.
pub fn joint_at_least_two(p: &[f64], w: f64) -> f64 {
    if p.len() < 2 {
        return 0.0;
    }
    let w = w.clamp(0.0, 1.0);
    ((1.0 - w) * independence_joint(p) + w * second_largest(p)).clamp(0.0, 1.0)
}

/// Fit the mixture weight `w` in `[0, 1]` so the mean pairwise co-correctness
/// matches the measured value. The moment is linear in `w`, so this is exact.
pub fn fit_dependence(p_sets: &[Vec<f64>], observed: f64) -> f64 {
    let mean = |w: f64| {
        let mut acc = 0.0;
        let mut n = 0usize;
        for p in p_sets {
            if p.len() < 2 {
                continue;
            }
            acc += pair_moment(p, w);
            n += 1;
        }
        if n == 0 { 0.0 } else { acc / n as f64 }
    };
    let m0 = mean(0.0);
    let m1 = mean(1.0);
    if (m1 - m0).abs() < 1e-12 {
        return 0.0;
    }
    ((observed - m0) / (m1 - m0)).clamp(0.0, 1.0)
}

/// Mean pairwise co-correctness of observed answer sets, the moment that
/// `fit_dependence` matches.
pub fn measured_pair_moment(sets: &[Vec<bool>]) -> f64 {
    let mut acc = 0.0;
    let mut n = 0usize;
    for set in sets {
        for i in 0..set.len() {
            for j in (i + 1)..set.len() {
                acc += f64::from((set[i] && set[j]) as u8);
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { acc / n as f64 }
}

/// Area under the ROC curve of `scores` for a binary `labels` vector, with ties
/// counted as one half. This is the ranking measure the review gate uses
/// (Stage 7i): a threshold-free statement of whether a score separates the event
/// from its complement. Returns `0.5` when one class is empty, so an arm with no
/// positives cannot claim discrimination by accident.
pub fn auc(scores: &[f64], labels: &[f64]) -> f64 {
    let pos = labels.iter().filter(|&&l| l > 0.5).count();
    let neg = labels.len() - pos;
    if pos == 0 || neg == 0 {
        return 0.5;
    }
    let mut concordant = 0.0f64;
    for (i, s) in scores.iter().enumerate() {
        if labels[i] <= 0.5 {
            continue;
        }
        for (j, t) in scores.iter().enumerate() {
            if labels[j] > 0.5 {
                continue;
            }
            concordant += if s > t {
                1.0
            } else if (s - t).abs() <= f64::EPSILON {
                0.5
            } else {
                0.0
            };
        }
    }
    concordant / (pos * neg) as f64
}

/// One choice among candidates: the proposers' logits, and the index the judge
/// actually picked. Stage 9's preference target (invariant 13).
pub type PreferenceItem = (Vec<f64>, usize);

/// Preference evaluator: a conditional logit over the candidate answers on one
/// prompt, `q(a) = softmax(b * logit p(a))`.
///
/// The target is the judge's *favourite* answer, not the correct one: `q` is the
/// judge's own distribution renormalised over the proposals it is judging, so it
/// needs no gold label. A shared additive offset cancels in the softmax, so the
/// map has exactly one identifiable parameter `b`; `b = 1` is the untrained map.
#[derive(Clone, Copy, Debug)]
pub struct Preference {
    /// Scale on the proposer's logit. `1.0` is the untrained map.
    pub b: f64,
}

impl Default for Preference {
    fn default() -> Self {
        Self { b: 1.0 }
    }
}

impl Preference {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of bytes a serialized map needs: one `f64`.
    pub fn bytes(&self) -> usize {
        8
    }

    /// Softmax of `b * z` over the candidates.
    pub fn prob(&self, z: &[f64]) -> Vec<f64> {
        if z.is_empty() {
            return Vec::new();
        }
        let s: Vec<f64> = z.iter().map(|v| self.b * v).collect();
        let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|v| (v - max).exp()).collect();
        let sum = e.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        e.iter().map(|v| v / sum).collect()
    }

    /// Mean negative log-likelihood of the chosen candidate.
    pub fn nll(&self, items: &[PreferenceItem]) -> f64 {
        if items.is_empty() {
            return 0.0;
        }
        let mut acc = 0.0;
        for (z, chosen) in items {
            let p = self.prob(z);
            let q = p.get(*chosen).copied().unwrap_or(0.0).max(1e-12);
            acc -= q.ln();
        }
        acc / items.len() as f64
    }

    /// Top-1 agreement: the candidate the map prefers is the one the judge picked.
    pub fn agreement(&self, items: &[PreferenceItem]) -> f64 {
        if items.is_empty() {
            return 0.0;
        }
        let hits = items
            .iter()
            .filter(|(z, chosen)| {
                let p = self.prob(z);
                let best = p
                    .iter()
                    .enumerate()
                    .fold((0usize, f64::NEG_INFINITY), |acc, (i, v)| {
                        if *v > acc.1 { (i, *v) } else { acc }
                    })
                    .0;
                best == *chosen
            })
            .count();
        hits as f64 / items.len() as f64
    }

    /// Fit `b` by conditional-logit likelihood, Adam, deterministic given the data.
    /// The gradient is `E_q[z] - z_chosen`, which is exact for this model.
    pub fn fit(&mut self, items: &[PreferenceItem], steps: usize, lr: f64) -> f64 {
        if items.is_empty() {
            return self.nll(items);
        }
        let (mut m, mut v) = (0.0f64, 0.0f64);
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        for t in 1..=steps {
            let mut g = 0.0;
            for (z, chosen) in items {
                let p = self.prob(z);
                let mean = p.iter().zip(z).map(|(pi, zi)| pi * zi).sum::<f64>();
                g += mean - z.get(*chosen).copied().unwrap_or(0.0);
            }
            g /= items.len() as f64;
            m = b1 * m + (1.0 - b1) * g;
            v = b2 * v + (1.0 - b2) * g * g;
            let mh = m / (1.0 - b1.powi(t as i32));
            let vh = v / (1.0 - b2.powi(t as i32));
            self.b -= lr * mh / (vh.sqrt() + eps);
            self.b = self.b.clamp(1e-3, 1e3);
        }
        self.nll(items)
    }
}

/// One choice among candidates with two per-candidate features: the proposer's
/// logit and the answer-identity score. Stage 10 (invariant 13).
pub type IdentityItem = (Vec<[f64; 2]>, usize);

/// Preference evaluator with an answer-identity feature, `q(a) = softmax(b z(a) +
/// c ln f(a))`.
///
/// Stage 9 used only the proposer's confidence in the answer. That feature is worse
/// than uniform at predicting another member's favourite, so that map could only
/// shrink toward uniform. The second feature describes the answer itself: how often
/// the members propose that label on the fit prompts. `b = 1, c = 0` is Stage 9's
/// map; `b = c = 0` is uniform.
#[derive(Clone, Copy, Debug)]
pub struct IdentityPreference {
    /// Scale on the proposer's logit. `1.0` is Stage 9's untrained map.
    pub b: f64,
    /// Weight on the answer-identity score.
    pub c: f64,
}

impl Default for IdentityPreference {
    fn default() -> Self {
        Self { b: 1.0, c: 0.0 }
    }
}

impl IdentityPreference {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of bytes a serialized map needs: two `f64`.
    pub fn bytes(&self) -> usize {
        16
    }

    /// Softmax of `b * x0 + c * x1` over the candidates.
    pub fn prob(&self, x: &[[f64; 2]]) -> Vec<f64> {
        if x.is_empty() {
            return Vec::new();
        }
        let s: Vec<f64> = x.iter().map(|v| self.b * v[0] + self.c * v[1]).collect();
        let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|v| (v - max).exp()).collect();
        let sum = e.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        e.iter().map(|v| v / sum).collect()
    }

    /// Mean negative log-likelihood of the chosen candidate.
    pub fn nll(&self, items: &[IdentityItem]) -> f64 {
        if items.is_empty() {
            return 0.0;
        }
        let mut acc = 0.0;
        for (x, chosen) in items {
            let p = self.prob(x);
            acc -= p.get(*chosen).copied().unwrap_or(0.0).max(1e-12).ln();
        }
        acc / items.len() as f64
    }

    /// Top-1 agreement: the candidate the map prefers is the one the judge picked.
    pub fn agreement(&self, items: &[IdentityItem]) -> f64 {
        if items.is_empty() {
            return 0.0;
        }
        let hits = items
            .iter()
            .filter(|(x, chosen)| {
                let p = self.prob(x);
                let best = p
                    .iter()
                    .enumerate()
                    .fold((0usize, f64::NEG_INFINITY), |acc, (i, v)| {
                        if *v > acc.1 { (i, *v) } else { acc }
                    })
                    .0;
                best == *chosen
            })
            .count();
        hits as f64 / items.len() as f64
    }

    /// Fit `(b, c)` by conditional-logit likelihood, Adam. The gradient is
    /// `E_q[x] - x_chosen` per feature, which is exact for this model.
    pub fn fit(&mut self, items: &[IdentityItem], steps: usize, lr: f64) -> f64 {
        if items.is_empty() {
            return self.nll(items);
        }
        let (mut mb, mut vb) = (0.0f64, 0.0f64);
        let (mut mc, mut vc) = (0.0f64, 0.0f64);
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        for t in 1..=steps {
            let (mut gb, mut gc) = (0.0f64, 0.0f64);
            for (x, chosen) in items {
                let p = self.prob(x);
                let mut eb = 0.0;
                let mut ec = 0.0;
                for (pi, xi) in p.iter().zip(x) {
                    eb += pi * xi[0];
                    ec += pi * xi[1];
                }
                let ch = x.get(*chosen).copied().unwrap_or([0.0, 0.0]);
                gb += eb - ch[0];
                gc += ec - ch[1];
            }
            gb /= items.len() as f64;
            gc /= items.len() as f64;
            mb = b1 * mb + (1.0 - b1) * gb;
            vb = b2 * vb + (1.0 - b2) * gb * gb;
            mc = b1 * mc + (1.0 - b1) * gc;
            vc = b2 * vc + (1.0 - b2) * gc * gc;
            let c1 = 1.0 - b1.powi(t as i32);
            let c2 = 1.0 - b2.powi(t as i32);
            self.b -= lr * (mb / c1) / ((vb / c2).sqrt() + eps);
            self.c -= lr * (mc / c1) / ((vc / c2).sqrt() + eps);
            // The same `b` domain as `Preference`, so `b=1, c=0` really is that map.
            self.b = self.b.clamp(1e-3, 1e3);
            self.c = self.c.clamp(-1e3, 1e3);
        }
        self.nll(items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logistic_item(z: f64, y: bool) -> (Vec<f64>, bool) {
        (vec![z], y)
    }

    #[test]
    fn self_pairs_are_refused_by_name() {
        let err = check_pair(3, 3).unwrap_err();
        assert_eq!(err.judge, 3);
        assert_eq!(err.proposer, 3);
        assert!(err.to_string().contains("UK-XEVAL-SELF"));
        assert!(check_pair(3, 4).is_ok());
    }

    #[test]
    fn the_mask_is_exactly_the_off_diagonal() {
        let mask = PairMask::new(4);
        assert_eq!(mask.pairs().len(), 12);
        for (j, p) in mask.pairs() {
            assert!(mask.allows(j, p));
            assert_ne!(j, p);
        }
        assert!(!mask.allows(2, 2));
        assert!(!mask.allows(0, 4));
    }

    #[test]
    fn cross_fit_refuses_its_own_answer_and_keeps_the_weights() {
        let mut e = Evaluator::new(1, 7);
        let before = e.weights().to_vec();
        let items = vec![
            (1usize, vec![0.5], true),
            (2usize, vec![-0.5], false),
            (0usize, vec![0.1], true),
        ];
        let err = e.fit_cross(0, &items, 10, 0.1, 1).unwrap_err();
        assert_eq!(err.judge, 0);
        assert_eq!(err.proposer, 0);
        assert_eq!(e.weights(), before.as_slice());
    }

    #[test]
    fn the_comonotone_component_keeps_every_marginal() {
        // The pair moment interpolates between independence and min, and the
        // joint interpolates between the product and the second-largest mass.
        let p = [0.9, 0.6];
        assert!((pair_moment(&p, 0.0) - 0.54).abs() < 1e-12);
        assert!((pair_moment(&p, 1.0) - 0.6).abs() < 1e-12);
        assert!((joint_at_least_two(&p, 0.0) - 0.54).abs() < 1e-12);
        assert!((joint_at_least_two(&p, 1.0) - 0.6).abs() < 1e-12);
        assert!((joint_at_least_two(&p, 0.3) - (0.7 * 0.54 + 0.3 * 0.6)).abs() < 1e-12);
    }

    #[test]
    fn independence_is_the_w_zero_value() {
        let p = [0.5, 0.5, 0.5];
        assert!((independence_joint(&p) - 0.5).abs() < 1e-12);
        // The comparator of a single pair is p_i p_j.
        let p = [0.9, 0.8];
        assert!((independence_joint(&p) - 0.72).abs() < 1e-12);
        assert_eq!(independence_joint(&[0.3]), 0.0);
    }

    #[test]
    fn frechet_bounds_hold_and_refuse_incoherence() {
        let p = [0.9, 0.9];
        let (lo, hi) = frechet_bounds(&p);
        assert!((lo - 0.8).abs() < 1e-12);
        assert!((hi - 1.0).abs() < 1e-12);
        assert!(coherent(&p, 0.9));
        assert!(!coherent(&p, 0.7));
        assert!(!coherent(&p, f64::NAN));
        // Low marginals: the sum is the upper bound, so a large joint is
        // incoherent and a small one is not. The model always stays inside.
        let p3 = [0.2, 0.2, 0.2];
        assert!((frechet_bounds(&p3).1 - 0.6).abs() < 1e-12);
        assert!(!coherent(&p3, 0.9));
        assert!(coherent(&p3, joint_at_least_two(&p3, 0.5)));
        assert!(coherent(&[0.9, 0.9, 0.9], 0.972));
    }

    #[test]
    fn dependence_is_recovered_from_its_own_moment() {
        let p = [0.9, 0.85, 0.7];
        let m = pair_moment(&p, 0.8);
        let w = fit_dependence(&[p.to_vec()], m);
        assert!((w - 0.8).abs() < 1e-9, "w {w}");
        // Zero dependence is the identity of the fit.
        let m0 = pair_moment(&p, 0.0);
        assert!(fit_dependence(&[p.to_vec()], m0).abs() < 1e-9);
    }

    #[test]
    fn dependence_raises_the_joint_event() {
        let p = [0.9, 0.9];
        let j0 = joint_at_least_two(&p, 0.0);
        let j1 = joint_at_least_two(&p, 1.0);
        assert!(j1 > j0 + 1e-6, "{j0} {j1}");
        assert!(coherent(&p, j1));
    }

    #[test]
    fn log_score_fit_learns_a_separable_fixture() {
        let mut e = Evaluator::new(1, 11);
        let items: Vec<(Vec<f64>, bool)> = (0..40)
            .map(|i| {
                let z = (i as f64) / 20.0 - 1.0;
                logistic_item(z, z > 0.0)
            })
            .collect();
        let before = e.log_score(&items);
        let after = e.fit_log_score(&items, 2000, 0.5, 1);
        assert!(after < before, "{before} -> {after}");
        assert!(after < 0.1, "{after}");
        assert!(e.prob(&[1.0]) > 0.5 && e.prob(&[-1.0]) < 0.5);
    }

    #[test]
    fn the_calibrator_is_an_identity_by_default() {
        let c = Calibrator::identity();
        for p in [0.01, 0.3, 0.5, 0.9, 0.999] {
            assert!((c.prob(p) - p).abs() < 1e-9, "{p}");
        }
        assert_eq!(c.bytes(), 16);
    }

    #[test]
    fn the_calibrator_fits_a_miscalibrated_proposer() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        // The proposer is overconfident: truth = sigmoid(0.6*logit(p) - 0.8).
        let items: Vec<(f64, bool)> = (0..600)
            .map(|i| {
                let p = 0.02 + 0.96 * ((i % 25) as f64) / 24.0;
                let truth = sigmoid(0.6 * safe_logit(p) - 0.8);
                let y: bool = rand::Rng::random::<f64>(&mut rng) < truth;
                (p, y)
            })
            .collect();
        let raw = Calibrator::identity().log_score(&items);
        let mut fitted = Calibrator { w: 1.0, b: 0.0 };
        let after = fitted.fit(&items, 50, 1e-12);
        assert!(after < raw, "{raw} -> {after}");
        let (w, _b) = fitted.weights();
        assert!((w - 0.6).abs() < 0.15, "w {w}");
        // A saturated proposer still gives a finite number.
        assert!(fitted.prob(0.0).is_finite() && fitted.prob(1.0).is_finite());
    }

    #[test]
    fn the_calibrator_matches_the_one_coordinate_head() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let items: Vec<(f64, bool)> = (0..300)
            .map(|i| {
                let p = 0.05 + 0.9 * ((i % 10) as f64) / 9.0;
                let y: bool = rand::Rng::random::<f64>(&mut rng) < p * 0.8;
                (p, y)
            })
            .collect();
        let mut cal = Calibrator::identity();
        let cal_nll = cal.fit(&items, 50, 1e-12);
        // The same items as the Stage 7b/7c one-coordinate head, standardised.
        let flat: Vec<(Vec<f64>, bool)> = items
            .iter()
            .map(|(p, y)| (belief_features(*p), *y))
            .collect();
        let mut head = Evaluator::new(1, 3);
        let head_nll = head.fit_log_score(&flat, 4000, 0.5, 1);
        assert!(
            (cal_nll - head_nll).abs() < 1e-3,
            "calibrator {cal_nll} vs head {head_nll}"
        );
    }

    #[test]
    fn correlation_selection_finds_the_informative_coordinates() {
        // Two informative coordinates, one constant, one noise; ties by index.
        let x: Vec<Vec<f64>> = (0..20)
            .map(|i| {
                let v = (i as f64) / 19.0;
                vec![v, 1.0 - v, 0.5, if i % 2 == 0 { 0.1 } else { -0.1 }]
            })
            .collect();
        let labels: Vec<usize> = (0..20).map(|i| usize::from(i < 10)).collect();
        let sel = select_by_correlation(&x, &labels, 2);
        assert_eq!(sel.len(), 2);
        let mut sorted = sel.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1], "{sel:?}");
        assert!(select_by_correlation(&x, &labels, 0).is_empty());
        let empty: Vec<Vec<f64>> = Vec::new();
        assert!(select_by_correlation(&empty, &[], 3).is_empty());
    }

    #[test]
    fn belief_features_append_the_proposer_number() {
        let z = pair_features_with_belief(&[0.5, -1.0], 1, 3, 0.9);
        assert_eq!(z.len(), 2 + 3 + 1);
        assert_eq!(&z[..2], &[0.5, -1.0]);
        assert_eq!(z[3], 1.0);
        assert!((z[5] - safe_logit(0.9)).abs() < 1e-12);
        // Saturated and impossible numbers stay finite.
        assert!(pair_features_with_belief(&[], 0, 2, 0.0)[2].is_finite());
        assert!(pair_features_with_belief(&[], 0, 2, 1.0)[2].is_finite());
        assert_eq!(belief_features(0.5).len(), 1);
        assert!(belief_features(0.5)[0].abs() < 1e-12);
    }

    #[test]
    fn the_belief_arm_can_recalibrate_a_miscalibrated_relation() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let items: Vec<(Vec<f64>, bool)> = (0..400)
            .map(|i| {
                let p = 0.05 + 0.9 * ((i % 20) as f64) / 19.0;
                let truth = sigmoid(1.6 * safe_logit(p) - 0.4);
                let y: bool = rand::Rng::random::<f64>(&mut rng) < truth;
                (belief_features(p), y)
            })
            .collect();
        let raw: f64 = items
            .iter()
            .map(|(z, y)| {
                let p = 1.0 / (1.0 + (-z[0]).exp());
                if *y { -p.ln() } else { -(1.0 - p).ln() }
            })
            .sum::<f64>()
            / items.len() as f64;
        let mut e = Evaluator::new(1, 9);
        let fitted = e.fit_log_score(&items, 2000, 0.5, 1);
        assert!(fitted < raw - 1e-3, "{raw} -> {fitted}");
    }

    #[test]
    fn decision_rl_improves_the_decision_reward() {
        let mut e = Evaluator::new(1, 5);
        let items: Vec<(Vec<f64>, bool)> = (0..40)
            .map(|i| {
                let z = (i as f64) / 20.0 - 1.0;
                logistic_item(z, z > 0.0)
            })
            .collect();
        let acc = |e: &Evaluator| {
            items
                .iter()
                .filter(|(z, y)| (e.prob(z) > 0.5) == *y)
                .count() as f64
                / items.len() as f64
        };
        let before = acc(&e);
        e.fit_decision(&items, 600, 0.2, 3);
        let after = acc(&e);
        assert!(after >= before, "{before} -> {after}");
        assert!(after > 0.9, "{after}");
    }

    #[test]
    fn the_preference_softmax_ignores_a_shared_offset() {
        // Only the differences between candidate logits can matter; `b` is the one
        // identifiable parameter, so scaling is all the map can do.
        let p = Preference::new();
        let a = p.prob(&[-2.0, 0.0, 2.0]);
        let b = Preference::new().prob(&[-1.0, 1.0, 3.0]);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn preference_fit_recovers_a_sharper_map_than_the_proposer() {
        // A judge whose choices come from logits at triple scale trains `b` toward 3.
        let items: Vec<PreferenceItem> = (0..60)
            .map(|i| {
                let z = [((i % 7) as f64) * 0.1 - 0.3, ((i % 5) as f64) * 0.2 - 0.4];
                let q = Preference { b: 3.0 }.prob(&z);
                let chosen = if q[1] >= q[0] { 1 } else { 0 };
                (z.to_vec(), chosen)
            })
            .collect();
        let mut p = Preference::new();
        let before = p.nll(&items);
        let after = p.fit(&items, 400, 0.1);
        assert!(after <= before + 1e-9, "{before} -> {after}");
        assert!(p.b > 1.2, "b should sharpen, got {}", p.b);
    }

    #[test]
    fn preference_fit_diverges_on_deterministic_choices() {
        // Found 2026-12-12x: if the revealed favourite is an argmax, the choice is
        // deterministic and the conditional logit likelihood is monotone in `b` — the
        // MLE is at infinity. This is why the arm samples the favourite instead.
        let items: Vec<PreferenceItem> = (0..80)
            .map(|i| {
                let z = [((i % 9) as f64) * 0.15 - 0.6, -(((i % 6) as f64) * 0.2)];
                let q = Preference::new().prob(&z);
                let chosen = if q[0] >= q[1] { 0 } else { 1 };
                (z.to_vec(), chosen)
            })
            .collect();
        let mut p = Preference::new();
        p.fit(&items, 400, 0.05);
        assert!(
            p.b > 3.0,
            "a deterministic choice set must drive b up, got {}",
            p.b
        );
    }

    #[test]
    fn preference_fit_stays_finite_on_sampled_choices() {
        // A sampled favourite is a genuine choice, so the likelihood has an interior
        // optimum near the generating scale.
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut uniform = |n: usize| -> usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % n.max(1) as u64) as usize
        };
        let items: Vec<PreferenceItem> = (0..200)
            .map(|i| {
                let z = [((i % 9) as f64) * 0.15 - 0.6, -(((i % 6) as f64) * 0.2)];
                let q = Preference::new().prob(&z);
                let u = (uniform(100) as f64) / 100.0;
                let chosen = if u < q[0] { 0 } else { 1 };
                (z.to_vec(), chosen)
            })
            .collect();
        let mut p = Preference::new();
        p.fit(&items, 400, 0.05);
        assert!(p.b.is_finite() && p.b < 3.0, "b ran away to {}", p.b);
    }

    #[test]
    fn preference_agreement_counts_the_top_candidate() {
        let p = Preference::new();
        let items = vec![(vec![2.0, 0.0], 0usize), (vec![0.0, 2.0], 1usize)];
        assert_eq!(p.agreement(&items), 1.0);
        let wrong = vec![(vec![2.0, 0.0], 1usize)];
        assert_eq!(p.agreement(&wrong), 0.0);
    }

    #[test]
    fn preference_reports_eight_bytes() {
        assert_eq!(Preference::new().bytes(), 8);
        assert_eq!(
            Preference::new().b,
            1.0,
            "untrained is the proposer's own number"
        );
    }

    /// xorshift, so the identity tests need no crate.rand seed plumbing.
    fn draw_get(rng: &mut u64, p: &[f64]) -> usize {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let u = (*rng >> 11) as f64 / (1u64 << 53) as f64;
        let mut acc = 0.0;
        for (i, q) in p.iter().enumerate() {
            acc += q;
            if u <= acc {
                return i;
            }
        }
        p.len().saturating_sub(1)
    }

    #[test]
    fn identity_softmax_ignores_a_shared_offset_in_both_features() {
        let p = IdentityPreference { b: 0.7, c: 1.3 };
        let a = p.prob(&[[-2.0, 0.5], [0.0, -1.0], [2.0, 0.25]]);
        let b = IdentityPreference { b: 0.7, c: 1.3 }.prob(&[[1.0, 3.5], [3.0, 2.0], [5.0, 3.25]]);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn identity_zero_weights_are_uniform() {
        let p = IdentityPreference { b: 0.0, c: 0.0 };
        let items: Vec<IdentityItem> = vec![(vec![[3.0, -1.0], [-2.0, 4.0]], 1usize)];
        assert!((p.nll(&items) - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn identity_fit_learns_a_weight_the_proposer_does_not_carry() {
        // The choices follow the identity feature only (c = 2, b = 0). A map that
        // can read only the proposer's logit cannot do better than uniform here, so
        // this pins that the second feature is fitted at all.
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let identity = [-1.0f64, 0.0, 1.0];
        let truth = IdentityPreference { b: 0.0, c: 2.0 };
        let items: Vec<IdentityItem> = (0..200)
            .map(|_| {
                let x: Vec<[f64; 2]> = (0..3)
                    .map(|k| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let z = ((rng >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0;
                        [z, identity[k]]
                    })
                    .collect();
                let chosen = draw_get(&mut rng, &truth.prob(&x));
                (x, chosen)
            })
            .collect();
        let mut p = IdentityPreference::new();
        let before = p.nll(&items);
        let after = p.fit(&items, 600, 0.05);
        assert!(after < before, "{before} -> {after}");
        assert!(p.c > 0.5, "identity should carry the fit: {p:?}");
    }

    #[test]
    fn the_shuffled_target_refit_is_worse_than_the_real_fit() {
        // The declared replacement for G9r: a model fitted on cycled choices is the
        // comparator, and it cannot be matched by shrinking to uniform, because the
        // real and the shuffled fit reach uniform together.
        let mut rng = 0x1234_5678_9abc_def0u64;
        let identity = [-1.0f64, 0.0, 1.0];
        let truth = IdentityPreference { b: 1.0, c: 2.0 };
        let items: Vec<IdentityItem> = (0..200)
            .map(|_| {
                let x: Vec<[f64; 2]> = (0..3)
                    .map(|k| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let z = ((rng >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0;
                        [z, identity[k]]
                    })
                    .collect();
                let chosen = draw_get(&mut rng, &truth.prob(&x));
                (x, chosen)
            })
            .collect();
        let shuffled: Vec<IdentityItem> = items
            .iter()
            .map(|(x, chosen)| (x.clone(), (chosen + 1) % x.len()))
            .collect();
        let mut real = IdentityPreference::new();
        let mut fake = IdentityPreference::new();
        real.fit(&items, 400, 0.05);
        fake.fit(&shuffled, 400, 0.05);
        let (r, f) = (real.nll(&items), fake.nll(&items));
        assert!(
            r + 1e-3 < f,
            "the shuffled fit must score worse: {r} vs {f}"
        );
    }

    #[test]
    fn identity_preference_reports_sixteen_bytes() {
        assert_eq!(IdentityPreference::new().bytes(), 16);
        assert_eq!(
            IdentityPreference::new().b,
            1.0,
            "untrained is Stage 9's map"
        );
        assert_eq!(
            IdentityPreference::new().c,
            0.0,
            "untrained ignores identity"
        );
    }

    #[test]
    fn auc_of_a_perfect_ranking_is_one() {
        let scores = [0.1, 0.2, 0.8, 0.9];
        let labels = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(auc(&scores, &labels), 1.0);
    }

    #[test]
    fn auc_of_an_inverted_ranking_is_zero() {
        let scores = [0.9, 0.8, 0.2, 0.1];
        let labels = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(auc(&scores, &labels), 0.0);
    }

    #[test]
    fn auc_of_a_constant_score_counts_every_pair_as_a_tie() {
        let scores = [0.5, 0.5, 0.5, 0.5];
        let labels = [0.0, 1.0, 0.0, 1.0];
        // Two positives, two negatives, four pairs, each tied at one half.
        assert_eq!(auc(&scores, &labels), 0.5);
    }

    #[test]
    fn auc_of_one_clustered_class_is_chance_not_discrimination() {
        let scores = [0.9, 0.9, 0.9];
        let labels = [1.0, 1.0, 1.0];
        assert_eq!(auc(&scores, &labels), 0.5);
        let empty: [f64; 0] = [];
        assert_eq!(auc(&empty, &empty), 0.5);
    }

    #[test]
    fn auc_counts_a_half_for_a_tied_pair() {
        // One positive at 0.5, one negative at 0.5: a single pair, half a point.
        assert_eq!(auc(&[0.5, 0.5], &[1.0, 0.0]), 0.5);
        // The same score ordering with the label moved: still a tie.
        assert_eq!(auc(&[0.5, 0.5], &[0.0, 1.0]), 0.5);
    }

    #[test]
    fn auc_matches_the_pair_count_on_a_mixed_ranking() {
        // One positive at 0.2 against three negatives: it beats 0.1 and 0.05 and
        // loses to 0.5, so two of three pairs are concordant.
        let scores = [0.2, 0.5, 0.1, 0.05];
        let labels = [1.0, 0.0, 0.0, 0.0];
        assert!((auc(&scores, &labels) - 2.0 / 3.0).abs() < 1e-12);
    }
}
