//! Transformer-policy RL and the multi-step return surrogate (`R15.4` Phase 2).
//!
//! Phase 1 of `R15.4` built these pieces inside `examples/r15_policy_scaling.rs`
//! and left them there, so nothing outside that one campaign could reuse them
//! and nothing pinned their algebra.  This module is the promotion the packet
//! asks for: the return-aware satisficing objective on a per-step decision
//! transformer ([`TransformerReturnTarget`]), its `src/constrained.rs` adapter
//! ([`ConstrainedTransformer`]), the per-member greedy feasible start
//! ([`jittered_feasible_start`]), the disjoint return folds
//! ([`member_return_states`]), and the state-visitation-weighted KL/TV readout
//! ([`visitation`], [`kl_tv`]).
//!
//! The objective is `phi = ½κ(L−τ)₊² + αL + ½κ_R(R_floor−R̂)₊²`, where `L` is
//! the mean action NLL of the recorded behaviour on the corpus and `R̂` is the
//! **exact** `H`-step action tree under the policy's own probabilities, with
//! only terminal rewards accumulated and a discount `γ`:
//!
//! ```text
//! H = 1: R̂ = E_p[r₀(a)]                          (the one-step surrogate)
//! H = 2: R̂ = E_p[r₀(a)] + γ E_p[E_{p(a)}[r₁(x', b)]]
//! ```
//!
//! `γ = 0` therefore makes the two trees equal exactly, which is one of the
//! module's tests.  The move from the example changes no arithmetic: the action
//! count that used to be a crate-internal `const ACTIONS` is a field here, so a
//! call site passes it and every value is identical.

use std::collections::BTreeMap;

use candle_core::{D, Device, Tensor, Var};
use candle_nn::ops::softmax;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use crate::constrained::FeasibleReturn;
use crate::distill::ensemble_probs;
use crate::mdp::MdpEnv;
use crate::model::Variant;
use crate::normalize::NormGrad;
use crate::policy_model::{DtBatch, DtShapes, dt_forward};
use crate::vector_model::EnergyTarget;

fn dev() -> Device {
    Device::Cpu
}

/// A length-1 DT sequence per state: `(g = bin 0, o_t = x, a_t = recorded action)`.
///
/// One row per state, so the policy head at the state slot is the policy the
/// target differentiates; no history is conditioned on.
pub fn state_batch(states: &[[f32; 2]], acts: &[u32]) -> DtBatch {
    let n = states.len();
    let flat: Vec<f32> = states.iter().flat_map(|s| [s[0], s[1]]).collect();
    DtBatch::new(
        Tensor::from_vec(vec![0u32; n], (n, 1), &dev()).expect("rtg"),
        Tensor::from_vec(flat, (n, 1, 2), &dev()).expect("state"),
        Tensor::from_vec(acts.to_vec(), (n, 1), &dev()).expect("act"),
        Tensor::from_vec(vec![1.0f32; n], (n, 1), &dev()).expect("mask"),
    )
    .expect("state batch")
}

/// `[n, action_vocab]` policy probabilities at the state slot.
pub fn probs_of(
    theta: &Tensor,
    shapes: &DtShapes,
    batch: &DtBatch,
) -> candle_core::Result<Tensor> {
    let logits = dt_forward(theta, shapes, Variant::Standard, batch, NormGrad::Stopped)?;
    let n = batch.batch_size();
    softmax(
        &logits.narrow(1, 1, 1)?.reshape((n, shapes.action_vocab))?,
        D::Minus1,
    )
}

/// One state's policy, for the return readout and visitation counts.
pub fn policy_at(theta: &[f32], shapes: &DtShapes, x: [f32; 2]) -> Vec<f64> {
    let batch = state_batch(std::slice::from_ref(&x), &[0]);
    let t = Tensor::from_vec(theta.to_vec(), theta.len(), &dev()).expect("theta");
    let probs = probs_of(&t, shapes, &batch).expect("probs");
    probs
        .get(0)
        .and_then(|r| r.to_vec1::<f32>())
        .expect("row")
        .into_iter()
        .map(f64::from)
        .collect()
}

/// The equal-weight ensemble's action distribution at one state.
pub fn ensemble_at(members: &[Vec<f32>], shapes: &DtShapes, x: [f32; 2]) -> Vec<f64> {
    let ps: Vec<Vec<f64>> = members.iter().map(|m| policy_at(m, shapes, x)).collect();
    ensemble_probs(&ps).expect("ensemble")
}

/// Return-aware satisficing objective on transformer parameters.
///
/// `phi = ½κ(L−τ)₊² + αL + ½κ_R(R_floor−R̂)₊²`, with `R̂` the exact `H`-step
/// action tree: each corpus state branches over the policy's own probabilities
/// and the environment's deterministic transition, and only terminal rewards
/// accumulate.  `H = 1` is the one-step surrogate; `H = 2` is the R14
/// `with_multistep` tree `R15.4` scales up.
pub struct TransformerReturnTarget {
    shapes: DtShapes,
    actions: usize,
    b0: DtBatch,
    states0: Vec<[f32; 2]>,
    acts0: Vec<u32>,
    r0: Vec<f32>,
    b1: DtBatch,
    r1: Vec<f32>,
    horizon: usize,
    gamma: f64,
    tau: f64,
    kappa: f64,
    alpha: f64,
    kappa_return: f64,
    floor: f64,
}

impl TransformerReturnTarget {
    /// Build the target for one corpus of `(state, recorded action)` rows.
    ///
    /// `actions` is the environment's action count (`MdpEnv::actions.len()`);
    /// `horizon` is `1` or `2` — the tree stops at terminal rewards, so `H = 2`
    /// is the deepest level the cached child batch supports.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        env: &MdpEnv,
        shapes: DtShapes,
        states0: Vec<[f32; 2]>,
        acts0: Vec<u32>,
        horizon: usize,
        gamma: f64,
        tau: f64,
        kappa: f64,
        alpha: f64,
        kappa_return: f64,
        floor: f64,
        actions: usize,
    ) -> Self {
        let n = states0.len();
        // Level-0 rewards and the level-1 states/rewards the horizon-2 tree needs.
        let mut r0 = Vec::with_capacity(n * actions);
        let mut s1 = Vec::with_capacity(n * actions);
        let mut r1 = Vec::with_capacity(n * actions * actions);
        for &x in &states0 {
            for a in 0..actions {
                r0.push(env.reward(x, a));
                let child = env.step(x, a, [0.0, 0.0]);
                s1.push(child);
                for b in 0..actions {
                    r1.push(env.reward(child, b));
                }
            }
        }
        let b0 = state_batch(&states0, &acts0);
        let b1 = state_batch(&s1, &vec![0u32; s1.len()]);
        Self {
            shapes,
            actions,
            b0,
            states0,
            acts0,
            r0,
            b1,
            r1,
            horizon,
            gamma,
            tau,
            kappa,
            alpha,
            kappa_return,
            floor,
        }
    }

    pub fn dim(&self) -> usize {
        self.shapes.flat_size()
    }

    /// `(NLL, R̂, φ)` as tensors on the graph rooted at `t`; `None` on any
    /// non-finite value.
    fn graph(&self, t: &Tensor) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        let n = self.states0.len();
        let a = self.actions;
        let p0 = probs_of(t, &self.shapes, &self.b0)?; // [n, A]
        let logp0 = p0.log()?;
        let y = Tensor::from_vec(self.acts0.clone(), n, &dev())?;
        let picked = logp0.gather(&y.unsqueeze(1)?, 1)?;
        let nll = picked.mean_all()?.neg()?;

        let r0 = Tensor::from_vec(self.r0.clone(), (n, a), &dev())?;
        let mut rhat = p0.mul(&r0)?.sum_all()?.affine(1.0 / n as f64, 0.0)?;
        if self.horizon >= 2 {
            let p1 = probs_of(t, &self.shapes, &self.b1)?.reshape((n, a, a))?;
            let r1 = Tensor::from_vec(self.r1.clone(), (n, a, a), &dev())?;
            let inner = p1.mul(&r1)?.sum(D::Minus1)?; // [n, A]
            let outer = p0.mul(&inner)?.sum_all()?;
            rhat = rhat.add(&outer.affine(self.gamma / n as f64, 0.0)?)?;
        }

        let ex = nll.affine(1.0, -self.tau)?.relu()?;
        let r_ex = rhat.affine(-1.0, self.floor)?.relu()?;
        let phi = ex
            .sqr()?
            .affine(0.5 * self.kappa, 0.0)?
            .add(&nll.affine(self.alpha, 0.0)?)?
            .add(&r_ex.sqr()?.affine(0.5 * self.kappa_return, 0.0)?)?;
        Ok((nll, rhat, phi))
    }

    /// `(NLL, ∇NLL)` — the constrained quantity's own gradient.
    pub fn nll_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        if theta.len() != self.dim() || theta.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let var =
            Var::from_tensor(&Tensor::from_vec(theta.to_vec(), theta.len(), &dev()).ok()?).ok()?;
        let (nll, _, _) = self.graph(var.as_tensor()).ok()?;
        let value = nll.to_scalar::<f32>().ok()? as f64;
        let grads = nll.backward().ok()?;
        let grad = grads
            .get(var.as_tensor())?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        if !value.is_finite() {
            return None;
        }
        Some((value, grad))
    }

    /// `(R̂, ∇R̂)` — the return surrogate's own gradient.
    pub fn rhat_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        if theta.len() != self.dim() || theta.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let var =
            Var::from_tensor(&Tensor::from_vec(theta.to_vec(), theta.len(), &dev()).ok()?).ok()?;
        let (_, rhat, _) = self.graph(var.as_tensor()).ok()?;
        let value = rhat.to_scalar::<f32>().ok()? as f64;
        let grads = rhat.backward().ok()?;
        let grad = grads
            .get(var.as_tensor())?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        if !value.is_finite() {
            return None;
        }
        Some((value, grad))
    }

    /// `(NLL, R̂)` without a gradient.
    pub fn scalars(&self, theta: &[f32]) -> Option<(f64, f64)> {
        let var =
            Var::from_tensor(&Tensor::from_vec(theta.to_vec(), theta.len(), &dev()).ok()?).ok()?;
        let (nll, rhat, _) = self.graph(var.as_tensor()).ok()?;
        Some((
            nll.to_scalar::<f32>().ok()? as f64,
            rhat.to_scalar::<f32>().ok()? as f64,
        ))
    }
}

impl EnergyTarget for TransformerReturnTarget {
    fn dim(&self) -> usize {
        self.shapes.flat_size()
    }

    fn energy_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        if theta.len() != self.dim() || theta.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let var =
            Var::from_tensor(&Tensor::from_vec(theta.to_vec(), theta.len(), &dev()).ok()?).ok()?;
        let (_, _, phi) = self.graph(var.as_tensor()).ok()?;
        let value = phi.to_scalar::<f32>().ok()? as f64;
        let grads = phi.backward().ok()?;
        let grad = grads
            .get(var.as_tensor())?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        if !value.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return None;
        }
        Some((value, grad))
    }
}

/// The `src/constrained.rs` interface on the transformer tier: `L` is the
/// training NLL and `R` the exact multi-step surrogate, with separate gradients
/// so the sampler can project the return direction onto `∇L`'s tangent.
///
/// `L` always comes from the full-corpus target, so `τ` and the final
/// feasibility check mean the same thing for every member; `R̂` comes from the
/// member's own fold target (see [`member_return_states`]).
pub struct ConstrainedTransformer<'a> {
    /// The full-corpus target: supplies `L` and `∇L`.
    pub inner: &'a TransformerReturnTarget,
    /// The member's fold target: supplies `R̂` and `∇R̂`.
    pub ret_target: &'a TransformerReturnTarget,
}

impl FeasibleReturn for ConstrainedTransformer<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn loss(&self, theta: &[f32]) -> Option<f64> {
        self.inner.nll_and_grad(theta).map(|(l, _)| l)
    }

    fn loss_grad(&self, theta: &[f32]) -> Option<Vec<f32>> {
        self.inner.nll_and_grad(theta).map(|(_, g)| g)
    }

    fn ret(&self, theta: &[f32]) -> Option<f64> {
        self.ret_target.rhat_and_grad(theta).map(|(r, _)| r)
    }

    fn ret_grad(&self, theta: &[f32]) -> Option<Vec<f32>> {
        self.ret_target.rhat_and_grad(theta).map(|(_, g)| g)
    }
}

/// Radius of the feasible-start displacement, in parameter space (the walk
/// below moves a total of `START_JITTER` before any shrink).  Fixed before the
/// Phase 1 run and not tuned after it.
pub const START_JITTER: f64 = 0.25;
/// Number of walk moves a member attempts.
pub const START_JITTER_TRIES: usize = 24;

/// Give a constrained member its own **feasible** start.
///
/// Sharing one warm start across the members of a family made the two
/// deterministic constrained chains meet the same wall from the same side and
/// report one boundary optimum (`40/40` accepted, member TV `0.002` against the
/// knee arm's `0.17`).  Each member takes a short random walk whose moves
/// commit only when `L ≤ τ`; the sampler's own guarantee is untouched, since it
/// still refuses an infeasible start and never accepts an infeasible point.
pub fn jittered_feasible_start(
    problem: &ConstrainedTransformer<'_>,
    start: Vec<f32>,
    tau: f64,
    seed: u64,
) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut theta = start;
    let dim = theta.len();
    let radius = START_JITTER / (dim.max(1) as f64).sqrt();
    for _ in 0..START_JITTER_TRIES {
        let dir: Vec<f64> = (0..dim)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        let n = dir.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-24);
        let amplitude = radius * (0.5 + rng.random::<f64>());
        let candidate: Vec<f32> = theta
            .iter()
            .zip(&dir)
            .map(|(t, d)| (f64::from(*t) + amplitude * d / n) as f32)
            .collect();
        if problem
            .loss(&candidate)
            .is_some_and(|l| l.is_finite() && l <= tau)
        {
            theta = candidate;
        }
    }
    theta
}

/// Number of disjoint folds the training transitions are split into; member
/// `k` takes fold `k`.  Fixed before the Phase 1 run and not tuned after it.
pub const RETURN_FOLDS: usize = 2;

/// A member-specific **disjoint fold** of the training transitions, used as
/// that member's **return** estimate.
///
/// Distinct feasible starts alone did not break the collapse: with one shared
/// `R̂` the feasible argmax is a single point, and both members still ended at
/// `L ≈ τ` (member TV `0.0245`, `policy_scaling.log` 2026-11-30).  A boundary
/// layer is non-unique only if the objective is, so each member maximises `R̂`
/// on its own fold of the state set (a seeded Fisher–Yates permutation, seed
/// `family·7919 + 4000`).  A full-`n` bootstrap draw was tried first and was too
/// weak: it reweights the same states by `O(1/√n)`, so the argmax barely moves
/// (measured member TV `0.0245 → 0.0259`).  `L` stays on the full corpus.
pub fn member_return_states(
    states: &[[f32; 2]],
    acts: &[u32],
    seed: u64,
    fold: usize,
) -> (Vec<[f32; 2]>, Vec<u32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..states.len()).collect();
    for i in (1..order.len()).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }
    order
        .into_iter()
        .enumerate()
        .filter(|(pos, _)| pos % RETURN_FOLDS == fold % RETURN_FOLDS)
        .map(|(_, i)| (states[i], acts[i]))
        .unzip()
}

/// Roll the ensemble out to collect the state-visitation weighting: one entry
/// per occupied grid cell (first observed state) plus its frequency.
///
/// `actions` is the environment's action count and must match
/// [`TransformerReturnTarget::new`]'s; the `BTreeMap` key makes the output
/// order-stable, which is what the campaign's comparison relies on.
pub fn visitation(
    env: &MdpEnv,
    members: &[Vec<f32>],
    shapes: &DtShapes,
    actions: usize,
    episodes: usize,
    seed: u64,
) -> (Vec<[f32; 2]>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut counts: BTreeMap<(i32, i32), (usize, [f32; 2])> = BTreeMap::new();
    let mut total = 0usize;
    for _ in 0..episodes {
        let mut x = [0.0f32; 2];
        for slot in x.iter_mut() {
            let z: f32 = rng.sample(StandardNormal);
            *slot = z.clamp(-0.9 * env.x_max, 0.9 * env.x_max);
        }
        for _ in 0..env.horizon {
            let key = ((x[0] * 2.0).round() as i32, (x[1] * 2.0).round() as i32);
            let e = counts.entry(key).or_insert((0, x));
            e.0 += 1;
            total += 1;
            let p = ensemble_at(members, shapes, x);
            let u: f64 = rng.random();
            let mut acc = 0.0;
            let mut action = actions.saturating_sub(1);
            for (i, pi) in p.iter().enumerate() {
                acc += pi;
                if u <= acc {
                    action = i;
                    break;
                }
            }
            let z: [f32; 2] = [rng.sample(StandardNormal), rng.sample(StandardNormal)];
            x = env.step(x, action, [env.noise * z[0], env.noise * z[1]]);
        }
    }
    let states: Vec<[f32; 2]> = counts.values().map(|(_, x)| *x).collect();
    let weights: Vec<f64> = counts
        .values()
        .map(|(c, _)| *c as f64 / total.max(1) as f64)
        .collect();
    (states, weights)
}

/// Visitation-weighted KL (teacher ‖ student, in nats) and TV per state.
///
/// `weights = None` is the uniform weighting; otherwise the per-state weights
/// are normalised by their own sum, so rescaling them changes nothing.
pub fn kl_tv(teacher: &[Vec<f64>], student: &[Vec<f64>], weights: Option<&[f64]>) -> (f64, f64) {
    let mut kl = 0.0;
    let mut tv = 0.0;
    let mut wsum = 0.0;
    for (i, (t, s)) in teacher.iter().zip(student.iter()).enumerate() {
        let w = weights.map(|ws| ws[i]).unwrap_or(1.0);
        wsum += w;
        kl += w * t
            .iter()
            .zip(s.iter())
            .map(|(ti, si)| ti * (ti.max(1e-12) / si.max(1e-12)).ln())
            .sum::<f64>();
        tv += w
            * 0.5
            * t.iter()
                .zip(s.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
    }
    (kl / wsum.max(1e-12), tv / wsum.max(1e-12))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes() -> DtShapes {
        DtShapes {
            rtg_bins: 1,
            state_dim: 2,
            action_vocab: 5,
            d: 4,
            ff: 8,
            layers: 1,
            max_len: 1,
        }
    }

    fn corpus() -> (Vec<[f32; 2]>, Vec<u32>) {
        let states = vec![
            [0.1f32, -0.2],
            [-0.3, 0.4],
            [0.0, 0.0],
            [0.5, 0.1],
        ];
        let acts = vec![0u32, 3, 1, 4];
        (states, acts)
    }

    fn zero_theta() -> Vec<f32> {
        vec![0.0f32; shapes().flat_size()]
    }

    fn target(horizon: usize, gamma: f64, kappa_return: f64) -> TransformerReturnTarget {
        let env = MdpEnv::default();
        let (states, acts) = corpus();
        TransformerReturnTarget::new(
            &env,
            shapes(),
            states,
            acts,
            horizon,
            gamma,
            2.0,
            20.0,
            0.05,
            kappa_return,
            -10.0,
            env.actions.len(),
        )
    }

    #[test]
    fn energy_is_the_declared_penalty_of_its_own_scalars() {
        let t = target(2, 0.95, 15_000.0);
        let theta = zero_theta();
        let (nll, rhat) = t.scalars(&theta).unwrap();
        let (phi, grad) = t.energy_and_grad(&theta).unwrap();
        let want = 0.5 * 20.0 * (nll - 2.0).max(0.0).powi(2)
            + 0.05 * nll
            + 0.5 * 15_000.0 * (-10.0 - rhat).max(0.0).powi(2);
        assert!((phi - want).abs() < 1e-4, "{phi} vs {want}");
        assert_eq!(grad.len(), t.dim());
        assert!(grad.iter().all(|g| g.is_finite()));
        // A non-finite or wrongly sized vector is refused, not differentiated.
        assert!(t.energy_and_grad(&vec![f32::NAN; t.dim()]).is_none());
        assert!(t.energy_and_grad(&[0.0]).is_none());
    }

    #[test]
    fn zero_discount_makes_the_two_step_tree_the_one_step_tree() {
        let one = target(1, 0.95, 0.0);
        let two_at_zero = target(2, 0.0, 0.0);
        let two = target(2, 0.95, 0.0);
        let theta = zero_theta();
        let (_, r1) = one.scalars(&theta).unwrap();
        let (_, r2z) = two_at_zero.scalars(&theta).unwrap();
        let (_, r2) = two.scalars(&theta).unwrap();
        assert!((r1 - r2z).abs() < 1e-6, "{r1} vs {r2z}");
        assert!(r2 <= r1 + 1e-6, "discounted child rewards must not raise R̂");
    }

    #[test]
    fn feasible_start_commits_only_feasible_moves_and_is_seeded() {
        let full = target(1, 0.95, 0.0);
        let strict = target(1, 0.95, 0.0);
        let start = zero_theta();
        let tau_loose = 1e9;
        let tie = ConstrainedTransformer {
            inner: &full,
            ret_target: &full,
        };
        let a = jittered_feasible_start(&tie, start.clone(), tau_loose, 7);
        let b = jittered_feasible_start(&tie, start.clone(), tau_loose, 7);
        assert_eq!(a, b, "the walk must be deterministic in its seed");
        assert_ne!(a, start, "a loose ceiling admits moves");
        // With a ceiling below the start's own loss no move can commit.
        let l0 = tie.loss(&start).unwrap();
        let tight = l0 - 1.0;
        let stuck = jittered_feasible_start(&tie, start.clone(), tight, 7);
        assert_eq!(stuck, start, "no infeasible start may be committed");
        // The strict target is only a second full-corpus target here; the
        // adapter must expose the same dimension.
        assert_eq!(strict.dim(), full.dim());
    }

    #[test]
    fn return_folds_partition_the_states() {
        let (states, acts) = corpus();
        let (a0, b0) = member_return_states(&states, &acts, 4242, 0);
        let (a1, b1) = member_return_states(&states, &acts, 4242, 1);
        assert_eq!(a0.len() + a1.len(), states.len());
        assert_eq!(b0.len(), a0.len());
        assert_eq!(b1.len(), a1.len());
        let mut seen: Vec<[f32; 2]> = a0.iter().chain(a1.iter()).copied().collect();
        seen.sort_by(|x, y| x[0].partial_cmp(&y[0]).unwrap());
        let mut all = states.clone();
        all.sort_by(|x, y| x[0].partial_cmp(&y[0]).unwrap());
        assert_eq!(seen, all);
        // Disjoint: no state appears in both folds, and each fold is
        // re-derived from the same seed identically.
        for s in &a0 {
            assert!(!a1.contains(s), "{s:?} is in both folds");
        }
        let (again, _) = member_return_states(&states, &acts, 4242, 1);
        assert_eq!(again, a1);
    }

    #[test]
    fn kl_tv_is_zero_for_identical_policies_and_normalises_weights() {
        let teacher = vec![vec![0.7, 0.3], vec![0.2, 0.8]];
        let (kl, tv) = kl_tv(&teacher, &teacher, None);
        assert!(kl.abs() < 1e-12 && tv.abs() < 1e-12, "{kl}, {tv}");
        // A shifted student: TV is half the L1 distance per state.
        let student = vec![vec![0.5, 0.5], vec![0.2, 0.8]];
        let (kl, tv) = kl_tv(&teacher, &student, None);
        // One of two states moves by `0.5·0.4`, so the unweighted mean is half.
        assert!((tv - 0.5 * (0.5 * 0.4)).abs() < 1e-12, "tv = {tv}");
        assert!(kl > 0.0);
        // Duplicating a weight vector cannot change a normalised average.
        let w = vec![1.0, 3.0];
        let scaled = vec![2.0, 6.0];
        let (kl_w, tv_w) = kl_tv(&teacher, &student, Some(&w));
        let (kl_s, tv_s) = kl_tv(&teacher, &student, Some(&scaled));
        assert!((kl_w - kl_s).abs() < 1e-12 && (tv_w - tv_s).abs() < 1e-12);
        assert!(tv_w < tv, "the second state is weighted more and is exact");
    }

    #[test]
    fn visitation_weights_sum_to_one_on_occupied_cells() {
        let env = MdpEnv {
            horizon: 3,
            ..MdpEnv::default()
        };
        let members = vec![zero_theta()];
        let (states, weights) = visitation(&env, &members, &shapes(), 5, 8, 11);
        assert!(!states.is_empty());
        assert_eq!(states.len(), weights.len());
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "sum = {sum}");
        assert!(weights.iter().all(|w| *w > 0.0));
        // Deterministic for a seed.
        let (s2, w2) = visitation(&env, &members, &shapes(), 5, 8, 11);
        assert_eq!(states, s2);
        assert_eq!(weights, w2);
    }
}
