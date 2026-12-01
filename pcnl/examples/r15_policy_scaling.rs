//! R15.4 — non-RLCD RL on **nonlinear transformer policies** (first campaign).
//!
//! R14's return-aware satisficing and its distillation readout were run on a
//! 15-parameter linear softmax policy.  This campaign starts the §15.4
//! extension to `src/policy_model.rs`'s decision transformer on `src/mdp.rs`:
//!
//! * the training-loss tier is a transformer whose per-step policy is the head
//!   at the state slot of a length-1 sequence (RTG bin 0, no history), so a
//!   "policy" here is a genuine nonlinear function of `(x₀, x₁)`;
//! * the RL objective is R14's `κ·hinge(L−τ) + α·L + κ_R·hinge(R_floor−R̂)` with
//!   `R̂` the **exact action-tree** return of horizon `H` under the transformer's
//!   own probabilities (the same tree `RlReturnTarget::with_multistep`
//!   enumerates for the linear arm), differentiated through candle autograd;
//! * the ensemble is distilled into transformer students with the **same** and a
//!   **compressed** width, and the teacher–student gap is reported both under a
//!   uniform state weighting and under the ensemble's **state-visitation**
//!   weighting, next to the Pinsker-derived return bound
//!   `R_span·√(KL/2)` (R14 could only quote the vacuous uniform bound `55.58`);
//! * a `κ_R × H` curve reports the return-vs-diversity trade-off.
//!
//! Deliberate reductions, fixed before the run and not tuned after it:
//! corpus `24/8/8` trajectories of horizon `8` (384 train transitions), two
//! seed families × two members, `120` hit-and-run moves / `40` pCNL steps.
//! `τ` is fixed from the warm-started ensemble's mean NLL and `R_floor` from its
//! mean surrogate `+0.03`, exactly as R14 fixed its floor from the knee
//! ensemble.  This is a first campaign, not the declared §15.4 campaign: the
//! compressed-width student is a smaller DT, not a second architecture, and no
//! Lean obligation is claimed here.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_policy_scaling
//! ```

use candle_core::{D, Device, Tensor, Var};
use pcnl::constrained::{ConstrainedSamplerConfig, FeasibleReturn, run_feasible_return_sampler};
use pcnl::distill::ensemble_probs;
use pcnl::mdp::{BehaviourPolicy, Corpus, MdpEnv};
use pcnl::model::Variant;
use pcnl::normalize::NormGrad;
use pcnl::policy_model::{DtBatch, DtShapes, dt_forward, dt_loss_and_grad, init_flat};
use pcnl::policy_readout::{Arm, Context, Decode, readout};
use pcnl::rl_track::action_distribution_diversity;
use pcnl::vector_model::{EnergyTarget, HitRunConfig, run_chain_with_covariances, run_hit_and_run};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::time::Instant;

const ACTIONS: usize = 5;

/// One decoded policy arm: a state-to-distribution closure over the readout.
type PolicyArm = Box<dyn Fn(&Context) -> Vec<f64>>;

fn dev() -> Device {
    Device::Cpu
}

/// A length-1 DT sequence per state: `(g=bin0, o_t=x, a_t=recorded action)`.
fn state_batch(states: &[[f32; 2]], acts: &[u32]) -> DtBatch {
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

/// `[n, ACTIONS]` policy probabilities at the state slot.
fn probs_of(theta: &Tensor, shapes: &DtShapes, batch: &DtBatch) -> candle_core::Result<Tensor> {
    let logits = dt_forward(theta, shapes, Variant::Standard, batch, NormGrad::Stopped)?;
    let n = batch.batch_size();
    candle_nn::ops::softmax(
        &logits.narrow(1, 1, 1)?.reshape((n, shapes.action_vocab))?,
        D::Minus1,
    )
}

/// Return-aware satisficing objective on transformer parameters.
///
/// `phi = ½κ(L−τ)₊² + αL + ½κ_R(R_floor−R̂)₊²`, with `R̂` the exact `H`-step
/// action tree: each corpus state branches over the policy's own probabilities
/// and the environment's deterministic transition, and only terminal rewards
/// accumulate.  `H = 1` is the one-step surrogate; `H = 2` is the R14 `with_multistep`
/// tree this campaign scales up.
struct TransformerReturnTarget {
    shapes: DtShapes,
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
    #[allow(clippy::too_many_arguments)]
    fn new(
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
    ) -> Self {
        let n = states0.len();
        // Level-0 rewards and the level-1 states/rewards the horizon-2 tree needs.
        let mut r0 = Vec::with_capacity(n * ACTIONS);
        let mut s1 = Vec::with_capacity(n * ACTIONS);
        let mut r1 = Vec::with_capacity(n * ACTIONS * ACTIONS);
        for &x in &states0 {
            for a in 0..ACTIONS {
                r0.push(env.reward(x, a));
                let child = env.step(x, a, [0.0, 0.0]);
                s1.push(child);
                for b in 0..ACTIONS {
                    r1.push(env.reward(child, b));
                }
            }
        }
        let b0 = state_batch(&states0, &acts0);
        let b1 = state_batch(&s1, &vec![0u32; s1.len()]);
        Self {
            shapes,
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

    /// `(NLL, R̂, φ)` as tensors on the graph rooted at `t`; `None` on any
    /// non-finite value.
    fn graph(&self, t: &Tensor) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        let n = self.states0.len();
        let a = self.shapes.action_vocab;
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
    fn nll_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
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
    fn rhat_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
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

    fn scalars(&self, theta: &[f32]) -> Option<(f64, f64)> {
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

/// Plain Adam over a flat parameter vector with a tensor-gradient closure.
fn adam(
    theta: &mut [f32],
    steps: usize,
    lr: f64,
    mut grad_at: impl FnMut(&[f32]) -> Option<Vec<f32>>,
) -> Option<f64> {
    let (mut m, mut v) = (vec![0.0f64; theta.len()], vec![0.0f64; theta.len()]);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut last = f64::NAN;
    for step in 1..=steps {
        let g = grad_at(theta)?;
        last = g
            .iter()
            .map(|x| f64::from(*x) * f64::from(*x))
            .sum::<f64>()
            .sqrt();
        for i in 0..theta.len() {
            let gi = f64::from(g[i]);
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let mh = m[i] / (1.0 - b1.powi(step as i32));
            let vh = v[i] / (1.0 - b2.powi(step as i32));
            theta[i] = (f64::from(theta[i]) - lr * mh / (vh.sqrt() + eps)) as f32;
        }
    }
    Some(last)
}

/// The `src/constrained.rs` interface on the transformer tier: `L` is the
/// training NLL and `R` the exact two-step surrogate, with separate gradients
/// so the sampler can project the return direction onto `∇L`'s tangent.
///
/// `L` always comes from the full-corpus target, so `τ` and the final
/// feasibility check mean the same thing for every member; `R̂` comes from the
/// member's own fold target (see [`member_return_states`]).
struct ConstrainedTransformer<'a> {
    inner: &'a TransformerReturnTarget,
    ret_target: &'a TransformerReturnTarget,
}

impl pcnl::constrained::FeasibleReturn for ConstrainedTransformer<'_> {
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
/// run and not tuned after it.
const START_JITTER: f64 = 0.25;
const START_JITTER_TRIES: usize = 24;

/// Give each constrained member its own **feasible** start.
///
/// Both members of a family used to start from the same warm point, so the two
/// constrained chains — deterministic given `(start, seed)` — met the same wall
/// from the same side and reported one boundary optimum (`40/40` accepted,
/// member TV `0.002` against the knee arm's `0.17`).  Each member now takes a
/// short random walk (seed `family·7919 + 700 + k`) whose moves commit only
/// when `L ≤ τ`; the sampler's own guarantee is untouched, since it still
/// refuses an infeasible start and never accepts an infeasible point.
fn jittered_feasible_start(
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
/// `k` takes fold `k`.  Fixed before the run and not tuned after it.
const RETURN_FOLDS: usize = 2;

/// A member-specific **disjoint fold** of the training transitions, used as
/// that member's **return** estimate.
///
/// Distinct feasible starts alone did not break the collapse: with one shared
/// `R̂` the feasible argmax is a single point, and both members still ended at
/// `L ≈ τ` (member TV `0.0245`, family 702 `0.0045`, `policy_scaling.log`
/// 2026-11-30).  A boundary layer is non-unique only if the objective is, so
/// each member now maximizes `R̂` on its own fold of the state set (a seeded
/// Fisher–Yates permutation, seed `family·7919 + 4000`).  A full-`n` bootstrap
/// draw was tried first and was too weak: it reweights the same states by
/// `O(1/√n)`, so the argmax barely moves (measured mean member TV
/// `0.0245 → 0.0259`, every member still `L ≈ τ`).  `L` stays on the full
/// corpus, so `τ` and the feasibility guarantee are unchanged and the members
/// remain comparable through the shared `nll`/`rhat` readout.
fn member_return_states(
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

/// Plain gradient descent (`theta -= lr * grad`), used only for the κ_R curve
/// so the gradient magnitude κ_R scales is not normalised away.
fn sgd(
    theta: &mut [f32],
    steps: usize,
    lr: f64,
    mut grad_at: impl FnMut(&[f32]) -> Option<Vec<f32>>,
) {
    let mut th = theta.to_vec();
    let mut best = th.clone();
    for _ in 0..steps {
        let Some(g) = grad_at(&th) else { break };
        for i in 0..th.len() {
            th[i] = (f64::from(th[i]) - lr * f64::from(g[i])) as f32;
        }
        if th.iter().any(|v| !v.is_finite()) {
            break;
        }
        best.clone_from(&th);
    }
    theta.copy_from_slice(&best);
}

fn supervised_warm(
    shapes: &DtShapes,
    batch: &DtBatch,
    start: Vec<f32>,
    steps: usize,
    lr: f64,
) -> Vec<f32> {
    let mut theta = start;
    adam(&mut theta, steps, lr, |t| {
        let ctx = Tensor::from_vec(t.to_vec(), t.len(), &dev()).ok()?;
        let (_, grad) =
            dt_loss_and_grad(&ctx, shapes, Variant::Standard, batch, NormGrad::Stopped).ok()?;
        grad.flatten_all().ok()?.to_vec1::<f32>().ok()
    });
    theta
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len().max(1) as f64
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let m = mean(xs);
    if xs.len() < 2 {
        return (m, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    (m, (var / xs.len() as f64).sqrt())
}

/// One state's policy, for the return readout and visitation counts.
fn policy_at(theta: &[f32], shapes: &DtShapes, x: [f32; 2]) -> Vec<f64> {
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

fn ensemble_at(members: &[Vec<f32>], shapes: &DtShapes, x: [f32; 2]) -> Vec<f64> {
    let ps: Vec<Vec<f64>> = members.iter().map(|m| policy_at(m, shapes, x)).collect();
    ensemble_probs(&ps).expect("ensemble")
}

/// Roll the ensemble out to collect the state-visitation weighting: one entry
/// per occupied grid cell (first observed state) plus its frequency.
fn visitation(
    env: &MdpEnv,
    members: &[Vec<f32>],
    shapes: &DtShapes,
    episodes: usize,
    seed: u64,
) -> (Vec<[f32; 2]>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut counts: std::collections::BTreeMap<(i32, i32), (usize, [f32; 2])> =
        std::collections::BTreeMap::new();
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
            let mut action = ACTIONS - 1;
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

fn kl_tv(teacher: &[Vec<f64>], student: &[Vec<f64>], weights: Option<&[f64]>) -> (f64, f64) {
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

fn main() {
    let started = Instant::now();
    let env = MdpEnv {
        horizon: 8,
        ..MdpEnv::default()
    };
    let behavior = BehaviourPolicy {
        feedback: 0.5,
        epsilon: 0.2,
        seed: 17,
    };
    let (train, _dev_, test) = Corpus::splits(&env, behavior, (24, 8, 8), 5000);

    // Corpus states with their behaviour actions: the per-step policy surface.
    let mut states: Vec<[f32; 2]> = Vec::new();
    let mut acts: Vec<u32> = Vec::new();
    for traj in &train.trajectories {
        for (x, a) in traj.states.iter().zip(&traj.actions) {
            states.push(*x);
            acts.push(*a as u32);
        }
    }
    let mut test_states: Vec<[f32; 2]> = Vec::new();
    let mut test_acts: Vec<u32> = Vec::new();
    for traj in &test.trajectories {
        for (x, a) in traj.states.iter().zip(&traj.actions) {
            test_states.push(*x);
            test_acts.push(*a as u32);
        }
    }

    // RTG bins = 1: the policy is a function of the state, not of a return
    // conditioning token.  Evaluating a multi-bin DT at a fixed bin would score
    // a different conditional than the one the reported NLL describes.
    let shapes = env.dt_shapes(1, 8, 16, 1);
    let small = env.dt_shapes(1, 4, 8, 1);
    let warm_batch = state_batch(&states, &acts);

    let families = [701u64, 702];
    let m = 2usize;
    let warm_steps = 200usize;

    // Warm start every member first, then freeze τ and R_floor from the
    // warm-started ensemble (declared before any satisficing chain runs).
    let mut warm: Vec<Vec<Vec<f32>>> = Vec::new(); // [family][member]
    for &family in &families {
        let mut fam = Vec::new();
        for k in 0..m {
            let start = init_flat(&shapes, 0.1, family + 11 * k as u64)
                .flatten_all()
                .expect("init")
                .to_vec1::<f32>()
                .expect("init vec");
            fam.push(supervised_warm(
                &shapes,
                &warm_batch,
                start,
                warm_steps,
                0.005,
            ));
        }
        warm.push(fam);
    }
    // τ and the floor are measured on probe targets (κ_R = 0, floor 0) so the
    // declaration does not depend on the parameters it is measured against.
    // The floor is **per horizon**: an H-step surrogate has its own scale, and
    // reusing the H=2 floor for H=1 leaves that hinge dormant for every κ_R.
    let probe = TransformerReturnTarget::new(
        &env,
        shapes,
        states.clone(),
        acts.clone(),
        2,
        0.95,
        1.0,
        200.0,
        0.05,
        0.0,
        0.0,
    );
    let probe_h1 = TransformerReturnTarget::new(
        &env,
        shapes,
        states.clone(),
        acts.clone(),
        1,
        0.95,
        1.0,
        200.0,
        0.05,
        0.0,
        0.0,
    );
    let warm_nll = mean(
        &warm
            .iter()
            .flat_map(|f| f.iter())
            .map(|th| probe.scalars(th).expect("warm scalars").0)
            .collect::<Vec<_>>(),
    );
    let warm_rhat = mean(
        &warm
            .iter()
            .flat_map(|f| f.iter())
            .map(|th| probe.scalars(th).expect("warm scalars").1)
            .collect::<Vec<_>>(),
    );
    let tau = warm_nll;
    let floor = warm_rhat + 0.03;
    let warm_rhat_h1 = mean(
        &warm
            .iter()
            .flat_map(|f| f.iter())
            .map(|th| probe_h1.scalars(th).expect("warm scalars").1)
            .collect::<Vec<_>>(),
    );
    let gamma = 0.95;
    println!(
        "r15=warm_start source=behaviour_corpus loss=mean_nll warm_nll={warm_nll:.6} warm_rhat_h2={warm_rhat:.6} warm_rhat_h1={warm_rhat_h1:.6} steps={warm_steps} lr=0.005"
    );

    println!(
        "r15=p5-transformer-policy families={} members={m} params={} student_params={} student_compressed_params={} tau={tau:.6} tau_source=warm_ensemble_rl_loss tau_is_positive={} floor_margin=0.03 kappa=200 alpha=0.05 kappa_return=15000 horizon=2 gamma={gamma} updates=0 rl_tier=satisficing",
        families.len(),
        shapes.flat_size(),
        shapes.flat_size(),
        small.flat_size(),
        tau > 0.0
    );
    println!(
        "r15=rows train={} test={} transitions={} world=mdp-h{} states=per_step_dt rtg_bin=0 warm_steps={warm_steps}",
        states.len(),
        test_states.len(),
        states.len(),
        env.horizon
    );
    println!(
        "r15=objective kappa*hinge(L-tau)+alpha*L+kappa_R*hinge(R_floor-Rhat) return_floor={:.6} tau={tau:.6}",
        floor
    );
    // The target itself is the satisficing objective (`Φ` above), so it is
    // handed to the kernels directly.  Wrapping it in `Satisficing` again would
    // re-hinge `Φ` as if it were a loss and flatten the return term by κ; that
    // was measured on the first run before the example was finalised.
    let kappa_l = 200.0;
    let alpha_l = 0.05;
    let kappa_hit = 2_000_000.0;

    let hit = HitRunConfig {
        moves: 120,
        burn: 20,
        thin: 2,
        draws: 45,
        width: 1.0,
        max_expand: 16,
        max_shrink: 32,
    };
    let chain = pcnl::vector_model::VectorSamplerConfig {
        steps: 40,
        burn: 8,
        thin: 2,
        rho: 0.9,
        refresh: 0.01,
        prior_sigma: 1.0,
        draws: 6,
    };
    let prior_c = vec![1.0f64; shapes.flat_size()];

    let arms = [
        "knee-transformer",
        "satisficing-hitrun-return",
        "satisficing-pcnl-return",
        "constrained-hard",
    ];
    // `src/constrained.rs`: maximise R̂ subject to L ≤ τ with a feasibility line
    // search, so every retained point is in-region by construction rather than
    // by penalty.  The start must already be feasible, so it comes from the
    // warm ensemble's lowest-NLL members.
    let constrained_cfg = ConstrainedSamplerConfig {
        tau,
        moves: 40,
        thin: 1,
        step: 0.01,
        max_step: 1.0,
        min_step: 1e-7,
        max_expand: 6,
        backtrack: 25,
        random_mix: 0.25,
        exploration: 0.2,
        // Persistent, slack-aware trust radius (`src/constrained.rs`).  The
        // first campaign reset to `step` every move, so every member saturated
        // the `L = τ` surface at the same point (`40/40` accepted, member TV
        // `0.002`); growing only while the move is interior keeps the random
        // component live.
        grow: 1.25,
        shrink: 0.5,
        slack_target: 0.5,
    };
    let mut agg: Vec<Vec<f64>> = vec![Vec::new(); 7]; // in_region,nll,rhat,tv,nom,shift,params
    let mut distillation_rows: Vec<(f64, f64, f64, f64, f64, f64, f64)> = Vec::new();

    for (fi, &family) in families.iter().enumerate() {
        let target = TransformerReturnTarget::new(
            &env,
            shapes,
            states.clone(),
            acts.clone(),
            2,
            gamma,
            tau,
            kappa_l,
            alpha_l,
            15_000.0,
            floor,
        );
        // R14 ran its hit-and-run tier at κ = 2e6 to force the boundary layer;
        // the same stiffness is used here for the sampler arm.
        let target_strict = TransformerReturnTarget::new(
            &env,
            shapes,
            states.clone(),
            acts.clone(),
            2,
            gamma,
            tau,
            kappa_hit,
            alpha_l,
            15_000.0,
            floor,
        );

        let mut members: Vec<Vec<Vec<f32>>> = Vec::new();
        members.push(warm[fi].clone());
        let mut hit_members = Vec::new();
        let mut hit_accept = (0usize, 0usize);
        for (k, warm_member) in warm[fi].iter().enumerate().take(m) {
            let out = run_hit_and_run(
                &target_strict,
                &prior_c,
                hit.clone(),
                warm_member.clone(),
                family + 800 + k as u64,
            )
            .expect("hitrun");
            hit_accept.0 += out.accepted;
            hit_accept.1 += out.proposals;
            hit_members.push(out.theta);
        }
        println!(
            "family={family} hitrun_accept={}/{}",
            hit_accept.0, hit_accept.1
        );
        members.push(hit_members);
        let mut pcnl_members = Vec::new();
        let mut accept = (0usize, 0usize);
        for (k, warm_member) in warm[fi].iter().enumerate().take(m) {
            let out = run_chain_with_covariances(
                &target,
                &prior_c,
                &prior_c,
                chain,
                warm_member.clone(),
                family + 900 + k as u64,
            )
            .expect("pcnl");
            accept.0 += out.accepted;
            accept.1 += out.proposals;
            pcnl_members.push(out.theta);
        }
        members.push(pcnl_members);
        println!("family={family} pcnl_accept={}/{}", accept.0, accept.1);

        // Constrained arm: feasible starts are the warm members with L ≤ τ.
        // A family whose warm members all sit above τ is repaired by ordinary
        // supervised descent *before* the constrained run; the sampler itself
        // still never accepts an infeasible point.
        let mut starts: Vec<((usize, f64), Vec<f32>)> = (0..m)
            .map(|k| {
                (
                    (k, target.scalars(&warm[fi][k]).expect("scalars").0),
                    warm[fi][k].clone(),
                )
            })
            .filter(|((_, l), _)| *l <= tau)
            .collect();
        starts.sort_by(|a, b| a.0.1.partial_cmp(&b.0.1).expect("finite"));
        if starts.is_empty() {
            let k = (0..m)
                .min_by(|a, b| {
                    target
                        .scalars(&warm[fi][*a])
                        .expect("scalars")
                        .0
                        .partial_cmp(&target.scalars(&warm[fi][*b]).expect("scalars").0)
                        .expect("finite")
                })
                .expect("members");
            let mut th = warm[fi][k].clone();
            for _ in 0..6 {
                if target.scalars(&th).expect("scalars").0 <= tau {
                    break;
                }
                th = supervised_warm(&shapes, &warm_batch, th, 100, 0.005);
            }
            let l = target.scalars(&th).expect("scalars").0;
            if l > tau {
                panic!("constrained: repaired start still infeasible (L={l:.6} > tau={tau:.6})");
            }
            println!(
                "family={family} constrained_start_repaired member={k} nll={l:.6} steps=supervised_descent"
            );
            starts.push(((k, l), th));
        }
        let unconstrained = TransformerReturnTarget::new(
            &env,
            shapes,
            states.clone(),
            acts.clone(),
            2,
            gamma,
            tau,
            0.0,
            0.0,
            0.0,
            0.0,
        );
        let mut constrained_members = Vec::new();
        let mut c_acc = (0usize, 0usize);
        for k in 0..m {
            let ((idx, start_nll), start) = &starts[k % starts.len()];
            // The member's own return estimate, so the feasible argmax is not
            // the same point for both members.
            let (fold_states, fold_acts) =
                member_return_states(&states, &acts, family * 7919 + 4000, k);
            let member_target = TransformerReturnTarget::new(
                &env,
                shapes,
                fold_states,
                fold_acts,
                2,
                gamma,
                tau,
                kappa_l,
                alpha_l,
                15_000.0,
                floor,
            );
            let ct = ConstrainedTransformer {
                inner: &unconstrained,
                ret_target: &member_target,
            };
            // Distinct feasible starts per member: with one warm member under
            // `τ` both chains used to leave the same point, and since the
            // sampler caps its commit by the persistent radius, the start is
            // part of what the chain carries into its boundary layer.
            let start =
                jittered_feasible_start(&ct, start.clone(), tau, family * 7919 + 700 + k as u64);
            let jitter_nll = ct.loss(&start).expect("jittered start loss");
            let out =
                run_feasible_return_sampler(&ct, start, &constrained_cfg, family + 1000 + k as u64)
                    .expect("constrained");
            let (best_nll, best_ret) = unconstrained
                .scalars(&out.best.theta)
                .expect("constrained scalars");
            let (_, member_ret) = member_target
                .scalars(&out.best.theta)
                .expect("member scalars");
            if best_nll > tau {
                panic!("constrained best point is infeasible: L={best_nll} > tau={tau}");
            }
            c_acc.0 += out.accepted;
            c_acc.1 += out.accepted + out.rejected;
            println!(
                "family={family} constrained_member={k} start_member={idx} start_nll={start_nll:.6} jittered_start_nll={jitter_nll:.6} best_nll={best_nll:.6} best_rhat={best_ret:.6} member_rhat={member_ret:.6} accepted={} rejected={} feasible={}",
                out.accepted,
                out.rejected,
                best_nll <= tau
            );
            constrained_members.push(out.best.theta);
        }
        println!(
            "family={family} constrained_accept={}/{} feasible_all={}",
            c_acc.0,
            c_acc.1,
            constrained_members
                .iter()
                .all(|th| unconstrained.scalars(th).expect("scalars").0 <= tau)
        );
        members.push(constrained_members);

        let grid: Vec<[f32; 2]> = (0..9)
            .flat_map(|i| (0..9).map(move |j| [-1.4 + 0.35 * i as f32, -1.4 + 0.35 * j as f32]))
            .collect();
        let grid_probs: Vec<Vec<Vec<Vec<f64>>>> = members
            .iter()
            .map(|ms| {
                ms.iter()
                    .map(|w| {
                        grid.iter()
                            .map(|x| policy_at(w, &shapes, *x))
                            .collect::<Vec<Vec<f64>>>()
                    })
                    .collect()
            })
            .collect();
        let tv: Vec<f64> = grid_probs
            .iter()
            .map(|p| action_distribution_diversity(p).unwrap_or((0.0, 0.0)).0)
            .collect();

        let mut nominal: Vec<Vec<f64>> = Vec::new();
        let mut shifted: Vec<Vec<f64>> = Vec::new();
        let mut shifted_env = env.clone();
        shifted_env.a_mat[0][1] = 0.25;
        shifted_env.noise = 0.1;
        for (ai, name) in arms.iter().enumerate() {
            let ms = members[ai].clone();
            // `in_region` and `nll` are the objective's own corpus (R14 measured
            // in-region against the loss the chains minimize); `heldout_nll` is
            // reported next to it so a fitted-in-region arm cannot look good by
            // memorising the 192 transitions.
            let (nlls, rhats, inr) = report_scores(&target, &ms, &shapes, &states, &acts, tau);
            let (heldout, _, _) =
                report_scores(&target, &ms, &shapes, &test_states, &test_acts, tau);
            let pol = {
                let ms = ms.clone();
                let sh = shapes;
                move |_c: &Context| ensemble_at(&ms, &sh, _c.state)
            };
            let rd = readout(
                &env,
                [0.0, 0.0],
                &[Arm {
                    name,
                    dist: &pol,
                    decode: Decode::Sample,
                }],
                128,
                909,
            );
            let pol2 = {
                let ms = ms.clone();
                let sh = shapes;
                move |_c: &Context| ensemble_at(&ms, &sh, _c.state)
            };
            let rd_s = readout(
                &shifted_env,
                [0.0, 0.0],
                &[Arm {
                    name,
                    dist: &pol2,
                    decode: Decode::Sample,
                }],
                128,
                909,
            );
            let nom = rd.arms[0].mean;
            let shf = rd_s.arms[0].mean;
            agg[0].push(inr);
            agg[1].push(nlls);
            agg[2].push(rhats);
            agg[3].push(tv[ai]);
            agg[4].push(nom);
            agg[5].push(shf);
            agg[6].push(ms.len() as f64);
            println!(
                "family={family} arm={name} in_region={inr:.3} nll={nlls:.5} heldout_nll={heldout:.5} rhat={rhats:.5} diversity_tv={:.4} nominal_return={nom:.4} nominal_mcse={:.6} shifted_return={shf:.4} shifted_mcse={:.6}",
                tv[ai], rd.arms[0].mcse, rd_s.arms[0].mcse
            );
            nominal.push(rd.arms[0].returns.clone());
            shifted.push(rd_s.arms[0].returns.clone());
        }
        // Paired against the knee-transformer reference (arm 0), same uniforms.
        for ai in 1..arms.len() {
            let dn: Vec<f64> = nominal[ai]
                .iter()
                .zip(&nominal[0])
                .map(|(a, b)| a - b)
                .collect();
            let ds: Vec<f64> = shifted[ai]
                .iter()
                .zip(&shifted[0])
                .map(|(a, b)| a - b)
                .collect();
            let (mn, sn) = mean_se(&dn);
            let (ms_, ss) = mean_se(&ds);
            println!(
                "paired family={family} arm={} vs=knee-transformer nominal_delta={mn:+.4} mcse={sn:.4} shifted_delta={ms_:+.4} mcse={ss:.4}",
                arms[ai]
            );
        }

        // ---- distillation of the return-aware hit-and-run ensemble ----------
        let (vis_states, vis_w) = visitation(&env, &members[1], &shapes, 96, family + 300);
        let teacher: Vec<Vec<f64>> = vis_states
            .iter()
            .map(|x| ensemble_at(&members[1], &shapes, *x))
            .collect();
        let teacher_grid: Vec<Vec<f64>> = grid
            .iter()
            .map(|x| ensemble_at(&members[1], &shapes, *x))
            .collect();
        let mut students: Vec<(String, Vec<f32>, DtShapes)> = Vec::new();
        for (label, sh) in [("same", shapes), ("compressed", small)] {
            let mut th = init_flat(&sh, 0.1, family + 55)
                .flatten_all()
                .expect("init")
                .to_vec1::<f32>()
                .expect("vec");
            let sb = state_batch(&vis_states, &vec![0u32; vis_states.len()]);
            let kl_now = |th: &Vec<f32>| -> f64 {
                let t = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
                let p = probs_of(&t, &sh, &sb)
                    .expect("probs")
                    .to_vec2::<f32>()
                    .expect("vec");
                let pp: Vec<Vec<f64>> = p
                    .iter()
                    .map(|r| r.iter().map(|v| f64::from(*v)).collect())
                    .collect();
                kl_tv(&teacher, &pp, Some(&vis_w)).0
            };
            let init_kl = kl_now(&th);
            let last = adam(&mut th, 800, 0.02, |t| {
                let var =
                    Var::from_tensor(&Tensor::from_vec(t.to_vec(), t.len(), &dev()).ok()?).ok()?;
                let p = probs_of(var.as_tensor(), &sh, &sb).ok()?;
                let tt = Tensor::from_vec(
                    teacher
                        .iter()
                        .flatten()
                        .copied()
                        .map(|v| v as f32)
                        .collect::<Vec<f32>>(),
                    (teacher.len(), ACTIONS),
                    &dev(),
                )
                .ok()?;
                let w = Tensor::from_vec(
                    vis_w.iter().map(|x| *x as f32).collect::<Vec<f32>>(),
                    (vis_w.len(), 1),
                    &dev(),
                )
                .ok()?;
                let log_t = tt.clamp(1e-12f32, 1e32f32).ok()?.log().ok()?;
                let kl = tt.mul(&log_t.broadcast_sub(&p.log().ok()?).ok()?).ok()?;
                let loss = w
                    .broadcast_mul(&kl)
                    .ok()?
                    .sum_all()
                    .ok()?
                    .affine(1.0 / vis_w.iter().sum::<f64>(), 0.0)
                    .ok()?;
                let g = loss
                    .backward()
                    .ok()?
                    .get(var.as_tensor())?
                    .flatten_all()
                    .ok()?
                    .to_vec1::<f32>()
                    .ok()?;
                Some(g)
            });
            let train_kl = kl_now(&th);
            println!(
                "distill_fit family={family} student={label} states={} weights_sum={:.4} init_kl_visitation={init_kl:.6} train_kl_visitation={train_kl:.6} adam_last_grad_norm={}",
                vis_states.len(),
                vis_w.iter().sum::<f64>(),
                last.map(|x| format!("{x:.6}"))
                    .unwrap_or_else(|| "none".into())
            );
            students.push((label.to_string(), th, sh));
        }
        let mut s_probs: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut dist_kv = Vec::new();
        for (label, th, sh) in &students {
            let sp: Vec<Vec<f64>> = vis_states.iter().map(|x| policy_at(th, sh, *x)).collect();
            let (kl_u, tv_u) = kl_tv(&teacher, &sp, None);
            let (kl_v, tv_v) = kl_tv(&teacher, &sp, Some(&vis_w));
            s_probs.push(grid.iter().map(|x| policy_at(th, sh, *x)).collect());
            dist_kv.push((label.clone(), kl_u, tv_u, kl_v, tv_v));
        }
        let r_span = return_span(&env);
        let mut arms_d: Vec<PolicyArm> = Vec::new();
        {
            let ms = members[1].clone();
            let sh = shapes;
            arms_d.push(Box::new(move |c: &Context| ensemble_at(&ms, &sh, c.state)));
        }
        for (_, th, sh) in &students {
            let th = th.clone();
            let sh = *sh;
            arms_d.push(Box::new(move |c: &Context| policy_at(&th, &sh, c.state)));
        }
        let deref: Vec<Arm> = arms_d
            .iter()
            .enumerate()
            .map(|(i, d)| Arm {
                name: if i == 0 {
                    "teacher-ensemble"
                } else {
                    "distilled-student"
                },
                dist: d.as_ref(),
                decode: Decode::Sample,
            })
            .collect();
        let rd_d = readout(&env, [0.0, 0.0], &deref, 128, 909);
        // Diversity of the student relative to the teacher, on the fixed grid.
        let tgrid: Vec<Vec<f64>> = teacher_grid.clone();
        for (k, (label, _th, _sh)) in students.iter().enumerate() {
            let (kl_u, tv_u) = kl_tv(&tgrid, &s_probs[k], None);
            let (_, _, _, kl_v, tv_v) = dist_kv[k].clone();
            let teacher_ret = rd_d.arms[0].mean;
            let student_ret = rd_d.arms[k + 1].mean;
            let paired =
                pcnl::policy_readout::paired(&rd_d.arms[k + 1].returns, &rd_d.arms[0].returns);
            println!(
                "distillation family={family} student={label} params={} kl_uniform={kl_u:.6} tv_uniform={tv_u:.6} kl_visitation={kl_v:.6} tv_visitation={tv_v:.6} pinsker_uniform={:.4} pinsker_visitation={:.4} teacher_return={teacher_ret:.4} student_return={student_ret:.4} paired_delta={:+.4} mcse={:.4}",
                students[k].2.flat_size(),
                r_span * (kl_u / 2.0).sqrt(),
                r_span * (kl_v / 2.0).sqrt(),
                paired.mean,
                paired.mcse
            );
            distillation_rows.push((
                kl_u,
                tv_u,
                kl_v,
                tv_v,
                r_span * (kl_u / 2.0).sqrt(),
                r_span * (kl_v / 2.0).sqrt(),
                paired.mean,
            ));
        }
    }

    // `agg[metric]` is family-major, arm-minor; re-index per arm for the
    // across-family means.
    let per_arm = |m: usize, i: usize| -> Vec<f64> {
        (0..families.len())
            .map(|f| agg[m][f * arms.len() + i])
            .collect()
    };
    for (i, name) in arms.iter().enumerate() {
        let (im, _) = mean_se(&per_arm(0, i));
        let (nm, _) = mean_se(&per_arm(1, i));
        let (rm, _) = mean_se(&per_arm(2, i));
        let (dm, _) = mean_se(&per_arm(3, i));
        let (nom, nse) = mean_se(&per_arm(4, i));
        let (shf, sse) = mean_se(&per_arm(5, i));
        let (pm, _) = mean_se(&per_arm(6, i));
        println!(
            "aggregate arm={name} in_region_mean={im:.3} nll_mean={nm:.5} rhat_mean={rm:.5} diversity_tv_mean={dm:.4} nominal_return_mean={nom:.4} shifted_return_mean={shf:.4} nominal_mcse_across_families={nse:.4} shifted_mcse_across_families={sse:.4} members_mean={pm:.1}"
        );
    }
    let (kmu, _) = mean_se(&distillation_rows.iter().map(|r| r.0).collect::<Vec<_>>());
    let (tvu, _) = mean_se(&distillation_rows.iter().map(|r| r.1).collect::<Vec<_>>());
    let (kmv, _) = mean_se(&distillation_rows.iter().map(|r| r.2).collect::<Vec<_>>());
    let (tvv, _) = mean_se(&distillation_rows.iter().map(|r| r.3).collect::<Vec<_>>());
    let (pu, _) = mean_se(&distillation_rows.iter().map(|r| r.4).collect::<Vec<_>>());
    let (pv, _) = mean_se(&distillation_rows.iter().map(|r| r.5).collect::<Vec<_>>());
    let (pd, pse) = mean_se(&distillation_rows.iter().map(|r| r.6).collect::<Vec<_>>());
    println!(
        "distillation_summary kl_uniform={kmu:.6} tv_uniform={tvu:.6} kl_visitation={kmv:.6} tv_visitation={tvv:.6} pinsker_uniform={pu:.4} pinsker_visitation={pv:.4} paired_delta={pd:+.4} mcse={pse:.4} r_span={:.4} weighting=visitation_counts_from_teacher_rollouts",
        return_span(&env)
    );

    // ---- κ_R × H trade-off curve -------------------------------------------
    //
    // Start from the warm member with the **worst** surrogate return on the
    // curve's own state subset, and fix the curve floor on that subset too: the
    // return hinge `κ_R·(R_floor−R̂)₊²` only acts where `R̂ < R_floor`, and a
    // floor measured on the full corpus leaves it dormant on a 96-state subset
    // (measured: eight identical endpoints, twice).
    let curve_states = states.iter().take(96).copied().collect::<Vec<_>>();
    let curve_acts = acts.iter().take(96).copied().collect::<Vec<_>>();
    let curve_probe = |h: usize| {
        TransformerReturnTarget::new(
            &env,
            shapes,
            curve_states.clone(),
            curve_acts.clone(),
            h,
            gamma,
            tau,
            kappa_l,
            alpha_l,
            0.0,
            0.0,
        )
    };
    let probe_curve_h2 = curve_probe(2);
    let probe_curve_h1 = curve_probe(1);
    let curve_floor_h2 = mean(
        &warm
            .iter()
            .flat_map(|f| f.iter())
            .map(|th| probe_curve_h2.scalars(th).expect("probe").1)
            .collect::<Vec<_>>(),
    ) + 0.03;
    let curve_floor_h1 = mean(
        &warm
            .iter()
            .flat_map(|f| f.iter())
            .map(|th| probe_curve_h1.scalars(th).expect("probe").1)
            .collect::<Vec<_>>(),
    ) + 0.03;
    let curve_start_idx = warm
        .iter()
        .enumerate()
        .flat_map(|(f, ms)| ms.iter().enumerate().map(move |(k, th)| (f, k, th)))
        .min_by(|a, b| {
            probe_curve_h2
                .scalars(a.2)
                .expect("probe")
                .1
                .partial_cmp(&probe_curve_h2.scalars(b.2).expect("probe").1)
                .expect("finite")
        })
        .map(|(f, k, _)| (f, k))
        .expect("warm members");
    let curve_start = warm[curve_start_idx.0][curve_start_idx.1].clone();
    let (cf, ck) = curve_start_idx;
    println!(
        "curve_start family={} member={} rhat_h2={:.6} rhat_h1={:.6} floor_h2={curve_floor_h2:.6} floor_h1={curve_floor_h1:.6} hinge_active_h2={} hinge_active_h1={}",
        families[cf],
        ck,
        probe_curve_h2.scalars(&curve_start).expect("probe").1,
        probe_curve_h1.scalars(&curve_start).expect("probe").1,
        probe_curve_h2.scalars(&curve_start).expect("probe").1 < curve_floor_h2,
        probe_curve_h1.scalars(&curve_start).expect("probe").1 < curve_floor_h1
    );
    for h in [1usize, 2] {
        let floor_h = if h == 1 {
            curve_floor_h1
        } else {
            curve_floor_h2
        };
        for kappa_r in [0.0f64, 5_000.0, 15_000.0, 50_000.0] {
            let t = TransformerReturnTarget::new(
                &env,
                shapes,
                curve_states.clone(),
                curve_acts.clone(),
                h,
                gamma,
                tau,
                kappa_l,
                alpha_l,
                kappa_r,
                floor_h,
            );
            // The curve is a **descending** probe, not a sampler: a hit-and-run
            // chain that lands inside the feasible set on its first move has
            // both hinges inactive afterwards, so κ_R cannot move its endpoint
            // (measured: eight identical endpoints).  The main table above is
            // the sampler's result; this curve reports the objective's own
            // trade-off along the same κ_R × H grid.  Plain SGD, not Adam: Adam
            // normalises away the gradient magnitude κ_R scales, and does in
            // fact return identical endpoints here.
            let mut th = curve_start.clone();
            sgd(&mut th, 600, 2.0e-4, |p| {
                t.energy_and_grad(p).map(|(_, g)| g)
            });
            let (nll, rhat) = t.scalars(&th).expect("curve scalars");
            let entropy = mean(
                &curve_states
                    .iter()
                    .map(|x| {
                        let p = policy_at(&th, &shapes, *x);
                        -p.iter()
                            .filter(|v| **v > 1e-12)
                            .map(|v| v * v.ln())
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>(),
            );
            let pol = {
                let th = th.clone();
                let sh = shapes;
                move |c: &Context| policy_at(&th, &sh, c.state)
            };
            let rd = readout(
                &env,
                [0.0, 0.0],
                &[Arm {
                    name: "curve",
                    dist: &pol,
                    decode: Decode::Sample,
                }],
                64,
                4242,
            );
            println!(
                "curve kappa_R={kappa_r:.0} H={h} floor={floor_h:.6} mode=sgd steps=600 lr=2.0e-4 in_region={:.3} nll={nll:.5} rhat={rhat:.5} action_entropy={entropy:.5} nominal_return={:.4} mcse={:.6}",
                if nll <= tau { 1.0 } else { 0.0 },
                rd.arms[0].mean,
                rd.arms[0].mcse
            );
        }
    }

    println!("wall_clock_s={:.2}", started.elapsed().as_secs_f64());
    println!("runtime_ok");
}

/// NLL / R̂ / in-region on a held-out corpus for a set of members.
fn report_scores(
    target: &TransformerReturnTarget,
    members: &[Vec<f32>],
    shapes: &DtShapes,
    test_states: &[[f32; 2]],
    test_acts: &[u32],
    tau: f64,
) -> (f64, f64, f64) {
    let b = state_batch(test_states, test_acts);
    let n = test_states.len();
    let mut nll = 0.0;
    let mut inr = 0.0;
    for th in members {
        let t = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
        let p = probs_of(&t, shapes, &b).expect("probs");
        let mut acc = 0.0;
        for (i, y) in test_acts.iter().enumerate() {
            let row = p.get(i).expect("row").to_vec1::<f32>().expect("row vec");
            acc += -(f64::from(row[*y as usize]).max(1e-12)).ln();
        }
        let l = acc / n as f64;
        nll += l;
        if l <= tau {
            inr += 1.0;
        }
    }
    let rhat = mean(
        &members
            .iter()
            .map(|th| target.scalars(th).expect("scalars").1)
            .collect::<Vec<_>>(),
    );
    (nll / members.len() as f64, rhat, inr / members.len() as f64)
}

/// Worst-case absolute return on the planning box, used only to scale
/// `√(KL/2)` into a return bound.
fn return_span(env: &MdpEnv) -> f64 {
    let mut max = 0.0f64;
    for i in 0..=8 {
        for j in 0..=8 {
            let x = [
                -env.x_max + 2.0 * env.x_max * i as f32 / 8.0,
                -env.x_max + 2.0 * env.x_max * j as f32 / 8.0,
            ];
            for a in 0..ACTIONS {
                max = max.max(f64::from(env.reward(x, a)).abs());
            }
        }
    }
    max * env.horizon as f64
}
