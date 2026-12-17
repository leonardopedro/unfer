//! R15.4 Phase 2 — the scaled transformer-RL campaign.
//!
//! Phase 1 put the `H = 2` return-aware objective on a per-step transformer
//! (`d = 8`, `680`-scale parameters, `192` train transitions, `192/680 ≈ 0.28`
//! transitions per parameter) and found the corpus in an overfitting regime.
//! This campaign is the packet's Phase 2:
//!
//! * **Corpus scale-up.** `(96, 16, 16)` trajectories of horizon `8` = `768`
//!   train / `128` test transitions, four times Phase 1's corpus at the same
//!   parameter count, so the overfitting regime is left behind.
//! * **Width comparison.** The full width (`d = 8`) against the compact one
//!   (`d = 4`), both fitted by the same Adam budget.
//! * **Full-sequence RTG conditioning.** The per-step tier scores a length-1
//!   sequence (RTG bin `0`); the full-sequence tier scores the whole
//!   `(g_t, o_t, a_t)` trajectory with `4` RTG bins from the corpus's own
//!   return-to-go quantiles, so the causal DT sees history and the return
//!   token.  Both are `dt_forward` policies; the difference is the conditional.
//! * **Return-aware against plain NLL at scale.** The Phase 1 objective
//!   (`policy_rl::TransformerReturnTarget`, `H = 2`, `κ_R = 15 000`) fitted by
//!   gradient on the length-1 tier, against the same tier fitted on NLL.  The
//!   two are rolled out from identical starts under identical action-noise
//!   seeds, so the contrast is reported paired by start and clustered by seed
//!   family, with a declared `separates` verdict.
//! * **BMA vs once-per-episode member draws.** With two independently
//!   initialised members per family, the readout is compared as a per-step
//!   Bayesian model average (every member votes at every step) against drawing
//!   one member per episode and using it for the whole rollout.  The two share
//!   the rollout starts, so the contrast is paired per start and clustered by
//!   seed family, like the return-aware one.
//! * **Mixed-pool distillation.** Visited-only against visited + perturbed +
//!   one DAgger round of the student's own rollout states, for two student
//!   widths.  Reported with the visitation-weighted KL/TV, the per-step
//!   worst-case KL, and the exact horizon-scaled `S5` bound
//!   `½·R_span·H(H+1)·√(KL/2)` — the `½H(H+1)` factor Phase 1 omitted.  Both
//!   pools train the same student seed inside a family, so the mixed-minus-
//!   visited difference is reported per family and clustered on the family
//!   rather than rebuilt from the two pooled arm SEs.
//!
//! Declared reductions, fixed before the run: five seed families × two
//! members, `250` Adam steps at `lr = 2e-3`, no hit-and-run or constrained
//! sampler at this scale (Phase 1's constrained tier is unchanged and remains
//! its recorded result), no `κ_R × H` curve, and the full-sequence tiers are
//! NLL-trained only — the return-aware objective is applied on the length-1
//! tier, where `TransformerReturnTarget` was measured.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_transformer_rl
//! ```

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use pcnl::ensemble_diag::pinsker_return_bound;
use pcnl::mdp::{BehaviourPolicy, Corpus, MdpEnv};
use pcnl::model::Variant;
use pcnl::normalize::NormGrad;
use pcnl::policy_model::{DtBatch, DtShapes, dt_loss_and_grad, init_flat};
use pcnl::policy_readout::dt_step_distributions;
use pcnl::policy_rl::{TransformerReturnTarget, policy_at, state_batch};
use pcnl::rl_track::action_distribution_diversity;
use pcnl::vector_model::EnergyTarget;
use rand::SeedableRng;

const HORIZON: usize = 8;
const TRAIN: usize = 96;
const DEV: usize = 16;
const TEST: usize = 16;
// Five seed families (the Phase 2 rerun widened from three so the
// family-clustered paired interval does not rest on three values).
const FAMILIES: [u64; 5] = [701, 702, 703, 704, 705];
const MEMBERS: usize = 2;
const RTG_BINS: usize = 4;
const ADAM_STEPS: usize = 250;
const ADAM_LR: f64 = 2e-3;
const KAPPA_R: f64 = 15_000.0;
const ROLLOUTS: usize = 24;
const VISIT_EPISODES: usize = 16;
const DISTILL_STEPS: usize = 600;
const DISTILL_LR: f64 = 0.02;
const PERTURB: f32 = 0.05;

fn dev() -> &'static Device {
    pcnl::device::stage_device()
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec")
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

/// One-way cluster-robust standard error, the same estimator
/// `policy_readout::trajectory_clustered_delta` uses, over return rollouts
/// clustered by their start state.
fn clustered_delta(a: &[f64], b: &[f64], cluster: &[usize]) -> (f64, f64) {
    let n = a.len();
    assert_eq!(n, b.len());
    assert_eq!(n, cluster.len());
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let m = mean(&d);
    let mut groups: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
    for (i, g) in cluster.iter().enumerate() {
        let e = groups.entry(*g).or_insert((0.0, 0));
        e.0 += d[i] - m;
        e.1 += 1;
    }
    let g = groups.len().max(1) as f64;
    let ss: f64 = groups.values().map(|(u, _)| u * u).sum();
    let var = if g > 1.0 {
        ss / (n as f64 * n as f64) * g / (g - 1.0)
    } else {
        f64::NAN
    };
    (m, var.sqrt())
}

fn adam(
    theta: &mut [f32],
    steps: usize,
    lr: f64,
    mut grad_at: impl FnMut(&[f32]) -> Option<Vec<f32>>,
) {
    let (mut m, mut v) = (vec![0.0f64; theta.len()], vec![0.0f64; theta.len()]);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    for step in 1..=steps {
        let Some(g) = grad_at(theta) else { return };
        for i in 0..theta.len() {
            let gi = f64::from(g[i]);
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let mh = m[i] / (1.0 - b1.powi(step as i32));
            let vh = v[i] / (1.0 - b2.powi(step as i32));
            theta[i] = (f64::from(theta[i]) - lr * mh / (vh.sqrt() + eps)) as f32;
        }
    }
}

/// The state/action pairs of a corpus, in order.
fn pairs(corpus: &Corpus) -> (Vec<[f32; 2]>, Vec<u32>) {
    let mut states = Vec::new();
    let mut acts = Vec::new();
    for traj in &corpus.trajectories {
        for (x, a) in traj.states.iter().zip(&traj.actions) {
            states.push(*x);
            acts.push(*a as u32);
        }
    }
    (states, acts)
}

/// Quantile bin edges (RTG `→` token id) from the corpus's own returns.
fn rtg_edges(corpus: &Corpus) -> Vec<f32> {
    let mut all: Vec<f32> = corpus
        .trajectories
        .iter()
        .flat_map(|t| t.rtgs.iter().copied())
        .collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| -> f32 {
        let i = ((all.len() - 1) as f64 * f) as usize;
        all[i.min(all.len() - 1)]
    };
    vec![q(0.25), q(0.5), q(0.75)]
}

fn bin_of(x: f32, edges: &[f32]) -> u32 {
    edges.iter().filter(|e| x > **e).count() as u32
}

/// One full `(g, o, a)` sequence per trajectory, RTG bins from `edges`.
fn trajectory_batch(corpus: &Corpus, edges: &[f32]) -> DtBatch {
    let b = corpus.trajectories.len();
    let t = HORIZON;
    let mut state = Vec::with_capacity(b * t * 2);
    let mut rtg = Vec::with_capacity(b * t);
    let mut act = Vec::with_capacity(b * t);
    for traj in &corpus.trajectories {
        // `Corpus` records `horizon + 1` states (the terminal one is not a
        // scored step), so the sequence is the `horizon` scored transitions.
        assert_eq!(
            traj.actions.len(),
            t,
            "corpus trajectories are horizon-long"
        );
        for i in 0..traj.actions.len() {
            state.extend_from_slice(&traj.states[i]);
            rtg.push(bin_of(traj.rtgs[i], edges));
            act.push(traj.actions[i] as u32);
        }
    }
    DtBatch::new(
        Tensor::from_vec(rtg, (b, t), &dev()).expect("rtg"),
        Tensor::from_vec(state, (b, t, 2), &dev()).expect("state"),
        Tensor::from_vec(act, (b, t), &dev()).expect("act"),
        Tensor::from_vec(vec![1.0f32; b * t], (b, t), &dev()).expect("mask"),
    )
    .expect("trajectory batch")
}

fn train_nll(shapes: DtShapes, batch: &DtBatch, start: Vec<f32>) -> Vec<f32> {
    let mut theta = start;
    adam(&mut theta, ADAM_STEPS, ADAM_LR, |t| {
        let ctx = Tensor::from_vec(t.to_vec(), t.len(), &dev()).ok()?;
        let (_, grad) =
            dt_loss_and_grad(&ctx, &shapes, Variant::Standard, batch, NormGrad::Stopped).ok()?;
        grad.flatten_all().ok()?.to_vec1::<f32>().ok()
    });
    theta
}

fn train_return(target: &TransformerReturnTarget, start: Vec<f32>) -> Vec<f32> {
    let mut theta = start;
    adam(&mut theta, ADAM_STEPS, ADAM_LR, |t| {
        target.energy_and_grad(t).map(|(_, g)| g)
    });
    theta
}

/// Mean action NLL of a set of members on a batch, averaged over members.
fn batch_nll(members: &[Vec<f32>], shapes: &DtShapes, batch: &DtBatch) -> f64 {
    let (_, targets) = batch.scored_steps().expect("steps");
    let targets: Vec<usize> = targets.into_iter().map(|a| a as usize).collect();
    let mut total = 0.0;
    for th in members {
        let t = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
        let dists = dt_step_distributions(&t, shapes, Variant::Standard, batch).expect("dists");
        total += nll_of(&dists, &targets);
    }
    total / members.len().max(1) as f64
}

fn nll_of(probs: &[Vec<f64>], targets: &[usize]) -> f64 {
    let mut acc = 0.0;
    for (p, y) in probs.iter().zip(targets) {
        acc -= p[*y].max(1e-12).ln();
    }
    acc / targets.len().max(1) as f64
}

/// Per-step Bayesian model average: every member votes at every step.
fn bma_probs(members: &[Vec<f32>], shapes: &DtShapes, batch: &DtBatch) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for th in members {
        let t = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
        let dists = dt_step_distributions(&t, shapes, Variant::Standard, batch).expect("dists");
        if out.is_empty() {
            out = dists;
        } else {
            for (o, d) in out.iter_mut().zip(&dists) {
                for (oi, di) in o.iter_mut().zip(d) {
                    *oi += *di;
                }
            }
        }
    }
    let n = members.len().max(1) as f64;
    for row in &mut out {
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    out
}

/// One member per trajectory, drawn by seed and held for the whole sequence.
fn episode_probs(
    members: &[Vec<f32>],
    shapes: &DtShapes,
    batch: &DtBatch,
    seed: u64,
) -> Vec<Vec<f64>> {
    let (b, t) = batch.mask.dims2().expect("mask");
    let mut chosen = vec![0usize; b];
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for c in chosen.iter_mut() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *c = (s >> 33) as usize % members.len().max(1);
    }
    let mut all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(members.len());
    for th in members {
        let tt = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
        all.push(dt_step_distributions(&tt, shapes, Variant::Standard, batch).expect("dists"));
    }
    let mut out = Vec::with_capacity(b * t);
    for row in 0..b {
        for step in 0..t {
            out.push(all[chosen[row]][row * t + step].clone());
        }
    }
    out
}

/// Undiscounted Monte-Carlo return of the ensemble policy from one start.
fn rollout(
    env: &MdpEnv,
    members: &[Vec<f32>],
    shapes: &DtShapes,
    start: [f32; 2],
    seed: u64,
) -> f64 {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut x = start;
    let mut total = 0.0;
    for _ in 0..HORIZON {
        let probs: Vec<Vec<f64>> = members.iter().map(|m| policy_at(m, shapes, x)).collect();
        let p = mean_probs(&probs);
        let u: f64 = rand::Rng::random(&mut rng);
        let mut acc = 0.0;
        let mut action = p.len() - 1;
        for (i, pi) in p.iter().enumerate() {
            acc += pi;
            if u <= acc {
                action = i;
                break;
            }
        }
        total += f64::from(env.reward(x, action));
        let z: [f32; 2] = [
            rand::Rng::sample::<f32, _>(&mut rng, rand_distr::StandardNormal),
            rand::Rng::sample::<f32, _>(&mut rng, rand_distr::StandardNormal),
        ];
        x = env.step(x, action, [env.noise * z[0], env.noise * z[1]]);
    }
    total
}

fn mean_probs(rows: &[Vec<f64>]) -> Vec<f64> {
    let a = rows.first().map_or(0, Vec::len);
    let mut out = vec![0.0; a];
    for r in rows {
        for (o, v) in out.iter_mut().zip(r) {
            *o += *v;
        }
    }
    for v in &mut out {
        *v /= rows.len().max(1) as f64;
    }
    out
}

/// Rollout starts: nominal draws from the corpus start law, shifted draws from
/// the test corpus's own states displaced by a declared `0.3`.
fn starts(env: &MdpEnv, nominal: bool, test: &Corpus, n: usize) -> Vec<[f32; 2]> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed_1234);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if nominal {
            // Matching `Corpus`: N(0, 1) per coordinate, clamped inside the box.
            let mut z = [0.0f32; 2];
            for slot in z.iter_mut() {
                let q: f32 = rand::Rng::sample(&mut rng, rand_distr::StandardNormal);
                *slot = q.clamp(-0.9 * env.x_max, 0.9 * env.x_max);
            }
            out.push(z);
        } else {
            let base = test.trajectories[i % test.trajectories.len()].states[0];
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            out.push([
                (base[0] + 0.3 * sign).clamp(-env.x_max, env.x_max),
                (base[1] - 0.3 * sign).clamp(-env.x_max, env.x_max),
            ]);
        }
    }
    out
}

/// Rollout states of an ensemble policy: the visitation distribution.
fn visited(
    env: &MdpEnv,
    members: &[Vec<f32>],
    shapes: &DtShapes,
    episodes: usize,
    seed: u64,
) -> (Vec<[f32; 2]>, Vec<f64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut counts: BTreeMap<(i32, i32), (usize, [f32; 2])> = BTreeMap::new();
    let mut total = 0usize;
    for _ in 0..episodes {
        let mut x = [0.0f32; 2];
        for slot in x.iter_mut() {
            let z: f32 = rand::Rng::sample(&mut rng, rand_distr::StandardNormal);
            *slot = z.clamp(-0.9 * env.x_max, 0.9 * env.x_max);
        }
        for _ in 0..HORIZON {
            let key = ((x[0] * 4.0).round() as i32, (x[1] * 4.0).round() as i32);
            counts.entry(key).or_insert((0, x)).0 += 1;
            total += 1;
            let probs: Vec<Vec<f64>> = members.iter().map(|m| policy_at(m, shapes, x)).collect();
            let p = mean_probs(&probs);
            let u: f64 = rand::Rng::random(&mut rng);
            let mut acc = 0.0;
            let mut action = p.len() - 1;
            for (i, pi) in p.iter().enumerate() {
                acc += pi;
                if u <= acc {
                    action = i;
                    break;
                }
            }
            let z: [f32; 2] = [
                rand::Rng::sample::<f32, _>(&mut rng, rand_distr::StandardNormal),
                rand::Rng::sample::<f32, _>(&mut rng, rand_distr::StandardNormal),
            ];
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

fn teacher_at(members: &[Vec<f32>], shapes: &DtShapes, states: &[[f32; 2]]) -> Vec<Vec<f64>> {
    states
        .iter()
        .map(|x| {
            let rows: Vec<Vec<f64>> = members.iter().map(|m| policy_at(m, shapes, *x)).collect();
            mean_probs(&rows)
        })
        .collect()
}

/// Adam on the state-wise KL to a fixed teacher, with per-state weights.
fn train_student(
    shapes: &DtShapes,
    states: &[[f32; 2]],
    teacher: &[Vec<f64>],
    weights: &[f64],
    start: Vec<f32>,
) -> Vec<f32> {
    let batch = state_batch(states, &vec![0u32; states.len()]);
    let n = states.len();
    let a = shapes.action_vocab;
    let tt = Tensor::from_vec(
        teacher
            .iter()
            .flatten()
            .map(|v| *v as f32)
            .collect::<Vec<f32>>(),
        (n, a),
        &dev(),
    )
    .expect("teacher");
    let w = Tensor::from_vec(
        weights.iter().map(|x| *x as f32).collect::<Vec<f32>>(),
        (n, 1),
        &dev(),
    )
    .expect("weights");
    let mut theta = start;
    adam(&mut theta, DISTILL_STEPS, DISTILL_LR, |t| {
        let var = Var::from_tensor(&Tensor::from_vec(t.to_vec(), t.len(), &dev()).ok()?).ok()?;
        let probs = pcnl::policy_rl::probs_of(var.as_tensor(), shapes, &batch).ok()?;
        let logp = probs.clamp(1e-12f32, 1.0f32).ok()?.log().ok()?;
        let term = tt.mul(&logp).ok()?.neg().ok()?;
        let loss = w.broadcast_mul(&term).ok()?.sum_all().ok()?;
        let grad = loss
            .backward()
            .ok()?
            .get(var.as_tensor())?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        Some(grad)
    });
    theta
}

fn student_probs(theta: &[f32], shapes: &DtShapes, states: &[[f32; 2]]) -> Vec<Vec<f64>> {
    states
        .iter()
        .map(|x| policy_at(theta, shapes, *x))
        .collect()
}

/// Worst-case per-step `KL(teacher‖student)` over the given states — the
/// direction `S5`'s bound consumes.
fn worst_kl(teacher: &[Vec<f64>], student: &[Vec<f64>]) -> f64 {
    let mut worst = 0.0f64;
    for (t, s) in teacher.iter().zip(student) {
        let kl: f64 = t
            .iter()
            .zip(s)
            .map(|(ti, si)| ti * (ti.max(1e-12) / si.max(1e-12)).ln())
            .sum();
        worst = worst.max(kl);
    }
    worst
}

/// Worst-case absolute one-step reward on the box, for the S5 bound.
fn return_span(env: &MdpEnv) -> f64 {
    let mut max = 0.0f64;
    for i in 0..=8 {
        for j in 0..=8 {
            let x = [
                env.x_max * (2.0 * i as f32 / 8.0 - 1.0),
                env.x_max * (2.0 * j as f32 / 8.0 - 1.0),
            ];
            for a in 0..env.actions.len() {
                max = max.max(f64::from(env.reward(x, a)).abs());
            }
        }
    }
    max
}

fn main() {
    let env = MdpEnv {
        horizon: HORIZON,
        ..MdpEnv::default()
    };
    let behavior = BehaviourPolicy {
        feedback: 0.5,
        epsilon: 0.2,
        seed: 17,
    };
    let (train, _dev, test) = Corpus::splits(&env, behavior, (TRAIN, DEV, TEST), 7000);
    let shapes = env.dt_shapes(RTG_BINS, 8, 16, 1);
    let small = env.dt_shapes(RTG_BINS, 4, 8, 1);
    let edges = rtg_edges(&train);
    let (train_states, train_acts) = pairs(&train);
    let (test_states, test_acts) = pairs(&test);
    let step_batch = state_batch(&train_states, &train_acts);
    let step_test = state_batch(&test_states, &test_acts);
    let seq_train = trajectory_batch(&train, &edges);
    let seq_test = trajectory_batch(&test, &edges);
    let span = return_span(&env);

    println!(
        "r15_4b=protocol params_d8={} params_d4={} rtg_bins={RTG_BINS} train_traj={TRAIN} dev_traj={DEV} test_traj={TEST} train_transitions={} test_transitions={} horizon={HORIZON} families={} members={MEMBERS} adam_steps={ADAM_STEPS} adam_lr={ADAM_LR} kappa_r={KAPPA_R} rollout_starts={ROLLOUTS} visit_episodes={VISIT_EPISODES} distill_steps={DISTILL_STEPS} return_span={span:.6}",
        shapes.flat_size(),
        small.flat_size(),
        train.transitions(),
        test.transitions(),
        FAMILIES.len(),
    );

    let mut nll_rows: BTreeMap<(String, &'static str), Vec<f64>> = BTreeMap::new();
    let mut return_rows: BTreeMap<(String, &'static str), Vec<f64>> = BTreeMap::new();
    // The same returns keyed by family as well, so the return-aware/NLL
    // contrast can be paired on the shared rollout starts.
    let mut start_returns: BTreeMap<(String, &'static str, u64), Vec<f64>> = BTreeMap::new();
    let mut paired_rows: BTreeMap<(String, String), Vec<(f64, usize)>> = BTreeMap::new();
    let mut distill_rows: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
    // Mixed-minus-visited visitation-weighted KL, one value per family (both
    // pools train the same student seed), so the aggregate interval is
    // clustered on the family instead of a difference of pooled arm SEs.
    let mut distill_delta_rows: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    // BMA-minus-episode NLL on the sequence tier, one value per family, so the
    // readability contrast is clustered on the family like the return one.
    let mut bma_nll_deltas: Vec<f64> = Vec::new();
    let mut diversity: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut bounds: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for &family in &FAMILIES {
        let init = |sh: &DtShapes, k: usize| -> Vec<f32> {
            flat(&init_flat(sh, 0.1, family + 11 * k as u64))
        };
        let mut per_step_return = Vec::new();
        let mut fullseq_nll = Vec::new();
        let mut fullseq_d4 = Vec::new();

        // Tau and the return floor come from the per-step NLL members, fixed
        // before any return-aware fit runs.
        let mut per_step_ref = Vec::new();
        for k in 0..MEMBERS {
            per_step_ref.push(train_nll(shapes, &step_batch, init(&shapes, k)));
        }
        let (_, targets) = step_batch.scored_steps().expect("steps");
        let targets: Vec<usize> = targets.into_iter().map(|a| a as usize).collect();
        let mut train_nlls = Vec::new();
        for th in &per_step_ref {
            let t = Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta");
            let d =
                dt_step_distributions(&t, &shapes, Variant::Standard, &step_batch).expect("dists");
            train_nlls.push(nll_of(&d, &targets));
        }
        let tau = mean(&train_nlls) + 0.05;
        let probe = TransformerReturnTarget::new(
            &env,
            shapes,
            train_states.clone(),
            train_acts.clone(),
            2,
            0.95,
            tau,
            200.0,
            0.05,
            0.0,
            0.0,
            5,
        );
        let floor = mean(
            &per_step_ref
                .iter()
                .map(|th| probe.scalars(th).expect("probe").1)
                .collect::<Vec<_>>(),
        ) + 0.03;

        // --- per-step return-aware tier (Phase 1 objective, Phase 2 corpus).
        for k in 0..MEMBERS {
            let target = TransformerReturnTarget::new(
                &env,
                shapes,
                train_states.clone(),
                train_acts.clone(),
                2,
                0.95,
                tau,
                200.0,
                0.05,
                KAPPA_R,
                floor,
                5,
            );
            per_step_return.push(train_return(&target, init(&shapes, k)));
        }
        let per_step_nll = per_step_ref;

        // --- full-sequence RTG-conditioned tier, both widths.
        for k in 0..MEMBERS {
            fullseq_nll.push(train_nll(shapes, &seq_train, init(&shapes, k)));
            fullseq_d4.push(train_nll(small, &seq_train, init(&small, k)));
        }

        let arms: Vec<(&str, &DtShapes, &[Vec<f32>], &DtBatch)> = vec![
            ("per-step-nll", &shapes, &per_step_nll, &step_test),
            ("per-step-return", &shapes, &per_step_return, &step_test),
            ("fullseq-nll", &shapes, &fullseq_nll, &seq_test),
            ("fullseq-nll-d4", &small, &fullseq_d4, &seq_test),
        ];

        for (name, sh, members, eval) in &arms {
            let nll = batch_nll(members, sh, eval);
            nll_rows
                .entry(((*name).to_string(), "test"))
                .or_default()
                .push(nll);
            // BMA against once-per-episode member draws on the same test pairs.
            let (_, targets) = eval.scored_steps().expect("steps");
            let targets: Vec<usize> = targets.into_iter().map(|a| a as usize).collect();
            let bma = if *name == "per-step-nll" || *name == "per-step-return" {
                // A length-1 policy has no sequence to condition on; score the
                // same state/action pairs from the per-step batch instead.
                let t: Vec<Tensor> = members
                    .iter()
                    .map(|th| Tensor::from_vec(th.clone(), th.len(), &dev()).expect("theta"))
                    .collect();
                let mut dists: Vec<Vec<f64>> = Vec::new();
                for tt in &t {
                    let d = dt_step_distributions(tt, sh, Variant::Standard, eval).expect("dists");
                    if dists.is_empty() {
                        dists = d;
                    } else {
                        for (o, x) in dists.iter_mut().zip(&d) {
                            for (oi, xi) in o.iter_mut().zip(x) {
                                *oi += *xi;
                            }
                        }
                    }
                }
                for row in &mut dists {
                    for v in row.iter_mut() {
                        *v /= members.len() as f64;
                    }
                }
                nll_of(&dists, &targets)
            } else {
                nll_of(&bma_probs(members, sh, &seq_test), &targets)
            };
            let episode = if *name == "per-step-nll" || *name == "per-step-return" {
                bma
            } else {
                nll_of(
                    &episode_probs(members, sh, &seq_test, family + 77),
                    &targets,
                )
            };
            println!(
                "r15_4b=arm family={family} arm={name} params={} test_nll={nll:.6} bma_nll={bma:.6} episode_nll={episode:.6} bma_minus_episode={:+.6}",
                sh.flat_size(),
                bma - episode
            );
            // The length-1 tiers score one pair per sequence, so the two
            // readouts coincide there by construction; the sequence tier is
            // where the per-step mixture and the episode draw differ, and its
            // per-family deltas are what the clustered aggregate summarises.
            if *name == "fullseq-nll" {
                bma_nll_deltas.push(bma - episode);
            }

            // Nominal and shifted returns of the BMA policy, clustered by start.
            for (kind, nominal) in [("nominal", true), ("shifted", false)] {
                let starts_here = starts(&env, nominal, &test, ROLLOUTS);
                let mut values = Vec::with_capacity(ROLLOUTS);
                for (i, x) in starts_here.iter().enumerate() {
                    values.push(rollout(&env, members, sh, *x, family * 131 + i as u64));
                }
                let (m, se) = mean_se(&values);
                return_rows
                    .entry(((*name).to_string(), kind))
                    .or_default()
                    .extend(values.iter().copied());
                start_returns
                    .entry(((*name).to_string(), kind, family))
                    .or_default()
                    .extend(values.iter().copied());
                println!(
                    "r15_4b=return family={family} arm={name} split={kind} mean={m:.6} se={se:.6} starts={ROLLOUTS}"
                );
                // Store the per-start values for the BMA/episode pairing below.
                if *name == "fullseq-nll" && kind == "nominal" {
                    let mut single = Vec::with_capacity(ROLLOUTS);
                    let mut rng_seed = family * 977;
                    for (i, x) in starts_here.iter().enumerate() {
                        let pick = ((rng_seed >> 3) as usize + i) % members.len();
                        rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        single.push(rollout(
                            &env,
                            &[members[pick].clone()],
                            sh,
                            *x,
                            family * 131 + i as u64,
                        ));
                    }
                    let cluster: Vec<usize> = (0..ROLLOUTS).collect();
                    let (delta, dse) = clustered_delta(&values, &single, &cluster);
                    println!(
                        "r15_4b=bma_vs_episode family={family} split={kind} delta={delta:+.6} clustered_se={dse:.6} members={MEMBERS}"
                    );
                    paired_rows
                        .entry(("bma_vs_episode".into(), kind.into()))
                        .or_default()
                        .push((delta, cluster.len()));
                }
            }
        }

        // --- diversity on the test states: pairwise TV between member policies.
        for (name, sh, members, _) in &arms {
            let policies: Vec<Vec<Vec<f64>>> = members
                .iter()
                .map(|th| test_states.iter().map(|x| policy_at(th, sh, *x)).collect())
                .collect();
            let (mean_tv, worst_tv) = action_distribution_diversity(&policies).expect("diversity");
            println!(
                "r15_4b=diversity family={family} arm={name} mean_tv={mean_tv:.6} worst_tv={worst_tv:.6}"
            );
            diversity
                .entry((*name).to_string())
                .or_default()
                .push(mean_tv);
        }

        // --- distillation from the full-sequence BMA teacher.
        let (vis_states, vis_w) = visited(&env, &fullseq_nll, &shapes, VISIT_EPISODES, family + 9);
        let teacher_vis = teacher_at(&fullseq_nll, &shapes, &vis_states);
        // The mixed pool: the visited states plus perturbed copies plus one
        // DAgger round of the student's own rollout states.
        let mut mixed_states = vis_states.clone();
        let mut mixed_w = vis_w.clone();
        let mut s = family ^ 0x00c0_ffee;
        for (x, w) in vis_states.iter().zip(&vis_w) {
            for j in 0..2 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                let v = (((s >> 33) as f64 / (1u64 << 31) as f64) - 0.5) as f32;
                mixed_states.push([
                    (x[0] + PERTURB * (if j == 0 { 1.0 } else { -1.0 }) * (u as f32))
                        .clamp(-env.x_max, env.x_max),
                    (x[1] + PERTURB * v).clamp(-env.x_max, env.x_max),
                ]);
                mixed_w.push(w * 0.5);
            }
        }
        // One DAgger round: roll out the *initial* student (before training) and
        // add the states it visits, so the pool covers where a distilled policy
        // would actually go rather than only where the teacher goes.
        let student_zero = flat(&init_flat(&shapes, 0.1, family + 55));
        let (dagger_states, _) = visited(
            &env,
            &[student_zero],
            &shapes,
            VISIT_EPISODES / 2,
            family + 41,
        );
        for (i, x) in dagger_states.iter().enumerate() {
            mixed_states.push(*x);
            mixed_w.push(vis_w[i % vis_w.len()] * 0.25);
        }
        let teacher_mixed = teacher_at(&fullseq_nll, &shapes, &mixed_states);

        let mut family_kl: BTreeMap<(&'static str, &'static str), f64> = BTreeMap::new();
        for (sname, sh) in [("same", &shapes), ("compressed", &small)] {
            for (pool, states, weights, teacher) in [
                ("visited", &vis_states, &vis_w, &teacher_vis),
                ("mixed", &mixed_states, &mixed_w, &teacher_mixed),
            ] {
                let theta = train_student(
                    sh,
                    states,
                    teacher,
                    weights,
                    flat(&init_flat(sh, 0.1, family + 55)),
                );
                let got = student_probs(&theta, sh, states);
                let (kl, tv) = pcnl::policy_rl::kl_tv(teacher, &got, Some(weights));
                let kl_max = worst_kl(teacher, &got);
                // `S5`: `½·R_span·H(H+1)·√(KL_max/2)`, with the per-step
                // worst-case KL over the pool's own states.
                let bound =
                    pinsker_return_bound(span, HORIZON, (kl_max / 2.0).sqrt()).expect("bound");
                println!(
                    "r15_4b=distill family={family} student={sname} params={} pool={pool} states={} kl_vis={kl:.6} tv_vis={tv:.6} worst_kl={kl_max:.6} bound={bound:.6} kl_le_tau={} tau={tau:.6}",
                    sh.flat_size(),
                    states.len(),
                    kl <= tau
                );
                distill_rows
                    .entry((sname.to_string(), pool.to_string()))
                    .or_default()
                    .push(kl);
                bounds
                    .entry(format!("{sname}-{pool}"))
                    .or_default()
                    .push(bound);
                family_kl.insert((sname, pool), kl);
            }
        }
        for sname in ["same", "compressed"] {
            let delta = family_kl[&(sname, "mixed")] - family_kl[&(sname, "visited")];
            println!("r15_4b=mixed_vs_visited family={family} student={sname} delta={delta:+.6}");
            distill_delta_rows
                .entry(sname.to_string())
                .or_default()
                .push(delta);
        }
    }

    // --- Return-aware against the NLL baseline, paired by rollout start.
    // Both arms roll out from the identical start under the identical
    // action-noise seed (`family * 131 + i`), so the estimand is the mean of
    // the per-start differences rather than a difference of pooled means:
    // pairing removes the start-to-start variance that dominates the unpaired
    // SEs.  The aggregate is the mean of the five family deltas with the
    // family as the cluster; `separates` is the declared rule that this
    // interval excludes zero at two standard errors.
    for split in ["nominal", "shifted"] {
        let mut family_deltas = Vec::new();
        for &family in &FAMILIES {
            let treat = start_returns.get(&("per-step-return".to_string(), split, family));
            let base = start_returns.get(&("per-step-nll".to_string(), split, family));
            let (treat, base) = match (treat, base) {
                (Some(t), Some(b)) => (t, b),
                _ => continue,
            };
            let diffs: Vec<f64> = treat.iter().zip(base).map(|(a, b)| a - b).collect();
            let (m, se) = mean_se(&diffs);
            println!(
                "r15_4b=paired family={family} split={split} contrast=per-step-return_vs-per-step-nll delta={m:+.6} se={se:.6} starts={}",
                diffs.len()
            );
            family_deltas.push(m);
        }
        let (m, se) = mean_se(&family_deltas);
        let separates = m.abs() > 2.0 * se;
        println!(
            "r15_4b=paired_contrast contrast=per-step-return_vs-per-step-nll split={split} delta_mean={m:+.6} se={se:.6} families={} starts={ROLLOUTS} separates={separates}",
            family_deltas.len()
        );
    }

    // --- Aggregates over the five families.
    for ((arm, split), values) in &nll_rows {
        let (m, se) = mean_se(values);
        println!("r15_4b=aggregate arm={arm} split={split} metric=test_nll mean={m:.6} se={se:.6}");
    }
    for ((arm, split), values) in &return_rows {
        let (m, se) = mean_se(values);
        println!("r15_4b=aggregate arm={arm} split={split} metric=return mean={m:.6} se={se:.6}");
    }
    for ((contrast, split), cells) in &paired_rows {
        let values: Vec<f64> = cells.iter().map(|(v, _)| *v).collect();
        let (m, se) = mean_se(&values);
        println!(
            "r15_4b=aggregate contrast={contrast} split={split} delta_mean={m:+.6} se={se:.6} families={}",
            values.len()
        );
    }
    for ((sname, pool), values) in &distill_rows {
        let (m, se) = mean_se(values);
        println!(
            "r15_4b=aggregate student={sname} pool={pool} metric=kl_vis mean={m:.6} se={se:.6}"
        );
    }
    for (sname, values) in &distill_delta_rows {
        let (m, se) = mean_se(values);
        println!(
            "r15_4b=aggregate contrast=mixed_vs_visited student={sname} delta_mean={m:+.6} se={se:.6} families={}",
            values.len()
        );
    }
    {
        let (m, se) = mean_se(&bma_nll_deltas);
        println!(
            "r15_4b=aggregate contrast=bma_nll_vs_episode delta_mean={m:+.6} se={se:.6} families={}",
            bma_nll_deltas.len()
        );
    }
    for (arm, values) in &diversity {
        let (m, se) = mean_se(values);
        println!("r15_4b=aggregate arm={arm} metric=mean_tv mean={m:.6} se={se:.6}");
    }
    for (key, values) in &bounds {
        let (m, se) = mean_se(values);
        println!("r15_4b=aggregate bound={key} mean={m:.6} se={se:.6}");
    }
    println!("r15_4b=runtime_ok families={}", FAMILIES.len());
}
