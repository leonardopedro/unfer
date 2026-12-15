//! R15.5 — binding-budget **shift** stream with prior carry.
//!
//! R14's `r14_continual_stream` cut classes of **one** corpus and its warm
//! entry reached `L ≤ τ` on every member (`36/36` `Ceiling` stops), so the
//! declared warm-entry cap never bound and `run_hit_and_run` could only see the
//! fixed zero-mean prior.  This campaign builds the packet R15.5 declares:
//!
//! * **Multi-domain shift.** Rounds 0–1 are classes `0,1` of the 20 Newsgroups
//!   UltraBERT fixture; rounds 2–3 are classes `0,1` of the AG News fixture.
//!   The second domain therefore arrives at round 2 while rounds 0–1 stay in
//!   the training prefix, so `RMSE_r(T_j)` for `j < 2` measures retention
//!   across the shift.  Both fixtures are 768-dim, 240 train / 120 test,
//!   4 classes (`60` train / `30` test per class), so the blocks are matched.
//! * **Binding cap.** `WARM_STEPS = 120` at `lr = 0.02` against `τ = 0.75`; the
//!   measured `Ceiling` stop fraction is printed and the packet's acceptance
//!   requires it to be `< 1.0`.
//! * **Prior carry.** `run_hit_and_run_at` (new, `src/vector_model.rs`) accepts
//!   a prior mean, so the carried arm passes `Q_{t-1}`'s mean and covariance as
//!   the next round's prior.  `CARRIED_SHRINK = 0.5` mixes the particle
//!   covariance with the baseline prior covariance and `CARRIED_INFLATE = 2`
//!   widens it, both fixed before the run: a `3 × 6`-draw cloud in 57,378
//!   dimensions has a near-singular diagonal summary, and an unshrunk carry
//!   would freeze every coordinate the draws did not move.
//! * **Low-rank carry.** `LowRankPosterior` (rank `8`) reparameterises the
//!   previous cloud as `θ = mu + B diag(s) z`, `z ~ N(0, I_8)`, and the same
//!   warm entry + hit-and-run runs in the chart (`run_hit_and_run`, `prior_c =
//!   1`, zero mean), then lifts.  This is the `S1` product-subspace structure
//!   the packet names.
//!
//! Targets are synthetic: each domain gets its own `SyntheticTeacher` seed, so
//! the shift changes both the input corpus and the scoring map.  The fixtures
//! carry class labels but no real-valued targets, so this is declared, not an
//! inference about document-level regression.
//!
//! Reported: paired per-slice RMSE deltas across 3 seed families, per-slice
//! RMSE **and** Gaussian NLL (`σ = 0.05`), forgetting, in-region fraction,
//! sequential prior-shift KL (`gauss_kl_diag`: both the summaries as fitted and
//! the shrunk carry distributions actually used), warm-entry steps and stops,
//! and per-arm wall clock.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_shift_stream
//! ```

use std::collections::BTreeMap;
use std::time::Instant;

use candle_core::{Tensor};
use pcnl::continual::{DiagonalPosterior, LowRankPosterior, gauss_kl_diag};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, warm_entry};
use pcnl::ensemble_diag::in_region_fraction;
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::subspace::AffineSubspace;
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, SyntheticTeacher, VectorRegression, VectorShapes, adam_fit,
    init_flat_prior, predict as predict_flat, run_hit_and_run, run_hit_and_run_at,
};

const ROUNDS: usize = 4;
const MEMBERS: usize = 3;
const SEED_FAMILIES: [u64; 3] = [101, 202, 303];
const DOMAINS: [(&str, &str, u64); 2] = [
    (
        "20ng",
        "docs/fixtures/ultrabert_20ng4_embeddings.safetensors",
        20261127,
    ),
    (
        "agnews",
        "docs/fixtures/ultrabert_agnews_embeddings.safetensors",
        20261204,
    ),
];
/// `(domain, class)` for each round: two classes of each corpus, in order.
const ROUND_PLAN: [(usize, usize); ROUNDS] = [(0, 0), (0, 1), (1, 0), (1, 1)];
const ARM_NAMES: [&str; 5] = [
    "ensemble-carried",
    "ensemble-lowrank",
    "ensemble-joint",
    "point-prefix",
    "batch-only",
];

/// Declared ceiling.  `τ = 0.75` (R14's value) is reached from every start
/// before the first warm-entry check, so the cap never binds; `τ = 0.10` is the
/// binding configuration this campaign is recorded against.  Both runs are
/// committed logs and the header prints `tau=`; `R15_5_TAU` replays the other.
const TAU: f64 = 0.10;
const WARM_STEPS: usize = 120;
const WARM_LR: f64 = 0.02;
const HITRUN_MOVES: usize = 30;
const HITRUN_BURN: usize = 10;
const HITRUN_THIN: usize = 2;
const HITRUN_DRAWS: usize = 6;
const ADAM_STEPS: usize = 300;
const NOISE: f64 = 0.05;
const LAMBDA: f64 = 1.0;
const PRIOR_SIGMA: f64 = 0.05;
const CARRIED_SHRINK: f64 = 0.5;
const CARRIED_INFLATE: f64 = 2.0;
const SUMMARY_STD_FLOOR: f32 = 1e-9;
const LOWRANK_RANK: usize = 8;
const LOWRANK_MIN_STD: f32 = 1e-4;

/// Per-row normalisation so `τ` is an RMSE in target units.
struct PerRow<'a, T: EnergyTarget + ?Sized> {
    inner: &'a T,
    n: f64,
}

impl<T: EnergyTarget + ?Sized> EnergyTarget for PerRow<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn energy(&self, theta: &[f32]) -> Option<f64> {
        self.inner.energy(theta).map(|u| u / self.n)
    }
    fn energy_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        let (u, g) = self.inner.energy_and_grad(theta)?;
        Some((
            u / self.n,
            g.into_iter()
                .map(|x| (f64::from(x) / self.n) as f32)
                .collect(),
        ))
    }
}

/// One training block: all rows of one class of one corpus.
struct Block {
    x: Vec<f32>,
    y: Vec<f64>,
}

/// One evaluation slice: the held-out rows of the round's class.
struct Slice {
    round: usize,
    x: Vec<f32>,
    y: Vec<f64>,
    rows: usize,
}

fn tensor(v: &[f32]) -> Tensor {
    Tensor::from_vec(v.to_vec(), v.len(), pcnl::device::stage_device()).expect("cpu tensor")
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.to_vec1::<f32>().expect("flat weights")
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn loss_at(target: &VectorRegression, theta: &[f32]) -> f64 {
    target
        .energy_and_grad(theta)
        .map(|(u, _)| u / target.rows() as f64)
        .unwrap_or(f64::INFINITY)
}

fn member_prediction(shapes: &VectorShapes, w: &[f32], slice: &Slice) -> Vec<f64> {
    let mut out = Vec::with_capacity(slice.rows * shapes.output);
    for i in 0..slice.rows {
        let e = &slice.x[i * shapes.input..(i + 1) * shapes.input];
        let p = predict_flat(w, shapes, e).expect("prediction");
        out.extend(p.iter().map(|v| f64::from(*v)));
    }
    out
}

/// Equal-weight ensemble-mean RMSE and Gaussian NLL (`σ = NOISE`) on one slice.
fn ensemble_metrics(shapes: &VectorShapes, members: &[Vec<f32>], slice: &Slice) -> (f64, f64) {
    let preds: Vec<Vec<f64>> = members
        .iter()
        .map(|w| member_prediction(shapes, w, slice))
        .collect();
    let mut mean = vec![0.0f64; slice.y.len()];
    for p in &preds {
        for (acc, v) in mean.iter_mut().zip(p) {
            *acc += *v;
        }
    }
    for v in &mut mean {
        *v /= preds.len() as f64;
    }
    let var = NOISE * NOISE;
    let mut sse = 0.0;
    let mut nll = 0.0;
    for (p, y) in mean.iter().zip(&slice.y) {
        let e = p - y;
        sse += e * e;
        nll += 0.5 * (2.0 * std::f64::consts::PI * var).ln() + e * e / (2.0 * var);
    }
    (
        (sse / slice.y.len() as f64).sqrt(),
        nll / slice.y.len() as f64,
    )
}

/// The previous posterior cloud reparameterised as `θ = mu + B diag(s) z`.
struct Chart<'a> {
    inner: &'a VectorRegression,
    subspace: AffineSubspace,
}

impl EnergyTarget for Chart<'_> {
    fn dim(&self) -> usize {
        self.subspace.dim()
    }
    fn energy(&self, z: &[f32]) -> Option<f64> {
        self.inner.energy(&self.subspace.lift(z))
    }
    fn energy_and_grad(&self, z: &[f32]) -> Option<(f64, Vec<f32>)> {
        let theta = self.subspace.lift(z);
        let (u, g) = self.inner.energy_and_grad(&theta)?;
        Some((u, self.subspace.gradient_to_z(&g)))
    }
}

#[derive(Default)]
struct Table {
    rmse: BTreeMap<(String, usize, usize), Vec<f64>>,
    nll: BTreeMap<(String, usize, usize), Vec<f64>>,
    in_region: BTreeMap<(String, usize), Vec<f64>>,
    paired: BTreeMap<(String, String), Vec<f64>>,
    paired_nll: BTreeMap<(String, String), Vec<f64>>,
}

fn main() {
    let shapes = VectorShapes::new(768, 2).expect("declared vector shapes");
    assert_eq!(shapes.flat_size(), 57_378);
    let prior_c0: Vec<f64> = shapes
        .prior_scales()
        .iter()
        .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
        .collect();

    // --- Fixtures: two domains, two classes each, synthetic per-domain targets.
    let mut blocks: Vec<Block> = Vec::new();
    let mut slices: Vec<Slice> = Vec::new();
    let mut domain_rows = Vec::new();
    for (domain, (name, path, teacher_seed)) in DOMAINS.iter().enumerate() {
        let table = EmbeddingTable::load(std::path::Path::new(path)).expect("fixture");
        assert_eq!(table.dim(), shapes.input, "{name} width");
        let teacher = SyntheticTeacher::new(table.dim(), shapes.output, *teacher_seed);
        let train_rows = table.x(Split::Train).len() / table.dim();
        let test_rows = table.x(Split::Test).len() / table.dim();
        domain_rows.push((name.to_string(), train_rows, test_rows));
        for &(d, class) in &ROUND_PLAN {
            if d != domain {
                continue;
            }
            let mut bx = Vec::new();
            let mut by = Vec::new();
            for i in 0..train_rows {
                if table.y(Split::Train)[i] as usize != class {
                    continue;
                }
                let e = table.x(Split::Train)[i * shapes.input..(i + 1) * shapes.input].to_vec();
                // Domain 0 keeps R14's target seeds; domain 1 is a disjoint
                // block of seeds, so the scoring map shifts with the corpus.
                let seed = 9_000 + 100_000 * domain as u64 + i as u64;
                let t = teacher.targets(&e, NOISE, seed);
                bx.extend_from_slice(&e);
                by.extend(t.iter().map(|v| f64::from(*v)));
            }
            assert!(!by.is_empty(), "{name} class {class} block is empty");
            blocks.push(Block { x: bx, y: by });

            let mut sx = Vec::new();
            let mut sy = Vec::new();
            for i in 0..test_rows {
                if table.y(Split::Test)[i] as usize != class {
                    continue;
                }
                let e = table.x(Split::Test)[i * shapes.input..(i + 1) * shapes.input].to_vec();
                let seed = 19_000 + 100_000 * domain as u64 + i as u64;
                let t = teacher.targets(&e, NOISE, seed);
                sx.extend_from_slice(&e);
                sy.extend(t.iter().map(|v| f64::from(*v)));
            }
            let rows = sy.len() / shapes.output;
            slices.push(Slice {
                round: slices.len(),
                x: sx,
                y: sy,
                rows,
            });
        }
    }
    assert_eq!(blocks.len(), ROUNDS);
    assert_eq!(slices.len(), ROUNDS);
    let dim = shapes.flat_size();

    let tau = std::env::var("R15_5_TAU")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(TAU);
    let config = SatisficingConfig {
        tau,
        kappa: 20.0,
        alpha: 0.05,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let strict = SatisficingConfig {
        kappa: 2_000_000.0,
        ..config
    };
    let warm_cfg = WarmEntryConfig {
        max_steps: WARM_STEPS,
        lr: WARM_LR,
        tau: config.tau,
        knee: KneeRule::default(),
    };
    let hitrun_cfg = HitRunConfig {
        moves: HITRUN_MOVES,
        burn: HITRUN_BURN,
        thin: HITRUN_THIN,
        draws: HITRUN_DRAWS,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };

    println!(
        "r15_5=stream shapes={} members={MEMBERS} families={} rounds={ROUNDS} plan={:?} domains={:?} noise={NOISE} tau={} kappa_strict={} warm_steps_cap={WARM_STEPS} warm_lr={WARM_LR} hitrun_moves={HITRUN_MOVES} hitrun_draws={HITRUN_DRAWS} adam_steps={ADAM_STEPS} carry_shrink={CARRIED_SHRINK} carry_inflate={CARRIED_INFLATE} lowrank_rank={LOWRANK_RANK}",
        shapes.flat_size(),
        SEED_FAMILIES.len(),
        ROUND_PLAN,
        domain_rows,
        config.tau,
        strict.kappa,
    );

    let mut agg = Table::default();
    let mut warm_stops: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    let mut warm_steps: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
    let mut arm_wall: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
    let mut kl_prior: Vec<f64> = Vec::new();
    let mut kl_fitted: Vec<f64> = Vec::new();
    let mut family_wall = Vec::new();

    for (family_index, &family) in SEED_FAMILIES.iter().enumerate() {
        let started = Instant::now();
        let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();
        let prior_starts: Vec<Vec<f32>> = seeds
            .iter()
            .map(|&seed| flat(&init_flat_prior(&shapes, PRIOR_SIGMA, seed)))
            .collect();

        let mut carried: Vec<Vec<f32>> = prior_starts.clone();
        let mut lowrank_members: Vec<Vec<f32>> = prior_starts.clone();
        let mut joint: Vec<Vec<f32>> = prior_starts.clone();
        let mut point: Vec<f32> = prior_starts[0].clone();
        let mut batch_point: Vec<f32> = prior_starts[0].clone();
        // Previous carried posterior cloud and the carry actually used.
        let mut cloud: Option<Vec<Vec<f32>>> = None;
        let mut carry: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut fitted: Option<DiagonalPosterior> = None;

        for round in 0..ROUNDS {
            // The low-rank arm charts the *previous* round's cloud, so hold it
            // before this round's carried draws replace it.
            let previous_cloud = cloud.take();
            let mut px = Vec::new();
            let mut py = Vec::new();
            for block in &blocks[..=round] {
                px.extend_from_slice(&block.x);
                py.extend(block.y.iter().map(|v| *v as f32));
            }
            let train = VectorRegression::new(shapes, px, py, NOISE, LAMBDA).expect("prefix");
            let block_y: Vec<f32> = blocks[round].y.iter().map(|v| *v as f32).collect();
            let block_train =
                VectorRegression::new(shapes, blocks[round].x.clone(), block_y, NOISE, LAMBDA)
                    .expect("block");
            let per_row = PerRow {
                inner: &train,
                n: train.rows() as f64,
            };
            let strict_sat =
                Satisficing::new(&per_row, strict, "vector-regression", "mean").expect("config");
            let strict_identity = strict_sat.identity(&prior_c0);

            let (prior_mu, prior_c) = match &carry {
                Some((m, c)) => (m.clone(), c.clone()),
                None => (vec![0.0; dim], prior_c0.clone()),
            };

            // --- ensemble-carried: warm entry + hit-and-run on the carried prior.
            let arm_started = Instant::now();
            let mut next_carried = Vec::with_capacity(MEMBERS);
            let mut particles: Vec<Vec<f32>> = Vec::new();
            let mut carried_in = 0usize;
            let mut carried_steps = 0usize;
            let mut carried_accept = (0usize, 0usize);
            for (i, start) in carried.iter().enumerate() {
                let warm = warm_entry(&per_row, start, warm_cfg).expect("warm entry");
                *warm_stops
                    .entry(("ensemble-carried".into(), warm.stop.label()))
                    .or_default() += 1;
                carried_steps += warm.steps;
                let chain = run_hit_and_run_at(
                    &strict_sat,
                    &prior_mu,
                    &prior_c,
                    hitrun_cfg.clone(),
                    warm.theta.clone(),
                    seeds[i] + 1000 * (round as u64 + 1),
                )
                .expect("hit-and-run");
                carried_accept.0 += chain.accepted;
                carried_accept.1 += chain.proposals;
                let retained = chain
                    .draws
                    .iter()
                    .rev()
                    .find(|d| loss_at(&train, d) <= strict.tau)
                    .cloned()
                    .unwrap_or_else(|| chain.theta.clone());
                if loss_at(&train, &retained) <= strict.tau {
                    carried_in += 1;
                }
                particles.extend(chain.draws.iter().cloned());
                next_carried.push(retained);
            }
            carried = next_carried;
            arm_wall
                .entry(("ensemble-carried".into(), round))
                .or_default()
                .push(arm_started.elapsed().as_secs_f64());

            // The posterior summary and the next round's carry.
            let q =
                DiagonalPosterior::from_particles(&particles, SUMMARY_STD_FLOOR).expect("summary");
            let mut c_next = Vec::with_capacity(dim);
            for (s, c0) in q.std().iter().zip(&prior_c0) {
                let var = f64::from(*s).powi(2);
                let shrunk = CARRIED_SHRINK * var + (1.0 - CARRIED_SHRINK) * c0;
                c_next.push(CARRIED_INFLATE.powi(2) * shrunk);
            }
            let m_next: Vec<f64> = q.mean().iter().map(|v| f64::from(*v)).collect();
            if let (Some((prev_m, prev_c)), Some(prev_q)) = (&carry, &fitted)
                && let Some(kl) = gauss_kl_diag(&m_next, &c_next, prev_m, prev_c)
                && let Some(kl_fit) = q.kl_to(prev_q)
            {
                println!(
                    "r15_5=prior_shift seed={family} round={round} kl_carry={kl:.6} kl_fitted={kl_fit:.6} prior_std_mean={:.6} fitted_std_mean={:.6}",
                    (c_next.iter().sum::<f64>() / dim as f64).sqrt(),
                    (q.std().iter().map(|s| f64::from(*s)).sum::<f64>() / dim as f64).sqrt(),
                );
                kl_prior.push(kl);
                kl_fitted.push(kl_fit);
            }
            carry = Some((m_next, c_next));
            fitted = Some(q);
            cloud = Some(particles);

            // --- ensemble-lowrank: the previous cloud's chart, z ~ N(0, I_r).
            let arm_started = Instant::now();
            let mut next_lowrank = Vec::with_capacity(MEMBERS);
            let mut lowrank_in = 0usize;
            let mut lowrank_steps = 0usize;
            let mut lowrank_accept = (0usize, 0usize);
            if round == 0 {
                // No posterior yet: the same protocol from the fixed prior draws.
                for (i, start) in lowrank_members.iter().enumerate() {
                    let warm = warm_entry(&per_row, start, warm_cfg).expect("warm entry");
                    *warm_stops
                        .entry(("ensemble-lowrank".into(), warm.stop.label()))
                        .or_default() += 1;
                    lowrank_steps += warm.steps;
                    let chain = run_hit_and_run(
                        &strict_sat,
                        &prior_c0,
                        hitrun_cfg.clone(),
                        warm.theta.clone(),
                        seeds[i] + 1000 * (round as u64 + 1) + 3,
                    )
                    .expect("hit-and-run");
                    lowrank_accept.0 += chain.accepted;
                    lowrank_accept.1 += chain.proposals;
                    let retained = chain
                        .draws
                        .iter()
                        .rev()
                        .find(|d| loss_at(&train, d) <= strict.tau)
                        .cloned()
                        .unwrap_or(chain.theta);
                    if loss_at(&train, &retained) <= strict.tau {
                        lowrank_in += 1;
                    }
                    next_lowrank.push(retained);
                }
            } else {
                let cloud = previous_cloud.expect("previous cloud");
                let posterior = LowRankPosterior::from_particles(
                    &cloud,
                    LOWRANK_RANK,
                    family + 7,
                    LOWRANK_MIN_STD,
                )
                .expect("low-rank posterior");
                let subspace = posterior.subspace().expect("chart");
                let rank = subspace.dim();
                let chart = Chart {
                    inner: &train,
                    subspace: subspace.clone(),
                };
                let chart_row = PerRow {
                    inner: &chart,
                    n: train.rows() as f64,
                };
                let chart_sat = Satisficing::new(&chart_row, strict, "vector-regression", "mean")
                    .expect("config");
                let z0 = vec![0.0f32; rank];
                for &seed in seeds.iter().take(MEMBERS) {
                    let warm = warm_entry(&chart_row, &z0, warm_cfg).expect("chart warm entry");
                    *warm_stops
                        .entry(("ensemble-lowrank".into(), warm.stop.label()))
                        .or_default() += 1;
                    lowrank_steps += warm.steps;
                    let chain = run_hit_and_run(
                        &chart_sat,
                        &vec![1.0; rank],
                        hitrun_cfg.clone(),
                        warm.theta.clone(),
                        seed + 1000 * (round as u64 + 1) + 3,
                    )
                    .expect("chart hit-and-run");
                    lowrank_accept.0 += chain.accepted;
                    lowrank_accept.1 += chain.proposals;
                    let retained = chain
                        .draws
                        .iter()
                        .rev()
                        .find(|z| chart_row.energy(z).is_some_and(|u| u <= strict.tau))
                        .cloned()
                        .unwrap_or(chain.theta);
                    let theta = subspace.lift(&retained);
                    if loss_at(&train, &theta) <= strict.tau {
                        lowrank_in += 1;
                    }
                    next_lowrank.push(theta);
                }
            }
            lowrank_members = next_lowrank;
            arm_wall
                .entry(("ensemble-lowrank".into(), round))
                .or_default()
                .push(arm_started.elapsed().as_secs_f64());

            // --- ensemble-joint: the same protocol from the fixed prior draws.
            let arm_started = Instant::now();
            let mut next_joint = Vec::with_capacity(MEMBERS);
            let mut joint_in = 0usize;
            let mut joint_steps = 0usize;
            let mut joint_accept = (0usize, 0usize);
            for (i, start) in joint.iter().enumerate() {
                let warm = warm_entry(&per_row, start, warm_cfg).expect("warm entry");
                *warm_stops
                    .entry(("ensemble-joint".into(), warm.stop.label()))
                    .or_default() += 1;
                joint_steps += warm.steps;
                let chain = run_hit_and_run(
                    &strict_sat,
                    &prior_c0,
                    hitrun_cfg.clone(),
                    warm.theta.clone(),
                    seeds[i] + 1000 * (round as u64 + 1) + 7,
                )
                .expect("hit-and-run");
                joint_accept.0 += chain.accepted;
                joint_accept.1 += chain.proposals;
                let retained = chain
                    .draws
                    .iter()
                    .rev()
                    .find(|d| loss_at(&train, d) <= strict.tau)
                    .cloned()
                    .unwrap_or(chain.theta);
                if loss_at(&train, &retained) <= strict.tau {
                    joint_in += 1;
                }
                next_joint.push(retained);
            }
            joint = next_joint;
            arm_wall
                .entry(("ensemble-joint".into(), round))
                .or_default()
                .push(arm_started.elapsed().as_secs_f64());

            // --- point-prefix and batch-only: Adam with/without earlier blocks.
            let arm_started = Instant::now();
            let (t, _) = adam_fit(&train, tensor(&point), ADAM_STEPS, 2e-3);
            point = flat(&t);
            arm_wall
                .entry(("point-prefix".into(), round))
                .or_default()
                .push(arm_started.elapsed().as_secs_f64());
            let arm_started = Instant::now();
            let (t, _) = adam_fit(&block_train, tensor(&batch_point), ADAM_STEPS, 2e-3);
            batch_point = flat(&t);
            arm_wall
                .entry(("batch-only".into(), round))
                .or_default()
                .push(arm_started.elapsed().as_secs_f64());

            for (arm, steps) in [
                ("ensemble-carried", carried_steps),
                ("ensemble-lowrank", lowrank_steps),
                ("ensemble-joint", joint_steps),
            ] {
                warm_steps
                    .entry((arm.into(), round))
                    .or_default()
                    .push(steps as f64);
            }

            let arms: [(&str, Vec<Vec<f32>>); 5] = [
                ("ensemble-carried", carried.clone()),
                ("ensemble-lowrank", lowrank_members.clone()),
                ("ensemble-joint", joint.clone()),
                ("point-prefix", vec![point.clone()]),
                ("batch-only", vec![batch_point.clone()]),
            ];
            let mut per_arm: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
            for (name, members) in &arms {
                let losses: Vec<f64> = members.iter().map(|w| loss_at(&train, w)).collect();
                agg.in_region
                    .entry(((*name).into(), round))
                    .or_default()
                    .push(in_region_fraction(&losses, strict.tau).expect("in-region"));
                let mut row = Vec::new();
                for slice in &slices[..=round] {
                    let (rmse, nll) = ensemble_metrics(&shapes, members, slice);
                    agg.rmse
                        .entry(((*name).into(), round, slice.round))
                        .or_default()
                        .push(rmse);
                    agg.nll
                        .entry(((*name).into(), round, slice.round))
                        .or_default()
                        .push(nll);
                    row.push((rmse, nll));
                }
                per_arm.insert(*name, row);
            }
            for (name, row) in &per_arm {
                let (current, current_nll) = row[round];
                let retained: Vec<f64> = row[..round].iter().map(|(r, _)| *r).collect();
                let retention_mean = if retained.is_empty() {
                    f64::NAN
                } else {
                    retained.iter().sum::<f64>() / retained.len() as f64
                };
                println!(
                    "r15_5=round seed={family} round={round} arm={name} current_rmse={current:.6} current_nll={current_nll:.6} retention_rmse_mean={retention_mean:.6} in_region={:.3} warm_steps={} warm_cap={WARM_STEPS} slices={}",
                    agg.in_region
                        .get(&((*name).into(), round))
                        .and_then(|v| v.last())
                        .copied()
                        .unwrap_or(f64::NAN),
                    warm_steps
                        .get(&((*name).into(), round))
                        .and_then(|v| v.last())
                        .copied()
                        .unwrap_or(f64::NAN),
                    row.len()
                );
            }

            let pairs = [
                ("ensemble-carried", "ensemble-joint"),
                ("ensemble-carried", "point-prefix"),
                ("ensemble-lowrank", "ensemble-carried"),
                ("ensemble-lowrank", "ensemble-joint"),
                ("batch-only", "ensemble-carried"),
            ];
            for (a, b) in pairs {
                for slice in &slices[..=round] {
                    let idx = slice.round;
                    agg.paired
                        .entry((format!("{a}_vs_{b}"), format!("round{round}_slice{idx}")))
                        .or_default()
                        .push(per_arm[a][idx].0 - per_arm[b][idx].0);
                    agg.paired_nll
                        .entry((format!("{a}_vs_{b}"), format!("round{round}_slice{idx}")))
                        .or_default()
                        .push(per_arm[a][idx].1 - per_arm[b][idx].1);
                }
            }

            println!(
                "r15_5=movement seed={family} round={round} carried_accept={}/{} carried_in_region={}/{} joint_accept={}/{} joint_in_region={}/{} lowrank_accept={}/{} lowrank_in_region={}/{} identity={strict_identity}",
                carried_accept.0,
                carried_accept.1,
                carried_in,
                MEMBERS,
                joint_accept.0,
                joint_accept.1,
                joint_in,
                MEMBERS,
                lowrank_accept.0,
                lowrank_accept.1,
                lowrank_in,
                MEMBERS,
            );
        }
        family_wall.push(started.elapsed().as_secs_f64());
        println!(
            "r15_5=family_wall family={family_index} seed={family} seconds={:.2}",
            started.elapsed().as_secs_f64()
        );
    }

    // --- Aggregates.
    let mut keys: Vec<(String, usize, usize)> = agg.rmse.keys().cloned().collect();
    keys.sort();
    for (arm, round, slice) in keys {
        let values = &agg.rmse[&(arm.clone(), round, slice)];
        let nlls = &agg.nll[&(arm.clone(), round, slice)];
        let (mean, se) = mean_se(values);
        let (nll_mean, nll_se) = mean_se(nlls);
        let kind = if slice == round {
            "current"
        } else {
            "retained"
        };
        println!(
            "r15_5=aggregate arm={arm} round={round} test_slice={slice} kind={kind} rmse_mean={mean:.6} rmse_se={se:.6} nll_mean={nll_mean:.6} nll_se={nll_se:.6} seeds={}",
            values.len()
        );
    }
    for (arm, round) in agg.in_region.clone().into_keys() {
        let values = &agg.in_region[&(arm.clone(), round)];
        let (mean, _) = mean_se(values);
        println!("r15_5=aggregate arm={arm} round={round} in_region_mean={mean:.3}");
    }
    // Forgetting across the shift: `RMSE_last(T_j) − RMSE_j(T_j)`.
    for arm in ARM_NAMES {
        let mut per_slice: Vec<f64> = Vec::new();
        for j in 0..ROUNDS - 1 {
            let own = &agg.rmse[&(arm.to_string(), j, j)];
            let later = &agg.rmse[&(arm.to_string(), ROUNDS - 1, j)];
            let deltas: Vec<f64> = later.iter().zip(own).map(|(l, o)| l - o).collect();
            let (mean, se) = mean_se(&deltas);
            per_slice.extend(deltas);
            println!("r15_5=forgetting arm={arm} slice={j} delta_mean={mean:+.6} se={se:.6}");
        }
        let (mean, se) = mean_se(&per_slice);
        println!("r15_5=forgetting arm={arm} slice=mean delta_mean={mean:+.6} se={se:.6}");
    }
    let mut paired_keys: Vec<(String, String)> = agg.paired.keys().cloned().collect();
    paired_keys.sort();
    for (contrast, at) in &paired_keys {
        let values = &agg.paired[&(contrast.clone(), at.clone())];
        let (mean, se) = mean_se(values);
        let nlls = &agg.paired_nll[&(contrast.clone(), at.clone())];
        let (nll_mean, nll_se) = mean_se(nlls);
        println!(
            "r15_5=paired {contrast} at={at} delta_mean={mean:+.6} se_across_seeds={se:.6} nll_delta_mean={nll_mean:+.6} nll_se={nll_se:.6}"
        );
    }
    // Pooled view over every (round, slice) cell.  The cells are reported as a
    // description, not a sample: several cells share a seed family.
    for contrast in [
        "ensemble-carried_vs_ensemble-joint",
        "ensemble-carried_vs_point-prefix",
        "ensemble-lowrank_vs_ensemble-carried",
        "ensemble-lowrank_vs_ensemble-joint",
        "batch-only_vs_ensemble-carried",
    ] {
        let pooled: Vec<f64> = agg
            .paired
            .iter()
            .filter(|((c, _), _)| c == contrast)
            .flat_map(|(_, v)| v.clone())
            .collect();
        if !pooled.is_empty() {
            let (mean, se) = mean_se(&pooled);
            println!(
                "r15_5=pooled contrast={contrast} delta_mean={mean:+.6} se_across_cells={se:.6} cells={} note=cells_not_independent",
                pooled.len()
            );
        }
    }
    // Warm-entry budget: how often the cap actually bound.
    let total: usize = warm_stops.values().sum();
    for ((arm, stop), n) in warm_stops.clone() {
        println!(
            "r15_5=warm_entry arm={arm} stop={stop} count={n} fraction={:.4}",
            n as f64 / total.max(1) as f64
        );
    }
    for arm in ["ensemble-carried", "ensemble-lowrank", "ensemble-joint"] {
        let ceiling: usize = warm_stops
            .iter()
            .filter(|((a, s), _)| a == arm && *s == "ceiling")
            .map(|(_, n)| *n)
            .sum();
        let entries: usize = warm_stops
            .iter()
            .filter(|((a, _), _)| a == arm)
            .map(|(_, n)| *n)
            .sum();
        println!(
            "r15_5=warm_budget arm={arm} entries={entries} ceiling={ceiling} ceiling_fraction={:.4} cap_bound={}",
            ceiling as f64 / entries.max(1) as f64,
            entries > ceiling
        );
    }
    for (arm, round) in warm_steps.clone().into_keys() {
        let values = &warm_steps[&(arm.clone(), round)];
        let (mean, se) = mean_se(values);
        println!("r15_5=warm_steps arm={arm} round={round} mean={mean:.1} se={se:.2}");
    }
    if !kl_prior.is_empty() {
        let (mean, se) = mean_se(&kl_prior);
        let (fitted_mean, fitted_se) = mean_se(&kl_fitted);
        println!(
            "r15_5=kl_summary kl_carry_mean={mean:.6} kl_carry_se={se:.6} kl_fitted_mean={fitted_mean:.6} kl_fitted_se={fitted_se:.6} pairs={}",
            kl_prior.len()
        );
    }
    let mut wall_keys: Vec<(String, usize)> = arm_wall.keys().cloned().collect();
    wall_keys.sort();
    for key in wall_keys {
        let values = &arm_wall[&key];
        let (mean, _) = mean_se(values);
        println!(
            "r15_5=wall arm={} round={} seconds_mean={mean:.2}",
            key.0, key.1
        );
    }
    let (wall_mean, _) = mean_se(&family_wall);
    println!("r15_5=family_wall_mean seconds={wall_mean:.2}");
    println!("runtime_ok");
}
