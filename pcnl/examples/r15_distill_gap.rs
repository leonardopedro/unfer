//! R15.1 — closing the P4(a) vector-distillation generalisation and
//! calibration gap on the full 240/120 fixture split, plus the declared
//! class-holdout OOD pair.
//!
//! R14's declared split showed the distillation *mechanism* works on the
//! transfer set (`0.005657` teacher–student fidelity on 240 rows) while the
//! student still carried `0.387652` test RMSE and `0.178` 90 % coverage: a
//! 57,378-parameter student fitted to convergence on 240 inputs memorises the
//! transfer set.  This campaign holds the teacher and the compute fixed and
//! varies only the **transfer pool**, the **student objective** and the
//! **student regularisation**:
//!
//! * teacher — the R14 `satisficing-hitrun` ensemble (`M = 3` members, the
//!   frozen τ/κ/α/δ/hinge/prior/warm-entry/hit-and-run budget), one ensemble
//!   per seed family;
//! * `label-control` — equal-budget Adam on the true labels;
//! * `mean-distill` — R14's distillation: Adam on the teacher mean over the 240
//!   train rows;
//! * `mixup-mean` — Adam on a convex-mixup + Gaussian-jitter pool around the
//!   train rows (two passes, jitter `0.01`), still mean-only;
//! * `labeled-unlabeled` — mean student on the explicit labelled/unlabelled
//!   partition of the 240 train rows (60 % labelled, 100 % teacher rows);
//! * `gauss-kl` — joint mean + log-variance head (`output = 2q`,
//!   `[mean, log_var]`, variance floor) minimising the exact heteroscedastic
//!   Gaussian KL against `v_t = spread² + σ_obs²`, on the mixup pool;
//! * `gauss-kl-knee-swa` — the same objective stopped at a dev-split knee and
//!   averaged over the last SWA snapshots;
//! * `gauss-kl-w8` — the same objective on the compressed
//!   `width-8, 2 layers, ff-16` student (`serving_bench.log`'s shape,
//!   25,626 parameters with the doubled readout);
//! * `importance-knee` (S10) — the self-normalised importance-weighted
//!   teacher mixture `w_m ∝ exp(−Φ(θ_m))`, evaluated (not trained).
//!
//! Two campaigns, selected by the first argument:
//!
//! * **ID** (no argument) — fit every train row, score every test row.
//!   Prefix `r15_1=`, log `logs/pcnl_r15_gates/distill_gap.log`.
//! * **OOD** (`ood`) — the declared held-out-class pair: class 3 is removed
//!   from the fit set entirely, so the fit pool is the `180` classes-0..2 train
//!   rows, the ID eval split is the `90` classes-0..2 test rows, and the OOD
//!   split is all `90` class-3 rows (60 train + 30 test) that no arm ever saw.
//!   Prefix `r15_1_ood=`, log `logs/pcnl_r15_gates/distill_gap_ood.log`.
//!   Both splits are scored for every arm, and each arm also carries its
//!   fit-row `transfer_rmse` plus a `fidelity_ood` (student mean against the
//!   ensemble mean on the held-out class), so a student that fits the teacher
//!   on-support but not off-support is visible.
//!
//! The test split is never an input to a pool builder, and every printed
//! target is recomputed from the frozen fixture.  The dev split for the knee
//! rule is the last 20 % of the mixup pool, which is itself built from fit
//! rows only.  The class-holdout campaign refits the teacher on the 180-row fit
//! pool — the OOD teacher is not the ID teacher evaluated off-distribution.
//!
//! Scope: the `Variant::Cosine`/`Standard` student comparison is R15.2/R15.3
//! work and is not run here; nothing in the output claims it.
//!
//! A third campaign, **`coherent`**, holds the same teacher and splits and adds
//! the two `R15.7`/`R15.1`-follow-up arms without printing in either campaign
//! above (their committed logs are untouched): the shared-state `ξ` covariance
//! head (`distill::SharedStateHead`) scored by the exact dense Gaussian KL
//! against the marginal `SpreadHead` and against the `x`-conditioned Gaussian-KL
//! student, and four disagreement-guided correction rounds reported as paired
//! round-`0` vs round-`k` deltas.  Prefixes `r15_7=` / `r15_1c=`, log
//! `logs/pcnl_r15_gates/coherent_draws.log`, results in `docs/PCNL_STATUS.md`
//! §R15.7.  It is a recorded campaign, not a CI gate row.  The same campaign
//! prints the two `R15.7` follow-ups as extra blocks: `r15_7=shape_xfit` (the
//! shape estimated where it is used, §R15.7b) and `r15_7=joint` (the joint
//! scale + shape head, `distill::JointScaleShapeHead`, §R15.7c), both scored
//! against the member covariance on the same split.
//!
//! A fourth campaign, **`vote`**, tests the `R15.8` combination rule: Wilks-weighted
//! claim-and-vote over the member outputs, two rounds, declared radius/`k`/round
//! grid, scored against the uniform mixture on the same teacher rows.  Prefix
//! `r15_8=`, log `logs/pcnl_r15_gates/vote_m3.log` (`vote 5` for `M = 5`), results
//! in `docs/PCNL_STATUS.md` §R15.8.  Both extra campaigns take an optional member
//! count as the second argument; `vote ood [M]` repeats the rule on the declared
//! class-holdout pair, scoring the `id` and `ood` splits against the uniform
//! mixture (§R15.8a, prefix `r15_8_ood`).
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_distill_gap
//! cargo run --offline --release -p pcnl --example r15_distill_gap -- ood
//! cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent [M]
//! cargo run --offline --release -p pcnl --example r15_distill_gap -- vote [M]
//! cargo run --offline --release -p pcnl --example r15_distill_gap -- vote ood [M]
//! ```

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use pcnl::distill::{
    JointScaleShapeHead, PerRowScaleHead, SharedStateHead, SpreadHead, TransferPool, claim_vote,
    claim_vote_with_between_variance, gauss_kl_per_transfer, gaussian_kl_dense, gaussian_kl_rows,
    kish_ess, labeled_unlabeled_pool, member_covariance, mixup_jitter_pool,
    seed_importance_weights, wilks_weights,
};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, member_record, warm_entry};
use pcnl::ensemble_diag::{gaussian_nll, normal_coverage, rmse as rmse_of};
use pcnl::manifest::{DistillManifest, StudentMode, TransferPool as ManifestPool};
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, SyntheticTeacher, VectorRegression, VectorShapes, adam_fit,
    forward_batch, init_flat_prior, predict_batch, run_hit_and_run,
};

/// One embedding-table row on the ladder: the embedding, its target vector,
/// the label, and whether it belongs to the training side.
type LadderRow = (Vec<f32>, Vec<f64>, u32, bool);

// ---------------------------------------------------------------------------
// Frozen protocol (declared before scoring; identical to the R14 declared
// values so the teacher is comparable with `supervised_declared.log`).
// ---------------------------------------------------------------------------

const NOISE: f64 = 0.05;
const PRIOR_SIGMA: f64 = 0.05;
const LAMBDA: f64 = 1.0;
const ADAM_STEPS: usize = 400;
const ADAM_LR: f64 = 2e-3;
const SEED_FAMILIES: [u64; 3] = [101, 202, 303];
const MEMBERS: usize = 3;
const MIXUP_COPIES: usize = 2;
const JITTER_SIGMA: f64 = 0.01;
const MIXUP_SEED: u64 = 424_242;
const LABELED_FRACTION: f64 = 0.6;
const IMPORTANCE_TEMPERATURE: f64 = 0.05;
/// The class held out of the OOD campaign's fit set (declared, not tuned).
const HELD_OUT_CLASS: u32 = 3;
/// `log(v)` floor for the Gaussian head: `v ≥ e^{−8} ≈ 3.4e-4`.
const LOG_VAR_FLOOR: f32 = -8.0;
const LOG_VAR_CEIL: f32 = 12.0;

#[derive(Clone, Copy)]
struct PerRow<'a> {
    inner: &'a VectorRegression,
    n: f64,
}

impl EnergyTarget for PerRow<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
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

/// Frozen embeddings plus targets for one split.
struct EvalSplit {
    x: Vec<f32>,
    y: Vec<f64>,
    rows: usize,
}

impl EvalSplit {
    fn new(dim: usize, rows: &[(Vec<f32>, Vec<f64>)]) -> Self {
        let mut x = Vec::with_capacity(rows.len() * dim);
        let mut y = Vec::with_capacity(rows.len() * 2);
        for (e, t) in rows {
            x.extend_from_slice(e);
            y.extend_from_slice(t);
        }
        Self {
            x,
            y,
            rows: rows.len(),
        }
    }
}

fn member_prediction(shapes: &VectorShapes, w: &[f32], split: &EvalSplit) -> Vec<f64> {
    predict_batch(w, shapes, &split.x, split.rows)
        .expect("member prediction")
        .into_iter()
        .map(f64::from)
        .collect()
}

/// Ensemble mean and per-coordinate mixture variance on one split: the law of
/// total variance, so a member disagreement is not averaged away.
fn teacher_stats(
    members: &[Vec<f32>],
    shapes: &VectorShapes,
    split: &EvalSplit,
) -> (Vec<f64>, Vec<f64>) {
    let preds: Vec<Vec<f64>> = members
        .iter()
        .map(|w| member_prediction(shapes, w, split))
        .collect();
    weighted_stats(&preds, &vec![1.0 / preds.len() as f64; preds.len()])
}

fn weighted_stats(preds: &[Vec<f64>], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let q = preds[0].len();
    let mut mean = vec![0.0; q];
    let mut second = vec![0.0; q];
    for (p, w) in preds.iter().zip(weights) {
        for c in 0..q {
            mean[c] += w * p[c];
            second[c] += w * p[c] * p[c];
        }
    }
    let var = (0..q)
        .map(|c| (second[c] - mean[c] * mean[c]).max(1e-12))
        .collect();
    (mean, var)
}

/// Teacher predictive variance `v_t = spread² + σ_obs²`.
fn predictive_variance(teacher_var: &[f64]) -> Vec<f64> {
    teacher_var.iter().map(|v| v + NOISE * NOISE).collect()
}

struct Metrics {
    rmse: f64,
    cov: [f64; 4],
    nll: f64,
    z2: f64,
}

fn score(mean: &[f64], var: &[f64], split: &EvalSplit) -> Metrics {
    let sigma: Vec<f64> = var.iter().map(|v| (v + NOISE * NOISE).sqrt()).collect();
    let nll = gaussian_nll(&split.y, mean, var).expect("gaussian NLL");
    let z2 = {
        let mut sum = 0.0;
        let mut n = 0usize;
        for (c, z) in split.y.iter().enumerate() {
            let d = (z - mean[c]) / sigma[c].max(1e-12);
            sum += d * d;
            n += 1;
        }
        sum / n as f64
    };
    let mut cov = [0.0; 4];
    for (i, level) in [0.5, 0.8, 0.9, 0.95].iter().enumerate() {
        cov[i] = normal_coverage(mean, &sigma, &split.y, *level).expect("coverage");
    }
    Metrics {
        rmse: rmse_of(mean, &split.y).expect("rmse"),
        cov,
        nll,
        z2,
    }
}

/// RMSE of the student's mean against the teacher ensemble on the *transfer*
/// split; the test split is scored separately and never enters this number.
fn transfer_rmse(
    shapes: &VectorShapes,
    theta: &[f32],
    train: &EvalSplit,
    teacher_mean: &[f64],
) -> f64 {
    let preds = member_prediction(shapes, theta, train);
    rmse_of(&preds, teacher_mean).expect("transfer rmse")
}

/// The same transfer RMSE for a joint mean+log-variance head, which predicts
/// `2q` values per row and only its first half is the mean.
fn transfer_rmse_gauss(
    shapes: &VectorShapes,
    theta: &[f32],
    train: &EvalSplit,
    teacher_mean: &[f64],
) -> f64 {
    let q = shapes.output / 2;
    let raw = predict_batch(theta, shapes, &train.x, train.rows).expect("gauss transfer");
    let mut mean = Vec::with_capacity(train.rows * q);
    for r in 0..train.rows {
        for c in 0..q {
            mean.push(f64::from(raw[r * 2 * q + c]));
        }
    }
    rmse_of(&mean, teacher_mean).expect("gauss transfer rmse")
}

// ---------------------------------------------------------------------------
// Training: squared-error students through the library objective, and the
// Gaussian-KL head through its own differentiable loss.
// ---------------------------------------------------------------------------

fn fit_squared(
    shapes: VectorShapes,
    x: &[f32],
    y: &[f32],
    theta0: Tensor,
    steps: usize,
) -> Vec<f32> {
    let target = VectorRegression::new(shapes, x.to_vec(), y.to_vec(), NOISE, LAMBDA)
        .expect("squared target");
    let (t, _) = adam_fit(&target, theta0, steps, ADAM_LR);
    flat(&t)
}

/// Differentiable heteroscedastic objective: the row mean of
/// `½[(v_t + (m_s − m_t)²)/v_s + ln v_s − ln v_t − 1]`.
fn gauss_kl_loss(
    theta: &Tensor,
    shapes: &VectorShapes,
    x: &Tensor,
    teacher_mean: &Tensor,
    teacher_var: &Tensor,
) -> candle_core::Result<Tensor> {
    let q = shapes.output / 2;
    let preds = forward_batch(theta, shapes, x)?;
    let mean_s = preds.narrow(1, 0, q)?;
    let log_var_s = preds.narrow(1, q, q)?.clamp(LOG_VAR_FLOOR, LOG_VAR_CEIL)?;
    let var_s = log_var_s.exp()?.affine(1.0, 1e-6)?;
    let diff = mean_s.broadcast_sub(teacher_mean)?.sqr()?;
    let numerator = teacher_var.broadcast_add(&diff)?;
    let ratio = numerator.broadcast_div(&var_s)?;
    let log_ratio = var_s.log()?.broadcast_sub(&teacher_var.log()?)?;
    let term = ratio
        .broadcast_add(&log_ratio)?
        .affine(0.5, 0.0)?
        .affine(1.0, -0.5)?;
    let total = term.sum_all()?;
    total.affine(1.0 / (x.dim(0)? as f64 * q as f64), 0.0)
}

fn gauss_kl_value(
    theta: &[f32],
    shapes: &VectorShapes,
    pool: &TransferPool,
    x: &[f32],
    offset: usize,
) -> f64 {
    let rows = x.len() / shapes.input;
    let preds = predict_batch(theta, shapes, x, rows).expect("gauss prediction");
    let q = shapes.output / 2;
    let mut total = 0.0;
    for r in 0..rows {
        let mut sm = Vec::with_capacity(q);
        let mut sv = Vec::with_capacity(q);
        for c in 0..q {
            sm.push(f64::from(preds[r * 2 * q + c]));
            let lv = f64::from(preds[r * 2 * q + q + c]).clamp(-8.0, 12.0);
            sv.push(lv.exp() + 1e-6);
        }
        let at = (offset + r) * q;
        let tm: Vec<f64> = (0..q)
            .map(|c| f64::from(pool.teacher_mean[at + c]))
            .collect();
        let tv: Vec<f64> = (0..q)
            .map(|c| f64::from(pool.teacher_var[at + c]) + NOISE * NOISE)
            .collect();
        total += gaussian_kl_rows(&tm, &tv, &sm, &sv, q).unwrap_or(f64::INFINITY);
    }
    total / (rows * q) as f64
}

struct GaussFit {
    theta: Vec<f32>,
    trace: Vec<f64>,
    steps_used: usize,
    dev_knee: bool,
}

/// Adam on the Gaussian-KL loss with an optional dev-knee stop and SWA average
/// of the last snapshots.
fn fit_gauss_kl(
    shapes: VectorShapes,
    pool: &TransferPool,
    theta0: Tensor,
    steps: usize,
    dev_start: usize,
    knee: bool,
    tag: &'static str,
) -> GaussFit {
    let dev = shapes.input;
    let train_rows = dev_start;
    let x = Tensor::from_vec(
        pool.x[..train_rows * dev].to_vec(),
        (train_rows, dev),
        pcnl::device::stage_device(),
    )
    .expect("train x");
    let q = shapes.output / 2;
    let tm = Tensor::from_vec(
        pool.teacher_mean[..train_rows * q].to_vec(),
        (train_rows, q),
        pcnl::device::stage_device(),
    )
    .expect("teacher mean");
    let tv = Tensor::from_vec(
        pool.teacher_var[..train_rows * q].to_vec(),
        (train_rows, q),
        pcnl::device::stage_device(),
    )
    .expect("teacher var");
    let tv = tv.affine(1.0, NOISE * NOISE).expect("noise");

    let mut theta = theta0;
    let mut m = Tensor::zeros(theta.dims(), DType::F32, theta.device()).expect("cpu");
    let mut v = Tensor::zeros(theta.dims(), DType::F32, theta.device()).expect("cpu");
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut trace = Vec::with_capacity(steps);
    let mut recent: Vec<Vec<f32>> = Vec::new();
    let mut best = f64::INFINITY;
    let mut best_step = 0usize;
    let patience = 40usize;
    let mut steps_used = 0usize;
    let dev_x = pool.x[dev_start * dev..].to_vec();
    let mut dev_losses: Vec<f64> = Vec::new();
    for t in 1..=steps {
        let var = match Var::from_tensor(&theta) {
            Ok(v) => v,
            Err(_) => break,
        };
        let Ok(loss) = gauss_kl_loss(var.as_tensor(), &shapes, &x, &tm, &tv) else {
            break;
        };
        let value = loss.to_scalar::<f32>().expect("scalar") as f64;
        if !value.is_finite() {
            break;
        }
        trace.push(value);
        steps_used = t;
        let Ok(grads) = loss.backward() else { break };
        let Some(grad) = grads.get(var.as_tensor()).cloned() else {
            break;
        };
        m = (m.affine(b1, 0.0).expect("m") + grad.affine(1.0 - b1, 0.0).expect("g")).expect("m'");
        let g2 = grad.sqr().expect("g²");
        v = (v.affine(b2, 0.0).expect("v") + g2.affine(1.0 - b2, 0.0).expect("g²")).expect("v'");
        let mh = m
            .affine(1.0 / (1.0 - b1.powi(t as i32)), 0.0)
            .expect("mhat");
        let vh = v
            .affine(1.0 / (1.0 - b2.powi(t as i32)), 0.0)
            .expect("vhat");
        let denom = (vh.sqrt().expect("sqrt") + eps).expect("sqrt+eps");
        let step = (mh / denom)
            .expect("ratio")
            .affine(ADAM_LR, 0.0)
            .expect("lr");
        theta = (&theta - &step).expect("theta'");
        if knee && t % 10 == 0 {
            let flat_theta = flat(&theta);
            let dev_loss = gauss_kl_value(&flat_theta, &shapes, pool, &dev_x, dev_start);
            dev_losses.push(dev_loss);
            if dev_loss < best - 1e-5 {
                best = dev_loss;
                best_step = t;
            }
            if t >= best_step + patience {
                break;
            }
            recent.push(flat_theta);
            if recent.len() > 5 {
                recent.remove(0);
            }
        }
    }
    let mut theta = flat(&theta);
    if knee && recent.len() >= 2 {
        let k = recent.len() as f32;
        let mut avg = vec![0.0f32; theta.len()];
        for s in &recent {
            for (a, b) in avg.iter_mut().zip(s) {
                *a += *b;
            }
        }
        for a in &mut avg {
            *a /= k;
        }
        theta = avg;
    }
    let dev_knee = knee && steps_used < steps;
    if let Some(last) = dev_losses.last() {
        println!("{tag}=dev_knee_final dev_loss={last:.6} best={best:.6} best_step={best_step}");
    }
    GaussFit {
        theta,
        trace,
        steps_used,
        dev_knee,
    }
}

/// Wall-clock milliseconds for a batch prediction, median of `runs`.
fn latency_ms(shapes: &VectorShapes, theta: &[f32], x: &[f32], rows: usize, runs: usize) -> f64 {
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = std::time::Instant::now();
        let _ = predict_batch(theta, shapes, x, rows).expect("latency prediction");
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times[times.len() / 2]
}

// ---------------------------------------------------------------------------
// One teacher and one arm set, shared by both campaigns.
// ---------------------------------------------------------------------------

struct Teacher {
    weights: Vec<Vec<f32>>,
    losses: Vec<f64>,
}

/// The satisficing / warm-entry / hit-run settings one teacher is fitted with.
struct TeacherConfigs {
    config: SatisficingConfig,
    strict: SatisficingConfig,
    warm: WarmEntryConfig,
    hitrun: HitRunConfig,
}

/// The R14 satisficing-hit-run ensemble, fitted on `fit` only.
fn fit_teacher(
    fit: &EvalSplit,
    full: VectorShapes,
    family: u64,
    cfgs: TeacherConfigs,
    prior_c: &[f64],
    members: usize,
) -> Teacher {
    let TeacherConfigs {
        config,
        strict,
        warm,
        hitrun,
    } = cfgs;
    // The first `MEMBERS` seeds are the `M = 3` ensemble's, so a larger ensemble
    // contains it exactly and the extra members are the only new information.
    let seeds: Vec<u64> = (0..members as u64).map(|k| family + 11 * k).collect();
    let starts: Vec<Vec<f32>> = seeds
        .iter()
        .map(|&seed| flat(&init_flat_prior(&full, PRIOR_SIGMA, seed)))
        .collect();
    let fit_target = VectorRegression::new(
        full,
        fit.x.clone(),
        fit.y.iter().map(|v| *v as f32).collect(),
        NOISE,
        LAMBDA,
    )
    .expect("fit target");
    let per_row = PerRow {
        inner: &fit_target,
        n: fit.rows as f64,
    };
    let sat = Satisficing::new(per_row, config, "vector-regression", "mean").expect("config");
    let strict_sat =
        Satisficing::new(per_row, strict, "vector-regression", "mean").expect("strict");

    let mut knee = Vec::new();
    for (i, s) in starts.iter().enumerate() {
        let w = warm_entry(&per_row, s, warm).expect("warm entry");
        let record = member_record(&sat, &w.theta, seeds[i], &w).expect("member");
        knee.push(record.weights);
    }
    let weights: Vec<Vec<f32>> = knee
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let chain = run_hit_and_run(
                &strict_sat,
                prior_c,
                hitrun.clone(),
                k.clone(),
                seeds[i] + 800,
            )
            .expect("hit-and-run chain");
            chain
                .draws
                .iter()
                .rev()
                .find(|d| loss_at(&fit_target, d) <= strict.tau)
                .cloned()
                .unwrap_or(chain.theta)
        })
        .collect();
    let losses = weights.iter().map(|w| loss_at(&fit_target, w)).collect();
    Teacher { weights, losses }
}

/// One trained student: squared-error arms predict only a mean (and borrow the
/// teacher's variance at serving time), `gauss` arms predict mean + log-variance.
struct Fitted {
    name: &'static str,
    theta: Vec<f32>,
    shapes: VectorShapes,
    gauss: Option<GaussFit>,
}

/// The three shapes one arm is fitted in: the full vector space, its Gaussian
/// half, and the compressed Gaussian view.
struct ArmShapes {
    full: VectorShapes,
    full_gauss: VectorShapes,
    compressed_gauss: VectorShapes,
}

/// The fit split and the two offline transfer pools built from it.
struct ArmPools<'a> {
    fit: &'a EvalSplit,
    teacher_mean: &'a [f64],
    mixup: &'a TransferPool,
    mixed: &'a TransferPool,
}

/// Fit the seven trained arms on one transfer pool built from `fit` only.
fn fit_arms(
    shapes: ArmShapes,
    pools: ArmPools<'_>,
    dev_start: usize,
    tag: &'static str,
) -> Vec<Fitted> {
    let ArmShapes {
        full,
        full_gauss,
        compressed_gauss,
    } = shapes;
    let ArmPools {
        fit,
        teacher_mean,
        mixup,
        mixed,
    } = pools;
    let true_y: Vec<f32> = fit.y.iter().map(|v| *v as f32).collect();
    let mixup_mean: Vec<f32> = mixup.teacher_mean.clone();
    let mut out: Vec<Fitted> = Vec::with_capacity(7);
    out.push(Fitted {
        name: "label-control",
        theta: fit_squared(
            full,
            &fit.x,
            &true_y,
            init_flat_prior(&full, PRIOR_SIGMA, 777),
            ADAM_STEPS,
        ),
        shapes: full,
        gauss: None,
    });
    out.push(Fitted {
        name: "mean-distill",
        theta: fit_squared(
            full,
            &fit.x,
            &teacher_mean.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            init_flat_prior(&full, PRIOR_SIGMA, 777),
            ADAM_STEPS,
        ),
        shapes: full,
        gauss: None,
    });
    out.push(Fitted {
        name: "mixup-mean",
        theta: fit_squared(
            full,
            &mixup.x,
            &mixup_mean,
            init_flat_prior(&full, PRIOR_SIGMA, 777),
            ADAM_STEPS,
        ),
        shapes: full,
        gauss: None,
    });
    out.push(Fitted {
        name: "labeled-unlabeled",
        theta: fit_squared(
            full,
            &mixed.x,
            &mixed.teacher_mean,
            init_flat_prior(&full, PRIOR_SIGMA, 777),
            ADAM_STEPS,
        ),
        shapes: full,
        gauss: None,
    });
    for (name, shapes, knee) in [
        ("gauss-kl", full_gauss, false),
        ("gauss-kl-knee-swa", full_gauss, true),
        ("gauss-kl-w8", compressed_gauss, false),
    ] {
        let fit_result = fit_gauss_kl(
            shapes,
            mixup,
            init_flat_prior(&shapes, PRIOR_SIGMA, 777),
            ADAM_STEPS,
            dev_start,
            knee,
            tag,
        );
        out.push(Fitted {
            name,
            theta: fit_result.theta.clone(),
            shapes,
            gauss: Some(fit_result),
        });
    }
    out
}

/// The predictive distribution of one arm on one split.  Squared-error arms
/// carry no variance of their own, so they borrow the ensemble's mixture
/// variance for that split (a label-free serving input); `gauss` arms predict
/// their own.
fn arm_mean_var(arm: &Fitted, split: &EvalSplit, mixture_var: &[f64]) -> (Vec<f64>, Vec<f64>) {
    match &arm.gauss {
        None => (
            member_prediction(&arm.shapes, &arm.theta, split),
            predictive_variance(mixture_var),
        ),
        Some(fit) => {
            let q = arm.shapes.output / 2;
            let preds =
                predict_batch(&fit.theta, &arm.shapes, &split.x, split.rows).expect("gauss preds");
            let mut mean = Vec::with_capacity(split.rows * q);
            let mut var = Vec::with_capacity(split.rows * q);
            for r in 0..split.rows {
                for c in 0..q {
                    mean.push(f64::from(preds[r * 2 * q + c]));
                    let lv = f64::from(preds[r * 2 * q + q + c]).clamp(-8.0, 12.0);
                    var.push(lv.exp() + 1e-6);
                }
            }
            (mean, var)
        }
    }
}

// ---------------------------------------------------------------------------
// R15.7 — the shared-state (`ξ`) covariance head, and the R15.1
// disagreement-guided correction rounds.  Both campaigns are declared here
// rather than in a second example so they reuse this file's teacher, splits and
// Gaussian-KL objective unchanged; nothing below runs in the ID/OOD campaigns
// and their committed logs are untouched.
// ---------------------------------------------------------------------------

/// Declared before the run: four correction rounds, the least-confident half.
const CORRECTION_ROUNDS: usize = 4;
const CORRECTION_TOP_FRACTION: f64 = 0.5;
/// `M = 3` members span a rank-`2` covariance, so the shared factor gets no more.
const SHARED_RANK: usize = 2;
/// Numerical floor on the fitted correlation shape (unit mean eigenvalue).
const SHARED_FLOOR: f64 = 0.01;

/// `rows × members × q` member outputs on one split.
fn member_cube(
    weights: &[Vec<f32>],
    shapes: &VectorShapes,
    split: &EvalSplit,
    q: usize,
) -> Vec<Vec<Vec<f64>>> {
    let preds: Vec<Vec<f64>> = weights
        .iter()
        .map(|w| member_prediction(shapes, w, split))
        .collect();
    (0..split.rows)
        .map(|r| {
            preds
                .iter()
                .map(|p| (0..q).map(|c| p[r * q + c]).collect())
                .collect()
        })
        .collect()
}

/// Per-row member correlation (`q = 2` only), so the *spread* of the sign is
/// measured rather than inferred from its mean.
fn row_correlations(cube: &[Vec<Vec<f64>>]) -> Vec<f64> {
    cube.iter()
        .filter_map(|row| {
            let cov = member_covariance(row).ok()?;
            (cov[0] > 0.0 && cov[3] > 0.0).then(|| cov[1] / (cov[0] * cov[3]).sqrt())
        })
        .collect()
}

/// A Gaussian student's predictive mean and variance on a split.
fn gauss_mean_var(shapes: &VectorShapes, theta: &[f32], split: &EvalSplit) -> (Vec<f64>, Vec<f64>) {
    let q = shapes.output / 2;
    let raw = predict_batch(theta, shapes, &split.x, split.rows).expect("gauss prediction");
    let mut mean = Vec::with_capacity(split.rows * q);
    let mut var = Vec::with_capacity(split.rows * q);
    for r in 0..split.rows {
        for c in 0..q {
            mean.push(f64::from(raw[r * 2 * q + c]));
            let lv =
                f64::from(raw[r * 2 * q + q + c]).clamp(LOG_VAR_FLOOR as f64, LOG_VAR_CEIL as f64);
            var.push(lv.exp() + 1e-6);
        }
    }
    (mean, var)
}

/// `a` followed by `b`, for pools that share a geometry (used to append one
/// round's augmentation to the base mixup pool).
fn concat_pools(a: &TransferPool, b: &TransferPool) -> TransferPool {
    let mut x = a.x.clone();
    x.extend_from_slice(&b.x);
    let mut tm = a.teacher_mean.clone();
    tm.extend_from_slice(&b.teacher_mean);
    let mut tv = a.teacher_var.clone();
    tv.extend_from_slice(&b.teacher_var);
    let mut labeled = a.labeled.clone();
    labeled.extend_from_slice(&b.labeled);
    TransferPool {
        input: a.input,
        output: a.output,
        rows: a.rows + b.rows,
        x,
        teacher_mean: tm,
        teacher_var: tv,
        labeled,
        source: format!("{}+{}", a.source, b.source),
    }
}

fn run_coherent(
    fit: EvalSplit,
    eval: EvalSplit,
    eval_name: &str,
    input: usize,
    q: usize,
    members: usize,
    n_rounds: usize,
) {
    let full = VectorShapes::new(input, q).expect("full shapes");
    let full_gauss = VectorShapes::new(input, 2 * q).expect("full gaussian shapes");
    let config = SatisficingConfig {
        tau: 0.75,
        kappa: 20.0,
        alpha: 0.05,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let strict = SatisficingConfig {
        kappa: 2_000_000.0,
        ..config
    };
    let warm = WarmEntryConfig {
        max_steps: 300,
        lr: 0.02,
        tau: 0.75,
        knee: KneeRule::default(),
    };
    let hitrun = HitRunConfig {
        moves: 200,
        burn: 40,
        thin: 8,
        draws: 20,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };
    let prior_c: Vec<f64> = full
        .prior_scales()
        .iter()
        .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
        .collect();

    let sname = if eval_name.is_empty() {
        String::new()
    } else {
        format!("split={eval_name} ")
    };
    println!(
        "r15_7=protocol {sname}fixture=ultrabert_20ng4 fit_rows={} test_rows={} members={members} seeds={} shared_rank={SHARED_RANK} shared_floor={SHARED_FLOOR} correction_rounds={n_rounds} top_fraction={CORRECTION_TOP_FRACTION} adam_steps={ADAM_STEPS} jitter_sigma={JITTER_SIGMA}",
        fit.rows,
        eval.rows,
        SEED_FAMILIES.len()
    );

    // family → per-metric series, aggregated at the end.
    let mut coh: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    // (round, metric) → per-family values.
    let mut rounds: BTreeMap<(usize, &'static str), Vec<f64>> = BTreeMap::new();

    for &family in &SEED_FAMILIES {
        let teacher = fit_teacher(
            &fit,
            full,
            family,
            TeacherConfigs {
                config,
                strict,
                warm,
                hitrun: hitrun.clone(),
            },
            &prior_c,
            members,
        );
        let fit_cube = member_cube(&teacher.weights, &full, &fit, q);
        let eval_cube = member_cube(&teacher.weights, &full, &eval, q);
        let (fit_mean, fit_var) = teacher_stats(&teacher.weights, &full, &fit);
        let (_, _eval_var) = teacher_stats(&teacher.weights, &full, &eval);

        // The marginal head: q independent variances, affine in the row's mean.
        let mean_rows: Vec<Vec<f64>> = (0..fit.rows)
            .map(|r| (0..q).map(|c| fit_mean[r * q + c]).collect())
            .collect();
        let spread_rows: Vec<Vec<f64>> = (0..fit.rows)
            .map(|r| (0..q).map(|c| fit_var[r * q + c].sqrt()).collect())
            .collect();
        let marginal = SpreadHead::fit(&mean_rows, &spread_rows, 400, 0.05).expect("spread head");
        // The shared head: one correlation shape for every row.
        let shared = SharedStateHead::fit_from_members(&fit_cube, SHARED_RANK, SHARED_FLOOR)
            .expect("shared state");
        let shape = shared.shape();
        // q = 2 for this fixture, so the correlation is the off-diagonal entry.
        let shape_corr = shape[1] / (shape[0] * shape[q + 1]).sqrt();
        let fit_corrs = row_correlations(&fit_cube);
        let (fit_corr_mean, fit_corr_sd) = mean_se(&fit_corrs);
        println!(
            "r15_7=head {sname}fit family={family} rank={} shape_diag0={:.6} shape_diag1={:.6} shape_corr={shape_corr:.6} corr_fit_mean={fit_corr_mean:.6} corr_fit_sd={:.6}",
            shared.rank(),
            shape[0],
            shape[q + 1],
            fit_corr_sd * (fit_corrs.len() as f64).sqrt()
        );

        // Score every test row's *joint* target covariance against the two models.
        let mut kl_marginal = 0.0;
        let mut kl_shared = 0.0;
        let mut kl_const = 0.0;
        let mut scale_mean = 0.0;
        let test_corrs = row_correlations(&eval_cube);
        let (corr_mean_measured, corr_se) = mean_se(&test_corrs);
        let corr_sd = corr_se * (test_corrs.len() as f64).sqrt();
        let zero = vec![0.0f64; q];
        for row in eval_cube.iter().take(eval.rows) {
            let target = member_covariance(row).expect("member covariance");
            let row_mean: Vec<f64> = (0..q)
                .map(|c| row.iter().map(|m| m[c]).sum::<f64>() / members as f64)
                .collect();
            let scales: Vec<f64> = marginal
                .variance(&row_mean)
                .expect("marginal variance")
                .into_iter()
                .map(|v| v.sqrt())
                .collect();
            let mut diag = vec![0.0; q * q];
            for c in 0..q {
                diag[c * q + c] = scales[c] * scales[c];
            }
            kl_marginal += gaussian_kl_dense(&zero, &target, &zero, &diag).expect("marginal kl");
            kl_shared += shared
                .kl_to_covariance(&scales, &target)
                .expect("shared kl");
            let constant = (0..q)
                .map(|c| (target[c * q + c]).sqrt())
                .collect::<Vec<f64>>();
            kl_const += shared
                .kl_to_covariance(&constant, &target)
                .expect("const kl");
            scale_mean += (0..q).map(|c| scales[c]).sum::<f64>() / q as f64;
        }
        let n = eval.rows as f64;
        println!(
            "r15_7=coherence {sname}family={family} kl_marginal={:.6} kl_shared={:.6} kl_oracle_scale={:.6} corr_mean={corr_mean_measured:.6} corr_sd={corr_sd:.6} corr_rows={} scale_mean={:.6}",
            kl_marginal / n,
            kl_shared / n,
            kl_const / n,
            test_corrs.len(),
            scale_mean / n
        );
        coh.entry("corr_sd").or_default().push(corr_sd);
        coh.entry("corr_mean").or_default().push(corr_mean_measured);
        coh.entry("corr_fit_sd")
            .or_default()
            .push(fit_corr_sd * (fit_corrs.len() as f64).sqrt());
        coh.entry("kl_marginal").or_default().push(kl_marginal / n);
        coh.entry("kl_shared").or_default().push(kl_shared / n);
        coh.entry("kl_shared_rmscale")
            .or_default()
            .push(kl_const / n);

        // ---- Correction rounds -------------------------------------------
        let teacher_at = |x: &[f32]| -> Option<(Vec<f64>, Vec<f64>)> {
            let preds: Vec<Vec<f64>> = teacher
                .weights
                .iter()
                .map(|w| {
                    predict_batch(w, &full, x, 1)
                        .ok()
                        .map(|p| p.into_iter().map(f64::from).collect())
                })
                .collect::<Option<Vec<_>>>()?;
            let (mean, var) = weighted_stats(&preds, &vec![1.0 / preds.len() as f64; preds.len()]);
            Some((mean, predictive_variance(&var)))
        };
        let base = mixup_jitter_pool(
            &fit.x,
            input,
            q,
            MIXUP_COPIES,
            JITTER_SIGMA,
            MIXUP_SEED,
            teacher_at,
        )
        .expect("mixup pool");
        let dev_start = (base.rows as f64 * 0.8) as usize;
        let fit_v_t = predictive_variance(&fit_var);
        let fit_teacher_mean = fit_mean.clone();

        let mut round_metrics: Vec<Metrics> = Vec::new();
        let mut round_thetas: Vec<Vec<f32>> = Vec::new();
        let mut selected_sets: Vec<Vec<usize>> = Vec::new();
        for round in 0..=n_rounds {
            let pool = if round == 0 {
                base.clone()
            } else {
                let keep = CORRECTION_TOP_FRACTION;
                let n_select = ((fit.rows as f64 * keep).round() as usize).max(1);
                let mut idx: Vec<usize> = selected_sets[round - 1].clone();
                idx.truncate(n_select);
                let rows: Vec<(Vec<f32>, Vec<f64>)> = idx
                    .iter()
                    .map(|&r| {
                        (
                            fit.x[r * input..(r + 1) * input].to_vec(),
                            fit.y[r * q..(r + 1) * q].to_vec(),
                        )
                    })
                    .collect();
                let selected = EvalSplit::new(input, &rows);
                let extra = mixup_jitter_pool(
                    &selected.x,
                    input,
                    q,
                    MIXUP_COPIES,
                    JITTER_SIGMA,
                    MIXUP_SEED + 7919 * round as u64,
                    teacher_at,
                )
                .expect("correction pool");
                concat_pools(&base, &extra)
            };
            let theta0 = init_flat_prior(&full_gauss, PRIOR_SIGMA, family + 17 * round as u64);
            let student = fit_gauss_kl(
                full_gauss, &pool, theta0, ADAM_STEPS, dev_start, false, "r15_1c",
            );
            let (mean, var) = gauss_mean_var(&full_gauss, &student.theta, &eval);
            let metrics = score(&mean, &var, &eval);
            let selected = if round == 0 {
                0
            } else {
                ((fit.rows as f64 * CORRECTION_TOP_FRACTION).round() as usize).max(1)
            };
            println!(
                "r15_1c=round {sname}family={family} round={round} pool_rows={} selected={selected} rmse={:.6} cov90={:.6} nll={:.6}",
                pool.rows, metrics.rmse, metrics.cov[2], metrics.nll
            );
            round_metrics.push(metrics);
            round_thetas.push(student.theta.clone());
            // Select the next round's rows by this round's disagreement.
            if round < n_rounds {
                let (sfit_mean, sfit_var) = gauss_mean_var(&full_gauss, &student.theta, &fit);
                let mut scored: Vec<(f64, usize)> = (0..fit.rows)
                    .map(|r| {
                        let tm: Vec<f64> = fit_teacher_mean[r * q..(r + 1) * q].to_vec();
                        let tv: Vec<f64> = fit_v_t[r * q..(r + 1) * q].to_vec();
                        let sm: Vec<f64> = sfit_mean[r * q..(r + 1) * q].to_vec();
                        let sv: Vec<f64> = sfit_var[r * q..(r + 1) * q].to_vec();
                        let kl = gaussian_kl_rows(&tm, &tv, &sm, &sv, q).unwrap_or(f64::INFINITY);
                        (kl, r)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                selected_sets.push(scored.iter().map(|(_, r)| *r).collect());
                // How much the selection moves between rounds, so a round that
                // only re-finds the same rows is visible.
                if round >= 1 {
                    let prev: std::collections::BTreeSet<usize> =
                        selected_sets[round - 1].iter().copied().collect();
                    let now: std::collections::BTreeSet<usize> =
                        selected_sets[round].iter().copied().collect();
                    let inter = prev.intersection(&now).count();
                    let union = prev.union(&now).count();
                    println!(
                        "r15_1c=selection family={family} round={} jaccard_vs_prev={:.6}",
                        round + 1,
                        inter as f64 / union.max(1) as f64
                    );
                }
            }
        }
        // ---- Is the shape absent, or merely untransferable? ------------------
        //
        // The pooled factor is fit on the fit rows and scored on the test rows, so
        // a negative answer there cannot tell "no coherence" from "the shape does
        // not travel".  Two extra estimates separate them: the same rows used to
        // fit (an in-sample bound) and a split-half cross-fit inside the test
        // split (an honest local estimate, with each half scored by the head fit
        // on the other).  The scales are the target's own diagonal throughout, so
        // only the *shape* is being compared.
        let halves: Vec<Vec<Vec<Vec<f64>>>> = vec![
            (0..eval.rows)
                .step_by(2)
                .map(|r| eval_cube[r].clone())
                .collect(),
            (1..eval.rows)
                .step_by(2)
                .map(|r| eval_cube[r].clone())
                .collect(),
        ];
        let heads = halves
            .iter()
            .map(|h| SharedStateHead::fit_from_members(h, SHARED_RANK, SHARED_FLOOR))
            .collect::<Result<Vec<_>, _>>()
            .ok();
        match heads {
            None => println!("r15_7=shape_xfit {sname}family={family} skipped=degenerate_halves"),
            Some(heads) => {
                let in_sample =
                    SharedStateHead::fit_from_members(&eval_cube, SHARED_RANK, SHARED_FLOOR)
                        .expect("in-sample shape");
                let (mut kl_diag_only, mut kl_xfit, mut kl_insample) = (0.0, 0.0, 0.0);
                for r in 0..eval.rows {
                    let target = member_covariance(&eval_cube[r]).expect("member covariance");
                    let scales: Vec<f64> = (0..q).map(|c| target[c * q + c].sqrt()).collect();
                    let mut diag = vec![0.0; q * q];
                    for c in 0..q {
                        diag[c * q + c] = scales[c] * scales[c];
                    }
                    kl_diag_only +=
                        gaussian_kl_dense(&zero, &target, &zero, &diag).expect("diag kl");
                    // `halves[0]` is the even rows, so an even row `r` is scored by
                    // `heads[1]` — no row contributes to the shape it is scored by.
                    let other = &heads[(r + 1) % 2];
                    kl_xfit += other.kl_to_covariance(&scales, &target).expect("xfit kl");
                    kl_insample += in_sample
                        .kl_to_covariance(&scales, &target)
                        .expect("in-sample kl");
                }
                let corr = |h: &SharedStateHead| {
                    let s = h.shape();
                    s[1] / (s[0] * s[q + 1]).sqrt()
                };
                println!(
                    "r15_7=shape_xfit {sname}family={family} kl_diag_oracle_scale={:.6} kl_xfit={:.6} kl_insample={:.6} corr_half0={:.6} corr_half1={:.6}",
                    kl_diag_only / n,
                    kl_xfit / n,
                    kl_insample / n,
                    corr(&heads[0]),
                    corr(&heads[1])
                );
                coh.entry("kl_diag_oracle_scale")
                    .or_default()
                    .push(kl_diag_only / n);
                coh.entry("kl_xfit").or_default().push(kl_xfit / n);
                coh.entry("kl_insample").or_default().push(kl_insample / n);
            }
        }

        // ---- The same coherence question with an x-conditioned scale model ----
        //
        // `SpreadHead` is R14's affine-in-the-mean variance map, and its scales
        // misfit the test rows badly (the `kl_marginal` above).  The student that
        // `R15.1` actually deploys predicts `log v` from `x`, so the fair
        // comparison of *shape* uses its scales and changes only the correlation.
        let (g_mean, g_var) = gauss_mean_var(&full_gauss, &round_thetas[0], &eval);
        let mut g_marginal = 0.0;
        let mut g_shared = 0.0;
        let mut g_oracle = 0.0;
        let mut target_scale = 0.0;
        for r in 0..eval.rows {
            let target = member_covariance(&eval_cube[r]).expect("member covariance");
            let scales: Vec<f64> = (0..q).map(|c| g_var[r * q + c].sqrt()).collect();
            let oracle: Vec<f64> = (0..q).map(|c| target[c * q + c].sqrt()).collect();
            let mut diag = vec![0.0; q * q];
            for c in 0..q {
                diag[c * q + c] = scales[c] * scales[c];
            }
            g_marginal +=
                gaussian_kl_dense(&zero, &target, &zero, &diag).expect("gauss marginal kl");
            g_shared += shared
                .kl_to_covariance(&scales, &target)
                .expect("gauss shared kl");
            g_oracle += shared
                .kl_to_covariance(&oracle, &target)
                .expect("oracle kl");
            target_scale += oracle.iter().sum::<f64>() / q as f64;
        }
        let _ = g_mean;
        println!(
            "r15_7=coherence_scale {sname}family={family} source=gauss_kl kl_marginal={:.6} kl_shared={:.6} kl_oracle_scale={:.6} target_scale={:.6}",
            g_marginal / n,
            g_shared / n,
            g_oracle / n,
            target_scale / n
        );
        coh.entry("gauss_kl_marginal")
            .or_default()
            .push(g_marginal / n);
        coh.entry("gauss_kl_shared").or_default().push(g_shared / n);
        coh.entry("gauss_kl_oracle_scale")
            .or_default()
            .push(g_oracle / n);

        // ---- The joint (scale + shape) head --------------------------------
        //
        // Finding 2's arm: the deployed `x`-conditioned scale, one shared shape
        // and one fitted calibration, so scale and correlation are measured
        // together instead of holding either at an oracle.  Two fits — the
        // deployable one (shape and `c` on the `240` fit rows, scored on the test
        // rows) and the where-used one (shape and `c` on the other half of the
        // test rows) — against the same diagonal control, so the shape's and the
        // calibration's contributions are separable from the scale's.
        let (_, fit_var_pred) = gauss_mean_var(&full_gauss, &round_thetas[0], &fit);
        let fit_var_rows: Vec<Vec<f64>> = (0..fit.rows)
            .map(|r| (0..q).map(|c| fit_var_pred[r * q + c]).collect())
            .collect();
        let eval_var_rows: Vec<Vec<f64>> = (0..eval.rows)
            .map(|r| (0..q).map(|c| g_var[r * q + c]).collect())
            .collect();
        let half_cubes: Vec<Vec<Vec<Vec<f64>>>> = vec![
            (0..eval.rows)
                .step_by(2)
                .map(|r| eval_cube[r].clone())
                .collect(),
            (1..eval.rows)
                .step_by(2)
                .map(|r| eval_cube[r].clone())
                .collect(),
        ];
        let half_vars: Vec<Vec<Vec<f64>>> = vec![
            (0..eval.rows)
                .step_by(2)
                .map(|r| eval_var_rows[r].clone())
                .collect(),
            (1..eval.rows)
                .step_by(2)
                .map(|r| eval_var_rows[r].clone())
                .collect(),
        ];
        let joint_fit =
            JointScaleShapeHead::fit(&fit_cube, &fit_var_rows, SHARED_RANK, SHARED_FLOOR);
        let joint_halves: Option<Vec<JointScaleShapeHead>> = half_cubes
            .iter()
            .zip(&half_vars)
            .map(|(cube, var)| JointScaleShapeHead::fit(cube, var, SHARED_RANK, SHARED_FLOOR).ok())
            .collect();
        match (joint_fit, joint_halves) {
            (Ok(jf), Some(jh)) => {
                let (mut kl_diag, mut kl_fit, mut kl_xfit) = (0.0, 0.0, 0.0);
                for r in 0..eval.rows {
                    let target = member_covariance(&eval_cube[r]).expect("member covariance");
                    let scales: Vec<f64> = (0..q).map(|c| eval_var_rows[r][c].sqrt()).collect();
                    let mut diag = vec![0.0; q * q];
                    for c in 0..q {
                        diag[c * q + c] = scales[c] * scales[c];
                    }
                    kl_diag +=
                        gaussian_kl_dense(&zero, &target, &zero, &diag).expect("joint diag kl");
                    kl_fit += jf.kl_to_covariance(&scales, &target).expect("joint fit kl");
                    // `half_cubes[0]` is the even rows, so an even row is scored
                    // by the head fitted on the odd rows.
                    kl_xfit += jh[(r + 1) % 2]
                        .kl_to_covariance(&scales, &target)
                        .expect("joint xfit kl");
                }
                println!(
                    "r15_7=joint {sname}family={family} kl_diag_student_scale={:.6} kl_joint_fit={:.6} kl_joint_xfit={:.6} scale_fit={:.6} scale_half0={:.6} scale_half1={:.6}",
                    kl_diag / n,
                    kl_fit / n,
                    kl_xfit / n,
                    jf.scale(),
                    jh[0].scale(),
                    jh[1].scale()
                );
                coh.entry("kl_diag_student_scale")
                    .or_default()
                    .push(kl_diag / n);
                coh.entry("kl_joint_fit").or_default().push(kl_fit / n);
                coh.entry("kl_joint_xfit").or_default().push(kl_xfit / n);
                coh.entry("joint_scale_fit").or_default().push(jf.scale());
            }
            _ => println!("r15_7=joint {sname}family={family} skipped=degenerate"),
        }

        // ---- The per-row scale head ----------------------------------------
        //
        // `R15.7c` leaves the per-row relative level as the binding error: one
        // global `c` cannot represent it.  The same shape and the same deployed
        // variances, but the level is a log-linear map of the row's predicted
        // variance instead of a constant, fitted on the fit rows (deployable)
        // and on the other test half (where used).  The diagonal control is the
        // `kl_diag_student_scale` printed above, so the three numbers share a
        // denominator.
        let perrow_fit = PerRowScaleHead::fit(&fit_cube, &fit_var_rows, SHARED_RANK, SHARED_FLOOR);
        let perrow_halves: Option<Vec<PerRowScaleHead>> = half_cubes
            .iter()
            .zip(&half_vars)
            .map(|(cube, var)| PerRowScaleHead::fit(cube, var, SHARED_RANK, SHARED_FLOOR).ok())
            .collect();
        match (perrow_fit, perrow_halves) {
            (Ok(pf), Some(ph)) => {
                let (mut kl_fit, mut kl_xfit) = (0.0, 0.0);
                for r in 0..eval.rows {
                    let target = member_covariance(&eval_cube[r]).expect("member covariance");
                    let var = &eval_var_rows[r];
                    kl_fit += pf.kl_to_covariance(var, &target).expect("perrow fit kl");
                    kl_xfit += ph[(r + 1) % 2]
                        .kl_to_covariance(var, &target)
                        .expect("perrow xfit kl");
                }
                println!(
                    "r15_7=joint_perrow {sname}family={family} kl_perrow_fit={:.6} kl_perrow_xfit={:.6} w_fit={:?} w_half0={:?} w_half1={:?}",
                    kl_fit / n,
                    kl_xfit / n,
                    pf.weights(),
                    ph[0].weights(),
                    ph[1].weights()
                );
                coh.entry("kl_perrow_fit").or_default().push(kl_fit / n);
                coh.entry("kl_perrow_xfit").or_default().push(kl_xfit / n);
            }
            _ => println!("r15_7=joint_perrow {sname}family={family} skipped=degenerate"),
        }

        let first = round_metrics[0].rmse;
        let first_nll = round_metrics[0].nll;
        for (round, m) in round_metrics.iter().enumerate() {
            rounds
                .entry((round, "rmse_delta"))
                .or_default()
                .push(m.rmse - first);
            rounds
                .entry((round, "nll_delta"))
                .or_default()
                .push(m.nll - first_nll);
            rounds.entry((round, "cov90")).or_default().push(m.cov[2]);
        }
    }

    for (name, series) in &coh {
        let (m, se) = mean_se(series);
        println!(
            "r15_7=summary {sname}metric={name} mean={m:.6} se={se:.6} families={}",
            series.len()
        );
    }
    for ((round, name), series) in &rounds {
        let (m, se) = mean_se(series);
        println!(
            "r15_1c=summary round={round} metric={name} mean={m:.6} se={se:.6} families={}",
            series.len()
        );
    }
    println!("runtime_ok");
}

// ---------------------------------------------------------------------------
// R15.8 — Wilks-weighted claim-and-vote combination of the member outputs.
// ---------------------------------------------------------------------------

/// Declared grid, fixed before the run: the agreement radius as a multiple of
/// the row's member spread, the Wilks `k`, and the round count (2 is the rule,
/// 1 is the ablation).
const VOTE_RADII: [f64; 3] = [0.25, 0.5, 1.0];
const VOTE_KS: [usize; 3] = [1, 2, 8];
const VOTE_ROUNDS: [usize; 2] = [1, 2];
/// Declared before the run: the between-member variance term's damping floor, in
/// units of the row's own member variance.  `damping = 0.25` lets a loose claim
/// lose at most four fifths of its mass weight, `1.0` at most half; both run
/// only at the rule's two rounds, and the mass-weighted arms above stay the
/// control.
const VOTE_DAMPING: [f64; 2] = [0.25, 1.0];

/// `evals` is the scored side: the ID campaign passes its single test split
/// under the empty name (so its recorded lines are unchanged) and the
/// class-holdout campaign passes the `id` and `ood` splits, both against the
/// same uniform-mixture reference on the same teacher.
fn run_vote(
    prefix: &str,
    fit: EvalSplit,
    evals: &[(&'static str, &EvalSplit)],
    input: usize,
    q: usize,
    members: usize,
) {
    let full = VectorShapes::new(input, q).expect("full shapes");
    let config = SatisficingConfig {
        tau: 0.75,
        kappa: 20.0,
        alpha: 0.05,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let strict = SatisficingConfig {
        kappa: 2_000_000.0,
        ..config
    };
    let warm = WarmEntryConfig {
        max_steps: 300,
        lr: 0.02,
        tau: 0.75,
        knee: KneeRule::default(),
    };
    let hitrun = HitRunConfig {
        moves: 200,
        burn: 40,
        thin: 8,
        draws: 20,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };
    let prior_c: Vec<f64> = full
        .prior_scales()
        .iter()
        .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
        .collect();

    let split_rows: String = evals
        .iter()
        .map(|(name, split)| {
            if name.is_empty() {
                format!("test_rows={} ", split.rows)
            } else {
                format!("{name}_rows={} ", split.rows)
            }
        })
        .collect();
    println!(
        "{prefix}=protocol fixture=ultrabert_20ng4 fit_rows={} {split_rows}members={members} seeds={} radii={VOTE_RADII:?} ks={VOTE_KS:?} rounds={VOTE_ROUNDS:?} paired_against=uniform_mixture",
        fit.rows,
        SEED_FAMILIES.len()
    );
    println!(
        "{prefix}=protocol_vt fixture=ultrabert_20ng4 fit_rows={} {split_rows}members={members} seeds={} damping={VOTE_DAMPING:?} rounds={} paired_against=uniform_mixture",
        fit.rows,
        SEED_FAMILIES.len(),
        VOTE_ROUNDS[1]
    );

    // (split, k, z, rounds) → per-family rmse deltas vs the uniform mixture.
    let mut deltas: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut covs: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut nlls: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut claim_counts: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut uniform_series: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    // The between-member variance arms: (split, k, z·100, damping·1000).
    let mut vt_deltas: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut vt_covs: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut vt_nlls: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut vt_claims: BTreeMap<(&'static str, usize, usize, usize), Vec<f64>> = BTreeMap::new();

    for &family in &SEED_FAMILIES {
        let teacher = fit_teacher(
            &fit,
            full,
            family,
            TeacherConfigs {
                config,
                strict,
                warm,
                hitrun: hitrun.clone(),
            },
            &prior_c,
            members,
        );
        for &(split_name, split) in evals {
            let sname = if split_name.is_empty() {
                String::new()
            } else {
                format!("split={split_name} ")
            };
            let (uniform_mean, split_var) = teacher_stats(&teacher.weights, &full, split);
            let uniform = score(&uniform_mean, &split_var, split);
            uniform_series
                .entry(split_name)
                .or_default()
                .push(uniform.rmse);
            println!(
                "{prefix}=reference family={family} {sname}arm=uniform_mixture rmse={:.6} cov90={:.6} nll={:.6}",
                uniform.rmse, uniform.cov[2], uniform.nll
            );
            // Per-row member outputs and their own spread, which sets the radius.
            let cube = member_cube(&teacher.weights, &full, split, q);

            for &k in &VOTE_KS {
                let weights = wilks_weights(&teacher.losses, k).expect("wilks weights");
                let weight_spread = weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                    - weights.iter().cloned().fold(f64::INFINITY, f64::min);
                for &z in &VOTE_RADII {
                    for &rounds in &VOTE_ROUNDS {
                        let mut mean = Vec::with_capacity(split.rows * q);
                        let mut claims_per_row = 0.0;
                        for (r, row) in cube.iter().enumerate() {
                            let cov = member_covariance(row).expect("member covariance");
                            let spread =
                                ((0..q).map(|c| cov[c * q + c]).sum::<f64>() / q as f64).sqrt();
                            let out = claim_vote(
                                row,
                                &weights,
                                z * spread,
                                rounds,
                                family + 104_729 * r as u64,
                            )
                            .expect("claim vote");
                            claims_per_row += out.claims.len() as f64;
                            mean.extend_from_slice(&out.mean);
                        }
                        let metrics = score(&mean, &split_var, split);
                        println!(
                            "{prefix}=arm family={family} {sname}k={k} z={z} rounds={rounds} weight_spread={weight_spread:.6} claims_mean={:.6} rmse={:.6} cov90={:.6} nll={:.6} rmse_delta={:.6}",
                            claims_per_row / split.rows as f64,
                            metrics.rmse,
                            metrics.cov[2],
                            metrics.nll,
                            metrics.rmse - uniform.rmse
                        );
                        let key = (split_name, k, (z * 100.0) as usize, rounds);
                        deltas
                            .entry(key)
                            .or_default()
                            .push(metrics.rmse - uniform.rmse);
                        covs.entry(key).or_default().push(metrics.cov[2]);
                        nlls.entry(key).or_default().push(metrics.nll);
                        claim_counts
                            .entry(key)
                            .or_default()
                            .push(claims_per_row / split.rows as f64);
                    }
                    // The between-member variance term, on the same rows and at
                    // the rule's two rounds only.
                    for &damping in &VOTE_DAMPING {
                        let rounds = VOTE_ROUNDS[1];
                        let mut mean = Vec::with_capacity(split.rows * q);
                        let mut claims_per_row = 0.0;
                        for (r, row) in cube.iter().enumerate() {
                            let cov = member_covariance(row).expect("member covariance");
                            let spread =
                                ((0..q).map(|c| cov[c * q + c]).sum::<f64>() / q as f64).sqrt();
                            let out = claim_vote_with_between_variance(
                                row,
                                &weights,
                                z * spread,
                                rounds,
                                family + 104_729 * r as u64,
                                damping,
                            )
                            .expect("claim vote with between variance");
                            claims_per_row += out.claims.len() as f64;
                            mean.extend_from_slice(&out.mean);
                        }
                        let metrics = score(&mean, &split_var, split);
                        println!(
                            "{prefix}=arm_vt family={family} {sname}k={k} z={z} rounds={rounds} damping={damping} weight_spread={weight_spread:.6} claims_mean={:.6} rmse={:.6} cov90={:.6} nll={:.6} rmse_delta={:.6}",
                            claims_per_row / split.rows as f64,
                            metrics.rmse,
                            metrics.cov[2],
                            metrics.nll,
                            metrics.rmse - uniform.rmse
                        );
                        let key = (
                            split_name,
                            k,
                            (z * 100.0) as usize,
                            (damping * 1000.0) as usize,
                        );
                        vt_deltas
                            .entry(key)
                            .or_default()
                            .push(metrics.rmse - uniform.rmse);
                        vt_covs.entry(key).or_default().push(metrics.cov[2]);
                        vt_nlls.entry(key).or_default().push(metrics.nll);
                        vt_claims
                            .entry(key)
                            .or_default()
                            .push(claims_per_row / split.rows as f64);
                    }
                }
            }
        }
    }

    for (split_name, series) in &uniform_series {
        let (u_mean, u_se) = mean_se(series);
        let sname = if split_name.is_empty() {
            String::new()
        } else {
            format!("split={split_name} ")
        };
        println!("{prefix}=summary {sname}arm=uniform_mixture rmse={u_mean:.6} se={u_se:.6}");
    }
    for (key, series) in &deltas {
        let (dm, dse) = mean_se(series);
        let (cm, _) = mean_se(&claim_counts[key]);
        let (vm, _) = mean_se(&covs[key]);
        let (nm, _) = mean_se(&nlls[key]);
        let sname = if key.0.is_empty() {
            String::new()
        } else {
            format!("split={} ", key.0)
        };
        println!(
            "{prefix}=summary {sname}k={} z={} rounds={} rmse_delta={dm:.6} se={dse:.6} claims_mean={cm:.6} cov90={vm:.6} nll={nm:.6}",
            key.1, key.2, key.3
        );
    }
    for (key, series) in &vt_deltas {
        let (dm, dse) = mean_se(series);
        let (cm, _) = mean_se(&vt_claims[key]);
        let (vm, _) = mean_se(&vt_covs[key]);
        let (nm, _) = mean_se(&vt_nlls[key]);
        let sname = if key.0.is_empty() {
            String::new()
        } else {
            format!("split={} ", key.0)
        };
        println!(
            "{prefix}=summary_vt {sname}k={} z={} rounds={} damping={:.3} rmse_delta={dm:.6} se={dse:.6} claims_mean={cm:.6} cov90={vm:.6} nll={nm:.6}",
            key.1,
            key.2,
            VOTE_ROUNDS[1],
            key.3 as f64 / 1000.0
        );
    }
    println!("runtime_ok");
}

/// One campaign's splits plus the prefix its lines carry.
struct Campaign {
    tag: &'static str,
    fit: EvalSplit,
    id: EvalSplit,
    ood: Option<EvalSplit>,
}

/// `arm → split → metric` (the ID campaign keeps the historical two-key print
/// shape but stores its single eval split under `"id"`).
type Table = BTreeMap<(&'static str, &'static str, &'static str), Vec<f64>>;

fn main() {
    let campaign = std::env::args().nth(1).unwrap_or_default();
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let synthetic = SyntheticTeacher::new(input, q, 20261127);

    // Every fixture row with its class label, built once from the ID campaign's
    // seed formula so the same physical row carries the same targets in either
    // campaign.
    let mut ladder: Vec<(Vec<f32>, Vec<f64>, u32, bool)> = Vec::new();
    for (split, name) in [(Split::Train, "train"), (Split::Test, "test")] {
        let x = table.x(split);
        let labels = table.y(split);
        let n = x.len() / input;
        for i in 0..n {
            let embedding = x[i * input..(i + 1) * input].to_vec();
            let targets: Vec<f64> = synthetic
                .targets(
                    &embedding,
                    NOISE,
                    9000 + i as u64 + 10_000 * u64::from(name == "test"),
                )
                .into_iter()
                .map(f64::from)
                .collect();
            ladder.push((embedding, targets, labels[i], name == "train"));
        }
    }
    let pick = |keep: &dyn Fn(&LadderRow) -> bool| -> EvalSplit {
        let rows: Vec<(Vec<f32>, Vec<f64>)> = ladder
            .iter()
            .filter(|row| keep(row))
            .map(|row| (row.0.clone(), row.1.clone()))
            .collect();
        EvalSplit::new(input, &rows)
    };

    match campaign.as_str() {
        "" => {
            // ID campaign: fit every train row, score every test row.
            let fit = pick(&|row| row.3);
            let id = pick(&|row| !row.3);
            run_campaign(
                Campaign {
                    tag: "r15_1",
                    fit,
                    id,
                    ood: None,
                },
                input,
                q,
            );
        }
        "ood" => {
            // Declared class-holdout: class 3 never enters the fit pool, so the
            // ID split is classes 0..2 of the test half and the OOD split is
            // every class-3 row (train and test alike).
            let fit = pick(&|row| row.3 && row.2 != HELD_OUT_CLASS);
            let id = pick(&|row| !row.3 && row.2 != HELD_OUT_CLASS);
            let ood = pick(&|row| row.2 == HELD_OUT_CLASS);
            run_campaign(
                Campaign {
                    tag: "r15_1_ood",
                    fit,
                    id,
                    ood: Some(ood),
                },
                input,
                q,
            );
        }
        "vote" => {
            // R15.8: Wilks-weighted claim-and-vote combination, scored against
            // the uniform mixture on the same teacher and the same test rows.
            // `vote ood [M]` repeats it on the declared class-holdout pair, with
            // the teacher refit on the classes-0..2 train rows exactly as the
            // `ood` campaign does.
            let held_out = std::env::args().nth(2).as_deref() == Some("ood");
            let members = std::env::args()
                .nth(if held_out { 3 } else { 2 })
                .and_then(|a| a.parse::<usize>().ok())
                .unwrap_or(MEMBERS)
                .max(2);
            if held_out {
                let fit = pick(&|row| row.3 && row.2 != HELD_OUT_CLASS);
                let id = pick(&|row| !row.3 && row.2 != HELD_OUT_CLASS);
                let ood = pick(&|row| row.2 == HELD_OUT_CLASS);
                run_vote(
                    "r15_8_ood",
                    fit,
                    &[("id", &id), ("ood", &ood)],
                    input,
                    q,
                    members,
                );
            } else {
                let fit = pick(&|row| row.3);
                let id = pick(&|row| !row.3);
                run_vote("r15_8", fit, &[("", &id)], input, q, members);
            }
        }
        "coherent" => {
            // R15.7 coherence + R15.1 correction rounds: the ID campaign's
            // splits, so the teacher and the test rows are the ones §R15.1 uses.
            // An optional second argument widens the ensemble (`coherent 5`) and
            // drops the correction rounds, which are independent of `M`.
            //
            // `coherent ood [M]` runs the same heads on the declared
            // class-holdout split — the teacher refit on the classes-0..2 train
            // rows as the `ood` campaign does, scored on the class-3 rows — so
            // the joint and per-row heads are measured off-support rather than
            // only on the rows they could have been fitted to.
            let held_out = std::env::args().nth(2).as_deref() == Some("ood");
            let members = std::env::args()
                .nth(if held_out { 3 } else { 2 })
                .and_then(|a| a.parse::<usize>().ok())
                .unwrap_or(MEMBERS)
                .max(2);
            let rounds = if members == MEMBERS {
                CORRECTION_ROUNDS
            } else {
                0
            };
            if held_out {
                let fit = pick(&|row| row.3 && row.2 != HELD_OUT_CLASS);
                let ood = pick(&|row| row.2 == HELD_OUT_CLASS);
                run_coherent(fit, ood, "ood", input, q, members, rounds);
            } else {
                let fit = pick(&|row| row.3);
                let id = pick(&|row| !row.3);
                run_coherent(fit, id, "", input, q, members, rounds);
            }
        }
        other => {
            eprintln!(
                "r15_distill_gap: unknown campaign '{other}' (expected no argument, 'ood', 'coherent' or 'vote')"
            );
            std::process::exit(2);
        }
    }
}

fn run_campaign(c: Campaign, input: usize, q: usize) {
    let full = VectorShapes::new(input, q).expect("full shapes");
    let full_gauss = VectorShapes::new(input, 2 * q).expect("full gaussian shapes");
    let compressed_gauss =
        VectorShapes::with_width(input, 2 * q, 8, 16, 2, 4).expect("compressed shapes");
    let tag = c.tag;

    let config = SatisficingConfig {
        tau: 0.75,
        kappa: 20.0,
        alpha: 0.05,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let strict = SatisficingConfig {
        kappa: 2_000_000.0,
        ..config
    };
    let warm = WarmEntryConfig {
        max_steps: 300,
        lr: 0.02,
        tau: 0.75,
        knee: KneeRule::default(),
    };
    let hitrun = HitRunConfig {
        moves: 200,
        burn: 40,
        thin: 8,
        draws: 20,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };
    let prior_c: Vec<f64> = full
        .prior_scales()
        .iter()
        .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
        .collect();

    match &c.ood {
        None => println!(
            "{tag}=protocol fixture=ultrabert_20ng4 train_rows={} test_rows={} params_full={} params_full_gauss={} params_compressed_gauss={} members={MEMBERS} seeds={} adam_steps={ADAM_STEPS} mixup_copies={MIXUP_COPIES} jitter_sigma={JITTER_SIGMA} labeled_fraction={LABELED_FRACTION} importance_temperature={IMPORTANCE_TEMPERATURE}",
            c.fit.rows,
            c.id.rows,
            full.flat_size(),
            full_gauss.flat_size(),
            compressed_gauss.flat_size(),
            SEED_FAMILIES.len()
        ),
        Some(ood) => println!(
            "{tag}=protocol fixture=ultrabert_20ng4 held_out_class={HELD_OUT_CLASS} fit_rows={} id_rows={} ood_rows={} params_full={} params_full_gauss={} params_compressed_gauss={} members={MEMBERS} seeds={} adam_steps={ADAM_STEPS} mixup_copies={MIXUP_COPIES} jitter_sigma={JITTER_SIGMA} labeled_fraction={LABELED_FRACTION} importance_temperature={IMPORTANCE_TEMPERATURE}",
            c.fit.rows,
            c.id.rows,
            ood.rows,
            full.flat_size(),
            full_gauss.flat_size(),
            compressed_gauss.flat_size(),
            SEED_FAMILIES.len()
        ),
    }

    let mut table_out: Table = BTreeMap::new();
    let mut params_out: BTreeMap<&'static str, usize> = BTreeMap::new();

    for &family in &SEED_FAMILIES {
        let teacher = fit_teacher(
            &c.fit,
            full,
            family,
            TeacherConfigs {
                config,
                strict,
                warm,
                hitrun: hitrun.clone(),
            },
            &prior_c,
            MEMBERS,
        );
        let (teacher_mean, _) = teacher_stats(&teacher.weights, &full, &c.fit);
        let (id_teacher_mean, id_teacher_var) = teacher_stats(&teacher.weights, &full, &c.id);
        let id_v_t = predictive_variance(&id_teacher_var);
        let ood_teacher = c
            .ood
            .as_ref()
            .map(|ood| teacher_stats(&teacher.weights, &full, ood));

        // Offline transfer pools (fit rows only).
        let teacher_at = |x: &[f32]| -> Option<(Vec<f64>, Vec<f64>)> {
            let rows = 1usize;
            let preds: Vec<Vec<f64>> = teacher
                .weights
                .iter()
                .map(|w| {
                    predict_batch(w, &full, x, rows)
                        .ok()
                        .map(|p| p.into_iter().map(f64::from).collect())
                })
                .collect::<Option<Vec<_>>>()?;
            let (mean, var) = weighted_stats(&preds, &vec![1.0 / preds.len() as f64; preds.len()]);
            Some((mean, predictive_variance(&var)))
        };
        let mixup = mixup_jitter_pool(
            &c.fit.x,
            input,
            q,
            MIXUP_COPIES,
            JITTER_SIGMA,
            MIXUP_SEED,
            teacher_at,
        )
        .expect("mixup pool");
        let true_y: Vec<f32> = c.fit.y.iter().map(|v| *v as f32).collect();
        let mixed = labeled_unlabeled_pool(
            &c.fit.x,
            input,
            q,
            &true_y,
            LABELED_FRACTION,
            |x: &[f32]| {
                let (m, v) = teacher_at(x)?;
                Some((m, v, 0usize))
            },
        )
        .expect("labeled/unlabeled pool");

        let dev_start = (mixup.rows as f64 * 0.8) as usize;
        let arms = fit_arms(
            ArmShapes {
                full,
                full_gauss,
                compressed_gauss,
            },
            ArmPools {
                fit: &c.fit,
                teacher_mean: &teacher_mean,
                mixup: &mixup,
                mixed: &mixed,
            },
            dev_start,
            tag,
        );

        for arm in &arms {
            params_out.insert(arm.name, arm.shapes.flat_size());
            let transfer = match &arm.gauss {
                None => transfer_rmse(&arm.shapes, &arm.theta, &c.fit, &teacher_mean),
                Some(_) => transfer_rmse_gauss(&arm.shapes, &arm.theta, &c.fit, &teacher_mean),
            };
            match &c.ood {
                None => {
                    let (mean, var) = arm_mean_var(arm, &c.id, &id_teacher_var);
                    let metrics = score(&mean, &var, &c.id);
                    if let Some(fit) = &arm.gauss {
                        if let Some(last) = fit.trace.last() {
                            println!(
                                "{tag}=train_kl_final arm={} family={family} train_kl={last:.6}",
                                arm.name
                            );
                        }
                        // Out-of-sample KL: the student against the *test*
                        // ensemble, per transfer row, so it is comparable with
                        // the P4(a) transfer figure and not a quantity the
                        // student was fitted to.
                        let kl = gaussian_kl_rows(&id_teacher_mean, &id_v_t, &mean, &var, q)
                            .and_then(|k| gauss_kl_per_transfer(k, mixup.rows));
                        println!(
                            "{tag}=arm seed=family arm={} params={} steps_used={} knee={} kl_per_transfer={:.6e}",
                            arm.name,
                            arm.shapes.flat_size(),
                            fit.steps_used,
                            fit.dev_knee,
                            kl.unwrap_or(f64::NAN)
                        );
                    }
                    report(
                        ReportLine {
                            tag,
                            arm: arm.name,
                            family,
                            params: arm.shapes.flat_size(),
                            m: &metrics,
                            transfer_rmse: transfer,
                            latency: latency_ms(&arm.shapes, &arm.theta, &c.id.x, c.id.rows, 15),
                        },
                        &mut table_out,
                    );
                }
                Some(ood) => {
                    let (ood_teacher_mean, ood_teacher_var) =
                        ood_teacher.as_ref().expect("ood teacher stats");
                    let (id_mean, id_var) = arm_mean_var(arm, &c.id, &id_teacher_var);
                    let (ood_mean, ood_var) = arm_mean_var(arm, ood, ood_teacher_var);
                    let id_metrics = score(&id_mean, &id_var, &c.id);
                    let ood_metrics = score(&ood_mean, &ood_var, ood);
                    // How far the student's *function* moved with the teacher
                    // off-distribution, independent of calibration.
                    let fidelity = rmse_of(&ood_mean, ood_teacher_mean).expect("ood fidelity");
                    let latency = latency_ms(&arm.shapes, &arm.theta, &c.id.x, c.id.rows, 15);
                    if let Some(fit) = &arm.gauss {
                        if let Some(last) = fit.trace.last() {
                            println!(
                                "{tag}=train_kl_final arm={} family={family} train_kl={last:.6}",
                                arm.name
                            );
                        }
                        let kl_id =
                            gaussian_kl_rows(&id_teacher_mean, &id_v_t, &id_mean, &id_var, q)
                                .and_then(|k| gauss_kl_per_transfer(k, mixup.rows));
                        let ood_v_t = predictive_variance(ood_teacher_var);
                        let kl_ood =
                            gaussian_kl_rows(ood_teacher_mean, &ood_v_t, &ood_mean, &ood_var, q)
                                .and_then(|k| gauss_kl_per_transfer(k, mixup.rows));
                        println!(
                            "{tag}=arm seed=family arm={} params={} steps_used={} knee={} kl_per_transfer_id={:.6e} kl_per_transfer_ood={:.6e}",
                            arm.name,
                            arm.shapes.flat_size(),
                            fit.steps_used,
                            fit.dev_knee,
                            kl_id.unwrap_or(f64::NAN),
                            kl_ood.unwrap_or(f64::NAN)
                        );
                    }
                    println!(
                        "{tag}=arm family={family} split=id arm={} params={} rmse={:.6} cov50={:.4} cov80={:.4} cov90={:.4} cov95={:.4} nll={:.6} z2={:.4} latency_ms={:.4}",
                        arm.name,
                        arm.shapes.flat_size(),
                        id_metrics.rmse,
                        id_metrics.cov[0],
                        id_metrics.cov[1],
                        id_metrics.cov[2],
                        id_metrics.cov[3],
                        id_metrics.nll,
                        id_metrics.z2,
                        latency
                    );
                    println!(
                        "{tag}=arm family={family} split=ood arm={} params={} rmse={:.6} cov50={:.4} cov80={:.4} cov90={:.4} cov95={:.4} nll={:.6} z2={:.4} transfer_rmse={:.6} fidelity_ood={:.6}",
                        arm.name,
                        arm.shapes.flat_size(),
                        ood_metrics.rmse,
                        ood_metrics.cov[0],
                        ood_metrics.cov[1],
                        ood_metrics.cov[2],
                        ood_metrics.cov[3],
                        ood_metrics.nll,
                        ood_metrics.z2,
                        transfer,
                        fidelity
                    );
                    push_metrics(&mut table_out, arm.name, "id", &id_metrics, None, None);
                    push_metrics(
                        &mut table_out,
                        arm.name,
                        "ood",
                        &ood_metrics,
                        Some(transfer),
                        Some(fidelity),
                    );
                }
            }
        }

        // S10 comparator: importance-weighted teacher mixture, evaluated only.
        let weights = seed_importance_weights(&teacher.losses, IMPORTANCE_TEMPERATURE)
            .expect("importance weights");
        let ess = kish_ess(&weights).expect("kish ess");
        let cmp_at = |split: &EvalSplit| -> (Vec<f64>, Vec<f64>) {
            let per_member: Vec<Vec<f64>> = teacher
                .weights
                .iter()
                .map(|w| member_prediction(&full, w, split))
                .collect();
            weighted_stats(&per_member, &weights)
        };
        println!(
            "{tag}=comparator arm=importance-knee kish_ess={ess:.4} weights={:?}",
            weights
                .iter()
                .map(|w| (w * 1e4).round() / 1e4)
                .collect::<Vec<_>>()
        );
        match &c.ood {
            None => {
                let (iw_mean, iw_var) = cmp_at(&c.id);
                let metrics = score(&iw_mean, &iw_var, &c.id);
                let transfer = rmse_of(&iw_mean, &id_teacher_mean).unwrap_or(f64::NAN);
                report(
                    ReportLine {
                        tag,
                        arm: "importance-knee",
                        family,
                        params: full.flat_size(),
                        m: &metrics,
                        transfer_rmse: transfer,
                        latency: f64::NAN,
                    },
                    &mut table_out,
                );
            }
            Some(ood) => {
                let (ood_teacher_mean, _) = ood_teacher.as_ref().expect("ood teacher stats");
                let (fit_mean, _) = cmp_at(&c.fit);
                let fit_transfer = rmse_of(&fit_mean, &teacher_mean).unwrap_or(f64::NAN);
                let (id_mean, id_var) = cmp_at(&c.id);
                let (ood_mean, ood_var) = cmp_at(ood);
                let id_metrics = score(&id_mean, &id_var, &c.id);
                let ood_metrics = score(&ood_mean, &ood_var, ood);
                let fidelity = rmse_of(&ood_mean, ood_teacher_mean).unwrap_or(f64::NAN);
                params_out.insert("importance-knee", full.flat_size());
                println!(
                    "{tag}=arm family={family} split=id arm=importance-knee params={} rmse={:.6} cov50={:.4} cov80={:.4} cov90={:.4} cov95={:.4} nll={:.6} z2={:.4} latency_ms=NaN",
                    full.flat_size(),
                    id_metrics.rmse,
                    id_metrics.cov[0],
                    id_metrics.cov[1],
                    id_metrics.cov[2],
                    id_metrics.cov[3],
                    id_metrics.nll,
                    id_metrics.z2
                );
                println!(
                    "{tag}=arm family={family} split=ood arm=importance-knee params={} rmse={:.6} cov50={:.4} cov80={:.4} cov90={:.4} cov95={:.4} nll={:.6} z2={:.4} transfer_rmse={:.6} fidelity_ood={:.6}",
                    full.flat_size(),
                    ood_metrics.rmse,
                    ood_metrics.cov[0],
                    ood_metrics.cov[1],
                    ood_metrics.cov[2],
                    ood_metrics.cov[3],
                    ood_metrics.nll,
                    ood_metrics.z2,
                    fit_transfer,
                    fidelity
                );
                push_metrics(
                    &mut table_out,
                    "importance-knee",
                    "id",
                    &id_metrics,
                    None,
                    None,
                );
                push_metrics(
                    &mut table_out,
                    "importance-knee",
                    "ood",
                    &ood_metrics,
                    Some(fit_transfer),
                    Some(fidelity),
                );
            }
        }

        println!(
            "{tag}=seed_end family={family} teacher_losses={:?}",
            teacher
                .losses
                .iter()
                .map(|l| (l * 1e6).round() / 1e6)
                .collect::<Vec<_>>()
        );
    }

    for ((arm, split, metric), values) in &table_out {
        let (mean, se) = mean_se(values);
        let params = params_out.get(arm).copied().unwrap_or(0);
        match &c.ood {
            None => println!(
                "{tag}=aggregate arm={arm} metric={metric} mean={mean:.6} se_across_seeds={se:.6} params={params}"
            ),
            Some(_) => println!(
                "{tag}=aggregate split={split} arm={arm} metric={metric} mean={mean:.6} se_across_seeds={se:.6} params={params}"
            ),
        }
    }

    // Provenance for the manifest: the pool a student was trained on and the
    // student's mode, which is what R15.0's `DistillManifest` pins.
    let manifest = DistillManifest::new(
        ManifestPool::Mixed,
        c.fit.rows * MIXUP_COPIES,
        MIXUP_SEED,
        "width16-ff32-layers4-tokens4",
        57_378,
        StudentMode::Swa,
    );
    println!(
        "{tag}=manifest identity={} json={}",
        manifest.identity(),
        manifest.to_json()
    );
    println!("runtime_ok");
}

fn push_metrics(
    table: &mut Table,
    arm: &'static str,
    split: &'static str,
    m: &Metrics,
    transfer: Option<f64>,
    fidelity: Option<f64>,
) {
    for (metric, value) in [
        ("rmse", m.rmse),
        ("cov90", m.cov[2]),
        ("nll", m.nll),
        ("z2", m.z2),
    ] {
        table.entry((arm, split, metric)).or_default().push(value);
    }
    if let Some(t) = transfer {
        table
            .entry((arm, split, "transfer_rmse"))
            .or_default()
            .push(t);
    }
    if let Some(f) = fidelity {
        table
            .entry((arm, split, "fidelity_ood"))
            .or_default()
            .push(f);
    }
}

/// One reported arm row: the campaign tag, the arm, its family and parameter
/// count, the metrics it scored, and the transfer / latency figures.
struct ReportLine<'a> {
    tag: &'static str,
    arm: &'static str,
    family: u64,
    params: usize,
    m: &'a Metrics,
    transfer_rmse: f64,
    latency: f64,
}

fn report(line: ReportLine<'_>, table: &mut Table) {
    let ReportLine {
        tag,
        arm,
        family,
        params,
        m,
        transfer_rmse,
        latency,
    } = line;
    println!(
        "{tag}=arm family={family} arm={arm} params={params} rmse={:.6} cov50={:.4} cov80={:.4} cov90={:.4} cov95={:.4} nll={:.6} z2={:.4} transfer_rmse={:.6} latency_ms={:.4}",
        m.rmse, m.cov[0], m.cov[1], m.cov[2], m.cov[3], m.nll, m.z2, transfer_rmse, latency
    );
    push_metrics(table, arm, "id", m, Some(transfer_rmse), None);
}
