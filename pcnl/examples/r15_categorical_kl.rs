//! R15.2 — categorical KL and real-label calibration on the committed fixtures.
//!
//! Two campaigns, selected by the first argument.
//!
//! **`calib` (default)** — real 4-class labels on both committed UltraBERT
//! fixtures (`ultrabert_20ng4_embeddings`, `ultrabert_agnews_embeddings`), a
//! `768 → 32 → 16 → 4` head, and the matched-compute comparator suite:
//!
//! * `label-nll` — equal-budget Adam on the hard labels (the SGD control);
//! * `label-brier` — the same budget on the strictly proper Brier score;
//! * `label-swa` — NLL Adam averaged over its last snapshots (`swa`), with its
//!   straight-line barrier and weight-vs-output gap reported;
//! * `cal-split` — NLL on the fit rows plus Brier on `6` held-out rows per class
//!   (`24` dev rows) whose labels were corrupted with probability `0.2`
//!   (`CalibratedMlpPotential`), so the calibration side is noisy by design;
//! * `temp-scaled` — the `label-nll` head with one temperature fitted on the
//!   *clean* held-out rows (`distill::fit_temperature`);
//! * `kl-distill` — the same architecture trained by the categorical KL to the
//!   teacher ensemble's soft targets on the fit rows (`KlHeadPotential`), i.e.
//!   dark knowledge instead of hard labels;
//! * `ensemble` — the teacher mean itself (not trained; the reference);
//! * `importance-knee` (S10) — the same members re-weighted by
//!   `w_m ∝ exp(−Φ(θ_m))`, Kish ESS reported;
//! * `point-fit` — a MAP point fit, i.e. Adam on the **sampled** potential
//!   `U(θ) + ½θᵀC⁻¹θ` (`adam_fit_energy`), so its stationary point is the mode
//!   the samplers below actually explore rather than the unpenalised MLE that
//!   `label-nll` converges to;
//! * `satisficing-hitrun` — the embedding-scale sampler arm: the declared
//!   satisficing potential `Φ_{τ,κ,α}` with `τ = 1.05 × L(label-nll)` and
//!   `κ = 2·10⁶`, entered by a knee-stopped warm start and then moved by exact
//!   hit-and-run slice sampling (`run_hit_and_run`, forward-only evaluations);
//!   the last draw inside `{L ≤ τ}` is scored.
//!
//! Every arm is scored on cross-entropy (coding length), Brier, top-label ECE
//! and MCE, accuracy, its teacher–student KL/TV, and the **per-student
//! Jensen–Shannon dark-knowledge row** `jsd_teacher` — the symmetric,
//! bounded `JS(teacher ‖ student)` averaged over rows, which is a different
//! quantity from the ensemble's own member-to-mean `jsd` printed on the
//! `teacher` lines: this one says how far one student's distribution sits from
//! the soft target, that one how much the members disagree with their own
//! mean.  The one-sided sharp Pinsker slack `tv / √(kl/2)` is printed beside
//! them.
//!
//! Two data campaigns per fixture, exactly as R15.1's split: `id` fits the 240
//! train rows minus the 24-row calibration side (`216`) and scores the 120 test
//! rows; `ood` holds class `3` out entirely, fits the 162 remaining classes-0..2
//! rows, and scores the 90 classes-0..2 test rows (`split=id`) and all 90
//! class-3 rows (`split=ood`).
//!
//! **`cosine`** — the nGPT-lite track: one `Shapes { vocab: 10, d: 16, ff: 32,
//! layers: 1 }` transformer (`2208` parameters) trained on `(a+b) mod 8`, then
//! distilled by KL into a `Variant::Standard` and a `Variant::Cosine` student of
//! the identical shape.  `Dataset` samples with replacement, so this campaign
//! builds the `8 × 8` pair grid itself and holds `30 %` of the pairs out: the
//! students are scored on the training pairs (`split=id`) and on the unseen pairs
//! (`split=ood`), which is the input-holdout the OOD-stability comparison needs —
//! a relabelled copy of the same inputs would only move the CE, not the inputs.
//! It is not a sampler result.  A `d = 8`, `600`-step pilot did not learn the task
//! at all (every arm at chance), so the declared budget is the larger one; the
//! pilot is recorded in `docs/PCNL_STATUS.md` §R15.2, not here.  Each student row
//! also carries the bounded per-student dark-knowledge row
//! `jsd_teacher = JS(teacher ‖ student)` beside its KL/TV.
//!
//! Three seed families everywhere; every comparator is reported verbatim,
//! including any regime where temperature scaling or the label control matches
//! distillation.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_categorical_kl
//! cargo run --offline --release -p pcnl --example r15_categorical_kl -- cosine
//! ```

use std::collections::BTreeMap;

use candle_core::{D, DType, Device, Tensor, Var};
use pcnl::distill::{
    fit_temperature, kish_ess, seed_importance_weights, temperature_nll, temperature_probs,
};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, warm_entry};
use pcnl::ensemble_diag::{
    brier_multiclass, ece_multiclass, js_dark_knowledge_gap, kl_divergence, tv_distance,
};
use pcnl::model::{Shapes, Variant, forward, init_flat};
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::swa::{barrier_height, batch_average, output_average, straight_line_barrier};
use pcnl::target::Potential;
use pcnl::task::{Dataset, Task, adam as task_adam};
use pcnl::text_head::{
    CalibratedMlpPotential, EmbeddingTable, KlHeadPotential, LossKind, MlpHeadPotential, Split,
    mlp_logits, predict_proba_mlp,
};
use pcnl::vector_model::{EnergyTarget, HitRunConfig, adam_fit_energy, run_hit_and_run};

// ---------------------------------------------------------------------------
// Frozen protocol (declared before scoring).
// ---------------------------------------------------------------------------

const HIDDEN: [usize; 2] = [32, 16];
const MEMBERS: usize = 3;
const SEED_FAMILIES: [u64; 3] = [101, 202, 303];
const ADAM_STEPS: usize = 400;
const ADAM_LR: f64 = 2e-3;
const CAL_PER_CLASS: usize = 6;
const CAL_LABEL_NOISE: f64 = 0.2;
/// Diagonal-Gaussian prior sd on every head coordinate, used by the two
/// sampling arms (`point-fit`, `satisficing-hitrun`).  The head exposes no
/// per-layer fan-in map, so one scalar is declared for every coordinate.  It is
/// deliberately weak: `0.08` (the initialiser's own scale) made the MAP fit the
/// prior's mode — every weight at zero, exactly uniform logits — because the
/// summed likelihood's curvature over 216 rows is far below the prior's
/// precision at 25,204 parameters.  `1.0` lets the data decide, which is what a
/// comparator against the label-trained arms needs to be.
const HEAD_PRIOR_SD: f64 = 1.0;
/// `τ` for the satisficing arm, as a multiple of the `label-nll` arm's own fit
/// loss.  Declared as a rule, not a number: the ceiling has to be in the loss's
/// own scale, and the label arm is the reference every comparator is measured
/// against.
const TAU_FACTOR: f64 = 1.05;
const SAT_KAPPA: f64 = 2_000_000.0;
const SAT_ALPHA: f64 = 0.05;
const SAT_DELTA: f64 = 0.1;
const HITRUN_MOVES: usize = 60;
const HITRUN_BURN: usize = 20;
const HITRUN_THIN: usize = 8;
const HITRUN_DRAWS: usize = 4;
const HITRUN_WIDTH: f64 = 0.5;
const WARM_STEPS: usize = 200;
const WARM_LR: f64 = 0.02;
const SWA_SNAPSHOT_EVERY: usize = 10;
const SWA_SNAPSHOT_FROM: usize = 300;
const SWA_LAST: usize = 5;
const IMPORTANCE_TEMPERATURE: f64 = 0.05;
const HELD_OUT_CLASS: u32 = 3;
const COSINE_LR: f64 = 0.02;
const COSINE_STEPS: usize = 3000;
const COSINE_K: usize = 8;
/// Fraction of the `k × k` input grid the cosine campaign trains on.
const COSINE_TRAIN_FRACTION: f64 = 0.7;

const FIXTURES: [(&str, &str); 2] = [
    (
        "20ng4",
        "docs/fixtures/ultrabert_20ng4_embeddings.safetensors",
    ),
    (
        "agnews",
        "docs/fixtures/ultrabert_agnews_embeddings.safetensors",
    ),
];

const METRICS: [&str; 8] = [
    "ce",
    "brier",
    "ece",
    "mce",
    "acc",
    "kl_teacher",
    "tv_teacher",
    "jsd_teacher",
];

// ---------------------------------------------------------------------------
// Deterministic initialisation (no rng in the campaign path).
// ---------------------------------------------------------------------------

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Uniform `(−scale, scale)` head initialisation.
fn init_head(size: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x5eed_1234;
    (0..size)
        .map(|_| {
            let u = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
            ((2.0 * u - 1.0) * f64::from(scale)) as f32
        })
        .collect()
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec")
}

fn rows2(t: &Tensor) -> Vec<Vec<f64>> {
    t.to_vec2::<f32>()
        .expect("2-d tensor")
        .into_iter()
        .map(|r| r.into_iter().map(f64::from).collect())
        .collect()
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

// ---------------------------------------------------------------------------
// Point fits: generic Adam over any `Potential`, and over a raw logits loss.
// ---------------------------------------------------------------------------

struct Fit {
    theta: Vec<f32>,
    trace: Vec<f64>,
    snapshots: Vec<Vec<f32>>,
}

/// Adam on a [`Potential`]'s mean loss.  `snapshot_after` records every
/// `SWA_SNAPSHOT_EVERY` steps once training has passed that step, which is what
/// the SWA arm averages.
fn fit_potential<P: Potential>(
    pot: &P,
    size: usize,
    theta0: Vec<f32>,
    steps: usize,
    lr: f64,
    snapshot_after: Option<usize>,
) -> Fit {
    let dev = pcnl::device::stage_device();
    assert_eq!(theta0.len(), size, "initial vector does not match the head");
    let mut theta = Tensor::from_vec(theta0, size, &dev).expect("theta");
    let mut m = Tensor::zeros(theta.dims(), DType::F32, &dev).expect("m");
    let mut v = Tensor::zeros(theta.dims(), DType::F32, &dev).expect("v");
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut trace = Vec::with_capacity(steps);
    let mut snapshots: Vec<Vec<f32>> = Vec::new();
    for t in 1..=steps {
        let loss = pot.mean_loss(&theta);
        // `mean_grad` is the exact-convention gradient (the one that agrees
        // with a finite difference of `mean_loss`), which is what the fits use.
        let Some(grad) = pot.mean_grad(&theta) else {
            break;
        };
        if !loss.is_finite() {
            break;
        }
        trace.push(loss);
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
        theta =
            (&theta - &(mh / denom).expect("ratio").affine(lr, 0.0).expect("lr")).expect("theta'");
        if snapshot_after.is_some_and(|after| t >= after && t % SWA_SNAPSHOT_EVERY == 0) {
            snapshots.push(flat(&theta));
        }
    }
    Fit {
        theta: flat(&theta),
        trace,
        snapshots,
    }
}

/// Adam on a differentiable logits loss (the transformer KL students, which are
/// not `Potential`s).
fn adam_graph<F>(theta0: Vec<f32>, steps: usize, lr: f64, mut loss_fn: F) -> Vec<f32>
where
    F: FnMut(&Tensor) -> candle_core::Result<Tensor>,
{
    let dev = pcnl::device::stage_device();
    let mut theta = Tensor::from_vec(theta0.clone(), theta0.len(), &dev).expect("theta");
    let mut m = Tensor::zeros(theta.dims(), DType::F32, &dev).expect("m");
    let mut v = Tensor::zeros(theta.dims(), DType::F32, &dev).expect("v");
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    for t in 1..=steps {
        let Ok(var) = Var::from_tensor(&theta) else {
            break;
        };
        let Ok(loss) = loss_fn(var.as_tensor()) else {
            break;
        };
        let Ok(value) = loss.to_scalar::<f32>() else {
            break;
        };
        if !value.is_finite() {
            break;
        }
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
        theta =
            (&theta - &(mh / denom).expect("ratio").affine(lr, 0.0).expect("lr")).expect("theta'");
    }
    flat(&theta)
}

// ---------------------------------------------------------------------------
// Scoring.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Scores {
    ce: f64,
    brier: f64,
    ece: f64,
    mce: f64,
    acc: f64,
    kl: f64,
    tv: f64,
    jsd: f64,
}

impl Scores {
    fn values(&self) -> [f64; 8] {
        [
            self.ce, self.brier, self.ece, self.mce, self.acc, self.kl, self.tv, self.jsd,
        ]
    }
}

fn score_rows(probs: &[Vec<f64>], labels: &[u32], teacher: &[Vec<f64>]) -> Scores {
    let n = probs.len();
    assert!(n > 0 && n == labels.len() && n == teacher.len());
    let mut ce = 0.0;
    let mut acc = 0usize;
    let mut kl = 0.0;
    let mut tv = 0.0;
    let mut jsd = 0.0;
    for ((row, &label), t_row) in probs.iter().zip(labels).zip(teacher) {
        let y = label as usize;
        ce -= row[y].max(1e-12).ln();
        let best = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if best == y {
            acc += 1;
        }
        kl += kl_divergence(t_row, row).expect("teacher KL");
        tv += tv_distance(t_row, row).expect("teacher TV");
        // The per-student dark-knowledge row: the two-distribution JSD between
        // the soft target and this student.  `js_dark_knowledge_gap` is
        // `H(mean) − mean H(member)`, which for two distributions is exactly
        // `JS(teacher ‖ student)`, so the same function serves both tables.
        jsd += js_dark_knowledge_gap(&[t_row.clone(), row.clone()]).expect("teacher JSD");
    }
    let nf = n as f64;
    let labels_usize: Vec<usize> = labels.iter().map(|&y| y as usize).collect();
    let (ece, mce) = ece_multiclass(probs, &labels_usize).expect("ece");
    Scores {
        ce: ce / nf,
        brier: brier_multiclass(probs, &labels_usize).expect("brier"),
        ece,
        mce,
        acc: acc as f64 / nf,
        kl: kl / nf,
        tv: tv / nf,
        jsd: jsd / nf,
    }
}

/// Pinsker slack `tv / √(kl/2)`, which the sharp one-sided Pinsker inequality
/// (`tvFin_le_sqrt_half_kl`) requires to be `≤ 1`.
fn pinsker_ratio(s: &Scores) -> f64 {
    if s.kl <= 0.0 {
        0.0
    } else {
        s.tv / (s.kl / 2.0).sqrt()
    }
}

fn probs(table: &EmbeddingTable, theta: &[f32], hidden: &[usize], split: Split) -> Vec<Vec<f64>> {
    let flat = predict_proba_mlp(table, theta, hidden, split).expect("probs");
    let c = table.classes();
    flat.chunks(c)
        .map(|r| r.iter().map(|&v| f64::from(v)).collect())
        .collect()
}

fn member_mean(probs: &[Vec<Vec<f64>>], weights: &[f64]) -> Vec<Vec<f64>> {
    let rows = probs[0].len();
    let c = probs[0][0].len();
    let mut out = vec![vec![0.0; c]; rows];
    for (member, &w) in probs.iter().zip(weights) {
        for (o, m) in out.iter_mut().zip(member) {
            for (a, v) in o.iter_mut().zip(m) {
                *a += w * v;
            }
        }
    }
    out
}

/// Mean Jensen–Shannon dark-knowledge gap of an ensemble, row by row.
fn mean_jsd(members: &[Vec<Vec<f64>>]) -> f64 {
    let rows = members[0].len();
    let mut total = 0.0;
    for r in 0..rows {
        let row: Vec<Vec<f64>> = members.iter().map(|m| m[r].clone()).collect();
        total += js_dark_knowledge_gap(&row).expect("jsd");
    }
    total / rows as f64
}

/// Row-major `Vec<Vec<f64>>` → flat `Vec<f32>` in class order.
fn flatten_probs(rows: &[Vec<f64>]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * rows.first().map_or(0, |r| r.len()));
    for row in rows {
        out.extend(row.iter().map(|&v| v as f32));
    }
    out
}

// ---------------------------------------------------------------------------
// The embedding-scale sampling arms (`point-fit`, `satisficing-hitrun`).
// ---------------------------------------------------------------------------

/// `MlpHeadPotential` as an [`EnergyTarget`]: `U(θ) = λ·n·mean_loss(θ)` with
/// `λ = 1`, and the gradient scaled the same way.  The head implements
/// `Potential` (a *mean* loss over `n_terms` rows) because its optimizer path is
/// tensor-based; this adapter is the bridge the samplers need, and it keeps the
/// sum-vs-mean convention explicit so the slice sampler and the classifier's
/// own `mean_loss` cannot silently describe different potentials.
struct HeadEnergy<'a> {
    pot: &'a MlpHeadPotential,
    dim: usize,
    scale: f64,
}

impl<'a> HeadEnergy<'a> {
    fn new(pot: &'a MlpHeadPotential) -> Self {
        Self {
            pot,
            dim: pot.flat_size(),
            scale: pot.n_terms() as f64,
        }
    }

    fn tensor(&self, theta: &[f32]) -> Option<Tensor> {
        if theta.len() != self.dim {
            return None;
        }
        Tensor::from_vec(theta.to_vec(), self.dim, pcnl::device::stage_device()).ok()
    }
}

impl EnergyTarget for HeadEnergy<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    /// Forward-only: one pass, no graph.  This is the path every slice
    /// evaluation of the hit-and-run arm takes.
    fn energy(&self, theta: &[f32]) -> Option<f64> {
        let t = self.tensor(theta)?;
        let mean = self.pot.mean_loss(&t);
        if !mean.is_finite() {
            return None;
        }
        let u = self.scale * mean;
        u.is_finite().then_some(u)
    }

    fn energy_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        let t = self.tensor(theta)?;
        let mean = self.pot.mean_loss(&t);
        if !mean.is_finite() {
            return None;
        }
        let grad = self.pot.mean_grad(&t)?;
        let grad = (grad * self.scale).ok()?.to_vec1::<f32>().ok()?;
        Some((self.scale * mean, grad))
    }
}

// ---------------------------------------------------------------------------
// `calib` campaign.
// ---------------------------------------------------------------------------

/// `fixture → campaign → split → arm → metric`.
type Agg = BTreeMap<
    (
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    ),
    Vec<f64>,
>;

fn record(
    agg: &mut Agg,
    fixture: &'static str,
    campaign: &'static str,
    split: &'static str,
    arm: &'static str,
    s: &Scores,
) {
    for (metric, value) in METRICS.iter().zip(s.values()) {
        agg.entry((fixture, campaign, split, arm, metric))
            .or_default()
            .push(value);
    }
}

/// One scored arm's identity in a printed row: the campaign's row prefix, the
/// fixture, the campaign, the split and the arm name. Grouped so the call site
/// names what each string is instead of relying on eight positions.
struct Arm<'a> {
    prefix: &'a str,
    fixture: &'a str,
    campaign: &'a str,
    split: &'a str,
    arm: &'a str,
}

fn print_arm(label: &Arm, family: u64, params: usize, s: &Scores) {
    let Arm {
        prefix,
        fixture,
        campaign,
        split,
        arm,
    } = *label;
    println!(
        "{prefix}=arm fixture={fixture} campaign={campaign} family={family} split={split} arm={arm} params={params} ce={:.6} brier={:.6} ece={:.6} mce={:.6} acc={:.6} kl_teacher={:.6} tv_teacher={:.6} jsd_teacher={:.6} pinsker={:.6}",
        s.ce,
        s.brier,
        s.ece,
        s.mce,
        s.acc,
        s.kl,
        s.tv,
        s.jsd,
        pinsker_ratio(s)
    );
}

fn run_calib() {
    let dev = pcnl::device::stage_device();
    println!(
        "r15_2=protocol hidden=32,16 members={MEMBERS} seeds={} adam_steps={ADAM_STEPS} lr={ADAM_LR} cal_per_class={CAL_PER_CLASS} cal_label_noise={CAL_LABEL_NOISE} swa_last={SWA_LAST} importance_temperature={IMPORTANCE_TEMPERATURE} held_out_class={HELD_OUT_CLASS}",
        SEED_FAMILIES.len()
    );
    println!(
        "r15_2=embedding_protocol prior_sd={HEAD_PRIOR_SD} tau_factor={TAU_FACTOR} sat_kappa={SAT_KAPPA} sat_alpha={SAT_ALPHA} sat_delta={SAT_DELTA} hitrun_moves={HITRUN_MOVES} hitrun_burn={HITRUN_BURN} hitrun_thin={HITRUN_THIN} hitrun_draws={HITRUN_DRAWS} hitrun_width={HITRUN_WIDTH} warm_steps={WARM_STEPS} warm_lr={WARM_LR}"
    );
    let mut agg: Agg = BTreeMap::new();

    for (fixture_name, path) in FIXTURES {
        let table = EmbeddingTable::load(std::path::Path::new(path)).expect("fixture");
        let dim = table.dim();
        let classes = table.classes();
        let x_train = table.x(Split::Train).to_vec();
        let y_train = table.y(Split::Train).to_vec();
        let x_test = table.x(Split::Test).to_vec();
        let y_test = table.y(Split::Test).to_vec();

        // Every row with its label, so both campaigns are subsets of one ladder.
        let mut ladder: Vec<(Vec<f32>, u32, bool)> = Vec::new();
        for i in 0..y_train.len() {
            ladder.push((x_train[i * dim..(i + 1) * dim].to_vec(), y_train[i], false));
        }
        for i in 0..y_test.len() {
            ladder.push((x_test[i * dim..(i + 1) * dim].to_vec(), y_test[i], true));
        }

        for campaign in ["id", "ood"] {
            let ood_campaign = campaign == "ood";
            let fit_rows: Vec<(Vec<f32>, u32, bool)> = ladder
                .iter()
                .filter(|r| !r.2 && (!ood_campaign || r.1 != HELD_OUT_CLASS))
                .cloned()
                .collect();
            let id_rows: Vec<(Vec<f32>, u32, bool)> = ladder
                .iter()
                .filter(|r| r.2 && (!ood_campaign || r.1 != HELD_OUT_CLASS))
                .cloned()
                .collect();
            // The OOD split is every class-3 row, train and test alike: none of
            // them was in any fit pool, and R15.1's declared holdout used the
            // same 90 rows.
            let ood_rows: Vec<(Vec<f32>, u32, bool)> = ladder
                .iter()
                .filter(|r| r.1 == HELD_OUT_CLASS)
                .cloned()
                .collect();

            // One table per eval split, sharing the campaign's fit rows; eval
            // rows are always placed on the table's test side.
            let build = |eval_rows: &[(Vec<f32>, u32, bool)]| -> EmbeddingTable {
                let mut rows: Vec<(Vec<f32>, u32, bool)> =
                    fit_rows.iter().map(|r| (r.0.clone(), r.1, false)).collect();
                rows.extend(eval_rows.iter().map(|r| (r.0.clone(), r.1, true)));
                EmbeddingTable::from_rows(dim, classes, &rows).expect("campaign table")
            };
            let id_table = build(&id_rows);
            let ood_table = if ood_campaign {
                Some(build(&ood_rows))
            } else {
                None
            };

            let mut fit_rows_total = 0usize;
            let mut flipped_total = 0usize;
            for &family in &SEED_FAMILIES {
                let (fit_tbl, cal_noisy, flipped) = id_table
                    .calibration_split(CAL_PER_CLASS, family, CAL_LABEL_NOISE)
                    .expect("calibration split");
                let (_, cal_clean, _) = id_table
                    .calibration_split(CAL_PER_CLASS, family, 0.0)
                    .expect("clean calibration split");
                fit_rows_total = fit_tbl.n_train();
                flipped_total = flipped;

                let size = MlpHeadPotential::new(&fit_tbl, &HIDDEN)
                    .expect("head")
                    .flat_size();
                let init = |seed: u64| init_head(size, seed, 0.08);

                let nll_pot =
                    MlpHeadPotential::new_with_loss(&fit_tbl, &HIDDEN, LossKind::Nll).expect("nll");
                let brier_pot = MlpHeadPotential::new_with_loss(&fit_tbl, &HIDDEN, LossKind::Brier)
                    .expect("brier");
                let cal_pot = CalibratedMlpPotential::new(&fit_tbl, &cal_noisy, &HIDDEN)
                    .expect("calibrated head");

                // Teacher: seeded NLL ensemble on the fit rows.
                let mut teacher_thetas: Vec<Vec<f32>> = Vec::new();
                let mut teacher_losses: Vec<f64> = Vec::new();
                for k in 0..MEMBERS as u64 {
                    let fit = fit_potential(
                        &nll_pot,
                        size,
                        init(family + 11 * k),
                        ADAM_STEPS,
                        ADAM_LR,
                        None,
                    );
                    teacher_losses.push(*fit.trace.last().unwrap_or(&f64::NAN));
                    teacher_thetas.push(fit.theta);
                }
                let uniform = vec![1.0 / MEMBERS as f64; MEMBERS];
                let train_probs: Vec<Vec<Vec<f64>>> = teacher_thetas
                    .iter()
                    .map(|w| probs(&fit_tbl, w, &HIDDEN, Split::Train))
                    .collect();
                let teacher_fit = member_mean(&train_probs, &uniform);
                let id_members: Vec<Vec<Vec<f64>>> = teacher_thetas
                    .iter()
                    .map(|w| probs(&id_table, w, &HIDDEN, Split::Test))
                    .collect();
                let id_teacher = member_mean(&id_members, &uniform);
                let ood_members = ood_table.as_ref().map(|t| {
                    teacher_thetas
                        .iter()
                        .map(|w| probs(t, w, &HIDDEN, Split::Test))
                        .collect::<Vec<_>>()
                });
                let ood_teacher = ood_members.as_ref().map(|m| member_mean(m, &uniform));

                // Teacher (ensemble) reference per split.
                let ensemble_id = score_rows(&id_teacher, id_table.y(Split::Test), &id_teacher);
                println!(
                    "r15_2=teacher fixture={fixture_name} campaign={campaign} family={family} split=id members={MEMBERS} ce={:.6} brier={:.6} ece={:.6} acc={:.6} jsd={:.6}",
                    ensemble_id.ce,
                    ensemble_id.brier,
                    ensemble_id.ece,
                    ensemble_id.acc,
                    mean_jsd(&id_members)
                );
                record(
                    &mut agg,
                    fixture_name,
                    campaign,
                    "id",
                    "ensemble",
                    &ensemble_id,
                );
                if let (Some(table), Some(tp), Some(members)) = (
                    ood_table.as_ref(),
                    ood_teacher.as_ref(),
                    ood_members.as_ref(),
                ) {
                    let s = score_rows(tp, table.y(Split::Test), tp);
                    println!(
                        "r15_2=teacher fixture={fixture_name} campaign={campaign} family={family} split=ood members={MEMBERS} ce={:.6} brier={:.6} ece={:.6} acc={:.6} jsd={:.6}",
                        s.ce,
                        s.brier,
                        s.ece,
                        s.acc,
                        mean_jsd(members)
                    );
                    record(&mut agg, fixture_name, campaign, "ood", "ensemble", &s);
                }

                // --- trained arms -----------------------------------------
                let mut arms: Vec<(&'static str, Vec<f32>)> = Vec::new();
                let nll_fit = fit_potential(&nll_pot, size, init(777), ADAM_STEPS, ADAM_LR, None);
                arms.push(("label-nll", nll_fit.theta.clone()));
                arms.push((
                    "label-brier",
                    fit_potential(&brier_pot, size, init(777), ADAM_STEPS, ADAM_LR, None).theta,
                ));

                let swa_fit = fit_potential(
                    &nll_pot,
                    size,
                    init(777),
                    ADAM_STEPS,
                    ADAM_LR,
                    Some(SWA_SNAPSHOT_FROM),
                );
                let tail_start = swa_fit.snapshots.len().saturating_sub(SWA_LAST);
                let tail = &swa_fit.snapshots[tail_start..];
                let swa_theta = if tail.len() >= 2 {
                    batch_average(tail).expect("swa average")
                } else {
                    swa_fit.theta.clone()
                };
                // Diagnostics: straight-line barrier between the final iterate
                // and the averaged weights, and the gap between the averaged
                // weights' output and the average of the snapshots' outputs.
                let barrier_loss = |w: &[f32]| {
                    let t = Tensor::from_vec(w.to_vec(), size, &dev).expect("barrier theta");
                    nll_pot.mean_loss(&t)
                };
                let path = straight_line_barrier(&swa_fit.theta, &swa_theta, 5, barrier_loss)
                    .expect("barrier path");
                let barrier = barrier_height(&path).unwrap_or(f64::NAN);
                let snap_rows = id_table.y(Split::Test).len();
                let snap_probs: Vec<Vec<Vec<f64>>> = tail
                    .iter()
                    .map(|w| probs(&id_table, w, &HIDDEN, Split::Test))
                    .collect();
                let snap_mean: Vec<Vec<f64>> = (0..snap_rows)
                    .map(|r| {
                        let row: Vec<Vec<f64>> = snap_probs.iter().map(|m| m[r].clone()).collect();
                        output_average(&row).expect("output average")
                    })
                    .collect();
                let swa_id = probs(&id_table, &swa_theta, &HIDDEN, Split::Test);
                let gap = if snap_probs.is_empty() {
                    f64::NAN
                } else {
                    swa_id
                        .iter()
                        .zip(&snap_mean)
                        .map(|(a, b)| tv_distance(a, b).expect("tv"))
                        .sum::<f64>()
                        / snap_rows.max(1) as f64
                };
                println!(
                    "r15_2=swa fixture={fixture_name} campaign={campaign} family={family} barrier={barrier:.6} weight_output_tv={gap:.6} snapshots={}",
                    swa_fit.snapshots.len()
                );
                arms.push(("label-swa", swa_theta));

                arms.push((
                    "cal-split",
                    fit_potential(&cal_pot, size, init(777), ADAM_STEPS, ADAM_LR, None).theta,
                ));

                let kl_pot = KlHeadPotential::new(&fit_tbl, &HIDDEN, &flatten_probs(&teacher_fit))
                    .expect("kl head");
                arms.push((
                    "kl-distill",
                    fit_potential(&kl_pot, size, init(777), ADAM_STEPS, ADAM_LR, None).theta,
                ));

                // --- embedding-scale sampling arms ----------------------
                // Same head, same fit rows, same budget; the only new inputs
                // are the declared prior sd and the satisficing ceiling.
                let head_energy = HeadEnergy::new(&nll_pot);
                let prior_c = vec![HEAD_PRIOR_SD * HEAD_PRIOR_SD; size];
                let label_loss = head_energy.energy(&nll_fit.theta).unwrap_or(f64::NAN);
                let tau = TAU_FACTOR * label_loss;

                // `point-fit`: Adam on the *sampled* potential, i.e. the MAP
                // fit, not the unpenalised MLE `label-nll` converges to.
                let (map_theta, map_trace) =
                    adam_fit_energy(&head_energy, &prior_c, init(777), ADAM_STEPS, ADAM_LR);
                println!(
                    "r15_2=point_fit fixture={fixture_name} campaign={campaign} family={family} prior_sd={HEAD_PRIOR_SD} tau={tau:.6} label_loss={label_loss:.6} map_energy={:.6} init_energy={:.6} steps={}",
                    map_trace.last().copied().unwrap_or(f64::NAN),
                    map_trace.first().copied().unwrap_or(f64::NAN),
                    map_trace.len()
                );
                arms.push(("point-fit", map_theta));

                // `satisficing-hitrun`: knee-stopped warm start, then exact
                // hit-and-run slice moves on `Φ_{τ,κ,α}`; score the last draw
                // that is inside `{L ≤ τ}` (falling back to the final state).
                let sat_cfg = SatisficingConfig {
                    tau,
                    kappa: SAT_KAPPA,
                    alpha: SAT_ALPHA,
                    delta: SAT_DELTA,
                    hinge: Hinge::Huberized,
                };
                let warm_cfg = WarmEntryConfig {
                    max_steps: WARM_STEPS,
                    lr: WARM_LR,
                    tau,
                    knee: KneeRule::default(),
                };
                let hit_cfg = HitRunConfig {
                    moves: HITRUN_MOVES,
                    burn: HITRUN_BURN,
                    thin: HITRUN_THIN,
                    draws: HITRUN_DRAWS,
                    width: HITRUN_WIDTH,
                    max_expand: 32,
                    max_shrink: 64,
                };
                let sat = Satisficing::new(&head_energy, sat_cfg, "categorical-nll", "sum")
                    .expect("satisficing config");
                let warm = warm_entry(&sat, &init(777), warm_cfg).expect("warm entry");
                let chain = run_hit_and_run(&sat, &prior_c, hit_cfg, warm.theta, family + 900)
                    .expect("hit-and-run chain");
                let chosen = chain
                    .draws
                    .iter()
                    .rev()
                    .find(|d| sat.loss(d).is_some_and(|l| l <= tau))
                    .cloned()
                    .unwrap_or_else(|| chain.theta.clone());
                let chosen_loss = sat.loss(&chosen).unwrap_or(f64::NAN);
                let in_region = chain
                    .draws
                    .iter()
                    .filter(|d| sat.loss(d).is_some_and(|l| l <= tau))
                    .count();
                println!(
                    "r15_2=hitrun fixture={fixture_name} campaign={campaign} family={family} tau={tau:.6} moves={HITRUN_MOVES} accepted={} evals={} draws={} in_region={in_region} warm_steps={} warm_phi={:.6} draw_loss={chosen_loss:.6}",
                    chain.accepted,
                    chain.grad_evals,
                    chain.draws.len(),
                    warm.steps,
                    warm.trace.last().copied().unwrap_or(f64::NAN)
                );
                arms.push(("satisficing-hitrun", chosen));

                // Temperature scaling on the clean held-out rows.
                let cal_logits = rows2(
                    &mlp_logits(&cal_clean, &nll_fit.theta, &HIDDEN, Split::Train)
                        .expect("cal logits"),
                );
                let cal_labels: Vec<usize> = cal_clean
                    .y(Split::Train)
                    .iter()
                    .map(|&y| y as usize)
                    .collect();
                let nll_at_one = temperature_nll(&cal_logits, &cal_labels, 1.0).unwrap_or(f64::NAN);
                let (temperature, dev_nll) =
                    fit_temperature(&cal_logits, &cal_labels).unwrap_or((1.0, f64::NAN));
                println!(
                    "r15_2=temperature fixture={fixture_name} campaign={campaign} family={family} T={temperature:.6} dev_nll={dev_nll:.6} dev_nll_at_one={nll_at_one:.6} rows={}",
                    cal_labels.len()
                );

                // S10 importance weights over the teacher members.
                let iw = seed_importance_weights(&teacher_losses, IMPORTANCE_TEMPERATURE)
                    .expect("importance weights");
                let ess = kish_ess(&iw).expect("kish ess");
                println!(
                    "r15_2=importance fixture={fixture_name} campaign={campaign} family={family} kish_ess={ess:.4} weights={:?}",
                    iw.iter()
                        .map(|w| (w * 1e4).round() / 1e4)
                        .collect::<Vec<_>>()
                );
                let iw_id = member_mean(&id_members, &iw);
                let iw_ood = ood_members.as_ref().map(|m| member_mean(m, &iw));

                for (name, theta) in &arms {
                    let id_p = probs(&id_table, theta, &HIDDEN, Split::Test);
                    let s = score_rows(&id_p, id_table.y(Split::Test), &id_teacher);
                    print_arm(
                        &Arm {
                            prefix: "r15_2",
                            fixture: fixture_name,
                            campaign,
                            split: "id",
                            arm: name,
                        },
                        family,
                        size,
                        &s,
                    );
                    record(&mut agg, fixture_name, campaign, "id", name, &s);
                    if let (Some(table), Some(tp)) = (ood_table.as_ref(), ood_teacher.as_ref()) {
                        let od = probs(table, theta, &HIDDEN, Split::Test);
                        let s = score_rows(&od, table.y(Split::Test), tp);
                        print_arm(
                            &Arm {
                                prefix: "r15_2",
                                fixture: fixture_name,
                                campaign,
                                split: "ood",
                                arm: name,
                            },
                            family,
                            size,
                            &s,
                        );
                        record(&mut agg, fixture_name, campaign, "ood", name, &s);
                    }
                }

                // S10 comparator, evaluated only.
                let s = score_rows(&iw_id, id_table.y(Split::Test), &id_teacher);
                print_arm(
                    &Arm {
                        prefix: "r15_2",
                        fixture: fixture_name,
                        campaign,
                        split: "id",
                        arm: "importance-knee",
                    },
                    family,
                    size,
                    &s,
                );
                record(
                    &mut agg,
                    fixture_name,
                    campaign,
                    "id",
                    "importance-knee",
                    &s,
                );
                if let (Some(table), Some(tp), Some(p)) =
                    (ood_table.as_ref(), ood_teacher.as_ref(), iw_ood.as_ref())
                {
                    let s = score_rows(p, table.y(Split::Test), tp);
                    print_arm(
                        &Arm {
                            prefix: "r15_2",
                            fixture: fixture_name,
                            campaign,
                            split: "ood",
                            arm: "importance-knee",
                        },
                        family,
                        size,
                        &s,
                    );
                    record(
                        &mut agg,
                        fixture_name,
                        campaign,
                        "ood",
                        "importance-knee",
                        &s,
                    );
                }

                // `temp-scaled` is the label-nll head with the fitted temperature.
                let scaled = |table: &EmbeddingTable| -> Vec<Vec<f64>> {
                    rows2(
                        &mlp_logits(table, &nll_fit.theta, &HIDDEN, Split::Test)
                            .expect("scaled logits"),
                    )
                    .iter()
                    .map(|row| temperature_probs(row, temperature).expect("temperature probs"))
                    .collect()
                };
                let s = score_rows(&scaled(&id_table), id_table.y(Split::Test), &id_teacher);
                print_arm(
                    &Arm {
                        prefix: "r15_2",
                        fixture: fixture_name,
                        campaign,
                        split: "id",
                        arm: "temp-scaled",
                    },
                    family,
                    size,
                    &s,
                );
                record(&mut agg, fixture_name, campaign, "id", "temp-scaled", &s);
                if let (Some(table), Some(tp)) = (ood_table.as_ref(), ood_teacher.as_ref()) {
                    let s = score_rows(&scaled(table), table.y(Split::Test), tp);
                    print_arm(
                        &Arm {
                            prefix: "r15_2",
                            fixture: fixture_name,
                            campaign,
                            split: "ood",
                            arm: "temp-scaled",
                        },
                        family,
                        size,
                        &s,
                    );
                    record(&mut agg, fixture_name, campaign, "ood", "temp-scaled", &s);
                }
            }

            println!(
                "r15_2=campaign fixture={fixture_name} campaign={campaign} fit_rows={fit_rows_total} id_rows={} ood_rows={} flipped={flipped_total} held_out_class={}",
                id_rows.len(),
                if ood_campaign { ood_rows.len() } else { 0 },
                if ood_campaign {
                    HELD_OUT_CLASS.to_string()
                } else {
                    "none".into()
                }
            );
        }
    }

    for ((fixture, campaign, split, arm, metric), values) in &agg {
        let (mean, se) = mean_se(values);
        println!(
            "r15_2=aggregate fixture={fixture} campaign={campaign} split={split} arm={arm} metric={metric} n={} mean={mean:.6} se_across_seeds={se:.6}",
            values.len()
        );
    }
    println!("runtime_ok");
}

// ---------------------------------------------------------------------------
// `cosine` campaign: standard vs cosine students distilled from one teacher.
// ---------------------------------------------------------------------------

/// Tokens/labels of an explicit `(a, b)` pair list: `[BOS, a+1, b+1]` and
/// `task.label(a, b, k) + 1`, the same encoding `task::materialize` uses.
fn pairs_dataset(task: Task, k: usize, pairs: &[(usize, usize)]) -> Dataset {
    let mut xs = Vec::with_capacity(pairs.len() * 3);
    let mut ys = Vec::with_capacity(pairs.len());
    for &(a, b) in pairs {
        xs.push(0u32);
        xs.push(a as u32 + 1);
        xs.push(b as u32 + 1);
        ys.push(task.label(a, b, k) as u32 + 1);
    }
    let n = pairs.len();
    let x = Tensor::from_vec(xs, (n, 3), pcnl::device::stage_device()).expect("pair tokens");
    let y = Tensor::from_vec(ys, n, pcnl::device::stage_device()).expect("pair labels");
    Dataset {
        k,
        train_x: x.clone(),
        train_y: y.clone(),
        test_x: x,
        test_y: y,
    }
}

/// The training and held-out halves of a seeded pair split.
type SplitPairs = (Vec<(usize, usize)>, Vec<(usize, usize)>);

/// A seeded split of the `k × k` input grid into training and held-out pairs.
fn grid_split(k: usize, seed: u64, train_fraction: f64) -> SplitPairs {
    let mut pairs: Vec<(usize, usize)> = (0..k).flat_map(|a| (0..k).map(move |b| (a, b))).collect();
    let mut state = seed ^ 0x9e37_79b9;
    for i in (1..pairs.len()).rev() {
        let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
        pairs.swap(i, j);
    }
    let n_train = ((pairs.len() as f64) * train_fraction).round() as usize;
    let n_train = n_train.clamp(1, pairs.len() - 1);
    let (train, held) = pairs.split_at(n_train);
    (train.to_vec(), held.to_vec())
}

fn run_cosine() {
    let shapes = Shapes {
        vocab: COSINE_K + 2,
        d: 16,
        ff: 32,
        layers: 1,
    };
    let task = Task::A;
    println!(
        "r15_2_cos=protocol task={} shapes=vocab{}-d{}-ff{}-layers{} params={} k={COSINE_K} grid={} train_fraction={COSINE_TRAIN_FRACTION} steps={COSINE_STEPS} lr={COSINE_LR} seeds={} variants=Standard,Cosine",
        task.formula(COSINE_K),
        shapes.vocab,
        shapes.d,
        shapes.ff,
        shapes.layers,
        shapes.flat_size(),
        COSINE_K * COSINE_K,
        SEED_FAMILIES.len()
    );

    let mut agg: BTreeMap<(&'static str, &'static str, &'static str), Vec<f64>> = BTreeMap::new();
    for &family in &SEED_FAMILIES {
        // Fit on a seeded 70 % of the pair grid; `id` scores those pairs and
        // `ood` scores the 30 % the students never saw.
        let (train_pairs, held_pairs) = grid_split(COSINE_K, family, COSINE_TRAIN_FRACTION);
        let data = pairs_dataset(task, COSINE_K, &train_pairs);
        let ood_data = pairs_dataset(task, COSINE_K, &held_pairs);
        println!(
            "r15_2_cos=split family={family} train_pairs={} ood_pairs={}",
            train_pairs.len(),
            held_pairs.len()
        );
        let teacher = task_adam(
            &data,
            &shapes,
            Variant::Standard,
            init_flat(&shapes, 0.5, family),
            COSINE_STEPS,
            COSINE_LR,
        )
        .0;

        // Soft targets on the fit inputs (the distillation pool).
        let teacher_train = forward(&teacher, &shapes, Variant::Standard, &data.train_x)
            .and_then(|l| candle_nn::ops::softmax(&l, D::Minus1))
            .expect("teacher train probs")
            .detach();

        let mut students: Vec<(&'static str, Variant, Vec<f32>)> = Vec::new();
        for (name, variant) in [("Standard", Variant::Standard), ("Cosine", Variant::Cosine)] {
            let theta = adam_graph(
                flat(&init_flat(&shapes, 0.5, family + 7)),
                COSINE_STEPS,
                COSINE_LR,
                |th| {
                    let logits = forward(th, &shapes, variant, &data.train_x)?;
                    let log_p = candle_nn::ops::softmax(&logits, D::Minus1)?.log()?;
                    log_p
                        .broadcast_mul(&teacher_train)?
                        .sum(D::Minus1)?
                        .mean_all()?
                        .affine(-1.0, 0.0)
                },
            );
            students.push((name, variant, theta));
        }

        for (split, x, y) in [
            ("id", &data.train_x, &data.train_y),
            ("ood", &ood_data.train_x, &ood_data.train_y),
        ] {
            let tp = forward(&teacher, &shapes, Variant::Standard, x)
                .and_then(|l| candle_nn::ops::softmax(&l, D::Minus1))
                .expect("teacher eval probs")
                .detach();
            let tp_rows = tp.to_vec2::<f32>().expect("teacher rows");
            let mut rows: Vec<(&'static str, Variant, Tensor)> =
                vec![("Teacher", Variant::Standard, teacher.clone())];
            for (name, variant, theta) in &students {
                rows.push((
                    name,
                    *variant,
                    Tensor::from_vec(theta.clone(), theta.len(), pcnl::device::stage_device())
                        .expect("student"),
                ));
            }
            for (name, variant, theta) in rows {
                let logits = forward(&theta, &shapes, variant, x).expect("eval logits");
                let p = candle_nn::ops::softmax(&logits, D::Minus1).expect("eval probs");
                let prows = p.to_vec2::<f32>().expect("prob rows");
                let labels = y.to_vec1::<u32>().expect("labels");
                let mut ce = 0.0;
                let mut acc = 0usize;
                let mut kl = 0.0;
                let mut tv = 0.0;
                let mut jsd = 0.0;
                for ((row, &label), t_row) in prows.iter().zip(&labels).zip(&tp_rows) {
                    let label = label as usize;
                    ce -= (row[label].max(1e-12) as f64).ln();
                    let best = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    if best == label {
                        acc += 1;
                    }
                    let srow: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
                    let trow: Vec<f64> = t_row.iter().map(|&v| f64::from(v)).collect();
                    kl += kl_divergence(&trow, &srow).expect("kl");
                    tv += tv_distance(&trow, &srow).expect("tv");
                    jsd += js_dark_knowledge_gap(&[trow, srow]).expect("jsd");
                }
                let n = prows.len() as f64;
                let (ce, acc, kl, tv, jsd) = (ce / n, acc as f64 / n, kl / n, tv / n, jsd / n);
                let pinsker = if kl > 0.0 {
                    tv / (kl / 2.0).sqrt()
                } else {
                    0.0
                };
                println!(
                    "r15_2_cos=arm family={family} variant={name} split={split} ce={ce:.6} acc={acc:.6} kl_teacher={kl:.6} tv_teacher={tv:.6} jsd_teacher={jsd:.6} pinsker={pinsker:.6}"
                );
                for (metric, value) in [
                    ("ce", ce),
                    ("acc", acc),
                    ("kl_teacher", kl),
                    ("tv_teacher", tv),
                    ("jsd_teacher", jsd),
                ] {
                    agg.entry((split, name, metric)).or_default().push(value);
                }
            }
        }
    }

    for ((split, variant, metric), values) in &agg {
        let (mean, se) = mean_se(values);
        println!(
            "r15_2_cos=aggregate split={split} variant={variant} metric={metric} mean={mean:.6} se_across_seeds={se:.6}"
        );
    }
    println!("runtime_ok");
}

fn main() {
    let campaign = std::env::args().nth(1).unwrap_or_default();
    match campaign.as_str() {
        "" | "calib" => run_calib(),
        "cosine" => run_cosine(),
        other => {
            eprintln!(
                "r15_categorical_kl: unknown campaign '{other}' (expected no argument or 'cosine')"
            );
            std::process::exit(2);
        }
    }
}
