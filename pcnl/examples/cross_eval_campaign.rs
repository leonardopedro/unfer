//! Stage 7 of `pcnl/RESEARCH_PLAN.md` — cross-evaluation and calibrated
//! decisions, declared 2026-12-12h.
//!
//! Each of the three members is an MLP head trained on the fit rows (the Stage 0
//! family). An answer is a class label sampled from a member's predictive, so
//! "correct" is a random event and the proposer's own probability for the answer
//! it gave is the self-signal the evaluator must beat. The evaluator reads only
//! `[x, one_hot(answer)]` — never the proposer's identity or logits — and is
//! trained on answers proposed by the **other** members. `Evaluator::fit_cross`
//! refuses a self-pair by name, which is clause G9b.
//!
//! Reported per family: off-diagonal ECE and NLL of the cross-evaluator against
//! the proposer's own probability, the paired per-row $\Delta$NLL, the joint
//! "two or more correct" Brier score against the independence product and the
//! base rate, the fitted dependence weight and the coherence violations. The RL
//! arm (REINFORCE on the realized decision reward) is the declared comparator
//! against the proper-score fit (G9d), and the leak ablation (self-pairs
//! allowed) is a diagnostic (G9e), never a shipped arm.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example cross_eval_campaign
//! ```

use std::fs::File;
use std::io::Write;

use candle_core::{Device, Tensor};
use pcnl::ensemble_diag::reliability;
use pcnl::evaluate::{
    Calibrator, Evaluator, IdentityItem, IdentityPreference, PairMask, Preference, PreferenceItem,
    auc, check_pair, coherent, fit_dependence, joint_at_least_two, measured_pair_moment,
    pair_features, safe_logit, select_by_correlation,
};
/// Stage 7j's five declared thresholds; nothing outside this table is reported.
const TAUS: [f64; 5] = [0.5, 0.7, 0.8, 0.9, 0.95];

use pcnl::normalize::NormGrad;
use pcnl::quantize::{
    QuantSpec, codebook_bits, frobenius, quantize, quantize_angular, quantize_codebook,
    restore_radius,
};
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};

const HIDDEN: [usize; 1] = [32];
const MEMBER_STEPS: usize = 300;
const LR: f64 = 0.02;
const INIT_STD: f64 = 0.3;
const FAMILIES: [u64; 3] = [101, 202, 303];
const MEMBERS: usize = 3;
const SPLIT_SEED: u64 = 2201;
const FIT_DRAWS: usize = 4;
const GATE_SETS: usize = 8;
const EVAL_STEPS: usize = 300;
const EVAL_LR: f64 = 0.5;
const RL_STEPS: usize = 300;
const RL_LR: f64 = 0.2;
// Stage 7c: the 7b arms' own fit budget, after the unstandardised coordinate
// overshot the convex objective at lr 0.5 (recorded as void in the plan).
const BELIEF_STEPS: usize = 2000;
const BELIEF_LR: f64 = 0.05;
// Stage 13 (declared 2026-12-13e): Stage 6's measured weak-base pair — a base that
// misses fit rows, and a member that does not repair them.
const WEAK_BASE_STEPS: usize = 2;
const WEAK_MEMBER_STEPS: usize = 10;
// Stage 14 (declared 2026-12-13f): no member refinement — the three 2-step bases are
// the members, so they cannot interpolate the fit rows.
const NONFIT_MEMBER_STEPS: usize = 0;
// Stage 18 (declared 2026-12-13i): the same arm at four member budgets, so the content
// map's gain can be read as the members themselves get stronger.
const SWEEP_BASE_STEPS: [usize; 4] = [2, 8, 20, 40];
// Stage 19 (declared 2026-12-13j): the number of disjoint groups the fit rows are cut
// into, so each member sees `1 / parts` of them at the fixed `MEMBER_STEPS` budget.
const OVERLAP_PARTS: [usize; 3] = [3, 2, 1];
// Stage 20 (declared 2026-12-13k): the serving cell of Stage 19's `parts=3` members. `bits
// == 0` is the fp32 control; the whole flat parameter vector is one tensor, biases included.
const QUANT_BLOCK: usize = 32;
const QUANT_CELLS: [(&str, u8, bool); 3] = [
    ("fp32", 0, false),
    ("int4", 4, false),
    ("int4+radius", 4, true),
];
// Stage 21 (declared 2026-12-13l): the two cells scored on one shared item set. One
// training pass serves both; only the weights differ, never the items.
const PAIRED_CELLS: [(&str, u8); 2] = [("fp32", 0), ("int4", 4)];
// Stage 24 (declared 2026-12-13o): the distilled student's Adam budget. The first entry is
// Stage 23's budget, so that arm is reproduced exactly; the second asks whether a student
// trained closer to its teachers can see the served-teacher gap.
const DISTILL_STEPS: [usize; 2] = [MEMBER_STEPS, 1200];
// Stage 26 (declared 2026-12-13q): the soft-target student's Adam budget. The first entry is
// Stage 25's budget, so that arm is reproduced exactly; the sweep asks whether the student
// reaches its own optimum, and whether the paired comparison then reaches the teacher gap.
const SOFT_STEPS: [usize; 3] = [MEMBER_STEPS, 1200, 4000];
// Stage 27 (declared 2026-12-13r): the learned codebook. `32` consecutive weights per
// codeword index, `4` bits (16 words), one `f32` radius per block; biases stay fp32.
const CB_BLOCK: usize = 32;
const CB_BITS: u8 = 4;

fn dev() -> &'static Device {
    pcnl::device::stage_device()
}

fn init_flat(n: usize, std: f64, seed: u64) -> Vec<f32> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = StandardNormal;
    (0..n)
        .map(|_| (std * <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng)) as f32)
        .collect()
}

fn train_member(head: &MlpHeadPotential, n: usize, seed: u64) -> Vec<f32> {
    train_steps(head, n, seed, MEMBER_STEPS, None)
}

/// Stage 13: the same Adam loop with an explicit step budget and an optional
/// starting point. `None` starts from `INIT_STD` noise as before.
fn train_steps(
    head: &MlpHeadPotential,
    n: usize,
    seed: u64,
    steps: usize,
    start: Option<&[f32]>,
) -> Vec<f32> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = match start {
        Some(s) => s.to_vec(),
        None => init_flat(n, INIT_STD, seed),
    };
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    for t in 1..=steps {
        let t_theta = Tensor::from_vec(theta.clone(), n, &dev()).expect("theta");
        let Some(grad) = head.mean_grad_with(&t_theta, NormGrad::Exact) else {
            break;
        };
        let g = grad.to_vec1::<f32>().expect("grad");
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        for i in 0..n {
            let gi = f64::from(g[i]);
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            theta[i] =
                (f64::from(theta[i]) - LR * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps)) as f32;
        }
    }
    theta
}

fn sample(rng: &mut impl rand::Rng, p: &[f64]) -> usize {
    let u: f64 = rng.random::<f64>();
    let mut acc = 0.0;
    for (i, &q) in p.iter().enumerate() {
        acc += q.max(0.0);
        if u <= acc {
            return i;
        }
    }
    p.len().saturating_sub(1)
}

/// Stage 30: one index uniformly at random from `0..n`. Uses the same generator as
/// `sample`, so no extra trait is needed in the caller.
fn uniform_pick(rng: &mut impl rand::Rng, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let u: f64 = rng.random::<f64>();
    ((u * n as f64) as usize).min(n - 1)
}

/// Stage 11's feature: the mean probability that the members other than the judge
/// give an answer, as a logit. The judge's own number is never read.
fn peer_support(probs: &[Vec<Vec<f64>>], judge: usize, row: usize, answer: usize) -> f64 {
    let mut acc = 0.0;
    let mut n = 0usize;
    for (j, p) in probs.iter().enumerate() {
        if j != judge {
            acc += p[row][answer];
            n += 1;
        }
    }
    safe_logit(acc / n.max(1) as f64)
}

fn loss(p: f64, y: bool) -> f64 {
    let e = p.clamp(1e-12, 1.0 - 1e-12);
    if y { -e.ln() } else { -(1.0 - e).ln() }
}

fn mean_se(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    if v.len() < 2 {
        return (m, f64::NAN);
    }
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() - 1) as f64;
    (m, (var / v.len() as f64).sqrt())
}

fn lmean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Stage 23 (declared 2026-12-13n): Jensen–Shannon divergence between two distributions on
/// the same candidate set, in nats, base `2` halves. Symmetric, so the comparison does not
/// depend on which side is named first.
fn js_divergence(p: &[f64], q: &[f64]) -> f64 {
    let kl = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let x = x.max(1e-12);
                let y = y.max(1e-12);
                x * (x / y).ln()
            })
            .sum::<f64>()
    };
    let m: Vec<f64> = p.iter().zip(q).map(|(a, b)| 0.5 * (a + b)).collect();
    0.5 * kl(p, &m) + 0.5 * kl(q, &m)
}

/// Stage 23: the ensemble mean predictive of one row set — the teacher a student is fitted
/// to and the reference it is scored against.
fn mean_probs(probs: &[Vec<Vec<f64>>], rows: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; probs[0][0].len()]; rows];
    for p in probs {
        for (r, row) in p.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                out[r][c] += v;
            }
        }
    }
    let n = probs.len().max(1) as f64;
    for row in out.iter_mut() {
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    out
}

/// Stage 22 (declared 2026-12-13m): `(start, len)` of every **weight** matrix in the flat
/// layout, skipping the bias vector that follows each one — Stage 2b's declared scope for
/// the angular grid.
fn weight_blocks(layers: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0usize;
    for &(fin, fout) in layers {
        out.push((at, fin * fout));
        at += fin * fout + fout;
    }
    out
}

/// Stage 21's shared item plan, extracted for Stage 27 so both arms draw the identical plan:
/// `rows × draws × MEMBERS` slots, answers sampled from each member's predictive and the
/// judge's choice sampled from its own probabilities over the others' answers.
/// `‖a − b‖_F`, for the swap cell's relative distance.
fn frobenius_diff_of(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn plan_of(
    probs: &[Vec<Vec<f64>>],
    rows: usize,
    draws: usize,
    rng: &mut rand::rngs::StdRng,
) -> Vec<PairedSlot> {
    let mut plan: Vec<PairedSlot> = Vec::with_capacity(rows * draws * MEMBERS);
    for r in 0..rows {
        for _ in 0..draws {
            let answers: Vec<usize> = (0..MEMBERS).map(|j| sample(rng, &probs[j][r])).collect();
            for k in 0..MEMBERS {
                let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
                let w: Vec<f64> = cands
                    .iter()
                    .map(|j| probs[k][r][answers[*j]].max(0.0))
                    .collect();
                let total: f64 = w.iter().sum();
                if total <= 0.0 {
                    continue;
                }
                let q: Vec<f64> = w.iter().map(|v| v / total).collect();
                let chosen = sample(rng, &q);
                plan.push(PairedSlot {
                    row: r,
                    judge: k,
                    answers: answers.clone(),
                    chosen,
                });
            }
        }
    }
    plan
}

/// Stage 21 (declared 2026-12-13l): one item of the shared plan — the row, the judge,
/// the slate of proposed answers and the answer that judge picked. Every cell reads the
/// same slot, so a per-item loss difference belongs to the served weights.
#[derive(Clone, Debug)]
struct PairedSlot {
    row: usize,
    judge: usize,
    answers: Vec<usize>,
    chosen: usize,
}

/// One preference arm on a weak base: every number Stage 13 and Stage 14 report.
struct PrefArm {
    base_acc: f64,
    member_acc: f64,
    conf_b: f64,
    conf_train: f64,
    conf_hold: f64,
    conf_untrained: f64,
    conf_shuf: f64,
    conf_agree: f64,
    cont_b: f64,
    cont_hold: f64,
    cont_untrained: f64,
    cont_shuf: f64,
    cont_agree: f64,
    conf_tied: f64,
    cont_tied: f64,
    conf_test_tied: f64,
    cont_test_tied: f64,
    hold_b: f64,
    hold_b_min: f64,
    hold_b_max: f64,
    hold_nll: f64,
    hold_untrained: f64,
    hold_shuf: f64,
    hold_agree: f64,
    hold_tied: f64,
    hold_items: f64,
    hold_bad: f64,
    hold_folds: f64,
    // Stage 16 (declared 2026-12-13h): the content items themselves, so another family's
    // test items can be scored against this family's fit. No gate inside `run_family` reads
    // these; `main` scores them across families.
    cont_fit_items: Vec<PreferenceItem>,
    cont_test_items: Vec<PreferenceItem>,
    // Stage 20 (declared 2026-12-13k): the served tensor's mean relative error and `rho`
    // over the three members. Zero on a cell that does not quantize.
    quant_rel: f64,
    quant_rho: f64,
    // Stage 21 (declared 2026-12-13l): each fitted map's loss on every scored item, in item
    // order. Two cells on one shared plan produce parallel vectors.
    cont_test_losses: Vec<f64>,
    conf_test_losses: Vec<f64>,
}

/// Stage 23 (declared 2026-12-13n): one distilled student, scored against the fp32 teacher
/// ensemble that its own teachers were compared with.
#[derive(Clone)]
struct StudentArm {
    label: &'static str,
    /// Accuracy on the test labels.
    acc: f64,
    /// NLL of the test labels under the student's own predictive.
    nll: f64,
    /// Per-test-row `jsd_teacher` against the fp32 teacher mean.
    js: Vec<f64>,
}

struct FamilyReading {
    family: u64,
    ece_cross: f64,
    ece_own: f64,
    nll_cross: f64,
    nll_own: f64,
    d_nll: f64,
    d_nll_se: f64,
    j_brier_model: f64,
    j_brier_indep: f64,
    j_brier_base: f64,
    w_fit: f64,
    violations: usize,
    ece_cross_rl: f64,
    nll_cross_rl: f64,
    d_nll_rl: f64,
    self_nll_sup: f64,
    self_nll_rl: f64,
    cross_nll_leak_sup: f64,
    cross_nll_leak_rl: f64,
    evaluator_bytes: usize,
    bel_ece: f64,
    bel_nll: f64,
    bel_floor: f64,
    train_rate: f64,
    gate_rate: f64,
    a2_nll: f64,
    a2_ece: f64,
    d_nll_a2b: f64,
    d_nll_a2b_se: f64,
    c_nll: f64,
    c_ece: f64,
    d_nll_cb: f64,
    d_nll_cb_se: f64,
    d_nll_cown: f64,
    selected: Vec<usize>,
    d_nll_bel: f64,
    d_nll_bel_se: f64,
    bonly_ece: f64,
    bonly_nll: f64,
    d_nll_bonly: f64,
    d_nll_ab: f64,
    d_nll_ab_se: f64,
    cal_nll: f64,
    cal_ece: f64,
    d_cal_b: f64,
    d_cal_b_se: f64,
    d_cal_own: f64,
    cal_bytes: usize,
    w_joint: f64,
    jg_model: f64,
    jg_indep: f64,
    jg_base: f64,
    viol_joint: usize,
    cal_event: f64,
    gate_event: f64,
    observed_co: f64,
    auc_j: f64,
    auc_i: f64,
    tau_cov: f64,
    tau_err_acc: f64,
    tau_err_esc: f64,
    curve: Vec<(f64, f64, f64, f64)>,
    pref_b: f64,
    pref_train_nll: f64,
    pref_hold_nll: f64,
    pref_untrained_nll: f64,
    pref_uniform_nll: f64,
    pref_agree: f64,
    pref_chance: f64,
    pref_items_train: usize,
    pref_items_test: usize,
    pref_bytes: usize,
    pref_id_b: f64,
    pref_id_c: f64,
    pref_id_train_nll: f64,
    pref_id_hold_nll: f64,
    pref_id_shuf_nll: f64,
    pref_id_agree: f64,
    pref_id_bytes: usize,
    pref_id_span: f64,
    pref_peer_b: f64,
    pref_peer_tied: f64,
    pref_peer_hold_nll: f64,
    pref_peer_shuf_nll: f64,
    pref_peer_agree: f64,
    pref_cont_b: f64,
    pref_cont_hold_nll: f64,
    pref_cont_shuf_nll: f64,
    pref_cont_agree: f64,
    pref_cont_fit_tied: f64,
    pref_cont_tied: f64,
    weak: PrefArm,
    nonfit: PrefArm,
    strong: PrefArm,
    // Stage 18 (declared 2026-12-13i): the same arm at each member budget, in
    // `SWEEP_BASE_STEPS` order.
    sweep: Vec<(usize, PrefArm)>,
    // Stage 19 (declared 2026-12-13j): the same strong budget at each fit-row overlap, in
    // `OVERLAP_PARTS` order.
    overlap: Vec<(usize, PrefArm)>,
    // Stage 20 (declared 2026-12-13k): the split-row arm at each serving cell, in
    // `QUANT_CELLS` order.
    quant: Vec<(&'static str, PrefArm)>,
    // Stage 21 (declared 2026-12-13l): the two serving cells scored on one shared item
    // set, in `PAIRED_CELLS` order, the per-item **logit-map** loss difference (second
    // minus first), and the content-map difference, which the correction declares exactly
    // zero because the content feature reads no served weight.
    paired: Vec<(&'static str, PrefArm)>,
    paired_diff: Vec<f64>,
    paired_cont_diff: Vec<f64>,
    // Stage 22 (declared 2026-12-13m): the same members served on the angular grid, for the
    // comparison against Stage 20's block-scaled `int4` cell.
    angular: PrefArm,
    // Stage 23 (declared 2026-12-13n): the two distilled students (`fp32` teachers, `int4`
    // teachers) and the per-test-row divergence of the int4 teacher mean from the fp32 one.
    students: Vec<StudentArm>,
    teacher_js: Vec<f64>,
    // Stage 24 (declared 2026-12-13o): the same two students at each `DISTILL_STEPS` budget,
    // in budget order. The first entry is Stage 23's own pair.
    distill_sweep: Vec<(usize, Vec<StudentArm>)>,
    // Stage 25 (declared 2026-12-13p): the same two teachers, but the student fits the
    // teacher mean with `LossKind::Soft`.  Ordered `fp32`, `int4`.
    soft_students: Vec<StudentArm>,
    // Stage 26 (declared 2026-12-13q): the same soft student at each `SOFT_STEPS` budget, in
    // budget order. The first entry is Stage 25's own pair.
    soft_sweep: Vec<(usize, Vec<StudentArm>)>,
    // Stage 27 (declared 2026-12-13r): the learned-codebook cell and the `int4` cell it is
    // paired with, both on the Stage 21 shared item plan. Ordered `int4`, `codebook`.
    codebook: PrefArm,
    codebook_int4: PrefArm,
    codebook_bits_per_value: f64,
    int4_bits_per_value: f64,
    // Stage 28 (declared 2026-12-13s): the sensitivity ladder on one shared plan, in declared
    // order `fp32`, `int8`, `int4`, `int2`, `swap`.
    damage: Vec<(&'static str, PrefArm)>,
    // Stage 29 (declared 2026-12-13t): the same five cells under ONE map frozen on the fp32 fit
    // items, in the same order. Each vector holds one loss per scored test slot.
    frozen: Vec<(&'static str, Vec<f64>)>,
    frozen_aligned: bool,
    // Stage 30 (declared 2026-12-13u): the same five cells under one frozen map, on a plan whose
    // favourite is the row's true class — an external rule that reads no member weight.
    external: Vec<(&'static str, Vec<f64>)>,
    external_aligned: bool,
    external_map_b: f64,
    // Stage 31 (declared 2026-12-13v): the same plan and label, with a power control that
    // changes the served set (`weak`), and `swap` kept as a diagnostic row.
    weakmodel: Vec<(&'static str, Vec<f64>)>,
    weakmodel_aligned: bool,
    weakmodel_map_b: f64,
    // Stage 17's premise: each member's accuracy on the third of the fit rows it trained on.
    strong_own: Vec<f64>,
}

fn run_family(family: u64) -> Result<FamilyReading, Box<dyn std::error::Error>> {
    let table = EmbeddingTable::load(std::path::Path::new(
        "docs/fixtures/ultrabert_20ng4_embeddings.safetensors",
    ))?;
    let (fit, cal, _) = table.calibration_split(6, SPLIT_SEED, 0.0)?;
    let classes = fit.classes();
    let dim = fit.dim();
    let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, LossKind::Nll)?;
    let thetas: Vec<Vec<f32>> = (0..MEMBERS)
        .map(|k| train_member(&head, head.flat_size(), family + 11 * k as u64))
        .collect();

    let x_fit = fit.x(Split::Train);
    let y_fit = fit.y(Split::Train);
    let n_fit = y_fit.len();
    let x_cal = cal.x(Split::Train);
    let y_cal = cal.y(Split::Train);
    let n_cal = y_cal.len();

    // Standardise prompt features on the fit rows.
    let mut mean = vec![0.0f64; dim];
    for r in 0..n_fit {
        for d in 0..dim {
            mean[d] += f64::from(x_fit[r * dim + d]);
        }
    }
    for m in mean.iter_mut() {
        *m /= n_fit as f64;
    }
    let mut var = vec![0.0f64; dim];
    for r in 0..n_fit {
        for d in 0..dim {
            let z = f64::from(x_fit[r * dim + d]) - mean[d];
            var[d] += z * z;
        }
    }
    let std: Vec<f64> = var
        .iter()
        .map(|v| (v / n_fit as f64).sqrt().max(1e-8))
        .collect();
    let std_row = |x: &[f32], r: usize| -> Vec<f64> {
        (0..dim)
            .map(|d| (f64::from(x[r * dim + d]) - mean[d]) / std[d])
            .collect()
    };
    let feats = |x: &[f32], r: usize, a: usize| {
        let mut z = std_row(x, r);
        z.extend(pair_features(&[], a, classes));
        z
    };
    // Stage 7b arm A: the same row plus the proposer's stated probability.
    // Stage 7c feeds that coordinate standardised on the fit rows.
    let z_belief = |x: &[f32], r: usize, a: usize, z: f64| {
        let mut v = std_row(x, r);
        v.extend(pair_features(&[], a, classes));
        v.push(z);
        v
    };

    let probs_fit: Vec<Vec<Vec<f64>>> = thetas
        .iter()
        .map(|t| head.proba_rows(t, x_fit, n_fit).expect("fit probs"))
        .collect();
    let probs_cal: Vec<Vec<Vec<f64>>> = thetas
        .iter()
        .map(|t| head.proba_rows(t, x_cal, n_cal).expect("cal probs"))
        .collect();

    for (k, p) in probs_fit.iter().enumerate() {
        let hits = p
            .iter()
            .enumerate()
            .filter(|(r, row)| {
                let mut best = 0usize;
                for c in 1..row.len() {
                    if row[c] > row[best] {
                        best = c;
                    }
                }
                best as u32 == y_fit[*r]
            })
            .count();
        let mean_p = p
            .iter()
            .enumerate()
            .map(|(r, row)| row[y_fit[r] as usize])
            .sum::<f64>()
            / n_fit as f64;
        println!(
            "  [diag] family {family} member {k}: fit accuracy {:.3}, mean p(true) {:.3}",
            hits as f64 / n_fit as f64,
            mean_p
        );
    }

    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x5eed);

    // Evaluator training items on the fit rows: judge k never sees k's answers.
    let mut items: Vec<Vec<(usize, Vec<f64>, bool)>> = vec![Vec::new(); MEMBERS];
    let mut leak_items: Vec<(usize, Vec<f64>, bool)> = Vec::new();
    // Draw once (the rng stream is Stage 7's, in the same order), then build
    // every arm's items from the same draws.
    let mut raw_fit: Vec<(usize, usize, usize, f64, bool)> = Vec::new();
    for r in 0..n_fit {
        let y = y_fit[r];
        for j in 0..MEMBERS {
            for _ in 0..FIT_DRAWS {
                let a = sample(&mut rng, &probs_fit[j][r]);
                let pj = probs_fit[j][r][a];
                raw_fit.push((j, r, a, pj, a as u32 == y));
            }
        }
    }
    for &(j, r, a, _pj, ok) in &raw_fit {
        let z = feats(x_fit, r, a);
        for k in 0..MEMBERS {
            if k != j {
                items[k].push((j, z.clone(), ok));
            }
        }
        leak_items.push((j, z, ok));
    }

    let fdim = dim + classes;
    let mut sup: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    let mut rl: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    for k in 0..MEMBERS {
        let flat: Vec<(Vec<f64>, bool)> =
            items[k].iter().map(|(_, z, y)| (z.clone(), *y)).collect();
        let mut e = Evaluator::new(fdim, family + 7 * k as u64);
        e.fit_cross(k, &items[k], EVAL_STEPS, EVAL_LR, family + k as u64)?;
        let mut e_rl = Evaluator::new(fdim, family + 13 * k as u64);
        e_rl.fit_cross(k, &items[k], 0, 0.0, 0)?;
        e_rl.fit_decision(&flat, RL_STEPS, RL_LR, family + 31 * k as u64);
        sup.push(e);
        rl.push(e_rl);
    }

    let flat_leak: Vec<(Vec<f64>, bool)> =
        leak_items.iter().map(|(_, z, y)| (z.clone(), *y)).collect();
    let mut leak_sup = Evaluator::new(fdim, family + 101);
    leak_sup.fit_log_score(&flat_leak, EVAL_STEPS, EVAL_LR, family);
    let mut leak_rl = Evaluator::new(fdim, family + 103);
    leak_rl.fit_decision(&flat_leak, RL_STEPS, RL_LR, family + 5);

    // Gate rows: proposal sets on calibration rows.
    let mut p_sets: Vec<Vec<f64>> = Vec::new();
    let mut y_sets: Vec<Vec<bool>> = Vec::new();
    let mut sup_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    let mut rl_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    let mut self_sup: Vec<(Vec<f64>, bool)> = Vec::new();
    let mut self_rl: Vec<(Vec<f64>, bool)> = Vec::new();
    let mut leak_cross_sup: Vec<(Vec<f64>, bool)> = Vec::new();
    let mut leak_cross_rl: Vec<(Vec<f64>, bool)> = Vec::new();
    for r in 0..n_cal {
        let y = y_cal[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng, &probs_cal[j][r]))
                .collect();
            let z: Vec<Vec<f64>> = (0..MEMBERS).map(|j| feats(x_cal, r, answers[j])).collect();
            let mut pc_row = Vec::with_capacity(MEMBERS);
            let mut ok_row = Vec::with_capacity(MEMBERS);
            for j in 0..MEMBERS {
                let po = probs_cal[j][r][answers[j]];
                let mut acc = 0.0;
                let mut acc_rl = 0.0;
                let mut n = 0usize;
                for k in 0..MEMBERS {
                    if k != j {
                        check_pair(k, j)?;
                        acc += sup[k].prob(&z[j]);
                        acc_rl += rl[k].prob(&z[j]);
                        n += 1;
                    }
                }
                let pc = acc / n as f64;
                let pc_rl = acc_rl / n as f64;
                let ok = answers[j] as u32 == y;
                pc_row.push(pc);
                ok_row.push(ok);
                sup_items.push((r, ok, pc, po));
                rl_items.push((r, ok, pc_rl, po));
                if j == 0 {
                    self_sup.push((z[j].clone(), ok));
                    self_rl.push((z[j].clone(), ok));
                } else {
                    leak_cross_sup.push((z[j].clone(), ok));
                    leak_cross_rl.push((z[j].clone(), ok));
                }
            }
            p_sets.push(pc_row);
            y_sets.push(ok_row);
        }
    }

    // Stage 7d (declared 2026-12-12m): evaluator rows the members do not
    // interpolate. Train on calibration answers, gate on the test rows.
    let x_test = fit.x(Split::Test);
    let y_test = fit.y(Split::Test);
    let n_test = y_test.len();
    let probs_test: Vec<Vec<Vec<f64>>> = thetas
        .iter()
        .map(|t| head.proba_rows(t, x_test, n_test).expect("test probs"))
        .collect();
    let mut rng_ev = rand::rngs::StdRng::seed_from_u64(family ^ 0x7d7d);
    let mut raw_eval: Vec<(usize, usize, usize, f64, bool)> = Vec::new();
    for r in 0..n_cal {
        let y = y_cal[r];
        for j in 0..MEMBERS {
            for _ in 0..FIT_DRAWS {
                let a = sample(&mut rng_ev, &probs_cal[j][r]);
                let pj = probs_cal[j][r][a];
                raw_eval.push((j, r, a, pj, a as u32 == y));
            }
        }
    }
    let train_rate = raw_eval.iter().filter(|(_, _, _, _, ok)| *ok).count() as f64
        / raw_eval.len().max(1) as f64;
    let (bel_mu, bel_sd) = {
        let logits: Vec<f64> = raw_eval
            .iter()
            .map(|(_, _, _, p, _)| safe_logit(*p))
            .collect();
        let m = logits.iter().sum::<f64>() / logits.len().max(1) as f64;
        let var =
            logits.iter().map(|z| (z - m) * (z - m)).sum::<f64>() / logits.len().max(1) as f64;
        (m, var.sqrt().max(1e-8))
    };
    let zstd = |p: f64| (safe_logit(p) - bel_mu) / bel_sd;
    let mut items_belief: Vec<Vec<(usize, Vec<f64>, bool)>> = vec![Vec::new(); MEMBERS];
    let mut items_bonly: Vec<Vec<(usize, Vec<f64>, bool)>> = vec![Vec::new(); MEMBERS];
    for &(j, r, a, pj, ok) in &raw_eval {
        let zb = z_belief(x_cal, r, a, zstd(pj));
        let zbo = vec![zstd(pj)];
        for k in 0..MEMBERS {
            if k != j {
                items_belief[k].push((j, zb.clone(), ok));
                items_bonly[k].push((j, zbo.clone(), ok));
            }
        }
    }
    let mut bel: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    let mut bonly: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    for k in 0..MEMBERS {
        let mut eb = Evaluator::new(fdim + 1, family + 17 * k as u64);
        eb.fit_cross(
            k,
            &items_belief[k],
            BELIEF_STEPS,
            BELIEF_LR,
            family + k as u64,
        )?;
        let mut eo = Evaluator::new(1, family + 19 * k as u64);
        eo.fit_cross(
            k,
            &items_bonly[k],
            BELIEF_STEPS,
            BELIEF_LR,
            family + k as u64,
        )?;
        bel.push(eb);
        bonly.push(eo);
    }
    let mut bel_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    let mut bonly_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    for r in 0..n_test {
        let y = y_test[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_ev, &probs_test[j][r]))
                .collect();
            for j in 0..MEMBERS {
                let po = probs_test[j][r][answers[j]];
                let zb = z_belief(x_test, r, answers[j], zstd(po));
                let zbo = vec![zstd(po)];
                let mut acc_b = 0.0;
                let mut acc_bo = 0.0;
                let mut n = 0usize;
                for k in 0..MEMBERS {
                    if k != j {
                        check_pair(k, j)?;
                        acc_b += bel[k].prob(&zb);
                        acc_bo += bonly[k].prob(&zbo);
                        n += 1;
                    }
                }
                let ok = answers[j] as u32 == y;
                bel_items.push((r, ok, acc_b / n as f64, po));
                bonly_items.push((r, ok, acc_bo / n as f64, po));
            }
        }
    }
    let gate_rate =
        bel_items.iter().filter(|(_, ok, _, _)| *ok).count() as f64 / bel_items.len().max(1) as f64;

    // Stage 7f (declared 2026-12-12r): the shipped calibrator, same rows and split.
    let mut cal: Vec<Calibrator> = Vec::with_capacity(MEMBERS);
    for k in 0..MEMBERS {
        let items: Vec<(f64, bool)> = raw_eval
            .iter()
            .filter(|(j, _, _, _, _)| *j != k)
            .map(|(_, _, _, p, ok)| (*p, *ok))
            .collect();
        let mut c = Calibrator::identity();
        c.fit(&items, 50, 1e-12);
        cal.push(c);
    }
    // Its own draw stream, so the earlier arms' rows stay byte-identical.
    let mut rng_cal = rand::rngs::StdRng::seed_from_u64(family ^ 0x7f7f);
    let mut cal_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    for r in 0..n_test {
        let y = y_test[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_cal, &probs_test[j][r]))
                .collect();
            for j in 0..MEMBERS {
                let po = probs_test[j][r][answers[j]];
                let mut acc = 0.0;
                let mut n = 0usize;
                for k in 0..MEMBERS {
                    if k != j {
                        check_pair(k, j)?;
                        acc += cal[k].prob(po);
                        n += 1;
                    }
                }
                let ok = answers[j] as u32 == y;
                cal_items.push((r, ok, acc / n as f64, po));
            }
        }
    }
    // Stage 9 (declared 2026-12-12x): preference evaluation. A judge's favourite is
    // drawn from its own distribution restricted to the answers it is judging; the
    // evaluator predicts that choice from the proposer's stated probability.
    let mut rng_pref = rand::rngs::StdRng::seed_from_u64(family ^ 0x9091);
    // Stage 10 (declared 2026-12-13a): the answer-identity feature, the label's
    // proposal frequency on the fit prompts. It reads no gold label and no test row.
    let labels = probs_fit[0][0].len();
    let mut freq = vec![0.0f64; labels];
    for j in 0..MEMBERS {
        for r in 0..n_fit {
            for a in 0..labels {
                freq[a] += probs_fit[j][r][a];
            }
        }
    }
    let denom = (MEMBERS * n_fit) as f64;
    let lnf: Vec<f64> = freq.iter().map(|f| (f / denom).max(1e-12).ln()).collect();
    // The spread of the identity feature over the label set: zero means it is a
    // constant and cannot change a softmax.
    let pref_id_span = lnf.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lnf.iter().cloned().fold(f64::INFINITY, f64::min);
    // Centred per row; a shared constant cancels in the softmax.
    let identity_feature = |ans: &[usize], cands: &[usize]| -> Vec<f64> {
        let m = cands.iter().map(|&j| lnf[ans[j]]).sum::<f64>() / cands.len().max(1) as f64;
        cands.iter().map(|&j| lnf[ans[j]] - m).collect()
    };
    // Stage 12 (declared 2026-12-13d): the answer's content — the cosine between the
    // prompt's standardised embedding and the class prototype of the answer's label.
    // The prototype is a fit-row statistic of the gold labels; it reads no member's
    // number and no test row.
    let mut proto = vec![vec![0.0f64; dim]; labels];
    let mut counts = vec![0.0f64; labels];
    for r in 0..n_fit {
        let row = std_row(x_fit, r);
        let c = y_fit[r] as usize;
        for d in 0..dim {
            proto[c][d] += row[d];
        }
        counts[c] += 1.0;
    }
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for c in 0..labels {
        for d in 0..dim {
            proto[c][d] /= counts[c].max(1.0);
        }
        let n = norm(&proto[c]);
        for d in 0..dim {
            proto[c][d] /= n;
        }
    }
    let content_feature = |x: &[f32], r: usize, a: usize| -> f64 {
        let row = std_row(x, r);
        let n = norm(&row);
        (0..dim).map(|d| row[d] / n * proto[a][d]).sum()
    };
    let mut content_items: Vec<PreferenceItem> = Vec::new();
    let mut ident_items: Vec<IdentityItem> = Vec::new();
    // Stage 11 (declared 2026-12-13b): the answer's peer support — the mean of the
    // other members' probabilities for it, never the judge's own.
    let mut peer_items: Vec<PreferenceItem> = Vec::new();
    let mut pref_items: Vec<PreferenceItem> = Vec::new();
    for r in 0..n_fit {
        for _ in 0..FIT_DRAWS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_pref, &probs_fit[j][r]))
                .collect();
            for k in 0..MEMBERS {
                let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
                let z: Vec<f64> = cands
                    .iter()
                    .map(|j| safe_logit(probs_fit[*j][r][answers[*j]]))
                    .collect();
                let w: Vec<f64> = cands
                    .iter()
                    .map(|j| probs_fit[k][r][answers[*j]].max(0.0))
                    .collect();
                let total: f64 = w.iter().sum();
                if total <= 0.0 {
                    continue;
                }
                let q: Vec<f64> = w.iter().map(|v| v / total).collect();
                let chosen = sample(&mut rng_pref, &q);
                let r_id = identity_feature(&answers, &cands);
                let x: Vec<[f64; 2]> = (0..cands.len()).map(|i| [z[i], r_id[i]]).collect();
                let v: Vec<f64> = cands
                    .iter()
                    .map(|j| peer_support(&probs_fit, k, r, answers[*j]))
                    .collect();
                let cv: Vec<f64> = cands
                    .iter()
                    .map(|j| content_feature(x_fit, r, answers[*j]))
                    .collect();
                pref_items.push((z, chosen));
                ident_items.push((x, chosen));
                peer_items.push((v, chosen));
                content_items.push((cv, chosen));
            }
        }
    }
    let mut pref = Preference::new();
    let pref_train = pref.fit(&pref_items, 600, 0.05);
    let mut pref_id = IdentityPreference::new();
    let pref_id_train = pref_id.fit(&ident_items, 600, 0.05);
    // The shuffled-target refit (G10c): the same model on the same rows with each
    // chosen index cycled by one. Shrinking to uniform reaches both fits at once,
    // so this comparator cannot be passed by shrinkage.
    let shuffled: Vec<IdentityItem> = ident_items
        .iter()
        .map(|(x, chosen)| (x.clone(), (chosen + 1) % x.len()))
        .collect();
    let mut pref_shuf = IdentityPreference::new();
    pref_shuf.fit(&shuffled, 600, 0.05);
    let mut pref_peer = Preference::new();
    pref_peer.fit(&peer_items, 600, 0.05);
    let peer_shuffled: Vec<PreferenceItem> = peer_items
        .iter()
        .map(|(z, chosen)| (z.clone(), (chosen + 1) % z.len()))
        .collect();
    let mut pref_peer_shuf = Preference::new();
    pref_peer_shuf.fit(&peer_shuffled, 600, 0.05);
    // Stage 12: the content feature on the same rows and draws.
    let mut pref_cont = Preference::new();
    pref_cont.fit(&content_items, 600, 0.05);
    let cont_shuffled: Vec<PreferenceItem> = content_items
        .iter()
        .map(|(z, chosen)| (z.clone(), (chosen + 1) % z.len()))
        .collect();
    let mut pref_cont_shuf = Preference::new();
    pref_cont_shuf.fit(&cont_shuffled, 600, 0.05);
    let mut pref_test: Vec<PreferenceItem> = Vec::new();
    let mut ident_test: Vec<IdentityItem> = Vec::new();
    let mut peer_test: Vec<PreferenceItem> = Vec::new();
    let mut content_test: Vec<PreferenceItem> = Vec::new();
    for r in 0..n_test {
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_pref, &probs_test[j][r]))
                .collect();
            for k in 0..MEMBERS {
                let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
                let z: Vec<f64> = cands
                    .iter()
                    .map(|j| safe_logit(probs_test[*j][r][answers[*j]]))
                    .collect();
                let w: Vec<f64> = cands
                    .iter()
                    .map(|j| probs_test[k][r][answers[*j]].max(0.0))
                    .collect();
                let total: f64 = w.iter().sum();
                if total <= 0.0 {
                    continue;
                }
                let q: Vec<f64> = w.iter().map(|v| v / total).collect();
                let chosen = sample(&mut rng_pref, &q);
                let r_id = identity_feature(&answers, &cands);
                let x: Vec<[f64; 2]> = (0..cands.len()).map(|i| [z[i], r_id[i]]).collect();
                let v: Vec<f64> = cands
                    .iter()
                    .map(|j| peer_support(&probs_test, k, r, answers[*j]))
                    .collect();
                let cv: Vec<f64> = cands
                    .iter()
                    .map(|j| content_feature(x_test, r, answers[*j]))
                    .collect();
                pref_test.push((z, chosen));
                ident_test.push((x, chosen));
                peer_test.push((v, chosen));
                content_test.push((cv, chosen));
            }
        }
    }
    let pref_hold = pref.nll(&pref_test);
    let pref_untrained = Preference::new().nll(&pref_test);
    let pref_uniform = (MEMBERS as f64 - 1.0).ln();
    let pref_agree = pref.agreement(&pref_test);
    let pref_chance = 1.0 / (MEMBERS as f64 - 1.0);
    let pref_bytes = pref.bytes();
    let pref_id_hold = pref_id.nll(&ident_test);
    let pref_id_shuf = pref_shuf.nll(&ident_test);
    let pref_id_agree = pref_id.agreement(&ident_test);
    let pref_peer_hold = pref_peer.nll(&peer_test);
    let pref_peer_shuf = pref_peer_shuf.nll(&peer_test);
    let pref_peer_agree = pref_peer.agreement(&peer_test);
    // The share of hand-out rows on which the two candidates carry identical peer
    // support, i.e. the rows on which the feature can say nothing.
    let pref_peer_tied = peer_test
        .iter()
        .filter(|(z, _)| z.iter().all(|v| (v - z[0]).abs() < 1e-12))
        .count() as f64
        / peer_test.len().max(1) as f64;
    let pref_cont_hold = pref_cont.nll(&content_test);
    let pref_cont_shuf = pref_cont_shuf.nll(&content_test);
    let pref_cont_agree = pref_cont.agreement(&content_test);
    let tie_share = |items: &[PreferenceItem]| -> f64 {
        items
            .iter()
            .filter(|(z, _)| z.iter().all(|v| (v - z[0]).abs() < 1e-12))
            .count() as f64
            / items.len().max(1) as f64
    };
    let pref_cont_fit_tied = tie_share(&content_items);
    let pref_cont_tied = tie_share(&content_test);

    // Stage 13 (declared 2026-12-13e): the preference target on a base whose members do
    // not fit the fit rows. Stage 6's G2c-e pair: 2 base steps, 10 member steps.
    let acc_of = |probs: &[Vec<f64>], y: &[u32]| -> f64 {
        let hits = probs
            .iter()
            .enumerate()
            .filter(|(r, row)| {
                let best = (0..row.len())
                    .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                    .unwrap_or(0);
                best as u32 == y[*r]
            })
            .count();
        hits as f64 / y.len().max(1) as f64
    };
    let draw_items = |probs: &Vec<Vec<Vec<f64>>>,
                      x: &[f32],
                      rows: usize,
                      draws: usize,
                      rng: &mut rand::rngs::StdRng|
     -> (Vec<PreferenceItem>, Vec<PreferenceItem>, Vec<Vec<usize>>) {
        let mut conf: Vec<PreferenceItem> = Vec::new();
        let mut cont: Vec<PreferenceItem> = Vec::new();
        // The label each candidate answer carries, parallel to `cont`. Stage 15 splits the
        // content items by this label; no other arm reads it.
        let mut cont_labels: Vec<Vec<usize>> = Vec::new();
        for r in 0..rows {
            for _ in 0..draws {
                let answers: Vec<usize> = (0..MEMBERS).map(|j| sample(rng, &probs[j][r])).collect();
                for k in 0..MEMBERS {
                    let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
                    let z: Vec<f64> = cands
                        .iter()
                        .map(|j| safe_logit(probs[*j][r][answers[*j]]))
                        .collect();
                    let w: Vec<f64> = cands
                        .iter()
                        .map(|j| probs[k][r][answers[*j]].max(0.0))
                        .collect();
                    let total: f64 = w.iter().sum();
                    if total <= 0.0 {
                        continue;
                    }
                    let q: Vec<f64> = w.iter().map(|v| v / total).collect();
                    let chosen = sample(rng, &q);
                    let cv: Vec<f64> = cands
                        .iter()
                        .map(|j| content_feature(x, r, answers[*j]))
                        .collect();
                    conf.push((z, chosen));
                    cont.push((cv, chosen));
                    cont_labels.push(cands.iter().map(|j| answers[*j]).collect());
                }
            }
        }
        (conf, cont, cont_labels)
    };
    // Stage 21 (declared 2026-12-13l): build items from a fixed plan. The slot fixes the
    // slate of answers and the judge's choice; the cell supplies only its own logits.
    let items_from_plan = |probs: &Vec<Vec<Vec<f64>>>,
                           x: &[f32],
                           plan: &[PairedSlot]|
     -> (Vec<PreferenceItem>, Vec<PreferenceItem>, Vec<Vec<usize>>) {
        let mut conf: Vec<PreferenceItem> = Vec::with_capacity(plan.len());
        let mut cont: Vec<PreferenceItem> = Vec::with_capacity(plan.len());
        let mut cont_labels: Vec<Vec<usize>> = Vec::with_capacity(plan.len());
        for slot in plan {
            let k = slot.judge;
            let r = slot.row;
            let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
            let z: Vec<f64> = cands
                .iter()
                .map(|j| safe_logit(probs[*j][r][slot.answers[*j]]))
                .collect();
            let w: Vec<f64> = cands
                .iter()
                .map(|j| probs[k][r][slot.answers[*j]].max(0.0))
                .collect();
            if w.iter().sum::<f64>() <= 0.0 {
                continue;
            }
            let cv: Vec<f64> = cands
                .iter()
                .map(|j| content_feature(x, r, slot.answers[*j]))
                .collect();
            conf.push((z, slot.chosen));
            cont.push((cv, slot.chosen));
            cont_labels.push(cands.iter().map(|j| slot.answers[*j]).collect());
        }
        (conf, cont, cont_labels)
    };
    // Stage 13 (declared 2026-12-13e) and Stage 14 (declared 2026-12-13f) share one arm
    // builder and differ only in the member budget: 10 refinement steps in Stage 13,
    // none in Stage 14, so Stage 14's members are the weak bases themselves.
    // Stage 16 splits the builder so another arm can supply its own member weights; Stage 17
    // does exactly that. Everything after the weights is shared.
    // Stage 21 adds `plan`: when it is `Some`, the fit and test items come from that plan
    // instead of a fresh draw, so two cells can be compared item by item.
    let arm_from = |thetas: Vec<Vec<f32>>,
                    base_acc: f64,
                    seed: u64,
                    plan: Option<(&[PairedSlot], &[PairedSlot])>|
     -> PrefArm {
        let p_fit: Vec<Vec<Vec<f64>>> = thetas
            .iter()
            .map(|t| head.proba_rows(t, x_fit, n_fit).expect("weak fit probs"))
            .collect();
        let p_test: Vec<Vec<Vec<f64>>> = thetas
            .iter()
            .map(|t| head.proba_rows(t, x_test, n_test).expect("weak test probs"))
            .collect();
        let member_acc = lmean(&p_fit.iter().map(|p| acc_of(p, y_fit)).collect::<Vec<f64>>());
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let (conf_items, cont_items, cont_labels) = match plan {
            Some((fit_plan, _)) => items_from_plan(&p_fit, x_fit, fit_plan),
            None => draw_items(&p_fit, x_fit, n_fit, FIT_DRAWS, &mut rng),
        };
        let (conf_test, cont_test, _) = match plan {
            Some((_, test_plan)) => items_from_plan(&p_test, x_test, test_plan),
            None => draw_items(&p_test, x_test, n_test, GATE_SETS, &mut rng),
        };
        let mut conf = Preference::new();
        let conf_train = conf.fit(&conf_items, 600, 0.05);
        let conf_untrained = Preference::new().nll(&conf_test);
        let conf_hold = conf.nll(&conf_test);
        let conf_agree = conf.agreement(&conf_test);
        // Stage 21: the fitted map's loss on each scored item, in item order.
        let conf_test_losses: Vec<f64> = conf_test
            .iter()
            .map(|(z, chosen)| {
                let p = conf.prob(z);
                -p.get(*chosen).copied().unwrap_or(0.0).max(1e-12).ln()
            })
            .collect();
        let conf_shuf_items: Vec<PreferenceItem> = conf_items
            .iter()
            .map(|(z, chosen)| (z.clone(), (chosen + 1) % z.len()))
            .collect();
        let mut conf_shuf = Preference::new();
        conf_shuf.fit(&conf_shuf_items, 600, 0.05);
        let mut cont = Preference::new();
        cont.fit(&cont_items, 600, 0.05);
        let cont_untrained = Preference::new().nll(&cont_test);
        let cont_hold = cont.nll(&cont_test);
        let cont_agree = cont.agreement(&cont_test);
        // Stage 21: the fitted map's loss on each scored item, in item order.
        let cont_test_losses: Vec<f64> = cont_test
            .iter()
            .map(|(z, chosen)| {
                let p = cont.prob(z);
                -p.get(*chosen).copied().unwrap_or(0.0).max(1e-12).ln()
            })
            .collect();
        let cont_shuf_items: Vec<PreferenceItem> = cont_items
            .iter()
            .map(|(z, chosen)| (z.clone(), (chosen + 1) % z.len()))
            .collect();
        let mut cont_shuf = Preference::new();
        cont_shuf.fit(&cont_shuf_items, 600, 0.05);
        // Stage 15 (declared 2026-12-13g): one content map per held-out class. The
        // training items carry no candidate of that class; the testing items carry at
        // least one. A fold the declared void clause refuses is counted, not scored.
        let mut hold_b = 0.0;
        let mut hold_b_min = f64::INFINITY;
        let mut hold_b_max = f64::NEG_INFINITY;
        let mut hold_nll = 0.0;
        let mut hold_untrained = 0.0;
        let mut hold_shuf = 0.0;
        let mut hold_agree = 0.0;
        let mut hold_tied = 0.0;
        let mut hold_items = 0usize;
        let mut hold_bad = 0usize;
        let mut hold_folds = 0usize;
        for h in 0..labels {
            let train: Vec<PreferenceItem> = cont_items
                .iter()
                .zip(&cont_labels)
                .filter(|(_, l)| l.iter().all(|c| *c != h))
                .map(|(it, _)| it.clone())
                .collect();
            let test: Vec<PreferenceItem> = cont_items
                .iter()
                .zip(&cont_labels)
                .filter(|(_, l)| l.iter().any(|c| *c == h))
                .map(|(it, _)| it.clone())
                .collect();
            if train.is_empty() || test.is_empty() || tie_share(&train) >= 1.0 {
                hold_bad += 1;
                continue;
            }
            hold_folds += 1;
            let mut fold = Preference::new();
            fold.fit(&train, 600, 0.05);
            let fold_shuf_items: Vec<PreferenceItem> = train
                .iter()
                .map(|(z, chosen)| (z.clone(), (chosen + 1) % z.len()))
                .collect();
            let mut fold_shuf = Preference::new();
            fold_shuf.fit(&fold_shuf_items, 600, 0.05);
            hold_b += fold.b;
            hold_b_min = hold_b_min.min(fold.b);
            hold_b_max = hold_b_max.max(fold.b);
            hold_nll += fold.nll(&test);
            hold_untrained += Preference::new().nll(&test);
            hold_shuf += fold_shuf.nll(&test);
            hold_agree += fold.agreement(&test);
            hold_tied += tie_share(&test);
            hold_items += test.len();
        }
        let nf = hold_folds.max(1) as f64;
        PrefArm {
            base_acc,
            member_acc,
            conf_b: conf.b,
            conf_train,
            conf_hold,
            conf_untrained,
            conf_shuf: conf_shuf.nll(&conf_test),
            conf_agree,
            cont_b: cont.b,
            cont_hold,
            cont_untrained,
            cont_shuf: cont_shuf.nll(&cont_test),
            cont_agree,
            conf_tied: tie_share(&conf_items),
            cont_tied: tie_share(&cont_items),
            conf_test_tied: tie_share(&conf_test),
            cont_test_tied: tie_share(&cont_test),
            hold_b: hold_b / nf,
            hold_b_min: if hold_b_min.is_finite() {
                hold_b_min
            } else {
                0.0
            },
            hold_b_max: if hold_b_max.is_finite() {
                hold_b_max
            } else {
                0.0
            },
            hold_nll: hold_nll / nf,
            hold_untrained: hold_untrained / nf,
            hold_shuf: hold_shuf / nf,
            hold_agree: hold_agree / nf,
            hold_tied: hold_tied / nf,
            hold_items: hold_items as f64 / nf,
            hold_bad: hold_bad as f64,
            hold_folds: hold_folds as f64,
            cont_fit_items: cont_items,
            cont_test_items: cont_test,
            quant_rel: 0.0,
            quant_rho: 0.0,
            cont_test_losses,
            conf_test_losses,
        }
    };

    // Stage 18 (declared 2026-12-13i): the base budget is a parameter here, so one builder
    // serves Stage 13/14 (`2` steps) and the sweep. Stage 13–17 pass `WEAK_BASE_STEPS`.
    let pref_arm = |base_steps: usize, member_steps: usize, seed: u64| -> PrefArm {
        let bases: Vec<Vec<f32>> = (0..MEMBERS)
            .map(|k| {
                train_steps(
                    &head,
                    head.flat_size(),
                    family + 11 * k as u64,
                    base_steps,
                    None,
                )
            })
            .collect();
        let thetas: Vec<Vec<f32>> = bases
            .iter()
            .enumerate()
            .map(|(k, b)| {
                train_steps(
                    &head,
                    head.flat_size(),
                    family + 11 * k as u64,
                    member_steps,
                    Some(b),
                )
            })
            .collect();
        let base_acc = lmean(
            &bases
                .iter()
                .map(|t| {
                    let p = head.proba_rows(t, x_fit, n_fit).expect("weak base probs");
                    acc_of(&p, y_fit)
                })
                .collect::<Vec<f64>>(),
        );
        arm_from(thetas, base_acc, seed, None)
    };

    // Stage 17 (declared 2026-12-13h): strong members, each trained on its own third of the
    // fit rows, so every member classifies its own rows and the members still disagree on
    // the other two thirds. Returns the arm and each member's accuracy on its own third.
    let strong_arm = |seed: u64| -> Result<(PrefArm, Vec<f64>), Box<dyn std::error::Error>> {
        let mut thetas: Vec<Vec<f32>> = Vec::with_capacity(MEMBERS);
        let mut own: Vec<f64> = Vec::with_capacity(MEMBERS);
        for k in 0..MEMBERS {
            let mut rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
            for r in 0..n_fit {
                if r % MEMBERS == k {
                    rows.push((x_fit[r * dim..(r + 1) * dim].to_vec(), y_fit[r], false));
                }
            }
            for r in 0..n_test {
                rows.push((x_test[r * dim..(r + 1) * dim].to_vec(), y_test[r], true));
            }
            let subset = EmbeddingTable::from_rows(dim, classes, &rows)?;
            let h = MlpHeadPotential::new_with_loss(&subset, &HIDDEN, LossKind::Nll)?;
            let t = train_steps(
                &h,
                h.flat_size(),
                family + 11 * k as u64,
                MEMBER_STEPS,
                None,
            );
            let p = head.proba_rows(&t, x_fit, n_fit)?;
            let mut hits = 0usize;
            let mut n = 0usize;
            for r in 0..n_fit {
                if r % MEMBERS == k {
                    n += 1;
                    let best = (0..labels)
                        .max_by(|a, b| p[r][*a].total_cmp(&p[r][*b]))
                        .unwrap_or(0);
                    if best as u32 == y_fit[r] {
                        hits += 1;
                    }
                }
            }
            own.push(hits as f64 / n.max(1) as f64);
            thetas.push(t);
        }
        let premise = lmean(&own);
        Ok((arm_from(thetas, premise, seed, None), own))
    };

    // Stage 19 (declared 2026-12-13j): strong members whose fit-row overlap is the only
    // thing that varies. The fit rows fall into `parts` disjoint groups and member `k` sees
    // group `k % parts` plus every test row, exactly as Stage 17's split does with
    // `parts=3`. `parts=1` gives every member the whole fit set. `base_acc` carries the
    // member's accuracy on the rows it was trained on.
    let overlap_arm = |parts: usize, seed: u64| -> Result<PrefArm, Box<dyn std::error::Error>> {
        let mut thetas: Vec<Vec<f32>> = Vec::with_capacity(MEMBERS);
        for k in 0..MEMBERS {
            let mut rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
            for r in 0..n_fit {
                if r % parts == k % parts {
                    rows.push((x_fit[r * dim..(r + 1) * dim].to_vec(), y_fit[r], false));
                }
            }
            for r in 0..n_test {
                rows.push((x_test[r * dim..(r + 1) * dim].to_vec(), y_test[r], true));
            }
            let subset = EmbeddingTable::from_rows(dim, classes, &rows)?;
            let h = MlpHeadPotential::new_with_loss(&subset, &HIDDEN, LossKind::Nll)?;
            let t = train_steps(
                &h,
                h.flat_size(),
                family + 11 * k as u64,
                MEMBER_STEPS,
                None,
            );
            thetas.push(t);
        }
        let mut seen = 0.0f64;
        let mut seen_n = 0usize;
        for k in 0..MEMBERS {
            let p = head.proba_rows(&thetas[k], x_fit, n_fit)?;
            for r in 0..n_fit {
                if r % parts == k % parts {
                    seen_n += 1;
                    let best = (0..labels)
                        .max_by(|a, b| p[r][*a].total_cmp(&p[r][*b]))
                        .unwrap_or(0);
                    if best as u32 == y_fit[r] {
                        seen += 1.0;
                    }
                }
            }
        }
        let seen_acc = seen / seen_n.max(1) as f64;
        Ok(arm_from(thetas, seen_acc, seed, None))
    };

    // Stage 20 (declared 2026-12-13k): Stage 19's `parts=3` members, trained once and then
    // quantized for serving. `bits == 0` is the fp32 control. The whole flat parameter
    // vector is one tensor, biases included, block `QUANT_BLOCK`; `radius` restores each
    // member's own Frobenius norm after quantization. Stage 21 reuses the two builder steps
    // (`split_thetas`, `serve`) so one training pass can serve two cells.
    let split_thetas = || -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        let parts = MEMBERS;
        let mut raw: Vec<Vec<f32>> = Vec::with_capacity(MEMBERS);
        for k in 0..MEMBERS {
            let mut rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
            for r in 0..n_fit {
                if r % parts == k % parts {
                    rows.push((x_fit[r * dim..(r + 1) * dim].to_vec(), y_fit[r], false));
                }
            }
            for r in 0..n_test {
                rows.push((x_test[r * dim..(r + 1) * dim].to_vec(), y_test[r], true));
            }
            let subset = EmbeddingTable::from_rows(dim, classes, &rows)?;
            let h = MlpHeadPotential::new_with_loss(&subset, &HIDDEN, LossKind::Nll)?;
            raw.push(train_steps(
                &h,
                h.flat_size(),
                family + 11 * k as u64,
                MEMBER_STEPS,
                None,
            ));
        }
        Ok(raw)
    };
    let serve = |raw: &[Vec<f32>], bits: u8, radius: bool| -> (Vec<Vec<f32>>, f64, f64) {
        if bits == 0 {
            return (raw.to_vec(), 0.0, 0.0);
        }
        let mut rel = 0.0f64;
        let mut rho = 0.0f64;
        let thetas: Vec<Vec<f32>> = raw
            .iter()
            .map(|t| {
                let q = quantize(t, QuantSpec::new(bits, QUANT_BLOCK));
                rel += q.rel_err;
                rho += q.rho;
                if radius {
                    restore_radius(&q, frobenius(t))
                } else {
                    q.values.clone()
                }
            })
            .collect();
        (thetas, rel / MEMBERS as f64, rho / MEMBERS as f64)
    };
    let seen_acc = |thetas: &[Vec<f32>]| -> Result<f64, Box<dyn std::error::Error>> {
        let parts = MEMBERS;
        let mut seen = 0.0f64;
        let mut seen_n = 0usize;
        for k in 0..MEMBERS {
            let p = head.proba_rows(&thetas[k], x_fit, n_fit)?;
            for r in 0..n_fit {
                if r % parts == k % parts {
                    seen_n += 1;
                    let best = (0..labels)
                        .max_by(|a, b| p[r][*a].total_cmp(&p[r][*b]))
                        .unwrap_or(0);
                    if best as u32 == y_fit[r] {
                        seen += 1.0;
                    }
                }
            }
        }
        Ok(seen / seen_n.max(1) as f64)
    };
    let quant_arm =
        |bits: u8, radius: bool, seed: u64| -> Result<PrefArm, Box<dyn std::error::Error>> {
            let raw = split_thetas()?;
            let (thetas, rel, rho) = serve(&raw, bits, radius);
            let acc = seen_acc(&thetas)?;
            let mut arm = arm_from(thetas, acc, seed, None);
            arm.quant_rel = rel;
            arm.quant_rho = rho;
            Ok(arm)
        };

    let weak = pref_arm(WEAK_BASE_STEPS, WEAK_MEMBER_STEPS, family ^ 0x1313);
    let nonfit = pref_arm(WEAK_BASE_STEPS, NONFIT_MEMBER_STEPS, family ^ 0x1414);
    let (strong, strong_own) = strong_arm(family ^ 0x1515)?;
    // Stage 18 (declared 2026-12-13i): no member refinement, one seed for all budgets.
    let sweep: Vec<(usize, PrefArm)> = SWEEP_BASE_STEPS
        .iter()
        .map(|&s| (s, pref_arm(s, NONFIT_MEMBER_STEPS, family ^ 0x1616)))
        .collect();
    // Stage 19 (declared 2026-12-13j): one seed for every overlap cell.
    let mut overlap: Vec<(usize, PrefArm)> = Vec::with_capacity(OVERLAP_PARTS.len());
    for &p in OVERLAP_PARTS.iter() {
        overlap.push((p, overlap_arm(p, family ^ 0x1717)?));
    }
    // Stage 20 (declared 2026-12-13k): one seed for every serving cell.
    let mut quant: Vec<(&'static str, PrefArm)> = Vec::with_capacity(QUANT_CELLS.len());
    for &(label, bits, radius) in QUANT_CELLS.iter() {
        quant.push((label, quant_arm(bits, radius, family ^ 0x1818)?));
    }
    // Stage 21 (declared 2026-12-13l): the same members trained once and served twice, both
    // scored on one item plan drawn from the fp32 predictive with one seed.
    let mut paired: Vec<(&'static str, PrefArm)> = Vec::with_capacity(PAIRED_CELLS.len());
    let paired_diff: Vec<f64>;
    let paired_cont_diff: Vec<f64>;
    {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let fp_fit: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| head.proba_rows(t, x_fit, n_fit).expect("paired fit probs"))
            .collect();
        let fp_test: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| {
                head.proba_rows(t, x_test, n_test)
                    .expect("paired test probs")
            })
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x2121);
        let fit_plan = plan_of(&fp_fit, n_fit, FIT_DRAWS, &mut rng);
        let test_plan = plan_of(&fp_test, n_test, GATE_SETS, &mut rng);
        for &(label, bits) in PAIRED_CELLS.iter() {
            let (thetas, rel, rho) = serve(&raw, bits, false);
            let acc = seen_acc(&thetas)?;
            let mut arm = arm_from(thetas, acc, family ^ 0x2121, Some((&fit_plan, &test_plan)));
            arm.quant_rel = rel;
            arm.quant_rho = rho;
            paired.push((label, arm));
        }
        let n = paired
            .iter()
            .map(|(_, a)| a.cont_test_losses.len())
            .min()
            .unwrap_or(0);
        // The gate's quantity: the logit map reads the served weights. The content map's
        // difference is kept as the identity check the correction declares.
        paired_diff = (0..n)
            .map(|i| paired[1].1.conf_test_losses[i] - paired[0].1.conf_test_losses[i])
            .collect();
        paired_cont_diff = (0..n)
            .map(|i| paired[1].1.cont_test_losses[i] - paired[0].1.cont_test_losses[i])
            .collect();
    }
    // Stage 22 (declared 2026-12-13m): Stage 2b's angular grid on the same members — the
    // direction of each row of `head.layers()[0].1` values, one radius per row, `4` bits.
    let angular = {
        let raw = split_thetas()?;
        let blocks = weight_blocks(&head.layers());
        let cols = head.layers()[0].1;
        let mut rel = 0.0f64;
        let mut rho = 0.0f64;
        let thetas: Vec<Vec<f32>> = raw
            .iter()
            .map(|t| {
                let mut served = t.clone();
                for &(start, len) in &blocks {
                    let q = quantize_angular(&t[start..start + len], cols.min(len), 4);
                    rel += q.rel_err;
                    rho += q.rho;
                    served[start..start + len].copy_from_slice(&q.values);
                }
                served
            })
            .collect();
        let acc = seen_acc(&thetas)?;
        let mut arm = arm_from(thetas, acc, family ^ 0x2222, None);
        let nb = (MEMBERS * blocks.len()) as f64;
        arm.quant_rel = rel / nb;
        arm.quant_rho = rho / nb;
        arm
    };
    // Stage 27 (declared 2026-12-13r): the learned codebook on the same members, paired per
    // item with `int4` on the Stage 21 shared plan. `int4` is rebuilt here from the same plan
    // and seed, so its numbers must reproduce Stage 21's — a check on the pairing itself.
    let (codebook, codebook_int4, cb_per_value, i4_per_value) = {
        let raw = split_thetas()?;
        let blocks = weight_blocks(&head.layers());
        // Declaration arithmetic, recomputed here from the measured sizes.
        let params = raw.first().map(|t| t.len()).unwrap_or(0);
        let weight_len: usize = blocks.iter().map(|&(_, len)| len).sum();
        let bias_len = params.saturating_sub(weight_len);
        let cb_per_value = (codebook_bits(weight_len, CB_BLOCK, CB_BITS) + 32.0 * bias_len as f64)
            / params.max(1) as f64;
        let i4_per_value = (4.0 * params as f64 + 32.0 * (params.div_ceil(QUANT_BLOCK)) as f64)
            / params.max(1) as f64;
        let mut rel = 0.0f64;
        let mut rho = 0.0f64;
        let thetas: Vec<Vec<f32>> = raw
            .iter()
            .map(|t| {
                let mut served = t.clone();
                for &(start, len) in &blocks {
                    let q = quantize_codebook(&t[start..start + len], CB_BLOCK, CB_BITS);
                    rel += q.rel_err;
                    rho += q.rho;
                    served[start..start + len].copy_from_slice(&q.values);
                }
                served
            })
            .collect();
        // The shared item plan, exactly as Stage 21 built it.
        let fp = serve(&raw, 0, false).0;
        let fp_fit: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| {
                head.proba_rows(t, x_fit, n_fit)
                    .expect("codebook fit probs")
            })
            .collect();
        let fp_test: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| {
                head.proba_rows(t, x_test, n_test)
                    .expect("codebook test probs")
            })
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x2121);
        let fit_plan = plan_of(&fp_fit, n_fit, FIT_DRAWS, &mut rng);
        let test_plan = plan_of(&fp_test, n_test, GATE_SETS, &mut rng);
        let mut arms: Vec<PrefArm> = Vec::with_capacity(2);
        for served in [serve(&raw, 4, false), (thetas, rel, rho)] {
            let (t, r, rr) = served;
            let acc = seen_acc(&t)?;
            let mut arm = arm_from(t, acc, family ^ 0x2121, Some((&fit_plan, &test_plan)));
            arm.quant_rel = r / MEMBERS as f64;
            arm.quant_rho = rr / MEMBERS as f64;
            arms.push(arm);
        }
        let cb = arms.pop().expect("codebook arm");
        let i4 = arms.pop().expect("int4 arm");
        (cb, i4, cb_per_value, i4_per_value)
    };
    // Stage 28 (declared 2026-12-13s): the sensitivity ladder. Every cell is built from the same
    // trained members and scored on the same shared plan, so each paired difference isolates
    // the served weights. `swap` serves the next member's weights — a wrong but plausible model.
    let damage: Vec<(&'static str, PrefArm)> = {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let fp_fit: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| head.proba_rows(t, x_fit, n_fit).expect("damage fit probs"))
            .collect();
        let fp_test: Vec<Vec<Vec<f64>>> = fp
            .iter()
            .map(|t| {
                head.proba_rows(t, x_test, n_test)
                    .expect("damage test probs")
            })
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x2121);
        let fit_plan = plan_of(&fp_fit, n_fit, FIT_DRAWS, &mut rng);
        let test_plan = plan_of(&fp_test, n_test, GATE_SETS, &mut rng);
        let swapped: Vec<Vec<f32>> = raw
            .iter()
            .enumerate()
            .map(|(j, _)| raw[(j + 1) % MEMBERS].clone())
            .collect();
        let (q8, rel8, rho8) = serve(&raw, 8, false);
        let (q4, rel4, rho4) = serve(&raw, 4, false);
        let (q2, rel2, rho2) = serve(&raw, 2, false);
        let mut out: Vec<(&'static str, PrefArm)> = Vec::with_capacity(5);
        for (label, thetas, rel, rho) in [
            ("fp32", fp, 0.0, 0.0),
            ("int8", q8, rel8, rho8),
            ("int4", q4, rel4, rho4),
            ("int2", q2, rel2, rho2),
            // The swap's relative error is its distance from the served vector, not zero.
            (
                "swap",
                swapped,
                raw.iter()
                    .enumerate()
                    .map(|(j, t)| {
                        let other = &raw[(j + 1) % MEMBERS];
                        let d = frobenius_diff_of(t, other);
                        d / frobenius(t).max(1e-12)
                    })
                    .sum::<f64>()
                    / MEMBERS as f64,
                1.0,
            ),
        ] {
            let acc = seen_acc(&thetas)?;
            let mut arm = arm_from(thetas, acc, family ^ 0x2121, Some((&fit_plan, &test_plan)));
            arm.quant_rel = rel;
            arm.quant_rho = rho;
            out.push((label, arm));
        }
        out
    };
    // Stage 29 (declared 2026-12-13t): one preference map, fit on the fp32 fit items and frozen,
    // applied to every cell's test items. The loss is then a function of the served logits only,
    // so a fidelity ordering is meaningful — Stage 28 showed that refitting per cell is not.
    let (frozen, frozen_aligned) = {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let probs_of = |thetas: &[Vec<f32>], x: &[f32], n: usize| -> Vec<Vec<Vec<f64>>> {
            thetas
                .iter()
                .map(|t| head.proba_rows(t, x, n).expect("frozen probs"))
                .collect()
        };
        let fp_fit = probs_of(&fp, x_fit, n_fit);
        let fp_test = probs_of(&fp, x_test, n_test);
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x2121);
        let fit_plan = plan_of(&fp_fit, n_fit, FIT_DRAWS, &mut rng);
        let test_plan = plan_of(&fp_test, n_test, GATE_SETS, &mut rng);
        let (fp_conf_fit, _, _) = items_from_plan(&fp_fit, x_fit, &fit_plan);
        let mut frozen_map = Preference::new();
        frozen_map.fit(&fp_conf_fit, 600, 0.05);
        let swapped: Vec<Vec<f32>> = raw
            .iter()
            .enumerate()
            .map(|(j, _)| raw[(j + 1) % MEMBERS].clone())
            .collect();
        let cells: [(&'static str, Vec<Vec<f32>>); 5] = [
            ("fp32", fp.clone()),
            ("int8", serve(&raw, 8, false).0),
            ("int4", serve(&raw, 4, false).0),
            ("int2", serve(&raw, 2, false).0),
            ("swap", swapped),
        ];
        let mut out: Vec<(&'static str, Vec<f64>)> = Vec::with_capacity(cells.len());
        for (label, thetas) in cells {
            let p_test = probs_of(&thetas, x_test, n_test);
            let mut losses = Vec::with_capacity(test_plan.len());
            for slot in &test_plan {
                let k = slot.judge;
                let r = slot.row;
                let cands: Vec<usize> = (0..MEMBERS).filter(|j| *j != k).collect();
                let z: Vec<f64> = cands
                    .iter()
                    .map(|j| safe_logit(p_test[*j][r][slot.answers[*j]]))
                    .collect();
                let w: f64 = cands
                    .iter()
                    .map(|j| p_test[k][r][slot.answers[*j]].max(0.0))
                    .sum();
                if w <= 0.0 {
                    continue;
                }
                let p = frozen_map.prob(&z);
                losses.push(-p.get(slot.chosen).copied().unwrap_or(0.0).max(1e-12).ln());
            }
            out.push((label, losses));
        }
        let n0 = out.first().map(|(_, v)| v.len()).unwrap_or(0);
        let aligned = n0 > 0 && out.iter().all(|(_, v)| v.len() == n0);
        (out, aligned)
    };
    // Stage 30 (declared 2026-12-13u): a plan whose favourite is the row's true class. The
    // label is `y[r]`, fixed by the data, so no served cell can draw or move its own label;
    // Stage 28 and 29 fail exactly because the split-row plan let it. Slates hold `MEMBERS`
    // distinct classes with the true one forced in, shuffled so its position is uniform. One
    // map is fit on the fp32 fit rows and frozen for every cell.
    let (external, external_aligned, external_map_b) = {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let probs_of = |thetas: &[Vec<f32>], x: &[f32], n: usize| -> Vec<Vec<Vec<f64>>> {
            thetas
                .iter()
                .map(|t| head.proba_rows(t, x, n).expect("external probs"))
                .collect()
        };
        // One slate per row: the true class plus `MEMBERS − 1` distinct other classes, then a
        // shuffle, so the true answer's position is uniform over the candidates.
        let slates_of = |truth: &[u32], rows: usize, rng: &mut rand::rngs::StdRng| {
            (0..rows)
                .map(|r| {
                    let mut out: Vec<usize> = vec![truth[r] as usize];
                    let mut pool: Vec<usize> =
                        (0..labels).filter(|c| *c != truth[r] as usize).collect();
                    for _ in 0..MEMBERS.saturating_sub(1) {
                        if pool.is_empty() {
                            break;
                        }
                        let pick = uniform_pick(rng, pool.len());
                        out.push(pool.swap_remove(pick));
                    }
                    for i in (1..out.len()).rev() {
                        let j = uniform_pick(rng, i + 1);
                        out.swap(i, j);
                    }
                    out
                })
                .collect::<Vec<Vec<usize>>>()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x3030);
        let fit_slates = slates_of(y_fit, n_fit, &mut rng);
        let test_slates = slates_of(y_test, n_test, &mut rng);
        // The judge's own probability of each candidate, in log space; `chosen` is where the
        // true class sits in the slate.
        let items_for = |probs: &Vec<Vec<Vec<f64>>>,
                         slates: &[Vec<usize>],
                         truth: &[u32]|
         -> Vec<PreferenceItem> {
            let mut out: Vec<PreferenceItem> = Vec::with_capacity(slates.len() * MEMBERS);
            for (r, ans) in slates.iter().enumerate() {
                let chosen = ans
                    .iter()
                    .position(|a| *a == truth[r] as usize)
                    .unwrap_or(0);
                for k in 0..MEMBERS {
                    let z: Vec<f64> = ans.iter().map(|a| safe_logit(probs[k][r][*a])).collect();
                    out.push((z, chosen));
                }
            }
            out
        };
        let fp_fit = probs_of(&fp, x_fit, n_fit);
        let mut frozen_map = Preference::new();
        frozen_map.fit(&items_for(&fp_fit, &fit_slates, y_fit), 600, 0.05);
        let swapped: Vec<Vec<f32>> = raw
            .iter()
            .enumerate()
            .map(|(j, _)| raw[(j + 1) % MEMBERS].clone())
            .collect();
        let cells: [(&'static str, Vec<Vec<f32>>); 5] = [
            ("fp32", fp.clone()),
            ("int8", serve(&raw, 8, false).0),
            ("int4", serve(&raw, 4, false).0),
            ("int2", serve(&raw, 2, false).0),
            ("swap", swapped),
        ];
        let mut out: Vec<(&'static str, Vec<f64>)> = Vec::with_capacity(cells.len());
        for (label, thetas) in cells {
            let p_test = probs_of(&thetas, x_test, n_test);
            let items = items_for(&p_test, &test_slates, y_test);
            let losses = items
                .iter()
                .map(|(z, chosen)| {
                    let p = frozen_map.prob(z);
                    -p.get(*chosen).copied().unwrap_or(0.0).max(1e-12).ln()
                })
                .collect::<Vec<f64>>();
            out.push((label, losses));
        }
        let n0 = out.first().map(|(_, v)| v.len()).unwrap_or(0);
        let aligned = n0 > 0 && out.iter().all(|(_, v)| v.len() == n0);
        (out, aligned, frozen_map.b)
    };
    // Stage 31 (declared 2026-12-13v): Stage 30's plan and label, with a power control that
    // changes the SERVED SET rather than permuting it. `weak` is a different model — the same
    // seeds trained for `WEAK_MEMBER_STEPS` — so the item set is not invariant. `swap` stays in
    // the list as a diagnostic row; it is zero by construction and carries no gate.
    let (weakmodel, weakmodel_aligned, weakmodel_map_b) = {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let probs_of = |thetas: &[Vec<f32>], x: &[f32], n: usize| -> Vec<Vec<Vec<f64>>> {
            thetas
                .iter()
                .map(|t| head.proba_rows(t, x, n).expect("weak probs"))
                .collect()
        };
        // The slates must be drawn in the same order as Stage 30, from the same seed, so the
        // fp32/int8/int4/int2 rows reproduce that stage's numbers exactly.
        let slates_of = |truth: &[u32], rows: usize, rng: &mut rand::rngs::StdRng| {
            (0..rows)
                .map(|r| {
                    let mut out: Vec<usize> = vec![truth[r] as usize];
                    let mut pool: Vec<usize> =
                        (0..labels).filter(|c| *c != truth[r] as usize).collect();
                    for _ in 0..MEMBERS.saturating_sub(1) {
                        if pool.is_empty() {
                            break;
                        }
                        let pick = uniform_pick(rng, pool.len());
                        out.push(pool.swap_remove(pick));
                    }
                    for i in (1..out.len()).rev() {
                        let j = uniform_pick(rng, i + 1);
                        out.swap(i, j);
                    }
                    out
                })
                .collect::<Vec<Vec<usize>>>()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x3030);
        let fit_slates = slates_of(y_fit, n_fit, &mut rng);
        let test_slates = slates_of(y_test, n_test, &mut rng);
        let items_for = |probs: &Vec<Vec<Vec<f64>>>,
                         slates: &[Vec<usize>],
                         truth: &[u32]|
         -> Vec<PreferenceItem> {
            let mut out: Vec<PreferenceItem> = Vec::with_capacity(slates.len() * MEMBERS);
            for (r, ans) in slates.iter().enumerate() {
                let chosen = ans
                    .iter()
                    .position(|a| *a == truth[r] as usize)
                    .unwrap_or(0);
                for k in 0..MEMBERS {
                    let z: Vec<f64> = ans.iter().map(|a| safe_logit(probs[k][r][*a])).collect();
                    out.push((z, chosen));
                }
            }
            out
        };
        let fp_fit = probs_of(&fp, x_fit, n_fit);
        let mut frozen_map = Preference::new();
        frozen_map.fit(&items_for(&fp_fit, &fit_slates, y_fit), 600, 0.05);
        // The weak members: the same initialisation and seeds, `WEAK_MEMBER_STEPS` of Adam.
        let weak_thetas: Vec<Vec<f32>> = (0..MEMBERS)
            .map(|k| {
                train_steps(
                    &head,
                    head.flat_size(),
                    family + 11 * k as u64,
                    WEAK_MEMBER_STEPS,
                    None,
                )
            })
            .collect();
        let swapped: Vec<Vec<f32>> = raw
            .iter()
            .enumerate()
            .map(|(j, _)| raw[(j + 1) % MEMBERS].clone())
            .collect();
        let cells: [(&'static str, Vec<Vec<f32>>); 7] = [
            ("fp32", fp.clone()),
            ("int8", serve(&raw, 8, false).0),
            ("int4", serve(&raw, 4, false).0),
            ("int2", serve(&raw, 2, false).0),
            ("weak", weak_thetas),
            ("swap", swapped),
            // Stage 32 (declared 2026-12-14a): the arm's sensitivity anchor. Zero training
            // steps, so the members serve the initialisation noise only. No one would serve
            // this; it exists to show that the arm responds at all.
            (
                "random",
                (0..MEMBERS)
                    .map(|k| train_steps(&head, head.flat_size(), family + 11 * k as u64, 0, None))
                    .collect(),
            ),
        ];
        let mut out: Vec<(&'static str, Vec<f64>)> = Vec::with_capacity(cells.len());
        for (label, thetas) in cells {
            let p_test = probs_of(&thetas, x_test, n_test);
            let items = items_for(&p_test, &test_slates, y_test);
            let losses = items
                .iter()
                .map(|(z, chosen)| {
                    let p = frozen_map.prob(z);
                    -p.get(*chosen).copied().unwrap_or(0.0).max(1e-12).ln()
                })
                .collect::<Vec<f64>>();
            out.push((label, losses));
        }
        let n0 = out.first().map(|(_, v)| v.len()).unwrap_or(0);
        let aligned = n0 > 0 && out.iter().all(|(_, v)| v.len() == n0);
        (out, aligned, frozen_map.b)
    };
    // Stage 23 (declared 2026-12-13n): one student per teacher set, both scored against the
    // fp32 teacher ensemble. The student sees sampled labels from the teacher mean, so the
    // served weights reach it only through what the teachers propose.
    let (students, teacher_js, distill_sweep, soft_students, soft_sweep) = {
        let raw = split_thetas()?;
        let fp = serve(&raw, 0, false).0;
        let q4 = serve(&raw, 4, false).0;
        let fit_of = |thetas: &[Vec<f32>]| -> Vec<Vec<Vec<f64>>> {
            thetas
                .iter()
                .map(|t| head.proba_rows(t, x_fit, n_fit).expect("teacher fit probs"))
                .collect()
        };
        let test_of = |thetas: &[Vec<f32>]| -> Vec<Vec<Vec<f64>>> {
            thetas
                .iter()
                .map(|t| {
                    head.proba_rows(t, x_test, n_test)
                        .expect("teacher test probs")
                })
                .collect()
        };
        let fp_fit_mean = mean_probs(&fit_of(&fp), n_fit);
        let q4_fit_mean = mean_probs(&fit_of(&q4), n_fit);
        let fp_test_mean = mean_probs(&test_of(&fp), n_test);
        let q4_test_mean = mean_probs(&test_of(&q4), n_test);
        let distill = |teacher: &[Vec<f64>],
                       steps: usize,
                       seed: u64|
         -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut rng = rand::rngs::StdRng::seed_from_u64(family ^ 0x2323);
            let mut rows: Vec<(Vec<f32>, u32, bool)> = Vec::with_capacity(n_fit * FIT_DRAWS);
            for r in 0..n_fit {
                for _ in 0..FIT_DRAWS {
                    let a = sample(&mut rng, &teacher[r]);
                    rows.push((x_fit[r * dim..(r + 1) * dim].to_vec(), a as u32, false));
                }
            }
            // The split needs a non-empty test side; these rows are flagged and the training
            // loop reads only the train split, exactly as the member tables above.
            for r in 0..n_test {
                rows.push((x_test[r * dim..(r + 1) * dim].to_vec(), y_test[r], true));
            }
            let subset = EmbeddingTable::from_rows(dim, classes, &rows)?;
            let h = MlpHeadPotential::new_with_loss(&subset, &HIDDEN, LossKind::Nll)?;
            Ok(train_steps(&h, h.flat_size(), seed, steps, None))
        };
        let mut sweep: Vec<(usize, Vec<StudentArm>)> = Vec::with_capacity(DISTILL_STEPS.len());
        for &steps in DISTILL_STEPS.iter() {
            let mut students: Vec<StudentArm> = Vec::with_capacity(2);
            for (label, teacher, seed) in [
                ("fp32", &fp_fit_mean, family + 0x2300),
                ("int4", &q4_fit_mean, family + 0x2301),
            ] {
                let t = distill(teacher, steps, seed)?;
                let p = head.proba_rows(&t, x_test, n_test)?;
                let acc = acc_of(&p, y_test);
                let nll = p
                    .iter()
                    .enumerate()
                    .map(|(r, row)| {
                        -row.get(y_test[r] as usize)
                            .copied()
                            .unwrap_or(0.0)
                            .max(1e-12)
                            .ln()
                    })
                    .sum::<f64>()
                    / n_test.max(1) as f64;
                let js = p
                    .iter()
                    .enumerate()
                    .map(|(r, row)| js_divergence(row, &fp_test_mean[r]))
                    .collect();
                students.push(StudentArm {
                    label,
                    acc,
                    nll,
                    js,
                });
            }
            sweep.push((steps, students));
        }
        let teacher_js = q4_test_mean
            .iter()
            .enumerate()
            .map(|(r, row)| js_divergence(row, &fp_test_mean[r]))
            .collect();
        // The first budget is Stage 23's, so its pair is the one that arm logs.
        let students = sweep.first().map(|(_, s)| s.clone()).unwrap_or_default();
        // Stage 25 (declared 2026-12-13p): the same teachers, but the student's loss reads the
        // teacher mean directly — one row per fit item, no sampling — so the objective measures
        // the same quantity the score does.
        let soft = |teacher: &[Vec<f64>],
                    steps: usize,
                    seed: u64|
         -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut rows: Vec<(Vec<f32>, u32, bool)> = Vec::with_capacity(n_fit + n_test);
            for r in 0..n_fit {
                let best = (0..teacher[r].len())
                    .max_by(|a, b| teacher[r][*a].total_cmp(&teacher[r][*b]))
                    .unwrap_or(0);
                rows.push((x_fit[r * dim..(r + 1) * dim].to_vec(), best as u32, false));
            }
            for r in 0..n_test {
                rows.push((x_test[r * dim..(r + 1) * dim].to_vec(), y_test[r], true));
            }
            let subset = EmbeddingTable::from_rows(dim, classes, &rows)?;
            let targets: Vec<f32> = teacher
                .iter()
                .take(n_fit)
                .flatten()
                .map(|v| *v as f32)
                .collect();
            let h = MlpHeadPotential::new_with_loss(&subset, &HIDDEN, LossKind::Soft)?
                .with_soft_targets(targets.clone())?;
            Ok(train_steps(&h, h.flat_size(), seed, steps, None))
        };
        let mut soft_sweep: Vec<(usize, Vec<StudentArm>)> = Vec::with_capacity(SOFT_STEPS.len());
        for &steps in SOFT_STEPS.iter() {
            let mut soft_students: Vec<StudentArm> = Vec::with_capacity(2);
            for (label, teacher, seed) in [
                ("fp32", &fp_fit_mean, family + 0x2400),
                ("int4", &q4_fit_mean, family + 0x2401),
            ] {
                let t = soft(teacher, steps, seed)?;
                let p = head.proba_rows(&t, x_test, n_test)?;
                let acc = acc_of(&p, y_test);
                let nll = p
                    .iter()
                    .enumerate()
                    .map(|(r, row)| {
                        -row.get(y_test[r] as usize)
                            .copied()
                            .unwrap_or(0.0)
                            .max(1e-12)
                            .ln()
                    })
                    .sum::<f64>()
                    / n_test.max(1) as f64;
                let js = p
                    .iter()
                    .enumerate()
                    .map(|(r, row)| js_divergence(row, &fp_test_mean[r]))
                    .collect();
                soft_students.push(StudentArm {
                    label,
                    acc,
                    nll,
                    js,
                });
            }
            soft_sweep.push((steps, soft_students));
        }
        // The first budget is Stage 25's, so its pair is the one that arm logs.
        let soft_students = soft_sweep
            .first()
            .map(|(_, s)| s.clone())
            .unwrap_or_default();
        (students, teacher_js, sweep, soft_students, soft_sweep)
    };

    // Stage 7g (declared 2026-12-12t): the joint "two or more correct" event from the
    // calibrated marginals, with the dependence weight fitted on calibration-row sets.
    let mut rng_joint = rand::rngs::StdRng::seed_from_u64(family ^ 0x9090);
    let peer = |probs: &Vec<Vec<Vec<f64>>>, j: usize, r: usize, a: usize| -> f64 {
        let mut acc = 0.0;
        let mut n = 0usize;
        for (k, c) in cal.iter().enumerate() {
            if k != j {
                acc += c.prob(probs[j][r][a]);
                n += 1;
            }
        }
        acc / n.max(1) as f64
    };
    let mut cal_sets: Vec<Vec<f64>> = Vec::new();
    let mut cal_ok: Vec<Vec<bool>> = Vec::new();
    for r in 0..n_cal {
        let y = y_cal[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_joint, &probs_cal[j][r]))
                .collect();
            cal_sets.push(
                (0..MEMBERS)
                    .map(|j| peer(&probs_cal, j, r, answers[j]))
                    .collect(),
            );
            cal_ok.push((0..MEMBERS).map(|j| answers[j] as u32 == y).collect());
        }
    }
    let w_joint = fit_dependence(&cal_sets, measured_pair_moment(&cal_ok));
    let cal_event = cal_ok
        .iter()
        .map(|s| f64::from((s.iter().filter(|&&b| b).count() >= 2) as u8))
        .sum::<f64>()
        / cal_ok.len().max(1) as f64;
    let mut j_model: Vec<f64> = Vec::new();
    let mut j_indep: Vec<f64> = Vec::new();
    let mut event: Vec<f64> = Vec::new();
    let mut observed: Vec<Vec<bool>> = Vec::new();
    let mut viol_joint = 0usize;
    for r in 0..n_test {
        let y = y_test[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_joint, &probs_test[j][r]))
                .collect();
            let p: Vec<f64> = (0..MEMBERS)
                .map(|j| peer(&probs_test, j, r, answers[j]))
                .collect();
            let ok: Vec<bool> = (0..MEMBERS).map(|j| answers[j] as u32 == y).collect();
            let jm = joint_at_least_two(&p, w_joint);
            if !coherent(&p, jm) {
                viol_joint += 1;
            }
            j_model.push(jm);
            j_indep.push(joint_at_least_two(&p, 0.0));
            event.push(f64::from((ok.iter().filter(|&&b| b).count() >= 2) as u8));
            observed.push(ok);
        }
    }
    // Stage 7i (declared 2026-12-12v): the review gate, on these same sets.
    const TAU: f64 = 0.9;
    let auc_j = auc(&j_model, &event);
    let auc_i = auc(&j_indep, &event);
    let mut acc_n = 0usize;
    let mut acc_bad = 0usize;
    let mut esc_n = 0usize;
    let mut esc_bad = 0usize;
    for (jm, e) in j_model.iter().zip(&event) {
        if *jm >= TAU {
            acc_n += 1;
            if *e <= 0.5 {
                acc_bad += 1;
            }
        } else {
            esc_n += 1;
            if *e <= 0.5 {
                esc_bad += 1;
            }
        }
    }
    let tau_cov = acc_n as f64 / j_model.len().max(1) as f64;
    let tau_err_acc = acc_bad as f64 / acc_n.max(1) as f64;
    let tau_err_esc = esc_bad as f64 / esc_n.max(1) as f64;

    // Stage 7j (declared 2026-12-12w): the coverage-risk curve at five fixed thresholds.
    let mut curve: Vec<(f64, f64, f64, f64)> = Vec::new();
    for tau in TAUS {
        let mut cn = 0usize;
        let mut cbad = 0usize;
        let mut en = 0usize;
        let mut ebad = 0usize;
        for (jm, e) in j_model.iter().zip(&event) {
            if *jm >= tau {
                cn += 1;
                if *e <= 0.5 {
                    cbad += 1;
                }
            } else {
                en += 1;
                if *e <= 0.5 {
                    ebad += 1;
                }
            }
        }
        curve.push((
            tau,
            cn as f64 / j_model.len().max(1) as f64,
            if cn == 0 {
                0.0
            } else {
                cbad as f64 / cn as f64
            },
            if en == 0 {
                0.0
            } else {
                ebad as f64 / en as f64
            },
        ));
    }

    let jb = |v: &[f64]| -> f64 {
        v.iter()
            .zip(&event)
            .map(|(j, e)| (j - e) * (j - e))
            .sum::<f64>()
            / v.len().max(1) as f64
    };
    let j_base_vec = vec![cal_event; event.len()];
    let jg_model = jb(&j_model);
    let jg_indep = jb(&j_indep);
    let jg_base = jb(&j_base_vec);
    let observed_co = measured_pair_moment(&observed);
    let gate_event = event.iter().sum::<f64>() / event.len().max(1) as f64;

    let mut d_row_cal_b: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    let mut d_row_cal_own: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    for ((r, ok, pc, po), (_, _, pb, _)) in cal_items.iter().zip(&bonly_items) {
        d_row_cal_b[*r].push(loss(*pc, *ok) - loss(*pb, *ok));
        d_row_cal_own[*r].push(loss(*pc, *ok) - loss(*po, *ok));
    }
    let (d_cal_b, d_cal_b_se) = mean_se(&d_row_cal_b.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_cal_own, _) = mean_se(&d_row_cal_own.iter().map(|v| lmean(v)).collect::<Vec<_>>());

    // Stage 7e (declared 2026-12-12o): Stage 7's own features and a
    // capacity-controlled prompt arm, on the same rows as 7d.
    let sel = {
        let rows: Vec<Vec<f64>> = (0..n_fit).map(|r| std_row(x_fit, r)).collect();
        let labels: Vec<usize> = y_fit.iter().map(|&y| y as usize).collect();
        select_by_correlation(&rows, &labels, 4)
    };
    let feats_c = |x: &[f32], r: usize, a: usize, z: f64| {
        let mut v = pair_features(&[], a, classes);
        v.push(z);
        for &d in &sel {
            v.push((f64::from(x[r * dim + d]) - mean[d]) / std[d]);
        }
        v
    };
    let mut items_a2: Vec<Vec<(usize, Vec<f64>, bool)>> = vec![Vec::new(); MEMBERS];
    let mut items_c: Vec<Vec<(usize, Vec<f64>, bool)>> = vec![Vec::new(); MEMBERS];
    for &(j, r, a, pj, ok) in &raw_eval {
        let za = feats(x_cal, r, a);
        let zc = feats_c(x_cal, r, a, zstd(pj));
        for k in 0..MEMBERS {
            if k != j {
                items_a2[k].push((j, za.clone(), ok));
                items_c[k].push((j, zc.clone(), ok));
            }
        }
    }
    let mut a2: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    let mut cap: Vec<Evaluator> = Vec::with_capacity(MEMBERS);
    for k in 0..MEMBERS {
        let mut e = Evaluator::new(fdim, family + 23 * k as u64);
        e.fit_cross(k, &items_a2[k], BELIEF_STEPS, BELIEF_LR, family + k as u64)?;
        let mut f = Evaluator::new(classes + 1 + sel.len(), family + 29 * k as u64);
        f.fit_cross(k, &items_c[k], BELIEF_STEPS, BELIEF_LR, family + k as u64)?;
        a2.push(e);
        cap.push(f);
    }
    let mut a2_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    let mut c_items: Vec<(usize, bool, f64, f64)> = Vec::new();
    for r in 0..n_test {
        let y = y_test[r];
        for _ in 0..GATE_SETS {
            let answers: Vec<usize> = (0..MEMBERS)
                .map(|j| sample(&mut rng_ev, &probs_test[j][r]))
                .collect();
            for j in 0..MEMBERS {
                let po = probs_test[j][r][answers[j]];
                let za = feats(x_test, r, answers[j]);
                let zc = feats_c(x_test, r, answers[j], zstd(po));
                let mut acc_a = 0.0;
                let mut acc_c = 0.0;
                let mut n = 0usize;
                for k in 0..MEMBERS {
                    if k != j {
                        check_pair(k, j)?;
                        acc_a += a2[k].prob(&za);
                        acc_c += cap[k].prob(&zc);
                        n += 1;
                    }
                }
                let ok = answers[j] as u32 == y;
                a2_items.push((r, ok, acc_a / n as f64, po));
                c_items.push((r, ok, acc_c / n as f64, po));
            }
        }
    }

    let mut d_row: Vec<Vec<f64>> = vec![Vec::new(); n_cal];
    let mut d_row_rl: Vec<Vec<f64>> = vec![Vec::new(); n_cal];
    for ((r, ok, pc, po), (_, _, pc_rl, _)) in sup_items.iter().zip(&rl_items) {
        d_row[*r].push(loss(*pc, *ok) - loss(*po, *ok));
        d_row_rl[*r].push(loss(*pc_rl, *ok) - loss(*po, *ok));
    }
    let (d_nll, d_nll_se) = mean_se(&d_row.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_nll_rl, _) = mean_se(&d_row_rl.iter().map(|v| lmean(v)).collect::<Vec<_>>());

    // Stage 7b/7d paired rows: arm A and arm B against the proposer's own
    // number, and A against B.
    let mut d_row_b: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    let mut d_row_bo: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    let mut d_row_ab: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    for ((r, ok, pc_b, po), (_, _, pc_bo, _)) in bel_items.iter().zip(&bonly_items) {
        d_row_b[*r].push(loss(*pc_b, *ok) - loss(*po, *ok));
        d_row_bo[*r].push(loss(*pc_bo, *ok) - loss(*po, *ok));
        d_row_ab[*r].push(loss(*pc_b, *ok) - loss(*pc_bo, *ok));
    }
    let (d_nll_bel, d_nll_bel_se) = mean_se(&d_row_b.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_nll_bonly, _) = mean_se(&d_row_bo.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_nll_ab, d_nll_ab_se) = mean_se(&d_row_ab.iter().map(|v| lmean(v)).collect::<Vec<_>>());

    // Stage 7e paired rows: A′ against arm B, arm C against arm B and against
    // the proposer's own number.
    let mut d_row_a2b: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    let mut d_row_cb: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    let mut d_row_cown: Vec<Vec<f64>> = vec![Vec::new(); n_test];
    for (((r, ok, pa, po), (_, _, pc_, _)), (_, _, pb, _)) in
        a2_items.iter().zip(&c_items).zip(&bonly_items)
    {
        d_row_a2b[*r].push(loss(*pa, *ok) - loss(*pb, *ok));
        d_row_cb[*r].push(loss(*pc_, *ok) - loss(*pb, *ok));
        d_row_cown[*r].push(loss(*pc_, *ok) - loss(*po, *ok));
    }
    let (d_nll_a2b, d_nll_a2b_se) =
        mean_se(&d_row_a2b.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_nll_cb, d_nll_cb_se) = mean_se(&d_row_cb.iter().map(|v| lmean(v)).collect::<Vec<_>>());
    let (d_nll_cown, _) = mean_se(&d_row_cown.iter().map(|v| lmean(v)).collect::<Vec<_>>());

    // Stage 7c void clause: NLL of the constant base rate on the same rows.
    let rate =
        bel_items.iter().filter(|(_, ok, _, _)| *ok).count() as f64 / bel_items.len().max(1) as f64;
    let bel_floor = bel_items
        .iter()
        .map(|(_, ok, _, _)| loss(rate, *ok))
        .sum::<f64>()
        / bel_items.len().max(1) as f64;

    let ece_of = |items: &[(usize, bool, f64, f64)], idx: usize| {
        let conf: Vec<f64> = items
            .iter()
            .map(|it| if idx == 2 { it.2 } else { it.3 })
            .collect();
        let ok: Vec<bool> = items.iter().map(|it| it.1).collect();
        reliability(&conf, &ok).1
    };

    let w_fit = fit_dependence(&p_sets, measured_pair_moment(&y_sets));
    let mut model = Vec::with_capacity(p_sets.len());
    let mut indep = Vec::with_capacity(p_sets.len());
    let mut event = Vec::with_capacity(p_sets.len());
    let mut violations = 0usize;
    for (p, y) in p_sets.iter().zip(&y_sets) {
        let jm = joint_at_least_two(p, w_fit);
        let ji = joint_at_least_two(p, 0.0);
        if !coherent(p, jm) {
            violations += 1;
        }
        model.push(jm);
        indep.push(ji);
        event.push(f64::from((y.iter().filter(|&&b| b).count() >= 2) as u8));
    }
    let base = lmean(&event);
    let brier = |v: &[f64]| -> f64 {
        v.iter()
            .zip(&event)
            .map(|(j, e)| (j - e) * (j - e))
            .sum::<f64>()
            / v.len().max(1) as f64
    };
    let base_vec = vec![base; event.len()];

    Ok(FamilyReading {
        family,
        ece_cross: ece_of(&sup_items, 2),
        ece_own: ece_of(&sup_items, 3),
        nll_cross: sup_items
            .iter()
            .map(|(_, y, pc, _)| loss(*pc, *y))
            .sum::<f64>()
            / sup_items.len() as f64,
        nll_own: sup_items
            .iter()
            .map(|(_, y, _, po)| loss(*po, *y))
            .sum::<f64>()
            / sup_items.len() as f64,
        d_nll,
        d_nll_se,
        j_brier_model: brier(&model),
        j_brier_indep: brier(&indep),
        j_brier_base: brier(&base_vec),
        w_fit,
        violations,
        ece_cross_rl: ece_of(&rl_items, 2),
        nll_cross_rl: rl_items
            .iter()
            .map(|(_, y, pc, _)| loss(*pc, *y))
            .sum::<f64>()
            / rl_items.len() as f64,
        d_nll_rl,
        self_nll_sup: leak_sup.log_score(&self_sup),
        self_nll_rl: leak_rl.log_score(&self_rl),
        cross_nll_leak_sup: leak_sup.log_score(&leak_cross_sup),
        cross_nll_leak_rl: leak_rl.log_score(&leak_cross_rl),
        evaluator_bytes: fdim * 8 + 8,
        bel_ece: ece_of(&bel_items, 2),
        bel_nll: bel_items
            .iter()
            .map(|(_, y, pc, _)| loss(*pc, *y))
            .sum::<f64>()
            / bel_items.len() as f64,
        bel_floor,
        train_rate,
        gate_rate,
        a2_nll: a2_items
            .iter()
            .map(|(_, y, p, _)| loss(*p, *y))
            .sum::<f64>()
            / a2_items.len() as f64,
        a2_ece: ece_of(&a2_items, 2),
        d_nll_a2b,
        d_nll_a2b_se,
        c_nll: c_items.iter().map(|(_, y, p, _)| loss(*p, *y)).sum::<f64>() / c_items.len() as f64,
        c_ece: ece_of(&c_items, 2),
        d_nll_cb,
        d_nll_cb_se,
        d_nll_cown,
        selected: sel.clone(),
        cal_nll: cal_items
            .iter()
            .map(|(_, y, p, _)| loss(*p, *y))
            .sum::<f64>()
            / cal_items.len() as f64,
        cal_ece: ece_of(&cal_items, 2),
        d_cal_b,
        d_cal_b_se,
        d_cal_own,
        cal_bytes: cal.first().map(|c| c.bytes()).unwrap_or(0),
        w_joint,
        jg_model,
        jg_indep,
        jg_base,
        viol_joint,
        cal_event,
        gate_event,
        observed_co,
        auc_j,
        auc_i,
        tau_cov,
        tau_err_acc,
        tau_err_esc,
        curve,
        pref_b: pref.b,
        pref_train_nll: pref_train,
        pref_hold_nll: pref_hold,
        pref_untrained_nll: pref_untrained,
        pref_uniform_nll: pref_uniform,
        pref_agree: pref_agree,
        pref_chance: pref_chance,
        pref_items_train: pref_items.len(),
        pref_items_test: pref_test.len(),
        pref_bytes,
        pref_id_b: pref_id.b,
        pref_id_c: pref_id.c,
        pref_id_train_nll: pref_id_train,
        pref_id_hold_nll: pref_id_hold,
        pref_id_shuf_nll: pref_id_shuf,
        pref_id_agree: pref_id_agree,
        pref_id_bytes: pref_id.bytes(),
        pref_id_span,
        pref_peer_tied,
        pref_peer_b: pref_peer.b,
        pref_peer_hold_nll: pref_peer_hold,
        pref_peer_shuf_nll: pref_peer_shuf,
        pref_peer_agree: pref_peer_agree,
        pref_cont_b: pref_cont.b,
        pref_cont_hold_nll: pref_cont_hold,
        pref_cont_shuf_nll: pref_cont_shuf,
        pref_cont_agree: pref_cont_agree,
        pref_cont_fit_tied: pref_cont_fit_tied,
        pref_cont_tied: pref_cont_tied,
        weak,
        nonfit,
        strong,
        sweep,
        overlap,
        quant,
        paired,
        paired_diff,
        paired_cont_diff,
        angular,
        codebook,
        codebook_int4,
        codebook_bits_per_value: cb_per_value,
        int4_bits_per_value: i4_per_value,
        damage,
        frozen,
        frozen_aligned,
        external,
        external_aligned,
        external_map_b,
        weakmodel,
        weakmodel_aligned,
        weakmodel_map_b,
        students,
        teacher_js,
        distill_sweep,
        soft_students,
        soft_sweep,
        strong_own,

        d_nll_bel,
        d_nll_bel_se,
        bonly_ece: ece_of(&bonly_items, 2),
        bonly_nll: bonly_items
            .iter()
            .map(|(_, y, pc, _)| loss(*pc, *y))
            .sum::<f64>()
            / bonly_items.len() as f64,
        d_nll_bonly,
        d_nll_ab,
        d_nll_ab_se,
    })
}

/// A weak-base preference arm's aggregate row: every mean and every paired
/// difference a gate reads. `which = 0` is Stage 13's arm, `1` is Stage 14's.
struct ArmStats {
    base_acc: (f64, f64),
    member_acc: (f64, f64),
    conf_b: (f64, f64),
    conf_train: (f64, f64),
    conf_hold: (f64, f64),
    conf_untrained: (f64, f64),
    conf_shuf: (f64, f64),
    conf_agree: (f64, f64),
    cont_b: (f64, f64),
    cont_hold: (f64, f64),
    cont_untrained: (f64, f64),
    cont_shuf: (f64, f64),
    cont_agree: (f64, f64),
    conf_tied: (f64, f64),
    cont_tied: (f64, f64),
    conf_test_tied: (f64, f64),
    cont_test_tied: (f64, f64),
    hold_b: (f64, f64),
    hold_b_min: (f64, f64),
    hold_b_max: (f64, f64),
    hold_nll: (f64, f64),
    hold_untrained: (f64, f64),
    hold_shuf: (f64, f64),
    hold_agree: (f64, f64),
    hold_tied: (f64, f64),
    hold_items: (f64, f64),
    hold_bad: (f64, f64),
    hold_folds: (f64, f64),
    d_a: (f64, f64),
    d_b: (f64, f64),
    d_c: (f64, f64),
    d_d: (f64, f64),
    d_e: (f64, f64),
    d_f: (f64, f64),
    d_g: (f64, f64),
    d_h: (f64, f64),
    d_i: (f64, f64),
    d_j: (f64, f64),
    d_k: (f64, f64),
    d_l: (f64, f64),
    d_m: (f64, f64),
}

/// Stage 19 (declared 2026-12-13j): the arm at overlap index `i`.
fn overlap_ref(r: &FamilyReading, i: usize) -> &PrefArm {
    &r.overlap[i].1
}

/// Stage 20 (declared 2026-12-13k): the arm at serving index `i`.
fn quant_ref(r: &FamilyReading, i: usize) -> &PrefArm {
    &r.quant[i].1
}

fn sweep_ref(r: &FamilyReading, i: usize) -> &PrefArm {
    &r.sweep[i].1
}

fn arm_ref(r: &FamilyReading, which: usize) -> &PrefArm {
    match which {
        0 => &r.weak,
        1 => &r.nonfit,
        _ => &r.strong,
    }
}

fn arm_stats(readings: &[FamilyReading], which: usize) -> ArmStats {
    let col = |f: &dyn Fn(&PrefArm) -> f64| -> Vec<f64> {
        readings.iter().map(|r| f(arm_ref(r, which))).collect()
    };
    let m = |v: &Vec<f64>| mean_se(v);
    let diff = |a: &Vec<f64>, b: &Vec<f64>| -> (f64, f64) {
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        mean_se(&d)
    };
    let uni = readings
        .iter()
        .map(|r| r.pref_uniform_nll)
        .collect::<Vec<f64>>();
    let ch = readings.iter().map(|r| r.pref_chance).collect::<Vec<f64>>();
    let conf_hold = col(&|a| a.conf_hold);
    let conf_untrained = col(&|a| a.conf_untrained);
    let cont_hold = col(&|a| a.cont_hold);
    let cont_untrained = col(&|a| a.cont_untrained);
    let cont_shuf = col(&|a| a.cont_shuf);
    let cont_agree = col(&|a| a.cont_agree);
    let hold_nll = col(&|a| a.hold_nll);
    let hold_untrained = col(&|a| a.hold_untrained);
    let hold_shuf = col(&|a| a.hold_shuf);
    let hold_agree = col(&|a| a.hold_agree);
    ArmStats {
        base_acc: m(&col(&|a| a.base_acc)),
        member_acc: m(&col(&|a| a.member_acc)),
        conf_b: m(&col(&|a| a.conf_b)),
        conf_train: m(&col(&|a| a.conf_train)),
        conf_hold: m(&conf_hold),
        conf_untrained: m(&conf_untrained),
        conf_shuf: m(&col(&|a| a.conf_shuf)),
        conf_agree: m(&col(&|a| a.conf_agree)),
        cont_b: m(&col(&|a| a.cont_b)),
        cont_hold: m(&cont_hold),
        cont_untrained: m(&cont_untrained),
        cont_shuf: m(&cont_shuf),
        cont_agree: m(&cont_agree),
        conf_tied: m(&col(&|a| a.conf_tied)),
        cont_tied: m(&col(&|a| a.cont_tied)),
        conf_test_tied: m(&col(&|a| a.conf_test_tied)),
        cont_test_tied: m(&col(&|a| a.cont_test_tied)),
        hold_b: m(&col(&|a| a.hold_b)),
        hold_b_min: m(&col(&|a| a.hold_b_min)),
        hold_b_max: m(&col(&|a| a.hold_b_max)),
        hold_nll: m(&hold_nll),
        hold_untrained: m(&hold_untrained),
        hold_shuf: m(&hold_shuf),
        hold_agree: m(&hold_agree),
        hold_tied: m(&col(&|a| a.hold_tied)),
        hold_items: m(&col(&|a| a.hold_items)),
        hold_bad: m(&col(&|a| a.hold_bad)),
        hold_folds: m(&col(&|a| a.hold_folds)),
        d_a: diff(&uni, &conf_hold),
        d_b: diff(&conf_untrained, &conf_hold),
        d_c: diff(&cont_untrained, &cont_hold),
        d_d: diff(&cont_shuf, &cont_hold),
        d_e: diff(&cont_agree, &ch),
        d_f: diff(&hold_untrained, &hold_nll),
        d_g: diff(&hold_shuf, &hold_nll),
        d_h: diff(&uni, &hold_nll),
        d_i: diff(&hold_agree, &ch),
        d_j: diff(&uni, &cont_hold),
        d_k: diff(&cont_untrained, &cont_hold),
        d_l: diff(&cont_shuf, &cont_hold),
        d_m: diff(&cont_agree, &ch),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    let mask = PairMask::new(MEMBERS);
    let refusal = check_pair(0, 0);
    println!(
        "Stage 7 — M={MEMBERS}, mask pairs={}, self-pair refusal: {}",
        mask.pairs().len(),
        match &refusal {
            Ok(()) => "ok".to_string(),
            Err(e) => e.to_string(),
        }
    );

    let mut readings = Vec::new();
    for &family in &FAMILIES {
        readings.push(run_family(family)?);
    }
    for r in &readings {
        println!(
            "family {}: ECE cross {:.4} own {:.4} | NLL cross {:.4} own {:.4} | dNLL {:.4}±{:.4} | J Brier model {:.4} indep {:.4} base {:.4} | w {:.3} | viol {} | RL ECE {:.4} NLL {:.4} dNLL {:.4} | leak self {:.4}/{:.4} cross {:.4}/{:.4}",
            r.family,
            r.ece_cross,
            r.ece_own,
            r.nll_cross,
            r.nll_own,
            r.d_nll,
            r.d_nll_se,
            r.j_brier_model,
            r.j_brier_indep,
            r.j_brier_base,
            r.w_fit,
            r.violations,
            r.ece_cross_rl,
            r.nll_cross_rl,
            r.d_nll_rl,
            r.self_nll_sup,
            r.self_nll_rl,
            r.cross_nll_leak_sup,
            r.cross_nll_leak_rl
        );
        println!(
            "  stage 7b: belief ECE {:.4} NLL {:.4} dNLL {:.4}±{:.4} | recal-only ECE {:.4} NLL {:.4} dNLL {:.4} | A vs B {:.4}±{:.4}",
            r.bel_ece,
            r.bel_nll,
            r.d_nll_bel,
            r.d_nll_bel_se,
            r.bonly_ece,
            r.bonly_nll,
            r.d_nll_bonly,
            r.d_nll_ab,
            r.d_nll_ab_se
        );
    }

    let agg = |f: &dyn Fn(&FamilyReading) -> f64| {
        let v: Vec<f64> = readings.iter().map(f).collect();
        mean_se(&v)
    };
    let ece_cross = agg(&|r| r.ece_cross);
    let nll_cross = agg(&|r| r.nll_cross);
    let nll_own = agg(&|r| r.nll_own);
    let d_nll = agg(&|r| r.d_nll);
    let j_model = agg(&|r| r.j_brier_model);
    let j_indep = agg(&|r| r.j_brier_indep);
    let j_base = agg(&|r| r.j_brier_base);
    let ece_rl = agg(&|r| r.ece_cross_rl);
    let d_nll_rl = agg(&|r| r.d_nll_rl);
    let w_fit = agg(&|r| r.w_fit);
    let violations: usize = readings.iter().map(|r| r.violations).sum();
    let bytes = readings.first().map(|r| r.evaluator_bytes).unwrap_or(0);

    let g9a = ece_cross.0 <= 0.05 && d_nll.0 < 0.0 && d_nll.0.abs() >= 2.0 * d_nll.1;
    let g9b = refusal.is_err() && mask.pairs().iter().all(|(j, p)| j != p);
    let paired_se = |a: &dyn Fn(&FamilyReading) -> f64, b: &dyn Fn(&FamilyReading) -> f64| {
        let d: Vec<f64> = readings.iter().map(|r| a(r) - b(r)).collect();
        mean_se(&d).1
    };
    let g9c = violations == 0
        && j_indep.0 - j_model.0 >= 2.0 * paired_se(&|r| r.j_brier_indep, &|r| r.j_brier_model)
        && j_base.0 - j_model.0 >= 2.0 * paired_se(&|r| r.j_brier_base, &|r| r.j_brier_model);
    let g9d = d_nll_rl.0 < 0.0 && d_nll_rl.0.abs() >= 2.0 * d_nll_rl.1 && ece_rl.0 < ece_cross.0;
    let rl_off_gain = agg(&|r| r.nll_cross - r.nll_cross_rl).0;
    let rl_self_gain = agg(&|r| r.self_nll_sup - r.self_nll_rl).0;
    let g9e = rl_off_gain >= rl_self_gain - 1e-6;

    // Stage 7b (declared 2026-12-12i): belief-aware evaluator vs the
    // recalibration-only comparator.
    let bel_ece = agg(&|r| r.bel_ece);
    let bel_nll = agg(&|r| r.bel_nll);
    let d_nll_bel = agg(&|r| r.d_nll_bel);
    let bonly_ece = agg(&|r| r.bonly_ece);
    let bonly_nll = agg(&|r| r.bonly_nll);
    let d_nll_bonly = agg(&|r| r.d_nll_bonly);
    let d_nll_ab = agg(&|r| r.d_nll_ab);
    let bel_floor = agg(&|r| r.bel_floor);
    let train_rate = agg(&|r| r.train_rate);
    let gate_rate = agg(&|r| r.gate_rate);
    let classes_present = train_rate.0 >= 0.05 && gate_rate.0 >= 0.05;
    let fits =
        classes_present && bel_nll.0 <= bel_floor.0 + 1e-9 && bonly_nll.0 <= bel_floor.0 + 1e-9;
    let g9f =
        fits && d_nll_bel.0 < 0.0 && d_nll_bel.0.abs() >= 2.0 * d_nll_bel.1 && bel_ece.0 <= 0.05;
    let g9g = fits && d_nll_ab.0 < 0.0 && d_nll_ab.0.abs() >= 2.0 * d_nll_ab.1;

    // Stage 7e: both arms on 7d's rows, gated against arm B.
    let a2_nll = agg(&|r| r.a2_nll);
    let a2_ece = agg(&|r| r.a2_ece);
    let d_a2b = agg(&|r| r.d_nll_a2b);
    let c_nll = agg(&|r| r.c_nll);
    let c_ece = agg(&|r| r.c_ece);
    let d_cb = agg(&|r| r.d_nll_cb);
    let d_cown = agg(&|r| r.d_nll_cown);
    let a2_fits = a2_nll.0 <= bel_floor.0 + 1e-9;
    let c_fits = c_nll.0 <= bel_floor.0 + 1e-9;
    let g9h = a2_fits && d_a2b.0 <= -2.0 * d_a2b.1;
    let g9i = c_fits && d_cb.0 <= -2.0 * d_cb.1;

    // Stage 7f: the shipped calibrator must not be worse than the measured arm B.
    let cal_nll = agg(&|r| r.cal_nll);
    let cal_ece = agg(&|r| r.cal_ece);
    let d_cal_b = agg(&|r| r.d_cal_b);
    let d_cal_own = agg(&|r| r.d_cal_own);
    let cal_bytes = readings.first().map(|r| r.cal_bytes).unwrap_or(0);
    let g9j = d_cal_b.0 <= 1e-9 && d_cal_own.0 < 0.0 && cal_bytes == 16;

    // Stage 7g: the joint event on the healthy rows.
    let jg_model = agg(&|r| r.jg_model);
    let jg_indep = agg(&|r| r.jg_indep);
    let jg_base = agg(&|r| r.jg_base);
    let w_joint = agg(&|r| r.w_joint);
    let viol_joint: usize = readings.iter().map(|r| r.viol_joint).sum();
    let cal_event = agg(&|r| r.cal_event);
    let gate_event = agg(&|r| r.gate_event);
    let observed_co = agg(&|r| r.observed_co);
    let g9k = viol_joint == 0
        && jg_base.0 - jg_model.0 >= 2.0 * paired_se(&|r| r.jg_base, &|r| r.jg_model);
    let g9l = w_joint.0 <= 1e-9
        || jg_indep.0 - jg_model.0 >= 2.0 * paired_se(&|r| r.jg_indep, &|r| r.jg_model);

    // Stage 7i: the review gate.
    let auc_j = agg(&|r| r.auc_j);
    let auc_i = agg(&|r| r.auc_i);
    let tau_cov = agg(&|r| r.tau_cov);
    let tau_err_acc = agg(&|r| r.tau_err_acc);
    let tau_err_esc = agg(&|r| r.tau_err_esc);
    let g9n = auc_j.0 - 0.5 >= 2.0 * auc_j.1;
    let g9o = auc_j.0 - auc_i.0 >= 2.0 * paired_se(&|r| r.auc_j, &|r| r.auc_i);

    println!("\nAggregate (mean ± se over 3 families):");
    println!(
        "  G9a ECE cross {:.4}±{:.4} (<= 0.05), NLL cross {:.4} own {:.4}, dNLL {:.4}±{:.4}",
        ece_cross.0, ece_cross.1, nll_cross.0, nll_own.0, d_nll.0, d_nll.1
    );
    println!(
        "  G9b self-pair refused {refusal:?}, mask pairs {}",
        mask.pairs().len()
    );
    println!(
        "  G9c J Brier model {:.4} indep {:.4} base {:.4}, violations {violations}, w {:.3}±{:.3}",
        j_model.0, j_indep.0, j_base.0, w_fit.0, w_fit.1
    );
    println!(
        "  G9d RL vs supervised: dNLL {:.4}±{:.4}, ECE {:.4} vs {:.4}",
        d_nll_rl.0, d_nll_rl.1, ece_rl.0, ece_cross.0
    );
    println!("  G9e RL off-diagonal gain {rl_off_gain:.4} vs self-pair gain {rl_self_gain:.4}");
    println!(
        "  G9f belief-aware: ECE {:.4}±{:.4} (<= 0.05), NLL {:.4}, dNLL {:.4}±{:.4}, base-rate floor {:.4} (fits: {fits})",
        bel_ece.0, bel_ece.1, bel_nll.0, d_nll_bel.0, d_nll_bel.1, bel_floor.0
    );
    println!(
        "  G9g recalibration-only: ECE {:.4}, NLL {:.4}, dNLL {:.4}±{:.4}; arm A vs arm B {:.4}±{:.4}",
        bonly_ece.0, bonly_nll.0, d_nll_bonly.0, d_nll_bonly.1, d_nll_ab.0, d_nll_ab.1
    );
    println!(
        "  row label rates: train {:.4} (cal rows), gate {:.4} (test rows); fits: {fits}",
        train_rate.0, gate_rate.0
    );
    println!(
        "  G9h stage-7 features on 7d rows: ECE {:.4}, NLL {:.4}, fits {a2_fits}, A' vs B {:.4}±{:.4}",
        a2_ece.0, a2_nll.0, d_a2b.0, d_a2b.1
    );
    println!(
        "  G9i capacity-controlled prompt arm: ECE {:.4}, NLL {:.4}, fits {c_fits}, C vs B {:.4}±{:.4}, C vs own {:.4}",
        c_ece.0, c_nll.0, d_cb.0, d_cb.1, d_cown.0
    );
    println!("  selected prompt coordinates: {:?}", readings[0].selected);
    println!(
        "  G9j calibrator: ECE {:.4}, NLL {:.4}, vs arm B {:.4}±{:.4}, vs own {:.4}, bytes {cal_bytes}",
        cal_ece.0, cal_nll.0, d_cal_b.0, d_cal_b.1, d_cal_own.0
    );
    println!(
        "  G9k/G9l joint event: Brier model {:.4} indep {:.4} base {:.4}, w {:.3}±{:.3}, violations {viol_joint}",
        jg_model.0, jg_indep.0, jg_base.0, w_joint.0, w_joint.1
    );
    println!(
        "  events: calibration {:.4}, gate {:.4}, observed co-correctness {:.4}",
        cal_event.0, gate_event.0, observed_co.0
    );
    println!(
        "  G9n/G9o review gate: AUC J {:.4}±{:.4} indep {:.4}, coverage@0.9 {:.4}, error accepted {:.4} escalated {:.4}",
        auc_j.0, auc_j.1, auc_i.0, tau_cov.0, tau_err_acc.0, tau_err_esc.0
    );
    println!(
        "  evaluator bytes per member {bytes}, ensemble {}",
        bytes * MEMBERS
    );
    println!(
        "  verdict: G9a {} G9b {} G9c {} G9d {} G9e {}",
        pass(g9a),
        pass(g9b),
        pass(g9c),
        pass(g9d),
        pass(g9e)
    );
    println!(
        "  stage 7b verdict: G9f {} G9g {} G9h {} G9i {} G9j {} G9k {} G9l {} G9n {} G9o {}",
        pass(g9f),
        pass(g9g),
        pass(g9h),
        pass(g9i),
        pass(g9j),
        pass(g9k),
        pass(g9l),
        pass(g9n),
        pass(g9o)
    );

    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    let mut f = File::create("logs/pcnl_hap_gates/cross_eval.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XEVAL_ROW",
            "family": r.family,
            "members": MEMBERS,
            "ece_cross": r.ece_cross,
            "ece_own": r.ece_own,
            "nll_cross": r.nll_cross,
            "nll_own": r.nll_own,
            "d_nll": r.d_nll,
            "d_nll_se": r.d_nll_se,
            "j_brier_model": r.j_brier_model,
            "j_brier_indep": r.j_brier_indep,
            "j_brier_base": r.j_brier_base,
            "w_fit": r.w_fit,
            "coherence_violations": r.violations,
            "ece_cross_rl": r.ece_cross_rl,
            "nll_cross_rl": r.nll_cross_rl,
            "d_nll_rl": r.d_nll_rl,
            "self_nll_sup": r.self_nll_sup,
            "self_nll_rl": r.self_nll_rl,
            "cross_nll_leak_sup": r.cross_nll_leak_sup,
            "cross_nll_leak_rl": r.cross_nll_leak_rl,
            "evaluator_bytes": r.evaluator_bytes,
        });
        writeln!(f, "{row}")?;
    }
    let verdict = serde_json::json!({
        "kind": "XEVAL_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9a": g9a,
        "g9b": g9b,
        "g9c": g9c,
        "g9d": g9d,
        "g9e": g9e,
        "ece_cross": ece_cross.0,
        "ece_cross_se": ece_cross.1,
        "d_nll": d_nll.0,
        "d_nll_se": d_nll.1,
        "j_brier_model": j_model.0,
        "j_brier_indep": j_indep.0,
        "j_brier_base": j_base.0,
        "coherence_violations": violations,
        "w_fit": w_fit.0,
        "d_nll_rl": d_nll_rl.0,
        "d_nll_rl_se": d_nll_rl.1,
        "rl_off_gain": rl_off_gain,
        "rl_self_gain": rl_self_gain,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(f, "{verdict}")?;
    println!("\nwrote logs/pcnl_hap_gates/cross_eval.ndjson");

    // Stage 7b keeps its own log so Stage 7's rows stay replayed, not edited.
    let mut fb = File::create("logs/pcnl_hap_gates/cross_eval_belief_rows.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XEVALD_ROW",
            "family": r.family,
            "members": MEMBERS,
            "arm": "belief_aware",
            "nll_own": r.nll_own,
            "bel_ece": r.bel_ece,
            "bel_nll": r.bel_nll,
            "base_rate_nll": r.bel_floor,
            "train_rate": r.train_rate,
            "gate_rate": r.gate_rate,
            "d_nll_bel": r.d_nll_bel,
            "d_nll_bel_se": r.d_nll_bel_se,
            "bonly_ece": r.bonly_ece,
            "bonly_nll": r.bonly_nll,
            "d_nll_bonly": r.d_nll_bonly,
            "d_nll_ab": r.d_nll_ab,
            "d_nll_ab_se": r.d_nll_ab_se,
        });
        writeln!(fb, "{row}")?;
    }
    let verdict_b = serde_json::json!({
        "kind": "XEVALD_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9b": g9b,
        "g9f": g9f,
        "g9g": g9g,
        "bel_ece": bel_ece.0,
        "bel_ece_se": bel_ece.1,
        "bel_nll": bel_nll.0,
        "base_rate_nll": bel_floor.0,
        "train_rate": train_rate.0,
        "gate_rate": gate_rate.0,
        "fits": fits,
        "d_nll_bel": d_nll_bel.0,
        "d_nll_bel_se": d_nll_bel.1,
        "bonly_ece": bonly_ece.0,
        "bonly_nll": bonly_nll.0,
        "d_nll_bonly": d_nll_bonly.0,
        "d_nll_ab": d_nll_ab.0,
        "d_nll_ab_se": d_nll_ab.1,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fb, "{verdict_b}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_belief_rows.ndjson");

    // Stage 7e keeps its own log.
    let mut fp = File::create("logs/pcnl_hap_gates/cross_eval_prompt.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XEVALE_ROW",
            "family": r.family,
            "members": MEMBERS,
            "selected": r.selected,
            "base_rate_nll": r.bel_floor,
            "nll_own": r.nll_own,
            "bonly_nll": r.bonly_nll,
            "a2_nll": r.a2_nll,
            "a2_ece": r.a2_ece,
            "d_nll_a2b": r.d_nll_a2b,
            "d_nll_a2b_se": r.d_nll_a2b_se,
            "c_nll": r.c_nll,
            "c_ece": r.c_ece,
            "d_nll_cb": r.d_nll_cb,
            "d_nll_cb_se": r.d_nll_cb_se,
            "d_nll_cown": r.d_nll_cown,
        });
        writeln!(fp, "{row}")?;
    }
    let verdict_e = serde_json::json!({
        "kind": "XEVALE_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9b": g9b,
        "g9h": g9h,
        "g9i": g9i,
        "base_rate_nll": bel_floor.0,
        "a2_nll": a2_nll.0,
        "a2_ece": a2_ece.0,
        "a2_fits": a2_fits,
        "d_nll_a2b": d_a2b.0,
        "d_nll_a2b_se": d_a2b.1,
        "c_nll": c_nll.0,
        "c_ece": c_ece.0,
        "c_fits": c_fits,
        "d_nll_cb": d_cb.0,
        "d_nll_cb_se": d_cb.1,
        "d_nll_cown": d_cown.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fp, "{verdict_e}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_prompt.ndjson");

    // Stage 7f keeps its own log.
    let mut fc = File::create("logs/pcnl_hap_gates/cross_eval_calibrator.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XEVALF_ROW",
            "family": r.family,
            "members": MEMBERS,
            "base_rate_nll": r.bel_floor,
            "nll_own": r.nll_own,
            "bonly_nll": r.bonly_nll,
            "cal_nll": r.cal_nll,
            "cal_ece": r.cal_ece,
            "d_nll_cal_b": r.d_cal_b,
            "d_nll_cal_b_se": r.d_cal_b_se,
            "d_nll_cal_own": r.d_cal_own,
            "cal_bytes": r.cal_bytes,
        });
        writeln!(fc, "{row}")?;
    }
    let verdict_f = serde_json::json!({
        "kind": "XEVALF_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9b": g9b,
        "g9j": g9j,
        "cal_nll": cal_nll.0,
        "cal_ece": cal_ece.0,
        "d_nll_cal_b": d_cal_b.0,
        "d_nll_cal_b_se": d_cal_b.1,
        "d_nll_cal_own": d_cal_own.0,
        "cal_bytes": cal_bytes,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fc, "{verdict_f}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_calibrator.ndjson");

    // Stage 7g keeps its own log.
    let mut fg = File::create("logs/pcnl_hap_gates/cross_eval_joint.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XEVALG_ROW",
            "family": r.family,
            "members": MEMBERS,
            "j_brier_model": r.jg_model,
            "j_brier_indep": r.jg_indep,
            "j_brier_base": r.jg_base,
            "w_joint": r.w_joint,
            "coherence_violations": r.viol_joint,
            "cal_event": r.cal_event,
            "gate_event": r.gate_event,
            "observed_co": r.observed_co,
            "auc_j": r.auc_j,
            "auc_indep": r.auc_i,
            "tau_coverage": r.tau_cov,
            "tau_error_accepted": r.tau_err_acc,
            "tau_error_escalated": r.tau_err_esc,
        });
        writeln!(fg, "{row}")?;
    }
    let verdict_g = serde_json::json!({
        "kind": "XEVALG_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9b": g9b,
        "g9k": g9k,
        "g9l": g9l,
        "j_brier_model": jg_model.0,
        "j_brier_indep": jg_indep.0,
        "j_brier_base": jg_base.0,
        "w_joint": w_joint.0,
        "coherence_violations": viol_joint,
        "cal_event": cal_event.0,
        "gate_event": gate_event.0,
        "observed_co": observed_co.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fg, "{verdict_g}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_joint.ndjson");

    // Stage 7i keeps its own log; the sets are 7g's, so no new draws.
    let mut fgt = File::create("logs/pcnl_hap_gates/cross_eval_gate.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "XVGATE_ROW",
            "family": r.family,
            "members": MEMBERS,
            "auc_j": r.auc_j,
            "auc_indep": r.auc_i,
            "tau": 0.9,
            "tau_coverage": r.tau_cov,
            "tau_error_accepted": r.tau_err_acc,
            "tau_error_escalated": r.tau_err_esc,
            "w_joint": r.w_joint,
        });
        writeln!(fgt, "{row}")?;
    }
    let verdict_gt = serde_json::json!({
        "kind": "XVGATE_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9n": g9n,
        "g9o": g9o,
        "auc_j": auc_j.0,
        "auc_indep": auc_i.0,
        "tau": 0.9,
        "tau_coverage": tau_cov.0,
        "tau_error_accepted": tau_err_acc.0,
        "tau_error_escalated": tau_err_esc.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fgt, "{verdict_gt}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_gate.ndjson");

    // Stage 9: preference evaluation. G9r/G9s compare the fitted map with uniform and
    // with the untrained map; G9t asks whether it picks the judge's favourite more often
    // than chance.
    let pref_hold = agg(&|r| r.pref_hold_nll);
    let pref_untrained = agg(&|r| r.pref_untrained_nll);
    let pref_uniform = agg(&|r| r.pref_uniform_nll);
    let pref_b = agg(&|r| r.pref_b);
    let pref_agree = agg(&|r| r.pref_agree);
    let pref_chance = agg(&|r| r.pref_chance);
    let g9r = pref_uniform.0 - pref_hold.0
        >= 2.0 * paired_se(&|r| r.pref_uniform_nll, &|r| r.pref_hold_nll);
    let g9s = pref_untrained.0 - pref_hold.0
        >= 2.0 * paired_se(&|r| r.pref_untrained_nll, &|r| r.pref_hold_nll);
    let g9t =
        pref_agree.0 - pref_chance.0 >= 2.0 * paired_se(&|r| r.pref_agree, &|r| r.pref_chance);
    println!(
        "  Stage 9 preference: b {:.3}±{:.3}, NLL {:.4}±{:.4} untrained {:.4} uniform {:.4}, agree {:.4}±{:.4} chance {:.4}",
        pref_b.0,
        pref_b.1,
        pref_hold.0,
        pref_hold.1,
        pref_untrained.0,
        pref_uniform.0,
        pref_agree.0,
        pref_agree.1,
        pref_chance.0
    );
    println!(
        "  Stage 9 verdict: G9r {} G9s {} G9t {}",
        pass(g9r),
        pass(g9s),
        pass(g9t)
    );

    // Stage 10: the answer-identity feature, and the shuffled-target refit that takes
    // G9r's place. G10a uniform, G10b Stage 9's one-feature map, G10c the refit,
    // G10d top-1 agreement.
    let pref_id_hold = agg(&|r| r.pref_id_hold_nll);
    let pref_id_train = agg(&|r| r.pref_id_train_nll);
    let pref_id_shuf = agg(&|r| r.pref_id_shuf_nll);
    let pref_id_agree = agg(&|r| r.pref_id_agree);
    let pref_id_b = agg(&|r| r.pref_id_b);
    let pref_id_c = agg(&|r| r.pref_id_c);
    let g10a = pref_uniform.0 - pref_id_hold.0
        >= 2.0 * paired_se(&|r| r.pref_uniform_nll, &|r| r.pref_id_hold_nll);
    let g10b = pref_hold.0 - pref_id_hold.0
        >= 2.0 * paired_se(&|r| r.pref_hold_nll, &|r| r.pref_id_hold_nll);
    let g10c = pref_id_shuf.0 - pref_id_hold.0
        >= 2.0 * paired_se(&|r| r.pref_id_shuf_nll, &|r| r.pref_id_hold_nll);
    let g10d = pref_id_agree.0 - pref_chance.0
        >= 2.0 * paired_se(&|r| r.pref_id_agree, &|r| r.pref_chance);
    println!(
        "  Stage 10 identity: b {:.3}±{:.3} c {:.3}±{:.3}, NLL {:.4}±{:.4} (train {:.4}) one-feature {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}",
        pref_id_b.0,
        pref_id_b.1,
        pref_id_c.0,
        pref_id_c.1,
        pref_id_hold.0,
        pref_id_hold.1,
        pref_id_train.0,
        pref_hold.0,
        pref_id_shuf.0,
        pref_uniform.0,
        pref_id_agree.0,
        pref_id_agree.1
    );
    println!(
        "  Stage 10 verdict: G10a {} G10b {} G10c {} G10d {}",
        pass(g10a),
        pass(g10b),
        pass(g10c),
        pass(g10d)
    );

    // Stage 11: the answer's peer support. G11a uniform, G11b Stage 9's proposer
    // confidence, G11c the shuffled-target refit, G11d top-1 agreement.
    let pref_peer_hold = agg(&|r| r.pref_peer_hold_nll);
    let pref_peer_shuf = agg(&|r| r.pref_peer_shuf_nll);
    let pref_peer_agree = agg(&|r| r.pref_peer_agree);
    let pref_peer_b = agg(&|r| r.pref_peer_b);
    let g11a = pref_uniform.0 - pref_peer_hold.0
        >= 2.0 * paired_se(&|r| r.pref_uniform_nll, &|r| r.pref_peer_hold_nll);
    let g11b = pref_hold.0 - pref_peer_hold.0
        >= 2.0 * paired_se(&|r| r.pref_hold_nll, &|r| r.pref_peer_hold_nll);
    let g11c = pref_peer_shuf.0 - pref_peer_hold.0
        >= 2.0 * paired_se(&|r| r.pref_peer_shuf_nll, &|r| r.pref_peer_hold_nll);
    let g11d = pref_peer_agree.0 - pref_chance.0
        >= 2.0 * paired_se(&|r| r.pref_peer_agree, &|r| r.pref_chance);
    println!(
        "  Stage 11 peer: b {:.3}±{:.3}, NLL {:.4}±{:.4} one-feature {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.3}",
        pref_peer_b.0,
        pref_peer_b.1,
        pref_peer_hold.0,
        pref_peer_hold.1,
        pref_hold.0,
        pref_peer_shuf.0,
        pref_uniform.0,
        pref_peer_agree.0,
        pref_peer_agree.1,
        agg(&|r| r.pref_peer_tied).0
    );
    println!(
        "  Stage 11 verdict: G11a {} G11b {} G11c {} G11d {}",
        pass(g11a),
        pass(g11b),
        pass(g11c),
        pass(g11d)
    );

    // Stage 12: the answer's content — G12a uniform, G12b Stage 9's proposer
    // confidence, G12c the shuffled-target refit, G12d top-1 agreement. Deviation
    // (xv) applies: a gate needs `diff > 2 se` and `diff > 0`.
    let pref_cont_hold = agg(&|r| r.pref_cont_hold_nll);
    let pref_cont_shuf = agg(&|r| r.pref_cont_shuf_nll);
    let pref_cont_agree = agg(&|r| r.pref_cont_agree);
    let pref_cont_b = agg(&|r| r.pref_cont_b);
    let d12a = pref_uniform.0 - pref_cont_hold.0;
    let d12b = pref_hold.0 - pref_cont_hold.0;
    let d12c = pref_cont_shuf.0 - pref_cont_hold.0;
    let d12d = pref_cont_agree.0 - pref_chance.0;
    let g12a =
        d12a > 0.0 && d12a > 2.0 * paired_se(&|r| r.pref_uniform_nll, &|r| r.pref_cont_hold_nll);
    let g12b =
        d12b > 0.0 && d12b > 2.0 * paired_se(&|r| r.pref_hold_nll, &|r| r.pref_cont_hold_nll);
    let g12c =
        d12c > 0.0 && d12c > 2.0 * paired_se(&|r| r.pref_cont_shuf_nll, &|r| r.pref_cont_hold_nll);
    let g12d = d12d > 0.0 && d12d > 2.0 * paired_se(&|r| r.pref_cont_agree, &|r| r.pref_chance);
    println!(
        "  Stage 12 content: b {:.3}±{:.3}, NLL {:.4}±{:.4} one-feature {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied fit {:.3} test {:.3}",
        pref_cont_b.0,
        pref_cont_b.1,
        pref_cont_hold.0,
        pref_cont_hold.1,
        pref_hold.0,
        pref_cont_shuf.0,
        pref_uniform.0,
        pref_cont_agree.0,
        pref_cont_agree.1,
        agg(&|r| r.pref_cont_fit_tied).0,
        agg(&|r| r.pref_cont_tied).0
    );
    println!(
        "  Stage 12 verdict: G12a {} G12b {} G12c {} G12d {}",
        pass(g12a),
        pass(g12b),
        pass(g12c),
        pass(g12d)
    );

    // Stage 13 and Stage 14: the preference target on a base that does not fit the fit
    // rows. The void clause is checked before any gate. Deviation (xv) applies.
    let weak = arm_stats(&readings, 0);
    let nonfit = arm_stats(&readings, 1);
    let gate = |d: (f64, f64), void: bool| !void && d.0 > 0.0 && d.0 > 2.0 * d.1;
    // The declared clause is exact: the *base* or a fully tied feature makes the arm
    // void. Member accuracy is recorded but is not a void condition.
    let weak_void = weak.base_acc.0 >= 1.0 || weak.conf_tied.0 >= 1.0 || weak.cont_tied.0 >= 1.0;
    let nonfit_void =
        nonfit.base_acc.0 >= 1.0 || nonfit.conf_tied.0 >= 1.0 || nonfit.cont_tied.0 >= 1.0;
    let g13a = gate(weak.d_a, weak_void);
    let g13b = gate(weak.d_b, weak_void);
    let g13c = gate(weak.d_c, weak_void);
    let g13d = gate(weak.d_d, weak_void);
    let g13e = gate(weak.d_e, weak_void);
    println!(
        "  Stage 13 weak base: base acc {:.4} member acc {:.4}, void {}",
        weak.base_acc.0, weak.member_acc.0, weak_void
    );
    println!(
        "  Stage 13 confidence: b {:.3}±{:.3}, NLL {:.4}±{:.4} train {:.4} untrained {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.3}",
        weak.conf_b.0,
        weak.conf_b.1,
        weak.conf_hold.0,
        weak.conf_hold.1,
        weak.conf_train.0,
        weak.conf_untrained.0,
        weak.conf_shuf.0,
        pref_uniform.0,
        weak.conf_agree.0,
        weak.conf_agree.1,
        weak.conf_tied.0
    );
    println!(
        "  Stage 13 content: b {:.3}±{:.3}, NLL {:.4}±{:.4} untrained {:.4} shuffled {:.4}, agree {:.4}±{:.4}, tied {:.3}",
        weak.cont_b.0,
        weak.cont_b.1,
        weak.cont_hold.0,
        weak.cont_hold.1,
        weak.cont_untrained.0,
        weak.cont_shuf.0,
        weak.cont_agree.0,
        weak.cont_agree.1,
        weak.cont_tied.0
    );
    println!(
        "  Stage 13 verdict: G13a {} G13b {} G13c {} G13d {} G13e {}",
        pass(g13a),
        pass(g13b),
        pass(g13c),
        pass(g13d),
        pass(g13e)
    );
    let g14a = gate(nonfit.d_a, nonfit_void);
    let g14b = gate(nonfit.d_b, nonfit_void);
    let g14c = gate(nonfit.d_c, nonfit_void);
    let g14d = gate(nonfit.d_d, nonfit_void);
    let g14e = gate(nonfit.d_e, nonfit_void);
    println!(
        "  Stage 14 non-fitting members: base acc {:.4} member acc {:.4}, void {}",
        nonfit.base_acc.0, nonfit.member_acc.0, nonfit_void
    );
    println!(
        "  Stage 14 confidence: b {:.3}±{:.3}, NLL {:.4}±{:.4} train {:.4} untrained {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.3} test {:.3}",
        nonfit.conf_b.0,
        nonfit.conf_b.1,
        nonfit.conf_hold.0,
        nonfit.conf_hold.1,
        nonfit.conf_train.0,
        nonfit.conf_untrained.0,
        nonfit.conf_shuf.0,
        pref_uniform.0,
        nonfit.conf_agree.0,
        nonfit.conf_agree.1,
        nonfit.conf_tied.0,
        nonfit.conf_test_tied.0
    );
    println!(
        "  Stage 14 content: b {:.3}±{:.3}, NLL {:.4}±{:.4} untrained {:.4} shuffled {:.4}, agree {:.4}±{:.4}, tied {:.3} test {:.3}",
        nonfit.cont_b.0,
        nonfit.cont_b.1,
        nonfit.cont_hold.0,
        nonfit.cont_hold.1,
        nonfit.cont_untrained.0,
        nonfit.cont_shuf.0,
        nonfit.cont_agree.0,
        nonfit.cont_agree.1,
        nonfit.cont_tied.0,
        nonfit.cont_test_tied.0
    );
    println!(
        "  Stage 14 verdict: G14a {} G14b {} G14c {} G14d {} G14e {}",
        pass(g14a),
        pass(g14b),
        pass(g14c),
        pass(g14d),
        pass(g14e)
    );

    // Stage 15 (declared 2026-12-13g): the content map on a class it never saw.
    let hold_void = nonfit.hold_bad.0 > 0.0 || nonfit.hold_items.0 <= 0.0;
    let g15a = gate(nonfit.d_f, hold_void);
    let g15b = gate(nonfit.d_g, hold_void);
    let g15c = gate(nonfit.d_h, hold_void);
    let g15d = gate(nonfit.d_i, hold_void);
    println!(
        "  Stage 15 class hold-out: folds {:.0}, items/fold {:.0}, refused {:.0}, void {}",
        nonfit.hold_folds.0, nonfit.hold_items.0, nonfit.hold_bad.0, hold_void
    );
    println!(
        "  Stage 15 content: b {:.3}±{:.3} range [{:.3}, {:.3}], NLL {:.4}±{:.4} untrained {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.3}",
        nonfit.hold_b.0,
        nonfit.hold_b.1,
        nonfit.hold_b_min.0,
        nonfit.hold_b_max.0,
        nonfit.hold_nll.0,
        nonfit.hold_nll.1,
        nonfit.hold_untrained.0,
        nonfit.hold_shuf.0,
        pref_uniform.0,
        nonfit.hold_agree.0,
        nonfit.hold_agree.1,
        nonfit.hold_tied.0
    );
    println!(
        "  Stage 15 verdict: G15a {} G15b {} G15c {} G15d {}",
        pass(g15a),
        pass(g15b),
        pass(g15c),
        pass(g15d)
    );

    // Stage 16 (declared 2026-12-13h): the content map fitted on one member family's fit
    // items and scored on another family's test items. No gate reads a test row's label.
    let tied_share_of = |items: &[PreferenceItem]| -> f64 {
        items
            .iter()
            .filter(|(z, _)| z.iter().all(|v| (v - z[0]).abs() < 1e-12))
            .count() as f64
            / items.len().max(1) as f64
    };
    let mut f_train_fam: Vec<u64> = Vec::new();
    let mut f_test_fam: Vec<u64> = Vec::new();
    let mut f_b: Vec<f64> = Vec::new();
    let mut f_nll: Vec<f64> = Vec::new();
    let mut f_unt: Vec<f64> = Vec::new();
    let mut f_shuf: Vec<f64> = Vec::new();
    let mut f_agree: Vec<f64> = Vec::new();
    let mut f_tied: Vec<f64> = Vec::new();
    let mut f_items: Vec<usize> = Vec::new();
    let mut f_bad = 0usize;
    for a in 0..readings.len() {
        for b in 0..readings.len() {
            if a == b {
                continue;
            }
            let train = &readings[a].nonfit.cont_fit_items;
            let test = &readings[b].nonfit.cont_test_items;
            if train.is_empty() || test.is_empty() || tied_share_of(train) >= 1.0 {
                f_bad += 1;
                continue;
            }
            let mut m = Preference::new();
            m.fit(train, 600, 0.05);
            let shuf: Vec<PreferenceItem> = train
                .iter()
                .map(|(z, c)| (z.clone(), (c + 1) % z.len()))
                .collect();
            let mut ms = Preference::new();
            ms.fit(&shuf, 600, 0.05);
            f_train_fam.push(readings[a].family);
            f_test_fam.push(readings[b].family);
            f_b.push(m.b);
            f_nll.push(m.nll(test));
            f_unt.push(Preference::new().nll(test));
            f_shuf.push(ms.nll(test));
            f_agree.push(m.agreement(test));
            f_tied.push(tied_share_of(test));
            f_items.push(test.len());
        }
    }
    let fam_paired = |a: &Vec<f64>, b: &Vec<f64>| -> (f64, f64) {
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        mean_se(&d)
    };
    let fam_uniform = vec![(MEMBERS as f64 - 1.0).ln(); f_nll.len()];
    let fam_chance = vec![0.5f64; f_agree.len()];
    let fam_void = f_bad > 0 || f_nll.is_empty();
    let g16a = gate(fam_paired(&f_unt, &f_nll), fam_void);
    let g16b = gate(fam_paired(&f_shuf, &f_nll), fam_void);
    let g16c = gate(fam_paired(&fam_uniform, &f_nll), fam_void);
    let g16d = gate(fam_paired(&f_agree, &fam_chance), fam_void);
    let f_nll_m = mean_se(&f_nll).0;
    let f_unt_m = mean_se(&f_unt).0;
    let f_shuf_m = mean_se(&f_shuf).0;
    let f_b_m = mean_se(&f_b);
    let f_agree_m = mean_se(&f_agree);
    let f_tied_m = mean_se(&f_tied).0;
    println!(
        "  Stage 16 family transfer: pairs {:.0}, refused {:.0}, void {}",
        f_nll.len(),
        f_bad,
        fam_void
    );
    println!(
        "  Stage 16 content: b {:.3}±{:.3}, NLL {:.4} untrained {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.4}",
        f_b_m.0,
        f_b_m.1,
        f_nll_m,
        f_unt_m,
        f_shuf_m,
        fam_uniform[0],
        f_agree_m.0,
        f_agree_m.1,
        f_tied_m
    );
    println!(
        "  Stage 16 gains: untrained {:.4}±{:.4} shuffled {:.4}±{:.4} uniform {:.4}±{:.4} chance {:.4}±{:.4}",
        fam_paired(&f_unt, &f_nll).0,
        fam_paired(&f_unt, &f_nll).1,
        fam_paired(&f_shuf, &f_nll).0,
        fam_paired(&f_shuf, &f_nll).1,
        fam_paired(&fam_uniform, &f_nll).0,
        fam_paired(&fam_uniform, &f_nll).1,
        fam_paired(&f_agree, &fam_chance).0,
        fam_paired(&f_agree, &fam_chance).1
    );
    println!(
        "  Stage 16 verdict: G16a {} G16b {} G16c {} G16d {}",
        pass(g16a),
        pass(g16b),
        pass(g16c),
        pass(g16d)
    );

    // Stage 17 (declared 2026-12-13h): strong members, each fitted on its own third of the
    // fit rows. The premise is checked before the gain gates.
    let strong = arm_stats(&readings, 2);
    let own_min = readings
        .iter()
        .flat_map(|r| r.strong_own.iter())
        .copied()
        .fold(f64::INFINITY, f64::min);
    let own_mean = {
        let v: Vec<f64> = readings
            .iter()
            .flat_map(|r| r.strong_own.iter())
            .copied()
            .collect();
        mean_se(&v).0
    };
    let g17a = own_min >= 0.90;
    let strong_void = !g17a || strong.cont_tied.0 >= 1.0;
    let g17b = gate(strong.d_k, strong_void);
    let g17c = gate(strong.d_l, strong_void);
    let g17d = gate(strong.d_j, strong_void);
    let g17e = gate(strong.d_m, strong_void);
    println!(
        "  Stage 17 split members: own-third accuracy min {:.4} mean {:.4} | member acc on all fit rows {:.4}, void {}",
        own_min, own_mean, strong.member_acc.0, strong_void
    );
    println!(
        "  Stage 17 content: b {:.3}±{:.3}, NLL {:.4}±{:.4} untrained {:.4} shuffled {:.4} uniform {:.4}, agree {:.4}±{:.4}, tied {:.4} test {:.4}",
        strong.cont_b.0,
        strong.cont_b.1,
        strong.cont_hold.0,
        strong.cont_hold.1,
        strong.cont_untrained.0,
        strong.cont_shuf.0,
        pref_uniform.0,
        strong.cont_agree.0,
        strong.cont_agree.1,
        strong.cont_tied.0,
        strong.cont_test_tied.0
    );
    println!(
        "  Stage 17 verdict: G17a {} G17b {} G17c {} G17d {} G17e {}",
        pass(g17a),
        pass(g17b),
        pass(g17c),
        pass(g17d),
        pass(g17e)
    );

    // Stage 18 (declared 2026-12-13i): the content gain against untrained by member budget.
    let budgets: Vec<usize> = readings
        .first()
        .map(|r| r.sweep.iter().map(|(s, _)| *s).collect())
        .unwrap_or_default();
    let mut sw_base: Vec<Vec<f64>> = Vec::new();
    let mut sw_gain: Vec<Vec<f64>> = Vec::new();
    let mut sw_shuf_gain: Vec<Vec<f64>> = Vec::new();
    let mut sw_agree_gain: Vec<Vec<f64>> = Vec::new();
    let mut sw_tied: Vec<Vec<f64>> = Vec::new();
    let mut sw_b: Vec<Vec<f64>> = Vec::new();
    let mut sw_void: Vec<bool> = Vec::new();
    for i in 0..budgets.len() {
        sw_base.push(readings.iter().map(|r| sweep_ref(r, i).base_acc).collect());
        sw_gain.push(
            readings
                .iter()
                .map(|r| sweep_ref(r, i).cont_untrained - sweep_ref(r, i).cont_hold)
                .collect(),
        );
        sw_shuf_gain.push(
            readings
                .iter()
                .map(|r| sweep_ref(r, i).cont_shuf - sweep_ref(r, i).cont_hold)
                .collect(),
        );
        sw_agree_gain.push(
            readings
                .iter()
                .map(|r| sweep_ref(r, i).cont_agree - r.pref_chance)
                .collect(),
        );
        sw_tied.push(readings.iter().map(|r| sweep_ref(r, i).cont_tied).collect());
        sw_b.push(readings.iter().map(|r| sweep_ref(r, i).cont_b).collect());
        sw_void.push(readings.iter().any(|r| sweep_ref(r, i).cont_tied >= 1.0));
    }
    let g18a = readings.iter().all(|r| {
        r.sweep
            .windows(2)
            .all(|w| w[1].1.base_acc > w[0].1.base_acc)
    });
    let (first, last) = (0usize, budgets.len().saturating_sub(1));
    let anchor_void = sw_void.first().copied().unwrap_or(true);
    let g18b = gate(mean_se(&sw_gain[first]), anchor_void)
        && gate(mean_se(&sw_shuf_gain[first]), anchor_void)
        && gate(mean_se(&sw_agree_gain[first]), anchor_void);
    let drop: Vec<f64> = sw_gain[first]
        .iter()
        .zip(&sw_gain[last])
        .map(|(a, b)| a - b)
        .collect();
    let drop_se = mean_se(&drop);
    // G18c depends only on the two ends, as declared; G18a is the premise and is reported
    // separately, so a plateau in the base budget does not void the sweep's question.
    let g18c = last > first && !sw_void[first] && !sw_void[last] && gate(drop_se, false);
    println!(
        "  Stage 18 strength sweep: G18a {} | anchor at {} steps G18b {}",
        pass(g18a),
        budgets.first().copied().unwrap_or(0),
        pass(g18b)
    );
    for i in 0..budgets.len() {
        println!(
            "    S={:>2}: member acc {:.4}, tied {:.4}, b {:.3}, NLL {:.4} untrained {:.4}, gain {:.4}±{:.4}{}",
            budgets[i],
            mean_se(&sw_base[i]).0,
            mean_se(&sw_tied[i]).0,
            mean_se(&sw_b[i]).0,
            mean_se(
                &readings
                    .iter()
                    .map(|r| sweep_ref(r, i).cont_hold)
                    .collect::<Vec<f64>>()
            )
            .0,
            mean_se(
                &readings
                    .iter()
                    .map(|r| sweep_ref(r, i).cont_untrained)
                    .collect::<Vec<f64>>()
            )
            .0,
            mean_se(&sw_gain[i]).0,
            mean_se(&sw_gain[i]).1,
            if sw_void[i] { " (void)" } else { "" }
        );
    }
    println!(
        "  Stage 18 drop {} -> {}: {:.4}±{:.4} | G18c {}",
        budgets[first],
        budgets[last],
        drop_se.0,
        drop_se.1,
        pass(g18c)
    );

    // Stage 19 (declared 2026-12-13j): the content gain by fit-row overlap, at one budget.
    let parts: Vec<usize> = readings
        .first()
        .map(|r| r.overlap.iter().map(|(p, _)| *p).collect())
        .unwrap_or_default();
    let mut ov_acc: Vec<Vec<f64>> = Vec::new();
    let mut ov_gain: Vec<Vec<f64>> = Vec::new();
    let mut ov_shuf_gain: Vec<Vec<f64>> = Vec::new();
    let mut ov_agree_gain: Vec<Vec<f64>> = Vec::new();
    let mut ov_tied: Vec<Vec<f64>> = Vec::new();
    let mut ov_b: Vec<Vec<f64>> = Vec::new();
    let mut ov_void: Vec<bool> = Vec::new();
    for i in 0..parts.len() {
        ov_acc.push(
            readings
                .iter()
                .map(|r| overlap_ref(r, i).base_acc)
                .collect(),
        );
        ov_gain.push(
            readings
                .iter()
                .map(|r| overlap_ref(r, i).cont_untrained - overlap_ref(r, i).cont_hold)
                .collect(),
        );
        ov_shuf_gain.push(
            readings
                .iter()
                .map(|r| overlap_ref(r, i).cont_shuf - overlap_ref(r, i).cont_hold)
                .collect(),
        );
        ov_agree_gain.push(
            readings
                .iter()
                .map(|r| overlap_ref(r, i).cont_agree - r.pref_chance)
                .collect(),
        );
        ov_tied.push(
            readings
                .iter()
                .map(|r| overlap_ref(r, i).cont_tied)
                .collect(),
        );
        ov_b.push(readings.iter().map(|r| overlap_ref(r, i).cont_b).collect());
        ov_void.push(readings.iter().any(|r| overlap_ref(r, i).cont_tied >= 1.0));
    }
    let g19a = readings.iter().all(|r| {
        r.overlap
            .windows(2)
            .all(|w| w[1].1.cont_tied > w[0].1.cont_tied)
    });
    let (o_first, o_last) = (0usize, parts.len().saturating_sub(1));
    let o_end_void = ov_void[o_first] || ov_void[o_last];
    let o_drop: Vec<f64> = ov_gain[o_first]
        .iter()
        .zip(&ov_gain[o_last])
        .map(|(a, b)| a - b)
        .collect();
    let o_drop_se = mean_se(&o_drop);
    // As declared, `G19b` is scored on its two ends whether or not the end cell is void: the
    // void clause refuses to *score* a tied cell's own map, and the declaration keeps the
    // end comparison. `G19c` is void when an end cell is tied, since it needs both ends.
    let g19b = o_last > o_first && gate(o_drop_se, false);
    let g19c_void = parts.len() != 3 || o_end_void || ov_void[1];
    let g19c = !g19c_void
        && mean_se(&ov_gain[1]).0 < mean_se(&ov_gain[o_first]).0
        && mean_se(&ov_gain[1]).0 > mean_se(&ov_gain[o_last]).0;
    println!(
        "  Stage 19 overlap sweep: G19a {} G19b {} G19c {}",
        pass(g19a),
        pass(g19b),
        if g19c_void { "VOID" } else { pass(g19c) }
    );
    for i in 0..parts.len() {
        println!(
            "    parts={}: member acc {:.4}, tied {:.4}, b {:.3}, NLL {:.4} untrained {:.4}, gain {:.4}±{:.4}{}",
            parts[i],
            mean_se(&ov_acc[i]).0,
            mean_se(&ov_tied[i]).0,
            mean_se(&ov_b[i]).0,
            mean_se(
                &readings
                    .iter()
                    .map(|r| overlap_ref(r, i).cont_hold)
                    .collect::<Vec<f64>>()
            )
            .0,
            mean_se(
                &readings
                    .iter()
                    .map(|r| overlap_ref(r, i).cont_untrained)
                    .collect::<Vec<f64>>()
            )
            .0,
            mean_se(&ov_gain[i]).0,
            mean_se(&ov_gain[i]).1,
            if ov_void[i] { " (void)" } else { "" }
        );
    }
    println!(
        "  Stage 19 drop {} -> {}: {:.4}±{:.4} | G19b {}",
        parts[o_first],
        parts[o_last],
        o_drop_se.0,
        o_drop_se.1,
        pass(g19b)
    );

    // Stage 20 (declared 2026-12-13k): the content gain under 4-bit serving of the members.
    let cells: Vec<&'static str> = readings
        .first()
        .map(|r| r.quant.iter().map(|(l, _)| *l).collect())
        .unwrap_or_default();
    let mut qu_acc: Vec<Vec<f64>> = Vec::new();
    let mut qu_gain: Vec<Vec<f64>> = Vec::new();
    let mut qu_shuf_gain: Vec<Vec<f64>> = Vec::new();
    let mut qu_agree_gain: Vec<Vec<f64>> = Vec::new();
    let mut qu_tied: Vec<Vec<f64>> = Vec::new();
    let mut qu_b: Vec<Vec<f64>> = Vec::new();
    let mut qu_rel: Vec<Vec<f64>> = Vec::new();
    let mut qu_hold: Vec<Vec<f64>> = Vec::new();
    let mut qu_untrained: Vec<Vec<f64>> = Vec::new();
    let mut qu_void: Vec<bool> = Vec::new();
    for i in 0..cells.len() {
        qu_acc.push(readings.iter().map(|r| quant_ref(r, i).base_acc).collect());
        qu_rel.push(readings.iter().map(|r| quant_ref(r, i).quant_rel).collect());
        qu_hold.push(readings.iter().map(|r| quant_ref(r, i).cont_hold).collect());
        qu_untrained.push(
            readings
                .iter()
                .map(|r| quant_ref(r, i).cont_untrained)
                .collect(),
        );
        qu_gain.push(
            readings
                .iter()
                .map(|r| quant_ref(r, i).cont_untrained - quant_ref(r, i).cont_hold)
                .collect(),
        );
        qu_shuf_gain.push(
            readings
                .iter()
                .map(|r| quant_ref(r, i).cont_shuf - quant_ref(r, i).cont_hold)
                .collect(),
        );
        qu_agree_gain.push(
            readings
                .iter()
                .map(|r| quant_ref(r, i).cont_agree - r.pref_chance)
                .collect(),
        );
        qu_tied.push(readings.iter().map(|r| quant_ref(r, i).cont_tied).collect());
        qu_b.push(readings.iter().map(|r| quant_ref(r, i).cont_b).collect());
        qu_void.push(readings.iter().any(|r| quant_ref(r, i).cont_tied >= 1.0));
    }
    // The declaration's own cells, in `QUANT_CELLS` order: index `0` is the control and `1`
    // the gated 4-bit cell; `2` (radius restored) is reported, not gated.
    let g20a = cells.len() == QUANT_CELLS.len()
        && readings
            .iter()
            .all(|r| r.quant.iter().skip(1).all(|(_, a)| a.base_acc >= 0.95));
    let q_ctrl_void = cells.len() != QUANT_CELLS.len() || qu_void[0];
    let q_int4_void = cells.len() != QUANT_CELLS.len() || qu_void[1];
    let g20b = !q_int4_void
        && gate(mean_se(&qu_gain[1]), false)
        && gate(mean_se(&qu_shuf_gain[1]), false)
        && gate(mean_se(&qu_agree_gain[1]), false);
    let q_drop: Vec<f64> = qu_gain[0]
        .iter()
        .zip(&qu_gain[1])
        .map(|(a, b)| a - b)
        .collect();
    let q_drop_se = mean_se(&q_drop);
    // A no-loss gate: it fails only when the control-minus-4-bit drop is both positive and
    // larger than `2 se`, i.e. when 4-bit serving measurably lowers the gain.
    let g20c_void = q_ctrl_void || q_int4_void;
    let g20c = !g20c_void && !gate(q_drop_se, false);
    println!(
        "  Stage 20 serving cells: G20a {} G20b {} G20c {}",
        pass(g20a),
        if q_int4_void { "VOID" } else { pass(g20b) },
        if g20c_void { "VOID" } else { pass(g20c) }
    );
    for i in 0..cells.len() {
        println!(
            "    {}: member acc {:.4}, rel err {:.4}, tied {:.4}, b {:.3}, NLL {:.4} untrained {:.4}, gain {:.4}±{:.4}{}",
            cells[i],
            mean_se(&qu_acc[i]).0,
            mean_se(&qu_rel[i]).0,
            mean_se(&qu_tied[i]).0,
            mean_se(&qu_b[i]).0,
            mean_se(&qu_hold[i]).0,
            mean_se(&qu_untrained[i]).0,
            mean_se(&qu_gain[i]).0,
            mean_se(&qu_gain[i]).1,
            if qu_void[i] { " (void)" } else { "" }
        );
    }
    println!(
        "  Stage 20 gain drop {} -> {}: {:.4}±{:.4} | G20c {}",
        cells.first().copied().unwrap_or("?"),
        cells.get(1).copied().unwrap_or("?"),
        q_drop_se.0,
        q_drop_se.1,
        if g20c_void { "VOID" } else { pass(g20c) }
    );

    // Stage 21 (declared 2026-12-13l): the two serving cells on one shared item set.
    let pcells: Vec<&'static str> = readings
        .first()
        .map(|r| r.paired.iter().map(|(l, _)| *l).collect())
        .unwrap_or_default();
    let pr_shape = readings
        .iter()
        .all(|r| r.paired.len() == PAIRED_CELLS.len());
    let mut pr_acc: Vec<Vec<f64>> = vec![Vec::new(); PAIRED_CELLS.len()];
    let mut pr_tied: Vec<Vec<f64>> = vec![Vec::new(); PAIRED_CELLS.len()];
    let mut pr_b: Vec<Vec<f64>> = vec![Vec::new(); PAIRED_CELLS.len()];
    let mut pr_hold: Vec<Vec<f64>> = vec![Vec::new(); PAIRED_CELLS.len()];
    let mut pr_fam_diff: Vec<f64> = Vec::new();
    let mut diff_all: Vec<f64> = Vec::new();
    let mut loss_a: Vec<f64> = Vec::new();
    let mut loss_b: Vec<f64> = Vec::new();
    let mut cont_diff_all: Vec<f64> = Vec::new();
    if pr_shape {
        for r in &readings {
            for (i, (_, a)) in r.paired.iter().enumerate() {
                pr_acc[i].push(a.base_acc);
                pr_tied[i].push(a.cont_tied);
                pr_b[i].push(a.cont_b);
                pr_hold[i].push(a.cont_hold);
            }
            pr_fam_diff.push(lmean(&r.paired_diff));
            diff_all.extend_from_slice(&r.paired_diff);
            cont_diff_all.extend_from_slice(&r.paired_cont_diff);
            loss_a.extend_from_slice(&r.paired[0].1.conf_test_losses);
            loss_b.extend_from_slice(&r.paired[1].1.conf_test_losses);
        }
    }
    let g21a = pr_shape
        && pr_acc.iter().flatten().all(|a| *a >= 0.95)
        && pr_tied.iter().flatten().all(|t| *t < 1.0);
    let g21_void = !pr_shape || pr_tied.iter().flatten().any(|t| *t >= 1.0);
    let paired_diff_se = mean_se(&diff_all);
    let paired_fam_se = mean_se(&pr_fam_diff);
    // The same two cells' losses read without the pairing: each cell's own spread over
    // `sqrt(n)`, combined in quadrature. G21c asks what the pairing bought.
    let unpaired = (mean_se(&loss_a).1.powi(2) + mean_se(&loss_b).1.powi(2)).sqrt();
    let g21b = !g21_void && !gate(paired_diff_se, false);
    let g21c = !g21_void && unpaired > 0.0 && paired_diff_se.1 <= 0.5 * unpaired;
    let g21d = pr_shape && cont_diff_all.iter().all(|d| d.abs() < 1e-12);
    println!(
        "  Stage 21 shared items: G21a {} G21b {} G21c {} G21d {}",
        pass(g21a),
        if g21_void { "VOID" } else { pass(g21b) },
        if g21_void { "VOID" } else { pass(g21c) },
        pass(g21d)
    );
    println!(
        "    paired logit diff int4-fp32 {:.5}±{:.5} over {} items | family {:.5}±{:.5} | unpaired ±{:.5}",
        paired_diff_se.0,
        paired_diff_se.1,
        diff_all.len(),
        paired_fam_se.0,
        paired_fam_se.1,
        unpaired
    );
    println!(
        "    paired content diff (identity) {:.2e}±{:.2e}",
        mean_se(&cont_diff_all).0,
        mean_se(&cont_diff_all).1
    );
    for i in 0..pcells.len() {
        println!(
            "    {}: member acc {:.4}, tied {:.4}, b {:.3}, NLL {:.4}",
            pcells[i],
            mean_se(&pr_acc[i]).0,
            mean_se(&pr_tied[i]).0,
            mean_se(&pr_b[i]).0,
            mean_se(&pr_hold[i]).0
        );
    }

    // Stage 22 (declared 2026-12-13m): Stage 2b's angular grid against the block-scaled
    // `int4` cell, on Stage 20's split-row members.
    let an_acc: Vec<f64> = readings.iter().map(|r| r.angular.base_acc).collect();
    let an_rel: Vec<f64> = readings.iter().map(|r| r.angular.quant_rel).collect();
    let an_tied: Vec<f64> = readings.iter().map(|r| r.angular.cont_tied).collect();
    let an_b: Vec<f64> = readings.iter().map(|r| r.angular.cont_b).collect();
    let an_hold: Vec<f64> = readings.iter().map(|r| r.angular.cont_hold).collect();
    let an_untrained: Vec<f64> = readings.iter().map(|r| r.angular.cont_untrained).collect();
    let an_gain: Vec<f64> = an_untrained
        .iter()
        .zip(&an_hold)
        .map(|(a, b)| a - b)
        .collect();
    let an_shuf: Vec<f64> = readings
        .iter()
        .map(|r| r.angular.cont_shuf - r.angular.cont_hold)
        .collect();
    let an_agree: Vec<f64> = readings
        .iter()
        .map(|r| r.angular.cont_agree - r.pref_chance)
        .collect();
    let an_void = readings.iter().any(|r| r.angular.cont_tied >= 1.0);
    let g22a = !an_void && an_acc.iter().all(|a| *a >= 0.95);
    let g22b = !an_void
        && gate(mean_se(&an_gain), false)
        && gate(mean_se(&an_shuf), false)
        && gate(mean_se(&an_agree), false);
    // The comparison: the block grid's gain minus the angular grid's gain.
    let a_drop: Vec<f64> = qu_gain[1]
        .iter()
        .zip(&an_gain)
        .map(|(a, b)| a - b)
        .collect();
    let a_drop_se = mean_se(&a_drop);
    let g22c_void = an_void || q_int4_void;
    let g22c = !g22c_void && !gate(a_drop_se, false);
    println!(
        "  Stage 22 angular grid: G22a {} G22b {} G22c {}",
        pass(g22a),
        if an_void { "VOID" } else { pass(g22b) },
        if g22c_void { "VOID" } else { pass(g22c) }
    );
    println!(
        "    angular4: member acc {:.4}, rel err {:.4}, tied {:.4}, b {:.3}, NLL {:.4} untrained {:.4}, gain {:.4}±{:.4}",
        mean_se(&an_acc).0,
        mean_se(&an_rel).0,
        mean_se(&an_tied).0,
        mean_se(&an_b).0,
        mean_se(&an_hold).0,
        mean_se(&an_untrained).0,
        mean_se(&an_gain).0,
        mean_se(&an_gain).1
    );
    println!(
        "  Stage 22 gain drop int4 -> angular4: {:.4}±{:.4} | G22c {}",
        a_drop_se.0,
        a_drop_se.1,
        if g22c_void { "VOID" } else { pass(g22c) }
    );

    // Stage 23 (declared 2026-12-13n): the distilled student's information at 4 bits,
    // measured as its divergence from the fp32 teacher ensemble.
    let st_shape = readings.iter().all(|r| r.students.len() == 2);
    let mut st_acc: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut st_nll: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut st_js: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut st_teacher_js: Vec<f64> = Vec::new();
    let mut d_all: Vec<f64> = Vec::new();
    if st_shape {
        for r in &readings {
            for (i, s) in r.students.iter().enumerate() {
                st_acc[i].push(s.acc);
                st_nll[i].push(s.nll);
                st_js[i].push(lmean(&s.js));
            }
            let d: Vec<f64> = r.students[1]
                .js
                .iter()
                .zip(&r.students[0].js)
                .map(|(a, b)| a - b)
                .collect();
            d_all.extend(d);
            st_teacher_js.push(lmean(&r.teacher_js));
        }
    }
    let g23a = st_shape
        && readings
            .iter()
            .all(|r| r.paired.iter().all(|(_, a)| a.base_acc >= 0.95))
        && st_acc.iter().flatten().all(|a| *a >= 0.90);
    let paired_js = mean_se(&d_all);
    let teacher_js_se = mean_se(&st_teacher_js);
    let g23_void = !st_shape;
    let g23b = !g23_void && !gate(paired_js, false);
    let g23c = !g23_void && gate(teacher_js_se, false);
    println!(
        "  Stage 23 distilled students: G23a {} G23b {} G23c {}",
        pass(g23a),
        if g23_void { "VOID" } else { pass(g23b) },
        if g23_void { "VOID" } else { pass(g23c) }
    );
    for i in 0..2 {
        println!(
            "    student {}: test acc {:.4}, NLL {:.4}, jsd_teacher {:.6}",
            if i == 0 { "fp32" } else { "int4" },
            mean_se(&st_acc[i]).0,
            mean_se(&st_nll[i]).0,
            mean_se(&st_js[i]).0
        );
    }
    println!(
        "    paired jsd diff int4-fp32 {:.7}±{:.7} over {} rows | teacher jsd {:.7}±{:.7}",
        paired_js.0,
        paired_js.1,
        d_all.len(),
        teacher_js_se.0,
        teacher_js_se.1
    );

    // Stage 24 (declared 2026-12-13o): the student budget sweep. `G24a` is the premise (a
    // better-trained student really does sit closer to its teachers), `G24b` the paired
    // question at the high budget, `G24c` the check that the comparison sharpens.
    let n_budgets = DISTILL_STEPS.len();
    let ds_shape = readings.iter().all(|r| r.distill_sweep.len() == n_budgets);
    let mut ds_acc: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); 2]; n_budgets];
    let mut ds_js: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); 2]; n_budgets];
    let mut ds_diff: Vec<Vec<f64>> = vec![Vec::new(); n_budgets];
    let mut ds_diff_fam: Vec<Vec<f64>> = vec![Vec::new(); n_budgets];
    if ds_shape {
        for r in &readings {
            for (b, (_, students)) in r.distill_sweep.iter().enumerate() {
                for (i, s) in students.iter().enumerate() {
                    ds_acc[b][i].push(s.acc);
                    ds_js[b][i].push(lmean(&s.js));
                }
                let d: Vec<f64> = students[1]
                    .js
                    .iter()
                    .zip(&students[0].js)
                    .map(|(a, b)| a - b)
                    .collect();
                ds_diff_fam[b].push(lmean(&d));
                ds_diff[b].extend(d);
            }
        }
    }
    let hi = n_budgets.saturating_sub(1);
    let ds_premise_acc = ds_shape && ds_acc[hi].iter().flatten().all(|a| *a >= 0.95);
    let ds_falls = (0..2).all(|i| {
        let lo = mean_se(&ds_js[0][i]).0;
        let top = mean_se(&ds_js[hi][i]).0;
        top < lo
    });
    let g24a = ds_premise_acc && ds_falls;
    let ds_void = !ds_shape;
    let hi_diff = mean_se(&ds_diff[hi]);
    let lo_diff = mean_se(&ds_diff[0]);
    let g24b = !ds_void && !gate(hi_diff, false);
    let g24c = !ds_void
        && hi_diff.1 < lo_diff.1
        && hi_diff.0.abs() < 2.0 * hi_diff.1
        && lo_diff.0.abs() < 2.0 * lo_diff.1;
    println!(
        "  Stage 24 student budget: G24a {} G24b {} G24c {}",
        pass(g24a),
        if ds_void { "VOID" } else { pass(g24b) },
        if ds_void { "VOID" } else { pass(g24c) }
    );
    for b in 0..n_budgets {
        if !ds_shape {
            break;
        }
        let d = mean_se(&ds_diff[b]);
        println!(
            "    steps {}: acc {:.4}/{:.4}, jsd {:.6}/{:.6}, paired diff {:.7}±{:.7}",
            DISTILL_STEPS[b],
            mean_se(&ds_acc[b][0]).0,
            mean_se(&ds_acc[b][1]).0,
            mean_se(&ds_js[b][0]).0,
            mean_se(&ds_js[b][1]).0,
            d.0,
            d.1
        );
    }

    // Stage 25 (declared 2026-12-13p): the soft-target student. `G25a` is the premise (the
    // student tracks the teacher mean), `G25b` is power (the paired error reaches the gap's
    // scale), `G25c` is the question (no measurable loss at that scale).
    let sw_shape = readings.iter().all(|r| r.soft_students.len() == 2);
    let mut sw_js: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut sw_acc: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut sw_nll: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut sw_labeled_js: Vec<Vec<f64>> = vec![Vec::new(); 2];
    let mut sw_diff: Vec<f64> = Vec::new();
    if sw_shape {
        for r in &readings {
            for (i, s) in r.soft_students.iter().enumerate() {
                sw_js[i].push(lmean(&s.js));
                sw_acc[i].push(s.acc);
                sw_nll[i].push(s.nll);
                sw_labeled_js[i].push(lmean(&r.students[i].js));
            }
            sw_diff.extend(
                r.soft_students[1]
                    .js
                    .iter()
                    .zip(&r.soft_students[0].js)
                    .map(|(a, b)| a - b),
            );
        }
    }
    let g25a = sw_shape
        && (0..2).all(|i| {
            let soft = mean_se(&sw_js[i]).0;
            let labeled = mean_se(&sw_labeled_js[i]).0;
            soft <= 0.1 * labeled && sw_acc[i].iter().all(|a| *a >= 0.90)
        });
    // Named `soft_void`, not `sw_void`: Stage 18's `sw_void` is a per-budget vector and its log
    // writer below still reads it. The collision rewrote that field (fixed 2026-12-13t).
    let soft_void = !sw_shape;
    let swd = mean_se(&sw_diff);
    let g25b = !soft_void && swd.1 <= 3.0 * teacher_js_se.0;
    let g25c = !soft_void && swd.0.abs() < 2.0 * swd.1;
    println!(
        "  Stage 25 soft student: G25a {} G25b {} G25c {}",
        pass(g25a),
        if soft_void { "VOID" } else { pass(g25b) },
        if soft_void { "VOID" } else { pass(g25c) }
    );
    if sw_shape {
        println!(
            "    jsd soft {:.7}/{:.7} (sampled {:.6}/{:.6}), acc {:.4}/{:.4}, paired diff {:.7}±{:.7}",
            mean_se(&sw_js[0]).0,
            mean_se(&sw_js[1]).0,
            mean_se(&sw_labeled_js[0]).0,
            mean_se(&sw_labeled_js[1]).0,
            mean_se(&sw_acc[0]).0,
            mean_se(&sw_acc[1]).0,
            swd.0,
            swd.1
        );
    }

    // Stage 26 (declared 2026-12-13q): the soft student's budget. `G26a` is the premise (the
    // student reaches its own optimum), `G26b` power, `G26c` the question. Per the declared
    // void clause, `G26b`/`G26c` are recorded VOID when the premise fails.
    let ss_shape = readings
        .iter()
        .all(|r| r.soft_sweep.len() == SOFT_STEPS.len());
    let mut ss_js: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); 2]; SOFT_STEPS.len()];
    let mut ss_acc: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); 2]; SOFT_STEPS.len()];
    let mut ss_diff: Vec<Vec<f64>> = vec![Vec::new(); SOFT_STEPS.len()];
    if ss_shape {
        for r in &readings {
            for (b, (_, students)) in r.soft_sweep.iter().enumerate() {
                for (i, s) in students.iter().enumerate() {
                    ss_js[b][i].push(lmean(&s.js));
                    ss_acc[b][i].push(s.acc);
                }
                ss_diff[b].extend(
                    students[1]
                        .js
                        .iter()
                        .zip(&students[0].js)
                        .map(|(a, b)| a - b),
                );
            }
        }
    }
    let ss_hi = SOFT_STEPS.len().saturating_sub(1);
    let ss_floor = ss_shape
        && (0..2).all(|i| mean_se(&ss_js[ss_hi][i]).0 <= 1e-3)
        && ss_acc[ss_hi].iter().flatten().all(|a| *a >= 0.90);
    let ss_falls = (0..2).all(|i| {
        (1..SOFT_STEPS.len()).all(|b| mean_se(&ss_js[b][i]).0 < mean_se(&ss_js[b - 1][i]).0)
    });
    let g26a = ss_floor && ss_falls;
    let ss_void = !g26a;
    let ssd = if ss_shape {
        mean_se(&ss_diff[ss_hi])
    } else {
        (f64::NAN, f64::NAN)
    };
    let g26b = !ss_void && ssd.1 <= 3.0 * teacher_js_se.0;
    let g26c = !ss_void && ssd.0.abs() < 2.0 * ssd.1;
    println!(
        "  Stage 26 soft budget: G26a {} G26b {} G26c {}",
        pass(g26a),
        if ss_void { "VOID" } else { pass(g26b) },
        if ss_void { "VOID" } else { pass(g26c) }
    );
    for b in 0..SOFT_STEPS.len() {
        if !ss_shape {
            break;
        }
        let d = mean_se(&ss_diff[b]);
        println!(
            "    steps {}: acc {:.4}/{:.4}, jsd {:.7}/{:.7}, paired diff {:.7}±{:.7}",
            SOFT_STEPS[b],
            mean_se(&ss_acc[b][0]).0,
            mean_se(&ss_acc[b][1]).0,
            mean_se(&ss_js[b][0]).0,
            mean_se(&ss_js[b][1]).0,
            d.0,
            d.1
        );
    }

    // Stage 27 (declared 2026-12-13r): the learned codebook against block int4, paired per
    // item. `G27a` is the cost premise, `G27b` the question, `G27c` the accuracy check.
    let cb_shape = !readings.is_empty();
    let mut cb_diff: Vec<f64> = Vec::new();
    let mut cb_rel: Vec<f64> = Vec::new();
    let mut i4_rel: Vec<f64> = Vec::new();
    let mut cb_nll: Vec<f64> = Vec::new();
    let mut i4_nll: Vec<f64> = Vec::new();
    let mut cb_acc: Vec<f64> = Vec::new();
    let mut i4_acc: Vec<f64> = Vec::new();
    let mut cb_pair_fam: Vec<Vec<f64>> = Vec::new();
    let mut cb_bpv: Vec<f64> = Vec::new();
    let mut i4_bpv: Vec<f64> = Vec::new();
    if cb_shape {
        for r in &readings {
            // The logit map is the gate's quantity: it reads the served weights (Stage 21's
            // correction). The content map reads no member weight, and on a shared plan its
            // difference is exactly zero.
            let d: Vec<f64> = r
                .codebook
                .conf_test_losses
                .iter()
                .zip(&r.codebook_int4.conf_test_losses)
                .map(|(a, b)| a - b)
                .collect();
            cb_pair_fam.push(d.clone());
            cb_diff.extend(d);
            cb_rel.push(r.codebook.quant_rel);
            i4_rel.push(r.codebook_int4.quant_rel);
            cb_nll.push(r.codebook.conf_hold);
            i4_nll.push(r.codebook_int4.conf_hold);
            cb_acc.push(r.codebook.base_acc);
            i4_acc.push(r.codebook_int4.base_acc);
            cb_bpv.push(r.codebook_bits_per_value);
            i4_bpv.push(r.int4_bits_per_value);
        }
    }
    let g27a = cb_shape && (0..readings.len()).all(|i| cb_bpv[i] <= 0.6 * i4_bpv[i]);
    let cb_void = !cb_shape || !g27a;
    let cbd = mean_se(&cb_diff);
    let g27b = !cb_void && !gate(cbd, false);
    let g27c = !cb_void && (0..readings.len()).all(|i| cb_acc[i] >= i4_acc[i] - 0.01);
    println!(
        "  Stage 27 learned codebook: G27a {} G27b {} G27c {}",
        pass(g27a),
        if cb_void { "VOID" } else { pass(g27b) },
        if cb_void { "VOID" } else { pass(g27c) }
    );
    if cb_shape {
        println!(
            "    cb4: rel {:.4} (int4 {:.4}), NLL {:.4} (int4 {:.4}), acc {:.4}/{:.4}, storage {:.3}/{:.3} bits",
            mean_se(&cb_rel).0,
            mean_se(&i4_rel).0,
            mean_se(&cb_nll).0,
            mean_se(&i4_nll).0,
            mean_se(&cb_acc).0,
            mean_se(&i4_acc).0,
            mean_se(&cb_bpv).0,
            mean_se(&i4_bpv).0
        );
        println!(
            "    paired NLL diff codebook-int4 {:.4}±{:.4} over {} items",
            cbd.0,
            cbd.1,
            cb_diff.len()
        );
    }

    // Stage 28 (declared 2026-12-13s): the sensitivity ladder. `G28a` asks whether a wrong
    // member is detectable at all, `G28b` orders the damage, `G28c` asks whether 2-bit weights
    // are. Without `G28a` every serving null from Stage 20 on is a power statement.
    const DAMAGE_LABELS: [&str; 5] = ["fp32", "int8", "int4", "int2", "swap"];
    let dmg_shape = readings
        .iter()
        .all(|r| r.damage.len() == DAMAGE_LABELS.len());
    let mut dmg_loss: Vec<Vec<f64>> = vec![Vec::new(); DAMAGE_LABELS.len()];
    let mut dmg_diff: Vec<Vec<f64>> = vec![Vec::new(); DAMAGE_LABELS.len()];
    let mut dmg_rel: Vec<Vec<f64>> = vec![Vec::new(); DAMAGE_LABELS.len()];
    if dmg_shape {
        for r in &readings {
            for (i, (_, arm)) in r.damage.iter().enumerate() {
                let m = lmean(&arm.conf_test_losses);
                dmg_loss[i].push(m);
                dmg_rel[i].push(arm.quant_rel);
                let base = &r.damage[0].1.conf_test_losses;
                dmg_diff[i].extend(arm.conf_test_losses.iter().zip(base).map(|(a, b)| a - b));
            }
        }
    }
    let dmg_void = !dmg_shape;
    let dmg_se: Vec<(f64, f64)> = dmg_diff.iter().map(|v| mean_se(v)).collect();
    let g28a = !dmg_void && gate(dmg_se[4], false);
    let ladder: Vec<f64> = (1..DAMAGE_LABELS.len()).map(|i| dmg_se[i].0).collect();
    // The declared void clause: without `G28a` there is no ladder to order, so the two later
    // gates are recorded void and not scored.
    let g28b = g28a && ladder.windows(2).all(|w| w[0] <= w[1]);
    let g28c = g28a && gate(dmg_se[3], false);
    println!(
        "  Stage 28 damage ladder: G28a {} G28b {} G28c {}",
        if dmg_void { "VOID" } else { pass(g28a) },
        if dmg_void || !g28a {
            "VOID"
        } else {
            pass(g28b)
        },
        if dmg_void || !g28a {
            "VOID"
        } else {
            pass(g28c)
        }
    );
    if dmg_shape {
        for (i, label) in DAMAGE_LABELS.iter().enumerate() {
            println!(
                "    {label}: loss {:.6}, rel {:.4}, diff {:.6}±{:.6}",
                mean_se(&dmg_loss[i]).0,
                mean_se(&dmg_rel[i]).0,
                dmg_se[i].0,
                dmg_se[i].1
            );
        }
    }

    // Stage 29 (declared 2026-12-13t): the frozen-map arm. `G29a` asks whether a wrong model now
    // costs, `G29b` orders the ladder, `G29c` asks whether int4 still escapes 2 se.
    const FROZEN_LABELS: [&str; 5] = ["fp32", "int8", "int4", "int2", "swap"];
    let fz_aligned = readings
        .iter()
        .all(|r| r.frozen_aligned && r.frozen.len() == 5);
    let mut fz_loss: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let mut fz_diff: Vec<Vec<f64>> = vec![Vec::new(); 5];
    if fz_aligned {
        for r in &readings {
            for (i, (_, losses)) in r.frozen.iter().enumerate() {
                fz_loss[i].push(lmean(losses));
                if i > 0 {
                    fz_diff[i].extend(losses.iter().zip(&r.frozen[0].1).map(|(a, b)| a - b));
                }
            }
        }
    }
    let fz_void = !fz_aligned;
    // The reference cell has an empty difference; it is the zero point, not a measurement.
    let fz_se: Vec<(f64, f64)> = fz_diff
        .iter()
        .map(|v| if v.is_empty() { (0.0, 0.0) } else { mean_se(v) })
        .collect();
    let g29a = !fz_void && gate(fz_se[4], false);
    let g29b = g29a && (2..5).all(|i| fz_se[i - 1].0 <= fz_se[i].0);
    let g29c = g29a && !gate(fz_se[2], false);
    println!(
        "  Stage 29 frozen map: G29a {} G29b {} G29c {}",
        if fz_void { "VOID" } else { pass(g29a) },
        if fz_void || !g29a { "VOID" } else { pass(g29b) },
        if fz_void || !g29a { "VOID" } else { pass(g29c) }
    );
    if fz_aligned {
        for (i, label) in FROZEN_LABELS.iter().enumerate() {
            println!(
                "    {label}: frozen loss {:.6}, diff {:.6}±{:.6}",
                mean_se(&fz_loss[i]).0,
                fz_se[i].0,
                fz_se[i].1
            );
        }
    }

    // Stage 30 (declared 2026-12-13u): the external-label plan. `G30a` asks whether a wrong
    // model now costs, `G30b` orders the ladder, `G30c` asks whether int4 still escapes 2 se.
    const EXTERNAL_LABELS: [&str; 5] = ["fp32", "int8", "int4", "int2", "swap"];
    let ex_aligned = readings
        .iter()
        .all(|r| r.external_aligned && r.external.len() == 5);
    let mut ex_loss: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let mut ex_diff: Vec<Vec<f64>> = vec![Vec::new(); 5];
    if ex_aligned {
        for r in &readings {
            for (i, (_, losses)) in r.external.iter().enumerate() {
                ex_loss[i].push(lmean(losses));
                if i > 0 {
                    ex_diff[i].extend(losses.iter().zip(&r.external[0].1).map(|(a, b)| a - b));
                }
            }
        }
    }
    let ex_void = !ex_aligned;
    let ex_se: Vec<(f64, f64)> = ex_diff
        .iter()
        .map(|v| if v.is_empty() { (0.0, 0.0) } else { mean_se(v) })
        .collect();
    let g30a = gate(ex_se[4], ex_void);
    let g30b = g30a && (2..5).all(|i| ex_se[i - 1].0 <= ex_se[i].0);
    let g30c = g30a && !gate(ex_se[2], ex_void);
    println!(
        "  Stage 30 external label: G30a {} G30b {} G30c {}",
        if ex_void { "VOID" } else { pass(g30a) },
        if ex_void || !g30a { "VOID" } else { pass(g30b) },
        if ex_void || !g30a { "VOID" } else { pass(g30c) }
    );
    if ex_aligned {
        for (i, label) in EXTERNAL_LABELS.iter().enumerate() {
            println!(
                "    {label}: external loss {:.6}, diff {:.6}±{:.6}",
                mean_se(&ex_loss[i]).0,
                ex_se[i].0,
                ex_se[i].1
            );
        }
    }

    // Stage 31 (declared 2026-12-13v): the served-set power control. `G31a` asks whether a
    // different model is detectable, `G31b` orders the ladder, `G31c` asks whether int4 still
    // escapes 2 se. `swap` is a diagnostic row and carries no gate.
    const WEAK_LABELS: [&str; 6] = ["fp32", "int8", "int4", "int2", "weak", "swap"];
    let wk_aligned = readings
        .iter()
        .all(|r| r.weakmodel_aligned && r.weakmodel.len() == 7);
    let mut wk_loss: Vec<Vec<f64>> = vec![Vec::new(); 6];
    let mut wk_diff: Vec<Vec<f64>> = vec![Vec::new(); 6];
    if wk_aligned {
        for r in &readings {
            for (i, (_, losses)) in r.weakmodel.iter().take(6).enumerate() {
                wk_loss[i].push(lmean(losses));
                if i > 0 {
                    wk_diff[i].extend(losses.iter().zip(&r.weakmodel[0].1).map(|(a, b)| a - b));
                }
            }
        }
    }
    let wk_void = !wk_aligned;
    let wk_se: Vec<(f64, f64)> = wk_diff
        .iter()
        .map(|v| if v.is_empty() { (0.0, 0.0) } else { mean_se(v) })
        .collect();
    let g31a = gate(wk_se[4], wk_void);
    let g31b = g31a && (2..5).all(|i| wk_se[i - 1].0 <= wk_se[i].0) && wk_se[1].0 <= wk_se[2].0;
    let g31c = g31a && !gate(wk_se[2], wk_void);
    println!(
        "  Stage 31 served set: G31a {} G31b {} G31c {} (swap diagnostic {:.2e}±{:.2e})",
        if wk_void { "VOID" } else { pass(g31a) },
        if wk_void || !g31a { "VOID" } else { pass(g31b) },
        if wk_void || !g31a { "VOID" } else { pass(g31c) },
        wk_se[5].0,
        wk_se[5].1
    );
    if wk_aligned {
        for (i, label) in WEAK_LABELS.iter().enumerate() {
            println!(
                "    {label}: weak-plan loss {:.6}, diff {:.6}±{:.6}",
                mean_se(&wk_loss[i]).0,
                wk_se[i].0,
                wk_se[i].1
            );
        }
    }

    // Stage 32 (declared 2026-12-14a): the arm's sensitivity anchor. `G32a` asks whether a
    // completely untrained member set is visible at all; only then is a serving null scored.
    const ANCHOR_LABELS: [&str; 7] = ["fp32", "int8", "int4", "int2", "weak", "swap", "random"];
    let g32_void = wk_void;
    let mut an_loss: Vec<Vec<f64>> = vec![Vec::new(); 7];
    let mut an_diff: Vec<Vec<f64>> = vec![Vec::new(); 7];
    if !g32_void {
        for r in &readings {
            for (i, (_, losses)) in r.weakmodel.iter().enumerate() {
                an_loss[i].push(lmean(losses));
                if i > 0 {
                    an_diff[i].extend(losses.iter().zip(&r.weakmodel[0].1).map(|(a, b)| a - b));
                }
            }
        }
    }
    let an_se: Vec<(f64, f64)> = an_diff
        .iter()
        .map(|v| if v.is_empty() { (0.0, 0.0) } else { mean_se(v) })
        .collect();
    let g32a = gate(an_se[6], g32_void);
    let g32b =
        g32a && an_se[1].0 <= an_se[2].0 && an_se[2].0 <= an_se[3].0 && an_se[4].0 <= an_se[6].0;
    let g32c = g32a && !gate(an_se[2], g32_void);
    println!(
        "  Stage 32 anchor: G32a {} G32b {} G32c {}",
        if g32_void { "VOID" } else { pass(g32a) },
        if g32_void || !g32a {
            "VOID"
        } else {
            pass(g32b)
        },
        if g32_void || !g32a {
            "VOID"
        } else {
            pass(g32c)
        }
    );
    if !g32_void {
        for (i, label) in ANCHOR_LABELS.iter().enumerate() {
            println!(
                "    {label}: anchor loss {:.6}, diff {:.6}±{:.6}",
                mean_se(&an_loss[i]).0,
                an_se[i].0,
                an_se[i].1
            );
        }
    }

    // Stage 7j: the curve, with its two gates recomputed from the per-family rows.
    let mut g9p = true;
    let mut g9q = true;
    for r in &readings {
        let mut prev = f64::INFINITY;
        for (_, _, err, _) in &r.curve {
            if *err > prev + 1e-12 {
                g9p = false;
            }
            prev = *err;
        }
        let bar = r
            .curve
            .iter()
            .filter(|(_, _, err, _)| *err <= 0.02)
            .map(|(_, cov, _, _)| *cov)
            .fold(0.0f64, f64::max);
        if bar < 0.5 {
            g9q = false;
        }
        print!("  family {} curve:", r.family);
        for (tau, cov, err, _) in &r.curve {
            print!(" tau {tau:.2} cov {cov:.3} err {err:.4}");
        }
        println!();
    }
    println!(
        "  G9p/G9q curve: non-increasing error {} bar 2% at >=50% coverage {}",
        pass(g9p),
        pass(g9q)
    );
    let mut fc = File::create("logs/pcnl_hap_gates/cross_eval_gate_curve.ndjson")?;
    for r in &readings {
        for (tau, cov, err, esc) in &r.curve {
            let row = serde_json::json!({
                "kind": "XVCURVE_ROW",
                "family": r.family,
                "members": MEMBERS,
                "tau": tau,
                "coverage": cov,
                "error_accepted": err,
                "error_escalated": esc,
            });
            writeln!(fc, "{row}")?;
        }
    }
    let verdict_curve = serde_json::json!({
        "kind": "XVCURVE_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "taus": TAUS,
        "g9p": g9p,
        "g9q": g9q,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fc, "{verdict_curve}")?;
    println!("wrote logs/pcnl_hap_gates/cross_eval_gate_curve.ndjson");

    // Stage 9 keeps its own log.
    let mut fp = File::create("logs/pcnl_hap_gates/preference.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_ROW",
            "family": r.family,
            "members": MEMBERS,
            "map_b": r.pref_b,
            "train_nll": r.pref_train_nll,
            "holdout_nll": r.pref_hold_nll,
            "untrained_nll": r.pref_untrained_nll,
            "uniform_nll": r.pref_uniform_nll,
            "agreement": r.pref_agree,
            "chance": r.pref_chance,
            "items_train": r.pref_items_train,
            "items_test": r.pref_items_test,
        });
        writeln!(fp, "{row}")?;
    }
    let verdict_pref = serde_json::json!({
        "kind": "PREF_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g9r": g9r,
        "g9s": g9s,
        "g9t": g9t,
        "map_b": pref_b.0,
        "holdout_nll": pref_hold.0,
        "untrained_nll": pref_untrained.0,
        "uniform_nll": pref_uniform.0,
        "agreement": pref_agree.0,
        "chance": pref_chance.0,
        "bytes": readings.first().map(|r| r.pref_bytes).unwrap_or(0),
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fp, "{verdict_pref}")?;
    println!("wrote logs/pcnl_hap_gates/preference.ndjson");

    // Stage 10 keeps its own log, so Stage 9's stays byte-identical.
    let mut fi = File::create("logs/pcnl_hap_gates/preference_identity.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_ID_ROW",
            "family": r.family,
            "members": MEMBERS,
            "map_b": r.pref_id_b,
            "map_c": r.pref_id_c,
            "train_nll": r.pref_id_train_nll,
            "holdout_nll": r.pref_id_hold_nll,
            "one_feature_nll": r.pref_hold_nll,
            "shuffled_nll": r.pref_id_shuf_nll,
            "uniform_nll": r.pref_uniform_nll,
            "agreement": r.pref_id_agree,
            "chance": r.pref_chance,
            "identity_span": r.pref_id_span,
        });
        writeln!(fi, "{row}")?;
    }
    let verdict_id = serde_json::json!({
        "kind": "PREF_ID_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g10a": g10a,
        "g10b": g10b,
        "g10c": g10c,
        "g10d": g10d,
        "map_b": pref_id_b.0,
        "map_c": pref_id_c.0,
        "holdout_nll": pref_id_hold.0,
        "one_feature_nll": pref_hold.0,
        "shuffled_nll": pref_id_shuf.0,
        "uniform_nll": pref_uniform.0,
        "agreement": pref_id_agree.0,
        "chance": pref_chance.0,
        "identity_span": agg(&|r| r.pref_id_span).0,
        "bytes": readings.first().map(|r| r.pref_id_bytes).unwrap_or(0),
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fi, "{verdict_id}")?;
    println!("wrote logs/pcnl_hap_gates/preference_identity.ndjson");

    // Stage 11 keeps its own log.
    let mut fq = File::create("logs/pcnl_hap_gates/preference_peer.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_PEER_ROW",
            "family": r.family,
            "members": MEMBERS,
            "map_b": r.pref_peer_b,
            "holdout_nll": r.pref_peer_hold_nll,
            "one_feature_nll": r.pref_hold_nll,
            "shuffled_nll": r.pref_peer_shuf_nll,
            "uniform_nll": r.pref_uniform_nll,
            "agreement": r.pref_peer_agree,
            "chance": r.pref_chance,
            "tied_share": r.pref_peer_tied,
        });
        writeln!(fq, "{row}")?;
    }
    let verdict_peer = serde_json::json!({
        "kind": "PREF_PEER_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g11a": g11a,
        "g11b": g11b,
        "g11c": g11c,
        "g11d": g11d,
        "map_b": pref_peer_b.0,
        "holdout_nll": pref_peer_hold.0,
        "one_feature_nll": pref_hold.0,
        "shuffled_nll": pref_peer_shuf.0,
        "uniform_nll": pref_uniform.0,
        "agreement": pref_peer_agree.0,
        "chance": pref_chance.0,
        "tied_share": agg(&|r| r.pref_peer_tied).0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fq, "{verdict_peer}")?;
    println!("wrote logs/pcnl_hap_gates/preference_peer.ndjson");

    // Stage 12 keeps its own log.
    let mut fc = File::create("logs/pcnl_hap_gates/preference_content.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_CONT_ROW",
            "family": r.family,
            "members": MEMBERS,
            "map_b": r.pref_cont_b,
            "holdout_nll": r.pref_cont_hold_nll,
            "one_feature_nll": r.pref_hold_nll,
            "shuffled_nll": r.pref_cont_shuf_nll,
            "uniform_nll": r.pref_uniform_nll,
            "agreement": r.pref_cont_agree,
            "chance": r.pref_chance,
            "tied_share_fit": r.pref_cont_fit_tied,
            "tied_share_test": r.pref_cont_tied,
        });
        writeln!(fc, "{row}")?;
    }
    let verdict_cont = serde_json::json!({
        "kind": "PREF_CONT_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "g12a": g12a,
        "g12b": g12b,
        "g12c": g12c,
        "g12d": g12d,
        "map_b": pref_cont_b.0,
        "holdout_nll": pref_cont_hold.0,
        "one_feature_nll": pref_hold.0,
        "shuffled_nll": pref_cont_shuf.0,
        "uniform_nll": pref_uniform.0,
        "agreement": pref_cont_agree.0,
        "chance": pref_chance.0,
        "tied_share_fit": agg(&|r| r.pref_cont_fit_tied).0,
        "tied_share_test": agg(&|r| r.pref_cont_tied).0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fc, "{verdict_cont}")?;
    println!("wrote logs/pcnl_hap_gates/preference_content.ndjson");

    // Stage 13 keeps its own log.
    let mut fw = File::create("logs/pcnl_hap_gates/preference_weak.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_WEAK_ROW",
            "family": r.family,
            "members": MEMBERS,
            "base_steps": WEAK_BASE_STEPS,
            "member_steps": WEAK_MEMBER_STEPS,
            "base_fit_accuracy": r.weak.base_acc,
            "member_fit_accuracy": r.weak.member_acc,
            "conf_b": r.weak.conf_b,
            "conf_train_nll": r.weak.conf_train,
            "conf_holdout_nll": r.weak.conf_hold,
            "conf_untrained_nll": r.weak.conf_untrained,
            "conf_shuffled_nll": r.weak.conf_shuf,
            "conf_agreement": r.weak.conf_agree,
            "conf_tied_share": r.weak.conf_tied,
            "conf_test_tied_share": r.weak.conf_test_tied,
            "cont_b": r.weak.cont_b,
            "cont_holdout_nll": r.weak.cont_hold,
            "cont_untrained_nll": r.weak.cont_untrained,
            "cont_shuffled_nll": r.weak.cont_shuf,
            "cont_agreement": r.weak.cont_agree,
            "cont_tied_share": r.weak.cont_tied,
            "cont_test_tied_share": r.weak.cont_test_tied,
            "uniform_nll": r.pref_uniform_nll,
            "chance": r.pref_chance,
        });
        writeln!(fw, "{row}")?;
    }
    let verdict_weak = serde_json::json!({
        "kind": "PREF_WEAK_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "base_steps": WEAK_BASE_STEPS,
        "member_steps": WEAK_MEMBER_STEPS,
        "void": weak_void,
        "g13a": g13a,
        "g13b": g13b,
        "g13c": g13c,
        "g13d": g13d,
        "g13e": g13e,
        "base_fit_accuracy": weak.base_acc.0,
        "member_fit_accuracy": weak.member_acc.0,
        "conf_b": weak.conf_b.0,
        "conf_holdout_nll": weak.conf_hold.0,
        "conf_untrained_nll": weak.conf_untrained.0,
        "conf_shuffled_nll": weak.conf_shuf.0,
        "conf_agreement": weak.conf_agree.0,
        "cont_b": weak.cont_b.0,
        "cont_holdout_nll": weak.cont_hold.0,
        "cont_untrained_nll": weak.cont_untrained.0,
        "cont_shuffled_nll": weak.cont_shuf.0,
        "cont_agreement": weak.cont_agree.0,
        "conf_tied_share": weak.conf_tied.0,
        "cont_tied_share": weak.cont_tied.0,
        "conf_test_tied_share": weak.conf_test_tied.0,
        "cont_test_tied_share": weak.cont_test_tied.0,
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fw, "{verdict_weak}")?;
    println!("wrote logs/pcnl_hap_gates/preference_weak.ndjson");

    // Stage 14 keeps its own log.
    let mut fnf = File::create("logs/pcnl_hap_gates/preference_nonfit.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_NONFIT_ROW",
            "family": r.family,
            "members": MEMBERS,
            "base_steps": WEAK_BASE_STEPS,
            "member_steps": NONFIT_MEMBER_STEPS,
            "base_fit_accuracy": r.nonfit.base_acc,
            "member_fit_accuracy": r.nonfit.member_acc,
            "conf_b": r.nonfit.conf_b,
            "conf_train_nll": r.nonfit.conf_train,
            "conf_holdout_nll": r.nonfit.conf_hold,
            "conf_untrained_nll": r.nonfit.conf_untrained,
            "conf_shuffled_nll": r.nonfit.conf_shuf,
            "conf_agreement": r.nonfit.conf_agree,
            "conf_tied_share": r.nonfit.conf_tied,
            "conf_test_tied_share": r.nonfit.conf_test_tied,
            "cont_b": r.nonfit.cont_b,
            "cont_holdout_nll": r.nonfit.cont_hold,
            "cont_untrained_nll": r.nonfit.cont_untrained,
            "cont_shuffled_nll": r.nonfit.cont_shuf,
            "cont_agreement": r.nonfit.cont_agree,
            "cont_tied_share": r.nonfit.cont_tied,
            "cont_test_tied_share": r.nonfit.cont_test_tied,
            "uniform_nll": r.pref_uniform_nll,
            "chance": r.pref_chance,
        });
        writeln!(fnf, "{row}")?;
    }
    let verdict_nonfit = serde_json::json!({
        "kind": "PREF_NONFIT_VERDICT",
        "members": MEMBERS,
        "splits": ["ID"],
        "base_steps": WEAK_BASE_STEPS,
        "member_steps": NONFIT_MEMBER_STEPS,
        "void": nonfit_void,
        "g14a": g14a,
        "g14b": g14b,
        "g14c": g14c,
        "g14d": g14d,
        "g14e": g14e,
        "base_fit_accuracy": nonfit.base_acc.0,
        "member_fit_accuracy": nonfit.member_acc.0,
        "conf_b": nonfit.conf_b.0,
        "conf_holdout_nll": nonfit.conf_hold.0,
        "conf_untrained_nll": nonfit.conf_untrained.0,
        "conf_shuffled_nll": nonfit.conf_shuf.0,
        "conf_agreement": nonfit.conf_agree.0,
        "cont_b": nonfit.cont_b.0,
        "cont_holdout_nll": nonfit.cont_hold.0,
        "cont_untrained_nll": nonfit.cont_untrained.0,
        "cont_shuffled_nll": nonfit.cont_shuf.0,
        "cont_agreement": nonfit.cont_agree.0,
        "conf_tied_share": nonfit.conf_tied.0,
        "cont_tied_share": nonfit.cont_tied.0,
        "conf_test_tied_share": nonfit.conf_test_tied.0,
        "cont_test_tied_share": nonfit.cont_test_tied.0,
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fnf, "{verdict_nonfit}")?;
    println!("wrote logs/pcnl_hap_gates/preference_nonfit.ndjson");

    // Stage 15 keeps its own log.
    let mut ft = File::create("logs/pcnl_hap_gates/preference_transfer.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_TRANSFER_ROW",
            "family": r.family,
            "members": MEMBERS,
            "base_steps": WEAK_BASE_STEPS,
            "member_steps": NONFIT_MEMBER_STEPS,
            "folds": r.nonfit.hold_folds,
            "refused_folds": r.nonfit.hold_bad,
            "items_per_fold": r.nonfit.hold_items,
            "hold_b": r.nonfit.hold_b,
            "hold_b_min": r.nonfit.hold_b_min,
            "hold_b_max": r.nonfit.hold_b_max,
            "hold_nll": r.nonfit.hold_nll,
            "hold_untrained_nll": r.nonfit.hold_untrained,
            "hold_shuffled_nll": r.nonfit.hold_shuf,
            "hold_agreement": r.nonfit.hold_agree,
            "hold_tied_share": r.nonfit.hold_tied,
            "uniform_nll": r.pref_uniform_nll,
            "chance": r.pref_chance,
        });
        writeln!(ft, "{row}")?;
    }
    let verdict_transfer = serde_json::json!({
        "kind": "PREF_TRANSFER_VERDICT",
        "members": MEMBERS,
        "splits": ["class-holdout"],
        "base_steps": WEAK_BASE_STEPS,
        "member_steps": NONFIT_MEMBER_STEPS,
        "void": hold_void,
        "g15a": g15a,
        "g15b": g15b,
        "g15c": g15c,
        "g15d": g15d,
        "folds": nonfit.hold_folds.0,
        "refused_folds": nonfit.hold_bad.0,
        "items_per_fold": nonfit.hold_items.0,
        "hold_b": nonfit.hold_b.0,
        "hold_b_min": nonfit.hold_b_min.0,
        "hold_b_max": nonfit.hold_b_max.0,
        "hold_nll": nonfit.hold_nll.0,
        "hold_untrained_nll": nonfit.hold_untrained.0,
        "hold_shuffled_nll": nonfit.hold_shuf.0,
        "hold_agreement": nonfit.hold_agree.0,
        "hold_tied_share": nonfit.hold_tied.0,
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(ft, "{verdict_transfer}")?;
    println!("wrote logs/pcnl_hap_gates/preference_transfer.ndjson");

    // Stage 16 keeps its own log.
    let mut ff = File::create("logs/pcnl_hap_gates/preference_family.ndjson")?;
    for i in 0..f_nll.len() {
        let own = readings
            .iter()
            .find(|r| r.family == f_test_fam[i])
            .map(|r| r.nonfit.cont_hold)
            .unwrap_or(f64::NAN);
        let row = serde_json::json!({
            "kind": "PREF_FAMILY_ROW",
            "train_family": f_train_fam[i],
            "test_family": f_test_fam[i],
            "members": MEMBERS,
            "base_steps": WEAK_BASE_STEPS,
            "member_steps": NONFIT_MEMBER_STEPS,
            "items": f_items[i],
            "map_b": f_b[i],
            "holdout_nll": f_nll[i],
            "untrained_nll": f_unt[i],
            "shuffled_nll": f_shuf[i],
            "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
            "agreement": f_agree[i],
            "chance": 0.5,
            "tied_share": f_tied[i],
            "own_family_nll": own,
        });
        writeln!(ff, "{row}")?;
    }
    let verdict_family = serde_json::json!({
        "kind": "PREF_FAMILY_VERDICT",
        "members": MEMBERS,
        "splits": ["family-transfer"],
        "base_steps": WEAK_BASE_STEPS,
        "member_steps": NONFIT_MEMBER_STEPS,
        "pairs": f_nll.len(),
        "refused_pairs": f_bad,
        "void": fam_void,
        "g16a": g16a,
        "g16b": g16b,
        "g16c": g16c,
        "g16d": g16d,
        "map_b": f_b_m.0,
        "map_b_se": f_b_m.1,
        "holdout_nll": f_nll_m,
        "untrained_nll": f_unt_m,
        "shuffled_nll": f_shuf_m,
        "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
        "agreement": f_agree_m.0,
        "agreement_se": f_agree_m.1,
        "tied_share": f_tied_m,
        "fixed_untrained": fam_paired(&f_unt, &f_nll).0,
        "fixed_shuffled": fam_paired(&f_shuf, &f_nll).0,
        "fixed_uniform": fam_paired(&fam_uniform, &f_nll).0,
        "fixed_chance": fam_paired(&f_agree, &fam_chance).0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(ff, "{verdict_family}")?;
    println!("wrote logs/pcnl_hap_gates/preference_family.ndjson");

    // Stage 17 keeps its own log.
    let mut fs = File::create("logs/pcnl_hap_gates/preference_strong.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "PREF_STRONG_ROW",
            "family": r.family,
            "members": MEMBERS,
            "member_steps": MEMBER_STEPS,
            "own_third_accuracy": r.strong_own,
            "member_fit_accuracy": r.strong.member_acc,
            "cont_b": r.strong.cont_b,
            "cont_holdout_nll": r.strong.cont_hold,
            "cont_untrained_nll": r.strong.cont_untrained,
            "cont_shuffled_nll": r.strong.cont_shuf,
            "cont_agreement": r.strong.cont_agree,
            "cont_tied_share": r.strong.cont_tied,
            "cont_test_tied_share": r.strong.cont_test_tied,
            "uniform_nll": r.pref_uniform_nll,
            "chance": r.pref_chance,
        });
        writeln!(fs, "{row}")?;
    }
    let verdict_strong = serde_json::json!({
        "kind": "PREF_STRONG_VERDICT",
        "members": MEMBERS,
        "splits": ["row-partition"],
        "member_steps": MEMBER_STEPS,
        "rows_per_member": readings.first().map(|_| 216 / MEMBERS).unwrap_or(0),
        "own_third_min": own_min,
        "own_third_mean": own_mean,
        "void": strong_void,
        "g17a": g17a,
        "g17b": g17b,
        "g17c": g17c,
        "g17d": g17d,
        "g17e": g17e,
        "cont_b": strong.cont_b.0,
        "cont_holdout_nll": strong.cont_hold.0,
        "cont_untrained_nll": strong.cont_untrained.0,
        "cont_shuffled_nll": strong.cont_shuf.0,
        "cont_agreement": strong.cont_agree.0,
        "cont_tied_share": strong.cont_tied.0,
        "cont_test_tied_share": strong.cont_test_tied.0,
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fs, "{verdict_strong}")?;
    println!("wrote logs/pcnl_hap_gates/preference_strong.ndjson");

    // Stage 18 keeps its own log.
    let mut fw = File::create("logs/pcnl_hap_gates/preference_strength.ndjson")?;
    for r in &readings {
        for (s, a) in &r.sweep {
            let row = serde_json::json!({
                "kind": "PREF_STRENGTH_ROW",
                "family": r.family,
                "members": MEMBERS,
                "base_steps": s,
                "member_steps": NONFIT_MEMBER_STEPS,
                "member_accuracy": a.base_acc,
                "cont_b": a.cont_b,
                "cont_holdout_nll": a.cont_hold,
                "cont_untrained_nll": a.cont_untrained,
                "cont_shuffled_nll": a.cont_shuf,
                "cont_agreement": a.cont_agree,
                "cont_tied_share": a.cont_tied,
                "cont_test_tied_share": a.cont_test_tied,
                "void": a.cont_tied >= 1.0,
                "uniform_nll": r.pref_uniform_nll,
                "chance": r.pref_chance,
            });
            writeln!(fw, "{row}")?;
        }
    }
    let verdict_strength = serde_json::json!({
        "kind": "PREF_STRENGTH_VERDICT",
        "members": MEMBERS,
        "splits": ["member-budget"],
        "member_steps": NONFIT_MEMBER_STEPS,
        "base_steps": budgets,
        "void": sw_void,
        "g18a": g18a,
        "g18b": g18b,
        "g18c": g18c,
        "member_accuracy": sw_base.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain": sw_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_se": sw_gain.iter().map(|v| mean_se(v).1).collect::<Vec<f64>>(),
        "cont_gain_shuffled": sw_shuf_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_chance": sw_agree_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_tied_share": sw_tied.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_b": sw_b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "drop": drop_se.0,
        "drop_se": drop_se.1,
        "drop_from": budgets[first],
        "drop_to": budgets[last],
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fw, "{verdict_strength}")?;
    println!("wrote logs/pcnl_hap_gates/preference_strength.ndjson");

    // Stage 19 keeps its own log.
    let mut fo = File::create("logs/pcnl_hap_gates/preference_overlap.ndjson")?;
    for r in &readings {
        for (p, a) in &r.overlap {
            let row = serde_json::json!({
                "kind": "PREF_OVERLAP_ROW",
                "family": r.family,
                "members": MEMBERS,
                "parts": p,
                "member_steps": MEMBER_STEPS,
                "member_accuracy": a.base_acc,
                "cont_b": a.cont_b,
                "cont_holdout_nll": a.cont_hold,
                "cont_untrained_nll": a.cont_untrained,
                "cont_shuffled_nll": a.cont_shuf,
                "cont_agreement": a.cont_agree,
                "cont_tied_share": a.cont_tied,
                "cont_test_tied_share": a.cont_test_tied,
                "void": a.cont_tied >= 1.0,
                "uniform_nll": r.pref_uniform_nll,
                "chance": r.pref_chance,
            });
            writeln!(fo, "{row}")?;
        }
    }
    let verdict_overlap = serde_json::json!({
        "kind": "PREF_OVERLAP_VERDICT",
        "members": MEMBERS,
        "splits": ["fit-row-overlap"],
        "parts": parts,
        "member_steps": MEMBER_STEPS,
        "void": ov_void,
        "g19a": g19a,
        "g19b": g19b,
        "g19c": g19c,
        "g19c_void": g19c_void,
        "member_accuracy": ov_acc.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain": ov_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_se": ov_gain.iter().map(|v| mean_se(v).1).collect::<Vec<f64>>(),
        "cont_gain_shuffled": ov_shuf_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_chance": ov_agree_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_tied_share": ov_tied.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_b": ov_b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "drop": o_drop_se.0,
        "drop_se": o_drop_se.1,
        "drop_from": parts[o_first],
        "drop_to": parts[o_last],
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "bytes": 8,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fo, "{verdict_overlap}")?;
    println!("wrote logs/pcnl_hap_gates/preference_overlap.ndjson");

    // Stage 20 keeps its own log.
    let mut fq = File::create("logs/pcnl_hap_gates/preference_quant.ndjson")?;
    for r in &readings {
        for (label, a) in &r.quant {
            let row = serde_json::json!({
                "kind": "PREF_QUANT_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "bits": if *label == "fp32" { 0 } else { 4 },
                "block": QUANT_BLOCK,
                "radius_restore": *label == "int4+radius",
                "member_steps": MEMBER_STEPS,
                "member_accuracy": a.base_acc,
                "quant_rel_err": a.quant_rel,
                "quant_rho": a.quant_rho,
                "cont_b": a.cont_b,
                "cont_holdout_nll": a.cont_hold,
                "cont_untrained_nll": a.cont_untrained,
                "cont_shuffled_nll": a.cont_shuf,
                "cont_agreement": a.cont_agree,
                "cont_tied_share": a.cont_tied,
                "cont_test_tied_share": a.cont_test_tied,
                "void": a.cont_tied >= 1.0,
                "uniform_nll": r.pref_uniform_nll,
                "chance": r.pref_chance,
            });
            writeln!(fq, "{row}")?;
        }
    }
    let verdict_quant = serde_json::json!({
        "kind": "PREF_QUANT_VERDICT",
        "members": MEMBERS,
        "splits": ["serving-bits"],
        "cells": cells,
        "block": QUANT_BLOCK,
        "member_steps": MEMBER_STEPS,
        "void": qu_void,
        "g20a": g20a,
        "g20b": g20b,
        "g20b_void": q_int4_void,
        "g20c": g20c,
        "g20c_void": g20c_void,
        "member_accuracy": qu_acc.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "quant_rel_err": qu_rel.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain": qu_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_se": qu_gain.iter().map(|v| mean_se(v).1).collect::<Vec<f64>>(),
        "cont_gain_shuffled": qu_shuf_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_gain_chance": qu_agree_gain.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_tied_share": qu_tied.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_b": qu_b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "drop": q_drop_se.0,
        "drop_se": q_drop_se.1,
        "drop_from": cells.first().copied().unwrap_or("fp32"),
        "drop_to": cells.get(1).copied().unwrap_or("int4"),
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fq, "{verdict_quant}")?;
    println!("wrote logs/pcnl_hap_gates/preference_quant.ndjson");

    // Stage 21 keeps its own log.
    let mut fp = File::create("logs/pcnl_hap_gates/preference_paired.ndjson")?;
    for r in &readings {
        for (label, a) in &r.paired {
            let row = serde_json::json!({
                "kind": "PREF_PAIRED_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "bits": if *label == "fp32" { 0 } else { 4 },
                "block": QUANT_BLOCK,
                "member_steps": MEMBER_STEPS,
                "member_accuracy": a.base_acc,
                "quant_rel_err": a.quant_rel,
                "cont_b": a.cont_b,
                "cont_holdout_nll": a.cont_hold,
                "cont_untrained_nll": a.cont_untrained,
                "cont_agreement": a.cont_agree,
                "cont_tied_share": a.cont_tied,
                "cont_test_tied_share": a.cont_test_tied,
                "scored_items": a.cont_test_losses.len(),
                "mean_item_loss": lmean(&a.cont_test_losses),
                "mean_logit_item_loss": lmean(&a.conf_test_losses),
                "void": a.cont_tied >= 1.0,
            });
            writeln!(fp, "{row}")?;
        }
        let diff = mean_se(&r.paired_diff);
        let se_unpaired_family = (mean_se(&r.paired[0].1.conf_test_losses).1.powi(2)
            + mean_se(&r.paired[1].1.conf_test_losses).1.powi(2))
        .sqrt();
        let fam = serde_json::json!({
            "kind": "PREF_PAIRED_DIFF",
            "family": r.family,
            "members": MEMBERS,
            "items": r.paired_diff.len(),
            "mean": diff.0,
            "se": diff.1,
            "se_unpaired": se_unpaired_family,
        });
        writeln!(fp, "{fam}")?;
    }
    let verdict_paired = serde_json::json!({
        "kind": "PREF_PAIRED_VERDICT",
        "members": MEMBERS,
        "splits": ["shared-item-set"],
        "cells": pcells,
        "block": QUANT_BLOCK,
        "member_steps": MEMBER_STEPS,
        "void": g21_void,
        "g21a": g21a,
        "g21b": g21b,
        "g21c": g21c,
        "g21d": g21d,
        "member_accuracy": pr_acc.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_tied_share": pr_tied.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_b": pr_b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "cont_holdout_nll": pr_hold.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": paired_diff_se.0,
        "paired_loss_diff_se": paired_diff_se.1,
        "paired_content_diff": mean_se(&cont_diff_all).0,
        "paired_content_max_abs": cont_diff_all.iter().fold(0.0f64, |m, d| m.max(d.abs())),
        "paired_family_diff": paired_fam_se.0,
        "paired_family_diff_se": paired_fam_se.1,
        "unpaired_loss_diff_se": unpaired,
        "family_se": mean_se(&pr_fam_diff).1,
        "scored_items": diff_all.len(),
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fp, "{verdict_paired}")?;
    println!("wrote logs/pcnl_hap_gates/preference_paired.ndjson");

    // Stage 22 keeps its own log.
    let mut fa = File::create("logs/pcnl_hap_gates/preference_angular.ndjson")?;
    for r in &readings {
        let angular = &r.angular;
        let int4 = quant_ref(r, 1);
        for (label, a) in [("int4", int4), ("angular4", angular)] {
            let row = serde_json::json!({
                "kind": "PREF_ANGULAR_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "bits": 4,
                "block": QUANT_BLOCK,
                "member_steps": MEMBER_STEPS,
                "member_accuracy": a.base_acc,
                "quant_rel_err": a.quant_rel,
                "quant_rho": a.quant_rho,
                "cont_b": a.cont_b,
                "cont_holdout_nll": a.cont_hold,
                "cont_untrained_nll": a.cont_untrained,
                "cont_shuffled_nll": a.cont_shuf,
                "cont_agreement": a.cont_agree,
                "cont_tied_share": a.cont_tied,
                "cont_test_tied_share": a.cont_test_tied,
                "void": a.cont_tied >= 1.0,
                "uniform_nll": r.pref_uniform_nll,
                "chance": r.pref_chance,
            });
            writeln!(fa, "{row}")?;
        }
    }
    let verdict_angular = serde_json::json!({
        "kind": "PREF_ANGULAR_VERDICT",
        "members": MEMBERS,
        "splits": ["quantizer-geometry"],
        "cells": ["int4", "angular4"],
        "block": QUANT_BLOCK,
        "member_steps": MEMBER_STEPS,
        "void": an_void,
        "g22a": g22a,
        "g22b": g22b,
        "g22b_void": an_void,
        "g22c": g22c,
        "g22c_void": g22c_void,
        "member_accuracy": mean_se(&an_acc).0,
        "quant_rel_err": mean_se(&an_rel).0,
        "cont_gain": mean_se(&an_gain).0,
        "cont_gain_se": mean_se(&an_gain).1,
        "cont_gain_shuffled": mean_se(&an_shuf).0,
        "cont_gain_chance": mean_se(&an_agree).0,
        "cont_tied_share": mean_se(&an_tied).0,
        "cont_b": mean_se(&an_b).0,
        "drop": a_drop_se.0,
        "drop_se": a_drop_se.1,
        "drop_from": "int4",
        "drop_to": "angular4",
        "uniform_nll": pref_uniform.0,
        "chance": pref_chance.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fa, "{verdict_angular}")?;
    println!("wrote logs/pcnl_hap_gates/preference_angular.ndjson");

    // Stage 23 keeps its own log.
    let mut fd = File::create("logs/pcnl_hap_gates/preference_distill.ndjson")?;
    for r in &readings {
        for s in &r.students {
            let row = serde_json::json!({
                "kind": "PREF_DISTILL_ROW",
                "family": r.family,
                "members": MEMBERS,
                "student": s.label,
                "teacher_bits": if s.label == "fp32" { 0 } else { 4 },
                "block": QUANT_BLOCK,
                "member_steps": MEMBER_STEPS,
                "fit_draws": FIT_DRAWS,
                "test_accuracy": s.acc,
                "test_nll": s.nll,
                "jsd_teacher": lmean(&s.js),
                "scored_rows": s.js.len(),
            });
            writeln!(fd, "{row}")?;
        }
        let d = mean_se(
            &r.students[1]
                .js
                .iter()
                .zip(&r.students[0].js)
                .map(|(a, b)| a - b)
                .collect::<Vec<f64>>(),
        );
        let diff = serde_json::json!({
            "kind": "PREF_DISTILL_DIFF",
            "family": r.family,
            "members": MEMBERS,
            "rows": r.students[1].js.len(),
            "mean": d.0,
            "se": d.1,
            "teacher_jsd": lmean(&r.teacher_js),
        });
        writeln!(fd, "{diff}")?;
    }
    let verdict_distill = serde_json::json!({
        "kind": "PREF_DISTILL_VERDICT",
        "members": MEMBERS,
        "splits": ["student-teacher-bits"],
        "students": ["fp32", "int4"],
        "block": QUANT_BLOCK,
        "member_steps": MEMBER_STEPS,
        "void": g23_void,
        "g23a": g23a,
        "g23b": g23b,
        "g23b_void": g23_void,
        "g23c": g23c,
        "g23c_void": g23_void,
        "test_accuracy": st_acc.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "test_nll": st_nll.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "jsd_teacher": st_js.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_jsd_diff": paired_js.0,
        "paired_jsd_diff_se": paired_js.1,
        "teacher_jsd": teacher_js_se.0,
        "teacher_jsd_se": teacher_js_se.1,
        "scored_rows": d_all.len(),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fd, "{verdict_distill}")?;
    println!("wrote logs/pcnl_hap_gates/preference_distill.ndjson");

    // Stage 24 keeps its own log.
    let mut fds = File::create("logs/pcnl_hap_gates/preference_distill_sweep.ndjson")?;
    for r in &readings {
        for (b, (steps, students)) in r.distill_sweep.iter().enumerate() {
            for s in students {
                let row = serde_json::json!({
                    "kind": "PREF_DISTILL_SWEEP_ROW",
                    "family": r.family,
                    "members": MEMBERS,
                    "student": s.label,
                    "teacher_bits": if s.label == "fp32" { 0 } else { 4 },
                    "student_steps": steps,
                    "block": QUANT_BLOCK,
                    "fit_draws": FIT_DRAWS,
                    "test_accuracy": s.acc,
                    "test_nll": s.nll,
                    "jsd_teacher": lmean(&s.js),
                    "scored_rows": s.js.len(),
                });
                writeln!(fds, "{row}")?;
            }
            let d = mean_se(
                &students[1]
                    .js
                    .iter()
                    .zip(&students[0].js)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<f64>>(),
            );
            let diff = serde_json::json!({
                "kind": "PREF_DISTILL_SWEEP_DIFF",
                "family": r.family,
                "members": MEMBERS,
                "student_steps": steps,
                "rows": students[1].js.len(),
                "mean": d.0,
                "se": d.1,
                "teacher_jsd": lmean(&r.teacher_js),
                "budget": b,
            });
            writeln!(fds, "{diff}")?;
        }
    }
    let verdict_sweep = serde_json::json!({
        "kind": "PREF_DISTILL_SWEEP_VERDICT",
        "members": MEMBERS,
        "splits": ["student-budget"],
        "students": ["fp32", "int4"],
        "budgets": DISTILL_STEPS,
        "block": QUANT_BLOCK,
        "void": ds_void,
        "g24a": g24a,
        "g24b": g24b,
        "g24b_void": ds_void,
        "g24c": g24c,
        "g24c_void": ds_void,
        "test_accuracy": ds_acc
            .iter()
            .map(|b| b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
        "jsd_teacher": ds_js
            .iter()
            .map(|b| b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
        "paired_jsd_diff": ds_diff.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_jsd_diff_se": ds_diff.iter().map(|v| mean_se(v).1).collect::<Vec<f64>>(),
        "teacher_jsd": teacher_js_se.0,
        "teacher_jsd_se": teacher_js_se.1,
        "scored_rows": ds_diff.first().map(|v| v.len()).unwrap_or(0),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fds, "{verdict_sweep}")?;
    println!("wrote logs/pcnl_hap_gates/preference_distill_sweep.ndjson");

    // Stage 25 keeps its own log.
    let mut fsw = File::create("logs/pcnl_hap_gates/preference_soft_distill.ndjson")?;
    for r in &readings {
        for s in &r.soft_students {
            let row = serde_json::json!({
                "kind": "PREF_SOFT_DISTILL_ROW",
                "family": r.family,
                "members": MEMBERS,
                "student": s.label,
                "teacher_bits": if s.label == "fp32" { 0 } else { 4 },
                "student_steps": MEMBER_STEPS,
                "block": QUANT_BLOCK,
                "loss": "soft-nll",
                "fit_draws": 1,
                "test_accuracy": s.acc,
                "test_nll": s.nll,
                "jsd_teacher": lmean(&s.js),
                "scored_rows": s.js.len(),
            });
            writeln!(fsw, "{row}")?;
        }
    }
    let verdict_soft = serde_json::json!({
        "kind": "PREF_SOFT_DISTILL_VERDICT",
        "members": MEMBERS,
        "loss": "soft-nll",
        "students": ["fp32", "int4"],
        "block": QUANT_BLOCK,
        "void": soft_void,
        "g25a": g25a,
        "g25b": g25b,
        "g25b_void": soft_void,
        "g25c": g25c,
        "g25c_void": soft_void,
        "test_accuracy": [mean_se(&sw_acc[0]).0, mean_se(&sw_acc[1]).0],
        "test_nll": [mean_se(&sw_nll[0]).0, mean_se(&sw_nll[1]).0],
        "jsd_teacher": [mean_se(&sw_js[0]).0, mean_se(&sw_js[1]).0],
        "jsd_teacher_labeled": [
            mean_se(&sw_labeled_js[0]).0,
            mean_se(&sw_labeled_js[1]).0
        ],
        "paired_jsd_diff": swd.0,
        "paired_jsd_diff_se": swd.1,
        "teacher_jsd": teacher_js_se.0,
        "teacher_jsd_se": teacher_js_se.1,
        "scored_rows": sw_diff.len(),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fsw, "{verdict_soft}")?;
    println!("wrote logs/pcnl_hap_gates/preference_soft_distill.ndjson");

    // Stage 26 keeps its own log.
    let mut fss = File::create("logs/pcnl_hap_gates/preference_soft_sweep.ndjson")?;
    for r in &readings {
        for (steps, students) in &r.soft_sweep {
            for s in students {
                let row = serde_json::json!({
                    "kind": "PREF_SOFT_SWEEP_ROW",
                    "family": r.family,
                    "members": MEMBERS,
                    "student": s.label,
                    "teacher_bits": if s.label == "fp32" { 0 } else { 4 },
                    "student_steps": steps,
                    "block": QUANT_BLOCK,
                    "loss": "soft-nll",
                    "test_accuracy": s.acc,
                    "test_nll": s.nll,
                    "jsd_teacher": lmean(&s.js),
                    "scored_rows": s.js.len(),
                });
                writeln!(fss, "{row}")?;
            }
        }
    }
    let verdict_ss = serde_json::json!({
        "kind": "PREF_SOFT_SWEEP_VERDICT",
        "members": MEMBERS,
        "loss": "soft-nll",
        "students": ["fp32", "int4"],
        "budgets": SOFT_STEPS,
        "block": QUANT_BLOCK,
        "void": ss_void,
        "g26a": g26a,
        "g26b": g26b,
        "g26b_void": ss_void,
        "g26c": g26c,
        "g26c_void": ss_void,
        "test_accuracy": ss_acc
            .iter()
            .map(|b| b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
        "jsd_teacher": ss_js
            .iter()
            .map(|b| b.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
        "paired_jsd_diff": ss_diff.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_jsd_diff_se": ss_diff.iter().map(|v| mean_se(v).1).collect::<Vec<f64>>(),
        "teacher_jsd": teacher_js_se.0,
        "teacher_jsd_se": teacher_js_se.1,
        "scored_rows": ss_diff.first().map(|v| v.len()).unwrap_or(0),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fss, "{verdict_ss}")?;
    println!("wrote logs/pcnl_hap_gates/preference_soft_sweep.ndjson");

    // Stage 27 keeps its own log.
    let mut fcb = File::create("logs/pcnl_hap_gates/preference_codebook.ndjson")?;
    for (i, r) in readings.iter().enumerate() {
        for (label, arm, bpv) in [
            ("int4", &r.codebook_int4, r.int4_bits_per_value),
            ("cb4", &r.codebook, r.codebook_bits_per_value),
        ] {
            let row = serde_json::json!({
                "kind": "PREF_CODEBOOK_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "codebook_bits": if label == "cb4" { CB_BITS } else { 0 },
                "codebook_block": CB_BLOCK,
                "bits_per_value": bpv,
                "quant_rel_err": arm.quant_rel,
                "quant_rho": arm.quant_rho,
                "member_accuracy": arm.base_acc,
                "conf_tied_share": arm.conf_tied,
                "conf_b": arm.conf_b,
                "conf_holdout_nll": arm.conf_hold,
                "paired_nll_diff": mean_se(&cb_pair_fam[i]).0,
                "paired_nll_se": mean_se(&cb_pair_fam[i]).1,
                "scored_items": cb_pair_fam[i].len(),
            });
            writeln!(fcb, "{row}")?;
        }
    }
    let verdict_codebook = serde_json::json!({
        "kind": "PREF_CODEBOOK_VERDICT",
        "members": MEMBERS,
        "cells": ["int4", "cb4"],
        "codebook_bits": CB_BITS,
        "codebook_block": CB_BLOCK,
        "void": cb_void,
        "g27a": g27a,
        "g27b": g27b,
        "g27b_void": cb_void,
        "g27c": g27c,
        "g27c_void": cb_void,
        "bits_per_value": [mean_se(&i4_bpv).0, mean_se(&cb_bpv).0],
        "quant_rel_err": [mean_se(&i4_rel).0, mean_se(&cb_rel).0],
        "cont_holdout_nll": [mean_se(&i4_nll).0, mean_se(&cb_nll).0],
        "member_accuracy": [mean_se(&i4_acc).0, mean_se(&cb_acc).0],
        "paired_nll_diff": cbd.0,
        "paired_nll_diff_se": cbd.1,
        "scored_items": cb_diff.len(),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fcb, "{verdict_codebook}")?;
    println!("wrote logs/pcnl_hap_gates/preference_codebook.ndjson");

    // Stage 28 keeps its own log.
    let mut fdm = File::create("logs/pcnl_hap_gates/preference_damage.ndjson")?;
    for (i, r) in readings.iter().enumerate() {
        for (j, &(label, ref arm)) in r.damage.iter().enumerate() {
            let d: Vec<f64> = arm
                .conf_test_losses
                .iter()
                .zip(&r.damage[0].1.conf_test_losses)
                .map(|(a, b)| a - b)
                .collect();
            let ds = mean_se(&d);
            let row = serde_json::json!({
                "kind": "PREF_DAMAGE_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "bits": if label == "swap" { 0 } else { [0u8, 8, 4, 2, 0][j] },
                "swap": label == "swap",
                "block": QUANT_BLOCK,
                "quant_rel_err": arm.quant_rel,
                "mean_logit_item_loss": mean_se(&arm.conf_test_losses).0,
                "paired_loss_diff": ds.0,
                "paired_loss_se": ds.1,
                "scored_items": d.len(),
                "uniform_nll": pref_uniform.0,
            });
            writeln!(fdm, "{row}")?;
            let _ = i;
        }
    }
    let verdict_damage = serde_json::json!({
        "kind": "PREF_DAMAGE_VERDICT",
        "members": MEMBERS,
        "cells": DAMAGE_LABELS,
        "block": QUANT_BLOCK,
        "void": dmg_void,
        "g28a": g28a,
        "g28b": g28b,
        "g28c": g28c,
        "g28b_void": dmg_void || !g28a,
        "g28c_void": dmg_void || !g28a,
        "mean_logit_item_loss": dmg_loss.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "quant_rel_err": dmg_rel.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": dmg_se.iter().map(|v| v.0).collect::<Vec<f64>>(),
        "paired_loss_se": dmg_se.iter().map(|v| v.1).collect::<Vec<f64>>(),
        "scored_items": dmg_diff.first().map(|v| v.len()).unwrap_or(0),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fdm, "{verdict_damage}")?;
    println!("wrote logs/pcnl_hap_gates/preference_damage.ndjson");

    // Stage 29 keeps its own log.
    let mut ffz = File::create("logs/pcnl_hap_gates/preference_frozen.ndjson")?;
    for r in &readings {
        for (label, losses) in &r.frozen {
            let d: Vec<f64> = losses
                .iter()
                .zip(&r.frozen[0].1)
                .map(|(a, b)| a - b)
                .collect();
            let ds = mean_se(&d);
            let row = serde_json::json!({
                "kind": "PREF_FROZEN_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": label,
                "block": QUANT_BLOCK,
                "frozen_map": true,
                "mean_frozen_loss": mean_se(losses).0,
                "paired_loss_diff": ds.0,
                "paired_loss_se": ds.1,
                "scored_items": losses.len(),
                "aligned": r.frozen_aligned,
                "uniform_nll": pref_uniform.0,
            });
            writeln!(ffz, "{row}")?;
        }
    }
    let verdict_frozen = serde_json::json!({
        "kind": "PREF_FROZEN_VERDICT",
        "members": MEMBERS,
        "cells": FROZEN_LABELS,
        "block": QUANT_BLOCK,
        "void": fz_void,
        "g29a": g29a,
        "g29b": g29b,
        "g29c": g29c,
        "g29b_void": fz_void || !g29a,
        "g29c_void": fz_void || !g29a,
        "mean_frozen_loss": fz_loss.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": fz_se.iter().map(|v| v.0).collect::<Vec<f64>>(),
        "paired_loss_se": fz_se.iter().map(|v| v.1).collect::<Vec<f64>>(),
        "scored_items": fz_diff.first().map(|v| v.len()).unwrap_or(0),
        "uniform_nll": pref_uniform.0,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(ffz, "{verdict_frozen}")?;
    println!("wrote logs/pcnl_hap_gates/preference_frozen.ndjson");

    // Stage 30 keeps its own log.
    let mut fex = File::create("logs/pcnl_hap_gates/preference_external.ndjson")?;
    for r in &readings {
        for (j, (label, losses)) in r.external.iter().enumerate() {
            let d: Vec<f64> = losses
                .iter()
                .zip(&r.external[0].1)
                .map(|(a, b)| a - b)
                .collect();
            let ds = mean_se(&d);
            let row = serde_json::json!({
                "kind": "PREF_EXTERNAL_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": *label,
                "bits": if *label == "swap" { 0 } else { [0u8, 8, 4, 2, 0][j] },
                "swap": *label == "swap",
                "label": "true-class",
                "mean_external_loss": mean_se(losses).0,
                "paired_loss_diff": ds.0,
                "paired_loss_se": ds.1,
                "scored_items": losses.len(),
                "map_b": r.external_map_b,
                "aligned": r.external_aligned,
                "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
            });
            writeln!(fex, "{row}")?;
        }
    }
    let verdict_external = serde_json::json!({
        "kind": "PREF_EXTERNAL_VERDICT",
        "members": MEMBERS,
        "cells": EXTERNAL_LABELS,
        "label": "true-class",
        "void": ex_void,
        "g30a": g30a,
        "g30b": g30b,
        "g30c": g30c,
        "g30b_void": ex_void || !g30a,
        "g30c_void": ex_void || !g30a,
        "mean_external_loss": ex_loss.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": ex_se.iter().map(|v| v.0).collect::<Vec<f64>>(),
        "paired_loss_se": ex_se.iter().map(|v| v.1).collect::<Vec<f64>>(),
        "map_b": readings.iter().map(|r| r.external_map_b).collect::<Vec<f64>>(),
        "scored_items": ex_diff.first().map(|v| v.len()).unwrap_or(0),
        "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fex, "{verdict_external}")?;
    println!("wrote logs/pcnl_hap_gates/preference_external.ndjson");

    // Stage 31 keeps its own log.
    let mut fwk = File::create("logs/pcnl_hap_gates/preference_served_set.ndjson")?;
    for r in &readings {
        for (j, (label, losses)) in r.weakmodel.iter().take(6).enumerate() {
            let d: Vec<f64> = losses
                .iter()
                .zip(&r.weakmodel[0].1)
                .map(|(a, b)| a - b)
                .collect();
            let ds = mean_se(&d);
            let row = serde_json::json!({
                "kind": "PREF_SERVED_SET_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": *label,
                "bits": if *label == "swap" { 0 } else { [0u8, 8, 4, 2, 0, 0][j] },
                "swap": *label == "swap",
                "weak": *label == "weak",
                "weak_steps": if *label == "weak" { WEAK_MEMBER_STEPS } else { 0 },
                "label": "true-class",
                "mean_weak_loss": mean_se(losses).0,
                "paired_loss_diff": ds.0,
                "paired_loss_se": ds.1,
                "scored_items": losses.len(),
                "map_b": r.weakmodel_map_b,
                "aligned": r.weakmodel_aligned,
                "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
            });
            writeln!(fwk, "{row}")?;
        }
    }
    let verdict_weak = serde_json::json!({
        "kind": "PREF_SERVED_SET_VERDICT",
        "members": MEMBERS,
        "cells": WEAK_LABELS,
        "label": "true-class",
        "weak_steps": WEAK_MEMBER_STEPS,
        "void": wk_void,
        "g31a": g31a,
        "g31b": g31b,
        "g31c": g31c,
        "g31b_void": wk_void || !g31a,
        "g31c_void": wk_void || !g31a,
        "mean_weak_loss": wk_loss.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": wk_se.iter().map(|v| v.0).collect::<Vec<f64>>(),
        "paired_loss_se": wk_se.iter().map(|v| v.1).collect::<Vec<f64>>(),
        "map_b": readings.iter().map(|r| r.weakmodel_map_b).collect::<Vec<f64>>(),
        "swapped_items": wk_diff[5].len(),
        "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fwk, "{verdict_weak}")?;
    println!("wrote logs/pcnl_hap_gates/preference_served_set.ndjson");

    // Stage 32 keeps its own log: the reference and the anchor, per family.
    let mut fan = File::create("logs/pcnl_hap_gates/preference_anchor.ndjson")?;
    for r in &readings {
        for (j, label) in ["fp32", "random"].iter().enumerate() {
            // Index 0 is the reference; the anchor is the last cell of the list.
            let idx = if j == 0 {
                0
            } else {
                r.weakmodel.len().saturating_sub(1)
            };
            let losses = &r.weakmodel[idx].1;
            let d: Vec<f64> = losses
                .iter()
                .zip(&r.weakmodel[0].1)
                .map(|(a, b)| a - b)
                .collect();
            let ds = mean_se(&d);
            let row = serde_json::json!({
                "kind": "PREF_ANCHOR_ROW",
                "family": r.family,
                "members": MEMBERS,
                "cell": *label,
                "anchor": j == 1,
                "anchor_steps": if j == 1 { 0 } else { MEMBER_STEPS },
                "label": "true-class",
                "mean_anchor_loss": mean_se(losses).0,
                "paired_loss_diff": ds.0,
                "paired_loss_se": ds.1,
                "scored_items": losses.len(),
                "map_b": r.weakmodel_map_b,
                "aligned": r.weakmodel_aligned,
                "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
            });
            writeln!(fan, "{row}")?;
        }
    }
    let verdict_anchor = serde_json::json!({
        "kind": "PREF_ANCHOR_VERDICT",
        "members": MEMBERS,
        "cells": ANCHOR_LABELS,
        "label": "true-class",
        "anchor_steps": 0,
        "void": g32_void,
        "g32a": g32a,
        "g32b": g32b,
        "g32c": g32c,
        "g32b_void": g32_void || !g32a,
        "g32c_void": g32_void || !g32a,
        "mean_anchor_loss": an_loss.iter().map(|v| mean_se(v).0).collect::<Vec<f64>>(),
        "paired_loss_diff": an_se.iter().map(|v| v.0).collect::<Vec<f64>>(),
        "paired_loss_se": an_se.iter().map(|v| v.1).collect::<Vec<f64>>(),
        "map_b": readings.iter().map(|r| r.weakmodel_map_b).collect::<Vec<f64>>(),
        "scored_items": an_diff[6].len(),
        "uniform_nll": (MEMBERS as f64 - 1.0).ln(),
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    writeln!(fan, "{verdict_anchor}")?;
    println!("wrote logs/pcnl_hap_gates/preference_anchor.ndjson");
    Ok(())
}

fn pass(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}
