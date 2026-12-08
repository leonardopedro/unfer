//! R15.8b — the all-see-all two-round probability vote over `K` independently
//! trained transformers.
//!
//! This is the packet `docs/PCNL_STATUS.md` §R15.8b declared and left unrun, and
//! it is deliberately *not* a pcnl campaign: the members are ordinary
//! transformer students trained by the crate's own Adam on the true labels, one
//! per declared seed, with no warm entry, no satisficing hinge, no hit-and-run
//! chain and no shared teacher.  What varies is only where training landed.
//!
//! The rule, exactly as declared:
//!
//! 1. **Members** — `K` students, seed `family + 11·i`, independent parameter
//!    initialisations.  `Φ_m` is the member's own fit-row data penalty,
//!    `½ Σ_r ‖f_m(x_r) − y_r‖² / σ²`, i.e. the (summed) quantity its Adam run
//!    minimised up to the member-independent constant; only differences of `Φ`
//!    enter the Wilks weight, so the constant is never chosen.
//! 2. **Round 1 — proposals** — a uniformly random member order is walked
//!    (Fisher–Yates from a declared seed) and each member puts one answer `a_m`
//!    on the table.  A member's answer is its own prediction, so the order is
//!    structure, not information: what the round buys is that the set is fixed
//!    before round 2 opens.
//! 3. **Round 2 — scores** — every member returns `q_m ∈ Δ^K`, one probability
//!    per proposed answer, so every member sees every answer at least once.
//!    The score is the member's own penalty at that answer, turned into a
//!    distribution by `distill::soft_vote` with a scale-free temperature
//!    `σ² = temperature · spread²`.
//! 4. **Member weight** — `p_m ∝ Q(k/2, Φ_m − Φ_min)`, `distill::wilks_weights`
//!    unchanged; the equal-weight control is the all-zero penalty vector.
//! 5. **Combination** — `q = Σ_m p_m q_m`; the reported output is the
//!    `q`-weighted mean `Σ_c q_c a_c` (the general form of the rule), with the
//!    `argmax q` selection reported beside it.  `distill::answer_vote` is the
//!    `T → 0` one-hot control: each member puts all of its mass on its single
//!    preferred answer.
//!
//! The baseline the packet is judged against is the equal-weight mean of the
//! same `K` answers on the same rows.  Every arm is scored on the 120 test rows
//! of the 20ng fixture split the rest of R15 uses, three seed families give the
//! paired interval, and the declared second `K` is `5` (a subset of the `10` by
//! the seed formula, so the members are nested exactly).
//!
//! Declared deviation: this crate's `adam_fit` is full-batch, so a member has no
//! minibatch order to vary; seed diversity enters through the initialisation
//! only.  The log prints `batch=full` so the deviation is visible in the record.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_soft_vote
//! ```

use pcnl::distill::{SoftVoteOutcome, answer_vote, soft_vote, wilks_weights};
use pcnl::ensemble_diag::rmse;
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    SyntheticTeacher, VectorRegression, VectorShapes, adam_fit, init_flat_prior, predict_batch,
};

// ---------------------------------------------------------------------------
// Frozen protocol.  `NOISE`/`PRIOR_SIGMA`/`LAMBDA`/Adam steps and learning rate
// are the R14/R15 label-control values, so a member here is the same fit the
// `label-control` arm of §R15.1 records.
// ---------------------------------------------------------------------------

const NOISE: f64 = 0.05;
const PRIOR_SIGMA: f64 = 0.05;
const LAMBDA: f64 = 1.0;
const ADAM_STEPS: usize = 400;
const ADAM_LR: f64 = 2e-3;
const FAMILIES: [u64; 3] = [101, 202, 303];
/// Declared member counts: `5` is nested in `10` by the seed formula.
const KS: [usize; 2] = [5, 10];
const WILKS_KS: [usize; 3] = [1, 2, 8];
const TEMPERATURES: [f64; 3] = [0.25, 1.0, 4.0];
/// Declared extension for the `wide` replay: §R15.8b finding 3 measured the
/// gain rising monotonically over `{0.25, 1, 4}` with the `τ → ∞` limit equal
/// to the baseline, so the grid is widened to bracket the interior maximum.
const TEMPERATURES_WIDE: [f64; 6] = [0.25, 1.0, 4.0, 8.0, 16.0, 64.0];
const ORDER_SEED: u64 = 20_261_207;

fn flat(t: candle_core::Tensor) -> Vec<f32> {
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

/// One independently trained member: its weights and the fit-row data penalty
/// `Φ_m` its own Adam run minimised.
struct Member {
    theta: Vec<f32>,
    penalty: f64,
}

fn train_members(
    shapes: VectorShapes,
    x: &[f32],
    y: &[f32],
    rows: usize,
    family: u64,
    count: usize,
) -> Vec<Member> {
    let target =
        VectorRegression::new(shapes, x.to_vec(), y.to_vec(), NOISE, LAMBDA).expect("fit target");
    (0..count)
        .map(|i| {
            let seed = family + 11 * i as u64;
            let theta0 = init_flat_prior(&shapes, PRIOR_SIGMA, seed);
            let (theta, _trace) = adam_fit(&target, theta0, ADAM_STEPS, ADAM_LR);
            let theta = flat(theta);
            let preds = predict_batch(&theta, &shapes, x, rows).expect("fit predictions");
            let sse: f64 = preds
                .iter()
                .zip(y)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum();
            Member {
                // `½ Σ_r ‖f_m − y‖² / σ²`, in the units a χ² difference is
                // declared in.  The prior and the log-normalisation contribute
                // the same constant to every member, so they cannot move a weight.
                penalty: 0.5 * sse / (NOISE * NOISE),
                theta,
            }
        })
        .collect()
}

/// The round-1 visit order, walked with a declared Fisher–Yates shuffle.
fn visit_order(k: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..k).collect();
    let mut state = seed | 1;
    for i in (1..k).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((state >> 33) as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

/// One scored arm on one family.
struct Arm {
    rmse: f64,
    argmax_rmse: f64,
    entropy: f64,
    top: f64,
    distinct: f64,
}

fn score_arm(
    outcomes: &[SoftVoteOutcome],
    proposals: &[Vec<Vec<f64>>],
    y: &[f64],
    q: usize,
    rows: usize,
) -> Arm {
    let mut mean = Vec::with_capacity(rows * q);
    let mut argmax = Vec::with_capacity(rows * q);
    for (r, out) in outcomes.iter().enumerate() {
        mean.extend_from_slice(&out.mean);
        argmax.extend_from_slice(&proposals[r][out.argmax]);
    }
    let entropy = outcomes.iter().map(|o| o.entropy).sum::<f64>() / rows as f64;
    let top = outcomes.iter().map(|o| o.top).sum::<f64>() / rows as f64;
    // Mean number of proposals carrying at least 1% of the combined mass: how
    // many of the round-1 answers the rule keeps alive.
    let distinct = outcomes
        .iter()
        .map(|o| o.q.iter().filter(|v| **v > 0.01).count() as f64)
        .sum::<f64>()
        / rows as f64;
    Arm {
        rmse: rmse(&mean, y).expect("arm rmse"),
        argmax_rmse: rmse(&argmax, y).expect("argmax rmse"),
        entropy,
        top,
        distinct,
    }
}

fn main() {
    let wide = std::env::args().any(|a| a == "wide");
    let temps: &[f64] = if wide {
        &TEMPERATURES_WIDE
    } else {
        &TEMPERATURES
    };
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let synthetic = SyntheticTeacher::new(input, q, 20261127);

    // The same ladder §R15.1 builds, so "the 240 fit rows / 120 test rows" mean
    // the same physical rows as every other R15 campaign and the targets are
    // recomputed from the frozen fixture rather than read from a log.
    let mut rows_xy: Vec<(Vec<f32>, Vec<f64>)> = Vec::new();
    let mut test: Vec<(Vec<f32>, Vec<f64>)> = Vec::new();
    for (split, name) in [(Split::Train, "train"), (Split::Test, "test")] {
        let x = table.x(split);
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
            if name == "train" {
                rows_xy.push((embedding, targets));
            } else {
                test.push((embedding, targets));
            }
        }
    }
    let flatten = |rows: &[(Vec<f32>, Vec<f64>)]| -> (Vec<f32>, Vec<f64>) {
        let mut x = Vec::with_capacity(rows.len() * input);
        let mut y = Vec::with_capacity(rows.len() * q);
        for (e, t) in rows {
            x.extend_from_slice(e);
            y.extend_from_slice(t);
        }
        (x, y)
    };
    let (fit_x, fit_y) = flatten(&rows_xy);
    let (test_x, test_y) = flatten(&test);
    let fit_rows = rows_xy.len();
    let test_rows = test.len();
    let shapes = VectorShapes::with_width(input, q, 8, 16, 2, 4).expect("shape");
    let params = shapes.flat_size();

    println!(
        "r15_8b=protocol fixture=ultrabert_20ng4 fit_rows={fit_rows} test_rows={test_rows} \
         families={FAMILIES:?} members={KS:?} shape=w8l2ff16t4 params={params} seeds=family+11*i \
         init_sigma={PRIOR_SIGMA} adam_steps={ADAM_STEPS} adam_lr={ADAM_LR} batch=full \
         objective=label-sse noise={NOISE} penalty=0.5*sse_fit/noise^2 \
         temperatures={temps:?} wilks_ks={WILKS_KS:?} order_seed={ORDER_SEED} rounds=2 \
         baseline=equal_weight_mean paired=per_family"
    );

    // Paired deltas per arm, one entry per family, in family order; the summary
    // below turns each into a mean ± SE over the three families.
    let mut deltas: std::collections::BTreeMap<(usize, String), Vec<f64>> =
        std::collections::BTreeMap::new();
    let mut uniform_by_family: std::collections::BTreeMap<usize, Vec<f64>> =
        std::collections::BTreeMap::new();

    for &family in &FAMILIES {
        let fit_y_f32: Vec<f32> = fit_y.iter().map(|v| *v as f32).collect();
        let members = train_members(shapes, &fit_x, &fit_y_f32, fit_rows, family, KS[1]);
        let fit_rmse: Vec<f64> = members
            .iter()
            .map(|m| {
                let preds = predict_batch(&m.theta, &shapes, &fit_x, fit_rows).expect("fit rmse");
                let preds: Vec<f64> = preds.into_iter().map(f64::from).collect();
                rmse(&preds, &fit_y).expect("fit rmse")
            })
            .collect();
        let penalties: Vec<f64> = members.iter().map(|m| m.penalty).collect();
        let preds: Vec<Vec<f64>> = members
            .iter()
            .map(|m| {
                predict_batch(&m.theta, &shapes, &test_x, test_rows)
                    .expect("test predictions")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            })
            .collect();

        // Round 1: the declared random order, then one answer per member.
        let order = visit_order(KS[1], ORDER_SEED + family);
        println!(
            "r15_8b=family family={family} round1_order={order:?} \
             member_fit_rmse={fit_rmse:?} member_penalties={penalties:?}"
        );

        for &k_members in &KS {
            // Proposals on every test row: `proposals[r][m]` is member `m`'s answer.
            let mut proposals: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(k_members); test_rows];
            for r in 0..test_rows {
                for pred in preds.iter().take(k_members) {
                    proposals[r].push(pred[r * q..(r + 1) * q].to_vec());
                }
            }
            // The equal-weight mean of the same answers is the baseline the
            // packet is judged against.
            let mut uniform = Vec::with_capacity(test_rows * q);
            for row in &proposals {
                for c in 0..q {
                    uniform.push(row.iter().map(|a| a[c]).sum::<f64>() / k_members as f64);
                }
            }
            let uniform_rmse = rmse(&uniform, &test_y).expect("uniform rmse");
            let member_rmse: Vec<f64> = preds[..k_members]
                .iter()
                .map(|p| rmse(p, &test_y).expect("member rmse"))
                .collect();
            println!(
                "r15_8b=baseline family={family} K={k_members} rmse={uniform_rmse:.6} \
                 member_mean_rmse={:.6} best_member_rmse={:.6}",
                member_rmse.iter().sum::<f64>() / k_members as f64,
                member_rmse.iter().cloned().fold(f64::INFINITY, f64::min)
            );
            for &k_df in &WILKS_KS {
                let p = wilks_weights(&penalties[..k_members], k_df).expect("wilks weights");
                println!(
                    "r15_8b=weights family={family} K={k_members} k={k_df} \
                     top_share={:.4} p={p:?}",
                    p.iter().cloned().fold(0.0, f64::max)
                );
            }
            uniform_by_family
                .entry(k_members)
                .or_default()
                .push(uniform_rmse);

            // A member's score at an answer is its own squared-error penalty
            // there: `½‖a_c − f_m‖²`.  Zero at its own proposal.
            let mut scores: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(k_members); test_rows];
            for (r, row) in proposals.iter().enumerate() {
                for pred in preds.iter().take(k_members) {
                    let own = &pred[r * q..(r + 1) * q];
                    let line: Vec<f64> = row
                        .iter()
                        .map(|a| {
                            0.5 * a
                                .iter()
                                .zip(own)
                                .map(|(v, f)| (v - f) * (v - f))
                                .sum::<f64>()
                        })
                        .collect();
                    scores[r].push(line);
                }
            }
            let equal_penalties = vec![0.0f64; k_members];
            for (weighting, penalty_vec) in [
                ("wilks", &penalties[..k_members]),
                ("equal", &equal_penalties[..]),
            ] {
                for &k_df in &WILKS_KS {
                    if weighting == "equal" && k_df != WILKS_KS[0] {
                        // The equal-weight arm does not depend on the degrees of
                        // freedom, so it is declared once.
                        continue;
                    }
                    let mut hot = Vec::with_capacity(test_rows);
                    for r in 0..test_rows {
                        hot.push(
                            answer_vote(&scores[r], &proposals[r], penalty_vec, k_df)
                                .expect("answer vote"),
                        );
                    }
                    let arm = score_arm(&hot, &proposals, &test_y, q, test_rows);
                    println!(
                        "r15_8b=arm family={family} K={k_members} weighting={weighting} \
                         k={k_df} rule=answer tau=0 rmse={:.6} argmax_rmse={:.6} \
                         delta={:+.6} entropy={:.6} top={:.6} support={:.3}",
                        arm.rmse,
                        arm.argmax_rmse,
                        arm.rmse - uniform_rmse,
                        arm.entropy,
                        arm.top,
                        arm.distinct
                    );
                    deltas
                        .entry((
                            k_members,
                            format!("weighting={weighting} k={k_df} rule=answer tau=0"),
                        ))
                        .or_default()
                        .push(arm.rmse - uniform_rmse);
                    for &tau in temps {
                        let mut soft = Vec::with_capacity(test_rows);
                        for r in 0..test_rows {
                            soft.push(
                                soft_vote(&scores[r], &proposals[r], penalty_vec, k_df, tau)
                                    .expect("soft vote"),
                            );
                        }
                        let arm = score_arm(&soft, &proposals, &test_y, q, test_rows);
                        println!(
                            "r15_8b=arm family={family} K={k_members} weighting={weighting} \
                             k={k_df} rule=soft tau={tau} rmse={:.6} argmax_rmse={:.6} \
                             delta={:+.6} entropy={:.6} top={:.6} support={:.3}",
                            arm.rmse,
                            arm.argmax_rmse,
                            arm.rmse - uniform_rmse,
                            arm.entropy,
                            arm.top,
                            arm.distinct
                        );
                        deltas
                            .entry((
                                k_members,
                                format!("weighting={weighting} k={k_df} rule=soft tau={tau}"),
                            ))
                            .or_default()
                            .push(arm.rmse - uniform_rmse);
                    }
                }
            }
        }
    }

    // Paired summaries: one delta per family per arm, so `±SE` is over the
    // three families the R15 record always uses (`2` df).
    for (k_members, families) in &uniform_by_family {
        let (uniform_mean, uniform_se) = mean_se(families);
        println!(
            "r15_8b=baseline_summary K={k_members} rmse_mean={uniform_mean:.6} \
             se={uniform_se:.6} families={families:?} vs=equal_weight_mean"
        );
    }
    for ((k_members, arm), per_family) in &deltas {
        let (mean, se) = mean_se(per_family);
        let (uniform_mean, _) = mean_se(&uniform_by_family[k_members]);
        let negative = per_family.iter().filter(|d| **d < 0.0).count();
        let se_units = if se > 0.0 {
            (mean / se).abs()
        } else {
            f64::INFINITY
        };
        println!(
            "r15_8b=summary K={k_members} {arm} rmse_mean={:.6} se={se:.6} \
             delta_mean={mean:+.6} delta_se={se:.6} se_units={se_units:.2} \
             families_better={negative}/{} vs=equal_weight_mean",
            uniform_mean + mean,
            per_family.len()
        );
    }

    println!(
        "r15_8b=runtime_ok families={} params={params}",
        FAMILIES.len()
    );
}
