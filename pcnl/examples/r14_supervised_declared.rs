//! R14/P4 — declared-budget supervised campaign: the **full** frozen 20
//! Newsgroups fixture split plus a class-holdout OOD split.
//!
//! `r14_supervised_multiseed` already runs the declared 57 378-parameter
//! `VectorShapes::new(768, 2)` architecture across three seed families, but it
//! truncates the fixture to `120` train / `60` test rows and keeps the short
//! pilot chains.  This example closes that budget gap instead of changing the
//! protocol:
//!
//! * **ID campaign** — fit on all `240` fixture train rows, score on all `120`
//!   test rows (the fixture's complete split: 60 train / 30 test rows per
//!   class).
//! * **OOD campaign** — identical protocol, but the fit set excludes every
//!   class-3 row.  The ID score is then the classes-0..2 test rows and the OOD
//!   score is all `90` class-3 rows (60 train + 30 test) the arms never saw.
//!   This is a held-out-class covariate shift, declared before scoring.
//! * **Longer chains** — the pCNL tier runs 600 steps (was 300) and the
//!   geometry-aware hit-and-run tier 200 moves (was 80), retaining the same
//!   20 draws per member.
//!
//! Everything else (τ, κ, α, δ, hinge, prior, Adam budget, knee rule, M = 3,
//! seed families) is frozen at the recorded P4 values so the aggregates stay
//! comparable with `logs/pcnl_r14_gates/supervised_multiseed.log`.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r14_supervised_declared
//! ```

use std::collections::BTreeMap;

use candle_core::{Tensor};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, member_record, warm_entry};
use pcnl::ensemble_diag::{
    effective_rank, in_region_fraction, normal_coverage, prediction_spread, rmse as rmse_of,
};
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::swa::{barrier_height, batch_average, straight_line_barrier};
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, SyntheticTeacher, VectorRegression, VectorSamplerConfig,
    VectorShapes, adam_fit, init_flat_prior, predict as predict_flat, run_chain_with_covariances,
    run_hit_and_run,
};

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

struct Sharp<'a> {
    inner: &'a Satisficing<PerRow<'a>>,
    lambda: f64,
}

impl EnergyTarget for Sharp<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn energy_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        let (u, g) = self.inner.energy_and_grad(theta)?;
        Some((
            self.lambda * u,
            g.into_iter()
                .map(|x| (self.lambda * f64::from(x)) as f32)
                .collect(),
        ))
    }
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

/// Frozen encoder features + teacher targets for one split of rows.
struct EvalSplit {
    name: &'static str,
    x: Vec<f32>,
    y: Vec<f64>,
    rows: usize,
}

impl EvalSplit {
    fn new(name: &'static str, dim: usize, rows: &[(Vec<f32>, Vec<f64>)]) -> Self {
        let mut x = Vec::with_capacity(rows.len() * dim);
        let mut y = Vec::with_capacity(rows.len() * 2);
        for (e, t) in rows {
            x.extend_from_slice(e);
            y.extend_from_slice(t);
        }
        Self {
            name,
            x,
            y,
            rows: rows.len(),
        }
    }
}

fn member_prediction(shapes: &VectorShapes, w: &[f32], split: &EvalSplit) -> Vec<f64> {
    let mut out = Vec::with_capacity(split.rows * shapes.output);
    for i in 0..split.rows {
        let e = &split.x[i * shapes.input..(i + 1) * shapes.input];
        let p = predict_flat(w, shapes, e).expect("prediction");
        out.extend(p.iter().map(|v| f64::from(*v)));
    }
    out
}

#[derive(Clone, Copy)]
struct Metrics {
    rmse: f64,
    coverage: f64,
    in_region: f64,
    rank: f64,
    disagreement: f64,
}

fn score(
    shapes: &VectorShapes,
    train: &VectorRegression,
    split: &EvalSplit,
    members: &[Vec<f32>],
    tau: f64,
    noise: f64,
) -> (Metrics, Vec<f64>) {
    let member_preds: Vec<Vec<f64>> = members
        .iter()
        .map(|w| member_prediction(shapes, w, split))
        .collect();
    let spread = prediction_spread(&member_preds).expect("spread");
    let sigma: Vec<f64> = spread
        .variance
        .iter()
        .map(|v| (v + noise * noise).sqrt())
        .collect();
    let losses: Vec<f64> = members.iter().map(|w| loss_at(train, w)).collect();
    (
        Metrics {
            rmse: rmse_of(&spread.mean, &split.y).expect("rmse"),
            coverage: normal_coverage(&spread.mean, &sigma, &split.y, 0.9).expect("coverage"),
            in_region: in_region_fraction(&losses, tau).expect("in-region"),
            rank: effective_rank(&member_preds).expect("rank"),
            disagreement: spread.disagreement,
        },
        spread.mean,
    )
}

fn paired_abs_delta(a: &[f64], b: &[f64], y: &[f64]) -> f64 {
    let diffs: Vec<f64> = a
        .iter()
        .zip(b)
        .zip(y)
        .map(|((a, b), y)| (a - y).abs() - (b - y).abs())
        .collect();
    diffs.iter().sum::<f64>() / diffs.len() as f64
}

/// `(campaign, arm, split)` → one value per seed family.
type Table = BTreeMap<(String, String, String), Vec<f64>>;

struct Campaign {
    name: &'static str,
    fit: EvalSplit,
    evals: Vec<EvalSplit>,
}

struct Protocol {
    shapes: VectorShapes,
    prior_sigma: f64,
    noise: f64,
    lambda: f64,
    config: SatisficingConfig,
    strict: SatisficingConfig,
    adam_steps: usize,
    seed_families: Vec<u64>,
    members: usize,
    chain: VectorSamplerConfig,
    hitrun: HitRunConfig,
    warm: WarmEntryConfig,
}

const ARM_NAMES: [&str; 10] = [
    "radical-single",
    "radical-deep",
    "knee-stopped",
    "sgd-swa",
    "sharp-gibbs",
    "satisficing-pcnl",
    "satisficing-hitrun",
    "distilled-student",
    "label-control",
    "prior-only",
];

/// The seven per-campaign result tables, borrowed together so one call fills
/// them and `run_campaign` stays within the argument budget.
struct Tables<'a> {
    rmse: &'a mut Table,
    cov: &'a mut Table,
    inreg: &'a mut Table,
    rank: &'a mut Table,
    disagree: &'a mut Table,
    paired: &'a mut Table,
    fidelity: &'a mut Table,
}

fn run_campaign(campaign: &Campaign, p: &Protocol, tables: &mut Tables<'_>) {
    let Tables {
        rmse,
        cov,
        inreg,
        rank,
        disagree,
        paired,
        fidelity,
    } = tables;
    let n_fit = campaign.fit.rows;
    let train = VectorRegression::new(
        p.shapes,
        campaign.fit.x.clone(),
        campaign.fit.y.iter().map(|v| *v as f32).collect(),
        p.noise,
        p.lambda,
    )
    .expect("fit target");
    let per_row = PerRow {
        inner: &train,
        n: n_fit as f64,
    };
    let sat = Satisficing::new(per_row, p.config, "vector-regression", "mean").expect("config");
    let strict =
        Satisficing::new(per_row, p.strict, "vector-regression", "mean").expect("strict config");
    let prior_c: Vec<f64> = p
        .shapes
        .prior_scales()
        .iter()
        .map(|s| p.prior_sigma * p.prior_sigma * s * s)
        .collect();
    let proposal_c: Vec<f64> = prior_c.iter().map(|c| c * 1e-6).collect();
    let fit_split = EvalSplit {
        name: "fit",
        x: campaign.fit.x.clone(),
        y: campaign.fit.y.clone(),
        rows: n_fit,
    };

    println!(
        "r14=declared campaign={} fit_rows={} prior_sigma={} noise={} tau={} kappa={} alpha={} delta={} hinge={} members={} seeds={} pcnl_steps={} hitrun_moves={}",
        campaign.name,
        n_fit,
        p.prior_sigma,
        p.noise,
        p.config.tau,
        p.config.kappa,
        p.config.alpha,
        p.config.delta,
        p.config.hinge.label(),
        p.members,
        p.seed_families.len(),
        p.chain.steps,
        p.hitrun.moves
    );
    println!(
        "target_identity={} campaign={}",
        sat.identity(&prior_c),
        campaign.name
    );

    for (family_index, &family) in p.seed_families.iter().enumerate() {
        let started = std::time::Instant::now();
        let seeds: Vec<u64> = (0..p.members as u64).map(|k| family + 11 * k).collect();
        let starts: Vec<Vec<f32>> = seeds
            .iter()
            .map(|&seed| flat(&init_flat_prior(&p.shapes, p.prior_sigma, seed)))
            .collect();

        // Radical single / deep: full-convergence Adam, no stopper.
        let (t, radical_trace) = adam_fit(&train, tensor(&starts[0]), p.adam_steps, 2e-3);
        let radical_single = flat(&t);
        let mut radical_deep = Vec::new();
        for s in &starts {
            let (t, _) = adam_fit(&train, tensor(s), p.adam_steps, 2e-3);
            radical_deep.push(flat(&t));
        }

        // Knee-stopped ensemble: warm entry to the satisficing ceiling.
        let mut knee = Vec::new();
        for (i, s) in starts.iter().enumerate() {
            let warm = warm_entry(&per_row, s, p.warm).expect("warm entry");
            let record = member_record(&sat, &warm.theta, seeds[i], &warm).expect("member");
            knee.push(record.weights);
        }

        // Constant-LR SGD-SWA on the first basin, with a straight-line barrier.
        let (t, _) = adam_fit(&train, tensor(&knee[0]), 100, 2e-3);
        let mut swa_theta = flat(&t);
        let mut snapshots = Vec::new();
        for _ in 0..10 {
            let (t, _) = adam_fit(&train, tensor(&swa_theta), 10, 2e-3);
            swa_theta = flat(&t);
            snapshots.push(swa_theta.clone());
        }
        let swa = batch_average(&snapshots).expect("swa average");
        let barrier = straight_line_barrier(
            snapshots.first().expect("snapshot"),
            snapshots.last().expect("snapshot"),
            20,
            |w| loss_at(&train, w),
        )
        .expect("barrier");

        // Sharp-Gibbs control (tau = 0 spirit: concentrated likelihood).
        let sharp = Sharp {
            inner: &sat,
            lambda: 300.0,
        };
        let sharp_chain = run_chain_with_covariances(
            &sharp,
            &prior_c,
            &proposal_c,
            VectorSamplerConfig {
                steps: 200,
                burn: 40,
                thin: 1,
                draws: 1,
                ..p.chain
            },
            knee[0].clone(),
            family + 900,
        )
        .expect("sharp chain");

        // Plan CN pCNL tier and geometry-aware hit-and-run tier.
        let mut pcnl = Vec::new();
        let mut pcnl_accept = (0usize, 0usize);
        for (i, _) in starts.iter().enumerate() {
            let chain = run_chain_with_covariances(
                &sat,
                &prior_c,
                &proposal_c,
                p.chain,
                knee[i].clone(),
                seeds[i] + 700,
            )
            .expect("pcnl chain");
            pcnl_accept.0 += chain.accepted;
            pcnl_accept.1 += chain.proposals;
            pcnl.push(chain.theta);
        }
        let mut hitrun = Vec::new();
        let mut hitrun_accept = (0usize, 0usize);
        let mut hitrun_in = 0usize;
        let mut hitrun_draws = 0usize;
        for (i, _) in starts.iter().enumerate() {
            let chain = run_hit_and_run(
                &strict,
                &prior_c,
                p.hitrun.clone(),
                knee[i].clone(),
                seeds[i] + 800,
            )
            .expect("hit-and-run chain");
            hitrun_accept.0 += chain.accepted;
            hitrun_accept.1 += chain.proposals;
            for d in &chain.draws {
                if loss_at(&train, d) <= p.strict.tau {
                    hitrun_in += 1;
                }
                hitrun_draws += 1;
            }
            // Declared selection rule: last in-region draw, else the endpoint.
            let retained = chain
                .draws
                .iter()
                .rev()
                .find(|d| loss_at(&train, d) <= p.strict.tau)
                .cloned()
                .unwrap_or(chain.theta);
            hitrun.push(retained);
        }

        // Posterior-predictive distillation of the hit-and-run ensemble and an
        // equal-budget label-trained control with the same architecture/init.
        let teacher_preds: Vec<Vec<f64>> = hitrun
            .iter()
            .map(|w| member_prediction(&p.shapes, w, &fit_split))
            .collect();
        let teacher_mean = {
            let mut m = vec![0.0; teacher_preds[0].len()];
            for pred in &teacher_preds {
                for (acc, v) in m.iter_mut().zip(pred) {
                    *acc += *v;
                }
            }
            for v in &mut m {
                *v /= teacher_preds.len() as f64;
            }
            m
        };
        let student_y: Vec<f32> = teacher_mean.iter().map(|v| *v as f32).collect();
        let student_target = VectorRegression::new(
            p.shapes,
            campaign.fit.x.clone(),
            student_y,
            p.noise,
            p.lambda,
        )
        .expect("distill target");
        let (t, _) = adam_fit(
            &student_target,
            init_flat_prior(&p.shapes, p.prior_sigma, 777),
            p.adam_steps,
            2e-3,
        );
        let student = flat(&t);
        let (t, _) = adam_fit(
            &train,
            init_flat_prior(&p.shapes, p.prior_sigma, 777),
            p.adam_steps,
            2e-3,
        );
        let control = flat(&t);

        let arms: [(&str, Vec<Vec<f32>>); 10] = [
            ("radical-single", vec![radical_single.clone()]),
            ("radical-deep", radical_deep.clone()),
            ("knee-stopped", knee.clone()),
            ("sgd-swa", vec![swa.clone()]),
            ("sharp-gibbs", vec![sharp_chain.theta.clone()]),
            ("satisficing-pcnl", pcnl.clone()),
            ("satisficing-hitrun", hitrun.clone()),
            ("distilled-student", vec![student.clone()]),
            ("label-control", vec![control.clone()]),
            ("prior-only", starts.clone()),
        ];

        let mut preds: BTreeMap<&str, Vec<(String, Vec<f64>)>> = BTreeMap::new();
        for (name, members) in &arms {
            for split in &campaign.evals {
                let (metrics, pred) =
                    score(&p.shapes, &train, split, members, p.strict.tau, p.noise);
                rmse.entry((campaign.name.into(), (*name).into(), split.name.into()))
                    .or_default()
                    .push(metrics.rmse);
                cov.entry((campaign.name.into(), (*name).into(), split.name.into()))
                    .or_default()
                    .push(metrics.coverage);
                inreg
                    .entry((campaign.name.into(), (*name).into(), split.name.into()))
                    .or_default()
                    .push(metrics.in_region);
                rank.entry((campaign.name.into(), (*name).into(), split.name.into()))
                    .or_default()
                    .push(metrics.rank);
                disagree
                    .entry((campaign.name.into(), (*name).into(), split.name.into()))
                    .or_default()
                    .push(metrics.disagreement);
                preds
                    .entry(*name)
                    .or_default()
                    .push((split.name.to_string(), pred));
                println!(
                    "seed={family} campaign={} split={} arm={name} rmse={:.6} coverage90={:.4} in_region={:.3} eff_rank={:.4} disagreement={:.6e}",
                    campaign.name,
                    split.name,
                    metrics.rmse,
                    metrics.coverage,
                    metrics.in_region,
                    metrics.rank,
                    metrics.disagreement
                );
            }
        }

        // Paired row-level contrasts on every evaluation split.
        for (a, b) in [
            ("satisficing-pcnl", "knee-stopped"),
            ("satisficing-hitrun", "knee-stopped"),
            ("distilled-student", "label-control"),
        ] {
            for split in &campaign.evals {
                let pa = preds[a]
                    .iter()
                    .find(|(s, _)| s == split.name)
                    .map(|(_, p)| p);
                let pb = preds[b]
                    .iter()
                    .find(|(s, _)| s == split.name)
                    .map(|(_, p)| p);
                if let (Some(pa), Some(pb)) = (pa, pb) {
                    let delta = paired_abs_delta(pa, pb, &split.y);
                    paired
                        .entry((
                            campaign.name.into(),
                            format!("{a}_vs_{b}"),
                            split.name.into(),
                        ))
                        .or_default()
                        .push(delta);
                }
            }
        }

        // Teacher–student fidelity on the transfer (fit) rows.
        let student_fit = member_prediction(&p.shapes, &student, &fit_split);
        let teacher_rmse = rmse_of(&student_fit, &teacher_mean).expect("teacher rmse");
        fidelity
            .entry((
                campaign.name.into(),
                "distilled-student".into(),
                "fit".into(),
            ))
            .or_default()
            .push(teacher_rmse);

        println!(
            "movement campaign={} seed={family} pcnl_accept={}/{} hitrun_accept={}/{} hitrun_in_region_draws={}/{} sharp_accept={}/{} swa_barrier={:.6} radical_first={:.4} radical_last={:.4}",
            campaign.name,
            pcnl_accept.0,
            pcnl_accept.1,
            hitrun_accept.0,
            hitrun_accept.1,
            hitrun_in,
            hitrun_draws,
            sharp_chain.accepted,
            sharp_chain.proposals,
            barrier_height(&barrier).unwrap(),
            radical_trace.first().copied().unwrap_or(f64::NAN),
            radical_trace.last().copied().unwrap_or(f64::NAN)
        );
        println!(
            "seed_wall_clock campaign={} family={family_index} seconds={:.2}",
            campaign.name,
            started.elapsed().as_secs_f64()
        );
    }
}

/// One fixture row: embedding, teacher targets, class, split name, row index.
type LabeledRow = (Vec<f32>, Vec<f64>, u32, &'static str, usize);

fn main() {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let teacher = SyntheticTeacher::new(input, q, 20261127);
    let noise = 0.05;

    // Every fixture row, with its class label, target vector and row identity.
    let mut rows: Vec<LabeledRow> = Vec::new();
    for (split, name) in [(Split::Train, "train"), (Split::Test, "test")] {
        let x = table.x(split);
        let y = table.y(split);
        let n = x.len() / input;
        for i in 0..n {
            let embedding = x[i * input..(i + 1) * input].to_vec();
            let targets: Vec<f64> = teacher
                .targets(
                    &embedding,
                    noise,
                    9000 + i as u64 + 10_000 * (name == "test") as u64,
                )
                .into_iter()
                .map(f64::from)
                .collect();
            rows.push((embedding, targets, y[i], name, i));
        }
    }
    let n_train = rows.iter().filter(|r| r.3 == "train").count();
    let n_test = rows.iter().filter(|r| r.3 == "test").count();

    // ID campaign: fit every train row, score every test row.
    let fit_all: Vec<(Vec<f32>, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.3 == "train")
        .map(|r| (r.0.clone(), r.1.clone()))
        .collect();
    let test_all: Vec<(Vec<f32>, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.3 == "test")
        .map(|r| (r.0.clone(), r.1.clone()))
        .collect();

    // OOD campaign: hold class 3 out of the fit set entirely.
    let held_out = 3u32;
    let fit_ood: Vec<(Vec<f32>, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.3 == "train" && r.2 != held_out)
        .map(|r| (r.0.clone(), r.1.clone()))
        .collect();
    let id_ood: Vec<(Vec<f32>, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.3 == "test" && r.2 != held_out)
        .map(|r| (r.0.clone(), r.1.clone()))
        .collect();
    let ood_rows: Vec<(Vec<f32>, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.2 == held_out)
        .map(|r| (r.0.clone(), r.1.clone()))
        .collect();

    let shapes = VectorShapes::new(input, q).expect("declared vector shapes");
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
    let protocol = Protocol {
        shapes,
        prior_sigma: 0.05,
        noise,
        lambda: 1.0,
        config,
        strict,
        adam_steps: 400,
        seed_families: vec![101, 202, 303],
        members: 3,
        // Declared longer chains than the reduced multiseed pilot.
        chain: VectorSamplerConfig {
            steps: 600,
            burn: 120,
            thin: 24,
            rho: 0.9,
            refresh: 0.01,
            prior_sigma: 0.05,
            draws: 20,
        },
        hitrun: HitRunConfig {
            moves: 200,
            burn: 40,
            thin: 8,
            draws: 20,
            width: 1.0,
            max_expand: 32,
            max_shrink: 64,
        },
        warm: WarmEntryConfig {
            max_steps: 300,
            lr: 0.02,
            tau: 0.75,
            knee: KneeRule::default(),
        },
    };

    let campaigns = vec![
        Campaign {
            name: "id",
            fit: EvalSplit::new("fit", input, &fit_all),
            evals: vec![EvalSplit::new("id", input, &test_all)],
        },
        Campaign {
            name: "ood",
            fit: EvalSplit::new("fit", input, &fit_ood),
            evals: vec![
                EvalSplit::new("id", input, &id_ood),
                EvalSplit::new("ood", input, &ood_rows),
            ],
        },
    ];

    println!(
        "r14=declared-budget P4 params={} train_rows={n_train} test_rows={n_test} fit_ood_rows={} id_ood_rows={} ood_rows={} held_out_class={held_out} arms={}",
        shapes.flat_size(),
        fit_ood.len(),
        id_ood.len(),
        ood_rows.len(),
        ARM_NAMES.len()
    );

    let mut rmse = Table::new();
    let mut cov = Table::new();
    let mut inreg = Table::new();
    let mut rank = Table::new();
    let mut disagree = Table::new();
    let mut paired = Table::new();
    let mut fidelity = Table::new();

    for campaign in &campaigns {
        run_campaign(
            campaign,
            &protocol,
            &mut Tables {
                rmse: &mut rmse,
                cov: &mut cov,
                inreg: &mut inreg,
                rank: &mut rank,
                disagree: &mut disagree,
                paired: &mut paired,
                fidelity: &mut fidelity,
            },
        );
    }

    for ((campaign, arm, split), values) in &rmse {
        let (rmse_mean, rmse_se) = mean_se(values);
        let key = (campaign.clone(), arm.clone(), split.clone());
        let (cov_mean, _) = mean_se(cov.get(&key).expect("coverage"));
        let (in_mean, _) = mean_se(inreg.get(&key).expect("in-region"));
        let (rank_mean, _) = mean_se(rank.get(&key).expect("rank"));
        let (dis_mean, _) = mean_se(disagree.get(&key).expect("disagreement"));
        println!(
            "arm={arm} campaign={campaign} split={split} rmse_mean={rmse_mean:.6} rmse_se={rmse_se:.6} coverage90_mean={cov_mean:.4} in_region_mean={in_mean:.3} eff_rank_mean={rank_mean:.4} disagreement_mean={dis_mean:.6e}"
        );
    }
    for ((campaign, contrast, split), values) in &paired {
        let (mean, se) = mean_se(values);
        println!(
            "paired {contrast} campaign={campaign} split={split} delta_mean={mean:+.6} se_across_seeds={se:.6}"
        );
    }
    for ((campaign, arm, split), values) in &fidelity {
        let (mean, se) = mean_se(values);
        println!(
            "fidelity {arm} campaign={campaign} split={split} teacher_rmse_mean={mean:.6} se_across_seeds={se:.6}"
        );
    }
    println!("runtime_ok");
}
