//! R14/P4(a) — continual-stream arm: does the declared-budget satisficing
//! ensemble retain earlier evidence when the stream arrives in rounds?
//!
//! Rounds are built from the fixture's own class labels, not from row order
//! (the fixture interleaves classes): round `r` fits every training row of
//! classes `0..=r`, in fixture order, and the held-out data is the matching
//! per-class test slice `T_r` (30 rows).  This is an explicit
//! **class-incremental** stream, declared before any run; the R13
//! `vector_stream` example instead cuts contiguous row ranges and records that
//! it has no document-id split, so its rounds are not a shift.
//!
//! Four arms share the declared 57 378-parameter `VectorShapes::new(768, 2)`
//! architecture, the fixed `N(0, prior_c)` prior, the loss and the optimizer
//! settings.  They differ **only** in what state is carried between rounds:
//!
//! * `ensemble-carried` — the R14 tier: round 1 starts every member at a prior
//!   draw; each later round warm-enters (ceiling/knee/cap rule) from the
//!   previous round's retained member, then runs exact hit-and-run inside
//!   `Φ_{τ,κ,α}` on the current prefix and retains the last in-region draw.
//! * `ensemble-joint` — the matched-cost reference: the same protocol re-run
//!   each round from the *fixed* prior draws (a fresh joint fit on the whole
//!   prefix, which is what `r14_supervised_declared` scores at each split).
//! * `point-prefix` — Adam on the prefix warm-started from the previous point
//!   (optimizer continuation, no stopper).
//! * `batch-only` — Adam warm-started from the previous point but fit on the
//!   **current block only** (the forgetting control).
//!
//! Retention is `RMSE_r(T_j)` for `j < r`, i.e. error on an earlier class's
//! test slice *after* the later rounds were committed, and forgetting is
//! `RMSE_r(T_j) − RMSE_j(T_j)`.  Every arm keeps the evidence prefix and the
//! `M`-member state; synthetic teacher targets are scoring-only and never
//! enter an evidence log.
//!
//! Budgets are declared here and are deliberately smaller per round than the
//! one-shot campaign (warm entry ≤ 200 steps, 60 hit-and-run moves, 10 retained
//! draws), because the stream pays that cost four times per seed:
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r14_continual_stream
//! ```

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, warm_entry};
use pcnl::ensemble_diag::in_region_fraction;
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, SyntheticTeacher, VectorRegression, VectorShapes, adam_fit,
    init_flat_prior, predict as predict_flat, run_hit_and_run,
};

const ROUNDS: usize = 4;
const CLASSES: usize = 4;
const MEMBERS: usize = 3;
const SEED_FAMILIES: [u64; 3] = [101, 202, 303];
const ARM_NAMES: [&str; 4] = [
    "ensemble-carried",
    "ensemble-joint",
    "point-prefix",
    "batch-only",
];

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

fn tensor(v: &[f32]) -> Tensor {
    Tensor::from_vec(v.to_vec(), v.len(), &Device::Cpu).expect("cpu tensor")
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

/// Frozen encoder features + teacher targets for one evaluation slice.
struct Slice {
    index: usize,
    x: Vec<f32>,
    y: Vec<f64>,
    rows: usize,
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

/// Equal-weight ensemble-mean RMSE on one slice.
fn ensemble_rmse(shapes: &VectorShapes, members: &[Vec<f32>], slice: &Slice) -> f64 {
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
    let sse: f64 = mean
        .iter()
        .zip(&slice.y)
        .map(|(p, y)| (p - y) * (p - y))
        .sum();
    (sse / slice.y.len() as f64).sqrt()
}

fn point_rmse(shapes: &VectorShapes, w: &[f32], slice: &Slice) -> f64 {
    let p = member_prediction(shapes, w, slice);
    let sse: f64 = p.iter().zip(&slice.y).map(|(p, y)| (p - y) * (p - y)).sum();
    (sse / slice.y.len() as f64).sqrt()
}

#[derive(Default)]
struct Table {
    // (arm, round, slice) -> per-seed values
    rmse: BTreeMap<(String, usize, usize), Vec<f64>>,
    in_region: BTreeMap<(String, usize), Vec<f64>>,
    paired: BTreeMap<(String, String), Vec<f64>>,
}

fn main() {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let teacher = SyntheticTeacher::new(input, q, 20261127);
    let noise = 0.05;
    let lambda = 1.0;

    // Rows grouped by class label, in fixture order, with the same teacher
    // seeds as `r14_supervised_declared` (so the targets are comparable).
    let mut train_by_class: Vec<Vec<(Vec<f32>, Vec<f64>)>> = vec![Vec::new(); CLASSES];
    for i in 0..table.x(Split::Train).len() / input {
        let embedding = table.x(Split::Train)[i * input..(i + 1) * input].to_vec();
        let targets: Vec<f64> = teacher
            .targets(&embedding, noise, 9000 + i as u64)
            .into_iter()
            .map(f64::from)
            .collect();
        let label = table.y(Split::Train)[i] as usize;
        assert!(label < CLASSES, "fixture label {label} exceeds {CLASSES} classes");
        train_by_class[label].push((embedding, targets));
    }
    let mut test_slices: Vec<Slice> = Vec::new();
    for j in 0..CLASSES {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..table.x(Split::Test).len() / input {
            if table.y(Split::Test)[i] as usize != j {
                continue;
            }
            let embedding = table.x(Split::Test)[i * input..(i + 1) * input].to_vec();
            let targets = teacher.targets(&embedding, noise, 19_000 + i as u64);
            x.extend_from_slice(&embedding);
            y.extend(targets.iter().map(|v| f64::from(*v)));
        }
        assert!(!y.is_empty(), "test slice for class {j} is empty");
        test_slices.push(Slice {
            index: j,
            x,
            y: y.clone(),
            rows: y.len() / q,
        });
    }
    let per_class: Vec<usize> = train_by_class.iter().map(Vec::len).collect();
    let prefix_rows = |round: usize| per_class[..=round].iter().sum::<usize>();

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
    let prior_sigma = 0.05;
    let prior_c: Vec<f64> = {
        // Same scale rule as the sampler: `σ² · prior_scale²`.
        shapes
            .prior_scales()
            .iter()
            .map(|s| prior_sigma * prior_sigma * s * s)
            .collect()
    };
    let warm_cfg = WarmEntryConfig {
        max_steps: 200,
        lr: 0.02,
        tau: config.tau,
        knee: KneeRule::default(),
    };
    let hitrun_cfg = HitRunConfig {
        moves: 60,
        burn: 15,
        thin: 3,
        draws: 10,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };
    let adam_steps = 400usize;

    println!(
        "r14=continual params={} rounds={ROUNDS} classes={CLASSES} train_block_rows={:?} test_slice_rows={:?} members={MEMBERS} seeds={} noise={noise} tau={} kappa={} kappa_strict={} alpha={} delta={} hinge={} warm_steps_cap={} hitrun_moves={} hitrun_draws={} adam_steps={adam_steps}",
        shapes.flat_size(),
        per_class,
        test_slices.iter().map(|s| s.rows).collect::<Vec<_>>(),
        SEED_FAMILIES.len(),
        config.tau,
        config.kappa,
        strict.kappa,
        config.alpha,
        config.delta,
        config.hinge.label(),
        warm_cfg.max_steps,
        hitrun_cfg.moves,
        hitrun_cfg.draws
    );

    let mut agg = Table::default();
    let mut warm_stops: BTreeMap<(String, &'static str), Vec<f64>> = BTreeMap::new();
    let mut wall = Vec::new();

    for (family_index, &family) in SEED_FAMILIES.iter().enumerate() {
        let started = std::time::Instant::now();
        let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();
        let prior_starts: Vec<Vec<f32>> = seeds
            .iter()
            .map(|&seed| flat(&init_flat_prior(&shapes, prior_sigma, seed)))
            .collect();

        // Carried state across rounds: ensemble members and the point weights.
        let mut carried: Vec<Vec<f32>> = prior_starts.clone();
        let mut joint: Vec<Vec<f32>> = prior_starts.clone();
        let mut point: Vec<f32> = prior_starts[0].clone();
        let mut batch_point: Vec<f32> = prior_starts[0].clone();

        for round in 0..ROUNDS {
            let mut px = Vec::with_capacity(prefix_rows(round) * input);
            let mut py = Vec::with_capacity(prefix_rows(round) * q);
            for class in &train_by_class[..=round] {
                for (e, t) in class {
                    px.extend_from_slice(e);
                    py.extend(t.iter().map(|v| *v as f32));
                }
            }
            let block = &train_by_class[round];
            let mut bx = Vec::with_capacity(block.len() * input);
            let mut by = Vec::with_capacity(block.len() * q);
            for (e, t) in block {
                bx.extend_from_slice(e);
                by.extend(t.iter().map(|v| *v as f32));
            }

            let train =
                VectorRegression::new(shapes, px, py, noise, lambda).expect("prefix target");
            let block_train =
                VectorRegression::new(shapes, bx, by, noise, lambda).expect("block target");
            let per_row = PerRow {
                inner: &train,
                n: train.rows() as f64,
            };
            let sat = Satisficing::new(per_row, config, "vector-regression", "mean")
                .expect("config");
            let strict_sat =
                Satisficing::new(per_row, strict, "vector-regression", "mean").expect("config");
            println!("target_identity={} round={round}", sat.identity(&prior_c));

            // --- ensemble-carried: warm entry + hit-and-run from carried state.
            let mut next_carried = Vec::with_capacity(MEMBERS);
            let mut carried_in = 0usize;
            let mut carried_accepted = (0usize, 0usize);
            for (i, start) in carried.iter().enumerate() {
                let warm = warm_entry(&per_row, start, warm_cfg).expect("warm entry");
                warm_stops
                    .entry(("ensemble-carried".into(), warm.stop.label()))
                    .or_default()
                    .push(1.0);
                let chain = run_hit_and_run(
                    &strict_sat,
                    &prior_c,
                    hitrun_cfg.clone(),
                    warm.theta.clone(),
                    seeds[i] + 1000 * (round as u64 + 1),
                )
                .expect("hit-and-run");
                carried_accepted.0 += chain.accepted;
                carried_accepted.1 += chain.proposals;
                let retained = chain
                    .draws
                    .iter()
                    .rev()
                    .find(|d| loss_at(&train, d) <= strict.tau)
                    .cloned()
                    .unwrap_or(chain.theta);
                if loss_at(&train, &retained) <= strict.tau {
                    carried_in += 1;
                }
                next_carried.push(retained);
            }
            carried = next_carried;

            // --- ensemble-joint: identical protocol from the fixed prior draws.
            let mut next_joint = Vec::with_capacity(MEMBERS);
            let mut joint_in = 0usize;
            let mut joint_accepted = (0usize, 0usize);
            for (i, start) in joint.iter().enumerate() {
                let warm = warm_entry(&per_row, start, warm_cfg).expect("warm entry");
                warm_stops
                    .entry(("ensemble-joint".into(), warm.stop.label()))
                    .or_default()
                    .push(1.0);
                let chain = run_hit_and_run(
                    &strict_sat,
                    &prior_c,
                    hitrun_cfg.clone(),
                    warm.theta.clone(),
                    seeds[i] + 1000 * (round as u64 + 1) + 7,
                )
                .expect("hit-and-run");
                joint_accepted.0 += chain.accepted;
                joint_accepted.1 += chain.proposals;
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

            // --- point-prefix: Adam on the whole prefix, warm-started.
            let (t, _) = adam_fit(&train, tensor(&point), adam_steps, 2e-3);
            point = flat(&t);

            // --- batch-only: Adam on the current block only, warm-started.
            let (t, _) = adam_fit(&block_train, tensor(&batch_point), adam_steps, 2e-3);
            batch_point = flat(&t);

            let arms: [(&str, Vec<Vec<f32>>); 4] = [
                ("ensemble-carried", carried.clone()),
                ("ensemble-joint", joint.clone()),
                ("point-prefix", vec![point.clone()]),
                ("batch-only", vec![batch_point.clone()]),
            ];
            let mut per_arm_rmse: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            for (name, members) in &arms {
                let losses: Vec<f64> = members.iter().map(|w| loss_at(&train, w)).collect();
                agg.in_region
                    .entry(((*name).into(), round))
                    .or_default()
                    .push(in_region_fraction(&losses, strict.tau).expect("in-region"));
                let mut row = Vec::new();
                for slice in &test_slices[..=round] {
                    let rmse = if members.len() == 1 {
                        point_rmse(&shapes, &members[0], slice)
                    } else {
                        ensemble_rmse(&shapes, members, slice)
                    };
                    agg.rmse
                        .entry(((*name).into(), round, slice.index))
                        .or_default()
                        .push(rmse);
                    row.push(rmse);
                }
                per_arm_rmse.insert(*name, row);
            }
            for (name, row) in &per_arm_rmse {
                let current = row[round];
                let retained: Vec<f64> = row[..round].to_vec();
                let retention_mean = if retained.is_empty() {
                    f64::NAN
                } else {
                    retained.iter().sum::<f64>() / retained.len() as f64
                };
                println!(
                    "seed={family} round={round} arm={name} current_rmse={current:.6} retention_rmse_mean={retention_mean:.6} in_region={:.3} slices={}",
                    agg.in_region
                        .get(&((*name).into(), round))
                        .and_then(|v| v.last())
                        .copied()
                        .unwrap_or(f64::NAN),
                    row.len()
                );
            }

            // Paired per-slice deltas (carried vs joint, carried vs point,
            // batch-only vs carried) are recorded as their own rows so the
            // seed aggregation below can pair them.
            let pairs = [
                ("ensemble-carried", "ensemble-joint"),
                ("ensemble-carried", "point-prefix"),
                ("batch-only", "ensemble-carried"),
            ];
            for (a, b) in pairs {
                for slice in &test_slices[..=round] {
                    let idx = slice.index;
                    let ra = per_arm_rmse[a][idx];
                    let rb = per_arm_rmse[b][idx];
                    agg.paired
                        .entry((
                            format!("{a}_vs_{b}"),
                            format!("round{round}_slice{idx}"),
                        ))
                        .or_default()
                        .push(ra - rb);
                }
            }

            println!(
                "movement round={round} seed={family} carried_accept={}/{} carried_in_region={}/{} joint_accept={}/{} joint_in_region={}/{}",
                carried_accepted.0,
                carried_accepted.1,
                carried_in,
                MEMBERS,
                joint_accepted.0,
                joint_accepted.1,
                joint_in,
                MEMBERS
            );
        }
        wall.push(started.elapsed().as_secs_f64());
        println!(
            "seed_wall_clock stream family={family_index} seconds={:.2}",
            started.elapsed().as_secs_f64()
        );
    }

    // Aggregates: per (arm, round, slice) RMSE, per (arm, round) in-region.
    let mut keys: Vec<(String, usize, usize)> = agg.rmse.keys().cloned().collect();
    keys.sort();
    for (arm, round, slice) in keys {
        let values = &agg.rmse[&(arm.clone(), round, slice)];
        let (mean, se) = mean_se(values);
        let kind = if slice == round { "current" } else { "retained" };
        println!(
            "arm={arm} round={round} test_slice={slice} kind={kind} rmse_mean={mean:.6} rmse_se={se:.6} seeds={}",
            values.len()
        );
    }
    for (arm, round) in agg.in_region.clone().into_keys() {
        let values = &agg.in_region[&(arm.clone(), round)];
        let (mean, _) = mean_se(values);
        println!("aggregate arm={arm} round={round} in_region_mean={mean:.3}");
    }
    // Forgetting: `RMSE_{last}(T_j) − RMSE_j(T_j)` per seed, then aggregated
    // across seeds (and, in the second block, across the retained slices).
    for arm in ARM_NAMES {
        let mut per_slice: Vec<f64> = Vec::new();
        for j in 0..ROUNDS - 1 {
            let own = &agg.rmse[&(arm.to_string(), j, j)];
            let later = &agg.rmse[&(arm.to_string(), ROUNDS - 1, j)];
            let deltas: Vec<f64> = later.iter().zip(own).map(|(l, o)| l - o).collect();
            let (mean, se) = mean_se(&deltas);
            per_slice.extend(deltas);
            println!("forgetting arm={arm} slice={j} delta_mean={mean:+.6} se={se:.6}");
        }
        let (mean, se) = mean_se(&per_slice);
        println!("forgetting arm={arm} slice=mean delta_mean={mean:+.6} se={se:.6}");
    }
    let mut paired_keys: Vec<(String, String)> = agg.paired.keys().cloned().collect();
    paired_keys.sort();
    for (contrast, at) in paired_keys {
        let values = &agg.paired[&(contrast.clone(), at.clone())];
        let (mean, se) = mean_se(values);
        println!(
            "paired {contrast} at={at} delta_mean={mean:+.6} se_across_seeds={se:.6}"
        );
    }
    let mut stop_keys: Vec<(String, &'static str)> = warm_stops.keys().cloned().collect();
    stop_keys.sort();
    for key in stop_keys {
        let n = warm_stops[&key].len() as f64;
        println!("warm_entry arm={} stop={} count={n:.0}", key.0, key.1);
    }
    let (wall_mean, _) = mean_se(&wall);
    println!("seed_wall_clock_mean seconds={wall_mean:.2}");
    println!("runtime_ok");
}
