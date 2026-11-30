//! R14 serving cost: distilled student versus the `M`-member ensemble.
//!
//! Measures, on CPU, for the P4 vector models (57 378 parameters) and the P5
//! softmax policies (12–15 parameters):
//!
//! * model storage bytes (computed and allocator-measured),
//! * per-query latency mean/p50/p90/p99 and throughput,
//! * bytes allocated per query,
//! * forward-only versus the flat-slice `predict` entry point (which clones
//!   the parameter vector on each call).
//!
//! Latency is machine-dependent and is therefore **not** part of the
//! byte-exact replay gate; the log is a recorded measurement.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r14_serving_bench
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use candle_core::{Device, Tensor};
use pcnl::distill::{ensemble_probs, fit_softmax_student};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, warm_entry};
use pcnl::mdp::{BehaviourPolicy, Corpus, MdpEnv};
use pcnl::rl_track::RlLoss;
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    HitRunConfig, VectorRegression, VectorShapes, forward, forward_batch, init_flat_prior, predict,
    predict_batch, run_hit_and_run,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;

struct Counting;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOCATED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
            TOTAL_ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        ALLOCATED.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let diff = new_size - layout.size();
                let now = ALLOCATED.fetch_add(diff, Ordering::Relaxed) + diff;
                PEAK.fetch_max(now, Ordering::Relaxed);
                TOTAL_ALLOCATED.fetch_add(diff, Ordering::Relaxed);
            } else {
                ALLOCATED.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

struct Stats {
    mean_ns: f64,
    p50_ns: f64,
    p90_ns: f64,
    p99_ns: f64,
    qps: f64,
    bytes_per_query: f64,
}

fn bench<F: FnMut() -> Vec<f64>>(mut f: F, n: usize) -> Stats {
    for _ in 0..(n / 10).max(64) {
        black_box(f());
    }
    let alloc0 = TOTAL_ALLOCATED.load(Ordering::Relaxed);
    let t0 = Instant::now();
    let mut lat = Vec::with_capacity(n);
    for _ in 0..n {
        let s = Instant::now();
        black_box(f());
        lat.push(s.elapsed().as_nanos() as f64);
    }
    let total = t0.elapsed().as_secs_f64();
    let alloc_bytes = TOTAL_ALLOCATED.load(Ordering::Relaxed) - alloc0;
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pick = |q: f64| lat[((lat.len() - 1) as f64 * q).floor() as usize];
    Stats {
        mean_ns: lat.iter().sum::<f64>() / lat.len() as f64,
        p50_ns: pick(0.50),
        p90_ns: pick(0.90),
        p99_ns: pick(0.99),
        qps: n as f64 / total,
        bytes_per_query: alloc_bytes as f64 / n as f64,
    }
}

fn report(case: &str, arm: &str, n: usize, s: &Stats) -> String {
    let line = format!(
        "serving case={case} arm={arm} n={n} mean_us={:.3} p50_us={:.3} p90_us={:.3} p99_us={:.3} qps={:.1} alloc_bytes_per_query={:.1}",
        s.mean_ns / 1e3,
        s.p50_ns / 1e3,
        s.p90_ns / 1e3,
        s.p99_ns / 1e3,
        s.qps,
        s.bytes_per_query
    );
    println!("{line}");
    line
}

fn mean_rows(rows: &[Vec<f32>]) -> Vec<f64> {
    let dim = rows[0].len();
    let mut out = vec![0.0; dim];
    for r in rows {
        for (o, v) in out.iter_mut().zip(r) {
            *o += f64::from(*v);
        }
    }
    for o in &mut out {
        *o /= rows.len() as f64;
    }
    out
}

fn serving_log(case: &str, members: usize, model_bytes: usize, student_bytes: usize, heap: i64) {
    println!(
        "serving case={case} members={members} bytes_per_member={model_bytes} ensemble_bytes={} student_bytes={student_bytes} memory_ratio={:.4} heap_delta_bytes={heap}",
        model_bytes * members,
        (model_bytes * members) as f64 / student_bytes as f64
    );
}

fn main() {
    let device = Device::Cpu;
    let shapes = VectorShapes::new(768, 2).expect("shapes");
    let dim = shapes.flat_size();
    let table = EmbeddingTable::load(std::path::Path::new(
        "docs/fixtures/ultrabert_20ng4_embeddings.safetensors",
    ))
    .expect("20ng fixture");
    let teacher = pcnl::vector_model::SyntheticTeacher::new(768, 2, 20261127);
    let n_train = 120.min(table.x(Split::Train).len() / 768);
    let n_test = 60.min(table.x(Split::Test).len() / 768);
    let x = table.x(Split::Train)[..n_train * 768].to_vec();
    let x_test = table.x(Split::Test)[..n_test * 768].to_vec();
    let y: Vec<f32> = (0..n_train)
        .flat_map(|row| teacher.targets(&x[row * 768..(row + 1) * 768], 0.05, 900 + row as u64))
        .collect();
    let y_test: Vec<f32> = (0..n_test)
        .flat_map(|row| {
            teacher.targets(&x_test[row * 768..(row + 1) * 768], 0.05, 1900 + row as u64)
        })
        .collect();
    let data = VectorRegression::new(shapes.clone(), x.clone(), y, 0.05, 1.0).expect("p4 data");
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
    let sat_strict = Satisficing::new(&data, strict, "p4", "mean").expect("p4 strict");
    let prior_sigma = 0.05;
    let prior_c: Vec<f64> = shapes
        .prior_scales()
        .iter()
        .map(|s| prior_sigma * prior_sigma * s * s)
        .collect();
    let warm = WarmEntryConfig {
        max_steps: 400,
        lr: 0.05,
        tau: config.tau,
        knee: KneeRule::default(),
    };
    let mut knee = Vec::new();
    for k in 0..3u64 {
        let start = init_flat_prior(&shapes, prior_sigma, 101 + k)
            .to_vec1::<f32>()
            .expect("flat");
        knee.push(warm_entry(&data, &start, warm).expect("warm").theta);
    }
    let hitrun_cfg = HitRunConfig {
        moves: 160,
        burn: 40,
        thin: 4,
        draws: 30,
        width: 1.0,
        max_expand: 32,
        max_shrink: 64,
    };
    let mut hitrun = Vec::new();
    for (k, start) in knee.iter().enumerate() {
        let chain = run_hit_and_run(
            &sat_strict,
            &prior_c,
            hitrun_cfg.clone(),
            start.clone(),
            900 + k as u64,
        )
        .expect("hitrun");
        hitrun.push(
            chain
                .draws
                .iter()
                .rev()
                .find(|d| sat_strict.loss(d).map(|l| l <= strict.tau).unwrap_or(false))
                .cloned()
                .unwrap_or(chain.theta),
        );
    }

    // Distilled student: same vector architecture, fitted to the teacher mean.
    let teacher_train: Vec<Vec<f32>> = (0..120)
        .map(|row| {
            let e = Tensor::from_vec(
                x[row * shapes.input..(row + 1) * shapes.input].to_vec(),
                shapes.input,
                &device,
            )
            .expect("embedding");
            mean_rows(
                &hitrun
                    .iter()
                    .map(|w| {
                        let t = Tensor::from_vec(w.clone(), dim, &device).expect("theta");
                        forward(&t, &shapes, &e)
                            .expect("forward")
                            .to_vec1::<f32>()
                            .expect("out")
                    })
                    .collect::<Vec<_>>(),
            )
            .into_iter()
            .map(|v| v as f32)
            .collect()
        })
        .collect();
    let student_y: Vec<f32> = teacher_train.iter().flatten().copied().collect();
    let student_data =
        VectorRegression::new(shapes.clone(), x.clone(), student_y.clone(), 0.05, 1.0)
            .expect("student data");
    let start = init_flat_prior(&shapes, 0.05, 777)
        .to_vec1::<f32>()
        .expect("flat");
    let student = warm_entry(
        &student_data,
        &start,
        WarmEntryConfig {
            max_steps: 2_000,
            lr: 0.05,
            tau: 0.01,
            knee: KneeRule::default(),
        },
    )
    .expect("student fit")
    .theta;
    // Genuinely compressed student: width 8, 2 layers, feed-forward 16.
    let compressed_shapes =
        VectorShapes::with_width(768, 2, 8, 16, 2, 4).expect("compressed shapes");
    let compressed_data =
        VectorRegression::new(compressed_shapes, x.clone(), student_y.clone(), 0.05, 1.0)
            .expect("compressed student data");
    let compressed_start = init_flat_prior(&compressed_shapes, 0.05, 777)
        .to_vec1::<f32>()
        .expect("flat");
    let compressed = warm_entry(
        &compressed_data,
        &compressed_start,
        WarmEntryConfig {
            max_steps: 2_000,
            lr: 0.05,
            tau: 0.01,
            knee: KneeRule::default(),
        },
    )
    .expect("compressed fit")
    .theta;
    let model_bytes = dim * std::mem::size_of::<f32>();
    let student_bytes = student.len() * std::mem::size_of::<f32>();
    let before = ALLOCATED.load(Ordering::Relaxed) as i64;
    let members_held = hitrun.clone();
    let after = ALLOCATED.load(Ordering::Relaxed) as i64;
    serving_log(
        "p4",
        members_held.len(),
        model_bytes,
        student_bytes,
        after - before,
    );

    // Prebuilt tensors: forward-only cost.
    let heat: Vec<Tensor> = members_held
        .iter()
        .map(|w| Tensor::from_vec(w.clone(), dim, &device).expect("theta"))
        .collect();
    let student_heat = Tensor::from_vec(student.clone(), dim, &device).expect("theta");
    let emb_batch: Vec<Tensor> = (0..8)
        .map(|i| {
            Tensor::from_vec(
                x[i * shapes.input..(i + 1) * shapes.input].to_vec(),
                shapes.input,
                &device,
            )
            .expect("embedding")
        })
        .collect();
    let mut e_idx = 0usize;
    let mut member_idx = 0usize;
    let n4 = 3000usize;

    let s = bench(
        || {
            let out = forward(
                &heat[member_idx % heat.len()],
                &shapes,
                &emb_batch[e_idx % emb_batch.len()],
            )
            .expect("forward")
            .to_vec1::<f32>()
            .expect("out");
            e_idx += 1;
            member_idx += 1;
            out.into_iter().map(f64::from).collect()
        },
        n4 * 3,
    );
    report("p4", "member-forward", n4 * 3, &s);

    e_idx = 0;
    let s = bench(
        || {
            let mut acc = vec![0.0f64; shapes.output];
            for t in &heat {
                let o = forward(t, &shapes, &emb_batch[e_idx % emb_batch.len()])
                    .expect("forward")
                    .to_vec1::<f32>()
                    .expect("out");
                for (a, v) in acc.iter_mut().zip(&o) {
                    *a += f64::from(*v) / heat.len() as f64;
                }
            }
            e_idx += 1;
            acc
        },
        n4,
    );
    report("p4", "ensemble-forward-m3", n4, &s);

    e_idx = 0;
    let s = bench(
        || {
            let o = forward(&student_heat, &shapes, &emb_batch[e_idx % emb_batch.len()])
                .expect("forward")
                .to_vec1::<f32>()
                .expect("out");
            e_idx += 1;
            o.into_iter().map(f64::from).collect()
        },
        n4,
    );
    report("p4", "student-forward", n4, &s);

    // Flat-slice API: includes the per-call parameter clone.
    e_idx = 0;
    let inputs: Vec<Vec<f32>> = (0..8)
        .map(|i| x[i * shapes.input..(i + 1) * shapes.input].to_vec())
        .collect();
    let s = bench(
        || {
            let e = &inputs[e_idx % inputs.len()];
            let mut acc = vec![0.0f64; shapes.output];
            for w in &members_held {
                let o = predict(w, &shapes, e).expect("predict");
                for (a, v) in acc.iter_mut().zip(&o) {
                    *a += f64::from(*v) / members_held.len() as f64;
                }
            }
            e_idx += 1;
            acc
        },
        n4,
    );
    report("p4", "ensemble-predict-m3", n4, &s);

    e_idx = 0;
    let s = bench(
        || {
            predict(&student, &shapes, &inputs[e_idx % inputs.len()])
                .expect("predict")
                .into_iter()
                .map(f64::from)
                .collect()
        },
        n4,
    );
    report("p4", "student-predict", n4, &s);

    // ---- Compressed student: accuracy, latency, memory ------------------
    let rmse_rows = |preds: &[Vec<f64>]| -> f64 {
        let flat: Vec<f64> = preds.iter().flatten().copied().collect();
        let target: Vec<f64> = y_test.iter().map(|v| f64::from(*v)).collect();
        flat.iter()
            .zip(&target)
            .map(|(p, y)| (p - y).powi(2))
            .sum::<f64>()
            / (flat.len() as f64).sqrt()
    };
    let pred_rows = |theta: &[f32], s: &VectorShapes| -> Vec<Vec<f64>> {
        (0..60)
            .map(|row| {
                predict(theta, s, &x_test[row * 768..(row + 1) * 768])
                    .expect("predict")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            })
            .collect()
    };
    let full_rmse = rmse_rows(&pred_rows(&student, &shapes));
    let comp_rmse = rmse_rows(&pred_rows(&compressed, &compressed_shapes));
    let ens_rmse = rmse_rows(
        &(0..60)
            .map(|row| {
                let ps: Vec<Vec<f32>> = members_held
                    .iter()
                    .map(|w| {
                        predict(w, &shapes, &x_test[row * 768..(row + 1) * 768]).expect("predict")
                    })
                    .collect();
                let mut mean = vec![0.0f64; shapes.output];
                for p in &ps {
                    for (a, v) in mean.iter_mut().zip(p) {
                        *a += f64::from(*v) / ps.len() as f64;
                    }
                }
                mean
            })
            .collect::<Vec<_>>(),
    );
    let compressed_heat =
        Tensor::from_vec(compressed.clone(), compressed.len(), &device).expect("theta");
    let mut ci = 0usize;
    let s = bench(
        || {
            let o = forward(
                &compressed_heat,
                &compressed_shapes,
                &emb_batch[ci % emb_batch.len()],
            )
            .expect("forward")
            .to_vec1::<f32>()
            .expect("out");
            ci += 1;
            o.into_iter().map(f64::from).collect()
        },
        n4,
    );
    report("p4", "compressed-student-forward", n4, &s);
    let compressed_bytes = compressed.len() * std::mem::size_of::<f32>();
    println!(
        "serving_compressed params={} bytes={compressed_bytes} ratio_vs_full_student={:.4} ratio_vs_ensemble={:.4} mean_us={:.3} p99_us={:.3} qps={:.1} alloc_bytes_per_query={:.1} test_rmse={comp_rmse:.6} full_student_rmse={full_rmse:.6} ensemble_rmse={ens_rmse:.6}",
        compressed.len(),
        compressed_bytes as f64 / student_bytes as f64,
        compressed_bytes as f64 / (model_bytes * members_held.len()) as f64,
        s.mean_ns / 1e3,
        s.p99_ns / 1e3,
        s.qps,
        s.bytes_per_query
    );
    let compressed_stats = s;

    // ---- P5: softmax policies -------------------------------------------
    let env = MdpEnv {
        horizon: 8,
        ..MdpEnv::default()
    };
    let behavior = BehaviourPolicy {
        feedback: 0.5,
        epsilon: 0.2,
        seed: 17,
    };
    let (train, _dev, _test) = Corpus::splits(&env, behavior, (6, 4, 4), 5000);
    let loss = RlLoss::from_corpus(&train, 0.05, 20.0).expect("rl loss");
    let p5_strict = SatisficingConfig {
        tau: 1.2,
        kappa: 2_000_000.0,
        alpha: 0.0,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let sat5 = Satisficing::new(&loss, p5_strict, "p5", "mean").expect("p5 sat");
    let prior5 = vec![1.0f64; loss.flat_size()];
    let warm5 = WarmEntryConfig {
        max_steps: 400,
        lr: 0.05,
        tau: p5_strict.tau,
        knee: KneeRule::default(),
    };
    let mut p5_members = Vec::new();
    for k in 0..3u64 {
        let mut start_rng = StdRng::seed_from_u64(51 + k);
        let start: Vec<f32> = (0..loss.flat_size())
            .map(|_| {
                let z: f64 = start_rng.sample(StandardNormal);
                z as f32
            })
            .collect();
        let knee5 = warm_entry(&loss, &start, warm5).expect("p5 warm").theta;
        let chain = run_hit_and_run(&sat5, &prior5, hitrun_cfg.clone(), knee5, 6100 + k)
            .expect("p5 hitrun");
        p5_members.push(chain.theta);
    }
    let states: Vec<Vec<f64>> = (0..8)
        .map(|i| vec![-1.0 + 0.3 * i as f64, 0.5 - 0.1 * i as f64, 1.0])
        .collect();
    let teacher_probs: Vec<(Vec<f64>, Vec<f64>)> = states
        .iter()
        .map(|x| {
            let ps: Vec<Vec<f64>> = p5_members
                .iter()
                .map(|w| loss.probs(w, x).expect("teacher"))
                .collect();
            (x.clone(), ensemble_probs(&ps).expect("ensemble"))
        })
        .collect();
    let student5 =
        fit_softmax_student(3, loss.classes(), &teacher_probs, 600, 0.1).expect("p5 student");
    let student5 = student5.student;
    let p5_model_bytes = loss.flat_size() * std::mem::size_of::<f32>();
    let p5_student_bytes =
        (student5.weights.len() + student5.bias.len()) * std::mem::size_of::<f64>();
    let before = ALLOCATED.load(Ordering::Relaxed) as i64;
    let p5_held = p5_members.clone();
    let after = ALLOCATED.load(Ordering::Relaxed) as i64;
    serving_log(
        "p5",
        p5_held.len(),
        p5_model_bytes,
        p5_student_bytes,
        after - before,
    );

    let mut si = 0usize;
    let n5 = 200_000usize;
    let s = bench(
        || {
            let ps: Vec<Vec<f64>> = p5_held
                .iter()
                .map(|w| loss.probs(w, &states[si % states.len()]).expect("probs"))
                .collect();
            si += 1;
            ensemble_probs(&ps).expect("ensemble")
        },
        n5,
    );
    report("p5", "ensemble-probs-m3", n5, &s);

    si = 0;
    let s = bench(
        || {
            let p = student5.probs(&states[si % states.len()]).expect("probs");
            si += 1;
            p
        },
        n5,
    );
    report("p5", "student-probs", n5, &s);

    // ---- Batched serving throughput --------------------------------------
    // `forward_batch` amortises the parameter rebuild across rows.  The P5
    // softmax policy has no matrix batch kernel, so its batched number is the
    // per-row loop and is reported as such.
    for &batch in &[1usize, 8, 32, 64] {
        let states = &states;
        let loss = &loss;
        let rows = 2_048usize;
        let calls = rows / batch;
        let batch_x: Vec<f32> = (0..batch)
            .flat_map(|row| x[row * 768..(row + 1) * 768].to_vec())
            .collect();
        let batch_emb = Tensor::from_vec(batch_x, (batch, 768), &device).expect("batch emb");

        let ens = {
            let heat = &heat;
            let emb = &batch_emb;
            move || -> Vec<f64> {
                let mut acc: Option<Tensor> = None;
                for t in heat {
                    let o = forward_batch(t, &shapes, emb).expect("forward batch");
                    acc = Some(match acc {
                        Some(a) => (&a + &o).expect("add"),
                        None => o,
                    });
                }
                acc.expect("members")
                    .affine(1.0 / heat.len() as f64, 0.0)
                    .expect("mean")
                    .flatten_all()
                    .expect("flat")
                    .to_vec1::<f32>()
                    .expect("vals")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
        };
        let s = bench(ens, calls);
        println!(
            "serving_batch case=p4 arm=ensemble batch={batch} rows={rows} batch_us={:.3} per_row_us={:.3} rows_per_s={:.1}",
            s.mean_ns / 1e3,
            s.mean_ns / 1e3 / batch as f64,
            batch as f64 * 1e9 / s.mean_ns
        );

        let full = {
            let t = &student_heat;
            let emb = &batch_emb;
            move || -> Vec<f64> {
                forward_batch(t, &shapes, emb)
                    .expect("forward batch")
                    .flatten_all()
                    .expect("flat")
                    .to_vec1::<f32>()
                    .expect("vals")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
        };
        let s = bench(full, calls);
        println!(
            "serving_batch case=p4 arm=full-student batch={batch} rows={rows} batch_us={:.3} per_row_us={:.3} rows_per_s={:.1}",
            s.mean_ns / 1e3,
            s.mean_ns / 1e3 / batch as f64,
            batch as f64 * 1e9 / s.mean_ns
        );

        let comp = {
            let t = &compressed_heat;
            let emb = &batch_emb;
            let cs = compressed_shapes;
            move || -> Vec<f64> {
                forward_batch(t, &cs, emb)
                    .expect("forward batch")
                    .flatten_all()
                    .expect("flat")
                    .to_vec1::<f32>()
                    .expect("vals")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
        };
        let s = bench(comp, calls);
        println!(
            "serving_batch case=p4 arm=compressed-student batch={batch} rows={rows} batch_us={:.3} per_row_us={:.3} rows_per_s={:.1}",
            s.mean_ns / 1e3,
            s.mean_ns / 1e3 / batch as f64,
            batch as f64 * 1e9 / s.mean_ns
        );

        // P5: no batch kernel; measure the same dispatch as a per-row loop.
        let p5 = {
            let held = &p5_held;
            let base = 31usize;
            move || -> Vec<f64> {
                let mut out = Vec::with_capacity(batch);
                for row in 0..batch {
                    let state = &states[(base + row) % states.len()];
                    let ps: Vec<Vec<f64>> = held
                        .iter()
                        .map(|w| loss.probs(w, state).expect("probs"))
                        .collect();
                    out.extend(ensemble_probs(&ps).expect("ensemble"));
                }
                out
            }
        };
        let s = bench(p5, calls);
        println!(
            "serving_batch case=p5 arm=ensemble batch={batch} rows={rows} batch_us={:.3} per_row_us={:.3} rows_per_s={:.1} note=per-row-loop",
            s.mean_ns / 1e3,
            s.mean_ns / 1e3 / batch as f64,
            batch as f64 * 1e9 / s.mean_ns
        );
        let p5_stud = {
            let stu = student5.clone();
            let base = 47usize;
            move || -> Vec<f64> {
                let mut out = Vec::with_capacity(batch);
                for row in 0..batch {
                    let state = &states[(base + row) % states.len()];
                    out.extend(stu.probs(state).expect("probs"));
                }
                out
            }
        };
        let s = bench(p5_stud, calls);
        println!(
            "serving_batch case=p5 arm=student batch={batch} rows={rows} batch_us={:.3} per_row_us={:.3} rows_per_s={:.1} note=per-row-loop",
            s.mean_ns / 1e3,
            s.mean_ns / 1e3 / batch as f64,
            batch as f64 * 1e9 / s.mean_ns
        );

        // Unused flat-API check: the batch path must agree with per-row predict.
        let flat = predict_batch(
            &student,
            &shapes,
            &{
                let mut v = Vec::new();
                for row in 0..batch {
                    v.extend_from_slice(&x[row * 768..(row + 1) * 768]);
                }
                v
            },
            batch,
        )
        .expect("predict batch");
        let single = predict(&student, &shapes, &x[..768]).expect("predict");
        assert!((f64::from(flat[0]) - f64::from(single[0])).abs() < 1e-5);
    }

    // ---- Multi-threaded serving ------------------------------------------
    // No CUDA device on this host, so the scale-out path measured here is
    // rayon over independent rows.  Each worker runs the same `forward_batch`
    // as the single-threaded bench; the thread=1 row is the pool baseline.
    {
        let thread_counts = [1usize, 2, 4, 8, 12];
        let trows = 4_096usize;
        let tbatch = 64usize;
        let mut big = Vec::with_capacity(trows * 768);
        for r in 0..trows {
            let row = r % 120;
            big.extend_from_slice(&x[row * 768..(row + 1) * 768]);
        }
        let batches_emb: Vec<Tensor> = big
            .chunks(tbatch * 768)
            .map(|c| Tensor::from_vec(c.to_vec(), (tbatch, 768), &device).expect("emb"))
            .collect();
        let big_states: Vec<&Vec<f64>> = (0..trows).map(|r| &states[r % states.len()]).collect();

        for &threads in &thread_counts {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let per_row = |elapsed: f64| elapsed * 1e6 / trows as f64;
            let rps = |elapsed: f64| trows as f64 / elapsed;

            let ens_out = pool.install(|| {
                batches_emb
                    .par_iter()
                    .map(|emb| {
                        let mut acc: Option<Tensor> = None;
                        for t in &heat {
                            let o = forward_batch(t, &shapes, emb).expect("forward");
                            acc = Some(match acc {
                                Some(a) => (&a + &o).expect("add"),
                                None => o,
                            });
                        }
                        acc.expect("members")
                            .affine(1.0 / heat.len() as f64, 0.0)
                            .expect("mean")
                            .flatten_all()
                            .expect("flat")
                            .to_vec1::<f32>()
                            .expect("vals")
                            .iter()
                            .map(|v| f64::from(*v))
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            });
            let el = {
                let start = Instant::now();
                let again = pool.install(|| {
                    batches_emb
                        .par_iter()
                        .map(|emb| {
                            let mut acc: Option<Tensor> = None;
                            for t in &heat {
                                let o = forward_batch(t, &shapes, emb).expect("forward");
                                acc = Some(match acc {
                                    Some(a) => (&a + &o).expect("add"),
                                    None => o,
                                });
                            }
                            acc.expect("members")
                                .affine(1.0 / heat.len() as f64, 0.0)
                                .expect("mean")
                                .flatten_all()
                                .expect("flat")
                                .to_vec1::<f32>()
                                .expect("vals")
                                .iter()
                                .map(|v| f64::from(*v))
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                });
                black_box(again);
                start.elapsed().as_secs_f64()
            };
            black_box(ens_out);
            println!(
                "serving_threads case=p4 arm=ensemble threads={threads} batch={tbatch} rows={trows} per_row_us={:.3} rows_per_s={:.1}",
                per_row(el),
                rps(el)
            );

            for (arm, theta, arm_shapes) in [
                ("full-student", &student_heat, &shapes),
                ("compressed-student", &compressed_heat, &compressed_shapes),
            ] {
                let _ = pool
                    .install(|| forward_batch(theta, arm_shapes, &batches_emb[0]).expect("warm"));
                let start = Instant::now();
                let out = pool.install(|| {
                    batches_emb
                        .par_iter()
                        .map(|emb| {
                            forward_batch(theta, arm_shapes, emb)
                                .expect("forward")
                                .flatten_all()
                                .expect("flat")
                                .to_vec1::<f32>()
                                .expect("vals")
                                .iter()
                                .map(|v| f64::from(*v))
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                });
                black_box(out);
                let el = start.elapsed().as_secs_f64();
                println!(
                    "serving_threads case=p4 arm={arm} threads={threads} batch={tbatch} rows={trows} per_row_us={:.3} rows_per_s={:.1}",
                    per_row(el),
                    rps(el)
                );
            }

            let p5_start = Instant::now();
            let p5_out = pool.install(|| {
                big_states
                    .par_iter()
                    .map(|state| {
                        let ps: Vec<Vec<f64>> = p5_held
                            .iter()
                            .map(|w| loss.probs(w, state).expect("probs"))
                            .collect();
                        ensemble_probs(&ps).expect("ensemble").iter().sum::<f64>()
                    })
                    .sum::<f64>()
            });
            black_box(p5_out);
            let el = p5_start.elapsed().as_secs_f64();
            println!(
                "serving_threads case=p5 arm=ensemble threads={threads} batch=1 rows={trows} per_row_us={:.4} rows_per_s={:.1} note=per-row-loop",
                per_row(el),
                rps(el)
            );

            let p5_start = Instant::now();
            let p5_out = pool.install(|| {
                big_states
                    .par_iter()
                    .map(|state| student5.probs(state).expect("probs").iter().sum::<f64>())
                    .sum::<f64>()
            });
            black_box(p5_out);
            let el = p5_start.elapsed().as_secs_f64();
            println!(
                "serving_threads case=p5 arm=student threads={threads} batch=1 rows={trows} per_row_us={:.4} rows_per_s={:.1} note=per-row-loop",
                per_row(el),
                rps(el)
            );
        }
    }

    // ---- Arm-by-arm serving table ---------------------------------------
    // Every P4 arm uses the same width-16 vector architecture, so its cost is
    // fixed by the member count; the distilled and label-control students also
    // keep that architecture.  P5 arms share the 15-f32 flat policy; the two
    // softmax students store 20 f64 values instead.
    let m1 = 1_000usize;
    let p4_single = bench(
        || {
            let o = forward(&heat[0], &shapes, &emb_batch[e_idx % emb_batch.len()])
                .expect("forward")
                .to_vec1::<f32>()
                .expect("out");
            e_idx += 1;
            o.into_iter().map(f64::from).collect()
        },
        m1,
    );
    e_idx = 0;
    let p4_multi = bench(
        || {
            let mut acc = vec![0.0f64; shapes.output];
            for t in &heat {
                let o = forward(t, &shapes, &emb_batch[e_idx % emb_batch.len()])
                    .expect("forward")
                    .to_vec1::<f32>()
                    .expect("out");
                for (a, v) in acc.iter_mut().zip(&o) {
                    *a += f64::from(*v) / heat.len() as f64;
                }
            }
            e_idx += 1;
            acc
        },
        m1,
    );
    let p5_m1 = bench(
        || {
            loss.probs(&p5_held[0], &states[si % states.len()])
                .expect("probs")
        },
        n5,
    );
    si += 1;
    let p5_m3 = bench(
        || {
            let ps: Vec<Vec<f64>> = p5_held
                .iter()
                .map(|w| loss.probs(w, &states[si % states.len()]).expect("probs"))
                .collect();
            si += 1;
            ensemble_probs(&ps).expect("ensemble")
        },
        n5,
    );
    si = 0;
    let p5_student = bench(
        || student5.probs(&states[si % states.len()]).expect("probs"),
        n5,
    );

    let arm_row = |case: &str, arm: &str, members: usize, bytes: usize, st: &Stats| {
        println!(
            "serving_arm case={case} arm={arm} members={members} model_bytes={} mean_us={:.3} p99_us={:.3} qps={:.1} alloc_bytes_per_query={:.1}",
            bytes * members,
            st.mean_ns / 1e3,
            st.p99_ns / 1e3,
            st.qps,
            st.bytes_per_query
        );
    };
    arm_row(
        "p4",
        "compressed-student",
        1,
        compressed_bytes,
        &compressed_stats,
    );
    for arm in [
        "radical-single",
        "sgd-swa",
        "sharp-gibbs",
        "distilled-student",
        "label-control",
    ] {
        arm_row("p4", arm, 1, model_bytes, &p4_single);
    }
    for arm in [
        "radical-deep",
        "knee-stopped",
        "satisficing-pcnl",
        "satisficing-hitrun",
        "prior-only",
    ] {
        arm_row("p4", arm, 3, model_bytes, &p4_multi);
    }
    for arm in ["radical-single", "sgd-swa", "sharp-gibbs"] {
        arm_row("p5", arm, 1, p5_model_bytes, &p5_m1);
    }
    for arm in [
        "radical-deep",
        "knee-stopped",
        "satisficing-pcnl",
        "satisficing-hitrun",
        "satisficing-hitrun-return",
        "prior-only",
    ] {
        arm_row("p5", arm, 3, p5_model_bytes, &p5_m3);
    }
    for arm in ["distilled-student", "label-control"] {
        arm_row("p5", arm, 1, p5_student_bytes, &p5_student);
    }
}
