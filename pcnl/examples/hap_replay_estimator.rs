//! Gates G6 and G7 of `pcnl/RESEARCH_PLAN.md` — the two arms the campaign left
//! open.
//!
//! **G6 (estimator).** The perturbation arm of [`pcnl::bayes::es_gradient`] is
//! compared with the analytic log-likelihood gradient `e_y − softmax(z)` at the
//! declared σ = 0.05 and G = 64, over three seed families and 128 random inputs
//! of four classes. Two numbers per σ: the per-input cosine and the relative
//! error of the estimate after its one free scalar is projected out
//! (`‖a·ê − g‖/‖g‖`, `a = ⟨ê,g⟩/⟨ê,ê⟩`). The gate's second clause — "its
//! trained q matches direct backprop within the predeclared tolerance" — is run
//! as a training comparison on a fixed 64-row four-class set: Adam on the
//! analytic gradient versus Adam on the estimator, 300 steps, TV tolerance
//! `0.02` declared here before the run.
//!
//! **G7 (replay).** The three declared modes of [`pcnl::bayes::ReplayMode`]:
//! (i) readout-only replay must be bit-identical — the frozen hidden states are
//! compared bit for bit after the readout moves; (ii) readout + interface
//! adapter replay is stale, and the drift is measured over a 20-step adapter
//! stream with refresh every `k ∈ {1,10,∞}` steps; (iii) full-member replay is
//! refused, not run.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example hap_replay_estimator
//! ```

#![allow(clippy::type_complexity)]

use pcnl::bayes::{
    EsConfig, ReplayMode, StagedHead, es_gradient, loglik_logit_grad, record, replay, softmax,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use serde_json::json;

const SEEDS: [u64; 3] = [101, 202, 303];
const N_INPUTS: usize = 128;
const CLASSES: usize = 4;
const SIGMA_DECLARED: f64 = 0.05;
const GROUP_DECLARED: usize = 64;
const SIGMA_SWEEP: [f64; 3] = [0.2, 0.1, 0.05];
const GROUP_GRID: [usize; 3] = [8, 16, 64];
const TRAIN_TV_TOL: f64 = 0.02;

fn normal(rng: &mut StdRng) -> f64 {
    <StandardNormal as Distribution<f64>>::sample(&StandardNormal, rng)
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

/// The loss gradient, `q − e_y`, i.e. the direction `es_gradient` estimates.
fn loss_grad(logits: &[f64], target: usize) -> Vec<f64> {
    loglik_logit_grad(logits, target)
        .iter()
        .map(|v| -v)
        .collect()
}

/// `‖a·ê − g‖ / ‖g‖` with the least-squares scalar `a` — the estimate's scale
/// is not claimed, so only its direction and shape are compared.
fn projected_relerr(est: &[f64], analytic: &[f64]) -> f64 {
    let dot: f64 = est.iter().zip(analytic).map(|(x, y)| x * y).sum();
    let nn: f64 = est.iter().map(|v| v * v).sum();
    let denom: f64 = analytic.iter().map(|v| v * v).sum::<f64>().sqrt();
    if nn == 0.0 || denom == 0.0 {
        return f64::INFINITY;
    }
    let a = dot / nn;
    let resid: f64 = est
        .iter()
        .zip(analytic)
        .map(|(e, g)| (a * e - g).powi(2))
        .sum::<f64>()
        .sqrt();
    resid / denom
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn family_se(values: &[f64]) -> f64 {
    let m = mean(values);
    let var = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    (var / values.len() as f64).sqrt()
}

fn adam_update(
    theta: &mut [f64],
    grad: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    step: usize,
) {
    const B1: f64 = 0.9;
    const B2: f64 = 0.999;
    const EPS: f64 = 1e-8;
    let bc1 = 1.0 - B1.powi(step as i32);
    let bc2 = 1.0 - B2.powi(step as i32);
    for i in 0..theta.len() {
        m[i] = B1 * m[i] + (1.0 - B1) * grad[i];
        v[i] = B2 * v[i] + (1.0 - B2) * grad[i] * grad[i];
        theta[i] += lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + EPS);
    }
}

/// The training clause of G6: same data, same optimiser, one arm on the
/// analytic gradient and one on the estimator.
fn g6_trained_q(path: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(7);
    let labels: Vec<usize> = (0..64)
        .map(|_| {
            let u: f64 = rand::Rng::random_range(&mut rng, 0.0..1.0);
            (u * CLASSES as f64) as usize
        })
        .collect();
    let data: Vec<Vec<f64>> = labels
        .iter()
        .map(|&y| {
            let mut one = vec![0.0; CLASSES];
            one[y] = 1.0;
            one
        })
        .collect();

    let mut analytic = vec![0.0; CLASSES];
    let mut est = vec![0.0; CLASSES];
    for arm in 0..2 {
        let theta = if arm == 0 { &mut analytic } else { &mut est };
        let mut m = vec![0.0; CLASSES];
        let mut v = vec![0.0; CLASSES];
        for step in 1..=300 {
            let mut grad = vec![0.0; CLASSES];
            if arm == 0 {
                for (row, &y) in data.iter().zip(&labels) {
                    let g = loglik_logit_grad(theta, y);
                    for (acc, gi) in grad.iter_mut().zip(&g) {
                        *acc += gi * row[y];
                    }
                }
                for gi in grad.iter_mut() {
                    *gi /= data.len() as f64;
                }
            } else {
                for (i, &y) in labels.iter().enumerate() {
                    let cfg = EsConfig {
                        sigma: SIGMA_DECLARED,
                        group: GROUP_DECLARED,
                        seed: 10_007 + step as u64 * 1_000 + i as u64,
                    };
                    let e = es_gradient(theta, y, &cfg).scaled();
                    for (acc, ei) in grad.iter_mut().zip(&e) {
                        *acc += ei;
                    }
                }
                for gi in grad.iter_mut() {
                    *gi /= data.len() as f64;
                }
                // `es_gradient` returns the loss gradient; the arm ascends the
                // log-likelihood like the analytic one.
                for gi in grad.iter_mut() {
                    *gi = -*gi;
                }
            }
            adam_update(theta, &grad, &mut m, &mut v, 0.05, step);
        }
    }
    let qa = softmax(&analytic);
    let qe = softmax(&est);
    let tv = 0.5 * qa.iter().zip(&qe).map(|(a, b)| (a - b).abs()).sum::<f64>();
    println!(
        "G6 trained-q: analytic q = {:?}",
        qa.iter()
            .map(|v| (v * 1e4).round() / 1e4)
            .collect::<Vec<_>>()
    );
    println!(
        "G6 trained-q: estimator q = {:?}",
        qe.iter()
            .map(|v| (v * 1e4).round() / 1e4)
            .collect::<Vec<_>>()
    );
    println!("G6 trained-q: TV = {tv:.4} (tol {TRAIN_TV_TOL})");
    crate::log(
        path,
        json!({"gate": "G6", "arm": "trained_q", "tv": tv, "tol": TRAIN_TV_TOL}),
    )?;
    Ok(tv)
}

fn g6_gradient(
    path: &str,
) -> Result<(f64, [f64; 3], Vec<(f64, usize, f64, f64)>), Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(11);
    let inputs: Vec<(Vec<f64>, usize)> = (0..N_INPUTS)
        .map(|_| {
            let z: Vec<f64> = (0..CLASSES).map(|_| normal(&mut rng)).collect();
            let u: f64 = rand::Rng::random_range(&mut rng, 0.0..1.0);
            (z, (u * CLASSES as f64) as usize)
        })
        .collect();

    // The estimator is the loss gradient; the analytic comparator is too.
    let mut grid: Vec<(f64, usize, f64, f64)> = Vec::new();
    let mut declared = 0.0;
    let mut declared_se = 0.0;
    let mut errs = [0.0_f64; 3];
    for &sigma in &SIGMA_SWEEP {
        let mut err_fams: Vec<f64> = Vec::new();
        for &group in &GROUP_GRID {
            let mut fam_cos = Vec::new();
            let mut fam_err = Vec::new();
            for &seed in &SEEDS {
                let mut cos = Vec::new();
                let mut err = Vec::new();
                for (i, (z, y)) in inputs.iter().enumerate() {
                    let cfg = EsConfig {
                        sigma,
                        group,
                        seed: seed * 1_000 + i as u64,
                    };
                    let e = es_gradient(z, *y, &cfg).scaled();
                    let g = loss_grad(z, *y);
                    cos.push(cosine(&e, &g));
                    err.push(projected_relerr(&e, &g));
                }
                fam_cos.push(mean(&cos));
                fam_err.push(mean(&err));
            }
            let c = mean(&fam_cos);
            let e = mean(&fam_err);
            println!(
                "G6 σ={sigma:.2} G={group}: cosine {c:.4} ± {:.4} (family se), relerr {e:.4} ± {:.4}",
                family_se(&fam_cos),
                family_se(&fam_err)
            );
            log(
                path,
                json!({"gate": "G6", "arm": "gradient", "sigma": sigma, "group": group,
                       "cosine": c, "cosine_se": family_se(&fam_cos),
                       "relerr": e, "relerr_se": family_se(&fam_err),
                       "n_inputs": N_INPUTS, "seeds": SEEDS}),
            )?;
            if sigma == SIGMA_DECLARED && group == GROUP_DECLARED {
                declared = c;
                declared_se = family_se(&fam_cos);
            }
            if group == GROUP_DECLARED {
                err_fams.push(e);
                grid.push((sigma, group, c, e));
            }
        }
        errs[SIGMA_SWEEP.iter().position(|&s| s == sigma).unwrap()] = err_fams[0];
    }
    println!(
        "G6 declared σ={SIGMA_DECLARED} G={GROUP_DECLARED}: cosine {declared:.4} ± {declared_se:.4}; relerr by σ = {errs:?}"
    );
    log(
        path,
        json!({"gate": "G6", "arm": "declared", "sigma": SIGMA_DECLARED, "group": GROUP_DECLARED,
               "cosine": declared, "cosine_se": declared_se, "relerr_by_sigma": errs}),
    )?;
    Ok((declared, errs, grid))
}

const BUDGET_GROUPS: [usize; 4] = [64, 256, 1024, 4096];

/// Stage 5 (§5.3 G6b) of `pcnl/RESEARCH_PLAN.md`, declared there before this
/// run: the declared $\sigma=0.05$ arm swept over the group budget, returning
/// the smallest $G^\ast$ whose cosine reaches `0.99`. The G6 verdict is not
/// changed; this is its budget reading.
#[allow(clippy::type_complexity)]
fn g6_budget(
    path: &str,
) -> Result<(Option<usize>, Vec<(usize, f64, f64, f64)>), Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(11);
    let inputs: Vec<(Vec<f64>, usize)> = (0..N_INPUTS)
        .map(|_| {
            let z: Vec<f64> = (0..CLASSES).map(|_| normal(&mut rng)).collect();
            let u: f64 = rand::Rng::random_range(&mut rng, 0.0..1.0);
            (z, (u * CLASSES as f64) as usize)
        })
        .collect();

    let mut table = Vec::new();
    let mut smallest: Option<usize> = None;
    println!("\n# G6b: group budget at σ={SIGMA_DECLARED}");
    for &group in &BUDGET_GROUPS {
        let started = std::time::Instant::now();
        let mut fam_cos = Vec::new();
        let mut fam_err = Vec::new();
        for &seed in &SEEDS {
            let mut cos = Vec::new();
            let mut err = Vec::new();
            for (i, (z, y)) in inputs.iter().enumerate() {
                let cfg = EsConfig {
                    sigma: SIGMA_DECLARED,
                    group,
                    seed: seed * 1_000 + i as u64,
                };
                let e = es_gradient(z, *y, &cfg).scaled();
                let g = loss_grad(z, *y);
                cos.push(cosine(&e, &g));
                err.push(projected_relerr(&e, &g));
            }
            fam_cos.push(mean(&cos));
            fam_err.push(mean(&err));
        }
        let c = mean(&fam_cos);
        let e = mean(&fam_err);
        let secs = started.elapsed().as_secs_f64();
        if c >= 0.99 && smallest.is_none() {
            smallest = Some(group);
        }
        println!(
            "G6b G={group}: cosine {c:.4} ± {:.4} (family se), relerr {e:.4} ± {:.4}, {secs:.2} s",
            family_se(&fam_cos),
            family_se(&fam_err)
        );
        log(
            path,
            json!({"gate": "G6b", "arm": "budget", "sigma": SIGMA_DECLARED, "group": group,
                   "cosine": c, "cosine_se": family_se(&fam_cos),
                   "relerr": e, "relerr_se": family_se(&fam_err), "seconds": secs}),
        )?;
        table.push((group, c, e, secs));
    }
    Ok((smallest, table))
}

fn toy_head() -> StagedHead {
    let mut rng = StdRng::seed_from_u64(23);
    let mut v = |n: usize| (0..n).map(|_| 0.3 * normal(&mut rng)).collect::<Vec<f64>>();
    StagedHead {
        d_in: 16,
        d: 8,
        r: 4,
        classes: CLASSES,
        base: v(8 * 16),
        a: v(4 * 16),
        b: v(8 * 4),
        readout: v(CLASSES * 8),
    }
}

fn toy_inputs() -> Vec<Vec<f64>> {
    let mut rng = StdRng::seed_from_u64(29);
    (0..32)
        .map(|_| (0..16).map(|_| normal(&mut rng)).collect())
        .collect()
}

/// Run the two measured replay modes and return (i) the readout-only report and
/// (ii) the drift table for `k ∈ {1, 10, ∞}`.
fn g7(path: &str) -> Result<(bool, [f64; 3], [f64; 3]), Box<dyn std::error::Error>> {
    let inputs = toy_inputs();

    // (i) readout-only: hidden states frozen, only the readout moves.
    let mut head = toy_head();
    let rec = record(&head, &inputs, false);
    for (i, w) in head.readout.iter_mut().enumerate() {
        *w += 0.02 * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let rep = replay(ReplayMode::ReadoutOnly, &rec, &head);
    let mode_i_pass = rep.supported
        && rep.hidden_bit_identical
        && rep.max_hidden_drift == 0.0
        && rep.max_logit_drift == 0.0;
    println!(
        "G7 (i) readout-only: bit-identical {}, hidden drift {}, logit drift {}, mean KL {}",
        rep.hidden_bit_identical, rep.max_hidden_drift, rep.max_logit_drift, rep.mean_kl
    );
    crate::log(
        path,
        json!({"gate": "G7", "arm": "readout_only",
               "supported": rep.supported, "bit_identical": rep.hidden_bit_identical,
               "hidden_drift": rep.max_hidden_drift, "logit_drift": rep.max_logit_drift,
               "mean_kl": rep.mean_kl}),
    )?;

    // (ii) readout + interface: 20 update steps, refresh every k.
    let ks = [1usize, 10, usize::MAX];
    let mut max_kl = [0.0_f64; 3];
    let mut max_z = [0.0_f64; 3];
    for (ki, &k) in ks.iter().enumerate() {
        let mut head = toy_head();
        let mut rec = record(&head, &inputs, true);
        for step in 1..=20 {
            let j = step % head.b.len();
            head.b[j] += 0.02;
            let r = step % head.readout.len();
            head.readout[r] += 0.01;
            let rep = replay(ReplayMode::ReadoutAndInterface, &rec, &head);
            max_kl[ki] = max_kl[ki].max(rep.mean_kl);
            max_z[ki] = max_z[ki].max(rep.max_logit_drift);
            if k != usize::MAX && step % k == 0 {
                rec = record(&head, &inputs, true);
            }
        }
        println!(
            "G7 (ii) refresh k={}: max mean KL {:.6}, max logit drift {:.6}",
            if k == usize::MAX {
                "∞".to_string()
            } else {
                k.to_string()
            },
            max_kl[ki],
            max_z[ki]
        );
        crate::log(
            path,
            json!({"gate": "G7", "arm": "stale_adapter", "refresh_k": if k == usize::MAX { -1 } else { k as i64 },
                   "max_mean_kl": max_kl[ki], "max_logit_drift": max_z[ki], "steps": 20}),
        )?;
    }

    // (iii) full-member replay is refused, not run.
    let rep = replay(
        ReplayMode::FullMember,
        &record(&head, &[inputs[0].clone()], true),
        &head,
    );
    println!("G7 (iii) full member: supported = {}", rep.supported);
    log(
        path,
        json!({"gate": "G7", "arm": "full_member", "supported": rep.supported, "run": false}),
    )?;

    Ok((mode_i_pass, max_kl, max_z))
}

fn log(path: &str, value: serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{value}")?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    let path = "logs/pcnl_hap_gates/g6_g7.ndjson";

    println!("── G6: estimator gradient agreement ──");
    let (cosine, errs, grid) = g6_gradient(path)?;
    let tv = g6_trained_q(path)?;
    let err_falling = errs[0] > errs[1] && errs[1] > errs[2];
    let g6_pass = cosine >= 0.99 && err_falling && tv <= TRAIN_TV_TOL;
    for (sigma, group, c, e) in &grid {
        println!("G6 grid: σ={sigma:.2} G={group} cosine {c:.4} relerr {e:.4}");
    }
    println!(
        "G6 verdict: cosine≥0.99 {}, relerr falling {}, trained TV≤{TRAIN_TV_TOL} {} → {}",
        cosine >= 0.99,
        err_falling,
        tv <= TRAIN_TV_TOL,
        if g6_pass { "PASS" } else { "FAIL" }
    );

    println!("\n── G7: replay exactness by mode ──");
    let (mode_i, kl, z) = g7(path)?;
    let g7_pass = mode_i && kl[2] > 0.0 && kl[0] < kl[2];
    println!(
        "G7 verdict: readout-only exact {}, stale drift measured {} → {}",
        mode_i,
        kl[2] > 0.0,
        if g7_pass { "PASS" } else { "FAIL" }
    );
    println!(
        "G7 table: k=1 KL {:.6}; k=10 KL {:.6}; k=∞ KL {:.6}",
        kl[0], kl[1], kl[2]
    );
    println!(
        "G7 table: k=1 logit {:.6}; k=10 logit {:.6}; k=∞ logit {:.6}",
        z[0], z[1], z[2]
    );

    println!("\n── G6b: the estimator's group budget (Stage 5) ──");
    let (smallest, budget) = g6_budget(path)?;
    let err_falling = budget.windows(2).all(|w| w[1].2 <= w[0].2 + 1e-12);
    let g6b_pass = smallest.is_some() && err_falling;
    println!(
        "G6b verdict: smallest G*={smallest:?}, relerr non-increasing {} → {}",
        err_falling,
        if g6b_pass { "PASS" } else { "FAIL" }
    );
    log(
        path,
        json!({"gate": "summary_stage5", "G6b": if g6b_pass {"PASS"} else {"FAIL"},
               "G6b_smallest_group": smallest, "G6b_relerr_falling": err_falling,
               "G6b_grid": budget}),
    )?;

    log(
        path,
        json!({"gate": "summary", "G6": if g6_pass {"PASS"} else {"FAIL"},
               "G7": if g7_pass {"PASS"} else {"FAIL"},
               "G6_cosine": cosine, "G6_relerr_by_sigma": errs, "G6_trained_tv": tv,
               "G7_max_kl": kl, "G7_max_logit_drift": z}),
    )?;
    Ok(())
}
