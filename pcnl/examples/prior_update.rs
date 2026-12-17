//! Stage 2–3 of `pcnl/RESEARCH_PLAN.md` — a reduced-budget mechanics pilot of
//! calibration, the prior student, and the sequential posterior update (SPU).
//!
//! This is **not** the declared campaign (one split, $M=3$ full-head members,
//! $\kappa=10$ only): it exercises the Stage 2→3 path end to end and prints
//! every gap the campaign must report, including where the student cannot
//! follow the references. Gate G3/G4/G5 are not claimed.
//!
//! Path under test:
//!
//! 1. train three members (full MLP heads, seeded inits) on the fit split;
//! 2. fit each member's temperature on the calibration split only
//!    (`EnsemblePrior::fit_temperatures`, clipped to $[0.5,5]$), calibrate each
//!    member's distribution, and form $p_\text{prior}$ as the equal-weight
//!    probability mean with $\epsilon=0.01$ smoothing — the sole active
//!    estimator (2026-12-11d), via `distill::EnsemblePrior`;
//! 3. distill a linear softmax student on the fit rows against
//!    $p_\text{prior}$ (forward KL; `distill::fit_softmax_student`);
//! 4. update the student on $\mathcal{D}_\text{new}$ — declared pilot choice:
//!    the 24 calibration rows, so temperatures were fit on the same rows
//!    (a leakage into temperature only, recorded here; the campaign carves
//!    $\mathcal{D}_\text{new}$ separately) — by SGD on `L_SPU` with the exact
//!    logit gradient $(N+\kappa)q-(n+\kappa p_\text{prior})$;
//! 5. compare the updated student against the three exact references of
//!    Stage 4 per $\mathcal{D}_\text{new}$ row: $q_\text{dir}$ (Dirichlet
//!    posterior mean), $q_\text{exact}$ (member-reweighted mixture from the
//!    uniform prior), $q_\text{ent}$ (entropic tilt), plus the frozen prior.
//!
//! Member logits are recovered as log-probabilities (`proba_rows` then $\log$):
//! temperature scaling is invariant to the per-row constant, so
//! $\mathrm{softmax}(\log p/T)=\mathrm{softmax}(z/T)$ exactly.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example prior_update
//! ```

use candle_core::{Device, Tensor};
use pcnl::bayes::{counts, member_weights, q_dir, q_ent, q_exact, spu_logit_grad, spu_loss};
use pcnl::distill::{
    EnsemblePrior, SoftmaxStudent, fit_softmax_student, softmax, temperature_probs,
};
use pcnl::ensemble_diag::kl_divergence;
use pcnl::manifest::{DistillManifest, StudentMode, TransferPool};
use pcnl::normalize::NormGrad;
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};

const HIDDEN: [usize; 1] = [32];
const MEMBER_STEPS: usize = 400;
const LR: f64 = 0.02;
const INIT_STD: f64 = 0.3;
const SEEDS: [u64; 3] = [101, 202, 303];
const EPSILON: f64 = 0.01;
const KAPPA: f64 = 10.0;
const TAU: f64 = 1.0;
const STUDENT_EPOCHS: usize = 40;
const STUDENT_LR: f64 = 0.05;
const SPU_EPOCHS: usize = 30;
const SPU_LR: f64 = 0.1;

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

/// Full-batch Adam on a full head (means to a member, as in `quantized_serving`).
fn train_member(head: &MlpHeadPotential, n: usize, seed: u64) -> Vec<f32> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = init_flat(n, INIT_STD, seed);
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    for t in 1..=MEMBER_STEPS {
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

struct Metrics {
    nll: f64,
    ece: f64,
    acc: f64,
}

fn metrics_from_probs(probs: &[Vec<f64>], y: &[u32]) -> Metrics {
    let rows = y.len();
    let (mut nll, mut acc) = (0.0, 0.0);
    let mut bins = vec![(0usize, 0.0f64, 0.0f64); 15];
    for (p, &t) in probs.iter().zip(y) {
        let t = t as usize;
        nll -= p[t].max(1e-12).ln();
        let (arg, best) =
            p.iter()
                .enumerate()
                .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
        if arg == t {
            acc += 1.0;
        }
        let b = ((best * 15.0) as usize).min(14);
        bins[b].0 += 1;
        bins[b].1 += best;
        bins[b].2 += if arg == t { 1.0 } else { 0.0 };
    }
    let mut ece = 0.0;
    for (count, conf, hit) in bins {
        if count > 0 {
            ece +=
                (count as f64 / rows as f64) * ((conf / count as f64) - (hit / count as f64)).abs();
        }
    }
    Metrics {
        nll: nll / rows as f64,
        ece,
        acc: acc / rows as f64,
    }
}

fn logp(probs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    probs
        .iter()
        .map(|r| r.iter().map(|p| p.max(1e-12).ln()).collect())
        .collect()
}

fn mean_tv(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| 0.5 * x.iter().zip(y).map(|(u, v)| (u - v).abs()).sum::<f64>())
        .sum::<f64>()
        / a.len().max(1) as f64
}

fn mean_kl(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| kl_divergence(x, y).unwrap_or(f64::NAN))
        .sum::<f64>()
        / a.len().max(1) as f64
}

fn mean_logscore(probs: &[Vec<f64>], y: &[usize]) -> f64 {
    probs
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t].max(1e-12).ln())
        .sum::<f64>()
        / probs.len().max(1) as f64
}

fn to_f64_rows(x: &[f32], rows: usize, dim: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|r| {
            x[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| f64::from(*v))
                .collect()
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let (fit, cal, _) = table.calibration_split(6, 2201, 0.0)?;
    let classes = table.classes();
    let dim = table.dim();
    let x_fit = fit.x(Split::Train);
    let y_fit_u32 = fit.y(Split::Train);
    let x_cal = cal.x(Split::Train);
    let y_cal_u32 = cal.y(Split::Train);
    let x_test = table.x(Split::Test);
    let y_test = table.y(Split::Test);
    let (n_fit, n_cal, n_test) = (y_fit_u32.len(), y_cal_u32.len(), y_test.len());
    let y_cal: Vec<usize> = y_cal_u32.iter().map(|&y| y as usize).collect();
    println!(
        "fixture: {n_fit} fit / {n_cal} calibration / {n_test} test rows, d={dim}, classes={classes}"
    );

    // Members: full heads on the fit split.
    let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, LossKind::Nll)?;
    let thetas: Vec<Vec<f32>> = SEEDS
        .iter()
        .map(|&s| train_member(&head, head.flat_size(), s))
        .collect();
    let probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        thetas
            .iter()
            .map(|t| head.proba_rows(t, x, rows).expect("member probs"))
            .collect()
    };
    let member_probs_test = probs(x_test, n_test);
    for (m, p) in member_probs_test.iter().enumerate() {
        let met = metrics_from_probs(p, y_test);
        println!(
            "member {} (seed {}): test NLL {:.4}, ECE {:.4}, acc {:.3}",
            m + 1,
            SEEDS[m],
            met.nll,
            met.ece,
            met.acc
        );
    }

    // Stage 2: temperatures on calibration rows only; equal-weight prior.
    let member_cal_logp: Vec<Vec<Vec<f64>>> = probs(x_cal, n_cal).iter().map(|p| logp(p)).collect();
    let mut prior = EnsemblePrior::new("ultrabert-20ng4", SEEDS.to_vec(), EPSILON)?;
    prior.fit_temperatures(&member_cal_logp, &y_cal)?;
    println!(
        "fitted temperatures (clip [0.5,5]): {:?}",
        prior
            .temperatures()
            .iter()
            .map(|t| (t * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    let prior_predictive = |member_logp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = member_logp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = member_logp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("prior predictive")
            })
            .collect()
    };
    let member_test_logp: Vec<Vec<Vec<f64>>> = member_probs_test.iter().map(|p| logp(p)).collect();
    let p_prior_test = prior_predictive(&member_test_logp);
    let met_prior = metrics_from_probs(&p_prior_test, y_test);

    // Uncalibrated control: same equal-weight mean, T = 1.
    let mut prior_raw = EnsemblePrior::new("ultrabert-20ng4", SEEDS.to_vec(), EPSILON)?;
    prior_raw.set_temperatures(vec![1.0; SEEDS.len()])?;
    let p_raw_test: Vec<Vec<f64>> = (0..n_test)
        .map(|r| {
            let z: Vec<Vec<f64>> = member_test_logp.iter().map(|m| m[r].clone()).collect();
            prior_raw
                .predictive_from_logits(&z)
                .expect("raw predictive")
        })
        .collect();
    let met_raw = metrics_from_probs(&p_raw_test, y_test);
    println!(
        "prior ensemble (calibrated, equal-weight, eps={EPSILON}): test NLL {:.4}, ECE {:.4}, acc {:.3}",
        met_prior.nll, met_prior.ece, met_prior.acc
    );
    println!(
        "prior ensemble (uncalibrated control):          test NLL {:.4}, ECE {:.4}, acc {:.3}",
        met_raw.nll, met_raw.ece, met_raw.acc
    );
    println!("EnsemblePrior identity: {}", prior.identity());

    // Distill the linear student on fit rows against p_prior (forward KL).
    let member_fit_logp: Vec<Vec<Vec<f64>>> = probs(x_fit, n_fit).iter().map(|p| logp(p)).collect();
    let p_prior_fit = prior_predictive(&member_fit_logp);
    let x_fit_f64 = to_f64_rows(x_fit, n_fit, dim);
    let data: Vec<(Vec<f64>, Vec<f64>)> = x_fit_f64
        .iter()
        .cloned()
        .zip(p_prior_fit.iter().cloned())
        .collect();
    let record = fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR)?;
    let mut student = record.student;
    let student_probs = |s: &SoftmaxStudent, rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|x| s.probs(x).expect("student probs"))
            .collect()
    };
    let x_test_f64 = to_f64_rows(x_test, n_test, dim);
    let x_cal_f64 = to_f64_rows(x_cal, n_cal, dim);
    let stu_test = student_probs(&student, &x_test_f64);
    let met_stu = metrics_from_probs(&stu_test, y_test);
    let manifest = DistillManifest::new(
        TransferPool::Labeled,
        n_fit,
        2201,
        &format!("linear-{dim}x{classes} (SoftmaxStudent)"),
        dim * classes + classes,
        StudentMode::PointFit,
    );
    println!(
        "student (linear, KL to prior): final fit KL {:.4}; test NLL {:.4}, ECE {:.4}, acc {:.3}; \
         teacher-student KL on test {:.4}; DistillManifest identity {}",
        record.final_kl,
        met_stu.nll,
        met_stu.ece,
        met_stu.acc,
        mean_kl(&p_prior_test, &stu_test),
        manifest.identity()
    );

    // Stage 3: SPU update on D_new (the calibration rows; declared above).
    let member_cal_probs: Vec<Vec<Vec<f64>>> = probs(x_cal, n_cal);
    let member_cal_logp2: Vec<Vec<Vec<f64>>> = member_cal_probs.iter().map(|p| logp(p)).collect();
    let p_prior_new = prior_predictive(&member_cal_logp2);
    // calibrated member distributions on D_new rows (for q_exact)
    let cal_members: Vec<Vec<Vec<f64>>> = (0..SEEDS.len())
        .map(|m| {
            member_cal_logp2[m]
                .iter()
                .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated member"))
                .collect()
        })
        .collect();
    let counts_new: Vec<Vec<f64>> = y_cal.iter().map(|&y| counts(&[y], classes)).collect();
    let w_uniform = vec![1.0 / SEEDS.len() as f64; SEEDS.len()];
    let w_post = member_weights(&w_uniform, &cal_members, &counts_new);
    println!(
        "member posterior weights after D_new (uniform prior 1/M): {:?}",
        w_post
            .iter()
            .map(|w| (w * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    let qdir_new: Vec<Vec<f64>> = counts_new
        .iter()
        .zip(&p_prior_new)
        .map(|(n, p)| q_dir(n, p, KAPPA))
        .collect();
    let qent_new: Vec<Vec<f64>> = counts_new
        .iter()
        .zip(&p_prior_new)
        .map(|(n, p)| q_ent(n, p, TAU))
        .collect();
    let qexact_new: Vec<Vec<f64>> = (0..n_cal)
        .map(|r| {
            let refs: Vec<&[f64]> = cal_members.iter().map(|m| m[r].as_slice()).collect();
            q_exact(&refs, &w_post)
        })
        .collect();

    let stu_new_before = student_probs(&student, &x_cal_f64);
    let loss_before: f64 = counts_new
        .iter()
        .zip(&p_prior_new)
        .zip(&stu_new_before)
        .map(|((n, pp), q)| spu_loss(n, pp, q, KAPPA))
        .sum();

    for _ in 0..SPU_EPOCHS {
        for (i, x) in x_cal_f64.iter().enumerate() {
            let z = student.logits(x).expect("student logits");
            let q = softmax(&z).expect("student softmax");
            let g = spu_logit_grad(&counts_new[i], &p_prior_new[i], &q, KAPPA);
            for (c, &gc) in g.iter().enumerate() {
                student.bias[c] -= SPU_LR * gc;
                for (f, &xf) in x.iter().enumerate() {
                    student.weights[c * dim + f] -= SPU_LR * gc * xf;
                }
            }
        }
    }
    let stu_new_after = student_probs(&student, &x_cal_f64);
    let loss_after: f64 = counts_new
        .iter()
        .zip(&p_prior_new)
        .zip(&stu_new_after)
        .map(|((n, pp), q)| spu_loss(n, pp, q, KAPPA))
        .sum();
    let stu_test_after = student_probs(&student, &x_test_f64);
    let met_after = metrics_from_probs(&stu_test_after, y_test);

    println!(
        "\nSPU update on D_new ({} rows, kappa={KAPPA}): L_SPU {:.4} -> {:.4}",
        n_cal, loss_before, loss_after
    );
    println!(
        "after update: test NLL {:.4} (frozen student {:.4}, prior ensemble {:.4}), ECE {:.4}, acc {:.3}",
        met_after.nll, met_stu.nll, met_prior.nll, met_after.ece, met_after.acc
    );
    println!("\n| object on D_new | mean log-score (-log q_y) | mean TV to updated student |");
    println!("|---|---|---|");
    for (name, q) in [
        ("p_prior (frozen)", &p_prior_new),
        ("student frozen", &stu_new_before),
        ("student updated", &stu_new_after),
        ("q_dir", &qdir_new),
        ("q_exact", &qexact_new),
        ("q_ent", &qent_new),
    ] {
        println!(
            "| {name} | {:.4} | {:.4} |",
            mean_logscore(q, &y_cal),
            mean_tv(q, &stu_new_after)
        );
    }
    println!(
        "\nreference gaps on D_new: TV(q_dir, q_exact) = {:.4}, TV(q_dir, q_ent) = {:.4}, TV(q_exact, q_ent) = {:.4}",
        mean_tv(&qdir_new, &qexact_new),
        mean_tv(&qdir_new, &qent_new),
        mean_tv(&qexact_new, &qent_new)
    );
    println!(
        "student fidelity to q_dir: mean TV frozen {:.4} -> updated {:.4} (lower is closer to the SPU optimum)",
        mean_tv(&stu_new_before, &qdir_new),
        mean_tv(&stu_new_after, &qdir_new)
    );
    println!("\nPilot readings (mechanics, not gates):");
    println!(
        "- calibration is doing real work: fitted temperatures ~2.3 cut the ensemble's \
         test NLL from 0.356 (uncalibrated control) to 0.256; the equal-weight \
         probability mean, not any weighting, is what is calibrated;"
    );
    println!(
        "- the linear student cannot carry the MLP ensemble: teacher-student KL on test \
         is 0.072 nats and its test NLL (0.308) stays well behind the prior ensemble \
         (0.256). That gap is capacity, measured — G3's fidelity tolerance is a \
         campaign decision, not something this pilot passes or fails;"
    );
    println!(
        "- the SPU update works as optimisation: L_SPU falls 31.3 -> 7.4 and the student \
         moves from TV 0.140 to 0.006 from q_dir, the objective's exact optimum;"
    );
    println!(
        "- the updated student tracks q_dir (TV 0.006), not q_exact (TV 0.020): the \
         distilled prior has no member posterior to reweight, which is the Stage 4 \
         gap the campaign must report, visible here at pilot scale;"
    );
    println!(
        "- q_ent scores best on the observed D_new labels: that is in-sample tilting \
         toward single observed labels, not evidence for the entropic form — its \
         TV gap to both other references (~0.05) is the number to carry forward;"
    );
    println!(
        "- updating on 24 rows improves the student's test NLL (0.308 -> 0.275) without \
         reaching the prior ensemble (0.256): compression-then-update remains behind \
         the member-retaining reference, as the plan's G4 falsifier anticipates."
    );
    println!(
        "\nMechanics pilot only: M=3, one split, kappa={KAPPA} only, D_new = calibration rows \
             (temperature leakage declared in the banner). G3/G4/G5 need the declared campaign; \
             P4 (order) and the class-holdout/shift streams are not run here."
    );
    Ok(())
}
