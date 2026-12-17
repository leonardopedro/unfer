//! Stage 2–3 of `pcnl/RESEARCH_PLAN.md` — the campaign *skeleton*: the
//! `prior_update` mechanics pilot run as declared in the plan's §5 shape —
//! three seed families paired across two scenarios (ID and class-3 holdout).
//!
//! This is still **not** the declared campaign and closes no gate: $M=3$
//! members per family, $\kappa=10$ only, $\mathcal{D}_\text{new}$ = the
//! calibration rows (the pilot leakage, declared in `prior_update`), three
//! families (so family-clustered standard errors are definitional, not yet
//! decisive), and the holdout calibration carved from its fit pool
//! (162 fit / 18 calibration rather than the plan's nominal 180/90/90 — the
//! campaign fixes its own split; this skeleton reports the counts it used).
//! What it adds over the pilot is the *pairing structure*: identical splits
//! across families, member seeds varying by family (`seed = family + 11k`,
//! the crate's R15 convention), and every headline contrast aggregated as
//! mean $\pm$ se **across families**, which is the unit G8 requires.
//!
//! Scenarios:
//!
//! * **ID:** fit 216 / calibration 24 (6 per class) / test 120, as in
//!   `examples/prior_update.rs`.
//! * **Kappa sweep (ID, proper $\mathcal{D}_\text{new}$):** the 240 train rows are
//!   partitioned disjointly per class — first 6 to calibration, next 6 to
//!   $\mathcal{D}_\text{new}$, remaining 48 to fit (192/24/24) — and the SPU update
//!   runs at $\kappa\in\{1,10,100\}$ on clones of one frozen student per family.
//!   This is the protocol the skeleton above approximates with calibration rows;
//!   here there is no temperature leakage into $\mathcal{D}_\text{new}$. The SGD step
//!   is scaled by $2/(1+\kappa)$ (reference $N=\kappa=1$): the logit gradient
//!   carries a factor $(N+\kappa)$, so a fixed step confounds $\kappa$ with step
//!   size — unscaled, $\kappa=100$ diverges outright in this pilot (first sweep
//!   run: updated test NLL 0.92–2.31, $L_\text{SPU}$ increasing), which is an
//!   optimiser artefact, not a property of the anchor.
//! * **P4 order (ID, proper $\mathcal{D}_\text{new}$):** A = distill the prior student
//!   then SPU-update it ($\kappa=10$); B = reweight the members by
//!   $\mathcal{D}_\text{new}$ first, then distill their mixture. Same linear student
//!   class and budget; the gap between them is the order effect Stage 4 predicts.
//! * **Class-3 holdout:** class 3 never enters any fit pool. Fit pool = the
//!   180 train rows of classes 0–2, calibration carved from it (6 per present
//!   class → 162/18); ID eval = the 90 test rows of classes 0–2; OOD eval =
//!   all 90 class-3 rows (60 train + 30 test). The OOD numbers are expected
//!   to be poor — that deficit is the measurement (cf. §R15.1/R15.8a).
//!
//! ```text
//! cargo run --offline --release -p pcnl --example prior_campaign
//! ```

use candle_core::{Device, Tensor};
use pcnl::bayes::{counts, member_weights, q_dir, q_exact, spu_logit_grad, spu_loss};
use pcnl::distill::{
    EnsemblePrior, SoftmaxStudent, fit_softmax_student, softmax, temperature_probs,
};
use pcnl::normalize::NormGrad;
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};

const HIDDEN: [usize; 1] = [32];
const MEMBER_STEPS: usize = 300;
const LR: f64 = 0.02;
const INIT_STD: f64 = 0.3;
const FAMILIES: [u64; 3] = [101, 202, 303];
const MEMBERS: u64 = 3;
const EPSILON: f64 = 0.01;
const KAPPA: f64 = 10.0;
const STUDENT_EPOCHS: usize = 40;
const STUDENT_LR: f64 = 0.05;
const SPU_EPOCHS: usize = 30;
const SPU_LR: f64 = 0.1;
const SPLIT_SEED: u64 = 2201;
const HELD_OUT: u32 = 3;

/// One evaluation set: (name, flattened embeddings, labels).
type EvalSet<'a> = (&'a str, Vec<f32>, Vec<u32>);
/// (scenario name, fit table, calibration table, evaluation sets).
type Scenario<'a> = (
    &'a str,
    &'a EmbeddingTable,
    &'a EmbeddingTable,
    &'a Vec<EvalSet<'a>>,
);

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

fn nll(probs: &[Vec<f64>], y: &[u32]) -> f64 {
    probs
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t as usize].max(1e-12).ln())
        .sum::<f64>()
        / probs.len().max(1) as f64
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

/// Mean and standard error across families (the G8 unit), $n-1$ denominator.
fn family_stats(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, f64::NAN);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

struct FamilyResult {
    temps: Vec<f64>,
    /// Eval name -> (prior NLL, student frozen NLL, student updated NLL).
    evals: Vec<(String, f64, f64, f64)>,
    tv_dir_after: f64,
    tv_exact_after: f64,
    l_before: f64,
    l_after: f64,
}

/// One family on one scenario: the `prior_update` pipeline, parameterised.
fn run_family(
    scenario: &str,
    family: u64,
    fit: &EmbeddingTable,
    cal: &EmbeddingTable,
    evals: &[EvalSet<'_>],
) -> FamilyResult {
    let classes = fit.classes();
    let dim = fit.dim();
    let seeds: Vec<u64> = (0..MEMBERS).map(|k| family + 11 * k).collect();
    let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll).expect("member head");
    let thetas: Vec<Vec<f32>> = seeds
        .iter()
        .map(|&s| train_member(&head, head.flat_size(), s))
        .collect();
    let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        thetas
            .iter()
            .map(|t| head.proba_rows(t, x, rows).expect("member probs"))
            .collect()
    };
    let x_fit = fit.x(Split::Train);
    let n_fit = fit.y(Split::Train).len();
    let x_cal = cal.x(Split::Train);
    let y_cal_u32 = cal.y(Split::Train);
    let n_cal = y_cal_u32.len();
    let y_cal: Vec<usize> = y_cal_u32.iter().map(|&y| y as usize).collect();

    let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(x_cal, n_cal).iter().map(|p| logp(p)).collect();
    let mut prior = EnsemblePrior::new(format!("{scenario}-f{family}"), seeds.clone(), EPSILON)
        .expect("prior record");
    prior
        .fit_temperatures(&cal_logp, &y_cal)
        .expect("temperature fit");

    let predictive = |member_logp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = member_logp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = member_logp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("prior predictive")
            })
            .collect()
    };

    // Distill the linear student on fit rows against the prior predictive.
    let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(x_fit, n_fit).iter().map(|p| logp(p)).collect();
    let p_prior_fit = predictive(&fit_logp);
    let x_fit_f64 = to_f64_rows(x_fit, n_fit, dim);
    let data: Vec<(Vec<f64>, Vec<f64>)> = x_fit_f64
        .iter()
        .cloned()
        .zip(p_prior_fit.iter().cloned())
        .collect();
    let record =
        fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR).expect("student fit");
    let mut student: SoftmaxStudent = record.student;

    let stu_probs = |s: &SoftmaxStudent, x: &[f32], rows: usize| -> Vec<Vec<f64>> {
        to_f64_rows(x, rows, dim)
            .iter()
            .map(|r| s.probs(r).expect("student probs"))
            .collect()
    };
    let frozen: Vec<(String, f64, f64)> = evals
        .iter()
        .map(|(name, x, y)| {
            let lp: Vec<Vec<Vec<f64>>> = member_probs(x, y.len()).iter().map(|p| logp(p)).collect();
            let prior_nll = nll(&predictive(&lp), y);
            let stu_nll = nll(&stu_probs(&student, x, y.len()), y);
            (name.to_string(), prior_nll, stu_nll)
        })
        .collect();

    // SPU update on D_new = calibration rows (declared pilot leakage).
    let p_prior_new = predictive(&cal_logp);
    let cal_members: Vec<Vec<Vec<f64>>> = (0..seeds.len())
        .map(|m| {
            cal_logp[m]
                .iter()
                .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated"))
                .collect()
        })
        .collect();
    let counts_new: Vec<Vec<f64>> = y_cal.iter().map(|&y| counts(&[y], classes)).collect();
    let w_uniform = vec![1.0 / seeds.len() as f64; seeds.len()];
    let w_post = member_weights(&w_uniform, &cal_members, &counts_new);
    let qdir_new: Vec<Vec<f64>> = counts_new
        .iter()
        .zip(&p_prior_new)
        .map(|(n, p)| q_dir(n, p, KAPPA))
        .collect();
    let qexact_new: Vec<Vec<f64>> = (0..n_cal)
        .map(|r| {
            let refs: Vec<&[f64]> = cal_members.iter().map(|m| m[r].as_slice()).collect();
            q_exact(&refs, &w_post)
        })
        .collect();
    let x_cal_f64 = to_f64_rows(x_cal, n_cal, dim);
    let stu_before = student_probs(&student, &x_cal_f64);
    let l_before: f64 = counts_new
        .iter()
        .zip(&p_prior_new)
        .zip(&stu_before)
        .map(|((n, pp), q)| spu_loss(n, pp, q, KAPPA))
        .sum();
    for _ in 0..SPU_EPOCHS {
        for (i, x) in x_cal_f64.iter().enumerate() {
            let q = softmax(&student.logits(x).expect("logits")).expect("softmax");
            let g = spu_logit_grad(&counts_new[i], &p_prior_new[i], &q, KAPPA);
            for (c, &gc) in g.iter().enumerate() {
                student.bias[c] -= SPU_LR * gc;
                for (f, &xf) in x.iter().enumerate() {
                    student.weights[c * dim + f] -= SPU_LR * gc * xf;
                }
            }
        }
    }
    let stu_after = student_probs(&student, &x_cal_f64);
    let l_after: f64 = counts_new
        .iter()
        .zip(&p_prior_new)
        .zip(&stu_after)
        .map(|((n, pp), q)| spu_loss(n, pp, q, KAPPA))
        .sum();

    let evals_out: Vec<(String, f64, f64, f64)> = frozen
        .iter()
        .zip(evals.iter())
        .map(|((name, prior_nll, stu_frozen), (_, x, y))| {
            let stu_updated = nll(&stu_probs(&student, x, y.len()), y);
            (name.clone(), *prior_nll, *stu_frozen, stu_updated)
        })
        .collect();

    FamilyResult {
        temps: prior.temperatures().to_vec(),
        evals: evals_out,
        tv_dir_after: mean_tv(&stu_after, &qdir_new),
        tv_exact_after: mean_tv(&stu_after, &qexact_new),
        l_before,
        l_after,
    }
}

struct KappaResult {
    kappa: f64,
    frozen_nll: f64,
    updated_nll: f64,
    tv_dir: f64,
    tv_exact: f64,
    l_before: f64,
    l_after: f64,
}

/// SPU at several $\kappa$ on clones of one frozen student, with
/// $\mathcal{D}_\text{new}$ carved disjointly from fit and calibration sets
/// (the campaign's proper protocol; the skeleton above reuses calibration
/// rows as $\mathcal{D}_\text{new}$ and declares that leakage).
#[allow(clippy::too_many_arguments)]
fn run_kappa_sweep(
    family: u64,
    fit: &EmbeddingTable,
    cal: &EmbeddingTable,
    dnew_x: &[f32],
    dnew_y: &[u32],
    test_x: &[f32],
    test_y: &[u32],
) -> Vec<KappaResult> {
    let classes = fit.classes();
    let dim = fit.dim();
    let seeds: Vec<u64> = (0..MEMBERS).map(|k| family + 11 * k).collect();
    let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll).expect("member head");
    let thetas: Vec<Vec<f32>> = seeds
        .iter()
        .map(|&s| train_member(&head, head.flat_size(), s))
        .collect();
    let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        thetas
            .iter()
            .map(|t| head.proba_rows(t, x, rows).expect("member probs"))
            .collect()
    };
    let x_fit = fit.x(Split::Train);
    let n_fit = fit.y(Split::Train).len();
    let x_cal = cal.x(Split::Train);
    let y_cal_u32 = cal.y(Split::Train);
    let n_cal = y_cal_u32.len();
    let y_cal: Vec<usize> = y_cal_u32.iter().map(|&y| y as usize).collect();
    let n_new = dnew_y.len();
    let y_new: Vec<usize> = dnew_y.iter().map(|&y| y as usize).collect();

    let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(x_cal, n_cal).iter().map(|p| logp(p)).collect();
    let mut prior =
        EnsemblePrior::new(format!("kappa-f{family}"), seeds.clone(), EPSILON).expect("prior");
    prior
        .fit_temperatures(&cal_logp, &y_cal)
        .expect("temperatures");
    let predictive = |member_logp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = member_logp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = member_logp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("prior predictive")
            })
            .collect()
    };

    let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(x_fit, n_fit).iter().map(|p| logp(p)).collect();
    let data: Vec<(Vec<f64>, Vec<f64>)> = to_f64_rows(x_fit, n_fit, dim)
        .iter()
        .cloned()
        .zip(predictive(&fit_logp).iter().cloned())
        .collect();
    let record =
        fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR).expect("student fit");
    let frozen_student = record.student;
    let frozen_test_nll = nll(
        &student_probs(&frozen_student, &to_f64_rows(test_x, test_y.len(), dim)),
        test_y,
    );

    // D_new references: q_exact is kappa-independent; q_dir is per-kappa.
    let new_logp: Vec<Vec<Vec<f64>>> = member_probs(dnew_x, n_new)
        .iter()
        .map(|p| logp(p))
        .collect();
    let cal_members_new: Vec<Vec<Vec<f64>>> = (0..seeds.len())
        .map(|m| {
            new_logp[m]
                .iter()
                .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated"))
                .collect()
        })
        .collect();
    let p_prior_new = predictive(&new_logp);
    let counts_new: Vec<Vec<f64>> = y_new.iter().map(|&y| counts(&[y], classes)).collect();
    let w_uniform = vec![1.0 / seeds.len() as f64; seeds.len()];
    let w_post = member_weights(&w_uniform, &cal_members_new, &counts_new);
    let qexact_new: Vec<Vec<f64>> = (0..n_new)
        .map(|r| {
            let refs: Vec<&[f64]> = cal_members_new.iter().map(|m| m[r].as_slice()).collect();
            q_exact(&refs, &w_post)
        })
        .collect();
    let x_new_f64 = to_f64_rows(dnew_x, n_new, dim);
    let x_test_f64 = to_f64_rows(test_x, test_y.len(), dim);

    let mut out = Vec::new();
    for kappa in [1.0f64, KAPPA, 100.0] {
        let qdir_new: Vec<Vec<f64>> = counts_new
            .iter()
            .zip(&p_prior_new)
            .map(|(n, p)| q_dir(n, p, kappa))
            .collect();
        let mut student = frozen_student.clone();
        let before = student_probs(&student, &x_new_f64);
        let l_before: f64 = counts_new
            .iter()
            .zip(&p_prior_new)
            .zip(&before)
            .map(|((n, pp), q)| spu_loss(n, pp, q, kappa))
            .sum();
        // Gradient-scale normalisation: |grad| carries a factor (N+kappa) with
        // N=1 per row here; reference kappa=1 keeps the pilot's step. Without
        // this, kappa=100 diverges at fixed lr (see module doc).
        let lr_k = SPU_LR * 2.0 / (1.0 + kappa);
        for _ in 0..SPU_EPOCHS {
            for (i, x) in x_new_f64.iter().enumerate() {
                let q = softmax(&student.logits(x).expect("logits")).expect("softmax");
                let g = spu_logit_grad(&counts_new[i], &p_prior_new[i], &q, kappa);
                for (c, &gc) in g.iter().enumerate() {
                    student.bias[c] -= lr_k * gc;
                    for (f, &xf) in x.iter().enumerate() {
                        student.weights[c * dim + f] -= lr_k * gc * xf;
                    }
                }
            }
        }
        let after = student_probs(&student, &x_new_f64);
        let l_after: f64 = counts_new
            .iter()
            .zip(&p_prior_new)
            .zip(&after)
            .map(|((n, pp), q)| spu_loss(n, pp, q, kappa))
            .sum();
        out.push(KappaResult {
            kappa,
            frozen_nll: frozen_test_nll,
            updated_nll: nll(&student_probs(&student, &x_test_f64), test_y),
            tv_dir: mean_tv(&after, &qdir_new),
            tv_exact: mean_tv(&after, &qexact_new),
            l_before,
            l_after,
        });
    }
    out
}

struct P4Result {
    frozen_nll: f64,
    a_test_nll: f64,
    b_test_nll: f64,
    teacher_b_test_nll: f64,
    tv_a_b_test: f64,
    tv_a_qdir: f64,
    tv_b_qdir: f64,
    tv_a_qexact: f64,
    tv_b_qexact: f64,
    tv_b_teacher_b: f64,
}

/// P4 (plan Stage 4): distill-then-update (order A, the plan's pipeline) versus
/// update-members-then-distill (order B). B's teacher is the member-reweighted
/// ensemble $q_\text{exact}$ on the transfer rows; A can only reach
/// $q_\text{dir}$, the SPU optimum for a single read-out. Both students are
/// the same linear class, distilled on the same fit rows with the same
/// budget — the only difference is when $\mathcal{D}_\text{new}$ enters.
#[allow(clippy::too_many_arguments)]
fn run_p4(
    family: u64,
    fit: &EmbeddingTable,
    cal: &EmbeddingTable,
    dnew_x: &[f32],
    dnew_y: &[u32],
    test_x: &[f32],
    test_y: &[u32],
) -> P4Result {
    let classes = fit.classes();
    let dim = fit.dim();
    let seeds: Vec<u64> = (0..MEMBERS).map(|k| family + 11 * k).collect();
    let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll).expect("member head");
    let thetas: Vec<Vec<f32>> = seeds
        .iter()
        .map(|&s| train_member(&head, head.flat_size(), s))
        .collect();
    let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        thetas
            .iter()
            .map(|t| head.proba_rows(t, x, rows).expect("member probs"))
            .collect()
    };
    let x_fit = fit.x(Split::Train);
    let n_fit = fit.y(Split::Train).len();
    let x_cal = cal.x(Split::Train);
    let y_cal_u32 = cal.y(Split::Train);
    let n_cal = y_cal_u32.len();
    let y_cal: Vec<usize> = y_cal_u32.iter().map(|&y| y as usize).collect();
    let n_new = dnew_y.len();
    let y_new: Vec<usize> = dnew_y.iter().map(|&y| y as usize).collect();

    let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(x_cal, n_cal).iter().map(|p| logp(p)).collect();
    let mut prior =
        EnsemblePrior::new(format!("p4-f{family}"), seeds.clone(), EPSILON).expect("prior");
    prior
        .fit_temperatures(&cal_logp, &y_cal)
        .expect("temperatures");
    let predictive = |member_logp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = member_logp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = member_logp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("prior predictive")
            })
            .collect()
    };
    // Calibrated member distributions on any row set, then optionally reweighted.
    let calibrated = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        let lp: Vec<Vec<Vec<f64>>> = member_probs(x, rows).iter().map(|p| logp(p)).collect();
        (0..seeds.len())
            .map(|m| {
                lp[m]
                    .iter()
                    .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated"))
                    .collect()
            })
            .collect()
    };
    let reweighted = |cal_probs: &[Vec<Vec<f64>>], w: &[f64]| -> Vec<Vec<f64>> {
        let rows = cal_probs[0].len();
        (0..rows)
            .map(|r| {
                let refs: Vec<&[f64]> = cal_probs.iter().map(|m| m[r].as_slice()).collect();
                q_exact(&refs, w)
            })
            .collect()
    };

    let x_fit_f64 = to_f64_rows(x_fit, n_fit, dim);
    let distill = |teacher: &[Vec<f64>]| -> SoftmaxStudent {
        let data: Vec<(Vec<f64>, Vec<f64>)> = x_fit_f64
            .iter()
            .cloned()
            .zip(teacher.iter().cloned())
            .collect();
        fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR)
            .expect("student fit")
            .student
    };

    // Order A: distill from the prior, then SPU-update the student (kappa=10,
    // gradient-scaled step as in the sweep).
    let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(x_fit, n_fit).iter().map(|p| logp(p)).collect();
    let frozen = distill(&predictive(&fit_logp));
    let x_new_f64 = to_f64_rows(dnew_x, n_new, dim);
    let new_logp: Vec<Vec<Vec<f64>>> = member_probs(dnew_x, n_new)
        .iter()
        .map(|p| logp(p))
        .collect();
    let p_prior_new = predictive(&new_logp);
    let counts_new: Vec<Vec<f64>> = y_new.iter().map(|&y| counts(&[y], classes)).collect();
    let mut student_a = frozen.clone();
    let lr_k = SPU_LR * 2.0 / (1.0 + KAPPA);
    for _ in 0..SPU_EPOCHS {
        for (i, x) in x_new_f64.iter().enumerate() {
            let q = softmax(&student_a.logits(x).expect("logits")).expect("softmax");
            let g = spu_logit_grad(&counts_new[i], &p_prior_new[i], &q, KAPPA);
            for (c, &gc) in g.iter().enumerate() {
                student_a.bias[c] -= lr_k * gc;
                for (f, &xf) in x.iter().enumerate() {
                    student_a.weights[c * dim + f] -= lr_k * gc * xf;
                }
            }
        }
    }

    // Order B: reweight the members by D_new, then distill their mixture.
    let cal_new = calibrated(dnew_x, n_new);
    let w_uniform = vec![1.0 / seeds.len() as f64; seeds.len()];
    let w_post = member_weights(&w_uniform, &cal_new, &counts_new);
    let teacher_b_fit = reweighted(&calibrated(x_fit, n_fit), &w_post);
    let student_b = distill(&teacher_b_fit);

    let x_test_f64 = to_f64_rows(test_x, test_y.len(), dim);
    let a_test = student_probs(&student_a, &x_test_f64);
    let b_test = student_probs(&student_b, &x_test_f64);
    let teacher_b_test = reweighted(&calibrated(test_x, test_y.len()), &w_post);
    let a_new = student_probs(&student_a, &x_new_f64);
    let b_new = student_probs(&student_b, &x_new_f64);
    let qdir_new: Vec<Vec<f64>> = counts_new
        .iter()
        .zip(&p_prior_new)
        .map(|(n, p)| q_dir(n, p, KAPPA))
        .collect();
    let qexact_new = reweighted(&cal_new, &w_post);

    P4Result {
        frozen_nll: nll(&student_probs(&frozen, &x_test_f64), test_y),
        a_test_nll: nll(&a_test, test_y),
        b_test_nll: nll(&b_test, test_y),
        teacher_b_test_nll: nll(&teacher_b_test, test_y),
        tv_a_b_test: mean_tv(&a_test, &b_test),
        tv_a_qdir: mean_tv(&a_new, &qdir_new),
        tv_b_qdir: mean_tv(&b_new, &qdir_new),
        tv_a_qexact: mean_tv(&a_new, &qexact_new),
        tv_b_qexact: mean_tv(&b_new, &qexact_new),
        tv_b_teacher_b: mean_tv(&b_test, &teacher_b_test),
    }
}

fn student_probs(s: &SoftmaxStudent, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|x| s.probs(x).expect("student probs"))
        .collect()
}

/// Rows of one split of `table` whose label satisfies `keep`, flattened.
fn rows_where(
    table: &EmbeddingTable,
    split: Split,
    keep: impl Fn(u32) -> bool,
    dim: usize,
) -> (Vec<f32>, Vec<u32>) {
    let x = table.x(split);
    let y = table.y(split);
    let mut fx = Vec::new();
    let mut fy = Vec::new();
    for (i, &label) in y.iter().enumerate() {
        if keep(label) {
            fx.extend_from_slice(&x[i * dim..(i + 1) * dim]);
            fy.push(label);
        }
    }
    (fx, fy)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let dim = table.dim();
    let classes = table.classes();

    // ID scenario tables (same split for every family).
    let (id_fit, id_cal, _) = table.calibration_split(6, SPLIT_SEED, 0.0)?;
    let (test_x, test_y) = rows_where(&table, Split::Test, |_| true, dim);
    let id_evals: Vec<(&str, Vec<f32>, Vec<u32>)> = vec![("test", test_x.clone(), test_y.clone())];

    // Class-3 holdout tables: fit pool = train classes 0-2, carved cal inside it.
    let mut hold_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
    for split in [Split::Train, Split::Test] {
        let x = table.x(split);
        let y = table.y(split);
        for (i, &label) in y.iter().enumerate() {
            if label != HELD_OUT {
                hold_rows.push((
                    x[i * dim..(i + 1) * dim].to_vec(),
                    label,
                    split == Split::Test,
                ));
            }
        }
    }
    let hold_pool = EmbeddingTable::from_rows(dim, classes, &hold_rows)?;
    let (hold_fit, hold_cal, _) = hold_pool.calibration_split(6, SPLIT_SEED, 0.0)?;
    let (id_x, id_y) = rows_where(&table, Split::Test, |y| y != HELD_OUT, dim);
    let mut ood_x = Vec::new();
    let mut ood_y = Vec::new();
    for split in [Split::Train, Split::Test] {
        let (x, y) = rows_where(&table, split, |label| label == HELD_OUT, dim);
        ood_x.extend(x);
        ood_y.extend(y);
    }
    let hold_evals: Vec<(&str, Vec<f32>, Vec<u32>)> =
        vec![("id", id_x, id_y), ("ood-class3", ood_x, ood_y)];

    println!(
        "ID: fit {} / cal {} / test {}; HOLDOUT: fit {} / cal {} / id {} / ood {}; \
         families {FAMILIES:?} x {MEMBERS} members (seeds family+11k), kappa={KAPPA}",
        id_fit.y(Split::Train).len(),
        id_cal.y(Split::Train).len(),
        id_evals[0].2.len(),
        hold_fit.y(Split::Train).len(),
        hold_cal.y(Split::Train).len(),
        hold_evals[0].2.len(),
        hold_evals[1].2.len()
    );

    let scenarios: [Scenario<'_>; 2] = [
        ("ID", &id_fit, &id_cal, &id_evals),
        ("HOLDOUT", &hold_fit, &hold_cal, &hold_evals),
    ];
    for (name, fit, cal, evals) in &scenarios {
        let mut results: Vec<FamilyResult> = Vec::new();
        for &family in &FAMILIES {
            let r = run_family(name, family, fit, cal, evals);
            let eval_str: Vec<String> = r
                .evals
                .iter()
                .map(|(en, p, f, u)| format!("{en}: prior {p:.4} / stu {f:.4} -> {u:.4}"))
                .collect();
            println!(
                "[{name} F{family}] T={:?} | {} | L_SPU {:.3} -> {:.3} | TV-to-q_dir {:.4}, TV-to-q_exact {:.4}",
                r.temps
                    .iter()
                    .map(|t| (t * 100.0).round() / 100.0)
                    .collect::<Vec<_>>(),
                eval_str.join("; "),
                r.l_before,
                r.l_after,
                r.tv_dir_after,
                r.tv_exact_after
            );
            results.push(r);
        }
        // Family-clustered aggregates (the G8 unit).
        println!(
            "  [{name}] family means +- se across {} families:",
            results.len()
        );
        for (idx, (en, _, _, _)) in results[0].evals.iter().enumerate() {
            let priors: Vec<f64> = results.iter().map(|r| r.evals[idx].1).collect();
            let frozen: Vec<f64> = results.iter().map(|r| r.evals[idx].2).collect();
            let updated: Vec<f64> = results.iter().map(|r| r.evals[idx].3).collect();
            let (mp, sp) = family_stats(&priors);
            let (mf, sf) = family_stats(&frozen);
            let (mu, su) = family_stats(&updated);
            let diffs: Vec<f64> = updated.iter().zip(&frozen).map(|(u, f)| u - f).collect();
            let (md, sd) = family_stats(&diffs);
            println!(
                "    {en}: prior {mp:.4} +-{sp:.4} | student frozen {mf:.4} +-{sf:.4} \
                 -> updated {mu:.4} +-{su:.4} | paired update effect {md:+.4} +-{sd:.4}"
            );
        }
        let (mt, st) = family_stats(&results.iter().map(|r| r.tv_dir_after).collect::<Vec<_>>());
        let (me, se) = family_stats(&results.iter().map(|r| r.tv_exact_after).collect::<Vec<_>>());
        println!(
            "    D_new gaps: TV(updated, q_dir) {mt:.4} +-{st:.4} | TV(updated, q_exact) {me:.4} +-{se:.4}"
        );
    }

    // Kappa sweep with a properly carved D_new (disjoint from fit and cal):
    // per class over the 240 train rows, first 6 -> cal, next 6 -> D_new,
    // remaining 48 -> fit. Same partition for every family.
    {
        let x_tr = table.x(Split::Train);
        let y_tr = table.y(Split::Train);
        let mut per_class = vec![0usize; classes];
        let mut fit_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
        let mut cal_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
        let mut dnew_x: Vec<f32> = Vec::new();
        let mut dnew_y: Vec<u32> = Vec::new();
        for (i, &label) in y_tr.iter().enumerate() {
            let row = x_tr[i * dim..(i + 1) * dim].to_vec();
            let ord = per_class[label as usize];
            per_class[label as usize] += 1;
            if ord < 6 {
                cal_rows.push((row, label, false));
            } else if ord < 12 {
                dnew_x.extend_from_slice(&row);
                dnew_y.push(label);
            } else {
                fit_rows.push((row, label, false));
            }
        }
        for (i, &label) in test_y.iter().enumerate() {
            let row = test_x[i * dim..(i + 1) * dim].to_vec();
            fit_rows.push((row.clone(), label, true));
            cal_rows.push((row, label, true));
        }
        let sweep_fit = EmbeddingTable::from_rows(dim, classes, &fit_rows)?;
        let sweep_cal = EmbeddingTable::from_rows(dim, classes, &cal_rows)?;
        println!(
            "\nKappa sweep (ID, proper D_new): fit {} / cal {} / D_new {} / test {}",
            sweep_fit.y(Split::Train).len(),
            sweep_cal.y(Split::Train).len(),
            dnew_y.len(),
            test_y.len()
        );
        let mut by_kappa: Vec<Vec<KappaResult>> = vec![Vec::new(), Vec::new(), Vec::new()];
        for &family in &FAMILIES {
            let results = run_kappa_sweep(
                family, &sweep_fit, &sweep_cal, &dnew_x, &dnew_y, &test_x, &test_y,
            );
            for (slot, r) in results.iter().enumerate() {
                println!(
                    "[KAPPA F{family} k={}] frozen {:.4} -> updated {:.4} | L_SPU {:.3} -> {:.3} | TV q_dir {:.4}, q_exact {:.4}",
                    r.kappa,
                    r.frozen_nll,
                    r.updated_nll,
                    r.l_before,
                    r.l_after,
                    r.tv_dir,
                    r.tv_exact
                );
                by_kappa[slot].push(KappaResult {
                    kappa: r.kappa,
                    frozen_nll: r.frozen_nll,
                    updated_nll: r.updated_nll,
                    tv_dir: r.tv_dir,
                    tv_exact: r.tv_exact,
                    l_before: r.l_before,
                    l_after: r.l_after,
                });
            }
        }
        for (slot, results) in by_kappa.iter().enumerate() {
            let kappa = [1.0, KAPPA, 100.0][slot];
            let (mf, sf) = family_stats(&results.iter().map(|r| r.frozen_nll).collect::<Vec<_>>());
            let (mu, su) = family_stats(&results.iter().map(|r| r.updated_nll).collect::<Vec<_>>());
            let diffs: Vec<f64> = results
                .iter()
                .map(|r| r.updated_nll - r.frozen_nll)
                .collect();
            let (md, sd) = family_stats(&diffs);
            let (mt, st) = family_stats(&results.iter().map(|r| r.tv_dir).collect::<Vec<_>>());
            let (me, se) = family_stats(&results.iter().map(|r| r.tv_exact).collect::<Vec<_>>());
            println!(
                "  [kappa={kappa}] frozen {mf:.4} +-{sf:.4} -> updated {mu:.4} +-{su:.4} \
                 (paired {md:+.4} +-{sd:.4}) | TV q_dir {mt:.4} +-{st:.4}, q_exact {me:.4} +-{se:.4}"
            );
        }
        println!(
            "  kappa reading (steps scaled by 2/(1+kappa), see module doc): compare the \
             paired effects above across kappa; with D_new properly disjoint, any kappa \
             ordering here is still skeleton evidence (3 families, member-seed se only), \
             not a G4/G8 conclusion."
        );

        // P4: order comparison on the same partition (kappa=10, scaled steps).
        println!(
            "\nP4 order comparison (ID, proper D_new, kappa=10): A = distill -> SPU-update; B = reweight members -> distill"
        );
        let mut p4_results: Vec<P4Result> = Vec::new();
        for &family in &FAMILIES {
            let r = run_p4(
                family, &sweep_fit, &sweep_cal, &dnew_x, &dnew_y, &test_x, &test_y,
            );
            println!(
                "[P4 F{family}] frozen {:.4} | A {:.4} | B {:.4} | teacher-B (member-retaining) {:.4} | TV(A,B) test {:.4} | D_new TV: A-q_dir {:.4}, B-q_dir {:.4}, A-q_exact {:.4}, B-q_exact {:.4} | TV(B,teacherB) test {:.4}",
                r.frozen_nll,
                r.a_test_nll,
                r.b_test_nll,
                r.teacher_b_test_nll,
                r.tv_a_b_test,
                r.tv_a_qdir,
                r.tv_b_qdir,
                r.tv_a_qexact,
                r.tv_b_qexact,
                r.tv_b_teacher_b
            );
            p4_results.push(r);
        }
        let (mfr, sfr) = family_stats(&p4_results.iter().map(|r| r.frozen_nll).collect::<Vec<_>>());
        let (ma, sa) = family_stats(&p4_results.iter().map(|r| r.a_test_nll).collect::<Vec<_>>());
        let (mb, sb) = family_stats(&p4_results.iter().map(|r| r.b_test_nll).collect::<Vec<_>>());
        let (mtb, stb) = family_stats(
            &p4_results
                .iter()
                .map(|r| r.teacher_b_test_nll)
                .collect::<Vec<_>>(),
        );
        let ba_diffs: Vec<f64> = p4_results
            .iter()
            .map(|r| r.b_test_nll - r.a_test_nll)
            .collect();
        let (md, sd) = family_stats(&ba_diffs);
        let (mv, sv) = family_stats(&p4_results.iter().map(|r| r.tv_a_b_test).collect::<Vec<_>>());
        let (maq, saq) =
            family_stats(&p4_results.iter().map(|r| r.tv_a_qexact).collect::<Vec<_>>());
        let (mbq, sbq) =
            family_stats(&p4_results.iter().map(|r| r.tv_b_qexact).collect::<Vec<_>>());
        println!(
            "  [P4 aggregate] frozen {mfr:.4} +-{sfr:.4} | A {ma:.4} +-{sa:.4} | B {mb:.4} +-{sb:.4} | \
             teacher-B {mtb:.4} +-{stb:.4} | B-A paired {md:+.4} +-{sd:.4} | TV(A,B) {mv:.4} +-{sv:.4} | \
             D_new TV to q_exact: A {maq:.4} +-{saq:.4}, B {mbq:.4} +-{sbq:.4}"
        );
    }

    println!("\nSkeleton readings (not gates):");
    println!(
        "- the update effect has the same sign in every family and scenario (ID          -0.031, holdout-ID -0.018, holdout-OOD -0.49): the SPU step reliably moves          the student toward its objective's optimum on held-out rows;"
    );
    println!(
        "- family standard errors here measure member-seed variance only: the split          is fixed across families, so these se do not include split or data variance          and must not be read as G8 evidence;"
    );
    println!(
        "- the class-3 OOD deficit is worse than uniform guessing (prior NLL ~3.56 vs          ln 4 = 1.39): on a class no fit pool ever contained, the ensemble is          confidently wrong. The update softens the student there (-0.49) without          approaching competence; reported as measured, not tuned;"
    );
    println!(
        "- the q_dir/q_exact gap replicates across families and scenarios          (TV ~0.005 vs ~0.02); the P4 section above runs both orders at pilot          scale — the declared campaign version (kappa grid, separate D_new          everywhere) remains open."
    );
    println!(
        "- kappa sweep with properly carved D_new and gradient-scaled steps: the test \
         benefit decreases monotonically in kappa (-0.029 at 1, -0.026 at 10, -0.022 \
         at 100, family-paired), as an anchor should behave; but the student has not \
         converged to q_dir at any kappa (TV ~0.06), so the ordering is partly an \
         optimisation-speed statement, not a pure anchor statement."
    );
    println!(
        "- P4 at pilot scale: the orders genuinely differ (TV(A,B) ~0.04 on test, all \
         families), and here distill-then-update (A, 0.297) beats update-then-distill \
         (B, 0.319; paired +0.021). B sits far from q_exact on D_new (TV ~0.20 vs A's \
         0.064) because its only access to the reweighting is through distillation on \
         fit rows — the member posterior does not transfer through the student. Even \
         the member-retaining teacher-B itself (0.314) trails A on test here: \
         reweighting by 24 rows is noisy evidence, reported as measured."
    );
    println!(
        "\nSkeleton only: M={MEMBERS}, three families; ID/holdout scenarios at kappa={KAPPA} with \
             D_new = calibration rows (declared leakage), kappa sweep with properly carved \
             D_new. OOD rows were never in any fit pool, so their numbers are the honest \
             deficit, not a tuning target. G3/G4/G5/G8 need the declared campaign (separate \
             D_new everywhere, shift stream as specified); no gate is claimed from these tables."
    );
    Ok(())
}
