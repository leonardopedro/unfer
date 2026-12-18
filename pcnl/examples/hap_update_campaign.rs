//! Stage 2–4 of `pcnl/RESEARCH_PLAN.md` — the campaign, not the skeleton:
//! $M=10$ penalised adapter members, three seed families, $\\mathcal{D}_\\text{new}$
//! carved disjointly from fit and calibration rows in every scenario, the
//! $\\kappa\\in\\{1,10,100\\}$ sweep, the P4 order comparison, the 20NG→AG News
//! shift stream, and a synthetic repeated-`x` world with exact enumeration for
//! G5. Gate verdicts G3, G4, G5 are computed from family-clustered paired
//! contrasts and printed; nothing is claimed beyond what the numbers show.
//!
//! **Predeclared before the run.** Member family: $M=10$, $r=4$, $\\lambda=0.03
//! \\bar\\Phi_0$ in sum form, $K=3$, $\\eta=1$ against a $\\lambda=0$ buffer (the
//! Stage 0–1 predeclared arm). Student: the crate's linear `SoftmaxStudent`
//! (forward KL, 40 epochs, lr `0.05`) — the same class the pilots used. Split:
//! per class, 6 rows to calibration and the next 6 to $\\mathcal{D}_\\text{new}$,
//! with the rest fit; the test split is never used for any fitting. G3
//! tolerance: student NLL within `0.10` nats of the mixture and ECE within
//! `0.02`, family-clustered. G4: updated beats frozen on
//! $\\mathcal{D}_\\text{new}$ at $\\ge2\\,se$ and the old-domain NLL is not worse at
//! $\\ge2\\,se$. G5: updated student within $\\mathrm{TV}\\le0.02$ of
//! $q_\\text{dir}$ on the synthetic world.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example hap_update_campaign
//! ```

use candle_core::{D, Device, Tensor, Var};
use nalgebra::DMatrix;
use pcnl::adapters::dw_between;
use pcnl::bayes::{counts, member_weights, q_dir, q_ent, q_exact, spu_logit_grad, spu_loss};
use pcnl::distill::{EnsemblePrior, SoftmaxStudent, fit_softmax_student, temperature_probs};
use pcnl::ensemble_diag::effective_rank;
use pcnl::normalize::NormGrad;
use pcnl::quantize::{QuantSpec, quantize};
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};
use serde_json::json;

const HIDDEN: [usize; 1] = [32];
const BASE_STEPS: usize = 12;
const MEMBER_STEPS: usize = 60;
const LR_BASE: f64 = 0.02;
const LR_MEMBER: f64 = 0.005;
const INIT_STD: f64 = 0.3;
const ADAPTER_STD: f64 = 0.02;
const BASE_SEED: u64 = 2201;
const FAMILIES: [u64; 3] = [101, 202, 303];
const MEMBERS: usize = 10;
const RANK: usize = 4;
const BUFFER_K: usize = 3;
const LAM_FRAC: f64 = 0.03;
const ETA: f64 = 1.0;
const EPSILON: f64 = 0.01;
const KAPPAS: [f64; 3] = [1.0, 10.0, 100.0];
const PER_CLASS_CAL: usize = 6;
const PER_CLASS_NEW: usize = 6;
const STUDENT_EPOCHS: usize = 40;
const STUDENT_LR: f64 = 0.05;
const SPU_EPOCHS: usize = 300;
const SPU_LR: f64 = 0.05;
const G3_NLL_TOL: f64 = 0.10;
const G3_ECE_TOL: f64 = 0.02;
const G4_SE: f64 = 2.0;
const G5_TV_TOL: f64 = 0.02;
const HELD_OUT: u32 = 3;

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

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|x| *x as f32).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Family-clustered mean and standard error.
fn family_stats(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, f64::NAN);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn train_base(head: &MlpHeadPotential, n: usize, seed: u64) -> Vec<f32> {
    train_base_steps(head, n, seed, BASE_STEPS)
}

/// The same frozen-base fit at an explicit step budget — Stage 6's G2c-d arm
/// needs a weaker base, so members inherit a readout that still makes mistakes.
fn train_base_steps(head: &MlpHeadPotential, n: usize, seed: u64, steps: usize) -> Vec<f32> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = init_flat(n, INIT_STD, seed);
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
                (f64::from(theta[i]) - LR_BASE * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps)) as f32;
        }
    }
    theta
}

struct Member {
    delta: DMatrix<f64>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// Sum-form $\\Phi$ on the fit rows.
    phi: f64,
}

struct Base {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    din: usize,
    hid: usize,
    classes: usize,
}

impl Base {
    fn from_flat(theta: &[f32], layers: &[(usize, usize)]) -> Self {
        let (din, hid) = layers[0];
        let (_, classes) = layers[1];
        let at = din * hid;
        Self {
            w1: theta[..at].to_vec(),
            b1: theta[at..at + hid].to_vec(),
            w2: theta[at + hid..at + hid + hid * classes].to_vec(),
            b2: theta[at + hid + hid * classes..].to_vec(),
            din,
            hid,
            classes,
        }
    }
}

struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: usize,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f64], grad: &[f64], lr: f64) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grad[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            params[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

fn repulsion(delta: &DMatrix<f64>, buffer: &[DMatrix<f64>], h: f64) -> (f64, DMatrix<f64>) {
    let n = (delta.nrows() * delta.ncols()) as f64;
    let mut r = 0.0;
    let mut grad = DMatrix::zeros(delta.nrows(), delta.ncols());
    for b in buffer {
        let diff = delta - b;
        let d2 = diff.iter().map(|v| v * v).sum::<f64>() / n;
        let e = (-d2 / (2.0 * h * h)).exp();
        r += e;
        for idx in 0..diff.len() {
            let (i, j) = (idx / diff.ncols(), idx % diff.ncols());
            grad[(i, j)] -= e * diff[(i, j)] / (h * h * n);
        }
    }
    if !buffer.is_empty() {
        r /= buffer.len() as f64;
        grad /= buffer.len() as f64;
    }
    (r, grad)
}

/// One rank-`r` adapter member with the readout refitted; `penalty` is the
/// declared diversity term against the elite buffer.
#[allow(clippy::too_many_arguments)]
fn train_member(
    seed: u64,
    base: &Base,
    x_fit: &[f32],
    y_fit: &[u32],
    rows: usize,
    penalty: Option<(&[DMatrix<f64>], f64, f64)>,
) -> Member {
    train_member_steps(seed, base, x_fit, y_fit, rows, penalty, MEMBER_STEPS)
}

/// The same member at an explicit step budget — Stage 6's G2c arm needs members
/// that still make fit-row mistakes.
fn train_member_steps(
    seed: u64,
    base: &Base,
    x_fit: &[f32],
    y_fit: &[u32],
    rows: usize,
    penalty: Option<(&[DMatrix<f64>], f64, f64)>,
    steps: usize,
) -> Member {
    let (din, hid) = (base.din, base.hid);
    let mut w2 = to_f64(&base.w2);
    let mut b2 = to_f64(&base.b2);
    let mut adam_w2 = Adam::new(w2.len());
    let mut adam_b2 = Adam::new(b2.len());
    let mut u = to_f64(&init_flat(din * RANK, ADAPTER_STD, seed));
    let mut v = to_f64(&init_flat(
        RANK * hid,
        ADAPTER_STD,
        seed.wrapping_add(999_983),
    ));
    let mut adam_u = Adam::new(u.len());
    let mut adam_v = Adam::new(v.len());

    let x_t = Tensor::from_vec(x_fit.to_vec(), (rows, din), &dev()).expect("x");
    let y_t = Tensor::from_vec(y_fit.to_vec(), rows, &dev()).expect("y");
    let w1_base = Tensor::from_vec(base.w1.clone(), (din, hid), &dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), hid, &dev()).expect("b1");

    for _ in 0..steps {
        let u_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&u), (din, RANK), &dev()).expect("u"))
                .expect("u var");
        let v_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&v), (RANK, hid), &dev()).expect("v"))
                .expect("v var");
        let delta_t = u_var.as_tensor().matmul(v_var.as_tensor()).expect("delta");
        let w1 = w1_base.broadcast_add(&delta_t).expect("w1+delta");
        let hid_t = x_t
            .matmul(&w1)
            .and_then(|z| z.broadcast_add(&b1_t))
            .and_then(|z| z.tanh())
            .expect("hidden");
        let w2_var = Var::from_tensor(
            &Tensor::from_vec(to_f32(&w2), (hid, base.classes), &dev()).expect("w2"),
        )
        .expect("w2 var");
        let b2_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&b2), base.classes, &dev()).expect("b2"))
                .expect("b2 var");
        let logits = hid_t
            .matmul(w2_var.as_tensor())
            .and_then(|z| z.broadcast_add(b2_var.as_tensor()))
            .expect("logits");
        let mut loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
        if let Some((buffer, hh, lam)) = penalty {
            let um = DMatrix::from_row_slice(din, RANK, &u);
            let vm = DMatrix::from_row_slice(RANK, hid, &v);
            let (_, grad_r) = repulsion(&(&um * &vm), buffer, hh);
            let g: Vec<f32> = (0..din * hid)
                .map(|idx| (lam * grad_r[(idx / hid, idx % hid)]) as f32)
                .collect();
            let g_t = Tensor::from_vec(g, (din, hid), &dev()).expect("pen grad");
            let pen = delta_t
                .mul(&g_t)
                .and_then(|x| x.sum_all())
                .expect("penalty");
            loss = (&loss + &pen).expect("loss+pen");
        }
        let grads = loss.backward().expect("backward");
        let grab = |ten: &Tensor| -> Vec<f64> {
            let g = grads.get(ten).expect("grad present");
            to_f64(
                &g.to_vec2::<f32>()
                    .map(|r| r.concat())
                    .unwrap_or_else(|_| g.to_vec1::<f32>().expect("grad vec")),
            )
        };
        let gu = grab(u_var.as_tensor());
        let gv = grab(v_var.as_tensor());
        let gw2 = grab(w2_var.as_tensor());
        let gb2 = grab(b2_var.as_tensor());
        adam_u.step(&mut u, &gu, LR_MEMBER);
        adam_v.step(&mut v, &gv, LR_MEMBER);
        adam_w2.step(&mut w2, &gw2, LR_MEMBER);
        adam_b2.step(&mut b2, &gb2, LR_MEMBER);
    }

    let um = DMatrix::from_row_slice(din, RANK, &u);
    let vm = DMatrix::from_row_slice(RANK, hid, &v);
    let mut member = Member {
        delta: &um * &vm,
        w2: to_f32(&w2),
        b2: to_f32(&b2),
        phi: 0.0,
    };
    member.phi = fit_nll(&member, base, x_fit, y_fit, rows) * rows as f64;
    member
}

fn probs_and_hidden(member: &Member, base: &Base, x: &[f32], rows: usize) -> Vec<Vec<f64>> {
    let mut w1 = base.w1.clone();
    for i in 0..base.din {
        for j in 0..base.hid {
            w1[i * base.hid + j] = (f64::from(w1[i * base.hid + j]) + member.delta[(i, j)]) as f32;
        }
    }
    let x_t = Tensor::from_vec(x.to_vec(), (rows, base.din), &dev()).expect("x");
    let w1_t = Tensor::from_vec(w1, (base.din, base.hid), &dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), base.hid, &dev()).expect("b1");
    let hidden = x_t
        .matmul(&w1_t)
        .and_then(|z| z.broadcast_add(&b1_t))
        .and_then(|z| z.tanh())
        .expect("hidden");
    let w2_t = Tensor::from_vec(member.w2.clone(), (base.hid, base.classes), &dev()).expect("w2");
    let b2_t = Tensor::from_vec(member.b2.clone(), base.classes, &dev()).expect("b2");
    let logits = hidden
        .matmul(&w2_t)
        .and_then(|z| z.broadcast_add(&b2_t))
        .expect("logits");
    candle_nn::ops::softmax(&logits, D::Minus1)
        .and_then(|p| p.to_vec2::<f32>())
        .expect("probs")
        .into_iter()
        .map(|r| r.into_iter().map(f64::from).collect())
        .collect()
}

fn fit_nll(member: &Member, base: &Base, x: &[f32], y: &[u32], rows: usize) -> f64 {
    probs_and_hidden(member, base, x, rows)
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t as usize].max(1e-12).ln())
        .sum::<f64>()
        / rows as f64
}

struct Metrics {
    nll: f64,
    ece: f64,
    /// Per-row NLL, kept so a paired contrast can be recomputed from a cell.
    #[allow(dead_code)]
    row_nll: Vec<f64>,
}

fn metrics(probs: &[Vec<f64>], y: &[u32]) -> Metrics {
    let rows = y.len();
    let mut nll = 0.0;
    let mut row_nll = Vec::with_capacity(rows);
    let mut bins = vec![(0usize, 0.0f64, 0.0f64); 15];
    for (p, &t) in probs.iter().zip(y) {
        let t = t as usize;
        let row = -p[t].max(1e-12).ln();
        nll += row;
        row_nll.push(row);
        let (arg, best) =
            p.iter()
                .enumerate()
                .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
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
        row_nll,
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

/// Per-class carve of a table's training rows: first `PER_CLASS_CAL` rows go to
/// calibration, the next `PER_CLASS_NEW` to $\\mathcal{D}_\\text{new}$, the rest
/// stay in the fit pool. Test rows are copied to the fit/cal tables so every
/// metric still has a clean test side.
fn carve(
    table: &EmbeddingTable,
    keep: impl Fn(u32) -> bool,
    dim: usize,
    classes: usize,
) -> Result<(EmbeddingTable, EmbeddingTable, Vec<f32>, Vec<u32>), Box<dyn std::error::Error>> {
    let x = table.x(Split::Train);
    let y = table.y(Split::Train);
    let mut per_class = vec![0usize; classes];
    let mut fit_rows = Vec::new();
    let mut cal_rows = Vec::new();
    let mut new_x = Vec::new();
    let mut new_y = Vec::new();
    for (i, &label) in y.iter().enumerate() {
        if !keep(label) {
            continue;
        }
        let row = x[i * dim..(i + 1) * dim].to_vec();
        let ord = per_class[label as usize];
        per_class[label as usize] += 1;
        if ord < PER_CLASS_CAL {
            cal_rows.push((row, label, false));
        } else if ord < PER_CLASS_CAL + PER_CLASS_NEW {
            new_x.extend_from_slice(&row);
            new_y.push(label);
        } else {
            fit_rows.push((row, label, false));
        }
    }
    let (test_x, test_y) = rows_where(table, Split::Test, &keep, dim);
    for (i, &label) in test_y.iter().enumerate() {
        let row = test_x[i * dim..(i + 1) * dim].to_vec();
        fit_rows.push((row.clone(), label, true));
        cal_rows.push((row, label, true));
    }
    let fit = EmbeddingTable::from_rows(dim, classes, &fit_rows)?;
    let cal = EmbeddingTable::from_rows(dim, classes, &cal_rows)?;
    Ok((fit, cal, new_x, new_y))
}

struct KappaRun {
    kappa: f64,
    dnew_before: f64,
    dnew_after: f64,
    eval_before: Vec<f64>,
    eval_after: Vec<f64>,
    tv_dir: f64,
    tv_exact: f64,
    l_before: f64,
    l_after: f64,
}

struct FamilyRun {
    prior_eval: Vec<f64>,
    prior_ece: Vec<f64>,
    student_eval: Vec<f64>,
    student_ece: Vec<f64>,
    kappas: Vec<KappaRun>,
    a_test_nll: f64,
    b_test_nll: f64,
    tv_a_b: f64,
    tv_a_exact: f64,
    tv_b_exact: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_family(
    scenario: &str,
    family: u64,
    fit: &EmbeddingTable,
    cal: &EmbeddingTable,
    dnew_x: &[f32],
    dnew_y: &[u32],
    evals: &[(&str, &[f32], &[u32])],
) -> Result<FamilyRun, Box<dyn std::error::Error>> {
    let dim = fit.dim();
    let classes = fit.classes();
    let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll)?;
    let base = Base::from_flat(
        &train_base(&head, head.flat_size(), BASE_SEED),
        &head.layers(),
    );
    let (fit_x, fit_y) = (fit.x(Split::Train), fit.y(Split::Train));
    let n_fit = fit_y.len();
    let (cal_x, cal_y) = (cal.x(Split::Train), cal.y(Split::Train));
    let n_cal = cal_y.len();
    let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();

    // Paired lambda=0 members (the buffer), then the predeclared penalised arm.
    let l0: Vec<Member> = seeds
        .iter()
        .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, None))
        .collect();
    let mut by_phi: Vec<usize> = (0..l0.len()).collect();
    by_phi.sort_by(|&a, &b| {
        l0[a]
            .phi
            .partial_cmp(&l0[b].phi)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut spreads = Vec::new();
    for i in 0..l0.len() {
        for j in (i + 1)..l0.len() {
            spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
        }
    }
    let h = (ETA * median(spreads)).max(1e-12);
    let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
    let lam = LAM_FRAC * phi_bar0;
    let buffer: Vec<DMatrix<f64>> = by_phi
        .iter()
        .take(BUFFER_K)
        .map(|&i| l0[i].delta.clone())
        .collect();
    let members: Vec<Member> = seeds
        .iter()
        .map(|&s| {
            train_member(
                s,
                &base,
                fit_x,
                fit_y,
                n_fit,
                Some((buffer.as_slice(), h, lam)),
            )
        })
        .collect();

    let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        members
            .iter()
            .map(|m| probs_and_hidden(m, &base, x, rows))
            .collect()
    };

    // Stage 2: temperatures on calibration rows only; equal-weight prior.
    let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(cal_x, n_cal).iter().map(|p| logp(p)).collect();
    let y_cal: Vec<usize> = cal_y.iter().map(|&y| y as usize).collect();
    let mut prior = EnsemblePrior::new(format!("{scenario}-f{family}"), seeds.clone(), EPSILON)?;
    prior.fit_temperatures(&cal_logp, &y_cal)?;
    let predictive = |lp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = lp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = lp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("prior predictive")
            })
            .collect()
    };

    // Student distilled on fit rows against the mixture.
    let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(fit_x, n_fit).iter().map(|p| logp(p)).collect();
    let p_prior_fit = predictive(&fit_logp);
    let data: Vec<(Vec<f64>, Vec<f64>)> = (0..n_fit)
        .map(|r| {
            let x: Vec<f64> = fit_x[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            (x, p_prior_fit[r].clone())
        })
        .collect();
    let record = fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR)?;
    let base_student = record.student;

    let stu_probs = |s: &SoftmaxStudent, x: &[f32], rows: usize| -> Vec<Vec<f64>> {
        (0..rows)
            .map(|r| {
                let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                    .iter()
                    .map(|v| f64::from(*v))
                    .collect();
                s.probs(&row).expect("student probs")
            })
            .collect()
    };

    let prefix = format!("{scenario}-f{family}");
    let mut prior_eval = Vec::new();
    let mut prior_ece = Vec::new();
    let mut student_eval = Vec::new();
    let mut student_ece = Vec::new();
    for (name, x, y) in evals {
        let lp: Vec<Vec<Vec<f64>>> = member_probs(x, y.len()).iter().map(|p| logp(p)).collect();
        let mix = metrics(&predictive(&lp), y);
        let stu = metrics(&stu_probs(&base_student, x, y.len()), y);
        println!(
            "  [{prefix} {name}] mixture NLL {:.4} ECE {:.4} | student NLL {:.4} ({:+.4}) ECE {:.4} ({:+.4})",
            mix.nll,
            mix.ece,
            stu.nll,
            stu.nll - mix.nll,
            stu.ece,
            stu.ece - mix.ece
        );
        prior_eval.push(mix.nll);
        prior_ece.push(mix.ece);
        student_eval.push(stu.nll);
        student_ece.push(stu.ece);
    }

    // Stage 3: D_new references and the SPU update.
    let n_new = dnew_y.len();
    let y_new: Vec<usize> = dnew_y.iter().map(|&y| y as usize).collect();
    let new_probs = member_probs(dnew_x, n_new);
    let new_logp: Vec<Vec<Vec<f64>>> = new_probs.iter().map(|p| logp(p)).collect();
    let p_prior_new = predictive(&new_logp);
    let cal_members: Vec<Vec<Vec<f64>>> = (0..seeds.len())
        .map(|m| {
            new_logp[m]
                .iter()
                .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated"))
                .collect()
        })
        .collect();
    let counts_new: Vec<Vec<f64>> = y_new.iter().map(|&y| counts(&[y], classes)).collect();
    let w_uniform = vec![1.0 / seeds.len() as f64; seeds.len()];
    let w_post = member_weights(&w_uniform, &cal_members, &counts_new);
    let q_exact_new: Vec<Vec<f64>> = (0..n_new)
        .map(|r| {
            let refs: Vec<&[f64]> = cal_members.iter().map(|m| m[r].as_slice()).collect();
            q_exact(&refs, &w_post)
        })
        .collect();
    let x_new_f64 = |r: usize| -> Vec<f64> {
        dnew_x[r * dim..(r + 1) * dim]
            .iter()
            .map(|v| f64::from(*v))
            .collect()
    };

    let mut kappas = Vec::new();
    for &kappa in &KAPPAS {
        let q_dir_new: Vec<Vec<f64>> = counts_new
            .iter()
            .zip(&p_prior_new)
            .map(|(n, p)| q_dir(n, p, kappa))
            .collect();
        let mut student = base_student.clone();
        let before = stu_probs(&student, dnew_x, n_new);
        let l_before: f64 = counts_new
            .iter()
            .zip(&p_prior_new)
            .zip(&before)
            .map(|((n, pp), q)| spu_loss(n, pp, q, kappa))
            .sum();
        let x_new_rows: Vec<Vec<f64>> = (0..n_new).map(x_new_f64).collect();
        spu_fit(
            &mut student,
            &x_new_rows,
            &counts_new,
            &p_prior_new,
            kappa,
            SPU_EPOCHS,
            SPU_LR,
        );
        let after = stu_probs(&student, dnew_x, n_new);
        let l_after: f64 = counts_new
            .iter()
            .zip(&p_prior_new)
            .zip(&after)
            .map(|((n, pp), q)| spu_loss(n, pp, q, kappa))
            .sum();
        let eval_before: Vec<f64> = evals
            .iter()
            .map(|(_, x, y)| metrics(&stu_probs(&base_student, x, y.len()), y).nll)
            .collect();
        let eval_after: Vec<f64> = evals
            .iter()
            .map(|(_, x, y)| metrics(&stu_probs(&student, x, y.len()), y).nll)
            .collect();
        let tv_dir = mean_tv(&after, &q_dir_new);
        let tv_exact = mean_tv(&after, &q_exact_new);
        println!(
            "  [{prefix} k={kappa}] D_new NLL {:.4} -> {:.4} | L_SPU {:.3} -> {:.3} | TV q_dir {:.4}, q_exact {:.4} | eval NLL {:?} -> {:?}",
            metrics(&before, dnew_y).nll,
            metrics(&after, dnew_y).nll,
            l_before,
            l_after,
            tv_dir,
            tv_exact,
            eval_before
                .iter()
                .map(|v| (v * 10000.0).round() / 10000.0)
                .collect::<Vec<_>>(),
            eval_after
                .iter()
                .map(|v| (v * 10000.0).round() / 10000.0)
                .collect::<Vec<_>>()
        );
        kappas.push(KappaRun {
            kappa,
            dnew_before: metrics(&before, dnew_y).nll,
            dnew_after: metrics(&after, dnew_y).nll,
            eval_before,
            eval_after,
            tv_dir,
            tv_exact,
            l_before,
            l_after,
        });
    }

    // P4: order A (distill then update, kappa=10) vs order B (reweight then
    // distill). Both students are the same linear class and budget.
    let kappa = 10.0;
    let mut student_a = base_student.clone();
    let q_dir10: Vec<Vec<f64>> = counts_new
        .iter()
        .zip(&p_prior_new)
        .map(|(n, p)| q_dir(n, p, kappa))
        .collect();
    let x_new_rows: Vec<Vec<f64>> = (0..n_new).map(x_new_f64).collect();
    spu_fit(
        &mut student_a,
        &x_new_rows,
        &counts_new,
        &p_prior_new,
        kappa,
        SPU_EPOCHS,
        SPU_LR,
    );
    let teacher_b_fit: Vec<Vec<f64>> = (0..n_fit)
        .map(|r| {
            let owned: Vec<Vec<f64>> = (0..seeds.len())
                .map(|m| {
                    temperature_probs(&fit_logp[m][r], prior.temperatures()[m]).expect("calibrated")
                })
                .collect();
            let borrowed: Vec<&[f64]> = owned.iter().map(|v| v.as_slice()).collect();
            q_exact(&borrowed, &w_post)
        })
        .collect();
    let data_b: Vec<(Vec<f64>, Vec<f64>)> = (0..n_fit)
        .map(|r| {
            let x: Vec<f64> = fit_x[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            (x, teacher_b_fit[r].clone())
        })
        .collect();
    let student_b = fit_softmax_student(dim, classes, &data_b, STUDENT_EPOCHS, STUDENT_LR)?.student;
    let (name0, x0, y0) = evals[0];
    let a_test = metrics(&stu_probs(&student_a, x0, y0.len()), y0).nll;
    let b_test = metrics(&stu_probs(&student_b, x0, y0.len()), y0).nll;
    let a_new = stu_probs(&student_a, dnew_x, n_new);
    let b_new = stu_probs(&student_b, dnew_x, n_new);
    println!(
        "  [{prefix} P4] A {:.4} | B {:.4} | TV(A,B) on {name0} {:.4} | D_new TV to q_dir: A {:.4}, B {:.4} | D_new TV to q_exact: B {:.4}",
        a_test,
        b_test,
        mean_tv(&a_new, &b_new),
        mean_tv(&a_new, &q_dir10),
        mean_tv(&b_new, &q_dir10),
        mean_tv(&b_new, &q_exact_new)
    );

    Ok(FamilyRun {
        prior_eval,
        prior_ece,
        student_eval,
        student_ece,
        kappas,
        a_test_nll: a_test,
        b_test_nll: b_test,
        tv_a_b: mean_tv(&a_new, &b_new),
        tv_a_exact: mean_tv(&a_new, &q_exact_new),
        tv_b_exact: mean_tv(&b_new, &q_exact_new),
    })
}

/// Full-batch Adam on the declared Stage-3 objective
/// $\mathcal{L}_\text{SPU}$: the primary arm (“direct backprop”), not the
/// perturbation estimator. The per-row logit gradient is summed, then one Adam
/// step is taken; the step is not scaled by $\kappa$ because the optimiser's
/// own second moment absorbs the gradient's scale.
fn spu_fit(
    student: &mut SoftmaxStudent,
    x: &[Vec<f64>],
    counts: &[Vec<f64>],
    p_prior: &[Vec<f64>],
    kappa: f64,
    epochs: usize,
    lr: f64,
) {
    let dim = student.features();
    let classes = student.classes();
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut mw = vec![0.0f64; classes * dim];
    let mut vw = vec![0.0f64; classes * dim];
    let mut mb = vec![0.0f64; classes];
    let mut vb = vec![0.0f64; classes];
    for t in 1..=epochs {
        let mut gw = vec![0.0f64; classes * dim];
        let mut gb = vec![0.0f64; classes];
        for (xi, (n, pp)) in x.iter().zip(counts.iter().zip(p_prior)) {
            let q = student.probs(xi).expect("student probs");
            let g = spu_logit_grad(n, pp, &q, kappa);
            for c in 0..classes {
                gb[c] += g[c];
                for f in 0..dim {
                    gw[c * dim + f] += g[c] * xi[f];
                }
            }
        }
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        for i in 0..classes * dim {
            mw[i] = b1 * mw[i] + (1.0 - b1) * gw[i];
            vw[i] = b2 * vw[i] + (1.0 - b2) * gw[i] * gw[i];
            student.weights[i] -= lr * (mw[i] / bc1) / ((vw[i] / bc2).sqrt() + eps);
        }
        for i in 0..classes {
            mb[i] = b1 * mb[i] + (1.0 - b1) * gb[i];
            vb[i] = b2 * vb[i] + (1.0 - b2) * gb[i] * gb[i];
            student.bias[i] -= lr * (mb[i] / bc1) / ((vb[i] / bc2).sqrt() + eps);
        }
    }
}

fn append_log(path: &str, value: &serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{value}")?;
    Ok(())
}

/// G5: a synthetic world whose $x$ repeat, so the Dirichlet posterior mean is
/// realizable by one linear readout and the exact references are enumerable.
fn synthetic_g5(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    const DIM: usize = 6;
    const CLASSES: usize = 4;
    // Six linearly independent inputs (scaled standard basis + one mixed row).
    let xs: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        vec![0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
    ];
    // Fit labels: repeated rows with fixed class patterns per x; the members must
    // disagree at every x for the mixture to be non-trivial.
    let fit_counts: Vec<[u32; CLASSES]> = vec![
        [4, 2, 2, 2],
        [2, 4, 2, 2],
        [2, 2, 4, 2],
        [2, 2, 2, 4],
        [3, 3, 3, 1],
        [1, 3, 3, 3],
    ];
    let mut fit_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
    for (x, counts) in xs.iter().zip(&fit_counts) {
        for (c, &n) in counts.iter().enumerate() {
            for _ in 0..n {
                fit_rows.push((x.iter().map(|v| *v as f32).collect(), c as u32, false));
            }
        }
    }
    // Test side: the same six inputs, one row each, so from_rows is valid.
    let mut test_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
    for x in &xs {
        test_rows.push((x.iter().map(|v| *v as f32).collect(), 0, true));
    }
    let mut train = fit_rows.clone();
    train.extend(test_rows.clone());
    let table = EmbeddingTable::from_rows(DIM, CLASSES, &train)?;
    let (fit, cal, _) = table.calibration_split(2, 77, 0.0)?;

    // Members: three full heads on the fit rows, seeded differently.
    let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN_SMALL, LossKind::Nll)?;
    let member_thetas: Vec<Vec<f32>> = [11u64, 22, 33]
        .iter()
        .map(|&s| {
            let mut theta = init_flat(head.flat_size(), 0.5, s);
            let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
            let (mut m, mut v) = (vec![0.0f64; theta.len()], vec![0.0f64; theta.len()]);
            for t in 1..=120 {
                let t_theta = Tensor::from_vec(theta.clone(), theta.len(), &dev()).expect("theta");
                let Some(grad) = head.mean_grad_with(&t_theta, NormGrad::Exact) else {
                    break;
                };
                let g = grad.to_vec1::<f32>().expect("g");
                let bc1 = 1.0 - b1.powi(t as i32);
                let bc2 = 1.0 - b2.powi(t as i32);
                for i in 0..theta.len() {
                    let gi = f64::from(g[i]);
                    m[i] = b1 * m[i] + (1.0 - b1) * gi;
                    v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                    theta[i] = (f64::from(theta[i])
                        - 0.05 * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps))
                        as f32;
                }
            }
            theta
        })
        .collect();
    let x_fit = fit.x(Split::Train);
    let y_fit = fit.y(Split::Train);
    let n_fit = y_fit.len();
    let x_cal = cal.x(Split::Train);
    let y_cal = cal.y(Split::Train);
    let n_cal = y_cal.len();
    let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
        member_thetas
            .iter()
            .map(|t| head.proba_rows(t, x, rows).expect("member"))
            .collect()
    };
    let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(x_cal, n_cal).iter().map(|p| logp(p)).collect();
    let y_cal_usize: Vec<usize> = y_cal.iter().map(|&y| y as usize).collect();
    let seeds = vec![11u64, 22, 33];
    let mut prior = EnsemblePrior::new("synthetic-g5", seeds.clone(), EPSILON)?;
    prior.fit_temperatures(&cal_logp, &y_cal_usize)?;
    let predictive = |lp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
        let rows = lp[0].len();
        (0..rows)
            .map(|r| {
                let z: Vec<Vec<f64>> = lp.iter().map(|m| m[r].clone()).collect();
                prior.predictive_from_logits(&z).expect("predictive")
            })
            .collect()
    };
    let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(x_fit, n_fit).iter().map(|p| logp(p)).collect();
    let p_prior_fit = predictive(&fit_logp);
    let data: Vec<(Vec<f64>, Vec<f64>)> = (0..n_fit)
        .map(|r| {
            let x: Vec<f64> = x_fit[r * DIM..(r + 1) * DIM]
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            (x, p_prior_fit[r].clone())
        })
        .collect();
    let mut student = fit_softmax_student(DIM, CLASSES, &data, 300, 0.2)?.student;

    // D_new: new counts per input, disjoint from the fit counts, 40 rows each.
    let new_counts: Vec<[u32; CLASSES]> = vec![
        [30, 4, 3, 3],
        [3, 30, 4, 4],
        [4, 3, 30, 3],
        [3, 4, 3, 30],
        [20, 20, 5, 5],
        [5, 20, 20, 5],
    ];
    let mut dnew_x: Vec<f32> = Vec::new();
    let mut dnew_y: Vec<u32> = Vec::new();
    for (x, counts) in xs.iter().zip(&new_counts) {
        for (c, &n) in counts.iter().enumerate() {
            for _ in 0..n {
                dnew_x.extend(x.iter().map(|v| *v as f32));
                dnew_y.push(c as u32);
            }
        }
    }
    let x_new: Vec<Vec<f64>> = dnew_x
        .chunks(DIM)
        .map(|c| c.iter().map(|v| f64::from(*v)).collect())
        .collect();
    let n_new = dnew_y.len();
    let new_probs = member_probs(&dnew_x, n_new);
    let new_logp: Vec<Vec<Vec<f64>>> = new_probs.iter().map(|p| logp(p)).collect();
    let p_prior_new = predictive(&new_logp);
    let cal_members: Vec<Vec<Vec<f64>>> = (0..seeds.len())
        .map(|m| {
            new_logp[m]
                .iter()
                .map(|z| temperature_probs(z, prior.temperatures()[m]).expect("calibrated"))
                .collect()
        })
        .collect();
    // Per-input counts: group the new rows by the six distinct inputs.
    let mut per_input_counts: Vec<Vec<f64>> = Vec::new();
    let mut per_input_prior: Vec<Vec<f64>> = Vec::new();
    for i in 0..xs.len() {
        let mut c = vec![0.0; CLASSES];
        let mut start = 0usize;
        for j in 0..xs.len() {
            if j < i {
                start += new_counts[j].iter().sum::<u32>() as usize;
            }
        }
        let n_rows = new_counts[i].iter().sum::<u32>() as usize;
        for r in start..start + n_rows {
            c[dnew_y[r] as usize] += 1.0;
        }
        per_input_counts.push(c);
        per_input_prior.push(p_prior_new[start].clone());
    }
    let w_uniform = vec![1.0 / seeds.len() as f64; seeds.len()];
    let w_post = member_weights(
        &w_uniform,
        &cal_members,
        &per_input_counts_flat(&per_input_counts, &new_counts),
    );
    let mut q_dir_n = Vec::new();
    let mut q_exact_n = Vec::new();
    let mut q_ent_n = Vec::new();
    let mut row = 0usize;
    for i in 0..xs.len() {
        let n = new_counts[i].iter().sum::<u32>() as usize;
        let qd = q_dir(&per_input_counts[i], &per_input_prior[i], 10.0);
        let qe = q_ent(&per_input_counts[i], &per_input_prior[i], 1.0);
        // q_exact uses the shared member weights on this input's rows; all rows
        // of one input share the same calibrated members, so one row suffices.
        let refs: Vec<&[f64]> = cal_members.iter().map(|m| m[row].as_slice()).collect();
        let qx = q_exact(&refs, &w_post);
        for _ in 0..n {
            q_dir_n.push(qd.clone());
            q_ent_n.push(qe.clone());
            q_exact_n.push(qx.clone());
        }
        row += n;
    }

    // SPU on D_new, kappa=10, gradient-scaled step.
    let kappa = 10.0;
    let counts_rows: Vec<Vec<f64>> = dnew_y
        .iter()
        .map(|&y| counts(&[y as usize], CLASSES))
        .collect();
    let loss_at = |s: &SoftmaxStudent| -> f64 {
        (0..n_new)
            .map(|r| {
                spu_loss(
                    &counts_rows[r],
                    &p_prior_new[r],
                    &s.probs(&x_new[r]).expect("q"),
                    kappa,
                )
            })
            .sum::<f64>()
    };
    let loss_before = loss_at(&student);
    // Batch the objective by distinct input: the rows repeat, and the aggregate
    // gradient is exactly the per-row one (the shared-q reduction).
    let xs_f64: Vec<Vec<f64>> = xs.clone();
    spu_fit(
        &mut student,
        &xs_f64,
        &per_input_counts,
        &per_input_prior,
        kappa,
        2000,
        0.05,
    );
    let updated: Vec<Vec<f64>> = x_new
        .iter()
        .map(|x| student.probs(x).expect("student"))
        .collect();
    println!(
        "  synthetic SPU: L_SPU {loss_before:.3} -> {:.3}",
        loss_at(&student)
    );
    let tv_dir = mean_tv(&updated, &q_dir_n);
    let tv_exact = mean_tv(&updated, &q_exact_n);
    let tv_ent = mean_tv(&updated, &q_ent_n);
    let tv_dir_ent = mean_tv(&q_dir_n, &q_ent_n);
    let tv_dir_exact = mean_tv(&q_dir_n, &q_exact_n);
    println!(
        "\n## G5 synthetic repeated-x world (DIM={DIM}, {CLASSES} classes, {n_new} D_new rows)"
    );
    println!(
        "TV(updated, q_dir) {tv_dir:.4} | TV(updated, q_exact) {tv_exact:.4} | TV(updated, q_ent) {tv_ent:.4} | TV(q_dir, q_ent) {tv_dir_ent:.4} | TV(q_dir, q_exact) {tv_dir_exact:.4}"
    );
    let pass = tv_dir <= G5_TV_TOL;
    println!(
        "G5: TV to q_dir {tv_dir:.4} (tol {G5_TV_TOL}) -> {}",
        if pass { "PASS" } else { "FAIL" }
    );
    append_log(
        path,
        &json!({
            "row": "G5", "tv_dir": tv_dir, "tv_exact": tv_exact, "tv_ent": tv_ent,
            "tv_dir_ent": tv_dir_ent, "tv_dir_exact": tv_dir_exact,
            "tol": G5_TV_TOL, "pass": pass, "n_new": n_new,
        }),
    )?;
    Ok(())
}

const HIDDEN_SMALL: [usize; 1] = [8];

/// The flat per-row count vector for `member_weights` (one entry per D_new row).
fn per_input_counts_flat(per_input: &[Vec<f64>], new_counts: &[[u32; 4]]) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for (i, c) in per_input.iter().enumerate() {
        for _ in 0..new_counts[i].iter().sum::<u32>() {
            out.push(c.clone());
        }
    }
    out
}

// ── G3b(f) and QAT-lite: the same served budget for every arm ────────────

const SERVING_BITS: u8 = 4;
const SERVING_BLOCK: usize = 32;
const STUDENT_STEPS: usize = 200;
const SERVING_LR: f64 = 0.02;
const QAT_STEPS: usize = 200;
const QAT_LR: f64 = 0.01;
const MAX_STUDENT_H: usize = 64;

fn softmax_f64(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn student_size(din: usize, h: usize, classes: usize) -> usize {
    din * h + h + h * classes + classes
}

/// Served bytes of the student at `bits` per weight, biases fp32.
fn student_bytes(din: usize, h: usize, classes: usize, bits: f64) -> f64 {
    let weights = din * h + h * classes;
    let biases = h + classes;
    (weights as f64 * bits / 8.0).ceil() + 4.0 * biases as f64
}

/// Served bytes of one **factorized** adapter (`din×r` and `r×hid` at `bits`)
/// plus its fp32 readout. The frozen base is shared by every arm and is counted
/// once for all of them, so it is not part of this contrast.
fn adapter_bytes(din: usize, r: usize, hid: usize, classes: usize, bits: f64) -> f64 {
    let weights = din * r + r * hid;
    let readout = hid * classes + classes;
    (weights as f64 * bits / 8.0).ceil() + 4.0 * readout as f64
}

fn student_logits(
    theta: &[f32],
    x: &[f32],
    rows: usize,
    din: usize,
    h: usize,
    classes: usize,
) -> Vec<Vec<f64>> {
    let w1 = &theta[..din * h];
    let b1 = &theta[din * h..din * h + h];
    let at = din * h + h;
    let w2 = &theta[at..at + h * classes];
    let b2 = &theta[at + h * classes..];
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let xr = &x[r * din..(r + 1) * din];
        let mut a = vec![0.0f64; h];
        for j in 0..h {
            let mut s = f64::from(b1[j]);
            for i in 0..din {
                s += f64::from(xr[i]) * f64::from(w1[i * h + j]);
            }
            a[j] = s.tanh();
        }
        let mut z = vec![0.0f64; classes];
        for c in 0..classes {
            let mut s = f64::from(b2[c]);
            for j in 0..h {
                s += a[j] * f64::from(w2[j * classes + c]);
            }
            z[c] = s;
        }
        out.push(z);
    }
    out
}

/// Straight-through quantizer for the student: weights on the grid, biases
/// fp32. The backward pass uses the same analytic gradient at the quantized
/// weights, which **is** the identity-Jacobian straight-through estimator.
fn quantize_student(
    theta: &[f32],
    din: usize,
    h: usize,
    classes: usize,
    spec: QuantSpec,
) -> Vec<f32> {
    let mut out = theta.to_vec();
    let w1_len = din * h;
    let at = w1_len + h;
    let w2_len = h * classes;
    out[..w1_len].copy_from_slice(&quantize(&theta[..w1_len], spec).values);
    out[at..at + w2_len].copy_from_slice(&quantize(&theta[at..at + w2_len], spec).values);
    out
}

/// Analytic gradient of the soft-target cross-entropy at `theta` (fixed
/// weights), in the flat layout `[W1, b1, W2, b2]`.
fn student_grads(
    theta: &[f32],
    x: &[f32],
    targets: &[Vec<f64>],
    rows: usize,
    din: usize,
    h: usize,
    classes: usize,
) -> Vec<f64> {
    let w1 = &theta[..din * h];
    let b1 = &theta[din * h..din * h + h];
    let at = din * h + h;
    let w2 = &theta[at..at + h * classes];
    let b2 = &theta[at + h * classes..];
    let mut a_all = vec![0.0f64; rows * h];
    let mut p_all = vec![0.0f64; rows * classes];
    for r in 0..rows {
        let xr = &x[r * din..(r + 1) * din];
        let mut a = vec![0.0f64; h];
        for j in 0..h {
            let mut s = f64::from(b1[j]);
            for i in 0..din {
                s += f64::from(xr[i]) * f64::from(w1[i * h + j]);
            }
            a[j] = s.tanh();
        }
        let mut z = vec![0.0f64; classes];
        for c in 0..classes {
            let mut s = f64::from(b2[c]);
            for j in 0..h {
                s += a[j] * f64::from(w2[j * classes + c]);
            }
            z[c] = s;
        }
        let p = softmax_f64(&z);
        a_all[r * h..(r + 1) * h].copy_from_slice(&a);
        p_all[r * classes..(r + 1) * classes].copy_from_slice(&p);
    }
    let mut g = vec![0.0f64; student_size(din, h, classes)];
    let inv_rows = 1.0 / rows as f64;
    let mut dz2 = vec![0.0f64; rows * classes];
    for r in 0..rows {
        for c in 0..classes {
            dz2[r * classes + c] = (p_all[r * classes + c] - targets[r][c]) * inv_rows;
        }
    }
    // gW2, gb2
    for j in 0..h {
        for c in 0..classes {
            let mut s = 0.0;
            for r in 0..rows {
                s += dz2[r * classes + c] * a_all[r * h + j];
            }
            g[at + j * classes + c] = s;
        }
    }
    for c in 0..classes {
        g[at + h * classes + c] = (0..rows).map(|r| dz2[r * classes + c]).sum();
    }
    // gW1, gb1 through the tanh
    let mut dz1 = vec![0.0f64; rows * h];
    for r in 0..rows {
        for j in 0..h {
            let mut da = 0.0;
            for c in 0..classes {
                da += dz2[r * classes + c] * f64::from(w2[j * classes + c]);
            }
            let a = a_all[r * h + j];
            dz1[r * h + j] = da * (1.0 - a * a);
        }
    }
    for i in 0..din {
        for j in 0..h {
            let mut s = 0.0;
            for r in 0..rows {
                s += f64::from(x[r * din + i]) * dz1[r * h + j];
            }
            g[i * h + j] = s;
        }
    }
    for j in 0..h {
        g[din * h + j] = (0..rows).map(|r| dz1[r * h + j]).sum();
    }
    g
}

/// Distil a width-`h` student on the mixture's soft targets. With `quant`, the
/// forward pass uses the quantized weights each step and the shadow weights
/// take the straight-through gradient — QAT-lite (plan item 9).
#[allow(clippy::too_many_arguments)]
fn train_student(
    x: &[f32],
    targets: &[Vec<f64>],
    rows: usize,
    din: usize,
    h: usize,
    classes: usize,
    steps: usize,
    lr: f64,
    seed: u64,
    quant: Option<QuantSpec>,
) -> Vec<f32> {
    let n = student_size(din, h, classes);
    let mut theta: Vec<f64> = to_f64(&init_flat(n, INIT_STD, seed));
    let mut adam = Adam::new(n);
    for _ in 0..steps {
        let fwd: Vec<f32> = match quant {
            Some(spec) => quantize_student(&to_f32(&theta), din, h, classes, spec),
            None => to_f32(&theta),
        };
        let g = student_grads(&fwd, x, targets, rows, din, h, classes);
        adam.step(&mut theta, &g, lr);
    }
    to_f32(&theta)
}

/// The served artifact of a trained student.
fn served_student(
    theta: &[f32],
    din: usize,
    h: usize,
    classes: usize,
    quant: Option<QuantSpec>,
) -> Vec<f32> {
    match quant {
        Some(spec) => quantize_student(theta, din, h, classes, spec),
        None => theta.to_vec(),
    }
}

/// Temperature that minimises calibration-row NLL; clipped to `[0.5, 5]` as the
/// plan declares.
fn fit_temperature_logits(logits: &[Vec<f64>], y: &[u32]) -> f64 {
    fit_temperature_logits_floor(logits, y, 0.5)
}

/// The same fit with a declared lower clip bound: Stage 6's G3d arm uses `0.2`.
fn fit_temperature_logits_floor(logits: &[Vec<f64>], y: &[u32], floor: f64) -> f64 {
    let steps = ((5.0 - floor) / 0.05).round() as usize;
    let mut best = (f64::INFINITY, floor);
    for i in 0..=steps {
        let t = floor + i as f64 * 0.05;
        let nll: f64 = logits
            .iter()
            .zip(y)
            .map(|(z, &t_y)| {
                let p = softmax_f64(&z.iter().map(|v| v / t).collect::<Vec<_>>());
                -p[t_y as usize].max(1e-12).ln()
            })
            .sum::<f64>()
            / y.len() as f64;
        if nll < best.0 {
            best = (nll, t);
        }
    }
    best.1
}

/// Quantized rank-`r` factors of `delta`: SVD, keep `r` components, quantize
/// each factor on the block grid, and rebuild the product.
fn quantized_delta(delta: &DMatrix<f64>, r: usize, spec: QuantSpec) -> DMatrix<f64> {
    let svd = delta.clone().svd(true, true);
    let u = svd.u.as_ref().expect("svd u");
    let vt = svd.v_t.as_ref().expect("svd v_t");
    let rr = r.min(svd.singular_values.len()).max(1);
    let mut a = vec![0.0f32; delta.nrows() * rr];
    let mut b = vec![0.0f32; rr * delta.ncols()];
    for j in 0..rr {
        let s = svd.singular_values[j];
        for i in 0..delta.nrows() {
            a[i * rr + j] = u[(i, j)] as f32;
        }
        for k in 0..delta.ncols() {
            b[j * delta.ncols() + k] = (s * vt[(j, k)]) as f32;
        }
    }
    let qa = quantize(&a, spec).values;
    let qb = quantize(&b, spec).values;
    let mut m = DMatrix::zeros(delta.nrows(), delta.ncols());
    for i in 0..delta.nrows() {
        for k in 0..delta.ncols() {
            let mut acc = 0.0f64;
            for j in 0..rr {
                acc += f64::from(qa[i * rr + j]) * f64::from(qb[j * delta.ncols() + k]);
            }
            m[(i, k)] = acc;
        }
    }
    m
}

/// Gate G3b(f), plan item 9: every arm gets the same served budget, by
/// sizing the student (hidden width) and the single member (adapter rank) to
/// the b-bit ensemble's bytes. QAT-lite is the student's declared comparator.
fn g3bf_qat(
    path: &str,
    scenarios: &[(
        &str,
        &EmbeddingTable,
        &EmbeddingTable,
        &[f32],
        &[u32],
        Vec<(&str, &[f32], &[u32])>,
    )],
) -> Result<(), Box<dyn std::error::Error>> {
    let spec = QuantSpec::new(SERVING_BITS, SERVING_BLOCK);
    // (scenario, eval, arm) -> per-family (nll, ece, bytes)
    let mut table: Vec<(String, String, String, Vec<(f64, f64, f64)>)> = Vec::new();

    for (scenario, fit, cal, _, _, evals) in scenarios {
        let dim = fit.dim();
        let classes = fit.classes();
        let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll)?;
        let base = Base::from_flat(
            &train_base(&head, head.flat_size(), BASE_SEED),
            &head.layers(),
        );
        let (fit_x, fit_y) = (fit.x(Split::Train), fit.y(Split::Train));
        let n_fit = fit_y.len();
        let (cal_x, cal_y) = (cal.x(Split::Train), cal.y(Split::Train));
        let n_cal = cal_y.len();
        let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| k).collect();

        // Byte budget from the predeclared adapter shape, not from any result.
        let ens_bytes =
            MEMBERS as f64 * adapter_bytes(dim, RANK, base.hid, classes, SERVING_BITS as f64);
        let h_fp = (1..=MAX_STUDENT_H)
            .filter(|&h| student_bytes(dim, h, classes, 32.0) <= ens_bytes)
            .next_back()
            .unwrap_or(1);
        let h_b = (1..=MAX_STUDENT_H)
            .filter(|&h| student_bytes(dim, h, classes, SERVING_BITS as f64) <= ens_bytes)
            .next_back()
            .unwrap_or(1);
        let r1 = (1..=base.hid)
            .filter(|&r| adapter_bytes(dim, r, base.hid, classes, SERVING_BITS as f64) <= ens_bytes)
            .next_back()
            .unwrap_or(1);

        for &family in &FAMILIES {
            let member_seeds: Vec<u64> = seeds.iter().map(|&k| family + 11 * k).collect();
            let l0: Vec<Member> = member_seeds
                .iter()
                .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, None))
                .collect();
            let mut by_phi: Vec<usize> = (0..l0.len()).collect();
            by_phi.sort_by(|&a, &b| {
                l0[a]
                    .phi
                    .partial_cmp(&l0[b].phi)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut spreads = Vec::new();
            for i in 0..l0.len() {
                for j in (i + 1)..l0.len() {
                    spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
                }
            }
            let hh = (ETA * median(spreads)).max(1e-12);
            let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
            let lam = LAM_FRAC * phi_bar0;
            let buffer: Vec<DMatrix<f64>> = by_phi
                .iter()
                .take(BUFFER_K)
                .map(|&i| l0[i].delta.clone())
                .collect();
            let members: Vec<Member> = member_seeds
                .iter()
                .map(|&s| {
                    train_member(
                        s,
                        &base,
                        fit_x,
                        fit_y,
                        n_fit,
                        Some((buffer.as_slice(), hh, lam)),
                    )
                })
                .collect();

            // Distillation target: the fp32 calibrated mixture on the fit rows.
            let cal_logp: Vec<Vec<Vec<f64>>> = members
                .iter()
                .map(|m| logp(&probs_and_hidden(m, &base, cal_x, n_cal)))
                .collect();
            let y_cal: Vec<usize> = cal_y.iter().map(|&y| y as usize).collect();
            let mut prior = EnsemblePrior::new(
                format!("{scenario}-f{family}"),
                member_seeds.clone(),
                EPSILON,
            )?;
            prior.fit_temperatures(&cal_logp, &y_cal)?;
            let fit_logp: Vec<Vec<Vec<f64>>> = members
                .iter()
                .map(|m| logp(&probs_and_hidden(m, &base, fit_x, n_fit)))
                .collect();
            let targets: Vec<Vec<f64>> = (0..n_fit)
                .map(|r| {
                    let z: Vec<Vec<f64>> = fit_logp.iter().map(|m| m[r].clone()).collect();
                    prior.predictive_from_logits(&z).expect("prior predictive")
                })
                .collect();

            // Students: fp32 at its budget width, and the b-bit pair (PTQ, QAT).
            let theta_fp = train_student(
                fit_x,
                &targets,
                n_fit,
                dim,
                h_fp,
                classes,
                STUDENT_STEPS,
                SERVING_LR,
                family + 7,
                None,
            );
            let theta_b = train_student(
                fit_x,
                &targets,
                n_fit,
                dim,
                h_b,
                classes,
                STUDENT_STEPS,
                SERVING_LR,
                family + 7,
                None,
            );
            let theta_qat = train_student(
                fit_x,
                &targets,
                n_fit,
                dim,
                h_b,
                classes,
                QAT_STEPS,
                QAT_LR,
                family + 7,
                Some(spec),
            );

            for (name, ex, ey) in evals {
                let rows = ey.len();
                // (i) b-bit M-member ensemble, temperatures refit on the
                // quantized calibration logits (plan item 8).
                let q_members: Vec<Member> = members
                    .iter()
                    .map(|m| Member {
                        delta: quantized_delta(&m.delta, RANK, spec),
                        w2: m.w2.clone(),
                        b2: m.b2.clone(),
                        phi: m.phi,
                    })
                    .collect();
                let q_cal: Vec<Vec<Vec<f64>>> = q_members
                    .iter()
                    .map(|m| logp(&probs_and_hidden(m, &base, cal_x, n_cal)))
                    .collect();
                let mut q_prior = EnsemblePrior::new(
                    format!("{scenario}-f{family}-q"),
                    member_seeds.clone(),
                    EPSILON,
                )?;
                q_prior.fit_temperatures(&q_cal, &y_cal)?;
                let q_test: Vec<Vec<Vec<f64>>> = q_members
                    .iter()
                    .map(|m| logp(&probs_and_hidden(m, &base, ex, rows)))
                    .collect();
                let ens_probs: Vec<Vec<f64>> = (0..rows)
                    .map(|r| {
                        let z: Vec<Vec<f64>> = q_test.iter().map(|m| m[r].clone()).collect();
                        q_prior.predictive_from_logits(&z).expect("quantized prior")
                    })
                    .collect();
                let ens = metrics(&ens_probs, ey);

                // (ii) fp32 student at matched bytes.
                let fp_z = student_logits(&theta_fp, ex, rows, dim, h_fp, classes);
                let fp_t = fit_temperature_logits(
                    &student_logits(
                        &served_student(&theta_fp, dim, h_fp, classes, None),
                        cal_x,
                        n_cal,
                        dim,
                        h_fp,
                        classes,
                    ),
                    cal_y,
                );
                let fp_probs: Vec<Vec<f64>> = fp_z
                    .iter()
                    .map(|z| softmax_f64(&z.iter().map(|v| v / fp_t).collect::<Vec<_>>()))
                    .collect();
                let fp = metrics(&fp_probs, ey);

                // (iii) b-bit student, PTQ.
                let b_served = served_student(&theta_b, dim, h_b, classes, Some(spec));
                let b_z = student_logits(&b_served, ex, rows, dim, h_b, classes);
                let b_t = fit_temperature_logits(
                    &student_logits(&b_served, cal_x, n_cal, dim, h_b, classes),
                    cal_y,
                );
                let b_probs: Vec<Vec<f64>> = b_z
                    .iter()
                    .map(|z| softmax_f64(&z.iter().map(|v| v / b_t).collect::<Vec<_>>()))
                    .collect();
                let b_m = metrics(&b_probs, ey);

                // (iv) the same student after QAT-lite.
                let q_served = served_student(&theta_qat, dim, h_b, classes, Some(spec));
                let q_z = student_logits(&q_served, ex, rows, dim, h_b, classes);
                let q_t = fit_temperature_logits(
                    &student_logits(&q_served, cal_x, n_cal, dim, h_b, classes),
                    cal_y,
                );
                let q_probs: Vec<Vec<f64>> = q_z
                    .iter()
                    .map(|z| softmax_f64(&z.iter().map(|v| v / q_t).collect::<Vec<_>>()))
                    .collect();
                let qat = metrics(&q_probs, ey);

                // (v) single member at matched bytes: rank `r1`, b bits.
                let one = Member {
                    delta: quantized_delta(&members[0].delta, r1, spec),
                    w2: members[0].w2.clone(),
                    b2: members[0].b2.clone(),
                    phi: members[0].phi,
                };
                let one_cal = logp(&probs_and_hidden(&one, &base, cal_x, n_cal));
                let one_t = fit_temperature_logits(&one_cal, cal_y);
                let one_z = probs_and_hidden(&one, &base, ex, rows);
                let one_probs: Vec<Vec<f64>> = one_z
                    .iter()
                    .map(|z| softmax_f64(&z.iter().map(|v| v / one_t).collect::<Vec<_>>()))
                    .collect();
                let single = metrics(&one_probs, ey);

                let arms: Vec<(&str, &Metrics, f64)> = vec![
                    ("ensemble_b4", &ens, ens_bytes),
                    ("student_fp32", &fp, student_bytes(dim, h_fp, classes, 32.0)),
                    (
                        "student_b4_ptq",
                        &b_m,
                        student_bytes(dim, h_b, classes, SERVING_BITS as f64),
                    ),
                    (
                        "student_b4_qat",
                        &qat,
                        student_bytes(dim, h_b, classes, SERVING_BITS as f64),
                    ),
                    (
                        "single_b4",
                        &single,
                        adapter_bytes(dim, r1, base.hid, classes, SERVING_BITS as f64),
                    ),
                ];
                let mut best = (f64::INFINITY, "");
                for (arm, m, bytes) in &arms {
                    println!(
                        "G3b(f) {scenario}/{name} f{family} {arm}: NLL {:.4} ECE {:.4} bytes {:.0}",
                        m.nll, m.ece, bytes
                    );
                    append_log(
                        path,
                        &json!({"row": "G3BF", "scenario": scenario, "eval": name,
                                "family": family, "arm": arm, "nll": m.nll, "ece": m.ece,
                                "bytes": bytes, "h_fp32": h_fp, "h_b4": h_b, "r_single": r1}),
                    )?;
                    if m.nll < best.0 {
                        best = (m.nll, arm);
                    }
                    let key = (scenario.to_string(), name.to_string(), arm.to_string());
                    match table
                        .iter_mut()
                        .find(|(s, e, a, _)| *s == key.0 && *e == key.1 && *a == key.2)
                    {
                        Some((_, _, _, v)) => v.push((m.nll, m.ece, *bytes)),
                        None => table.push((key.0, key.1, key.2, vec![(m.nll, m.ece, *bytes)])),
                    }
                }
                println!(
                    "G3b(f) {scenario}/{name} f{family}: lowest NLL is {} ({:.4})",
                    best.1, best.0
                );
            }
        }
    }

    // Family-clustered verdict per scenario and eval split.
    println!("\n# G3b(f): ensemble vs fp32 student at matched bytes");
    for (scenario, eval, arm, v) in &table {
        if arm != "ensemble_b4" && arm != "student_fp32" {
            continue;
        }
        let (m, s) = family_stats(&v.iter().map(|x| x.0).collect::<Vec<_>>());
        let (me, se) = family_stats(&v.iter().map(|x| x.1).collect::<Vec<_>>());
        println!("G3b(f) {scenario}/{eval} {arm}: NLL {m:.4} +- {s:.4}, ECE {me:.4} +- {se:.4}");
    }
    let mut seen: Vec<(String, String)> = Vec::new();
    for (scenario, eval, ..) in &table {
        let key = (scenario.to_string(), eval.to_string());
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let get = |arm: &str| -> Option<&Vec<(f64, f64, f64)>> {
            table
                .iter()
                .find(|(s, e, a, _)| s == scenario && e == eval && a == arm)
                .map(|(_, _, _, v)| v)
        };
        let (Some(ens), Some(fp), Some(b), Some(qat), Some(one)) = (
            get("ensemble_b4"),
            get("student_fp32"),
            get("student_b4_ptq"),
            get("student_b4_qat"),
            get("single_b4"),
        ) else {
            continue;
        };
        let d: Vec<f64> = ens.iter().zip(fp).map(|(a, b)| a.0 - b.0).collect();
        let (md, sd) = family_stats(&d);
        let de: Vec<f64> = ens.iter().zip(fp).map(|(a, b)| a.1 - b.1).collect();
        let (mde, sde) = family_stats(&de);
        let dq: Vec<f64> = qat.iter().zip(b).map(|(a, b)| a.0 - b.0).collect();
        let (mq, sq) = family_stats(&dq);
        let arms = [
            ("ensemble_b4", ens),
            ("student_fp32", fp),
            ("student_b4_ptq", b),
            ("student_b4_qat", qat),
            ("single_b4", one),
        ];
        let mut best = (f64::INFINITY, "");
        for (name, v) in arms {
            let (m, _) = family_stats(&v.iter().map(|x| x.0).collect::<Vec<_>>());
            if m < best.0 {
                best = (m, name);
            }
        }
        let pass = md <= 0.0;
        println!(
            "G3b(f) {scenario}/{eval}: ensemble-fp32 student dNLL {md:+.4} +- {sd:.4}, dECE {mde:+.4} +- {sde:.4}; QAT-PTQ dNLL {mq:+.4} +- {sq:.4}; deploy {} ({:.4}) -> {}",
            best.1,
            best.0,
            if pass {
                "ensemble not worse"
            } else {
                "student is the deployment artifact"
            }
        );
        append_log(
            path,
            &json!({"row": "G3BF_VERDICT", "scenario": scenario, "eval": eval,
                    "d_nll": md, "se_nll": sd, "d_ece": mde, "se_ece": sde,
                    "qat_minus_ptq": mq, "se_qat": sq, "deploy": best.1,
                    "deploy_nll": best.0, "ensemble_not_worse": pass,
                    "bytes_ens": ens[0].2, "bytes_student_fp": fp[0].2,
                    "bytes_student_b4": b[0].2, "bytes_single": one[0].2}),
        )?;
    }
    Ok(())
}

/// The two declared grid points the Stage 2–4 campaign left unrun: $M=100$ on
/// the same cheap adapter family and the $\epsilon$ cells. **Predeclared before
/// this run**: member seeds stay `family+11k`, so the $M=3$ and $M=10$ subsets
/// are nested prefixes of the $M=100$ roster (not new draws), the penalty arm
/// keeps $r=4$, $K=3$, $\eta=1$, $\lambda=0.03\bar\Phi_0$ with the buffer and
/// $\bar\Phi_0$ taken from the same $M$ subset, and
/// $\epsilon\in\{0,10^{-3},10^{-2}\}$ is evaluated at the predeclared $M=10$ arm.
/// $M=100$ is the plan's external-budget grid point on this fixture scale; it
/// is not the T2 (`Qwen3`) tier.
const M_GRID: [usize; 3] = [3, 10, 100];
const EPS_GRID: [f64; 3] = [0.0, 1e-3, 1e-2];

/// The two declared scenarios with owned tables and evals, so this arm reuses
/// the campaign's own `carve`/`rows_where`. The splits are identical to
/// `main`'s by construction.
#[allow(clippy::type_complexity)]
fn campaign_data() -> Result<
    Vec<(
        String,
        EmbeddingTable,
        EmbeddingTable,
        Vec<f32>,
        Vec<u32>,
        Vec<(String, Vec<f32>, Vec<u32>)>,
    )>,
    Box<dyn std::error::Error>,
> {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let dim = table.dim();
    let classes = table.classes();

    let (id_fit, id_cal, id_new_x, id_new_y) = carve(&table, |_| true, dim, classes)?;
    let (id_test_x, id_test_y) = rows_where(&table, Split::Test, |_| true, dim);

    let mut pool_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
    for split in [Split::Train, Split::Test] {
        let x = table.x(split);
        let y = table.y(split);
        for (i, &label) in y.iter().enumerate() {
            if label != HELD_OUT {
                pool_rows.push((
                    x[i * dim..(i + 1) * dim].to_vec(),
                    label,
                    split == Split::Test,
                ));
            }
        }
    }
    let hold_pool = EmbeddingTable::from_rows(dim, classes, &pool_rows)?;
    let (hold_fit, hold_cal, hold_new_x, hold_new_y) =
        carve(&hold_pool, |y| y != HELD_OUT, dim, classes)?;
    let (hold_id_x, hold_id_y) = rows_where(&table, Split::Test, |y| y != HELD_OUT, dim);
    let mut ood_x = Vec::new();
    let mut ood_y = Vec::new();
    for split in [Split::Train, Split::Test] {
        let (x, y) = rows_where(&table, split, |label| label == HELD_OUT, dim);
        ood_x.extend(x);
        ood_y.extend(y);
    }

    Ok(vec![
        (
            "ID".to_string(),
            id_fit,
            id_cal,
            id_new_x,
            id_new_y,
            vec![("test".to_string(), id_test_x, id_test_y)],
        ),
        (
            "HOLDOUT".to_string(),
            hold_fit,
            hold_cal,
            hold_new_x,
            hold_new_y,
            vec![
                ("id".to_string(), hold_id_x, hold_id_y),
                ("ood".to_string(), ood_x, ood_y),
            ],
        ),
    ])
}

/// Equal-weight probability mean of member logits, smoothed by the prior's
/// own $\epsilon$ (the plan's sole active combination rule).
fn mixture(prior: &EnsemblePrior, logits: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let rows = logits[0].len();
    (0..rows)
        .map(|r| {
            let z: Vec<Vec<f64>> = logits.iter().map(|m| m[r].clone()).collect();
            prior.predictive_from_logits(&z).expect("prior predictive")
        })
        .collect()
}

/// Mean fraction of fit rows on which two members pick the same argmax — the
/// G2 mechanism statistic, copied from the Stage 0–1 driver so both arms use
/// one definition.
fn mean_pairwise_agreement(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..member_probs.len() {
        for j in (i + 1)..member_probs.len() {
            let agree = member_probs[i]
                .iter()
                .zip(&member_probs[j])
                .filter(|(a, b)| {
                    let argmax = |p: &Vec<f64>| {
                        p.iter()
                            .enumerate()
                            .max_by(|x, y| {
                                x.1.partial_cmp(y.1).unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .map(|(i, _)| i)
                            .unwrap_or(0)
                    };
                    argmax(a) == argmax(b)
                })
                .count() as f64
                / member_probs[i].len() as f64;
            sum += agree;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

/// Argmax accuracy of each member on given rows — Stage 6's G2c retention test.
fn fit_accuracy(members: &[Member], base: &Base, x: &[f32], y: &[u32], rows: usize) -> Vec<f64> {
    members
        .iter()
        .map(|m| {
            let p = probs_and_hidden(m, base, x, rows);
            let hits = p
                .iter()
                .zip(y)
                .filter(|&(pr, &t)| {
                    pr.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i as u32 == t)
                        .unwrap_or(false)
                })
                .count() as f64;
            hits / rows.max(1) as f64
        })
        .collect()
}

fn eff_rank_of(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let flat: Vec<Vec<f64>> = member_probs
        .iter()
        .map(|p| p.iter().flatten().copied().collect())
        .collect();
    effective_rank(&flat).unwrap_or(f64::NAN)
}

/// The $M$ marginal-value curve and the $\epsilon$ grid. Row kinds:
/// `EPS_GRID` (every $(M,\epsilon,\text{split})$ cell, penalised arm and the
/// paired $\lambda=0$ control) and `M_CURVE` ($\epsilon=0.01$, with the G2
/// mechanism statistics).
fn m_eps_curve(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    // (scenario, M, split, family, penalised NLL, lambda=0 NLL)
    let mut paired: Vec<(String, usize, String, u64, f64, f64)> = Vec::new();
    // (scenario, M, split, family, eps, NLL)
    let mut eps_nll: Vec<(String, usize, String, u64, f64, f64)> = Vec::new();

    for (scenario, fit, cal, _nx, _ny, evals) in campaign_data()? {
        let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, LossKind::Nll)?;
        let base = Base::from_flat(
            &train_base(&head, head.flat_size(), BASE_SEED),
            &head.layers(),
        );
        let (fit_x, fit_y) = (fit.x(Split::Train), fit.y(Split::Train));
        let n_fit = fit_y.len();
        let (cal_x, cal_y) = (cal.x(Split::Train), cal.y(Split::Train));
        let n_cal = cal_y.len();
        let y_cal: Vec<usize> = cal_y.iter().map(|&y| y as usize).collect();
        println!("\n# M curve / eps grid — {scenario}");

        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..M_GRID[2] as u64).map(|k| family + 11 * k).collect();
            // The lambda=0 pool is trained once; each M arm is its prefix.
            let l0_pool: Vec<Member> = seeds
                .iter()
                .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, None))
                .collect();

            for &m in &M_GRID {
                let l0 = &l0_pool[..m];
                let mut by_phi: Vec<usize> = (0..m).collect();
                by_phi.sort_by(|&a, &b| {
                    l0[a]
                        .phi
                        .partial_cmp(&l0[b].phi)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut spreads = Vec::new();
                for i in 0..m {
                    for j in (i + 1)..m {
                        spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
                    }
                }
                let h = (ETA * median(spreads)).max(1e-12);
                let phi_bar0 = l0.iter().map(|x| x.phi).sum::<f64>() / m as f64;
                let lam = LAM_FRAC * phi_bar0;
                let buffer: Vec<DMatrix<f64>> = by_phi
                    .iter()
                    .take(BUFFER_K.min(m))
                    .map(|&i| l0[i].delta.clone())
                    .collect();
                let members: Vec<Member> = seeds[..m]
                    .iter()
                    .map(|&s| {
                        train_member(
                            s,
                            &base,
                            fit_x,
                            fit_y,
                            n_fit,
                            Some((buffer.as_slice(), h, lam)),
                        )
                    })
                    .collect();

                // G2 mechanism statistics on fit rows (raw probabilities).
                let p_fit: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|mm| probs_and_hidden(mm, &base, fit_x, n_fit))
                    .collect();
                let l0_fit: Vec<Vec<Vec<f64>>> = l0
                    .iter()
                    .map(|mm| probs_and_hidden(mm, &base, fit_x, n_fit))
                    .collect();
                let agreement = mean_pairwise_agreement(&p_fit);
                let l0_agreement = mean_pairwise_agreement(&l0_fit);
                let er = eff_rank_of(&p_fit);
                let l0_er = eff_rank_of(&l0_fit);

                // Calibration logits, then one prior per epsilon.
                let p_cal: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|mm| logp(&probs_and_hidden(mm, &base, cal_x, n_cal)))
                    .collect();
                let l0_cal: Vec<Vec<Vec<f64>>> = l0
                    .iter()
                    .map(|mm| logp(&probs_and_hidden(mm, &base, cal_x, n_cal)))
                    .collect();
                let eval_logits: Vec<(Vec<Vec<Vec<f64>>>, Vec<Vec<Vec<f64>>>)> = evals
                    .iter()
                    .map(|(_, x, y)| {
                        let p = members
                            .iter()
                            .map(|mm| logp(&probs_and_hidden(mm, &base, x, y.len())))
                            .collect();
                        let l = l0
                            .iter()
                            .map(|mm| logp(&probs_and_hidden(mm, &base, x, y.len())))
                            .collect();
                        (p, l)
                    })
                    .collect();

                let mut m_row: Vec<(String, f64, f64, f64, f64)> = Vec::new();
                for &eps in &EPS_GRID {
                    let mut prior_p = EnsemblePrior::new(
                        format!("{scenario}-f{family}-m{m}-pen-{eps}"),
                        seeds[..m].to_vec(),
                        eps,
                    )?;
                    prior_p.fit_temperatures(&p_cal, &y_cal)?;
                    let mut prior_l = EnsemblePrior::new(
                        format!("{scenario}-f{family}-m{m}-l0-{eps}"),
                        seeds[..m].to_vec(),
                        eps,
                    )?;
                    prior_l.fit_temperatures(&l0_cal, &y_cal)?;
                    for ((name, _, y), (p_lp, l_lp)) in evals.iter().zip(&eval_logits) {
                        let pm = metrics(&mixture(&prior_p, p_lp), y);
                        let lm = metrics(&mixture(&prior_l, l_lp), y);
                        println!(
                            "  [{scenario} f{family} m={m} eps={eps}] {name}: penalised NLL {:.4} ECE {:.4} | lambda=0 NLL {:.4} ECE {:.4}",
                            pm.nll, pm.ece, lm.nll, lm.ece
                        );
                        append_log(
                            path,
                            &json!({
                                "row": "EPS_GRID", "scenario": scenario, "family": family,
                                "m": m, "eps": eps, "split": name,
                                "nll": pm.nll, "ece": pm.ece,
                                "l0_nll": lm.nll, "l0_ece": lm.ece,
                                "agreement": agreement, "l0_agreement": l0_agreement,
                                "eff_rank": er, "l0_eff_rank": l0_er,
                            }),
                        )?;
                        eps_nll.push((scenario.clone(), m, name.clone(), family, eps, pm.nll));
                        if (eps - EPSILON).abs() < 1e-12 {
                            m_row.push((name.clone(), pm.nll, pm.ece, lm.nll, lm.ece));
                        }
                    }
                }
                for (name, pn, pe, ln, le) in &m_row {
                    println!(
                        "  [{scenario} f{family} M={m}] {name}: penalised NLL {pn:.4} ECE {pe:.4} | lambda=0 NLL {ln:.4} ECE {le:.4} | agreement {agreement:.3} vs {l0_agreement:.3} | eff rank {er:.2} vs {l0_er:.2}"
                    );
                    paired.push((scenario.clone(), m, name.clone(), family, *pn, *ln));
                    append_log(
                        path,
                        &json!({
                            "row": "M_CURVE", "scenario": scenario, "family": family,
                            "m": m, "split": name, "eps": EPSILON,
                            "nll": pn, "ece": pe, "l0_nll": ln, "l0_ece": le,
                            "agreement": agreement, "l0_agreement": l0_agreement,
                            "eff_rank": er, "l0_eff_rank": l0_er,
                            "lam_frac": LAM_FRAC, "phi_bar0": phi_bar0, "phi": members.iter().map(|x| x.phi).sum::<f64>() / m as f64,
                        }),
                    )?;
                }
            }
        }
    }

    // ---- family-clustered verdicts ----
    let mut keys: Vec<(String, usize, String)> = Vec::new();
    for r in &paired {
        let k = (r.0.clone(), r.1, r.2.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    println!("\n# G2 NLL clause by M (penalised - lambda=0, family-clustered, tol {G4_SE} se)");
    for (scenario, m, split) in &keys {
        let d: Vec<f64> = paired
            .iter()
            .filter(|r| &r.0 == scenario && r.1 == *m && &r.2 == split)
            .map(|r| r.4 - r.5)
            .collect();
        let (md, sd) = family_stats(&d);
        let pass = md <= -G4_SE * sd;
        println!(
            "G2/M {scenario}/{split} M={m}: dNLL {md:+.4} +- {sd:.4} -> {}",
            if pass { "PASS" } else { "FAIL" }
        );
        append_log(
            path,
            &json!({"row": "M_CURVE_VERDICT", "scenario": scenario, "m": m, "split": split,
                    "d_nll": md, "se": sd, "pass": pass}),
        )?;
    }

    // The epsilon cells at the predeclared M=10 arm.
    println!("\n# epsilon cells (penalised prior, M=10, family-clustered NLL/ECE)");
    let mut eps_keys: Vec<(String, String)> = Vec::new();
    for r in &eps_nll {
        let k = (r.0.clone(), r.2.clone());
        if !eps_keys.contains(&k) {
            eps_keys.push(k);
        }
    }
    for (scenario, split) in &eps_keys {
        for &eps in &EPS_GRID {
            let v: Vec<f64> = eps_nll
                .iter()
                .filter(|r| {
                    &r.0 == scenario && r.1 == 10 && &r.2 == split && (r.4 - eps).abs() < 1e-12
                })
                .map(|r| r.5)
                .collect();
            let (mean, se) = family_stats(&v);
            println!("eps {scenario}/{split} eps={eps}: NLL {mean:+.4} +- {se:.4}");
            append_log(
                path,
                &json!({"row": "EPS_VERDICT", "scenario": scenario, "split": split,
                        "eps": eps, "nll": mean, "se": se}),
            )?;
        }
    }
    Ok(())
}

const REPAIR_SE: f64 = 2.0;
const REPAIR_MDE: f64 = 0.005;

/// Stage 6's declared arms: the student temperature floor, and the step budget
/// at which members still make fit-row mistakes.
const G3D_TEMP_FLOOR: f64 = 0.2;
/// G2c's declared budget was `20` steps and retained no member in any cell, so
/// §6.3's declared scan tries these largest-first (G2c').
const G2C_BUDGETS: [usize; 4] = [10, 5, 3, 1];
/// Stage 6 §6.5: the same calibrated student below the `0.20` floor.
const G3E_TEMP_FLOOR: f64 = 0.1;
/// Stage 6 §6.4: base step budgets, largest first. The base of every other arm
/// stays at `BASE_STEPS`; these are used only by G2c-d, which needs members
/// whose fit-row accuracy is below 1.0.
const G2CD_BASE_STEPS: [usize; 4] = [8, 6, 4, 2];
/// Stage 6 §6.6 (G2c-e): the joint cell — a weak base **and** a short member
/// budget. Bases ascending, so the weakest is tried first; member budgets
/// largest-first within each base.
const G2CE_BASE_STEPS: [usize; 4] = [2, 4, 6, 8];
const G2CE_MEMBER_STEPS: [usize; 4] = [10, 5, 3, 1];

/// Stage 5 of `pcnl/RESEARCH_PLAN.md`, declared there before this run:
/// **G2b** measures the diversity mechanism on the eval rows (the members
/// interpolate the fit rows, so the fit-row statistic is saturated) and
/// **G3c** fits one temperature on the distilled student's own logits from the
/// calibration rows only. Both arms use the campaign's own splits, seeds and
/// predeclared arm ($M=10$, $r=4$, $K=3$, $\lambda=0.03\bar\Phi_0$).
fn repair_arms(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    struct AgreementRow {
        scenario: String,
        split: String,
        pen: f64,
        l0: f64,
        er_pen: f64,
        er_l0: f64,
        phi: f64,
        phi_bar0: f64,
    }
    struct StudentRow {
        scenario: String,
        split: String,
        mix_nll: f64,
        mix_ece: f64,
        stu_nll: f64,
        stu_ece: f64,
        stu0_nll: f64,
        stu0_ece: f64,
        temp: f64,
        temp_low: f64,
        stu_low_nll: f64,
        stu_low_ece: f64,
        temp_low2: f64,
        stu_low2_nll: f64,
        stu_low2_ece: f64,
    }
    /// One family's two member pools at a G2c-d base budget.
    struct Pool {
        family: u64,
        l0: Vec<Member>,
        keep_l0: Vec<usize>,
        pen: Vec<Member>,
        keep_pen: Vec<usize>,
        phi: f64,
        phi_bar0: f64,
    }
    struct NonInterpRow {
        scenario: String,
        split: String,
        base_steps: usize,
        member_steps: usize,
        kept_l0: usize,
        kept_pen: usize,
        agree_pen: f64,
        agree_l0: f64,
        fit_agree_pen: f64,
        fit_agree_l0: f64,
        er_pen: f64,
        er_l0: f64,
        phi: f64,
        phi_bar0: f64,
    }
    let mut agreement: Vec<AgreementRow> = Vec::new();
    let mut students: Vec<StudentRow> = Vec::new();
    let mut noninterp: Vec<NonInterpRow> = Vec::new();
    let mut noninterp_d: Vec<NonInterpRow> = Vec::new();
    let mut noninterp_e: Vec<NonInterpRow> = Vec::new();

    /// Builds both member pools ($\lambda=0$ and penalised) for every family on a
    /// given base at an explicit member step budget — the G2c-d/G2c-e recipe.
    fn weak_pools(
        base: &Base,
        fit_x: &[f32],
        fit_y: &[u32],
        n_fit: usize,
        m_steps: usize,
    ) -> Vec<Pool> {
        let mut pools: Vec<Pool> = Vec::new();
        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();
            let l0: Vec<Member> = seeds
                .iter()
                .map(|&s| train_member_steps(s, base, fit_x, fit_y, n_fit, None, m_steps))
                .collect();
            let acc_l0 = fit_accuracy(&l0, base, fit_x, fit_y, n_fit);
            let keep_l0: Vec<usize> = (0..l0.len()).filter(|&i| acc_l0[i] < 1.0).collect();
            let mut by_phi: Vec<usize> = (0..l0.len()).collect();
            by_phi.sort_by(|&a, &b| {
                l0[a]
                    .phi
                    .partial_cmp(&l0[b].phi)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut spreads = Vec::new();
            for i in 0..l0.len() {
                for j in (i + 1)..l0.len() {
                    spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
                }
            }
            let h = (ETA * median(spreads)).max(1e-12);
            let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
            let lam = LAM_FRAC * phi_bar0;
            let buffer: Vec<DMatrix<f64>> = by_phi
                .iter()
                .take(BUFFER_K)
                .map(|&i| l0[i].delta.clone())
                .collect();
            let pen: Vec<Member> = seeds
                .iter()
                .map(|&s| {
                    train_member_steps(
                        s,
                        base,
                        fit_x,
                        fit_y,
                        n_fit,
                        Some((buffer.as_slice(), h, lam)),
                        m_steps,
                    )
                })
                .collect();
            let acc_pen = fit_accuracy(&pen, base, fit_x, fit_y, n_fit);
            let keep_pen: Vec<usize> = (0..pen.len()).filter(|&i| acc_pen[i] < 1.0).collect();
            let phi = pen.iter().map(|m| m.phi).sum::<f64>() / pen.len() as f64;
            pools.push(Pool {
                family,
                l0,
                keep_l0,
                pen,
                keep_pen,
                phi,
                phi_bar0,
            });
        }
        pools
    }

    /// Logs and records one family's kept members at a selected (base, member)
    /// pair — the G2c-d/G2c-e row body.
    #[allow(clippy::too_many_arguments)]
    fn emit_noninterp(
        path: &str,
        tag: &str,
        scenario: &str,
        base: &Base,
        b_steps: usize,
        base_acc: f64,
        m_steps: usize,
        pool: &Pool,
        fit_x: &[f32],
        n_fit: usize,
        evals: &[(String, Vec<f32>, Vec<u32>)],
        out: &mut Vec<NonInterpRow>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let p = pool;
        let l0_fit: Vec<Vec<Vec<f64>>> = p
            .keep_l0
            .iter()
            .map(|&i| probs_and_hidden(&p.l0[i], base, fit_x, n_fit))
            .collect();
        let pen_fit: Vec<Vec<Vec<f64>>> = p
            .keep_pen
            .iter()
            .map(|&i| probs_and_hidden(&p.pen[i], base, fit_x, n_fit))
            .collect();
        let (fit_agree_l0, fit_agree_pen) = (
            mean_pairwise_agreement(&l0_fit),
            mean_pairwise_agreement(&pen_fit),
        );
        for (name, x, y) in evals {
            let l0_p: Vec<Vec<Vec<f64>>> = p
                .keep_l0
                .iter()
                .map(|&i| probs_and_hidden(&p.l0[i], base, x, y.len()))
                .collect();
            let pen_p: Vec<Vec<Vec<f64>>> = p
                .keep_pen
                .iter()
                .map(|&i| probs_and_hidden(&p.pen[i], base, x, y.len()))
                .collect();
            let (agree_l0, agree_pen) = (
                mean_pairwise_agreement(&l0_p),
                mean_pairwise_agreement(&pen_p),
            );
            let (er_l0, er_pen) = (eff_rank_of(&l0_p), eff_rank_of(&pen_p));
            println!(
                "  [{scenario} f{} {name}] {tag} kept {}/{} at base {b_steps}/member {m_steps} | fit agreement {:.3} vs {:.3} | eval agreement {:.3} vs {:.3} | rank {:.2} vs {:.2}",
                p.family,
                p.keep_pen.len(),
                p.keep_l0.len(),
                fit_agree_pen,
                fit_agree_l0,
                agree_pen,
                agree_l0,
                er_pen,
                er_l0
            );
            append_log(
                path,
                &json!({"row": format!("{tag}_ROW"), "scenario": scenario, "family": p.family,
                        "split": name, "base_steps": b_steps,
                        "member_steps": m_steps,
                        "base_fit_accuracy": base_acc,
                        "kept_pen": p.keep_pen.len(), "kept_l0": p.keep_l0.len(),
                        "fit_agreement_pen": fit_agree_pen,
                        "fit_agreement_l0": fit_agree_l0,
                        "agreement_pen": agree_pen, "agreement_l0": agree_l0,
                        "eff_rank_pen": er_pen, "eff_rank_l0": er_l0,
                        "phi": p.phi, "phi_bar0": p.phi_bar0}),
            )?;
            out.push(NonInterpRow {
                scenario: scenario.to_string(),
                split: name.clone(),
                base_steps: b_steps,
                member_steps: m_steps,
                kept_l0: p.keep_l0.len(),
                kept_pen: p.keep_pen.len(),
                agree_pen,
                agree_l0,
                fit_agree_pen,
                fit_agree_l0,
                er_pen,
                er_l0,
                phi: p.phi,
                phi_bar0: p.phi_bar0,
            });
        }
        Ok(())
    }

    /// G2c's clauses (a)–(d) over one arm's selected rows, per split.
    fn noninterp_verdict(
        path: &str,
        tag: &str,
        label: &str,
        rows_all: &[NonInterpRow],
    ) -> Result<(), Box<dyn std::error::Error>> {
        println!("\n# {label}: G2c's clauses on non-interpolating members (penalised - lambda=0)");
        let mut keys: Vec<(String, String)> = Vec::new();
        for r in rows_all {
            let k = (r.scenario.clone(), r.split.clone());
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        for (scenario, split) in &keys {
            let rows: Vec<&NonInterpRow> = rows_all
                .iter()
                .filter(|r| &r.scenario == scenario && &r.split == split)
                .collect();
            let da: Vec<f64> = rows.iter().map(|r| r.agree_pen - r.agree_l0).collect();
            let dr: Vec<f64> = rows.iter().map(|r| r.er_pen - r.er_l0).collect();
            let (ma, sa) = family_stats(&da);
            let (mr, sr) = family_stats(&dr);
            let phi_mean = rows.iter().map(|r| r.phi).sum::<f64>() / rows.len() as f64;
            let bar_mean = rows.iter().map(|r| r.phi_bar0).sum::<f64>() / rows.len() as f64;
            let a_pass = ma <= -(REPAIR_SE * sa) && ma <= -REPAIR_MDE;
            let b_pass = mr <= REPAIR_SE * sr;
            let c_pass = phi_mean <= 2.0 * bar_mean;
            let d_pass = rows
                .iter()
                .all(|r| r.kept_l0 >= 2 && r.kept_pen >= 2 && r.fit_agree_l0 < 1.0);
            let dfit: Vec<f64> = rows
                .iter()
                .map(|r| r.fit_agree_pen - r.fit_agree_l0)
                .collect();
            let (mfit, sfit) = family_stats(&dfit);
            let headroom: Vec<f64> = rows.iter().map(|r| r.fit_agree_l0).collect();
            let pair = (rows[0].base_steps, rows[0].member_steps);
            let pass = a_pass && b_pass && c_pass && d_pass;
            println!(
                "{label} {scenario}/{split} (base {}/member {}): agreement d {ma:+.4} +- {sa:.4} ({}), rank d {mr:+.4} +- {sr:.4} ({}), phi {phi_mean:.3} vs 2x {bar_mean:.3} ({}), retention {} | fit-row d {mfit:+.4} +- {sfit:.4}, lambda=0 fit agreement {:?} -> {}",
                pair.0,
                pair.1,
                if a_pass { "PASS" } else { "FAIL" },
                if b_pass { "PASS" } else { "FAIL" },
                if c_pass { "PASS" } else { "FAIL" },
                if d_pass { "PASS" } else { "FAIL" },
                headroom
                    .iter()
                    .map(|v| (v * 1000.0).round() / 1000.0)
                    .collect::<Vec<_>>(),
                if pass { "PASS" } else { "FAIL" }
            );
            append_log(
                path,
                &json!({"row": format!("{tag}_VERDICT"), "scenario": scenario, "split": split,
                        "base_steps": pair.0, "member_steps": pair.1,
                        "d_agreement": ma, "se_agreement": sa, "d_rank": mr, "se_rank": sr,
                        "phi": phi_mean, "phi_bar0": bar_mean,
                        "fit_agreement_d": mfit, "fit_agreement_se": sfit,
                        "fit_agreement_l0": headroom,
                        "a_pass": a_pass, "b_pass": b_pass, "c_pass": c_pass,
                        "d_pass": d_pass, "pass": pass}),
            )?;
        }
        Ok(())
    }

    for (scenario, fit, cal, _nx, _ny, evals) in campaign_data()? {
        let dim = fit.dim();
        let classes = fit.classes();
        let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, LossKind::Nll)?;
        let base = Base::from_flat(
            &train_base(&head, head.flat_size(), BASE_SEED),
            &head.layers(),
        );
        let (fit_x, fit_y) = (fit.x(Split::Train), fit.y(Split::Train));
        let n_fit = fit_y.len();
        let (cal_x, cal_y) = (cal.x(Split::Train), cal.y(Split::Train));
        let n_cal = cal_y.len();
        let y_cal: Vec<usize> = cal_y.iter().map(|&y| y as usize).collect();
        println!("\n# Stage 5 repair arms — {scenario}");

        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();
            let l0: Vec<Member> = seeds
                .iter()
                .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, None))
                .collect();
            let mut by_phi: Vec<usize> = (0..l0.len()).collect();
            by_phi.sort_by(|&a, &b| {
                l0[a]
                    .phi
                    .partial_cmp(&l0[b].phi)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut spreads = Vec::new();
            for i in 0..l0.len() {
                for j in (i + 1)..l0.len() {
                    spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
                }
            }
            let h = (ETA * median(spreads)).max(1e-12);
            let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
            let lam = LAM_FRAC * phi_bar0;
            let buffer: Vec<DMatrix<f64>> = by_phi
                .iter()
                .take(BUFFER_K)
                .map(|&i| l0[i].delta.clone())
                .collect();
            let members: Vec<Member> = seeds
                .iter()
                .map(|&s| {
                    train_member(
                        s,
                        &base,
                        fit_x,
                        fit_y,
                        n_fit,
                        Some((buffer.as_slice(), h, lam)),
                    )
                })
                .collect();
            let phi = members.iter().map(|m| m.phi).sum::<f64>() / members.len() as f64;

            // Stage 2 exactly as the campaign: temperatures on cal rows, equal
            // weight, epsilon smoothing, then the student on fit rows.
            let cal_logp: Vec<Vec<Vec<f64>>> = members
                .iter()
                .map(|m| logp(&probs_and_hidden(m, &base, cal_x, n_cal)))
                .collect();
            let mut prior = EnsemblePrior::new(
                format!("{scenario}-f{family}-repair"),
                seeds.clone(),
                EPSILON,
            )?;
            prior.fit_temperatures(&cal_logp, &y_cal)?;
            let predictive = |lp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
                let rows = lp[0].len();
                (0..rows)
                    .map(|r| {
                        let z: Vec<Vec<f64>> = lp.iter().map(|m| m[r].clone()).collect();
                        prior.predictive_from_logits(&z).expect("prior predictive")
                    })
                    .collect()
            };
            let fit_logp: Vec<Vec<Vec<f64>>> = members
                .iter()
                .map(|m| logp(&probs_and_hidden(m, &base, fit_x, n_fit)))
                .collect();
            let p_prior_fit = predictive(&fit_logp);
            let data: Vec<(Vec<f64>, Vec<f64>)> = (0..n_fit)
                .map(|r| {
                    let x: Vec<f64> = fit_x[r * dim..(r + 1) * dim]
                        .iter()
                        .map(|v| f64::from(*v))
                        .collect();
                    (x, p_prior_fit[r].clone())
                })
                .collect();
            let record = fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR)?;
            let student = record.student;

            // G3c: the student's own temperature on the calibration rows only.
            let stu_cal_logits: Vec<Vec<f64>> = (0..n_cal)
                .map(|r| {
                    let x: Vec<f64> = cal_x[r * dim..(r + 1) * dim]
                        .iter()
                        .map(|v| f64::from(*v))
                        .collect();
                    student.logits(&x).expect("student logits")
                })
                .collect();
            let temp = fit_temperature_logits(&stu_cal_logits, cal_y);
            // G3d: the same fit with the Stage 6 clip floor.
            let temp_low = fit_temperature_logits_floor(&stu_cal_logits, cal_y, G3D_TEMP_FLOOR);

            for (name, x, y) in &evals {
                let lp: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|m| logp(&probs_and_hidden(m, &base, x, y.len())))
                    .collect();
                let mix = metrics(&predictive(&lp), y);

                // G2b: the mechanism on rows no member interpolates.
                let pen_probs: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|m| probs_and_hidden(m, &base, x, y.len()))
                    .collect();
                let l0_probs: Vec<Vec<Vec<f64>>> = l0
                    .iter()
                    .map(|m| probs_and_hidden(m, &base, x, y.len()))
                    .collect();
                let agree_pen = mean_pairwise_agreement(&pen_probs);
                let agree_l0 = mean_pairwise_agreement(&l0_probs);
                let er_pen = eff_rank_of(&pen_probs);
                let er_l0 = eff_rank_of(&l0_probs);

                // G3c: the served calibrated student, and the untempered one
                // as the tie-out against the campaign's own G3 row.
                let stu0_probs: Vec<Vec<f64>> = (0..y.len())
                    .map(|r| {
                        let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                            .iter()
                            .map(|v| f64::from(*v))
                            .collect();
                        student.probs(&row).expect("student probs")
                    })
                    .collect();
                let stu0 = metrics(&stu0_probs, y);
                let stu_probs: Vec<Vec<f64>> = (0..y.len())
                    .map(|r| {
                        let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                            .iter()
                            .map(|v| f64::from(*v))
                            .collect();
                        let z = student.logits(&row).expect("student logits");
                        softmax_f64(&z.iter().map(|v| v / temp).collect::<Vec<_>>())
                    })
                    .collect();
                let stu = metrics(&stu_probs, y);
                let stu_low_probs: Vec<Vec<f64>> = (0..y.len())
                    .map(|r| {
                        let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                            .iter()
                            .map(|v| f64::from(*v))
                            .collect();
                        let z = student.logits(&row).expect("student logits");
                        softmax_f64(&z.iter().map(|v| v / temp_low).collect::<Vec<_>>())
                    })
                    .collect();
                let stu_low = metrics(&stu_low_probs, y);

                println!(
                    "  [{scenario} f{family} {name}] G2b agreement {agree_pen:.3} vs {agree_l0:.3} | rank {er_pen:.2} vs {er_l0:.2} | G3c untempered NLL {:.4} ({:+.4}) ECE {:.4} ({:+.4}) | tempered NLL {:.4} ({:+.4}) ECE {:.4} ({:+.4}) T {temp:.2}",
                    stu0.nll,
                    stu0.nll - mix.nll,
                    stu0.ece,
                    stu0.ece - mix.ece,
                    stu.nll,
                    stu.nll - mix.nll,
                    stu.ece,
                    stu.ece - mix.ece
                );
                append_log(
                    path,
                    &json!({"row": "G2B_ROW", "scenario": scenario, "family": family,
                            "split": name, "agreement_pen": agree_pen, "agreement_l0": agree_l0,
                            "eff_rank_pen": er_pen, "eff_rank_l0": er_l0,
                            "phi": phi, "phi_bar0": phi_bar0}),
                )?;
                append_log(
                    path,
                    &json!({"row": "G3C_ROW", "scenario": scenario, "family": family,
                            "split": name, "mix_nll": mix.nll, "mix_ece": mix.ece,
                            "stu_nll": stu.nll, "stu_ece": stu.ece,
                            "stu0_nll": stu0.nll, "stu0_ece": stu0.ece,
                            "temperature": temp}),
                )?;
                println!(
                    "    G3d floor {G3D_TEMP_FLOOR:.2}: NLL {:.4} ({:+.4}) ECE {:.4} ({:+.4}) T {temp_low:.2}",
                    stu_low.nll,
                    stu_low.nll - mix.nll,
                    stu_low.ece,
                    stu_low.ece - mix.ece
                );
                append_log(
                    path,
                    &json!({"row": "G3D_ROW", "scenario": scenario, "family": family,
                            "split": name, "mix_nll": mix.nll, "mix_ece": mix.ece,
                            "stu_nll": stu_low.nll, "stu_ece": stu_low.ece,
                            "stu0_nll": stu0.nll, "stu0_ece": stu0.ece,
                            "temperature": temp_low, "floor": G3D_TEMP_FLOOR,
                            "temperature_declared_floor": temp}),
                )?;
                // G3e (plan §6.5): the same refit with the floor at `0.10`. No
                // student is retrained, so this is a temperature refit on the
                // same logits and reproduces exactly.
                let temp_low2 =
                    fit_temperature_logits_floor(&stu_cal_logits, cal_y, G3E_TEMP_FLOOR);
                let stu_low2_probs: Vec<Vec<f64>> = (0..y.len())
                    .map(|r| {
                        let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                            .iter()
                            .map(|v| f64::from(*v))
                            .collect();
                        let z = student.logits(&row).expect("student logits");
                        softmax_f64(&z.iter().map(|v| v / temp_low2).collect::<Vec<_>>())
                    })
                    .collect();
                let stu_low2 = metrics(&stu_low2_probs, y);
                println!(
                    "    G3e floor {G3E_TEMP_FLOOR:.2}: NLL {:.4} ({:+.4}) ECE {:.4} ({:+.4}) T {temp_low2:.2}",
                    stu_low2.nll,
                    stu_low2.nll - mix.nll,
                    stu_low2.ece,
                    stu_low2.ece - mix.ece
                );
                append_log(
                    path,
                    &json!({"row": "G3E_ROW", "scenario": scenario, "family": family,
                            "split": name, "mix_nll": mix.nll, "mix_ece": mix.ece,
                            "stu_nll": stu_low2.nll, "stu_ece": stu_low2.ece,
                            "temperature": temp_low2, "floor": G3E_TEMP_FLOOR,
                            "temperature_floor_020": temp_low}),
                )?;
                agreement.push(AgreementRow {
                    scenario: scenario.clone(),
                    split: name.clone(),
                    pen: agree_pen,
                    l0: agree_l0,
                    er_pen,
                    er_l0,
                    phi,
                    phi_bar0,
                });
                students.push(StudentRow {
                    scenario: scenario.clone(),
                    split: name.clone(),
                    mix_nll: mix.nll,
                    mix_ece: mix.ece,
                    stu_nll: stu.nll,
                    stu_ece: stu.ece,
                    stu0_nll: stu0.nll,
                    stu0_ece: stu0.ece,
                    temp,
                    temp_low,
                    stu_low_nll: stu_low.nll,
                    stu_low_ece: stu_low.ece,
                    temp_low2,
                    stu_low2_nll: stu_low2.nll,
                    stu_low2_ece: stu_low2.ece,
                });
            }
        }

        // ---- G2c: the mechanism with members that do not interpolate ----
        // Same recipe as the predeclared arm at a lower step budget; only
        // members whose fit-row accuracy is below 1.0 are kept. G2c's declared
        // 20-step budget retained nobody, so the declared scan below picks the
        // largest budget in `G2C_BUDGETS` that keeps >=2 members per family in
        // both arms (G2c', plan §6.3), and logs which one it used.
        println!("\n# Stage 6 G2c — non-interpolating members — {scenario}");
        // Reading: the frozen base's own fit-row accuracy. A member inherits it,
        // so if it is 1.000 no step budget can make that member non-interpolating.
        let base_acc = {
            let zero = Member {
                delta: DMatrix::zeros(dim, HIDDEN[0]),
                w2: base.w2.clone(),
                b2: base.b2.clone(),
                phi: 0.0,
            };
            fit_accuracy(std::slice::from_ref(&zero), &base, fit_x, fit_y, n_fit)[0]
        };
        println!("  frozen base fit-row accuracy {base_acc:.4}");
        append_log(
            path,
            &json!({"row": "G2C_BASE", "scenario": scenario, "base_fit_accuracy": base_acc}),
        )?;
        for (bi, &budget) in G2C_BUDGETS.iter().enumerate() {
            // (family, lambda=0 pool, kept l0, penalised pool, kept pen, phi, phi_bar0)
            let mut prep: Vec<(
                u64,
                Vec<Member>,
                Vec<usize>,
                Vec<Member>,
                Vec<usize>,
                f64,
                f64,
            )> = Vec::new();
            for &family in &FAMILIES {
                let seeds: Vec<u64> = (0..MEMBERS as u64).map(|k| family + 11 * k).collect();
                let l0: Vec<Member> = seeds
                    .iter()
                    .map(|&s| train_member_steps(s, &base, fit_x, fit_y, n_fit, None, budget))
                    .collect();
                let acc_l0 = fit_accuracy(&l0, &base, fit_x, fit_y, n_fit);
                let keep_l0: Vec<usize> = (0..l0.len()).filter(|&i| acc_l0[i] < 1.0).collect();
                let mut by_phi: Vec<usize> = (0..l0.len()).collect();
                by_phi.sort_by(|&a, &b| {
                    l0[a]
                        .phi
                        .partial_cmp(&l0[b].phi)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut spreads = Vec::new();
                for i in 0..l0.len() {
                    for j in (i + 1)..l0.len() {
                        spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
                    }
                }
                let h = (ETA * median(spreads)).max(1e-12);
                let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
                let lam = LAM_FRAC * phi_bar0;
                let buffer: Vec<DMatrix<f64>> = by_phi
                    .iter()
                    .take(BUFFER_K)
                    .map(|&i| l0[i].delta.clone())
                    .collect();
                let members: Vec<Member> = seeds
                    .iter()
                    .map(|&s| {
                        train_member_steps(
                            s,
                            &base,
                            fit_x,
                            fit_y,
                            n_fit,
                            Some((buffer.as_slice(), h, lam)),
                            budget,
                        )
                    })
                    .collect();
                let acc_pen = fit_accuracy(&members, &base, fit_x, fit_y, n_fit);
                let keep_pen: Vec<usize> =
                    (0..members.len()).filter(|&i| acc_pen[i] < 1.0).collect();
                let phi = members.iter().map(|m| m.phi).sum::<f64>() / members.len() as f64;
                prep.push((family, l0, keep_l0, members, keep_pen, phi, phi_bar0));
            }
            let ok = prep.iter().all(|p| p.2.len() >= 2 && p.4.len() >= 2);
            let last = bi + 1 == G2C_BUDGETS.len();
            println!(
                "  budget {budget} steps: kept pen/l0 {:?} -> {}",
                prep.iter()
                    .map(|p| (p.4.len(), p.2.len()))
                    .collect::<Vec<_>>(),
                if ok {
                    "used"
                } else if last {
                    "vacuous"
                } else {
                    "too many fit"
                }
            );
            append_log(
                path,
                &json!({"row": "G2C_BUDGET", "scenario": scenario, "steps": budget,
                        "kept": prep.iter().map(|p| (p.4.len(), p.2.len()))
                            .collect::<Vec<_>>(), "used": ok}),
            )?;
            if !ok && !last {
                continue;
            }
            for (family, l0, keep_l0, members, keep_pen, phi, phi_bar0) in &prep {
                let l0_fit: Vec<Vec<Vec<f64>>> = keep_l0
                    .iter()
                    .map(|&i| probs_and_hidden(&l0[i], &base, fit_x, n_fit))
                    .collect();
                let pen_fit: Vec<Vec<Vec<f64>>> = keep_pen
                    .iter()
                    .map(|&i| probs_and_hidden(&members[i], &base, fit_x, n_fit))
                    .collect();
                let (fit_agree_l0, fit_agree_pen) = if keep_l0.len() >= 2 && keep_pen.len() >= 2 {
                    (
                        mean_pairwise_agreement(&l0_fit),
                        mean_pairwise_agreement(&pen_fit),
                    )
                } else {
                    (f64::NAN, f64::NAN)
                };
                for (name, x, y) in &evals {
                    let l0_p: Vec<Vec<Vec<f64>>> = keep_l0
                        .iter()
                        .map(|&i| probs_and_hidden(&l0[i], &base, x, y.len()))
                        .collect();
                    let pen_p: Vec<Vec<Vec<f64>>> = keep_pen
                        .iter()
                        .map(|&i| probs_and_hidden(&members[i], &base, x, y.len()))
                        .collect();
                    let (agree_l0, agree_pen, er_l0, er_pen) =
                        if keep_l0.len() >= 2 && keep_pen.len() >= 2 {
                            (
                                mean_pairwise_agreement(&l0_p),
                                mean_pairwise_agreement(&pen_p),
                                eff_rank_of(&l0_p),
                                eff_rank_of(&pen_p),
                            )
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                        };
                    println!(
                        "  [{scenario} f{family} {name}] G2c kept {}/{} at {budget} steps | fit agreement {:.3} vs {:.3} | eval agreement {:.3} vs {:.3} | rank {:.2} vs {:.2}",
                        keep_pen.len(),
                        keep_l0.len(),
                        fit_agree_pen,
                        fit_agree_l0,
                        agree_pen,
                        agree_l0,
                        er_pen,
                        er_l0
                    );
                    append_log(
                        path,
                        &json!({"row": "G2C_ROW", "scenario": scenario, "family": family,
                                "split": name, "steps": budget,
                                "kept_pen": keep_pen.len(), "kept_l0": keep_l0.len(),
                                "fit_agreement_pen": fit_agree_pen,
                                "fit_agreement_l0": fit_agree_l0,
                                "agreement_pen": agree_pen, "agreement_l0": agree_l0,
                                "eff_rank_pen": er_pen, "eff_rank_l0": er_l0,
                                "phi": phi, "phi_bar0": phi_bar0}),
                    )?;
                    noninterp.push(NonInterpRow {
                        scenario: scenario.clone(),
                        split: name.clone(),
                        base_steps: BASE_STEPS,
                        member_steps: budget,
                        kept_l0: keep_l0.len(),
                        kept_pen: keep_pen.len(),
                        agree_pen,
                        agree_l0,
                        fit_agree_pen,
                        fit_agree_l0,
                        er_pen,
                        er_l0,
                        phi: *phi,
                        phi_bar0: *phi_bar0,
                    });
                }
            }
            break;
        }

        // ---- G2c-d: the mechanism with members from a weaker base ----
        // §6.3 measured the cause of the saturation: on the `12`-step base every
        // member inherits a readout that classifies every fit row. This arm moves
        // only the base's step budget, scanned largest-first; members keep the
        // predeclared 60-step recipe, so the member step axis is not re-scanned.
        println!("\n# Stage 6 G2c-d — weaker base — {scenario}");
        let mut weak: Option<(usize, f64, Base, Vec<Pool>)> = None;
        for &b_steps in &G2CD_BASE_STEPS {
            let weak_base = Base::from_flat(
                &train_base_steps(&head, head.flat_size(), BASE_SEED, b_steps),
                &head.layers(),
            );
            let probe = Member {
                delta: DMatrix::zeros(dim, HIDDEN[0]),
                w2: weak_base.w2.clone(),
                b2: weak_base.b2.clone(),
                phi: 0.0,
            };
            let base_acc = fit_accuracy(
                std::slice::from_ref(&probe),
                &weak_base,
                fit_x,
                fit_y,
                n_fit,
            )[0];
            println!("  base {b_steps} steps: fit-row accuracy {base_acc:.4}");
            append_log(
                path,
                &json!({"row": "G2CD_BASE", "scenario": scenario, "base_steps": b_steps,
                        "base_fit_accuracy": base_acc}),
            )?;
            if base_acc >= 1.0 {
                continue;
            }
            let pools = weak_pools(&weak_base, fit_x, fit_y, n_fit, MEMBER_STEPS);
            let ok = pools
                .iter()
                .all(|p| p.keep_l0.len() >= 2 && p.keep_pen.len() >= 2);
            println!(
                "  base {b_steps} steps: kept pen/l0 {:?} -> {}",
                pools
                    .iter()
                    .map(|p| (p.keep_pen.len(), p.keep_l0.len()))
                    .collect::<Vec<_>>(),
                if ok { "used" } else { "too many fit" }
            );
            append_log(
                path,
                &json!({"row": "G2CD_KEPT", "scenario": scenario, "base_steps": b_steps,
                        "kept": pools.iter().map(|p| (p.keep_pen.len(), p.keep_l0.len()))
                            .collect::<Vec<_>>(), "used": ok}),
            )?;
            if ok {
                weak = Some((b_steps, base_acc, weak_base, pools));
                break;
            }
        }
        match &weak {
            None => println!("  G2c-d: no scanned base budget produced non-interpolating members"),
            Some((b_steps, base_acc, weak_base, pools)) => {
                println!("  G2c-d uses base {b_steps} steps (base fit-row accuracy {base_acc:.4})");
                for p in pools {
                    emit_noninterp(
                        path,
                        "G2CD",
                        &scenario,
                        weak_base,
                        *b_steps,
                        *base_acc,
                        MEMBER_STEPS,
                        p,
                        fit_x,
                        n_fit,
                        &evals,
                        &mut noninterp_d,
                    )?;
                }
            }
        }

        // ---- G2c-e: the joint cell earlier arms left open ----
        // §6.4 moved the base only and §6.3 the member budget only; both left
        // retention at 0/0, so this arm scans both together: bases ascending
        // (weakest first), member budgets largest-first within each base
        // (plan §6.6). It stops at the first pair that keeps >=2 members per
        // family in both arms.
        println!("\n# Stage 6 G2c-e — weak base and short member budget — {scenario}");
        let mut joint: Option<(usize, usize, f64, Base, Vec<Pool>)> = None;
        'scan: for &b_steps in &G2CE_BASE_STEPS {
            let weak_base = Base::from_flat(
                &train_base_steps(&head, head.flat_size(), BASE_SEED, b_steps),
                &head.layers(),
            );
            let probe = Member {
                delta: DMatrix::zeros(dim, HIDDEN[0]),
                w2: weak_base.w2.clone(),
                b2: weak_base.b2.clone(),
                phi: 0.0,
            };
            let base_acc = fit_accuracy(
                std::slice::from_ref(&probe),
                &weak_base,
                fit_x,
                fit_y,
                n_fit,
            )[0];
            for &m_steps in &G2CE_MEMBER_STEPS {
                let pools = weak_pools(&weak_base, fit_x, fit_y, n_fit, m_steps);
                let ok = pools
                    .iter()
                    .all(|p| p.keep_l0.len() >= 2 && p.keep_pen.len() >= 2);
                println!(
                    "  base {b_steps}/member {m_steps}: base acc {base_acc:.4} kept pen/l0 {:?} -> {}",
                    pools
                        .iter()
                        .map(|p| (p.keep_pen.len(), p.keep_l0.len()))
                        .collect::<Vec<_>>(),
                    if ok { "used" } else { "too many fit" }
                );
                append_log(
                    path,
                    &json!({"row": "G2CE_PAIR", "scenario": scenario,
                            "base_steps": b_steps, "member_steps": m_steps,
                            "base_fit_accuracy": base_acc,
                            "kept": pools.iter().map(|p| (p.keep_pen.len(), p.keep_l0.len()))
                                .collect::<Vec<_>>(), "used": ok}),
                )?;
                if ok {
                    joint = Some((b_steps, m_steps, base_acc, weak_base, pools));
                    break 'scan;
                }
            }
        }
        match &joint {
            None => println!(
                "  G2c-e: no scanned (base, member) pair produced non-interpolating members"
            ),
            Some((b_steps, m_steps, base_acc, weak_base, pools)) => {
                println!(
                    "  G2c-e uses base {b_steps} steps / member {m_steps} steps (base fit-row accuracy {base_acc:.4})"
                );
                for p in pools {
                    emit_noninterp(
                        path,
                        "G2CE",
                        &scenario,
                        weak_base,
                        *b_steps,
                        *base_acc,
                        *m_steps,
                        p,
                        fit_x,
                        n_fit,
                        &evals,
                        &mut noninterp_e,
                    )?;
                }
            }
        }
    }

    // ---- G2b verdict: (a) agreement falls, (b) rank does not rise, (c) phi guard ----
    let mut keys: Vec<(String, String)> = Vec::new();
    for r in &agreement {
        let k = (r.scenario.clone(), r.split.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    println!("\n# G2b: mechanism on eval rows (penalised - lambda=0, family-clustered)");
    for (scenario, split) in &keys {
        let rows: Vec<&AgreementRow> = agreement
            .iter()
            .filter(|r| &r.scenario == scenario && &r.split == split)
            .collect();
        let da: Vec<f64> = rows.iter().map(|r| r.pen - r.l0).collect();
        let dr: Vec<f64> = rows.iter().map(|r| r.er_pen - r.er_l0).collect();
        let (ma, sa) = family_stats(&da);
        let (mr, sr) = family_stats(&dr);
        let phi_mean = rows.iter().map(|r| r.phi).sum::<f64>() / rows.len() as f64;
        let bar_mean = rows.iter().map(|r| r.phi_bar0).sum::<f64>() / rows.len() as f64;
        let a_pass = ma <= -(REPAIR_SE * sa) && ma <= -REPAIR_MDE;
        let b_pass = mr <= REPAIR_SE * sr;
        let c_pass = phi_mean <= 2.0 * bar_mean;
        let pass = a_pass && b_pass && c_pass;
        println!(
            "G2b {scenario}/{split}: agreement d {ma:+.4} +- {sa:.4} ({}), rank d {mr:+.4} +- {sr:.4} ({}), phi {phi_mean:.3} vs 2x {bar_mean:.3} ({}) -> {}",
            if a_pass { "PASS" } else { "FAIL" },
            if b_pass { "PASS" } else { "FAIL" },
            if c_pass { "PASS" } else { "FAIL" },
            if pass { "PASS" } else { "FAIL" }
        );
        append_log(
            path,
            &json!({"row": "G2B_VERDICT", "scenario": scenario, "split": split,
                    "d_agreement": ma, "se_agreement": sa, "d_rank": mr, "se_rank": sr,
                    "phi": phi_mean, "phi_bar0": bar_mean,
                    "a_pass": a_pass, "b_pass": b_pass, "c_pass": c_pass, "pass": pass}),
        )?;
    }

    // ---- G3c verdict: the G3 tolerances on the calibrated student ----
    println!("\n# G3c: calibrated student against the mixture (family-clustered)");
    let mut keys: Vec<(String, String)> = Vec::new();
    for r in &students {
        let k = (r.scenario.clone(), r.split.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    for (scenario, split) in &keys {
        let rows: Vec<&StudentRow> = students
            .iter()
            .filter(|r| &r.scenario == scenario && &r.split == split)
            .collect();
        let dn: Vec<f64> = rows.iter().map(|r| r.stu_nll - r.mix_nll).collect();
        let de: Vec<f64> = rows.iter().map(|r| r.stu_ece - r.mix_ece).collect();
        let dn0: Vec<f64> = rows.iter().map(|r| r.stu0_nll - r.mix_nll).collect();
        let de0: Vec<f64> = rows.iter().map(|r| r.stu0_ece - r.mix_ece).collect();
        let (mn, sn) = family_stats(&dn);
        let (me, se) = family_stats(&de);
        let (mn0, _) = family_stats(&dn0);
        let (me0, _) = family_stats(&de0);
        let in_dist = split == "test" || split == "id";
        let pass = mn <= G3_NLL_TOL && me <= G3_ECE_TOL;
        let temps: Vec<f64> = rows.iter().map(|r| r.temp).collect();
        println!(
            "G3c {scenario}/{split}: untempered dNLL {mn0:+.4} dECE {me0:+.4} | tempered dNLL {mn:+.4} +- {sn:.4}, dECE {me:+.4} +- {se:.4}, T {:?} -> {}{}",
            temps
                .iter()
                .map(|t| (t * 100.0).round() / 100.0)
                .collect::<Vec<_>>(),
            if pass { "PASS" } else { "FAIL" },
            if in_dist {
                ""
            } else {
                " (reported, not gated)"
            }
        );
        append_log(
            path,
            &json!({"row": "G3C_VERDICT", "scenario": scenario, "split": split,
                            "d_nll": mn, "se_nll": sn, "d_ece": me, "se_ece": se,
                            "d_nll_untempered": mn0, "d_ece_untempered": me0,
                            "in_distribution": in_dist, "pass": pass}),
        )?;
    }

    // ---- G3d verdict: the G3 tolerances at the lower declared floor ----
    println!(
        "\n# G3d: calibrated student, temperature floor {G3D_TEMP_FLOOR:.2} (family-clustered)"
    );
    let mut keys: Vec<(String, String)> = Vec::new();
    for r in &students {
        let k = (r.scenario.clone(), r.split.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    for (scenario, split) in &keys {
        let rows: Vec<&StudentRow> = students
            .iter()
            .filter(|r| &r.scenario == scenario && &r.split == split)
            .collect();
        let dn: Vec<f64> = rows.iter().map(|r| r.stu_low_nll - r.mix_nll).collect();
        let de: Vec<f64> = rows.iter().map(|r| r.stu_low_ece - r.mix_ece).collect();
        let (mn, sn) = family_stats(&dn);
        let (me, se) = family_stats(&de);
        let in_dist = split == "test" || split == "id";
        let pass = mn <= G3_NLL_TOL && me <= G3_ECE_TOL;
        let temps: Vec<f64> = rows.iter().map(|r| r.temp_low).collect();
        let on_floor = temps.iter().all(|&t| (t - G3D_TEMP_FLOOR).abs() < 1e-9);
        println!(
            "G3d {scenario}/{split}: dNLL {mn:+.4} +- {sn:.4}, dECE {me:+.4} +- {se:.4}, T {:?} (on floor: {on_floor}) -> {}{}",
            temps
                .iter()
                .map(|t| (t * 100.0).round() / 100.0)
                .collect::<Vec<_>>(),
            if pass { "PASS" } else { "FAIL" },
            if in_dist {
                ""
            } else {
                " (reported, not gated)"
            }
        );
        append_log(
            path,
            &json!({"row": "G3D_VERDICT", "scenario": scenario, "split": split,
                    "floor": G3D_TEMP_FLOOR, "d_nll": mn, "se_nll": sn,
                    "d_ece": me, "se_ece": se, "temperatures": temps,
                    "on_floor": on_floor, "in_distribution": in_dist, "pass": pass}),
        )?;
    }

    // ---- G3e verdict: the G3 tolerances at the `0.10` floor ----
    println!(
        "\n# G3e: calibrated student, temperature floor {G3E_TEMP_FLOOR:.2} (family-clustered)"
    );
    let mut keys: Vec<(String, String)> = Vec::new();
    for r in &students {
        let k = (r.scenario.clone(), r.split.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    for (scenario, split) in &keys {
        let rows: Vec<&StudentRow> = students
            .iter()
            .filter(|r| &r.scenario == scenario && &r.split == split)
            .collect();
        let dn: Vec<f64> = rows.iter().map(|r| r.stu_low2_nll - r.mix_nll).collect();
        let de: Vec<f64> = rows.iter().map(|r| r.stu_low2_ece - r.mix_ece).collect();
        let (mn, sn) = family_stats(&dn);
        let (me, se) = family_stats(&de);
        let in_dist = split == "test" || split == "id";
        let pass = mn <= G3_NLL_TOL && me <= G3_ECE_TOL;
        let temps: Vec<f64> = rows.iter().map(|r| r.temp_low2).collect();
        let on_floor = temps.iter().all(|&t| (t - G3E_TEMP_FLOOR).abs() < 1e-9);
        println!(
            "G3e {scenario}/{split}: dNLL {mn:+.4} +- {sn:.4}, dECE {me:+.4} +- {se:.4}, T {:?} (on floor: {on_floor}) -> {}{}",
            temps
                .iter()
                .map(|t| (t * 100.0).round() / 100.0)
                .collect::<Vec<_>>(),
            if pass { "PASS" } else { "FAIL" },
            if in_dist {
                ""
            } else {
                " (reported, not gated)"
            }
        );
        append_log(
            path,
            &json!({"row": "G3E_VERDICT", "scenario": scenario, "split": split,
                    "floor": G3E_TEMP_FLOOR, "d_nll": mn, "se_nll": sn,
                    "d_ece": me, "se_ece": se, "temperatures": temps,
                    "on_floor": on_floor, "in_distribution": in_dist, "pass": pass}),
        )?;
    }

    // ---- G2c verdict: (a) agreement falls, (b) rank does not rise,
    //      (c) phi guard, (d) retention and headroom ----
    println!("\n# G2c: non-interpolating members (penalised - lambda=0, family-clustered)");
    let mut keys: Vec<(String, String)> = Vec::new();
    for r in &noninterp {
        let k = (r.scenario.clone(), r.split.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    for (scenario, split) in &keys {
        let rows: Vec<&NonInterpRow> = noninterp
            .iter()
            .filter(|r| &r.scenario == scenario && &r.split == split)
            .collect();
        let da: Vec<f64> = rows.iter().map(|r| r.agree_pen - r.agree_l0).collect();
        let dr: Vec<f64> = rows.iter().map(|r| r.er_pen - r.er_l0).collect();
        let (ma, sa) = family_stats(&da);
        let (mr, sr) = family_stats(&dr);
        let phi_mean = rows.iter().map(|r| r.phi).sum::<f64>() / rows.len() as f64;
        let bar_mean = rows.iter().map(|r| r.phi_bar0).sum::<f64>() / rows.len() as f64;
        let a_pass = ma <= -(REPAIR_SE * sa) && ma <= -REPAIR_MDE;
        let b_pass = mr <= REPAIR_SE * sr;
        let c_pass = phi_mean <= 2.0 * bar_mean;
        let d_pass = rows
            .iter()
            .all(|r| r.kept_l0 >= 2 && r.kept_pen >= 2 && r.fit_agree_l0 < 1.0);
        // Reading only: the fit-row statistic G2 clause (d) asked for.
        let dfit: Vec<f64> = rows
            .iter()
            .map(|r| r.fit_agree_pen - r.fit_agree_l0)
            .collect();
        let (mfit, sfit) = family_stats(&dfit);
        let headroom: Vec<f64> = rows.iter().map(|r| r.fit_agree_l0).collect();
        let pass = a_pass && b_pass && c_pass && d_pass;
        println!(
            "G2c {scenario}/{split}: agreement d {ma:+.4} +- {sa:.4} ({}), rank d {mr:+.4} +- {sr:.4} ({}), phi {phi_mean:.3} vs 2x {bar_mean:.3} ({}), retention {} | fit-row d {mfit:+.4} +- {sfit:.4}, lambda=0 fit agreement {:?} -> {}",
            if a_pass { "PASS" } else { "FAIL" },
            if b_pass { "PASS" } else { "FAIL" },
            if c_pass { "PASS" } else { "FAIL" },
            if d_pass { "PASS" } else { "FAIL" },
            headroom
                .iter()
                .map(|v| (v * 1000.0).round() / 1000.0)
                .collect::<Vec<_>>(),
            if pass { "PASS" } else { "FAIL" }
        );
        append_log(
            path,
            &json!({"row": "G2C_VERDICT", "scenario": scenario, "split": split,
                    "d_agreement": ma, "se_agreement": sa, "d_rank": mr, "se_rank": sr,
                    "phi": phi_mean, "phi_bar0": bar_mean,
                    "fit_agreement_d": mfit, "fit_agreement_se": sfit,
                    "fit_agreement_l0": headroom,
                    "a_pass": a_pass, "b_pass": b_pass, "c_pass": c_pass,
                    "d_pass": d_pass, "pass": pass}),
        )?;
    }

    // ---- G2c-d / G2c-e verdicts: G2c's clauses at the selected pair ----
    noninterp_verdict(path, "G2CD", "G2c-d: weaker base", &noninterp_d)?;
    noninterp_verdict(
        path,
        "G2CE",
        "G2c-e: weak base and short member budget",
        &noninterp_e,
    )?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    let log = "logs/pcnl_hap_gates/stage24_campaign.ndjson";
    let _ = std::fs::remove_file(log);

    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let dim = table.dim();
    let classes = table.classes();

    // ID scenario: all four classes; D_new carved from the train rows.
    let (id_fit, id_cal, id_new_x, id_new_y) = carve(&table, |_| true, dim, classes)?;
    let (id_test_x, id_test_y) = rows_where(&table, Split::Test, |_| true, dim);

    // Class-3 holdout: fit pool excludes class 3; D_new carved inside it.
    let mut pool_rows: Vec<(Vec<f32>, u32, bool)> = Vec::new();
    for split in [Split::Train, Split::Test] {
        let x = table.x(split);
        let y = table.y(split);
        for (i, &label) in y.iter().enumerate() {
            if label != HELD_OUT {
                pool_rows.push((
                    x[i * dim..(i + 1) * dim].to_vec(),
                    label,
                    split == Split::Test,
                ));
            }
        }
    }
    let hold_pool = EmbeddingTable::from_rows(dim, classes, &pool_rows)?;
    let (hold_fit, hold_cal, hold_new_x, hold_new_y) =
        carve(&hold_pool, |y| y != HELD_OUT, dim, classes)?;
    let (hold_id_x, hold_id_y) = rows_where(&table, Split::Test, |y| y != HELD_OUT, dim);
    let mut ood_x = Vec::new();
    let mut ood_y = Vec::new();
    for split in [Split::Train, Split::Test] {
        let (x, y) = rows_where(&table, split, |label| label == HELD_OUT, dim);
        ood_x.extend(x);
        ood_y.extend(y);
    }

    println!(
        "ID: fit {} / cal {} / D_new {} / test {} | HOLDOUT: fit {} / cal {} / D_new {} / id {} / ood {}",
        id_fit.y(Split::Train).len(),
        id_cal.y(Split::Train).len(),
        id_new_y.len(),
        id_test_y.len(),
        hold_fit.y(Split::Train).len(),
        hold_cal.y(Split::Train).len(),
        hold_new_y.len(),
        hold_id_y.len(),
        ood_y.len()
    );

    let scenarios: Vec<(
        &str,
        &EmbeddingTable,
        &EmbeddingTable,
        &[f32],
        &[u32],
        Vec<(&str, &[f32], &[u32])>,
    )> = vec![
        (
            "ID",
            &id_fit,
            &id_cal,
            id_new_x.as_slice(),
            id_new_y.as_slice(),
            vec![("test", id_test_x.as_slice(), id_test_y.as_slice())],
        ),
        (
            "HOLDOUT",
            &hold_fit,
            &hold_cal,
            hold_new_x.as_slice(),
            hold_new_y.as_slice(),
            vec![
                ("id", hold_id_x.as_slice(), hold_id_y.as_slice()),
                ("ood", ood_x.as_slice(), ood_y.as_slice()),
            ],
        ),
    ];

    let mut runs: Vec<(String, FamilyRun)> = Vec::new();
    for (scenario, fit, cal, new_x, new_y, evals) in &scenarios {
        println!("\n## scenario {scenario}");
        for &family in &FAMILIES {
            let r = run_family(scenario, family, fit, cal, new_x, new_y, evals)?;
            append_log(
                log,
                &json!({
                    "row": "STAGE24", "scenario": scenario, "family": family,
                    "prior_eval": r.prior_eval, "prior_ece": r.prior_ece,
                    "student_eval": r.student_eval, "student_ece": r.student_ece,
                    "kappa": r.kappas.iter().map(|k| json!({
                        "kappa": k.kappa, "dnew_before": k.dnew_before,
                        "dnew_after": k.dnew_after, "eval_before": k.eval_before,
                        "eval_after": k.eval_after, "tv_dir": k.tv_dir,
                        "tv_exact": k.tv_exact, "l_before": k.l_before, "l_after": k.l_after,
                    })).collect::<Vec<_>>(),
                    "a_test": r.a_test_nll, "b_test": r.b_test_nll,
                    "tv_a_b": r.tv_a_b, "tv_a_exact": r.tv_a_exact,
                    "tv_b_exact": r.tv_b_exact,
                }),
            )?;
            runs.push((scenario.to_string(), r));
        }
    }

    // ---- G3 ----
    println!("\n# G3 (student fidelity, predeclared tol {G3_NLL_TOL} NLL / {G3_ECE_TOL} ECE)");
    for (scenario, _, _, _, _, evals) in &scenarios {
        for (ei, (name, _, _)) in evals.iter().enumerate() {
            let d: Vec<f64> = runs
                .iter()
                .filter(|(s, _)| s == scenario)
                .map(|(_, r)| r.student_eval[ei] - r.prior_eval[ei])
                .collect();
            let de: Vec<f64> = runs
                .iter()
                .filter(|(s, _)| s == scenario)
                .map(|(_, r)| r.student_ece[ei] - r.prior_ece[ei])
                .collect();
            let (md, sd) = family_stats(&d);
            let (me, se) = family_stats(&de);
            let pass = md <= G3_NLL_TOL && me <= G3_ECE_TOL;
            println!(
                "G3 {scenario}/{name}: student-mixture dNLL {md:+.4} +- {sd:.4}, dECE {me:+.4} +- {se:.4} -> {}",
                if pass { "PASS" } else { "FAIL" }
            );
            append_log(
                log,
                &json!({"row": "G3", "scenario": scenario, "eval": name,
                        "d_nll": md, "se_nll": sd, "d_ece": me, "se_ece": se, "pass": pass}),
            )?;
        }
    }

    // ---- G4 ----
    println!("\n# G4 (update beats frozen on D_new at >= {G4_SE} se, no old-domain forgetting)");
    for (scenario, _, _, _, _, evals) in &scenarios {
        for (ki, kappa) in KAPPAS.iter().enumerate() {
            let d: Vec<f64> = runs
                .iter()
                .filter(|(s, _)| s == scenario)
                .map(|(_, r)| r.kappas[ki].dnew_after - r.kappas[ki].dnew_before)
                .collect();
            let (md, sd) = family_stats(&d);
            let beat = md <= -G4_SE * sd.max(1e-12);
            let mut forget_ok = true;
            let mut worst = (0.0f64, 0.0f64);
            for (ei, (name, _, _)) in evals.iter().enumerate() {
                let de: Vec<f64> = runs
                    .iter()
                    .filter(|(s, _)| s == scenario)
                    .map(|(_, r)| r.kappas[ki].eval_after[ei] - r.kappas[ki].eval_before[ei])
                    .collect();
                let (me, se) = family_stats(&de);
                if me > G4_SE * se.max(1e-12) && me > 0.0 {
                    forget_ok = false;
                    worst = (me, se);
                }
                let _ = name;
            }
            let pass = beat && forget_ok;
            println!(
                "G4 {scenario} k={kappa}: D_new dNLL {md:+.4} +- {sd:.4} -> {}; forgetting {}",
                if beat { "PASS" } else { "FAIL" },
                if forget_ok {
                    "PASS".to_string()
                } else {
                    format!("FAIL ({:+.4} +- {:.4})", worst.0, worst.1)
                }
            );
            append_log(
                log,
                &json!({"row": "G4", "scenario": scenario, "kappa": kappa,
                        "d_new": md, "se_new": sd, "beat": beat,
                        "forget_ok": forget_ok, "pass": pass}),
            )?;
        }
    }

    // ---- P4 (order) family-clustered ----
    println!("\n# P4 order comparison (ID, kappa=10)");
    let a: Vec<f64> = runs
        .iter()
        .filter(|(s, _)| s == "ID")
        .map(|(_, r)| r.a_test_nll)
        .collect();
    let b: Vec<f64> = runs
        .iter()
        .filter(|(s, _)| s == "ID")
        .map(|(_, r)| r.b_test_nll)
        .collect();
    let tvab: Vec<f64> = runs
        .iter()
        .filter(|(s, _)| s == "ID")
        .map(|(_, r)| r.tv_a_b)
        .collect();
    let ta: Vec<f64> = runs
        .iter()
        .filter(|(s, _)| s == "ID")
        .map(|(_, r)| r.tv_a_exact)
        .collect();
    let tb: Vec<f64> = runs
        .iter()
        .filter(|(s, _)| s == "ID")
        .map(|(_, r)| r.tv_b_exact)
        .collect();
    let diffs: Vec<f64> = b.iter().zip(&a).map(|(y, x)| y - x).collect();
    let (ma, sa) = family_stats(&a);
    let (mb, sb) = family_stats(&b);
    let (md, sd) = family_stats(&diffs);
    let (mt, st) = family_stats(&tvab);
    let (mta, _) = family_stats(&ta);
    let (mtb, _) = family_stats(&tb);
    println!(
        "A (distill->update) {ma:.4} +-{sa:.4} | B (reweight->distill) {mb:.4} +-{sb:.4} | B-A {md:+.4} +-{sd:.4} | TV(A,B) {mt:.4} +-{st:.4} | D_new TV to q_exact: A {mta:.4}, B {mtb:.4}"
    );
    append_log(
        log,
        &json!({"row": "P4", "a": ma, "b": mb, "b_minus_a": md, "se": sd,
                "tv_a_b": mt, "tv_a_exact": mta, "tv_b_exact": mtb}),
    )?;

    // ---- G5 ----
    synthetic_g5(log)?;

    // ---- G3b(f) and QAT-lite (Stage 2b item 9): matched served bytes ----
    let bytes_log = "logs/pcnl_hap_gates/stage2b_bytes.ndjson";
    let _ = std::fs::remove_file(bytes_log);
    g3bf_qat(bytes_log, &scenarios)?;

    // ---- the two grid points the Stage 2–4 run left unrun: M=100 and eps ----
    let m_eps_log = "logs/pcnl_hap_gates/m_eps.ndjson";
    let _ = std::fs::remove_file(m_eps_log);
    m_eps_curve(m_eps_log)?;

    // ---- Stage 5 (amendment 2026-12-12b): G2b and G3c repair arms ----
    let repair_log = "logs/pcnl_hap_gates/repair_arms.ndjson";
    let _ = std::fs::remove_file(repair_log);
    repair_arms(repair_log)?;

    // ---- shift stream: 20NG -> AG News, four rounds, M=3 ----
    shift_stream(log)?;

    println!("\nwrote {log}");
    Ok(())
}

/// The plan's §5(c) shift stream: rounds 0–1 are 20NG class pairs, rounds 2–3
/// AG News class pairs, and the same student absorbs each round's $D_\\text{new}$
/// in order. Retention is measured on every earlier round's test slice.
fn shift_stream(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ng = EmbeddingTable::load(std::path::Path::new(
        "docs/fixtures/ultrabert_20ng4_embeddings.safetensors",
    ))?;
    let ag = EmbeddingTable::load(std::path::Path::new(
        "docs/fixtures/ultrabert_agnews_embeddings.safetensors",
    ))?;
    let dim = ng.dim();
    let classes = ng.classes();
    let rounds: Vec<(u32, u32, &EmbeddingTable)> =
        vec![(0, 1, &ng), (2, 3, &ng), (0, 1, &ag), (2, 3, &ag)];
    println!("\n# Shift stream (20NG -> AG News, 4 rounds, M=3, kappa=10)");
    let mut per_round: Vec<Vec<f64>> = vec![Vec::new(); rounds.len()];
    let mut retention: Vec<Vec<f64>> = vec![Vec::new(); rounds.len()];
    for &family in &FAMILIES {
        let head = MlpHeadPotential::new_with_loss(&ng, &HIDDEN, LossKind::Nll)?;
        let base = Base::from_flat(
            &train_base(&head, head.flat_size(), BASE_SEED),
            &head.layers(),
        );
        // Cold start: fit the members on round 0's fit rows only.
        let (fit0, cal0, _new0x, _new0y) = carve(&ng, |y| y <= 1, dim, classes)?;
        let fit_x = fit0.x(Split::Train);
        let fit_y = fit0.y(Split::Train);
        let seeds: Vec<u64> = (0..3u64).map(|k| family + 11 * k).collect();
        let l0: Vec<Member> = seeds
            .iter()
            .map(|&s| train_member(s, &base, fit_x, fit_y, fit_y.len(), None))
            .collect();
        let mut spreads = Vec::new();
        for i in 0..l0.len() {
            for j in (i + 1)..l0.len() {
                spreads.push(dw_between(&l0[i].delta, &l0[j].delta));
            }
        }
        let h = median(spreads).max(1e-12);
        let phi_bar0 = l0.iter().map(|m| m.phi).sum::<f64>() / l0.len() as f64;
        let mut by_phi: Vec<usize> = (0..l0.len()).collect();
        by_phi.sort_by(|&a, &b| {
            l0[a]
                .phi
                .partial_cmp(&l0[b].phi)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let buffer: Vec<DMatrix<f64>> = by_phi
            .iter()
            .take(3)
            .map(|&i| l0[i].delta.clone())
            .collect();
        let members: Vec<Member> = seeds
            .iter()
            .map(|&s| {
                train_member(
                    s,
                    &base,
                    fit_x,
                    fit_y,
                    fit_y.len(),
                    Some((buffer.as_slice(), h, LAM_FRAC * phi_bar0)),
                )
            })
            .collect();
        let member_probs = |x: &[f32], rows: usize| -> Vec<Vec<Vec<f64>>> {
            members
                .iter()
                .map(|m| probs_and_hidden(m, &base, x, rows))
                .collect()
        };
        let cal_x = cal0.x(Split::Train);
        let cal_y = cal0.y(Split::Train);
        let y_cal: Vec<usize> = cal_y.iter().map(|&y| y as usize).collect();
        let cal_logp: Vec<Vec<Vec<f64>>> = member_probs(cal_x, cal_y.len())
            .iter()
            .map(|p| logp(p))
            .collect();
        let mut prior = EnsemblePrior::new(format!("shift-f{family}"), seeds.clone(), EPSILON)?;
        prior.fit_temperatures(&cal_logp, &y_cal)?;
        let predictive = |lp: &[Vec<Vec<f64>>]| -> Vec<Vec<f64>> {
            let rows = lp[0].len();
            (0..rows)
                .map(|r| {
                    let z: Vec<Vec<f64>> = lp.iter().map(|m| m[r].clone()).collect();
                    prior.predictive_from_logits(&z).expect("predictive")
                })
                .collect()
        };
        let fit_logp: Vec<Vec<Vec<f64>>> = member_probs(fit_x, fit_y.len())
            .iter()
            .map(|p| logp(p))
            .collect();
        let p_fit = predictive(&fit_logp);
        let data: Vec<(Vec<f64>, Vec<f64>)> = (0..fit_y.len())
            .map(|r| {
                let x: Vec<f64> = fit_x[r * dim..(r + 1) * dim]
                    .iter()
                    .map(|v| f64::from(*v))
                    .collect();
                (x, p_fit[r].clone())
            })
            .collect();
        let mut student =
            fit_softmax_student(dim, classes, &data, STUDENT_EPOCHS, STUDENT_LR)?.student;
        // Round test slices: the class pair's test rows in the round's domain.
        let slices: Vec<(Vec<f32>, Vec<u32>)> = rounds
            .iter()
            .map(|&(c0, c1, t)| rows_where(t, Split::Test, |y| y == c0 || y == c1, dim))
            .collect();
        let mut before: Vec<f64> = slices
            .iter()
            .map(|(x, y)| {
                metrics(
                    &(0..y.len())
                        .map(|r| {
                            let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                                .iter()
                                .map(|v| f64::from(*v))
                                .collect();
                            student.probs(&row).expect("probs")
                        })
                        .collect::<Vec<_>>(),
                    y,
                )
                .nll
            })
            .collect();
        for (ri, &(c0, c1, t)) in rounds.iter().enumerate() {
            let (_, _, new_x, new_y) = carve(t, |y| y == c0 || y == c1, dim, classes)?;
            let n_new = new_y.len();
            let lp: Vec<Vec<Vec<f64>>> = member_probs(&new_x, n_new)
                .iter()
                .map(|p| logp(p))
                .collect();
            let p_prior = predictive(&lp);
            let counts_rows: Vec<Vec<f64>> = new_y
                .iter()
                .map(|&y| counts(&[y as usize], classes))
                .collect();
            let rows: Vec<Vec<f64>> = (0..n_new)
                .map(|r| {
                    new_x[r * dim..(r + 1) * dim]
                        .iter()
                        .map(|v| f64::from(*v))
                        .collect()
                })
                .collect();
            spu_fit(
                &mut student,
                &rows,
                &counts_rows,
                &p_prior,
                10.0,
                SPU_EPOCHS,
                SPU_LR,
            );
            // Retention on every slice after the update.
            let after: Vec<f64> = slices
                .iter()
                .map(|(x, y)| {
                    metrics(
                        &(0..y.len())
                            .map(|r| {
                                let row: Vec<f64> = x[r * dim..(r + 1) * dim]
                                    .iter()
                                    .map(|v| f64::from(*v))
                                    .collect();
                                student.probs(&row).expect("probs")
                            })
                            .collect::<Vec<_>>(),
                        y,
                    )
                    .nll
                })
                .collect();
            let d: f64 = after.iter().sum::<f64>() / after.len() as f64
                - before.iter().sum::<f64>() / before.len() as f64;
            per_round[ri].push(d);
            // Forgetting: mean change on slices strictly before this round.
            if ri > 0 {
                let old: f64 = after[..ri]
                    .iter()
                    .zip(&before[..ri])
                    .map(|(a, b)| a - b)
                    .sum::<f64>()
                    / ri as f64;
                retention[ri].push(old);
            }
            println!(
                "[STREAM F{family} r{ri}] overall dNLL {d:+.4} | slice NLL {:?}",
                after
                    .iter()
                    .map(|v| (v * 1000.0).round() / 1000.0)
                    .collect::<Vec<_>>()
            );
            before = after.clone();
            append_log(
                path,
                &json!({"row": "STREAM", "family": family, "round": ri,
                        "d_nll_mean": d, "slice_nll": after}),
            )?;
        }
    }
    for (ri, d) in per_round.iter().enumerate() {
        let (m, se) = family_stats(d);
        println!("  [stream round {ri}] family dNLL {m:+.4} +- {se:.4}");
    }
    for (ri, d) in retention.iter().enumerate().skip(1) {
        if d.is_empty() {
            continue;
        }
        let (m, se) = family_stats(d);
        println!("  [stream retention after round {ri}] old-slice dNLL {m:+.4} +- {se:.4}");
        append_log(
            path,
            &json!({"row": "STREAM_RETENTION", "round": ri, "d_nll": m, "se": se}),
        )?;
    }
    Ok(())
}
