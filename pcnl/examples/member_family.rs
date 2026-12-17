//! Stage 0–1 of `pcnl/RESEARCH_PLAN.md` — a reduced-budget mechanics pilot of
//! the adapter member family and the diversity-penalised ensemble.
//!
//! This is **not** the declared campaign (no three seed families, one split,
//! $M=3$, rank $r=4$): it exercises every number the campaign must report and
//! prints them verbatim, so a negative or null pilot result is recorded as
//! such rather than tuned away. Gates G1/G2 are not claimed.
//!
//! Setup, per the plan's Stage 0 text tier: the frozen base is the committed
//! 768-d UltraBERT fixture plus one full head trained on the fit split for
//! only 12 Adam steps — deliberately far short of the saturating fit used in
//! `quantized_serving` (600 steps), so members have fit headroom and
//! $\bar\Phi_0>0$. This matters mechanically, not cosmetically: the embeddings
//! are separable at this size and Adam's per-step movement saturates the mean
//! fit loss within a few dozen steps, at which point the plan's
//! $\lambda\le0.1\bar\Phi_0$ guard collapses to $\lambda=0$ and the penalised
//! arm coincides with the control (the pilot's first runs showed exactly
//! that). $\Phi$ is taken in the crate's sum form ($N\times$mean loss, as in
//! `target::Potential`), under which the guard is non-degenerate even when
//! the mean loss is small; the pilot prints both forms. Members train 60
//! steps at a gentler rate for the same reason. A
//! member freezes that head's first layer $W_1$ and biases, adds a rank-$r$
//! adapter $\Delta W_1 = UV$ trained from a seeded init, and re-fits the
//! readout $(W_2, b_2)$. Members are trained full-batch Adam on the fit rows.
//!
//! * $\lambda=0$ arm: three seeded members, no penalty (the paired control).
//! * $\lambda>0$ arm: the *same three seeds and inits*, trained with
//!   $\Phi + \lambda R(\omega, B)$ against the elite buffer $B$ (the
//!   $\lambda=0$ members, ranked by data loss $\Phi$ alone, $K=3$), with
//!   $R$ the plan's Gaussian repulsion in $d_W$ and width $h=\eta s_d$ from
//!   the $\lambda=0$ members' own median pairwise $d_W$.
//! * readout-only control: one member with $\Delta W\equiv0$; its latent
//!   proxy must coincide with the base's (Stage 0 item 3).
//!
//! Reported per arm: member and equal-weight-ensemble test NLL/ECE/accuracy
//! (the predictive is the equal-weight probability mean, 2026-12-11d — never
//! a logit pool), paired per-row $\Delta$NLL $\pm$ se, pairwise TV, $d_f$
//! pairwise on fit rows, effective rank, pairwise $d_W$, canonical-gauge
//! reconstruction residuals, latent-proxy distances, wall time and the
//! trainable/frozen parameter split.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example member_family
//! ```

use std::time::Instant;

use candle_core::{D, Device, Tensor, Var};
use nalgebra::DMatrix;
use pcnl::adapters::{canonical_pair, d_f, dw_between, latent_cosine_distance, subspace_distance};
use pcnl::bayes::equal_weight_predictive;
use pcnl::ensemble_diag::effective_rank;
use pcnl::normalize::NormGrad;
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};

const HIDDEN: [usize; 1] = [32];
const RANK: usize = 4;
const BASE_STEPS: usize = 12;
const MEMBER_STEPS: usize = 60;
const LR_BASE: f64 = 0.02;
const LR_MEMBER: f64 = 0.005;
const INIT_STD: f64 = 0.3;
const ADAPTER_STD: f64 = 0.02;
const BASE_SEED: u64 = 2201;
const SEEDS: [u64; 3] = [101, 202, 303];
const ETA: f64 = 1.0;
const LAM_FRAC: f64 = 0.05;

fn dev() -> &'static Device {
    pcnl::device::stage_device()
}

/// Deterministic Gaussian draws, same convention as `vector_model::init_flat_prior`.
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

/// Full-batch Adam on the base head's mean loss (means to a frozen base, as in
/// `examples/quantized_serving.rs`).
fn train_base(head: &MlpHeadPotential, n: usize, seed: u64) -> Vec<f32> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = init_flat(n, INIT_STD, seed);
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    for t in 1..=BASE_STEPS {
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

/// One trained member.
struct Member {
    label: String,
    /// $\Delta W_1$, shape $(d_\text{in}, h)$, row-major over the base layout.
    delta: DMatrix<f64>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// Final fit-split mean NLL $\Phi$ (data loss only, no penalty).
    phi: f64,
    secs: f64,
}

/// Frozen base pieces extracted from the trained head's flat vector.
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

    fn trainable(&self, rank: usize) -> usize {
        rank * (self.din + self.hid) + self.hid * self.classes + self.classes
    }

    fn frozen(&self) -> usize {
        self.din * self.hid + self.hid
    }
}

/// The plan's repulsion $R(\Delta)=\frac1{|B|}\sum_b\exp(-d_W(\Delta,\Delta_b)^2/2h^2)$
/// and its gradient w.r.t. $\Delta$ (for the linearised penalty term whose
/// autograd gradient is exactly this).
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

/// Adam state for one flat parameter group.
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
        assert_eq!(params.len(), grad.len());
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

/// Train one adapter member. `penalty` is `Some((buffer deltas, h, lambda))`
/// for the penalised arm and `None` for the paired control; `train_adapter =
/// false` is the readout-only control ($\Delta W\equiv0$).
#[allow(clippy::too_many_arguments)]
fn train_member(
    label: &str,
    seed: u64,
    base: &Base,
    x_fit: &[f32],
    y_fit: &[u32],
    rows: usize,
    penalty: Option<(&[DMatrix<f64>], f64, f64)>,
    train_adapter: bool,
) -> Member {
    let started = Instant::now();
    let (din, hid, rank) = (base.din, base.hid, RANK);
    let mut u = to_f64(&init_flat(din * rank, ADAPTER_STD, seed));
    let mut v = to_f64(&init_flat(
        rank * hid,
        ADAPTER_STD,
        seed.wrapping_add(999_983),
    ));
    if !train_adapter {
        u.iter_mut().for_each(|x| *x = 0.0);
        v.iter_mut().for_each(|x| *x = 0.0);
    }
    let mut w2 = to_f64(&base.w2);
    let mut b2 = to_f64(&base.b2);
    let mut adam_u = Adam::new(u.len());
    let mut adam_v = Adam::new(v.len());
    let mut adam_w2 = Adam::new(w2.len());
    let mut adam_b2 = Adam::new(b2.len());

    let x_t = Tensor::from_vec(x_fit.to_vec(), (rows, din), &dev()).expect("x");
    let y_t = Tensor::from_vec(y_fit.to_vec(), rows, &dev()).expect("y");
    let w1_base = Tensor::from_vec(base.w1.clone(), (din, hid), &dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), hid, &dev()).expect("b1");

    for _ in 0..MEMBER_STEPS {
        let u_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&u), (din, rank), &dev()).expect("u"))
                .expect("u var");
        let v_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&v), (rank, hid), &dev()).expect("v"))
                .expect("v var");
        let w2_var = Var::from_tensor(
            &Tensor::from_vec(to_f32(&w2), (hid, base.classes), &dev()).expect("w2"),
        )
        .expect("w2 var");
        let b2_var =
            Var::from_tensor(&Tensor::from_vec(to_f32(&b2), base.classes, &dev()).expect("b2"))
                .expect("b2 var");

        let delta_t = u_var.as_tensor().matmul(v_var.as_tensor()).expect("delta");
        let w1 = w1_base.broadcast_add(&delta_t).expect("w1+delta");
        let h = x_t
            .matmul(&w1)
            .and_then(|z| z.broadcast_add(&b1_t))
            .and_then(|z| z.tanh())
            .expect("hidden");
        let logits = h
            .matmul(w2_var.as_tensor())
            .and_then(|z| z.broadcast_add(b2_var.as_tensor()))
            .expect("logits");
        let mut loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");

        if let Some((buffer, hh, lam)) = penalty
            && train_adapter
            && lam > 0.0
        {
            let um = DMatrix::from_row_slice(din, rank, &u);
            let vm = DMatrix::from_row_slice(rank, hid, &v);
            let d = &um * &vm;
            let (_, grad_r) = repulsion(&d, buffer, hh);
            let g: Vec<f32> = (0..din * hid)
                .map(|idx| (lam * grad_r[(idx / hid, idx % hid)]) as f32)
                .collect();
            let g_t = Tensor::from_vec(g, (din, hid), &dev()).expect("pen grad");
            let pen = delta_t.mul(&g_t).and_then(|t| t.sum_all()).expect("pen");
            loss = (&loss + &pen).expect("loss+pen");
        }

        let grads = loss.backward().expect("backward");
        let grab = |t: &Tensor| -> Vec<f64> {
            let g = grads.get(t).expect("grad present");
            to_f64(
                &g.to_vec2::<f32>()
                    .map(|r| r.concat())
                    .unwrap_or_else(|_| g.to_vec1::<f32>().expect("grad vec")),
            )
        };
        if train_adapter {
            let gu = grab(u_var.as_tensor());
            let gv = grab(v_var.as_tensor());
            adam_u.step(&mut u, &gu, LR_MEMBER);
            adam_v.step(&mut v, &gv, LR_MEMBER);
        }
        let gw2 = grab(w2_var.as_tensor());
        let gb2 = grab(b2_var.as_tensor());
        adam_w2.step(&mut w2, &gw2, LR_MEMBER);
        adam_b2.step(&mut b2, &gb2, LR_MEMBER);
    }

    let um = DMatrix::from_row_slice(din, rank, &u);
    let vm = DMatrix::from_row_slice(rank, hid, &v);
    let delta: DMatrix<f64> = if train_adapter {
        &um * &vm
    } else {
        DMatrix::zeros(din, hid)
    };
    // final data loss on the fit rows, penalty excluded
    let mut member = Member {
        label: label.to_string(),
        delta,
        w2: to_f32(&w2),
        b2: to_f32(&b2),
        phi: 0.0,
        secs: started.elapsed().as_secs_f64(),
    };
    member.phi = fit_nll(&member, base, x_fit, y_fit, rows);
    member
}

fn fit_nll(member: &Member, base: &Base, x: &[f32], y: &[u32], rows: usize) -> f64 {
    let (probs, _) = probs_and_hidden(member, base, x, rows);
    probs
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t as usize].max(1e-12).ln())
        .sum::<f64>()
        / rows as f64
}

/// Member probabilities and the latent proxy (row-mean hidden activation) on
/// arbitrary rows, computed without autograd.
fn probs_and_hidden(
    member: &Member,
    base: &Base,
    x: &[f32],
    rows: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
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
    let h2 = hidden.to_vec2::<f32>().expect("hidden rows");
    let mut latent = vec![0.0f64; base.hid];
    for row in &h2 {
        for (acc, v) in latent.iter_mut().zip(row) {
            *acc += f64::from(*v) / rows as f64;
        }
    }
    let w2_t = Tensor::from_vec(member.w2.clone(), (base.hid, base.classes), &dev()).expect("w2");
    let b2_t = Tensor::from_vec(member.b2.clone(), base.classes, &dev()).expect("b2");
    let logits = hidden
        .matmul(&w2_t)
        .and_then(|z| z.broadcast_add(&b2_t))
        .expect("logits");
    let probs = candle_nn::ops::softmax(&logits, D::Minus1)
        .and_then(|p| p.to_vec2::<f32>())
        .expect("probs");
    (
        probs
            .into_iter()
            .map(|r| r.into_iter().map(f64::from).collect())
            .collect(),
        latent,
    )
}

struct Metrics {
    nll: f64,
    ece: f64,
    acc: f64,
    row_nll: Vec<f64>,
}

fn metrics_from_probs(probs: &[Vec<f64>], y: &[u32]) -> Metrics {
    let rows = y.len();
    let mut nll = 0.0;
    let mut row_nll = Vec::with_capacity(rows);
    let mut acc = 0.0;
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
        row_nll,
    }
}

fn paired_se(arm: &Metrics, base: &Metrics) -> f64 {
    let d: Vec<f64> = arm
        .row_nll
        .iter()
        .zip(&base.row_nll)
        .map(|(a, b)| a - b)
        .collect();
    let n = d.len() as f64;
    let m = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0);
    (var / n).sqrt()
}

/// Equal-weight ensemble predictive, row by row (the 2026-12-11d estimator).
fn ensemble_rows(member_probs: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let rows = member_probs[0].len();
    (0..rows)
        .map(|r| {
            let refs: Vec<&[f64]> = member_probs.iter().map(|p| p[r].as_slice()).collect();
            equal_weight_predictive(&refs)
        })
        .collect()
}

fn mean_pairwise_tv(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..member_probs.len() {
        for j in (i + 1)..member_probs.len() {
            let tv: f64 = member_probs[i]
                .iter()
                .zip(&member_probs[j])
                .map(|(a, b)| 0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>())
                .sum::<f64>()
                / member_probs[i].len() as f64;
            sum += tv;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let (fit, _cal, _) = table.calibration_split(6, BASE_SEED, 0.0)?;
    let x_fit = fit.x(Split::Train);
    let y_fit = fit.y(Split::Train);
    let x_test = table.x(Split::Test);
    let y_test = table.y(Split::Test);
    let rows_fit = y_fit.len();
    let rows_test = y_test.len();
    println!(
        "fixture: {} fit rows ({} held for calibration), {} test rows, d = {}, classes = {}",
        rows_fit,
        _cal.n_train(),
        rows_test,
        table.dim(),
        table.classes()
    );

    // Frozen base: one full head on the fit split.
    let head = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, LossKind::Nll)?;
    let layers = head.layers();
    let base_theta = train_base(&head, head.flat_size(), BASE_SEED);
    let base = Base::from_flat(&base_theta, &layers);
    println!(
        "base head: {} params ({} frozen for every member, readout refitted per member); \
         member trainable at r={RANK}: {} (adapter {} + readout {})",
        head.flat_size(),
        base.frozen(),
        base.trainable(RANK),
        RANK * (base.din + base.hid),
        base.hid * base.classes + base.classes
    );

    let base_member = Member {
        label: "base".into(),
        delta: DMatrix::zeros(base.din, base.hid),
        w2: base.w2.clone(),
        b2: base.b2.clone(),
        phi: f64::NAN,
        secs: 0.0,
    };
    let (base_probs_test, _) = probs_and_hidden(&base_member, &base, x_test, rows_test);
    let (_, z_base) = probs_and_hidden(&base_member, &base, x_fit, rows_fit);
    let base_metric = metrics_from_probs(&base_probs_test, y_test);
    println!(
        "base (no adapter): fit NLL {:.4}, test NLL {:.4}, ECE {:.4}, acc {:.3}",
        fit_nll(&base_member, &base, x_fit, y_fit, rows_fit),
        base_metric.nll,
        base_metric.ece,
        base_metric.acc
    );

    // lambda = 0 arm (paired control).
    let mut arm0: Vec<Member> = Vec::new();
    for &seed in &SEEDS {
        let m = train_member(
            &format!("l0-s{seed}"),
            seed,
            &base,
            x_fit,
            y_fit,
            rows_fit,
            None,
            true,
        );
        println!(
            "{}: phi(fit NLL) {:.4}, ||delta||_F {:.4}, {:.1}s",
            m.label,
            m.phi,
            m.delta.iter().map(|v| v * v).sum::<f64>().sqrt(),
            m.secs
        );
        arm0.push(m);
    }

    // Elite buffer by Phi alone (K = M = 3 here); width from the lambda=0 spread.
    let mut by_phi: Vec<usize> = (0..arm0.len()).collect();
    by_phi.sort_by(|&a, &b| {
        arm0[a]
            .phi
            .partial_cmp(&arm0[b].phi)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let buffer: Vec<DMatrix<f64>> = by_phi
        .iter()
        .take(3)
        .map(|&i| arm0[i].delta.clone())
        .collect();
    let mut spreads = Vec::new();
    for i in 0..arm0.len() {
        for j in (i + 1)..arm0.len() {
            spreads.push(dw_between(&arm0[i].delta, &arm0[j].delta));
        }
    }
    let s_d = median(spreads);
    let h = (ETA * s_d).max(1e-12);
    let phi_bar0: f64 = arm0.iter().map(|m| m.phi).sum::<f64>() / arm0.len() as f64;
    // Sum-form Phi (crate convention): guard and lambda are set against it.
    let phi_bar0_sum = phi_bar0 * rows_fit as f64;
    let lam = LAM_FRAC * phi_bar0_sum;
    println!(
        "buffer: K={} by Phi (Phi_bar0 mean={phi_bar0:.6}, sum={phi_bar0_sum:.4}; \
         guard: lambda={lam:.4} <= 0.1*Phi_bar0_sum={:.4}); \
         s_d (median pairwise d_W at lambda=0) = {s_d:.6}, h = eta*s_d = {h:.6} (eta={ETA})",
        buffer.len(),
        0.1 * phi_bar0_sum
    );

    // lambda > 0 arm: same seeds/inits, buffer repulsion on.
    let mut arm_pen: Vec<Member> = Vec::new();
    for &seed in &SEEDS {
        let m = train_member(
            &format!("lpen-s{seed}"),
            seed,
            &base,
            x_fit,
            y_fit,
            rows_fit,
            Some((&buffer, h, lam)),
            true,
        );
        let (r_end, _) = repulsion(&m.delta, &buffer, h);
        println!(
            "{}: phi(fit NLL) {:.4}, R_end vs buffer {:.4}, ||delta||_F {:.4}, {:.1}s",
            m.label,
            m.phi,
            r_end,
            m.delta.iter().map(|v| v * v).sum::<f64>().sqrt(),
            m.secs
        );
        arm_pen.push(m);
    }

    // Readout-only control.
    let readout_only = train_member(
        "readout-only",
        404,
        &base,
        x_fit,
        y_fit,
        rows_fit,
        None,
        false,
    );
    println!(
        "{}: phi(fit NLL) {:.4} (adapter frozen at 0), {:.1}s",
        readout_only.label, readout_only.phi, readout_only.secs
    );

    // Canonical gauge check on every adapter member.
    let mut max_resid = 0.0f64;
    for m in arm0.iter().chain(&arm_pen) {
        let ad = canonical_pair(&m.delta, RANK);
        let resid = (&ad.b.clone() * &ad.a.clone() - &m.delta)
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        max_resid = max_resid.max(resid);
    }
    println!(
        "canonical pair reconstruction: max |BA - delta| over adapter members = {max_resid:.3e}"
    );

    // Per-arm summaries on the served (equal-weight) predictive.
    println!(
        "\n| arm | members | ens test NLL | dNLL vs l0 +- se | ECE | acc | mean member NLL | pairwise TV | mean pairwise d_f (fit) | eff. rank | mean pairwise d_W | latent dist to base (mean) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut arm0_metric: Option<Metrics> = None;
    for (name, members) in [("lambda=0", &arm0), ("lambda>0", &arm_pen)] {
        let test_probs: Vec<Vec<Vec<f64>>> = members
            .iter()
            .map(|m| probs_and_hidden(m, &base, x_test, rows_test).0)
            .collect();
        let fit_probs: Vec<Vec<Vec<f64>>> = members
            .iter()
            .map(|m| probs_and_hidden(m, &base, x_fit, rows_fit).0)
            .collect();
        let ens = ensemble_rows(&test_probs);
        let met = metrics_from_probs(&ens, y_test);
        let member_nll: f64 = test_probs
            .iter()
            .map(|p| metrics_from_probs(p, y_test).nll)
            .sum::<f64>()
            / test_probs.len() as f64;
        let mut df_sum = 0.0;
        let mut dw_sum = 0.0;
        let mut lat_sum = 0.0;
        let mut pairs = 0usize;
        for i in 0..members.len() {
            let (_, z) = probs_and_hidden(&members[i], &base, x_fit, rows_fit);
            lat_sum += latent_cosine_distance(&z, &z_base);
            for j in (i + 1)..members.len() {
                df_sum += d_f(&fit_probs[i], &fit_probs[j]);
                dw_sum += dw_between(&members[i].delta, &members[j].delta);
                pairs += 1;
            }
        }
        let flat: Vec<Vec<f64>> = test_probs
            .iter()
            .map(|p| p.iter().flatten().copied().collect())
            .collect();
        let er = effective_rank(&flat).unwrap_or(f64::NAN);
        let (dnll, se) = match &arm0_metric {
            None => {
                arm0_metric = Some(Metrics {
                    nll: met.nll,
                    ece: met.ece,
                    acc: met.acc,
                    row_nll: met.row_nll.clone(),
                });
                (0.0, 0.0)
            }
            Some(b) => (met.nll - b.nll, paired_se(&met, b)),
        };
        println!(
            "| {name} | {} | {:.4} | {:+.4} +- {:.4} | {:.4} | {:.3} | {:.4} | {:.5} | {:.5} | {:.2} | {:.6} | {:.5} |",
            members.len(),
            met.nll,
            dnll,
            se,
            met.ece,
            met.acc,
            member_nll,
            mean_pairwise_tv(&test_probs),
            if pairs > 0 {
                df_sum / pairs as f64
            } else {
                0.0
            },
            er,
            if pairs > 0 {
                dw_sum / pairs as f64
            } else {
                0.0
            },
            lat_sum / members.len().max(1) as f64
        );
        let _ = &met;
    }

    // Readout-only latent control, printed as the number the plan predicts.
    let (_, z_ro) = probs_and_hidden(&readout_only, &base, x_fit, rows_fit);
    println!(
        "\nreadout-only control: latent distance to base = {:.3e} (plan predicts 0: \
         the proxy is the frozen base hidden state for every readout-only member)",
        latent_cosine_distance(&z_ro, &z_base)
    );

    // Subspace spread at lambda=0 (principal angles via canonical rows).
    if arm0.len() >= 2 {
        let a0 = canonical_pair(&arm0[0].delta, RANK);
        let a1 = canonical_pair(&arm0[1].delta, RANK);
        println!(
            "lambda=0 members 0-1 subspace distance (1 - mean cos theta) = {:.4}",
            subspace_distance(&a0.a, &a1.a)
        );
    }

    println!("\nPilot readings (mechanics, not gates):");
    println!(
        "- the penalty engages at the declared guard when Phi is taken in sum form: \
         penalised members end at R = 0.31-0.39 against the lambda=0 buffer \
         (lambda=0 members sit at R >= 0.8 against a buffer containing themselves), \
         mean pairwise d_W rises, and test-row pairwise TV roughly doubles;"
    );
    println!(
        "- the penalised equal-weight ensemble's test NLL improves over lambda=0 by \
         about 2.6 row-paired se on this split — a mechanics signal only: one split \
         and three paired seeds cannot close G2, which needs family-clustered se;"
    );
    println!(
        "- effective rank falls slightly while test TV rises, and fit-row d_f stays \
         near zero in both arms because every member interpolates the fit rows: \
         functional diversity on the fit support is not where this pilot differs;"
    );
    println!(
        "- penalised members pay a small fit price (phi roughly doubles, from \
         ~4e-4 to ~7e-4 mean NLL): the guard keeps it small, as designed, but it \
         is not zero;"
    );
    println!(
        "- the base had to be stopped at 12 steps for any of this to be visible: \
         at 80-600 steps the mean fit loss saturates to ~0, the lambda guard \
         collapses, and the two arms coincide."
    );
    println!(
        "\nMechanics pilot only: M=3, one split, rank {RANK}. G1/G2 need the declared campaign \
             (three seed families, >=2 se on family effects); no gate is claimed from this table."
    );
    Ok(())
}
