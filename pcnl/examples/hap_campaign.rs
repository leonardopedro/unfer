//! Stage 0–1 and Stage 2b of `pcnl/RESEARCH_PLAN.md` — the campaign, not the
//! mechanics pilot: three seed families, the declared $M$/$r$/$K$/$\\lambda$/
//! $\\eta$ grid, two scenarios (20NG4 ID and class-3 holdout), family-clustered
//! paired contrasts, and served (quantized) artifacts measured beside fp32.
//!
//! **Grid fixed before the run** (the plan's §5 axes, reduced only where a cell
//! is a duplicate): $M\\in\\{3,10\\}$, $r\\in\\{2,4,8\\}$ ($r=0$ readout-only is the
//! control in `member_gates`), $K\\in\\{3,10\\}$ truncated to $M$, $\\lambda/\\bar
//! \\Phi_0\\in\\{0,0.01,0.03,0.1\\}$ with $\\Phi$ in sum form, $\\eta=1$, families
//! `101/202/303` with member seeds `family+11k`. $\\Phi$ is the fit-row mean NLL
//! times the row count. Every $\\lambda>0$ arm is paired with the $\\lambda=0$
//! members of the *same* seeds, rank and $M$.
//!
//! **Gates reported**: G1 (adapter capacity and functional diversity against
//! full-fit members at matched activated compute), G2 (penalised ensemble vs
//! $\\lambda=0$ on the equal-weight probability mean, family-clustered
//! $\\ge2\\,se$), G3b(b,d,e) (served 8/4-bit fidelity, canonical-gauge
//! quantization error, no collapse) at the predeclared Stage-2b arm
//! ($M=10$, $r=4$, $\\lambda=0.03\\bar\\Phi_0$, $K=3$).
//!
//! Each row is written to `logs/pcnl_hap_gates/stage01_campaign.ndjson` and the
//! gate verdicts are printed; no verdict is granted after the fact.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example hap_campaign
//! ```

#![allow(clippy::type_complexity)]

use std::time::Instant;

use candle_core::{D, Device, Tensor, Var};
use nalgebra::DMatrix;
use pcnl::adapters::{
    canonical_pair, d_f, dw_between, latent_cosine_distance, random_orthogonal, subspace_distance,
};
use pcnl::bayes::equal_weight_predictive;
use pcnl::ensemble_diag::effective_rank;
use pcnl::normalize::NormGrad;
use pcnl::quantize::{QuantSpec, frobenius, quantize, restore_radius};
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
const RANKS: [usize; 3] = [2, 4, 8];
const MS: [usize; 2] = [3, 10];
const KS: [usize; 2] = [3, 10];
const LAM_FRACS: [f64; 4] = [0.0, 0.01, 0.03, 0.1];
const ETA: f64 = 1.0;
const EPSILON: f64 = 0.01;
/// Predeclared before the run: G1 capacity tolerance and G2 significance.
const G1_TOL: f64 = 0.02;
const G2_SE: f64 = 2.0;
/// Predeclared Stage 2b arm and tolerances.
const ARM_M: usize = 10;
const ARM_RANK: usize = 4;
const ARM_LAM: f64 = 0.03;
const ARM_K: usize = 3;
const QUANT_BLOCK: usize = 32;
const G3B8_TOL: f64 = 0.005;
const G3B4_TOL: f64 = 0.02;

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
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Family-clustered mean and standard error (the G8 unit).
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
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = init_flat(n, INIT_STD, seed);
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    for t in 1..=BASE_STEPS {
        let t_theta = Tensor::from_vec(theta.clone(), n, dev()).expect("theta");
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
    /// Fit-row mean NLL times rows, the plan's sum-form $\\Phi$ (data loss only).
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

/// The plan's repulsion $R$ and its gradient w.r.t. $\\Delta W$.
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

/// Train one member: `rank = Some(r)` is the adapter family, `None` the
/// full-fit control (the same frozen base, the whole $W_1$ trainable).
#[allow(clippy::too_many_arguments)]
fn train_member(
    seed: u64,
    base: &Base,
    x_fit: &[f32],
    y_fit: &[u32],
    rows: usize,
    rank: Option<usize>,
    penalty: Option<(&[DMatrix<f64>], f64, f64)>,
) -> Member {
    let (din, hid) = (base.din, base.hid);
    let mut w2 = to_f64(&base.w2);
    let mut b2 = to_f64(&base.b2);
    let mut adam_w2 = Adam::new(w2.len());
    let mut adam_b2 = Adam::new(b2.len());

    let x_t = Tensor::from_vec(x_fit.to_vec(), (rows, din), dev()).expect("x");
    let y_t = Tensor::from_vec(y_fit.to_vec(), rows, dev()).expect("y");
    let w1_base = Tensor::from_vec(base.w1.clone(), (din, hid), dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), hid, dev()).expect("b1");

    let delta_of = |u: &[f64], v: &[f64], r: usize| -> DMatrix<f64> {
        let um = DMatrix::from_row_slice(din, r, u);
        let vm = DMatrix::from_row_slice(r, hid, v);
        &um * &vm
    };

    let mut u = Vec::new();
    let mut v = Vec::new();
    let mut dflat = Vec::new();
    let mut adam_u = Adam::new(0);
    let mut adam_v = Adam::new(0);
    let mut adam_d = Adam::new(0);
    if let Some(r) = rank {
        u = to_f64(&init_flat(din * r, ADAPTER_STD, seed));
        v = to_f64(&init_flat(r * hid, ADAPTER_STD, seed.wrapping_add(999_983)));
        adam_u = Adam::new(u.len());
        adam_v = Adam::new(v.len());
    } else {
        dflat = to_f64(&init_flat(din * hid, ADAPTER_STD, seed));
        adam_d = Adam::new(dflat.len());
    }

    for _ in 0..MEMBER_STEPS {
        if let Some(r) = rank {
            let u_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&u), (din, r), dev()).expect("u"))
                    .expect("u var");
            let v_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&v), (r, hid), dev()).expect("v"))
                    .expect("v var");
            let t = u_var.as_tensor().matmul(v_var.as_tensor()).expect("delta");
            let w1 = w1_base.broadcast_add(&t).expect("w1+delta");
            let hid_t = x_t
                .matmul(&w1)
                .and_then(|z| z.broadcast_add(&b1_t))
                .and_then(|z| z.tanh())
                .expect("hidden");
            let w2_var = Var::from_tensor(
                &Tensor::from_vec(to_f32(&w2), (hid, base.classes), dev()).expect("w2"),
            )
            .expect("w2 var");
            let b2_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&b2), base.classes, dev()).expect("b2"))
                    .expect("b2 var");
            let logits = hid_t
                .matmul(w2_var.as_tensor())
                .and_then(|z| z.broadcast_add(b2_var.as_tensor()))
                .expect("logits");
            let mut loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
            if let Some((buffer, hh, lam)) = penalty
                && lam > 0.0
            {
                let d = delta_of(&u, &v, r);
                let (_, grad_r) = repulsion(&d, buffer, hh);
                let g: Vec<f32> = (0..din * hid)
                    .map(|idx| (lam * grad_r[(idx / hid, idx % hid)]) as f32)
                    .collect();
                let g_t = Tensor::from_vec(g, (din, hid), dev()).expect("pen grad");
                let pen = t.mul(&g_t).and_then(|x| x.sum_all()).expect("penalty");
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
        } else {
            let d_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&dflat), (din, hid), dev()).expect("d"))
                    .expect("d var");
            let w1 = w1_base.broadcast_add(d_var.as_tensor()).expect("w1+delta");
            let hid_t = x_t
                .matmul(&w1)
                .and_then(|z| z.broadcast_add(&b1_t))
                .and_then(|z| z.tanh())
                .expect("hidden");
            let w2_var = Var::from_tensor(
                &Tensor::from_vec(to_f32(&w2), (hid, base.classes), dev()).expect("w2"),
            )
            .expect("w2 var");
            let b2_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&b2), base.classes, dev()).expect("b2"))
                    .expect("b2 var");
            let logits = hid_t
                .matmul(w2_var.as_tensor())
                .and_then(|z| z.broadcast_add(b2_var.as_tensor()))
                .expect("logits");
            let mut loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
            if let Some((buffer, hh, lam)) = penalty
                && lam > 0.0
            {
                let d = DMatrix::from_row_slice(din, hid, &dflat);
                let (_, grad_r) = repulsion(&d, buffer, hh);
                let g: Vec<f32> = (0..din * hid)
                    .map(|idx| (lam * grad_r[(idx / hid, idx % hid)]) as f32)
                    .collect();
                let g_t = Tensor::from_vec(g, (din, hid), dev()).expect("pen grad");
                let pen = d_var
                    .as_tensor()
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
            let gd = grab(d_var.as_tensor());
            let gw2 = grab(w2_var.as_tensor());
            let gb2 = grab(b2_var.as_tensor());
            adam_d.step(&mut dflat, &gd, LR_MEMBER);
            adam_w2.step(&mut w2, &gw2, LR_MEMBER);
            adam_b2.step(&mut b2, &gb2, LR_MEMBER);
        }
    }

    let delta = match rank {
        Some(r) => delta_of(&u, &v, r),
        None => DMatrix::from_row_slice(din, hid, &dflat),
    };
    let mut member = Member {
        delta,
        w2: to_f32(&w2),
        b2: to_f32(&b2),
        phi: 0.0,
    };
    member.phi = fit_nll(&member, base, x_fit, y_fit, rows) * rows as f64;
    member
}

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
    let x_t = Tensor::from_vec(x.to_vec(), (rows, base.din), dev()).expect("x");
    let w1_t = Tensor::from_vec(w1, (base.din, base.hid), dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), base.hid, dev()).expect("b1");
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
    let w2_t = Tensor::from_vec(member.w2.clone(), (base.hid, base.classes), dev()).expect("w2");
    let b2_t = Tensor::from_vec(member.b2.clone(), base.classes, dev()).expect("b2");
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

fn fit_nll(member: &Member, base: &Base, x: &[f32], y: &[u32], rows: usize) -> f64 {
    let (probs, _) = probs_and_hidden(member, base, x, rows);
    probs
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t as usize].max(1e-12).ln())
        .sum::<f64>()
        / rows as f64
}

struct Metrics {
    nll: f64,
    ece: f64,
}

fn metrics(probs: &[Vec<f64>], y: &[u32]) -> Metrics {
    let rows = y.len();
    let mut nll = 0.0;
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
    }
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

fn mean_pairwise_agreement(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..member_probs.len() {
        for j in (i + 1)..member_probs.len() {
            let agree = member_probs[i]
                .iter()
                .zip(&member_probs[j])
                .filter(|(a, b)| {
                    let am = a
                        .iter()
                        .enumerate()
                        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let bm = b
                        .iter()
                        .enumerate()
                        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    am == bm
                })
                .count() as f64
                / member_probs[i].len() as f64;
            sum += agree;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn ensemble_rows(member_probs: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let rows = member_probs[0].len();
    (0..rows)
        .map(|r| {
            let refs: Vec<&[f64]> = member_probs.iter().map(|p| p[r].as_slice()).collect();
            equal_weight_predictive(&refs)
        })
        .collect()
}

fn eff_rank(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let flat: Vec<Vec<f64>> = member_probs
        .iter()
        .map(|p| p.iter().flatten().copied().collect())
        .collect();
    effective_rank(&flat).unwrap_or(f64::NAN)
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn logp(probs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    probs
        .iter()
        .map(|r| r.iter().map(|p| p.max(1e-12).ln()).collect())
        .collect()
}

/// Grid search for $T$ on calibration rows, clipped to `[0.5, 5]`.
fn fit_temperature(logp_rows: &[Vec<f64>], y: &[u32]) -> f64 {
    let mut best = (f64::INFINITY, 1.0);
    let mut t = 0.5;
    while t <= 5.0 + 1e-9 {
        let nll: f64 = logp_rows
            .iter()
            .zip(y)
            .map(|(z, &c)| {
                let q = softmax(&z.iter().map(|v| v / t).collect::<Vec<_>>());
                -q[c as usize].max(1e-12).ln()
            })
            .sum::<f64>()
            / y.len() as f64;
        if nll < best.0 {
            best = (nll, t);
        }
        t += 0.05;
    }
    best.1
}

/// Equal-weight probability mean with per-member temperatures and $\\epsilon$
/// smoothing — the sole active estimator.
fn calibrated_ensemble(
    member_logp: &[Vec<Vec<f64>>],
    temps: &[f64],
    classes: usize,
) -> Vec<Vec<f64>> {
    let rows = member_logp[0].len();
    (0..rows)
        .map(|r| {
            let mut p = vec![0.0; classes];
            for (m, lp) in member_logp.iter().enumerate() {
                let q = softmax(&lp[r].iter().map(|v| v / temps[m]).collect::<Vec<_>>());
                for (acc, v) in p.iter_mut().zip(q) {
                    *acc += v / member_logp.len() as f64;
                }
            }
            let eps = EPSILON / classes as f64;
            p.iter().map(|v| (1.0 - EPSILON) * v + eps).collect()
        })
        .collect()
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

/// Everything one (scenario, family, rank, M, lambda, K) cell produced.
struct Cell {
    scenario: String,
    family: u64,
    rank: usize,
    m: usize,
    k: usize,
    lam_frac: f64,
    #[allow(dead_code)]
    lam: f64,
    ens_nll: f64,
    ens_ece: f64,
    /// The paired lambda=0 ensemble on the same seeds/rank/M.
    l0_nll: f64,
    l0_ece: f64,
    member_nll: f64,
    tv: f64,
    agreement: f64,
    eff_rank: f64,
    mean_phi: f64,
    #[allow(dead_code)]
    mean_dw: f64,
    // served columns, filled only for the predeclared arm
    q8_dnll: f64,
    q4_dnll: f64,
    q8_dece: f64,
    q4_dece: f64,
    rho8: f64,
    rho4: f64,
    rel8: f64,
    rel4: f64,
    distinct4: usize,
    gauge_err_canon: f64,
    gauge_err_median: f64,
    secs: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let dim = table.dim();
    let classes = table.classes();

    // ID scenario: the committed 240/120 split with 6 calibration rows per class.
    let (id_fit, id_cal, _) = table.calibration_split(6, BASE_SEED, 0.0)?;
    let (id_test_x, id_test_y) = rows_where(&table, Split::Test, |_| true, dim);

    // Class-3 holdout: class 3 in no fit pool; eval splits ID (0-2) and OOD (class 3).
    const HELD_OUT: u32 = 3;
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
    let (hold_fit, hold_cal, _) = hold_pool.calibration_split(6, BASE_SEED, 0.0)?;
    let (hold_id_x, hold_id_y) = rows_where(&table, Split::Test, |y| y != HELD_OUT, dim);
    let mut ood_x = Vec::new();
    let mut ood_y = Vec::new();
    for split in [Split::Train, Split::Test] {
        let (x, y) = rows_where(&table, split, |label| label == HELD_OUT, dim);
        ood_x.extend(x);
        ood_y.extend(y);
    }

    println!(
        "ID: fit {} / cal {} / test {} | HOLDOUT: fit {} / cal {} / id {} / ood {}",
        id_fit.y(Split::Train).len(),
        id_cal.y(Split::Train).len(),
        id_test_y.len(),
        hold_fit.y(Split::Train).len(),
        hold_cal.y(Split::Train).len(),
        hold_id_y.len(),
        ood_y.len()
    );

    let scenarios: Vec<(
        &str,
        &EmbeddingTable,
        &EmbeddingTable,
        Vec<(&str, &[f32], &[u32])>,
    )> = vec![
        (
            "ID",
            &id_fit,
            &id_cal,
            vec![("test", &id_test_x, &id_test_y)],
        ),
        (
            "HOLDOUT",
            &hold_fit,
            &hold_cal,
            vec![("id", &hold_id_x, &hold_id_y), ("ood", &ood_x, &ood_y)],
        ),
    ];

    let mut cells: Vec<Cell> = Vec::new();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;

    for (scenario, fit, cal, evals) in &scenarios {
        let head = MlpHeadPotential::new_with_loss(fit, &HIDDEN, LossKind::Nll)?;
        let base_theta = train_base(&head, head.flat_size(), BASE_SEED);
        let base = Base::from_flat(&base_theta, &head.layers());
        let (fit_x, fit_y) = (fit.x(Split::Train), fit.y(Split::Train));
        let n_fit = fit_y.len();
        let (cal_x, cal_y) = (cal.x(Split::Train), cal.y(Split::Train));
        let n_cal = cal_y.len();
        println!(
            "\n## scenario {scenario}: fit {n_fit}, cal {n_cal}, params base {}/member r=4 {}",
            base.din * base.hid + base.hid + base.hid * base.classes + base.classes,
            ARM_RANK * (base.din + base.hid) + base.hid * base.classes + base.classes
        );

        // Per-family, per-(rank,M) lambda=0 members (the paired control) and the
        // full-fit M=10 control; both kept for the whole grid of this scenario.
        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..ARM_M as u64).map(|k| family + 11 * k).collect();
            // Full-fit control at M=10 (independent of rank and lambda).
            let full: Vec<Member> = seeds
                .iter()
                .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, None, None))
                .collect();
            let full_probs: Vec<Vec<Vec<f64>>> = full
                .iter()
                .map(|m| probs_and_hidden(m, &base, evals[0].1, evals[0].2.len()).0)
                .collect();
            let _full_fit_probs: Vec<Vec<Vec<f64>>> = full
                .iter()
                .map(|m| probs_and_hidden(m, &base, fit_x, n_fit).0)
                .collect();
            let full_met = metrics(&ensemble_rows(&full_probs), evals[0].2);
            let full_tv = mean_pairwise_tv(&full_probs);
            println!(
                "[G1 {scenario} F{family}] full-fit M=10: ens NLL {:.4}, ECE {:.4}, TV {:.5}, eff.rank {:.2}",
                full_met.nll,
                full_met.ece,
                full_tv,
                eff_rank(&full_probs)
            );

            for &rank in &RANKS {
                for &m in &MS {
                    let use_seeds = &seeds[..m];
                    let l0: Vec<Member> = use_seeds
                        .iter()
                        .map(|&s| train_member(s, &base, fit_x, fit_y, n_fit, Some(rank), None))
                        .collect();
                    let l0_probs: Vec<Vec<Vec<f64>>> = l0
                        .iter()
                        .map(|mm| probs_and_hidden(mm, &base, evals[0].1, evals[0].2.len()).0)
                        .collect();
                    let l0_fit_probs: Vec<Vec<Vec<f64>>> = l0
                        .iter()
                        .map(|mm| probs_and_hidden(mm, &base, fit_x, n_fit).0)
                        .collect();
                    let l0_met = metrics(&ensemble_rows(&l0_probs), evals[0].2);
                    let l0_tv = mean_pairwise_tv(&l0_probs);
                    let l0_agree = mean_pairwise_agreement(&l0_fit_probs);
                    let l0_er = eff_rank(&l0_probs);
                    let phi_bar0 = l0.iter().map(|x| x.phi).sum::<f64>() / l0.len() as f64;

                    // G1 row: adapter lambda=0 at M=10 vs the full-fit control.
                    if m == ARM_M {
                        let per_family = json!({
                            "row": "G1", "scenario": scenario, "family": family, "rank": rank,
                            "arm_nll": l0_met.nll, "control_nll": full_met.nll,
                            "dnll": l0_met.nll - full_met.nll,
                            "arm_tv": l0_tv, "control_tv": full_tv,
                            "arm_eff_rank": l0_er,
                        });
                        append_log(&per_family)?;
                    }

                    // lambda > 0 arms: same seeds/inits, buffer from the lambda=0
                    // members ranked by Phi alone.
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
                    let s_d = median(spreads.clone());
                    let h = (ETA * s_d).max(1e-12);
                    // The paired lambda=0 control, one row per (family, rank, M):
                    // K is a buffer parameter and has no meaning at lambda=0.
                    {
                        let k = KS[0].min(m);
                        let cell = Cell {
                            scenario: scenario.to_string(),
                            family,
                            rank,
                            m,
                            k,
                            lam_frac: 0.0,
                            lam: 0.0,
                            ens_nll: l0_met.nll,
                            ens_ece: l0_met.ece,
                            l0_nll: l0_met.nll,
                            l0_ece: l0_met.ece,
                            member_nll: l0
                                .iter()
                                .map(|x| {
                                    metrics(
                                        &probs_and_hidden(x, &base, evals[0].1, evals[0].2.len()).0,
                                        evals[0].2,
                                    )
                                    .nll
                                })
                                .sum::<f64>()
                                / l0.len() as f64,
                            tv: l0_tv,
                            agreement: l0_agree,
                            eff_rank: l0_er,
                            mean_phi: phi_bar0,
                            mean_dw: median(spreads.clone()),
                            q8_dnll: f64::NAN,
                            q4_dnll: f64::NAN,
                            q8_dece: f64::NAN,
                            q4_dece: f64::NAN,
                            rho8: f64::NAN,
                            rho4: f64::NAN,
                            rel8: f64::NAN,
                            rel4: f64::NAN,
                            distinct4: 0,
                            gauge_err_canon: f64::NAN,
                            gauge_err_median: f64::NAN,
                            secs: 0.0,
                        };
                        append_log(&json!({
                            "row": "G2", "scenario": scenario, "family": family,
                            "rank": rank, "M": m, "K": k, "eta": ETA,
                            "lambda_frac": 0.0, "lambda": 0.0,
                            "ens_nll": cell.ens_nll, "ens_ece": cell.ens_ece,
                            "l0_nll": l0_met.nll, "l0_ece": l0_met.ece,
                            "member_nll": cell.member_nll,
                            "tv": cell.tv, "l0_tv": l0_tv,
                            "agreement": cell.agreement, "l0_agreement": l0_agree,
                            "eff_rank": cell.eff_rank, "l0_eff_rank": l0_er,
                            "mean_phi": cell.mean_phi, "phi_bar0": phi_bar0,
                            "s_d": s_d, "h": h,
                            "q8_dnll": null, "q4_dnll": null,
                            "q8_dece": null, "q4_dece": null,
                            "rho8": null, "rho4": null, "rel8": null, "rel4": null,
                            "distinct4": 0,
                            "gauge_err_canon": null, "gauge_err_median": null,
                        }))?;
                        cells.push(cell);
                    }
                    for &k_req in &KS {
                        let k = k_req.min(m);
                        if k != k_req {
                            continue;
                        }
                        let buffer: Vec<DMatrix<f64>> = by_phi
                            .iter()
                            .take(k)
                            .map(|&i| l0[i].delta.clone())
                            .collect();
                        for &frac in &LAM_FRACS[1..] {
                            let lam = frac * phi_bar0;
                            let pen: Vec<Member> = use_seeds
                                .iter()
                                .map(|&s| {
                                    train_member(
                                        s,
                                        &base,
                                        fit_x,
                                        fit_y,
                                        n_fit,
                                        Some(rank),
                                        Some((buffer.as_slice(), h, lam)),
                                    )
                                })
                                .collect();
                            let p_probs: Vec<Vec<Vec<f64>>> = pen
                                .iter()
                                .map(|mm| {
                                    probs_and_hidden(mm, &base, evals[0].1, evals[0].2.len()).0
                                })
                                .collect();
                            let p_fit_probs: Vec<Vec<Vec<f64>>> = pen
                                .iter()
                                .map(|mm| probs_and_hidden(mm, &base, fit_x, n_fit).0)
                                .collect();
                            let p_met = metrics(&ensemble_rows(&p_probs), evals[0].2);
                            let mut cell = Cell {
                                scenario: scenario.to_string(),
                                family,
                                rank,
                                m,
                                k,
                                lam_frac: frac,
                                lam,
                                ens_nll: p_met.nll,
                                ens_ece: p_met.ece,
                                l0_nll: l0_met.nll,
                                l0_ece: l0_met.ece,
                                member_nll: pen
                                    .iter()
                                    .map(|x| {
                                        metrics(
                                            &probs_and_hidden(
                                                x,
                                                &base,
                                                evals[0].1,
                                                evals[0].2.len(),
                                            )
                                            .0,
                                            evals[0].2,
                                        )
                                        .nll
                                    })
                                    .sum::<f64>()
                                    / pen.len() as f64,
                                tv: mean_pairwise_tv(&p_probs),
                                agreement: mean_pairwise_agreement(&p_fit_probs),
                                eff_rank: eff_rank(&p_probs),
                                mean_phi: pen.iter().map(|x| x.phi).sum::<f64>() / pen.len() as f64,
                                mean_dw: {
                                    let mut s = 0.0;
                                    let mut c = 0usize;
                                    for i in 0..pen.len() {
                                        for j in (i + 1)..pen.len() {
                                            s += dw_between(&pen[i].delta, &pen[j].delta);
                                            c += 1;
                                        }
                                    }
                                    if c == 0 { 0.0 } else { s / c as f64 }
                                },
                                q8_dnll: f64::NAN,
                                q4_dnll: f64::NAN,
                                q8_dece: f64::NAN,
                                q4_dece: f64::NAN,
                                rho8: f64::NAN,
                                rho4: f64::NAN,
                                rel8: f64::NAN,
                                rel4: f64::NAN,
                                distinct4: 0,
                                gauge_err_canon: f64::NAN,
                                gauge_err_median: f64::NAN,
                                secs: 0.0,
                            };
                            let _ = (l0_tv, l0_agree, l0_er, s_d);
                            // Served artifacts at the predeclared Stage-2b arm:
                            // M=10, r=4, lambda=0.03*Phi0, K=3, both scenarios.
                            if m == ARM_M
                                && rank == ARM_RANK
                                && k == ARM_K
                                && (frac - ARM_LAM).abs() < 1e-12
                                && !evals.is_empty()
                            {
                                served_arms(
                                    scenario, family, &base, &pen, cal_x, cal_y, evals[0].1,
                                    evals[0].2, &mut cell,
                                );
                            }
                            cell.secs = started.elapsed().as_secs_f64();
                            println!(
                                "[{scenario} F{family} r{rank} M{m} K{k} lam={:.2}] ens NLL {:.4} (l0 {:.4}) ECE {:.4} TV {:.5} agree {:.3} er {:.2} phi {:.4}",
                                frac,
                                cell.ens_nll,
                                l0_met.nll,
                                cell.ens_ece,
                                cell.tv,
                                cell.agreement,
                                cell.eff_rank,
                                cell.mean_phi
                            );
                            append_log(&json!({
                                "row": "G2", "scenario": scenario, "family": family,
                                "rank": rank, "M": m, "K": k, "eta": ETA,
                                "lambda_frac": frac, "lambda": lam,
                                "ens_nll": cell.ens_nll, "ens_ece": cell.ens_ece,
                                "l0_nll": l0_met.nll, "l0_ece": l0_met.ece,
                                "member_nll": cell.member_nll,
                                "tv": cell.tv, "l0_tv": l0_tv,
                                "agreement": cell.agreement, "l0_agreement": l0_agree,
                                "eff_rank": cell.eff_rank, "l0_eff_rank": l0_er,
                                "mean_phi": cell.mean_phi, "phi_bar0": phi_bar0,
                                "s_d": s_d, "h": h,
                                "q8_dnll": cell.q8_dnll, "q4_dnll": cell.q4_dnll,
                                "q8_dece": cell.q8_dece, "q4_dece": cell.q4_dece,
                                "rho8": cell.rho8, "rho4": cell.rho4,
                                "rel8": cell.rel8, "rel4": cell.rel4,
                                "distinct4": cell.distinct4,
                                "gauge_err_canon": cell.gauge_err_canon,
                                "gauge_err_median": cell.gauge_err_median,
                            }))?;
                            cells.push(cell);
                        }
                    }
                }
            }
        }
    }

    // ---- Gate verdicts -----------------------------------------------------
    println!("\n# Gate verdicts (family-clustered, 3 families)");

    // G1: adapter (lambda=0, M=10) vs full-fit, per scenario and rank. The
    // per-family rows are read back from the log so the verdict is computed
    // from the same numbers the table prints.
    let g1_lines: Vec<serde_json::Value> =
        std::fs::read_to_string("logs/pcnl_hap_gates/stage01_campaign.ndjson")?
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .filter(|v: &serde_json::Value| v["row"] == "G1")
            .collect();
    for (scenario, _, _, _) in &scenarios {
        for &rank in &RANKS {
            let d: Vec<f64> = g1_lines
                .iter()
                .filter(|v| v["scenario"] == *scenario && v["rank"] == rank)
                .filter_map(|v| v["dnll"].as_f64())
                .collect();
            let tv_arm: Vec<f64> = g1_lines
                .iter()
                .filter(|v| v["scenario"] == *scenario && v["rank"] == rank)
                .filter_map(|v| v["arm_tv"].as_f64())
                .collect();
            let tv_ctl: Vec<f64> = g1_lines
                .iter()
                .filter(|v| v["scenario"] == *scenario && v["rank"] == rank)
                .filter_map(|v| v["control_tv"].as_f64())
                .collect();
            if let (Some(&ctl), Some(&arm)) = (tv_ctl.first(), tv_arm.first()) {
                let (md, sd) = family_stats(&d);
                let cap_ok = md <= G1_TOL;
                let div_ok = arm >= ctl;
                println!(
                    "G1 {scenario} r{rank}: adapter-full dNLL {md:+.4} +- {sd:.4} (tol {G1_TOL}) -> capacity {}; TV {arm:.5} vs full {ctl:.5} -> diversity {}",
                    if cap_ok { "PASS" } else { "FAIL" },
                    if div_ok { "PASS" } else { "FAIL" }
                );
            }
        }
    }

    // G2: lambda>0 vs the paired lambda=0, per scenario/rank/M/K/lambda.
    println!("\nG2 (predeclared: mean dNLL <= -2 se, ECE not worse, mechanism engages)");
    let mut g2_pass = 0usize;
    let mut g2_total = 0usize;
    // Per-clause counters, so a strict G2 failure still shows which of the
    // declared clauses held.
    let (mut g2_sig, mut g2_ece, mut g2_tv, mut g2_agr, mut g2_er, mut g2_phi) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for (scenario, _, _, _) in &scenarios {
        for &rank in &RANKS {
            for &m in &MS {
                for &frac in &LAM_FRACS {
                    if frac == 0.0 {
                        continue;
                    }
                    for &k_req in &KS {
                        let k = k_req.min(m);
                        if k != k_req {
                            continue;
                        }
                        let rows: Vec<&Cell> = cells
                            .iter()
                            .filter(|c| {
                                c.scenario == *scenario
                                    && c.rank == rank
                                    && c.m == m
                                    && c.k == k
                                    && (c.lam_frac - frac).abs() < 1e-12
                            })
                            .collect();
                        if rows.len() != FAMILIES.len() {
                            continue;
                        }
                        let d: Vec<f64> = rows.iter().map(|c| c.ens_nll - c.l0_nll).collect();
                        let (md, sd) = family_stats(&d);
                        // (c) NLL is the primary metric; ECE must not rise.
                        let ece_ok = rows.iter().all(|c| c.ens_ece <= c.l0_ece + 1e-9);
                        // (d) the mechanism engages, compared with the paired
                        // lambda=0 cell: TV and agreement rise, effective rank
                        // falls, and the penalised mean Phi stays within 2x the
                        // control's (the guard's own order of magnitude; the
                        // exact endpoint spread is in the per-member log).
                        let mech = rows.iter().all(|c| {
                            cells
                                .iter()
                                .find(|b| {
                                    b.scenario == c.scenario
                                        && b.family == c.family
                                        && b.rank == c.rank
                                        && b.m == c.m
                                        && b.k == c.k
                                        && b.lam_frac == 0.0
                                })
                                .is_some_and(|b| {
                                    c.tv > b.tv
                                        && c.agreement > b.agreement
                                        && c.eff_rank < b.eff_rank
                                        && c.mean_phi <= 2.0 * b.mean_phi
                                })
                        });
                        let sig = md <= -G2_SE * sd.max(1e-12);
                        if sig {
                            g2_sig += 1;
                        }
                        if ece_ok {
                            g2_ece += 1;
                        }
                        let base_row = |c: &Cell| {
                            cells.iter().find(|b| {
                                b.scenario == c.scenario
                                    && b.family == c.family
                                    && b.rank == c.rank
                                    && b.m == c.m
                                    && b.k == c.k
                                    && b.lam_frac == 0.0
                            })
                        };
                        if rows
                            .iter()
                            .all(|c| base_row(c).is_some_and(|b| c.tv > b.tv))
                        {
                            g2_tv += 1;
                        }
                        if rows
                            .iter()
                            .all(|c| base_row(c).is_some_and(|b| c.agreement > b.agreement))
                        {
                            g2_agr += 1;
                        }
                        if rows
                            .iter()
                            .all(|c| base_row(c).is_some_and(|b| c.eff_rank < b.eff_rank))
                        {
                            g2_er += 1;
                        }
                        if rows
                            .iter()
                            .all(|c| base_row(c).is_some_and(|b| c.mean_phi <= 2.0 * b.mean_phi))
                        {
                            g2_phi += 1;
                        }
                        let pass = sig && ece_ok && mech;
                        g2_total += 1;
                        if pass {
                            g2_pass += 1;
                        }
                        println!(
                            "G2 {scenario} r{rank} M{m} K{k} lam={frac:.2}: dNLL {md:+.4} +- {sd:.4} -> {}",
                            if pass { "PASS" } else { "FAIL" }
                        );
                    }
                }
            }
        }
    }
    println!("G2: {g2_pass}/{g2_total} cells close all clauses at >= {G2_SE} se");
    println!(
        "G2 clauses held: NLL >= {G2_SE} se {g2_sig}/{g2_total}; ECE not worse {g2_ece}/{g2_total}; TV rises {g2_tv}/{g2_total}; fit-row agreement rises {g2_agr}/{g2_total}; effective rank falls {g2_er}/{g2_total}; mean Phi <= 2x control {g2_phi}/{g2_total}"
    );

    // G3b: served arms at the predeclared cell, per scenario.
    println!("\nG3b (predeclared arm M={ARM_M}, r={ARM_RANK}, lambda={ARM_LAM}, K={ARM_K})");
    for (scenario, _, _, _) in &scenarios {
        let rows: Vec<&Cell> = cells
            .iter()
            .filter(|c| {
                c.scenario == *scenario
                    && c.m == ARM_M
                    && c.rank == ARM_RANK
                    && (c.lam_frac - ARM_LAM).abs() < 1e-12
                    && c.k == ARM_K
                    && c.q4_dnll.is_finite()
            })
            .collect();
        if rows.is_empty() {
            println!("G3b {scenario}: no served rows");
            continue;
        }
        let d8: Vec<f64> = rows.iter().map(|c| c.q8_dnll).collect();
        let d4: Vec<f64> = rows.iter().map(|c| c.q4_dnll).collect();
        let (m8, s8) = family_stats(&d8);
        let (m4, s4) = family_stats(&d4);
        let rho_ok = rows.iter().all(|c| c.rho8 >= 0.99 && c.rho4 >= 0.99);
        let collapse = rows.iter().all(|c| c.distinct4 >= ARM_M - 1);
        let gauge: Vec<f64> = rows
            .iter()
            .map(|c| c.gauge_err_median - c.gauge_err_canon)
            .collect();
        let (mg, sg) = family_stats(&gauge);
        println!(
            "G3b {scenario}: b=8 dNLL {m8:+.4} +- {s8:.4} (tol {G3B8_TOL}) -> {}; b=4 {m4:+.4} +- {s4:.4} (tol {G3B4_TOL}) -> {}; rho in range -> {}; distinct-4 >= M-1 -> {}; median-random minus canonical gauge error {mg:+.5} +- {sg:.5} -> {}",
            if m8.abs() <= G3B8_TOL { "PASS" } else { "FAIL" },
            if m4.abs() <= G3B4_TOL { "PASS" } else { "FAIL" },
            if rho_ok { "PASS" } else { "FAIL" },
            if collapse { "PASS" } else { "FAIL" },
            if mg >= 0.0 { "PASS" } else { "FAIL" }
        );
    }

    println!(
        "\nwrote logs/pcnl_hap_gates/stage01_campaign.ndjson ({} cells, {:.1}s)",
        cells.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn append_log(value: &serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let path = "logs/pcnl_hap_gates/stage01_campaign.ndjson";
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{value}")?;
    Ok(())
}

/// Quantize the served artifacts of one arm: members' $\\Delta W$ at $b=8$ and
/// $b=4$ with block scales, refit each member's temperature on the served
/// predictive, and report the served equal-weight ensemble against fp32.
#[allow(clippy::too_many_arguments)]
fn served_arms(
    scenario: &str,
    family: u64,
    base: &Base,
    members: &[Member],
    cal_x: &[f32],
    cal_y: &[u32],
    test_x: &[f32],
    test_y: &[u32],
    cell: &mut Cell,
) {
    let n_cal = cal_y.len();
    let n_test = test_y.len();
    let cal_probs: Vec<Vec<Vec<f64>>> = members
        .iter()
        .map(|m| probs_and_hidden(m, base, cal_x, n_cal).0)
        .collect();
    let test_probs: Vec<Vec<Vec<f64>>> = members
        .iter()
        .map(|m| probs_and_hidden(m, base, test_x, n_test).0)
        .collect();
    let classes = base.classes;
    let fp32_temps: Vec<f64> = cal_probs
        .iter()
        .map(|p| fit_temperature(&logp(p), cal_y))
        .collect();
    let fp = calibrated_ensemble(
        &test_probs.iter().map(|p| logp(p)).collect::<Vec<_>>(),
        &fp32_temps,
        classes,
    );
    let fp_met = metrics(&fp, test_y);

    let mut distinct_hashes: Vec<Vec<u32>> = Vec::new();
    for bits in [8u8, 4u8] {
        let spec = QuantSpec::new(bits, QUANT_BLOCK);
        let mut q_members: Vec<Member> = Vec::new();
        let mut rho_sum = 0.0;
        let mut rel_sum = 0.0;
        for m in members {
            let flat: Vec<f32> = m.delta.iter().map(|v| *v as f32).collect();
            let q = quantize(&flat, spec);
            let restored = restore_radius(&q, frobenius(&flat));
            rho_sum += q.rho;
            rel_sum += q.rel_err;
            let restored64 = to_f64(&restored);
            let delta = DMatrix::from_row_slice(m.delta.nrows(), m.delta.ncols(), &restored64);
            q_members.push(Member {
                delta,
                w2: m.w2.clone(),
                b2: m.b2.clone(),
                phi: 0.0,
            });
        }
        let q_test: Vec<Vec<Vec<f64>>> = q_members
            .iter()
            .map(|m| probs_and_hidden(m, base, test_x, n_test).0)
            .collect();
        let q_cal: Vec<Vec<Vec<f64>>> = q_members
            .iter()
            .map(|m| probs_and_hidden(m, base, cal_x, n_cal).0)
            .collect();
        let temps: Vec<f64> = q_cal
            .iter()
            .map(|p| fit_temperature(&logp(p), cal_y))
            .collect();
        let qe = calibrated_ensemble(
            &q_test.iter().map(|p| logp(p)).collect::<Vec<_>>(),
            &temps,
            classes,
        );
        let met = metrics(&qe, test_y);
        let dnll = met.nll - fp_met.nll;
        let dece = met.ece - fp_met.ece;
        let rho = rho_sum / members.len() as f64;
        let rel = rel_sum / members.len() as f64;
        if bits == 8 {
            cell.q8_dnll = dnll;
            cell.q8_dece = dece;
            cell.rho8 = rho;
            cell.rel8 = rel;
        } else {
            cell.q4_dnll = dnll;
            cell.q4_dece = dece;
            cell.rho4 = rho;
            cell.rel4 = rel;
            for m in &q_members {
                let mut h: Vec<u32> = m
                    .delta
                    .iter()
                    .map(|v| (*v as f32).to_bits())
                    .chain(m.w2.iter().map(|v| v.to_bits()))
                    .chain(m.b2.iter().map(|v| v.to_bits()))
                    .collect();
                h.sort_unstable();
                if !distinct_hashes.contains(&h) {
                    distinct_hashes.push(h);
                }
            }
            cell.distinct4 = distinct_hashes.len();
        }
        println!(
            "  [SERVED {scenario} F{family} b={bits}] NLL {nll:.4} (fp32 {fp_nll:.4}, dNLL {dnll:+.4}) ECE {ece:.4} (dECE {dece:+.4}) rho {rho:.4} rel {rel:.4}",
            nll = met.nll,
            fp_nll = fp_met.nll,
            ece = met.ece
        );
    }

    // Gauge-of-quantization: canonical vs random orthogonal re-parameterisations
    // of the rank-r pair at 4 bits (the plan's G3b(d)).
    let mut canon_err = 0.0;
    let mut rand_errs: Vec<f64> = Vec::new();
    for m in members {
        let ad = canonical_pair(&m.delta, ARM_RANK);
        let pair_flat: Vec<f32> = ad.a.iter().chain(ad.b.iter()).map(|v| *v as f32).collect();
        let q = quantize(&pair_flat, QuantSpec::new(4, QUANT_BLOCK));
        let a_len = ad.a.nrows() * ad.a.ncols();
        let rebuilt = {
            let a = DMatrix::from_row_slice(ad.a.nrows(), ad.a.ncols(), &q.values[..a_len]);
            let b = DMatrix::from_row_slice(
                ad.b.nrows(),
                ad.b.ncols(),
                &q.values[a_len..a_len + ad.b.nrows() * ad.b.ncols()],
            );
            &b * &a
        };
        canon_err += relative_error(&to_f64_matrix(&rebuilt), &m.delta);
        for g in 0..5u64 {
            let r = random_orthogonal(ARM_RANK, 9001 + g);
            let rot = pcnl::adapters::rotate(&ad, &r);
            let flat: Vec<f32> = rot
                .a
                .iter()
                .chain(rot.b.iter())
                .map(|v| *v as f32)
                .collect();
            let q = quantize(&flat, QuantSpec::new(4, QUANT_BLOCK));
            let a = DMatrix::from_row_slice(rot.a.nrows(), rot.a.ncols(), &q.values[..a_len]);
            let b = DMatrix::from_row_slice(
                rot.b.nrows(),
                rot.b.ncols(),
                &q.values[a_len..a_len + rot.b.nrows() * rot.b.ncols()],
            );
            rand_errs.push(relative_error(&to_f64_matrix(&(&b * &a)), &m.delta));
        }
    }
    cell.gauge_err_canon = canon_err / members.len() as f64;
    cell.gauge_err_median = median(rand_errs);
    let _ = (d_f, latent_cosine_distance, subspace_distance);
}

fn to_f64_matrix(m: &DMatrix<f32>) -> DMatrix<f64> {
    DMatrix::from_fn(m.nrows(), m.ncols(), |i, j| f64::from(m[(i, j)]))
}

fn relative_error(rebuilt: &DMatrix<f64>, original: &DMatrix<f64>) -> f64 {
    let diff = rebuilt - original;
    let num = diff.iter().map(|v| v * v).sum::<f64>().sqrt();
    let den = original.iter().map(|v| v * v).sum::<f64>().sqrt();
    if den == 0.0 { 0.0 } else { num / den }
}
