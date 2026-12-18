//! Stage 33 of `pcnl/RESEARCH_PLAN.md` — one adapter site at larger widths,
//! declared 2026-12-14b.
//!
//! Open item 1 of the plan asks whether a *single* shared adapter site is enough
//! at larger widths; Stage 0 measures capacity at `h = 32` only, and G1 does not
//! search sites. This arm holds Stage 0's recipe fixed (`12` base steps, `60`
//! member steps, three seeds, the 20NG4 ID split) and varies two axes declared
//! before the run:
//!
//! * `h in {32, 64, 128}` — the MLP head's hidden width.
//! * the site — `site1` (rank-4 adapter on `W_1` + refit readout), `readout`
//!   (`Delta W_1 = 0` + refit readout, Stage 0 item 3's control), `full` (the
//!   whole `W_1` trainable + refit readout, the matched full-fit comparator).
//!
//! Gates (declared): G33a/G33b are G1's `0.02` tolerance for `site1 - full` and
//! `readout - full` at each width; G33c is `site1`'s pairwise TV >= `full`'s at
//! each width. A width whose base already fits every fit row is recorded `VOID`
//! and not scored.
//!
//! Stage 35 repeats the site question at `h = 192`/`256` on the deployed `300`-step base
//! with all `240` fit rows; it is void because the base interpolates that set. Stage 36
//! keeps the `300`-step budget but gives the base a stratified half (`120` rows), so the
//! members and the metrics still use all `240` and the base leaves headroom.
//!
//! Stage 37 adds the single width `160` between `128` and `192` on the Stage 36 arm; Stage
//! 38 adds `320` and `384` on the same arm, to see whether the full-fit deficit keeps
//! growing; Stage 39 adds the left end, `128`, on the same arm; Stage 40 adds `512`, to see
//! whether the growth stops; Stage 41 repeats `160` and `256` on the AG News fixture; Stage
//! 42 brackets the crossing below `128` with `96` and `64`, and Stage 43 goes below `64` with
//! `48` and `32`, Stage 44 re-runs the `128` dip on two other base seeds, Stage 45 does the
//! same for the `512` turnover, and Stage 46 takes `32` and `48` onto those seeds, while Stage
//! 47 puts `96` and `128` on a fourth base seed (`5501`) to test the crossing's upper end and
//! the `128` dip on a seed no earlier stage used. Stage 48 adds no arm and trains nothing: it
//! re-reads the deployed-arm logs of Stages 36-47 and counts how many cells turn positive and
//! how far inside the `0.02` tolerance they sit. Stage 49 also reads those logs and trains
//! nothing: it counts the `pairwise_tv` per cell, asks whether the adapter's functional
//! diversity stays positive and above the full-fit arm's, and whether it falls from the
//! narrow band (`<= 128`) to the wide band (`>= 256`). Stage 50 reads the four site logs
//! outside that arm (the weak base, AG News, and the two void stages) and asks whether the
//! same two clauses hold there. The reading is in `docs/PCNL_ADAPTER_SITE.md`.
//!
//! ```text
//! cargo run --offline -p pcnl --example adapter_site              # stage 35
//! cargo run --offline -p pcnl --example adapter_site -- 33 34     # earlier stages
//! cargo run --offline -p pcnl --example adapter_site -- 36 37 38
//! cargo run --offline -p pcnl --example adapter_site -- 39 40 41
//! cargo run --offline -p pcnl --example adapter_site -- 42 43 44 45
//! cargo run --offline -p pcnl --example adapter_site -- 46
//! cargo run --offline -p pcnl --example adapter_site -- 48     # the sign census (no training)
//! cargo run --offline -p pcnl --example adapter_site -- 49     # the TV census (no training)
//! cargo run --offline -p pcnl --example adapter_site -- 50     # the off-arm TV census (no training)
//! ```

#![allow(clippy::type_complexity)]

use std::time::Instant;

use candle_core::{D, Device, Tensor, Var};
use nalgebra::DMatrix;
use pcnl::normalize::NormGrad;
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, LossKind, MlpHeadPotential, Split};
use serde_json::json;

const WIDTHS: [usize; 3] = [32, 64, 128];
/// The deployed base budget (Stage 17's arm, the plan's primary budget).
const DEPLOYED_BASE_STEPS: usize = 300;
/// The fixture every stage except 41 reads: `240` train, `120` test, `4` classes, `768` dims.
const FIXTURE_20NG4: &str = "docs/fixtures/ultrabert_20ng4_embeddings.safetensors";
/// Stage 41's second corpus, with the same shape (AG News, seed `20261118`).
const AGNEWS_FIXTURE: &str = "docs/fixtures/ultrabert_agnews_embeddings.safetensors";
const RANK: usize = 4;
const MEMBER_STEPS: usize = 60;
const LR_BASE: f64 = 0.02;
const LR_MEMBER: f64 = 0.005;
const INIT_STD: f64 = 0.3;
const ADAPTER_STD: f64 = 0.02;
const BASE_SEED: u64 = 2201;
const FAMILIES: [u64; 3] = [101, 202, 303];
const M: usize = 3;
/// G1's predeclared capacity tolerance, reused unchanged.
const G1_TOL: f64 = 0.02;

fn dev() -> Device {
    Device::Cpu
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

fn family_stats(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, f64::NAN);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn train_base(head: &MlpHeadPotential, n: usize, seed: u64, steps: usize) -> Vec<f32> {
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

struct Member {
    delta: DMatrix<f64>,
    w2: Vec<f32>,
    b2: Vec<f32>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    First,
    Readout,
    Full,
}

impl Site {
    fn label(self) -> &'static str {
        match self {
            Site::First => "site1",
            Site::Readout => "readout",
            Site::Full => "full",
        }
    }
}

/// Train one member at one site. Every arm starts the readout at the base's
/// `(W_2, b_2)` and refits it; `Full` trains the whole `W_1` delta, `First` a
/// rank-`RANK` factorization of it, and `Readout` leaves `W_1` fixed.
fn train_member(
    site: Site,
    seed: u64,
    base: &Base,
    x_fit: &[f32],
    y_fit: &[u32],
    rows: usize,
) -> Member {
    let (din, hid) = (base.din, base.hid);
    let classes = base.classes;
    let mut w2 = to_f64(&base.w2);
    let mut b2 = to_f64(&base.b2);
    let mut adam_w2 = Adam::new(w2.len());
    let mut adam_b2 = Adam::new(b2.len());

    let x_t = Tensor::from_vec(x_fit.to_vec(), (rows, din), &dev()).expect("x");
    let y_t = Tensor::from_vec(y_fit.to_vec(), rows, &dev()).expect("y");
    let w1_base = Tensor::from_vec(base.w1.clone(), (din, hid), &dev()).expect("w1");
    let b1_t = Tensor::from_vec(base.b1.clone(), hid, &dev()).expect("b1");

    let mut u = Vec::new();
    let mut v = Vec::new();
    let mut dflat = Vec::new();
    let mut adam_u = Adam::new(0);
    let mut adam_v = Adam::new(0);
    let mut adam_d = Adam::new(0);
    match site {
        Site::First => {
            u = to_f64(&init_flat(din * RANK, ADAPTER_STD, seed));
            v = to_f64(&init_flat(
                RANK * hid,
                ADAPTER_STD,
                seed.wrapping_add(999_983),
            ));
            adam_u = Adam::new(u.len());
            adam_v = Adam::new(v.len());
        }
        Site::Full => {
            dflat = to_f64(&init_flat(din * hid, ADAPTER_STD, seed));
            adam_d = Adam::new(dflat.len());
        }
        Site::Readout => {}
    }

    let grab = |grads: &candle_core::backprop::GradStore, ten: &Tensor| -> Vec<f64> {
        let g = grads.get(ten).expect("grad present");
        to_f64(
            &g.to_vec2::<f32>()
                .map(|r| r.concat())
                .unwrap_or_else(|_| g.to_vec1::<f32>().expect("grad vec")),
        )
    };

    for _ in 0..MEMBER_STEPS {
        // Build the site's forward graph. `delta_var` is `None` for the
        // readout-only arm, which has no first-layer parameter at all.
        let forward = |w1_delta: Option<&Tensor>| -> (Tensor, Vec<Var>) {
            let w1 = match w1_delta {
                Some(d) => w1_base.broadcast_add(d).expect("w1+delta"),
                None => w1_base.clone(),
            };
            let hid_t = x_t
                .matmul(&w1)
                .and_then(|z| z.broadcast_add(&b1_t))
                .and_then(|z| z.tanh())
                .expect("hidden");
            let w2_var = Var::from_tensor(
                &Tensor::from_vec(to_f32(&w2), (hid, classes), &dev()).expect("w2"),
            )
            .expect("w2 var");
            let b2_var =
                Var::from_tensor(&Tensor::from_vec(to_f32(&b2), classes, &dev()).expect("b2"))
                    .expect("b2 var");
            let logits = hid_t
                .matmul(w2_var.as_tensor())
                .and_then(|z| z.broadcast_add(b2_var.as_tensor()))
                .expect("logits");
            (logits, vec![w2_var, b2_var])
        };

        match site {
            Site::First => {
                let u_var = Var::from_tensor(
                    &Tensor::from_vec(to_f32(&u), (din, RANK), &dev()).expect("u"),
                )
                .expect("u var");
                let v_var = Var::from_tensor(
                    &Tensor::from_vec(to_f32(&v), (RANK, hid), &dev()).expect("v"),
                )
                .expect("v var");
                let delta = u_var.as_tensor().matmul(v_var.as_tensor()).expect("delta");
                let (logits, vars) = forward(Some(&delta));
                let loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
                let grads = loss.backward().expect("backward");
                let gu = grab(&grads, u_var.as_tensor());
                let gv = grab(&grads, v_var.as_tensor());
                let gw2 = grab(&grads, vars[0].as_tensor());
                let gb2 = grab(&grads, vars[1].as_tensor());
                adam_u.step(&mut u, &gu, LR_MEMBER);
                adam_v.step(&mut v, &gv, LR_MEMBER);
                adam_w2.step(&mut w2, &gw2, LR_MEMBER);
                adam_b2.step(&mut b2, &gb2, LR_MEMBER);
            }
            Site::Full => {
                let d_var = Var::from_tensor(
                    &Tensor::from_vec(to_f32(&dflat), (din, hid), &dev()).expect("d"),
                )
                .expect("d var");
                let (logits, vars) = forward(Some(d_var.as_tensor()));
                let loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
                let grads = loss.backward().expect("backward");
                let gd = grab(&grads, d_var.as_tensor());
                let gw2 = grab(&grads, vars[0].as_tensor());
                let gb2 = grab(&grads, vars[1].as_tensor());
                adam_d.step(&mut dflat, &gd, LR_MEMBER);
                adam_w2.step(&mut w2, &gw2, LR_MEMBER);
                adam_b2.step(&mut b2, &gb2, LR_MEMBER);
            }
            Site::Readout => {
                let (logits, vars) = forward(None);
                let loss = candle_nn::loss::cross_entropy(&logits, &y_t).expect("nll");
                let grads = loss.backward().expect("backward");
                let gw2 = grab(&grads, vars[0].as_tensor());
                let gb2 = grab(&grads, vars[1].as_tensor());
                adam_w2.step(&mut w2, &gw2, LR_MEMBER);
                adam_b2.step(&mut b2, &gb2, LR_MEMBER);
            }
        }
    }

    let delta = match site {
        Site::First => {
            let um = DMatrix::from_row_slice(din, RANK, &u);
            let vm = DMatrix::from_row_slice(RANK, hid, &v);
            &um * &vm
        }
        Site::Full => DMatrix::from_row_slice(din, hid, &dflat),
        Site::Readout => DMatrix::zeros(din, hid),
    };
    Member {
        delta,
        w2: to_f32(&w2),
        b2: to_f32(&b2),
    }
}

fn probs(member: &Member, base: &Base, x: &[f32], rows: usize) -> Vec<Vec<f64>> {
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

fn ensemble(probs: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let rows = probs[0].len();
    let classes = probs[0][0].len();
    (0..rows)
        .map(|r| {
            let mut acc = vec![0.0; classes];
            for p in probs {
                for (a, v) in acc.iter_mut().zip(&p[r]) {
                    *a += v / probs.len() as f64;
                }
            }
            acc
        })
        .collect()
}

fn nll(probs: &[Vec<f64>], y: &[u32]) -> f64 {
    probs
        .iter()
        .zip(y)
        .map(|(p, &t)| -p[t as usize].max(1e-12).ln())
        .sum::<f64>()
        / y.len() as f64
}

fn accuracy(probs: &[Vec<f64>], y: &[u32]) -> f64 {
    let mut hit = 0usize;
    for (p, &t) in probs.iter().zip(y) {
        let arg = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if arg == t as usize {
            hit += 1;
        }
    }
    hit as f64 / y.len() as f64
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

fn append(log: &str, value: &serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)?;
    writeln!(f, "{value}")?;
    Ok(())
}

/// Run one declared arm. `base_steps` is the only constant that differs between
/// Stage 33 (`12`, the Stage 0 base) and Stage 34 (`2`, Stage 6's weak base).
fn run_arm(
    stage: u32,
    base_steps: usize,
    log: &str,
    row_kind: &str,
    verdict_kind: &str,
    table: &EmbeddingTable,
    fit: &EmbeddingTable,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    // Truncate: the arm is reproducible, and one log holds one run.
    std::fs::write(log, "")?;
    let fit_x = fit.x(Split::Train).to_vec();
    let fit_y = fit.y(Split::Train).to_vec();
    let n_fit = fit_y.len();
    let test_x = table.x(Split::Test).to_vec();
    let test_y = table.y(Split::Test).to_vec();
    let n_test = test_y.len();
    println!(
        "\n=== stage {stage}: base_steps {base_steps} | fit {n_fit} / test {n_test} | widths {WIDTHS:?} ==="
    );

    let mut diffs_a: Vec<Vec<f64>> = Vec::new();
    let mut diffs_b: Vec<Vec<f64>> = Vec::new();
    let mut tv_pairs: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut void: Vec<bool> = Vec::new();

    for &h in &WIDTHS {
        let head = MlpHeadPotential::new_with_loss(fit, &[h], LossKind::Nll)?;
        let theta = train_base(&head, head.flat_size(), BASE_SEED, base_steps);
        let base = Base::from_flat(&theta, &head.layers());

        // Headroom: the frozen base's own fit accuracy, before any member.
        let base_member = Member {
            delta: DMatrix::zeros(base.din, base.hid),
            w2: base.w2.clone(),
            b2: base.b2.clone(),
        };
        let base_fit = probs(&base_member, &base, &fit_x, n_fit);
        let base_acc = accuracy(&base_fit, &fit_y);
        let base_nll = nll(&base_fit, &fit_y);
        let is_void = base_acc >= 1.0;
        void.push(is_void);
        println!(
            "\n## h={h}: base fit NLL {base_nll:.4}, acc {base_acc:.4}{}",
            if is_void {
                " -> VOID (no headroom)"
            } else {
                ""
            }
        );

        let mut arm_rows: Vec<(Site, u64, f64, f64, f64)> = Vec::new();
        let mut da: Vec<f64> = Vec::new();
        let mut db: Vec<f64> = Vec::new();
        let mut tvs: Vec<(f64, f64)> = Vec::new();
        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..M as u64).map(|k| family + 11 * k).collect();
            let mut arm_ens: Vec<(Site, f64)> = Vec::new();
            for &site in &[Site::First, Site::Readout, Site::Full] {
                let members: Vec<Member> = seeds
                    .iter()
                    .map(|&s| train_member(site, s, &base, &fit_x, &fit_y, n_fit))
                    .collect();
                let test_probs: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|m| probs(m, &base, &test_x, n_test))
                    .collect();
                let ens = ensemble(&test_probs);
                let ens_nll = nll(&ens, &test_y);
                let ens_acc = accuracy(&ens, &test_y);
                let tv = mean_pairwise_tv(&test_probs);
                let member_nll = test_probs.iter().map(|p| nll(p, &test_y)).sum::<f64>()
                    / test_probs.len() as f64;
                println!(
                    "  [h{h} F{family} {site:?}] ens NLL {ens_nll:.4} acc {ens_acc:.4} member NLL {member_nll:.4} TV {tv:.5}"
                );
                arm_rows.push((site, family, ens_nll, ens_acc, tv));
                arm_ens.push((site, ens_nll));
                append(
                    log,
                    &json!({
                        "kind": row_kind, "stage": stage, "width": h, "site": site.label(),
                        "family": family, "base_steps": base_steps,
                        "base_fit_acc": base_acc, "base_fit_nll": base_nll,
                        "ens_nll": ens_nll, "ens_acc": ens_acc, "member_nll": member_nll,
                        "pairwise_tv": tv, "members": M, "rank": RANK,
                    }),
                )?;
            }
            let first = arm_ens.iter().find(|(s, _)| *s == Site::First).unwrap().1;
            let readout = arm_ens.iter().find(|(s, _)| *s == Site::Readout).unwrap().1;
            let full = arm_ens.iter().find(|(s, _)| *s == Site::Full).unwrap().1;
            da.push(first - full);
            db.push(readout - full);
            let tv_first = arm_rows
                .iter()
                .find(|r| r.0 == Site::First && r.1 == family)
                .unwrap()
                .4;
            let tv_full = arm_rows
                .iter()
                .find(|r| r.0 == Site::Full && r.1 == family)
                .unwrap()
                .4;
            tvs.push((tv_first, tv_full));
        }
        diffs_a.push(da);
        diffs_b.push(db);
        tv_pairs.push(tvs);
    }

    let mut ga: Vec<serde_json::Value> = Vec::new();
    let mut gb: Vec<serde_json::Value> = Vec::new();
    let mut gc: Vec<serde_json::Value> = Vec::new();
    println!("\n# Gate verdicts (family-clustered, 3 families)");
    for (w, &h) in WIDTHS.iter().enumerate() {
        let (ma, sa) = family_stats(&diffs_a[w]);
        let (mb, sb) = family_stats(&diffs_b[w]);
        let tv_ok = tv_pairs[w].iter().all(|(a, b)| a >= b);
        let (verdict_a, verdict_b, verdict_c) = if void[w] {
            ("VOID", "VOID", "VOID")
        } else {
            (
                if ma <= G1_TOL { "PASS" } else { "FAIL" },
                if mb <= G1_TOL { "PASS" } else { "FAIL" },
                if tv_ok { "PASS" } else { "FAIL" },
            )
        };
        println!(
            "h={h}: G{stage}a site1-full {ma:+.4} +- {sa:.4} (tol {G1_TOL}) -> {verdict_a}; \
             G{stage}b readout-full {mb:+.4} +- {sb:.4} -> {verdict_b}; G{stage}c TV(TV1,TVfull) {:?} -> {verdict_c}",
            tv_pairs[w]
        );
        ga.push(json!({"width": h, "diff": ma, "se": sa, "verdict": verdict_a}));
        gb.push(json!({"width": h, "diff": mb, "se": sb, "verdict": verdict_b}));
        gc.push(json!({"width": h, "pairs": tv_pairs[w], "verdict": verdict_c}));
    }
    let all_void = void.iter().all(|v| *v);
    append(
        log,
        &json!({
            "kind": verdict_kind, "stage": stage, "base_steps": base_steps,
            "tol": G1_TOL, "all_void": all_void,
            "void": WIDTHS.iter().zip(&void).map(|(h, v)| json!({"width": h, "void": v})).collect::<Vec<_>>(),
            "a": ga, "b": gb, "c": gc,
            "wall_seconds": started.elapsed().as_secs_f64(),
        }),
    )?;
    println!(
        "\nwrote {log} ({} rows, {:.1}s, all_void {all_void})",
        WIDTHS.len() * FAMILIES.len() * 3,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Run a declared arm at declared widths on the **deployed** base budget.
/// `base_fit` holds the rows the base trains on; `fit` holds the rows the
/// members train on and the rows every metric is computed on. Stage 35 passes
/// the same table for both; Stage 36 passes a stratified half for `base_fit`.
/// A void width skips member training when `skip_void` is set, and then writes
/// one `*_BASE_ROW` in place of the nine arm rows.
#[allow(clippy::too_many_arguments)]
fn run_arm_strong(
    stage: u32,
    base_steps: usize,
    widths: &[usize],
    log: &str,
    row_kind: &str,
    base_row_kind: &str,
    verdict_kind: &str,
    table: &EmbeddingTable,
    fit: &EmbeddingTable,
    base_fit: &EmbeddingTable,
    skip_void: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    run_arm_strong_seeded(
        stage,
        base_steps,
        BASE_SEED,
        widths,
        log,
        row_kind,
        base_row_kind,
        verdict_kind,
        table,
        fit,
        base_fit,
        skip_void,
    )
}

/// The same arm with an explicit base seed. Stage 44 uses this to check whether a
/// cell is a property of the width or an accident of one base: the seed drives the
/// base init and training order, and `main` also uses it for `train_subset`.
#[allow(clippy::too_many_arguments)]
fn run_arm_strong_seeded(
    stage: u32,
    base_steps: usize,
    base_seed: u64,
    widths: &[usize],
    log: &str,
    row_kind: &str,
    base_row_kind: &str,
    verdict_kind: &str,
    table: &EmbeddingTable,
    fit: &EmbeddingTable,
    base_fit: &EmbeddingTable,
    skip_void: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    if base_seed == BASE_SEED {
        std::fs::write(log, "")?;
    }
    let n_base = base_fit.n_train();
    let fit_x = fit.x(Split::Train).to_vec();
    let fit_y = fit.y(Split::Train).to_vec();
    let n_fit = fit_y.len();
    let test_x = table.x(Split::Test).to_vec();
    let test_y = table.y(Split::Test).to_vec();
    let n_test = test_y.len();
    println!(
        "\n=== stage {stage}: base_steps {base_steps} | base seed {base_seed} | base rows {n_base} | fit {n_fit} / test {n_test} | widths {widths:?} ==="
    );

    let mut diffs_a: Vec<Vec<f64>> = Vec::new();
    let mut diffs_b: Vec<Vec<f64>> = Vec::new();
    let mut tv_pairs: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut void: Vec<bool> = Vec::new();
    let mut scored: Vec<bool> = Vec::new();

    for &h in widths {
        let head = MlpHeadPotential::new_with_loss(fit, &[h], LossKind::Nll)?;
        let base_head = MlpHeadPotential::new_with_loss(base_fit, &[h], LossKind::Nll)?;
        let theta = train_base(&base_head, base_head.flat_size(), base_seed, base_steps);
        let base = Base::from_flat(&theta, &head.layers());

        // Headroom: the frozen base's accuracy on the rows the members fit.
        let base_member = Member {
            delta: DMatrix::zeros(base.din, base.hid),
            w2: base.w2.clone(),
            b2: base.b2.clone(),
        };
        let base_probs = probs(&base_member, &base, &fit_x, n_fit);
        let base_acc = accuracy(&base_probs, &fit_y);
        let base_nll = nll(&base_probs, &fit_y);
        let is_void = base_acc >= 1.0;
        void.push(is_void);
        println!(
            "\n## h={h}: base fit NLL {base_nll:.4}, acc {base_acc:.4}{}",
            if is_void {
                " -> VOID (no headroom)"
            } else {
                ""
            }
        );
        if is_void && skip_void {
            scored.push(false);
            append(
                log,
                &json!({
                    "kind": base_row_kind, "stage": stage, "width": h, "site": "base_only",
                    "base_steps": base_steps, "base_seed": base_seed,
                    "base_rows": n_base, "fit_rows": n_fit,
                    "base_fit_acc": base_acc, "base_fit_nll": base_nll,
                }),
            )?;
            diffs_a.push(Vec::new());
            diffs_b.push(Vec::new());
            tv_pairs.push(Vec::new());
            continue;
        }
        scored.push(true);

        let mut arm_rows: Vec<(Site, u64, f64, f64, f64)> = Vec::new();
        let mut da: Vec<f64> = Vec::new();
        let mut db: Vec<f64> = Vec::new();
        let mut tvs: Vec<(f64, f64)> = Vec::new();
        for &family in &FAMILIES {
            let seeds: Vec<u64> = (0..M as u64).map(|k| family + 11 * k).collect();
            let mut arm_ens: Vec<(Site, f64)> = Vec::new();
            for &site in &[Site::First, Site::Readout, Site::Full] {
                let members: Vec<Member> = seeds
                    .iter()
                    .map(|&s| train_member(site, s, &base, &fit_x, &fit_y, n_fit))
                    .collect();
                let test_probs: Vec<Vec<Vec<f64>>> = members
                    .iter()
                    .map(|m| probs(m, &base, &test_x, n_test))
                    .collect();
                let ens = ensemble(&test_probs);
                let ens_nll = nll(&ens, &test_y);
                let ens_acc = accuracy(&ens, &test_y);
                let tv = mean_pairwise_tv(&test_probs);
                let member_nll = test_probs.iter().map(|p| nll(p, &test_y)).sum::<f64>()
                    / test_probs.len() as f64;
                println!(
                    "  [h{h} F{family} {site:?}] ens NLL {ens_nll:.4} acc {ens_acc:.4} member NLL {member_nll:.4} TV {tv:.5}"
                );
                arm_rows.push((site, family, ens_nll, ens_acc, tv));
                arm_ens.push((site, ens_nll));
                append(
                    log,
                    &json!({
                        "kind": row_kind, "stage": stage, "width": h, "site": site.label(),
                        "family": family, "base_steps": base_steps, "base_seed": base_seed,
                        "base_rows": n_base, "fit_rows": n_fit,
                        "base_fit_acc": base_acc, "base_fit_nll": base_nll,
                        "ens_nll": ens_nll, "ens_acc": ens_acc, "member_nll": member_nll,
                        "pairwise_tv": tv, "members": M, "rank": RANK,
                    }),
                )?;
            }
            let first = arm_ens.iter().find(|(s, _)| *s == Site::First).unwrap().1;
            let readout = arm_ens.iter().find(|(s, _)| *s == Site::Readout).unwrap().1;
            let full = arm_ens.iter().find(|(s, _)| *s == Site::Full).unwrap().1;
            da.push(first - full);
            db.push(readout - full);
            let tv_first = arm_rows
                .iter()
                .find(|r| r.0 == Site::First && r.1 == family)
                .unwrap()
                .4;
            let tv_full = arm_rows
                .iter()
                .find(|r| r.0 == Site::Full && r.1 == family)
                .unwrap()
                .4;
            tvs.push((tv_first, tv_full));
        }
        diffs_a.push(da);
        diffs_b.push(db);
        tv_pairs.push(tvs);
    }

    let mut ga: Vec<serde_json::Value> = Vec::new();
    let mut gb: Vec<serde_json::Value> = Vec::new();
    let mut gc: Vec<serde_json::Value> = Vec::new();
    println!("\n# Gate verdicts (family-clustered, 3 families)");
    for (w, &h) in widths.iter().enumerate() {
        if !scored[w] {
            println!("h={h}: VOID (base fits every fit row)");
            ga.push(json!({"width": h, "verdict": "VOID"}));
            gb.push(json!({"width": h, "verdict": "VOID"}));
            gc.push(json!({"width": h, "verdict": "VOID"}));
            continue;
        }
        let (ma, sa) = family_stats(&diffs_a[w]);
        let (mb, sb) = family_stats(&diffs_b[w]);
        let tv_ok = tv_pairs[w].iter().all(|(a, b)| a >= b);
        let (verdict_a, verdict_b, verdict_c) = (
            if ma <= G1_TOL { "PASS" } else { "FAIL" },
            if mb <= G1_TOL { "PASS" } else { "FAIL" },
            if tv_ok { "PASS" } else { "FAIL" },
        );
        println!(
            "h={h}: G{stage}a site1-full {ma:+.4} +- {sa:.4} (tol {G1_TOL}) -> {verdict_a}; \
             G{stage}b readout-full {mb:+.4} +- {sb:.4} -> {verdict_b}; G{stage}c TV(TV1,TVfull) {:?} -> {verdict_c}",
            tv_pairs[w]
        );
        ga.push(json!({"width": h, "diff": ma, "se": sa, "verdict": verdict_a}));
        gb.push(json!({"width": h, "diff": mb, "se": sb, "verdict": verdict_b}));
        gc.push(json!({"width": h, "pairs": tv_pairs[w], "verdict": verdict_c}));
    }
    let all_void = void.iter().all(|v| *v);
    append(
        log,
        &json!({
            "kind": verdict_kind, "stage": stage, "base_steps": base_steps,
            "base_seed": base_seed,
            "base_rows": n_base, "fit_rows": n_fit, "tol": G1_TOL, "all_void": all_void,
            "void": widths.iter().zip(&void).map(|(h, v)| json!({"width": h, "void": v})).collect::<Vec<_>>(),
            "a": ga, "b": gb, "c": gc,
            "wall_seconds": started.elapsed().as_secs_f64(),
        }),
    )?;
    println!(
        "\nwrote {log} ({:.1}s, all_void {all_void})",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Stage 48's declared log list: the deployed arm (`BASE_STEPS = 300`) on the
/// 20NG4 fixture, Stages 36-47. Stage 41 is excluded because it reads the AG News
/// fixture; Stages 33 and 34 because their base budgets are `12` and `2`.
const CENSUS_LOGS: [&str; 11] = [
    "logs/pcnl_hap_gates/stage36_site_half_base.ndjson",
    "logs/pcnl_hap_gates/stage37_site_crossing.ndjson",
    "logs/pcnl_hap_gates/stage38_site_wide.ndjson",
    "logs/pcnl_hap_gates/stage39_site_cross_left.ndjson",
    "logs/pcnl_hap_gates/stage40_site_plateau.ndjson",
    "logs/pcnl_hap_gates/stage42_site_low.ndjson",
    "logs/pcnl_hap_gates/stage43_site_floor.ndjson",
    "logs/pcnl_hap_gates/stage44_site_reseed.ndjson",
    "logs/pcnl_hap_gates/stage45_site_turnover.ndjson",
    "logs/pcnl_hap_gates/stage46_site_floor_reseed.ndjson",
    "logs/pcnl_hap_gates/stage47_site_upper_reseed.ndjson",
];

/// Stage 48 (declared 2026-12-14r): the sign census over every committed cell.
/// It re-reads the deployed-arm logs and counts; it trains nothing.
fn run_census(stage: u32, log: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::{BTreeMap, BTreeSet};
    let started = Instant::now();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    std::fs::write(log, "")?;

    // (base_seed, width) -> (site, family) -> (ens_nll, log stage)
    let mut cells: BTreeMap<(u64, usize), BTreeMap<(String, u64), (f64, u32)>> = BTreeMap::new();
    // (base_seed, width) -> (base_fit_acc sum, rows)
    let mut base_acc: BTreeMap<(u64, usize), (f64, usize)> = BTreeMap::new();
    for path in CENSUS_LOGS {
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            let kind = row["kind"].as_str().unwrap_or_default();
            if !kind.ends_with("ROW") || kind.ends_with("BASE_ROW") {
                continue;
            }
            let site = row["site"].as_str().unwrap_or_default();
            if !matches!(site, "site1" | "readout" | "full") {
                continue;
            }
            if row["base_steps"].as_u64() != Some(DEPLOYED_BASE_STEPS as u64) {
                continue;
            }
            let seed = row["base_seed"].as_u64().unwrap_or(BASE_SEED);
            let width = row["width"].as_u64().unwrap() as usize;
            let family = row["family"].as_u64().unwrap();
            let nll = row["ens_nll"].as_f64().unwrap();
            let src = row["stage"].as_u64().unwrap() as u32;
            cells
                .entry((seed, width))
                .or_default()
                .insert((site.to_string(), family), (nll, src));
            let acc = row["base_fit_acc"].as_f64().unwrap();
            let e = base_acc.entry((seed, width)).or_insert((0.0, 0));
            *e = (e.0 + acc, e.1 + 1);
        }
    }

    let arms = ["site1", "readout"];
    let mut scored = 0usize;
    let mut dropped: Vec<(u64, usize, &'static str)> = Vec::new();
    let mut positive: Vec<(u64, usize, &'static str, f64)> = Vec::new();
    let mut worst_adapter: Option<(u64, usize, f64)> = None;
    let mut rows: Vec<(u64, usize, &'static str, f64, f64, u32)> = Vec::new();

    for (&(seed, width), by) in &cells {
        let (acc_sum, acc_n) = base_acc[&(seed, width)];
        let acc = acc_sum / acc_n as f64;
        for arm in arms {
            let complete = FAMILIES.iter().all(|f| {
                by.contains_key(&(arm.to_string(), *f))
                    && by.contains_key(&("full".to_string(), *f))
            });
            if !complete {
                dropped.push((seed, width, arm));
                continue;
            }
            let diff = FAMILIES
                .iter()
                .map(|f| by[&(arm.to_string(), *f)].0 - by[&("full".to_string(), *f)].0)
                .sum::<f64>()
                / FAMILIES.len() as f64;
            let src = by[&(arm.to_string(), FAMILIES[0])].1;
            rows.push((seed, width, arm, diff, acc, src));
            if acc >= 1.0 {
                continue;
            }
            if diff > 0.0 {
                positive.push((seed, width, arm, diff));
            }
            if arm == "site1" && worst_adapter.map(|w| diff > w.2).unwrap_or(true) {
                worst_adapter = Some((seed, width, diff));
            }
        }
        if acc < 1.0 {
            scored += 1;
        }
    }

    println!(
        "\n# Stage {stage} census ({} logs, tol {G1_TOL})",
        CENSUS_LOGS.len()
    );
    println!("\n| seed | width | arm | diff | base fit acc | from |");
    println!("|---|---|---|---|---|---|");
    for (seed, width, arm, diff, acc, src) in &rows {
        println!("| `{seed}` | `{width}` | `{arm}` | `{diff:+.4}` | `{acc:.4}` | {src} |");
    }
    for (seed, width, arm) in &dropped {
        println!("dropped: seed `{seed}` width `{width}` arm `{arm}` (incomplete family set)");
    }

    let flipping: BTreeSet<(u64, usize)> = positive.iter().map(|p| (p.0, p.1)).collect();
    let a_ok = flipping.len() <= 1;
    let b_ok = positive.iter().all(|p| p.3 <= G1_TOL);
    let c_ok = scored >= 20;
    let (verdict_a, verdict_b, verdict_c) = (
        if a_ok { "PASS" } else { "FAIL" },
        if b_ok { "PASS" } else { "FAIL" },
        if c_ok { "PASS" } else { "FAIL" },
    );
    println!(
        "\nG{stage}a positive cells share one (seed, width): {:?} -> {verdict_a};
         G{stage}b every positive cell <= {G1_TOL}: {:.4} max -> {verdict_b};
         G{stage}c scored cells {} >= 20 -> {verdict_c}",
        flipping,
        positive
            .iter()
            .map(|p| p.3)
            .fold(f64::NEG_INFINITY, f64::max),
        scored,
    );
    println!(
        "adapter's largest cell: {:?}; positive cells: {:?}",
        worst_adapter, positive
    );

    for (seed, width, arm, diff, acc, src) in &rows {
        append(
            log,
            &json!({
                "kind": "SITE_CENSUS_ROW", "stage": stage, "source_stage": src,
                "base_seed": seed, "width": width, "site": arm, "diff": diff,
                "base_fit_acc": acc, "tol": G1_TOL, "void": *acc >= 1.0,
            }),
        )?;
    }
    append(
        log,
        &json!({
            "kind": "SITE_CENSUS_VERDICT", "stage": stage, "logs": CENSUS_LOGS.len(),
            "tol": G1_TOL, "cells": scored, "arm_cells": rows.len(),
            "dropped": dropped.iter().map(|(s, w, a)| json!({"base_seed": s, "width": w, "site": a})).collect::<Vec<_>>(),
            "positive": positive.iter().map(|(s, w, a, d)| json!({"base_seed": s, "width": w, "site": a, "diff": d})).collect::<Vec<_>>(),
            "flipping": flipping.iter().map(|(s, w)| json!({"base_seed": s, "width": w})).collect::<Vec<_>>(),
            "adapter_max": worst_adapter.map(|w| json!({"base_seed": w.0, "width": w.1, "diff": w.2})),
            "a": verdict_a, "b": verdict_b, "c": verdict_c,
            "wall_seconds": started.elapsed().as_secs_f64(),
        }),
    )?;
    println!("\nwrote {log} ({:.1}s)", started.elapsed().as_secs_f64());
    Ok(())
}

/// Stage 49 (declared 2026-12-14s): the pairwise-TV census over the deployed-arm logs.
/// It re-reads `CENSUS_LOGS` and asks whether the adapter's functional diversity stays
/// positive, stays at least as large as the full-fit arm's, and falls from the narrow
/// band (`width <= 128`) to the wide band (`width >= 256`). It trains nothing.
fn run_tv_census(stage: u32, log: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    let started = Instant::now();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    std::fs::write(log, "")?;

    // (base_seed, width) -> (site, family) -> (pairwise_tv, source stage)
    let mut cells: BTreeMap<(u64, usize), BTreeMap<(String, u64), (f64, u32)>> = BTreeMap::new();
    let mut base_acc: BTreeMap<(u64, usize), (f64, usize)> = BTreeMap::new();
    for path in CENSUS_LOGS {
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            let kind = row["kind"].as_str().unwrap_or_default();
            if !kind.ends_with("ROW") || kind.ends_with("BASE_ROW") {
                continue;
            }
            let site = row["site"].as_str().unwrap_or_default();
            if !matches!(site, "site1" | "readout" | "full") {
                continue;
            }
            if row["base_steps"].as_u64() != Some(DEPLOYED_BASE_STEPS as u64) {
                continue;
            }
            let seed = row["base_seed"].as_u64().unwrap_or(BASE_SEED);
            let width = row["width"].as_u64().unwrap() as usize;
            let family = row["family"].as_u64().unwrap();
            let tv = row["pairwise_tv"].as_f64().unwrap();
            let src = row["stage"].as_u64().unwrap() as u32;
            cells
                .entry((seed, width))
                .or_default()
                .insert((site.to_string(), family), (tv, src));
            let acc = row["base_fit_acc"].as_f64().unwrap();
            let e = base_acc.entry((seed, width)).or_insert((0.0, 0));
            *e = (e.0 + acc, e.1 + 1);
        }
    }

    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut dropped: Vec<(u64, usize)> = Vec::new();
    let mut scored = 0usize;
    let mut all_positive = true;
    let mut all_ordered = true;
    let mut min_site1 = f64::INFINITY;
    let mut min_full = f64::INFINITY;
    // (base_seed) -> (narrow sum, n, wide sum, n)
    let mut bands: BTreeMap<u64, (f64, usize, f64, usize)> = BTreeMap::new();

    for (&(seed, width), by) in &cells {
        let (acc_sum, acc_n) = base_acc[&(seed, width)];
        let acc = acc_sum / acc_n as f64;
        let complete = ["site1", "readout", "full"].iter().all(|s| {
            FAMILIES
                .iter()
                .all(|f| by.contains_key(&(s.to_string(), *f)))
        });
        if !complete {
            dropped.push((seed, width));
            continue;
        }
        let mean_of = |site: &str| -> f64 {
            FAMILIES
                .iter()
                .map(|f| by[&(site.to_string(), *f)].0)
                .sum::<f64>()
                / FAMILIES.len() as f64
        };
        let site1_tv: Vec<f64> = FAMILIES
            .iter()
            .map(|f| by[&("site1".to_string(), *f)].0)
            .collect();
        let full_tv: Vec<f64> = FAMILIES
            .iter()
            .map(|f| by[&("full".to_string(), *f)].0)
            .collect();
        let readout_tv: Vec<f64> = FAMILIES
            .iter()
            .map(|f| by[&("readout".to_string(), *f)].0)
            .collect();
        let (site1_mean, full_mean, readout_mean) =
            (mean_of("site1"), mean_of("full"), mean_of("readout"));
        let src = by[&("site1".to_string(), FAMILIES[0])].1;
        let void = acc >= 1.0;
        let above = site1_tv
            .iter()
            .zip(&full_tv)
            .filter(|(a, b)| a >= b)
            .count();
        if !void {
            scored += 1;
            if site1_mean.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                all_positive = false;
            }
            if above != FAMILIES.len() {
                all_ordered = false;
            }
            if site1_mean < min_site1 {
                min_site1 = site1_mean;
            }
            if full_mean < min_full {
                min_full = full_mean;
            }
            let e = bands.entry(seed).or_insert((0.0, 0, 0.0, 0));
            if width <= 128 {
                e.0 += site1_mean;
                e.1 += 1;
            } else if width >= 256 {
                e.2 += site1_mean;
                e.3 += 1;
            }
        }
        rows.push(json!({
            "kind": "TV_CENSUS_ROW", "stage": stage, "source_stage": src,
            "base_seed": seed, "width": width,
            "site1_tv": site1_tv, "full_tv": full_tv, "readout_tv": readout_tv,
            "site1_mean": site1_mean, "full_mean": full_mean, "readout_mean": readout_mean,
            "site1_above_full_families": above,
            "base_fit_acc": acc, "void": void,
        }));
    }

    let c_ok = scored >= 20;
    let mut band_rows: Vec<serde_json::Value> = Vec::new();
    let mut d_ok = true;
    let mut band_seeds = 0usize;
    for (&seed, &(ns, nn, ws, wn)) in &bands {
        if nn == 0 || wn == 0 {
            continue;
        }
        band_seeds += 1;
        let narrow = ns / nn as f64;
        let wide = ws / wn as f64;
        if wide.partial_cmp(&narrow) != Some(std::cmp::Ordering::Less) {
            d_ok = false;
        }
        band_rows.push(json!({
            "base_seed": seed, "narrow_cells": nn, "wide_cells": wn,
            "narrow_mean": narrow, "wide_mean": wide,
            "ratio": wide / narrow,
        }));
    }
    if band_seeds != 3 {
        d_ok = false;
    }
    let (verdict_a, verdict_b, verdict_c, verdict_d) = (
        if all_positive { "PASS" } else { "FAIL" },
        if all_ordered { "PASS" } else { "FAIL" },
        if c_ok { "PASS" } else { "FAIL" },
        if d_ok { "PASS" } else { "FAIL" },
    );

    println!("\n# Stage {stage} TV census ({} logs)", CENSUS_LOGS.len());
    println!("\n| seed | width | site1 mean TV | full mean TV | readout mean TV | base fit acc |");
    println!("|---|---|---|---|---|---|");
    for r in &rows {
        println!(
            "| `{}` | `{}` | `{:.5}` | `{:.5}` | `{:.5}` | `{:.4}` |",
            r["base_seed"],
            r["width"],
            r["site1_mean"].as_f64().unwrap(),
            r["full_mean"].as_f64().unwrap(),
            r["readout_mean"].as_f64().unwrap(),
            r["base_fit_acc"].as_f64().unwrap(),
        );
    }
    for (seed, width) in &dropped {
        println!("dropped: seed `{seed}` width `{width}` (incomplete family set)");
    }
    println!("\n| seed | narrow mean TV | wide mean TV | ratio |");
    println!("|---|---|---|---|");
    for b in &band_rows {
        println!(
            "| `{}` | `{:.5}` | `{:.5}` | `{:.3}` |",
            b["base_seed"],
            b["narrow_mean"].as_f64().unwrap(),
            b["wide_mean"].as_f64().unwrap(),
            b["ratio"].as_f64().unwrap(),
        );
    }
    println!(
        "\nG{stage}a every scored cell site1 mean TV > 0: {all_positive} -> {verdict_a};\n\
         G{stage}b site1 TV >= full TV in every family of every cell: {all_ordered} -> {verdict_b};\n\
         G{stage}c scored cells {scored} >= 20 -> {verdict_c};\n\
         G{stage}d wide-band mean < narrow-band mean on {band_seeds} seeds: {d_ok} -> {verdict_d}"
    );

    for r in &rows {
        append(log, r)?;
    }
    append(
        log,
        &json!({
            "kind": "TV_CENSUS_VERDICT", "stage": stage, "logs": CENSUS_LOGS.len(),
            "cells": scored, "rows": rows.len(),
            "dropped": dropped.iter().map(|(s, w)| json!({"base_seed": s, "width": w})).collect::<Vec<_>>(),
            "min_site1_mean": min_site1, "min_full_mean": min_full,
            "bands": band_rows,
            "a": verdict_a, "b": verdict_b, "c": verdict_c, "d": verdict_d,
            "wall_seconds": started.elapsed().as_secs_f64(),
        }),
    )?;
    println!("\nwrote {log} ({:.1}s)", started.elapsed().as_secs_f64());
    Ok(())
}

/// Stage 50's declared log list: the four site logs outside the deployed 20NG4 arm.
/// Stage 34 is the weak `2`-step base; Stage 41 is AG News on the deployed half base;
/// Stages 33 and 35 are the two void stages (Stage 35 has only base rows).
const OFF_CENSUS_LOGS: [&str; 4] = [
    "logs/pcnl_hap_gates/stage33_site_width.ndjson",
    "logs/pcnl_hap_gates/stage34_site_weak.ndjson",
    "logs/pcnl_hap_gates/stage35_site_strong.ndjson",
    "logs/pcnl_hap_gates/stage41_site_agnews.ndjson",
];

/// Stage 50 (declared 2026-12-15a): the pairwise-TV census over the other site logs.
/// It asks whether the Stage 49 reading holds off the deployed 20NG4 arm: site1's
/// TV stays positive, stays at least `full`'s, and the readout control stays zero.
/// It reads logs and trains nothing.
fn run_tv_census_off(stage: u32, log: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    let started = Instant::now();
    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    std::fs::write(log, "")?;

    // (source stage, width) -> (site, family) -> pairwise_tv
    let mut cells: BTreeMap<(u32, usize), BTreeMap<(String, u64), f64>> = BTreeMap::new();
    let mut base_acc: BTreeMap<(u32, usize), (f64, usize)> = BTreeMap::new();
    let mut cell_seed: BTreeMap<(u32, usize), u64> = BTreeMap::new();
    for path in OFF_CENSUS_LOGS {
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            let kind = row["kind"].as_str().unwrap_or_default();
            if !kind.ends_with("ROW") || kind.ends_with("BASE_ROW") {
                continue;
            }
            let site = row["site"].as_str().unwrap_or_default();
            if !matches!(site, "site1" | "readout" | "full") {
                continue;
            }
            let src = row["stage"].as_u64().unwrap() as u32;
            let width = row["width"].as_u64().unwrap() as usize;
            let family = row["family"].as_u64().unwrap();
            let tv = row["pairwise_tv"].as_f64().unwrap();
            let seed = row["base_seed"].as_u64().unwrap_or(BASE_SEED);
            cells
                .entry((src, width))
                .or_default()
                .insert((site.to_string(), family), tv);
            cell_seed.insert((src, width), seed);
            let acc = row["base_fit_acc"].as_f64().unwrap();
            let e = base_acc.entry((src, width)).or_insert((0.0, 0));
            *e = (e.0 + acc, e.1 + 1);
        }
    }

    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut dropped: Vec<(u32, usize)> = Vec::new();
    let mut scored_by_stage: BTreeMap<u32, usize> = BTreeMap::new();
    let mut scored = 0usize;
    let mut all_positive = true;
    let mut all_ordered = true;
    let mut all_zero_control = true;
    let mut min_site1 = f64::INFINITY;
    let mut min_full = f64::INFINITY;

    for (&(src, width), by) in &cells {
        let (acc_sum, acc_n) = base_acc[&(src, width)];
        let acc = acc_sum / acc_n as f64;
        let complete = ["site1", "readout", "full"].iter().all(|s| {
            FAMILIES
                .iter()
                .all(|f| by.contains_key(&(s.to_string(), *f)))
        });
        if !complete {
            dropped.push((src, width));
            continue;
        }
        let vec_of = |site: &str| -> Vec<f64> {
            FAMILIES
                .iter()
                .map(|f| by[&(site.to_string(), *f)])
                .collect()
        };
        let site1_tv = vec_of("site1");
        let full_tv = vec_of("full");
        let readout_tv = vec_of("readout");
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (site1_mean, full_mean, readout_mean) =
            (mean(&site1_tv), mean(&full_tv), mean(&readout_tv));
        let void = acc >= 1.0;
        let above = site1_tv
            .iter()
            .zip(&full_tv)
            .filter(|(a, b)| a >= b)
            .count();
        if !void {
            scored += 1;
            *scored_by_stage.entry(src).or_insert(0) += 1;
            if site1_mean.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                all_positive = false;
            }
            if above != FAMILIES.len() {
                all_ordered = false;
            }
            if readout_mean != 0.0 {
                all_zero_control = false;
            }
            if site1_mean < min_site1 {
                min_site1 = site1_mean;
            }
            if full_mean < min_full {
                min_full = full_mean;
            }
        }
        rows.push(json!({
            "kind": "TV_OFF_ROW", "stage": stage, "source_stage": src,
            "base_seed": cell_seed[&(src, width)], "width": width,
            "site1_tv": site1_tv, "full_tv": full_tv, "readout_tv": readout_tv,
            "site1_mean": site1_mean, "full_mean": full_mean, "readout_mean": readout_mean,
            "site1_above_full_families": above,
            "base_fit_acc": acc, "void": void,
        }));
    }

    let d_ok = scored >= 15
        && scored_by_stage.get(&34).copied().unwrap_or(0) >= 9
        && scored_by_stage.get(&41).copied().unwrap_or(0) >= 6;
    let (verdict_a, verdict_b, verdict_c, verdict_d) = (
        if all_positive { "PASS" } else { "FAIL" },
        if all_ordered { "PASS" } else { "FAIL" },
        if all_zero_control { "PASS" } else { "FAIL" },
        if d_ok { "PASS" } else { "FAIL" },
    );

    println!(
        "\n# Stage {stage} TV census off the deployed arm ({} logs)",
        OFF_CENSUS_LOGS.len()
    );
    println!(
        "\n| source | seed | width | site1 mean TV | full mean TV | readout mean TV | above | base fit acc | void |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for r in &rows {
        println!(
            "| {} | `{}` | `{}` | `{:.5}` | `{:.5}` | `{:.5}` | `{}`/3 | `{:.4}` | {} |",
            r["source_stage"],
            r["base_seed"],
            r["width"],
            r["site1_mean"].as_f64().unwrap(),
            r["full_mean"].as_f64().unwrap(),
            r["readout_mean"].as_f64().unwrap(),
            r["site1_above_full_families"],
            r["base_fit_acc"].as_f64().unwrap(),
            r["void"],
        );
    }
    for (src, width) in &dropped {
        println!("dropped: source `{src}` width `{width}` (incomplete family set)");
    }
    println!(
        "\nG{stage}a site1 mean TV > 0 every scored cell: {all_positive} -> {verdict_a};\n\
         G{stage}b site1 TV >= full TV in every family of every scored cell: {all_ordered} -> {verdict_b};\n\
         G{stage}c readout mean TV == 0 in every scored cell: {all_zero_control} -> {verdict_c};\n\
         G{stage}d scored cells {scored} >= 15 with Stage 34 >= 9 and Stage 41 >= 6: {d_ok} -> {verdict_d}"
    );

    for r in &rows {
        append(log, r)?;
    }
    append(
        log,
        &json!({
            "kind": "TV_OFF_VERDICT", "stage": stage, "logs": OFF_CENSUS_LOGS.len(),
            "cells": scored, "rows": rows.len(),
            "scored_by_stage": scored_by_stage.iter().map(|(s, n)| json!({"source_stage": s, "cells": n})).collect::<Vec<_>>(),
            "dropped": dropped.iter().map(|(s, w)| json!({"source_stage": s, "width": w})).collect::<Vec<_>>(),
            "min_site1_mean": min_site1, "min_full_mean": min_full,
            "a": verdict_a, "b": verdict_b, "c": verdict_c, "d": verdict_d,
            "wall_seconds": started.elapsed().as_secs_f64(),
        }),
    )?;
    println!("\nwrote {log} ({:.1}s)", started.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let table = EmbeddingTable::load(std::path::Path::new(FIXTURE_20NG4))?;
    let stages: Vec<u32> = match std::env::args().nth(1) {
        Some(s) => s
            .split(',')
            .map(|t| t.trim().parse::<u32>())
            .collect::<Result<Vec<_>, _>>()?,
        None => vec![35],
    };
    if stages.contains(&48) {
        // Stage 48 (declared 2026-12-14r): the sign census over every committed cell.
        run_census(48, "logs/pcnl_hap_gates/stage48_site_census.ndjson")?;
    }
    if stages.contains(&49) {
        // Stage 49 (declared 2026-12-14s): the pairwise-TV census over the committed cells.
        run_tv_census(49, "logs/pcnl_hap_gates/stage49_tv_census.ndjson")?;
    }
    if stages.contains(&50) {
        // Stage 50 (declared 2026-12-15a): the TV census over the other site logs.
        run_tv_census_off(50, "logs/pcnl_hap_gates/stage50_tv_census_off.ndjson")?;
    }
    if stages.contains(&33) || stages.contains(&34) {
        let (fit, _cal, _) = table.calibration_split(6, BASE_SEED, 0.0)?;
        if stages.contains(&33) {
            // Stage 33 (declared 2026-12-14b): the Stage 0 base.
            run_arm(
                33,
                12,
                "logs/pcnl_hap_gates/stage33_site_width.ndjson",
                "SITE_ROW",
                "SITE_VERDICT",
                &table,
                &fit,
            )?;
        }
        if stages.contains(&34) {
            // Stage 34 (declared 2026-12-14c): Stage 6's weak base.
            run_arm(
                34,
                2,
                "logs/pcnl_hap_gates/stage34_site_weak.ndjson",
                "SITE_WEAK_ROW",
                "SITE_WEAK_VERDICT",
                &table,
                &fit,
            )?;
        }
    }
    if stages.contains(&37) {
        // Stage 37 (declared 2026-12-14f): one width between 128 and 192, on Stage 36's arm.
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            37,
            DEPLOYED_BASE_STEPS,
            &[160],
            "logs/pcnl_hap_gates/stage37_site_crossing.ndjson",
            "SITE_CROSS_ROW",
            "SITE_CROSS_BASE_ROW",
            "SITE_CROSS_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&38) {
        // Stage 38 (declared 2026-12-14g): does the full-fit deficit keep growing?
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            38,
            DEPLOYED_BASE_STEPS,
            &[320, 384],
            "logs/pcnl_hap_gates/stage38_site_wide.ndjson",
            "SITE_WIDE_ROW",
            "SITE_WIDE_BASE_ROW",
            "SITE_WIDE_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&39) {
        // Stage 39 (declared 2026-12-14i): the crossing's left end, on Stage 36's arm.
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            39,
            DEPLOYED_BASE_STEPS,
            &[128],
            "logs/pcnl_hap_gates/stage39_site_cross_left.ndjson",
            "SITE_LEFT_ROW",
            "SITE_LEFT_BASE_ROW",
            "SITE_LEFT_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&40) {
        // Stage 40 (declared 2026-12-14j): does the growth stop above 384?
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            40,
            DEPLOYED_BASE_STEPS,
            &[512],
            "logs/pcnl_hap_gates/stage40_site_plateau.ndjson",
            "SITE_PLATEAU_ROW",
            "SITE_PLATEAU_BASE_ROW",
            "SITE_PLATEAU_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&42) {
        // Stage 42 (declared 2026-12-14l): brackets for the crossing below 128.
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            42,
            DEPLOYED_BASE_STEPS,
            &[96, 64],
            "logs/pcnl_hap_gates/stage42_site_low.ndjson",
            "SITE_LOW_ROW",
            "SITE_LOW_BASE_ROW",
            "SITE_LOW_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&43) {
        // Stage 43 (declared 2026-12-14m): brackets for the crossing below 64.
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            43,
            DEPLOYED_BASE_STEPS,
            &[48, 32],
            "logs/pcnl_hap_gates/stage43_site_floor.ndjson",
            "SITE_FLOOR_ROW",
            "SITE_FLOOR_BASE_ROW",
            "SITE_FLOOR_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&44) {
        // Stage 44 (declared 2026-12-14n): does the 128 dip survive a new base seed?
        for seed in [3301u64, 4401] {
            let base_fit = table.train_subset(30, seed)?;
            run_arm_strong_seeded(
                44,
                DEPLOYED_BASE_STEPS,
                seed,
                &[96, 128, 160],
                "logs/pcnl_hap_gates/stage44_site_reseed.ndjson",
                "SITE_RESEED_ROW",
                "SITE_RESEED_BASE_ROW",
                "SITE_RESEED_VERDICT",
                &table,
                &table,
                &base_fit,
                true,
            )?;
        }
    }
    if stages.contains(&47) {
        // Stage 47 (declared 2026-12-14q): the crossing's upper end on a third base seed.
        {
            let seed = 5501u64;
            let base_fit = table.train_subset(30, seed)?;
            run_arm_strong_seeded(
                47,
                DEPLOYED_BASE_STEPS,
                seed,
                &[96, 128],
                "logs/pcnl_hap_gates/stage47_site_upper_reseed.ndjson",
                "SITE_UPPER_ROW",
                "SITE_UPPER_BASE_ROW",
                "SITE_UPPER_VERDICT",
                &table,
                &table,
                &base_fit,
                true,
            )?;
        }
    }
    if stages.contains(&45) {
        // Stage 45 (declared 2026-12-14o): does the 512 turnover survive a reseed?
        for seed in [3301u64, 4401] {
            let base_fit = table.train_subset(30, seed)?;
            run_arm_strong_seeded(
                45,
                DEPLOYED_BASE_STEPS,
                seed,
                &[384, 512],
                "logs/pcnl_hap_gates/stage45_site_turnover.ndjson",
                "SITE_TURNOVER_ROW",
                "SITE_TURNOVER_BASE_ROW",
                "SITE_TURNOVER_VERDICT",
                &table,
                &table,
                &base_fit,
                true,
            )?;
        }
    }
    if stages.contains(&46) {
        // Stage 46 (declared 2026-12-14p): is the crossing's lower bound base-specific?
        for seed in [3301u64, 4401] {
            let base_fit = table.train_subset(30, seed)?;
            run_arm_strong_seeded(
                46,
                DEPLOYED_BASE_STEPS,
                seed,
                &[32, 48],
                "logs/pcnl_hap_gates/stage46_site_floor_reseed.ndjson",
                "SITE_FLOOR_ROW",
                "SITE_FLOOR_BASE_ROW",
                "SITE_FLOOR_VERDICT",
                &table,
                &table,
                &base_fit,
                true,
            )?;
        }
    }
    if stages.contains(&41) {
        // Stage 41 (declared 2026-12-14k): the same arm on a second corpus.
        let agnews = EmbeddingTable::load(std::path::Path::new(AGNEWS_FIXTURE))?;
        let base_fit = agnews.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            41,
            DEPLOYED_BASE_STEPS,
            &[160, 256],
            "logs/pcnl_hap_gates/stage41_site_agnews.ndjson",
            "SITE_AGNEWS_ROW",
            "SITE_AGNEWS_BASE_ROW",
            "SITE_AGNEWS_VERDICT",
            &agnews,
            &agnews,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&36) {
        // Stage 36 (declared 2026-12-14e): the deployed base sees a stratified
        // half of the rows, the members and the metrics use all of them.
        let base_fit = table.train_subset(30, BASE_SEED)?;
        run_arm_strong(
            36,
            DEPLOYED_BASE_STEPS,
            &[192, 256],
            "logs/pcnl_hap_gates/stage36_site_half_base.ndjson",
            "SITE_HALF_ROW",
            "SITE_HALF_BASE_ROW",
            "SITE_HALF_VERDICT",
            &table,
            &table,
            &base_fit,
            true,
        )?;
    }
    if stages.contains(&35) {
        // Stage 35 (declared 2026-12-14d): the deployed base, all 240 fit rows.
        run_arm_strong(
            35,
            DEPLOYED_BASE_STEPS,
            &[192, 256],
            "logs/pcnl_hap_gates/stage35_site_strong.ndjson",
            "SITE_STRONG_ROW",
            "SITE_STRONG_BASE_ROW",
            "SITE_STRONG_VERDICT",
            &table,
            &table,
            &table,
            true,
        )?;
    }
    Ok(())
}
