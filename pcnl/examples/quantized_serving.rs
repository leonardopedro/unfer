//! Stage 2b of `pcnl/RESEARCH_PLAN.md` — serving a trained member at a declared
//! bit-width, on the frozen 20 Newsgroups embedding fixture.
//!
//! Executable part of gate **G3b**, on one split, one seed family and a
//! predeclared grid. Nothing here is tuned on test rows: the quantizer sees the
//! weights only, and the scale of every block comes from the weights.
//!
//! What it prints, per arm:
//!
//! * `rel_err` (`‖q−w‖/‖w‖`), `rho` (`‖q‖/‖w‖`) and `max/RMS` (the tail
//!   statistic) of every weight matrix, aggregated;
//! * served test **NLL**, **ECE** and **accuracy** against the fp32 artifact for
//!   the standard and the normalized (`model::Variant::Cosine`) head, so the
//!   "bounded scale ⇒ quantization-friendly" premise is measured on the head
//!   rather than assumed;
//! * the same number for the radius-restored artifact, which is the copy that
//!   may be served in the normalized convention (§Stage 2b item 6);
//! * a per-tensor 4-bit arm as the outlier-sensitive control, and the pure
//!   angular grid as the declared alternative;
//! * `bytes/param` and the count of distinct artifacts, so a cheap ensemble
//!   cannot hide behind a collapsed one.
//!
//! Training is a plain full-batch Adam on the head's own mean loss — a means to
//! an artifact, not a pCNL run. The plan's campaign proper is Stage 2.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example quantized_serving
//! ```

use candle_core::{Device, Tensor};
use pcnl::normalize::NormGrad;
use pcnl::quantize::{QuantSpec, Quantized, frobenius, quantize, quantize_angular, restore_radius};
use pcnl::target::Potential;
use pcnl::text_head::{EmbeddingTable, MlpHeadPotential, Split};

const HIDDEN: [usize; 1] = [32];
const STEPS: usize = 600;
const LR: f64 = 0.02;
const INIT_STD: f64 = 0.3;
const SEED: u64 = 2201;

fn dev() -> &'static Device {
    pcnl::device::stage_device()
}

/// Deterministic flat init, same convention as `vector_model::init_flat_prior`.
fn init_flat(n: usize, std: f64, seed: u64) -> Vec<f32> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = StandardNormal;
    (0..n)
        .map(|_| (std * <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng)) as f32)
        .collect()
}

/// Full-batch Adam on the head's mean loss with the exact normalization
/// derivative (the convention Stage 2b item 6 requires for in-loop training).
fn train(head: &MlpHeadPotential, n: usize, seed: u64) -> Vec<f32> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let mut theta = init_flat(n, INIT_STD, seed);
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    for t in 1..=STEPS {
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
            let step = LR * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
            theta[i] = (f64::from(theta[i]) - step) as f32;
        }
    }
    theta
}

/// `(start, len)` of every **weight** matrix in the flat layout, skipping the
/// bias vector that follows each one.
fn weight_blocks(layers: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0usize;
    for &(fin, fout) in layers {
        out.push((at, fin * fout));
        at += fin * fout + fout;
    }
    out
}

/// Quantize the weight matrices in place; biases stay fp32 (weight-only
/// serving, declared in the banner).
fn quantize_weights(
    theta: &[f32],
    blocks: &[(usize, usize)],
    spec: QuantSpec,
) -> (Vec<f32>, Vec<Quantized>) {
    let mut out = theta.to_vec();
    let mut records = Vec::new();
    for &(start, len) in blocks {
        let q = quantize(&theta[start..start + len], spec);
        out[start..start + len].copy_from_slice(&q.values);
        records.push(q);
    }
    (out, records)
}

fn restore_weights(theta: &[f32], blocks: &[(usize, usize)], records: &[Quantized]) -> Vec<f32> {
    let mut out = theta.to_vec();
    for (i, &(start, len)) in blocks.iter().enumerate() {
        let r = restore_radius(&records[i], frobenius(&theta[start..start + len]));
        out[start..start + len].copy_from_slice(&r);
    }
    out
}

/// The 4-bit numbers, but with one scale per matrix and the direction-only
/// angular grid, respectively.
struct Metrics {
    nll: f64,
    ece: f64,
    acc: f64,
    /// Per-row NLL, so an arm's difference is paired row by row.
    row_nll: Vec<f64>,
}

/// Paired standard error of `arm − base` over the test rows.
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

fn metrics(head: &MlpHeadPotential, table: &EmbeddingTable, theta: &[f32]) -> Metrics {
    let x = table.x(Split::Test);
    let y = table.y(Split::Test);
    let rows = y.len();
    let probs = head.proba_rows(theta, x, rows).expect("proba");
    let classes = table.classes();
    let mut nll = 0.0;
    let mut row_nll = Vec::with_capacity(rows);
    let mut acc = 0.0;
    // 15 equal-width confidence bins.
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
            let c = conf / count as f64;
            let a = hit / count as f64;
            ece += (count as f64 / rows as f64) * (c - a).abs();
        }
    }
    let _ = classes;
    Metrics {
        nll: nll / rows as f64,
        ece,
        acc: acc / rows as f64,
        row_nll,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture)?;
    let (fit, cal, _) = table.calibration_split(6, SEED, 0.0)?;
    println!(
        "fixture: {} train / {} test, d = {}, classes = {}",
        table.n_train(),
        table.n_test(),
        table.dim(),
        table.classes()
    );
    println!(
        "fit {} rows, calibration {} rows, seed {SEED}, Adam {STEPS} steps lr {LR}",
        fit.n_train(),
        cal.n_train()
    );

    // The declared grid. `block = 0` is the per-tensor control.
    let specs = [
        ("int8/block128", QuantSpec::new(8, 128)),
        ("int8/block32", QuantSpec::new(8, 32)),
        ("int8/tensor", QuantSpec::new(8, 0)),
        ("int4/block128", QuantSpec::new(4, 128)),
        ("int4/block32", QuantSpec::new(4, 32)),
        ("int4/tensor", QuantSpec::new(4, 0)),
    ];

    let variants: [(&str, bool); 2] = [("standard", false), ("normalized", true)];

    println!("\n## Served artifact: weight-only quantization, biases fp32");
    println!(
        "| head | arm | rel_err | rho | max/RMS | NLL | dNLL ± se | ECE | dECE | acc | dacc | bytes/param |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");

    let mut digest = Vec::new();
    for (vname, normalize) in variants {
        let base = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, pcnl::text_head::LossKind::Nll)?;
        let head = if normalize {
            base.with_normalization()
        } else {
            base
        };
        let n = head.flat_size();
        let theta = train(&head, n, SEED);
        let blocks = weight_blocks(&head.layers());

        let fp = metrics(&head, &table, &theta);
        println!(
            "| {vname} | fp32 | — | — | — | {:.4} | — | {:.4} | — | {:.3} | — | 4.00 |",
            fp.nll, fp.ece, fp.acc
        );

        for (label, spec) in specs {
            let (q, records) = quantize_weights(&theta, &blocks, spec);
            let m = metrics(&head, &table, &q);
            let rel: f64 = records.iter().map(|r| r.rel_err).sum::<f64>() / records.len() as f64;
            let rho: f64 = records.iter().map(|r| r.rho).sum::<f64>() / records.len() as f64;
            let tail: f64 =
                records.iter().map(|r| r.max_over_rms).sum::<f64>() / records.len() as f64;
            let weights: usize = blocks.iter().map(|&(_, len)| len).sum();
            let bp = 4.0 * (n - weights) as f64 / n as f64
                + spec.bits as f64 * weights as f64 / n as f64;
            let se = paired_se(&m, &fp);
            println!(
                "| {vname} | {label} | {:.4} | {:.4} | {:.2} | {:.4} | {:+.4} ± {se:.4} | {:.4} | {:+.4} | {:.3} | {:+.3} | {:.2} |",
                rel,
                rho,
                tail,
                m.nll,
                m.nll - fp.nll,
                m.ece,
                m.ece - fp.ece,
                m.acc,
                m.acc - fp.acc,
                bp
            );
            let _ = se;
            digest.push((
                vname,
                label,
                m.nll - fp.nll,
                m.nll,
                fp.nll,
                (m.nll - fp.nll).abs(),
            ));

            // The copy that may be served in the normalized convention: the
            // radius is restored so the effective gradient scale does not move.
            if normalize {
                let r = restore_weights(&theta, &blocks, &records);
                let rm = metrics(&head, &table, &r);
                println!(
                    "| {vname} | {label}+radius | {:.4} | 1.0000 | {:.2} | {:.4} | {:+.4} ± {:.4} | {:.4} | {:+.4} | {:.3} | {:+.3} | {:.2} |",
                    rel,
                    tail,
                    rm.nll,
                    rm.nll - fp.nll,
                    paired_se(&rm, &fp),
                    rm.ece,
                    rm.ece - fp.ece,
                    rm.acc,
                    rm.acc - fp.acc,
                    bp
                );
            }

            // Angular alternative (one radius per row, direction quantized).
            if spec.bits == 4 && spec.block == 32 {
                let cols = head.layers()[0].1;
                let mut angular = theta.clone();
                let mut arec = Vec::new();
                for &(start, len) in &blocks {
                    let q = quantize_angular(&theta[start..start + len], cols.min(len), 4);
                    angular[start..start + len].copy_from_slice(&q.values);
                    arec.push(q);
                }
                let am = metrics(&head, &table, &angular);
                let arel: f64 = arec.iter().map(|r| r.rel_err).sum::<f64>() / arec.len() as f64;
                println!(
                    "| {vname} | int4/angular | {:.4} | {:.4} | {:.2} | {:.4} | {:+.4} ± {:.4} | {:.4} | {:+.4} | {:.3} | {:+.3} | {:.2} |",
                    arel,
                    arec.iter().map(|r| r.rho).sum::<f64>() / arec.len() as f64,
                    arec.iter().map(|r| r.max_over_rms).sum::<f64>() / arec.len() as f64,
                    am.nll,
                    am.nll - fp.nll,
                    paired_se(&am, &fp),
                    am.ece,
                    am.ece - fp.ece,
                    am.acc,
                    am.acc - fp.acc,
                    bp
                );
            }
        }
    }

    // G3b(f): a 4-bit grid can merge two members that differed by less than one
    // step. Train four seeded members, quantize them, and report both the count
    // of bit-identical artifacts and the mean pairwise total-variation distance
    // on the test rows. A cheap ensemble that is really one member shows up here.
    println!("\n## Quantization collapse (G3b(f)), 4 members, int4/block32");
    println!("| head | pair | TV(fp32) | TV(int4) | identical bytes |");
    println!("|---|---|---|---|---|");
    for (vname, normalize) in variants {
        let base = MlpHeadPotential::new_with_loss(&fit, &HIDDEN, pcnl::text_head::LossKind::Nll)?;
        let head = if normalize {
            base.with_normalization()
        } else {
            base
        };
        let n = head.flat_size();
        let blocks = weight_blocks(&head.layers());
        let thetas: Vec<Vec<f32>> = (0..4).map(|i| train(&head, n, SEED + i)).collect();
        let probs: Vec<Vec<Vec<f64>>> = thetas
            .iter()
            .map(|t| {
                head.proba_rows(t, table.x(Split::Test), table.y(Split::Test).len())
                    .expect("p")
            })
            .collect();
        let quantized: Vec<Vec<f32>> = thetas
            .iter()
            .map(|t| quantize_weights(t, &blocks, QuantSpec::new(4, 32)).0)
            .collect();
        let qprobs: Vec<Vec<Vec<f64>>> = quantized
            .iter()
            .map(|t| {
                head.proba_rows(t, table.x(Split::Test), table.y(Split::Test).len())
                    .expect("p")
            })
            .collect();
        let tv = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| {
            a.iter()
                .zip(b)
                .map(|(ra, rb)| 0.5 * ra.iter().zip(rb).map(|(x, y)| (x - y).abs()).sum::<f64>())
                .sum::<f64>()
                / a.len() as f64
        };
        let mut identical = 0usize;
        let mut pairs = 0usize;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let same = quantized[i]
                    .iter()
                    .zip(&quantized[j])
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                if same {
                    identical += 1;
                }
                println!(
                    "| {vname} | {i}-{j} | {:.5} | {:.5} | {} |",
                    tv(&probs[i], &probs[j]),
                    tv(&qprobs[i], &qprobs[j]),
                    if same { "yes" } else { "no" }
                );
                pairs += 1;
            }
        }
        println!("| {vname} | all | — | — | {identical}/{pairs} pairs bit-identical |");
    }

    println!("\n## G3b readings");
    let worst = digest.iter().map(|d| d.5).fold(0.0f64, f64::max);
    println!("worst |dNLL| over all arms: {worst:.4} nats");
    for (vname, label, _, _, _, _) in &digest {
        if *label == "int4/tensor" {
            println!("int4 per-tensor on {vname} is the outlier-sensitive control, not a format");
        }
    }
    println!("block scales pay for the maximum, not for the direction: see max/RMS above");
    Ok(())
}
