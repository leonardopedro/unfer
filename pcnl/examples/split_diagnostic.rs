//! Stage 7h of `pcnl/RESEARCH_PLAN.md`, declared 2026-12-12u: why the held-out block is
//! hard.
//!
//! The plan carried a claim that the `24` calibration rows of
//! `calibration_split(6, 2201, 0.0)` are much harder than the fixture's test rows — a claim
//! that came from reading a Brier score as an event rate. This example checks the block
//! with no trained model: it measures 1-nearest-neighbour accuracy and mean cosine
//! similarity to the nearest fit row for three row sets. The fit rows use leave-one-out.
//!
//! The 2026-12-12u run fails its declared gate in the informative direction: the three sets
//! look alike (`0.8333` calibration against `0.8583` test), so there is no block anomaly.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example split_diagnostic
//! ```

use std::fs::File;
use std::io::Write;

use pcnl::text_head::{EmbeddingTable, Split};

const FIXTURE: &str = "docs/fixtures/ultrabert_20ng4_embeddings.safetensors";
const PER_CLASS: usize = 6;
const SPLIT_SEED: u64 = 2201;

struct Reading {
    name: &'static str,
    rows: usize,
    accuracy: f64,
    mean_cos: f64,
}

/// Cosine similarity of two rows of `dim` values.
fn cosine(a: &[f32], ai: usize, b: &[f32], bi: usize, dim: usize) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for d in 0..dim {
        let x = f64::from(a[ai * dim + d]);
        let y = f64::from(b[bi * dim + d]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / den
}

/// 1-NN over `refs`, skipping `skip` when it is a reference row (leave-one-out).
fn nearest(
    query_x: &[f32],
    query_y: &[u32],
    ref_x: &[f32],
    ref_y: &[u32],
    dim: usize,
    skip_self: bool,
) -> (f64, f64) {
    let n_ref = ref_y.len();
    let n_q = query_y.len();
    let mut hits = 0usize;
    let mut cos_sum = 0.0f64;
    for (q, &qy) in query_y.iter().enumerate() {
        let mut best = f64::NEG_INFINITY;
        let mut best_i = 0usize;
        for r in 0..n_ref {
            if skip_self && r == q {
                continue;
            }
            let c = cosine(query_x, q, ref_x, r, dim);
            if c > best {
                best = c;
                best_i = r;
            }
        }
        if ref_y[best_i] == qy {
            hits += 1;
        }
        cos_sum += best;
    }
    (hits as f64 / n_q.max(1) as f64, cos_sum / n_q.max(1) as f64)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let table = EmbeddingTable::load(std::path::Path::new(FIXTURE))?;
    let dim = table.dim();
    let (fit, cal, flipped) = table.calibration_split(PER_CLASS, SPLIT_SEED, 0.0)?;
    let x_fit = fit.x(Split::Train);
    let y_fit = fit.y(Split::Train);
    let x_cal = cal.x(Split::Train);
    let y_cal = cal.y(Split::Train);
    let x_test = fit.x(Split::Test);
    let y_test = fit.y(Split::Test);

    let (fit_acc, fit_cos) = nearest(x_fit, y_fit, x_fit, y_fit, dim, true);
    let (cal_acc, cal_cos) = nearest(x_cal, y_cal, x_fit, y_fit, dim, false);
    let (test_acc, test_cos) = nearest(x_test, y_test, x_fit, y_fit, dim, false);

    let readings = [
        Reading {
            name: "fit",
            rows: y_fit.len(),
            accuracy: fit_acc,
            mean_cos: fit_cos,
        },
        Reading {
            name: "calibration",
            rows: y_cal.len(),
            accuracy: cal_acc,
            mean_cos: cal_cos,
        },
        Reading {
            name: "test",
            rows: y_test.len(),
            accuracy: test_acc,
            mean_cos: test_cos,
        },
    ];
    println!(
        "Stage 7h — fixture `{FIXTURE}`, split({PER_CLASS}, {SPLIT_SEED}), flipped {flipped}, dim {dim}"
    );
    for r in &readings {
        println!(
            "  {:>11}: rows {:>3}, 1-NN accuracy {:.4}, mean nearest cosine {:.4}",
            r.name, r.rows, r.accuracy, r.mean_cos
        );
    }

    // G9m (declared before the run): the calibration rows are harder only if a reader with
    // no fitted parameters does much worse on them. It does not, so the gate fails and the
    // anomaly is withdrawn.
    let g9m = test_acc >= 0.85 && cal_acc <= 0.50;
    println!(
        "  G9m (test >= 0.85, cal <= 0.50): {}",
        if g9m { "PASS" } else { "FAIL" }
    );

    std::fs::create_dir_all("logs/pcnl_hap_gates")?;
    let mut f = File::create("logs/pcnl_hap_gates/id_split_diagnostic.ndjson")?;
    for r in &readings {
        let row = serde_json::json!({
            "kind": "SPLIT_ROW",
            "set": r.name,
            "rows": r.rows,
            "knn1_accuracy": r.accuracy,
            "mean_nearest_cosine": r.mean_cos,
            "dim": dim,
        });
        writeln!(f, "{row}")?;
    }
    let verdict = serde_json::json!({
        "kind": "SPLIT_VERDICT",
        "g9m": g9m,
        "fit_accuracy": fit_acc,
        "cal_accuracy": cal_acc,
        "test_accuracy": test_acc,
        "fit_cos": fit_cos,
        "cal_cos": cal_cos,
        "test_cos": test_cos,
        "flipped": flipped,
    });
    writeln!(f, "{verdict}")?;
    println!("wrote logs/pcnl_hap_gates/id_split_diagnostic.ndjson");
    Ok(())
}
