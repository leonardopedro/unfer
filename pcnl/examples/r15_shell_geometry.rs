//! R15.3 — curved-shell boundary-layer scaling and subspace hit-and-run.
//!
//! Two campaigns, selected by the first argument.
//!
//! **`sweep` (default)** — the `S7` boundary-layer question on the 768-d
//! committed embeddings: for three student widths and six confinement strengths
//! `κ ∈ {20, 2·10², …, 2·10⁶}` it puts the R14 satisficing potential
//! `Φ_{τ,κ,α}` on the summed vector-regression loss and measures, from the same
//! knee-stopped warm start:
//!
//! * the isotropically preconditioned local pCNL acceptance
//!   (`run_chain_with_covariances`, R14's stalled kernel: `0/1800` on the thin
//!   shell),
//! * the exact hit-and-run acceptance and the number of potential evaluations it
//!   spent (forward-only after this entry — see below),
//! * the **excess loss** `E[max(0, L(θ) − τ)]` and the in-region fraction of the
//!   draws, so a thicker shell is visible as excess mass rather than only as an
//!   acceptance number,
//! * the lag-1 autocorrelation of the draw-loss series.
//!
//! It also times one `EnergyTarget::energy` call against one
//! `energy_and_grad` call on each shape, which is the measured cost of the
//! forward-only slice path (the ratio is printed, not assumed).
//!
//! **`compare`** — the ID / class-holdout OOD audit on the 20ng fixture, three
//! seed families, combined with `S10`.  Arms, all on the same fit pool and the
//! same declared prior:
//!
//! * `knee` — the R14 knee-stopped ensemble mean (`M = 3`);
//! * `knee-swa` — the same members averaged in weight space after their knee
//!   stop (a straight weight average, no new fitting);
//! * `importance-knee` (S10) — the self-normalised importance-weighted mixture
//!   `w_m ∝ exp(−Φ(θ_m))`, Kish ESS reported;
//! * `hitrun` — plain isotropic hit-and-run at `κ = 2·10⁶` (`run_hit_and_run`),
//!   the R14 kernel that trailed the knee on OOD;
//! * `sub-hitrun` — **subspace-preconditioned** hit-and-run
//!   (`run_subspace_hit_and_run`): the same exact slice moves, with each ray
//!   drawn in the informed tangent span of the member differences
//!   (`pca_basis` over `θ_m − θ_0`) or in its prior-whitened complement;
//! * `split-pcn` — **subspace-split pCN**: a Metropolis-within-Gibbs sweep of
//!   the informed `z` coordinates (`mh_pcn_z_full`) and the complement `w`
//!   (`mh_pcn_w_full`) in the chart `θ = θ_ref + √c ⊙ (Bz + w)`;
//! * `split-komega` — the same sweep with the `K_ω` prior-refresh mixture in
//!   `z` (`ω = 0.25` of the moves propose an independence draw from the prior);
//! * `split-shrink` — the same sweep with **complement prior shrinkage**
//!   (`σ_w = 0.5`), which isolates how much of the OOD drift is prior pull
//!   along the unconstrained directions.
//!
//! Every arm is scored on RMSE, 90 % coverage and Gaussian NLL against the
//! synthetic teacher's noisy targets, on the ID split and on all class-3 rows
//! (train and test alike), which no arm ever saw.  Deltas are computed from the
//! printed per-family rows; nothing here claims a sampler result for R15.2's
//! categorical task.
//!
//! **`softplus`** — the smooth-hinge companion to `sweep`.  The Huberized hinge
//! makes the shell a hard set (`ψ ≡ 0` inside, `κ∧` outside), so the sweep can
//! only measure *where* the confined regime begins, not how thick the layer is.
//! `Hinge::Softplus` (`ψ_δ = δ·log(1 + e^{u/δ})`, `u = L − τ`) puts a ramp of
//! width `δ` at the boundary instead, and this campaign measures the resulting
//! **thickness law**: for three widths, three `κ` and the `δ` ladder (set on the
//! measured u-scale, `2 / 8 / 20`, with `τ` pinned by a reference chain at
//! `α = 0.05` so the campaign tilt moves the equilibrium alone) it draws
//! from the same exact slice kernel and reports the spread of `u` over the
//! draws (`u_sd`, the robust `width80 = q90 − q10`), the inside / in-layer /
//! outer mass split, and a per-`(shape, κ)` log–log fit of `width80` against
//! `δ`.  Nothing is assumed about the exponent: if the layer is `δ`-driven the
//! slope is `1`; where it saturates, the slope is the measured plateau instead.
//!
//! **`flat`** — the same campaign with [`Hinge::FlatSoftplus`]
//! (`ψ′ = 0` for `u < 0`, `ψ′ = (1 − e^{−u/δ})²` outside): the softplus's ramp is
//! still active *inside* the set (`ψ′(0) = ½`), so `κ` enters the descent there
//! and the boundary acts as a funnel; the flat family has `ψ = ψ′ = 0` inside, so
//! the descent inside is the bare `α`-tilt, exactly the free chain's, and the
//! ramp only ever pushes back.  Row prefixes are `r15_3=flat_*`; the fixture,
//! `τ` rule, `δ` ladder, seeds and draws are the softplus campaign's, so the two
//! logs are comparable row for row.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r15_shell_geometry
//! cargo run --offline --release -p pcnl --example r15_shell_geometry -- compare
//! cargo run --offline --release -p pcnl --example r15_shell_geometry -- softplus
//! cargo run --offline --release -p pcnl --example r15_shell_geometry -- flat
//! ```

use std::cell::Cell;
use std::collections::BTreeMap;

use pcnl::distill::{kish_ess, seed_importance_weights};
use pcnl::ensemble::{KneeRule, WarmEntryConfig, warm_entry};
use pcnl::ensemble_diag::{gaussian_nll, normal_coverage, rmse as rmse_of};
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::subspace::{Basis, pca_basis};
use pcnl::target::{FullPotential, mh_pcn_w_full, mh_pcn_z_full, prior_phi};
use pcnl::text_head::{EmbeddingTable, Split};
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, SyntheticTeacher, VectorRegression, VectorSamplerConfig,
    VectorShapes, init_flat_prior, predict_batch, run_chain_with_covariances, run_hit_and_run,
    run_subspace_hit_and_run,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// One embedding-table row on the ladder: the embedding, its target vector,
/// the label, and whether it belongs to the training side.
type LadderRow = (Vec<f32>, Vec<f64>, u32, bool);

// ---------------------------------------------------------------------------
// Frozen protocol (declared before scoring).
// ---------------------------------------------------------------------------

const NOISE: f64 = 0.05;
const PRIOR_SIGMA: f64 = 0.05;
const LAMBDA: f64 = 1.0;
const MEMBERS: usize = 3;
const SEED_FAMILIES: [u64; 3] = [101, 202, 303];
/// The knee ensemble's own confinement (`r14_supervised_declared`'s value).
const KNEE_KAPPA: f64 = 20.0;
const ALPHA: f64 = 0.05;
const DELTA: f64 = 0.1;
/// The thin-shell strength R14's hit-and-run needed (`κ = 2·10⁶`).
const STRICT_KAPPA: f64 = 2_000_000.0;
/// The declared `κ` ladder; `20` and `2·10⁶` are its ends, so the sweep
/// contains the two kernels R14 compared.
const KAPPAS: [f64; 6] = [20.0, 200.0, 2_000.0, 20_000.0, 200_000.0, 2_000_000.0];
const TAU_FACTOR: f64 = 1.05;
/// Adam steps of the reference warm entry that defines `τ`; the knee rule
/// stops it first, so this is a ceiling, not a budget.
const WARM_STEPS: usize = 400;
/// Adam steps spent re-entering `{L ≤ τ}` at a *different* `κ` from the same
/// reference point, so `κ` is the only variable in the sweep.
const ENTER_STEPS: usize = 60;
const WARM_LR: f64 = 0.02;
const HITRUN_MOVES: usize = 60;
const HITRUN_BURN: usize = 20;
const HITRUN_THIN: usize = 1;
const HITRUN_DRAWS: usize = 40;
const HITRUN_WIDTH: f64 = 0.05;
const PCN_STEPS: usize = 60;
const PCN_RHO: f64 = 0.99;
/// Informed rank for the subspace arms (two member differences).
const SUBSPACE_RANK: usize = 2;
/// Alternating `z`/`w` pCN sweeps for the split arms.
const SPLIT_STEPS: usize = 200;
const BETA_Z: f64 = 0.1;
/// The complement's pCN scale is `1/√p` prior-sd: one pCN proposal moves all `p`
/// coordinates at once, so its energy cost is `O(β²·p)` and a dimension-free
/// `β` is unusable at 57 378 dimensions (the first measurement, `β = 0.2`,
/// accepted `0/240` complement moves).  Declared as a rule, not tuned.
const BETA_W_REF: f64 = 1.0;
const OMEGA: f64 = 0.25;
const COMPLEMENT_SHRINK: f64 = 0.5;
const IMPORTANCE_TEMPERATURE: f64 = 0.05;
const HELD_OUT_CLASS: u32 = 3;

/// The `softplus` campaign's confinement ladder: R14's knee value (`20`), and
/// the two strengths where the Huberized sweep's shell becomes tight.
const SOFT_KAPPAS: [f64; 3] = [20.0, 200.0, 2_000.0];
/// The declared `δ` ladder, in the units of `u = L − τ`.  It is set on the
/// *measured* u-scale, not on R14's smoothing scale: at `κ = 20` the bulk is a
/// few units wide (`width80` `1.9 – 14.9` across the three shapes at
/// `α = 0.005`).  The first ladder (`0.01 / 0.1 / 0.4`) was three to two
/// hundred times narrower than that, so the band `(0, δ]` held at most five of
/// `200` draws and its largest cell was `0.0250`; `2 / 8 / 20` brackets the
/// measured width instead.
const SOFT_DELTAS: [f64; 3] = [2.0, 8.0, 20.0];
/// Draws per `softplus` chain.  The layer statistics are tail fractions, so this
/// is larger than the sweep's `40` (which only needs the excess and `acf1`).
const SOFT_DRAWS: usize = 200;
/// The `softplus` campaign's own tilt, a tenth of the shared `ALPHA` (`0.05`).
/// The tilt is what holds the sampler's equilibrium away from `τ`, so it is the
/// knob a layer needs.  Measuring it only works if `τ` does not move with it:
/// while `τ` was placed from a reference chain run at *this* tilt, a smaller
/// `α` was also a wider ruler (`ref_sd 5.179 → 8.582` at w4, `16.610 → 47.390`
/// at w16) and `u_mean` stayed one bulk width inside.  `τ` is now pinned by a
/// reference chain at `SOFT_TAU_ALPHA`, so this constant moves the equilibrium
/// alone.
const SOFT_ALPHA: f64 = 0.005;
/// The tilt the reference chain is run at, and therefore the tilt at which
/// `τ` is defined.  Pinned at the shared `ALPHA` rather than at `SOFT_ALPHA`: a
/// `τ` is a property of the target family, and deriving it at the same tilt as
/// the measurement is what made the first α sweep uninterpretable (lowering the
/// tilt lowered `u_mean` only by the width it added to the ruler).  With this
/// pinned, the two tilts are separable: the campaign tilt decides where the
/// equilibrium sits relative to a fixed boundary.
const SOFT_TAU_ALPHA: f64 = ALPHA;
/// Seed families for the measurement chains.  One chain per cell cannot carry
/// an uncertainty interval (its `200` draws are autocorrelated), so each cell
/// is run under the same three families the rest of R15 uses and the row
/// reports `mean`, `se` and `max` across them.  `τ` itself is still placed by
/// the one declared reference chain (seed `101`) — it is a property of the
/// target, not of a draw.
const SOFT_SEEDS: [u64; 3] = SEED_FAMILIES;
/// The reference chain that places `τ`: R14's knee strength at the bluntest
/// declared ramp, entered unconstrained.  `τ` is then `L(entry) + sd_factor ×
/// sd(reference chain)`, i.e. a measured fraction of a bulk width above the
/// point the chain actually enters the set at.
///
/// The factor was `1.0` for §R15.3c/§R15.3d.  At `1.0` the boundary sat one
/// measured bulk width above the *entry*, but the free chain's own bulk mean is
/// `1.4` (w16) to `5.2` (w8) sd above `τ`, so the boundary was below the
/// unconfined equilibrium and the confined chain had to travel down to reach it.
/// `0.5` halves the distance from the entry — `start_u = −0.5·sd` instead of
/// `−1.0·sd` — which raises every `u` by half a bulk width and brings the band
/// closer to where the chain actually settles.  §R15.3e then found that this
/// one number cannot serve every cell: the movement of `1.0 → 0.5` (a lower `τ`
/// raises `u_mean`) is the right direction, but how *far* the boundary may be
/// lowered depends on `κ`.
///
/// The dependence is not free: near the foot of the flat ramp the hinge's pull
/// is `κψ′(u/δ)` with `ψ′ ≈ (u/δ)²`, so a fixed pull `κψ′` is reached at a
/// displacement `u ∝ κ^{-1/2}`.  A displacement, not a force, is what `τ`
/// places, so the factor is `sd_factor0·√(κ_ref/κ)`: the reference cell
/// (`κ = 20`) keeps the §R15.3d value and the stiffer cells get a boundary
/// nearer the entry.  The soft hinge's `ψ′` is `1` at the foot, so for it the
/// same rule moves `τ` further than its own pull would ask — the arms are
/// therefore re-recorded with the rule and *not* separately tuned.
const SOFT_TAU_KAPPA: f64 = 20.0;
const SOFT_TAU_DELTA: f64 = 0.4;
/// `sd_factor(κ_ref, δ_ref)`, the measured §R15.3d placement.
const SOFT_TAU_SD_FACTOR0: f64 = 0.5;
/// The ramp width the placement is expressed against: the widest declared `δ`,
/// where §R15.3d's measured factor is reproduced unchanged.
const SOFT_TAU_DELTA_SCALE: f64 = 20.0;

/// `sd_factor(κ, δ) = sd_factor0·√(κ_ref/κ)·(δ/δ_scale)`.
///
/// The `δ` factor is the same argument one step further.  With `ψ′(u) ≈ (u/δ)²`
/// at the foot of the plateau, a fixed pull `κψ′` is reached at `u/δ = √(p/κ)`,
/// i.e. at a fixed *fraction of the ramp width* that shrinks as `κ^{-1/2}`.  The
/// `κ`-only rule (`0.5·√(κ_ref/κ)`) pinned that fraction to the widest ramp, so
/// the narrow cells sat `δ/20` too far below the entry and never reached their
/// own foot; this form holds `u/δ` instead, reproducing the recorded
/// `κ = 20, δ = 20` placement exactly.
fn soft_tau_sd_factor(kappa: f64, delta: f64) -> f64 {
    SOFT_TAU_SD_FACTOR0 * (SOFT_TAU_KAPPA / kappa).sqrt() * (delta / SOFT_TAU_DELTA_SCALE)
}

/// `(name, width, ff, layers)`; `tokens` is always 4.  The full R14 student is
/// the third row, so the sweep's top shape is the one R14 measured.
const SHAPES: [(&str, usize, usize, usize); 3] =
    [("w4", 4, 8, 1), ("w8", 8, 16, 2), ("w16", 16, 32, 4)];

fn flat(t: &candle_core::Tensor) -> Vec<f32> {
    t.to_vec1::<f32>().expect("flat weights")
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Lag-1 autocorrelation of a scalar series (0 when it is flat or too short).
fn acf1(xs: &[f64]) -> f64 {
    if xs.len() < 3 {
        return f64::NAN;
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var: f64 = xs.iter().map(|x| (x - mean).powi(2)).sum();
    if var <= 0.0 {
        return 0.0;
    }
    let cov: f64 = xs
        .windows(2)
        .map(|w| (w[0] - mean) * (w[1] - mean))
        .sum::<f64>()
        / (xs.len() - 1) as f64;
    (cov / (var / xs.len() as f64)).clamp(-1.0, 1.0)
}

// ---------------------------------------------------------------------------
// Fixture ladder and scoring.
// ---------------------------------------------------------------------------

struct EvalSplit {
    x: Vec<f32>,
    y: Vec<f64>,
    rows: usize,
}

impl EvalSplit {
    fn new(dim: usize, rows: &[(Vec<f32>, Vec<f64>)]) -> Self {
        let mut x = Vec::with_capacity(rows.len() * dim);
        let mut y = Vec::with_capacity(rows.len() * 2);
        for (e, t) in rows {
            x.extend_from_slice(e);
            y.extend_from_slice(t);
        }
        Self {
            x,
            y,
            rows: rows.len(),
        }
    }
}

fn member_prediction(shapes: &VectorShapes, w: &[f32], split: &EvalSplit) -> Vec<f64> {
    predict_batch(w, shapes, &split.x, split.rows)
        .expect("member prediction")
        .into_iter()
        .map(f64::from)
        .collect()
}

/// Ensemble mean and mixture variance by the law of total variance.
fn ensemble_stats(
    members: &[Vec<f32>],
    shapes: &VectorShapes,
    split: &EvalSplit,
    weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let preds: Vec<Vec<f64>> = members
        .iter()
        .map(|w| member_prediction(shapes, w, split))
        .collect();
    weighted_stats(&preds, weights)
}

fn weighted_stats(preds: &[Vec<f64>], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let q = preds[0].len();
    let mut mean = vec![0.0; q];
    let mut second = vec![0.0; q];
    for (p, w) in preds.iter().zip(weights) {
        for c in 0..q {
            mean[c] += w * p[c];
            second[c] += w * p[c] * p[c];
        }
    }
    let var = (0..q)
        .map(|c| (second[c] - mean[c] * mean[c]).max(1e-12))
        .collect();
    (mean, var)
}

/// `(rmse, cov90, nll)` for one prediction with the ensemble's predictive
/// variance as the arm's own (the samplers carry no variance of their own —
/// the same convention R15.1's point-fit arms used).
fn score_preds(mean: &[f64], split: &EvalSplit, var: &[f64]) -> (f64, f64, f64) {
    let sigma: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
    let nll = gaussian_nll(&split.y, mean, var).unwrap_or(f64::NAN);
    let cov = normal_coverage(mean, &sigma, &split.y, 0.9).unwrap_or(f64::NAN);
    (rmse_of(mean, &split.y).unwrap_or(f64::NAN), cov, nll)
}

/// What an arm predicts with: a single parameter vector, or a mixture over the
/// knee members (a mixture's prediction is the mixture of predictions, not the
/// prediction of the averaged weights).
enum Arm {
    Weights(Vec<f32>),
    Mixture(Vec<f64>),
}

// ---------------------------------------------------------------------------
// The loss an arm's `{L ≤ τ}` shell is defined on: the summed NLL over the fit
// pool.  `VectorRegression` already reports `λ n · mean_loss`, so it *is* `L`.
// ---------------------------------------------------------------------------

fn regression(shapes: VectorShapes, fit: &EvalSplit) -> candle_core::Result<VectorRegression> {
    VectorRegression::new(
        shapes,
        fit.x.clone(),
        fit.y.iter().map(|v| *v as f32).collect(),
        NOISE,
        LAMBDA,
    )
}

fn sat_config(tau: f64, kappa: f64) -> SatisficingConfig {
    SatisficingConfig {
        tau,
        kappa,
        alpha: ALPHA,
        delta: DELTA,
        hinge: Hinge::Huberized,
    }
}

fn hitrun_config() -> HitRunConfig {
    HitRunConfig {
        moves: HITRUN_MOVES,
        burn: HITRUN_BURN,
        thin: HITRUN_THIN,
        draws: HITRUN_DRAWS,
        width: HITRUN_WIDTH,
        max_expand: 32,
        max_shrink: 64,
    }
}

fn soft_hitrun_config() -> HitRunConfig {
    HitRunConfig {
        draws: SOFT_DRAWS,
        ..hitrun_config()
    }
}

fn pcnl_config(dim: usize) -> VectorSamplerConfig {
    VectorSamplerConfig {
        steps: PCN_STEPS,
        burn: 0,
        thin: 1,
        rho: PCN_RHO,
        refresh: 0.0,
        prior_sigma: PRIOR_SIGMA,
        draws: 1.min(dim),
    }
}

// ---------------------------------------------------------------------------
// `sweep`: boundary-layer thickness against κ and dimension.
// ---------------------------------------------------------------------------

fn run_sweep() {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let synthetic = SyntheticTeacher::new(input, q, 20261127);

    let mut ladder: Vec<(Vec<f32>, Vec<f64>)> = Vec::new();
    for (split, name) in [(Split::Train, "train"), (Split::Test, "test")] {
        let x = table.x(split);
        let n = x.len() / input;
        for i in 0..n {
            let embedding = x[i * input..(i + 1) * input].to_vec();
            let targets: Vec<f64> = synthetic
                .targets(
                    &embedding,
                    NOISE,
                    9000 + i as u64 + 10_000 * u64::from(name == "test"),
                )
                .into_iter()
                .map(f64::from)
                .collect();
            if name == "train" {
                ladder.push((embedding, targets));
            }
        }
    }
    let fit = EvalSplit::new(input, &ladder);

    println!(
        "r15_3=protocol fixture=ultrabert_20ng4 fit_rows={} shapes={} kappas={:?} tau_factor={TAU_FACTOR} members={MEMBERS} warm_steps={WARM_STEPS} hitrun_moves={HITRUN_MOVES} hitrun_width={HITRUN_WIDTH} pcn_steps={PCN_STEPS} pcn_rho={PCN_RHO} prior_sigma={PRIOR_SIGMA} thread_seed=101",
        fit.rows,
        SHAPES
            .iter()
            .map(|(n, w, f, l)| format!("{n}(w{w},ff{f},l{l})"))
            .collect::<Vec<_>>()
            .join(","),
        KAPPAS
    );

    for (name, width, ff, layers) in SHAPES {
        let shapes = VectorShapes::with_width(input, q, width, ff, layers, 4).expect("shapes");
        let dim = shapes.flat_size();
        let reg = regression(shapes, &fit).expect("regression target");
        let prior_c: Vec<f64> = shapes
            .prior_scales()
            .iter()
            .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
            .collect();
        let start = flat(&init_flat_prior(&shapes, PRIOR_SIGMA, 101));
        // τ from a declared reference point: `1.05 × L` at the knee stop of the
        // weak-confinement (`κ = 20`) warm entry, so the ceiling lives in `L`'s
        // own scale and every κ is measured against the same shell.
        let knee_sat = Satisficing::new(
            &reg,
            sat_config(1.0, KNEE_KAPPA),
            "vector-regression",
            "sum",
        )
        .expect("config");
        let warm0 = warm_entry(
            &knee_sat,
            &start,
            WarmEntryConfig {
                max_steps: WARM_STEPS,
                lr: WARM_LR,
                tau: 1.0,
                knee: KneeRule::default(),
            },
        )
        .expect("reference warm entry");
        let reference_loss = reg.energy(&warm0.theta).unwrap_or(f64::NAN);
        let tau = TAU_FACTOR * reference_loss;
        println!(
            "r15_3=reference shape={name} dim={dim} tau={tau:.6} reference_loss={reference_loss:.6} warm_steps={} warm_stop={}",
            warm0.steps,
            warm0.stop.label()
        );

        // Cost of the forward-only value against the gradient path, measured.
        let energy_ms = {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                let _ = EnergyTarget::energy(&reg, &warm0.theta);
            }
            t0.elapsed().as_secs_f64() * 1e3 / 20.0
        };
        let grad_ms = {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                let _ = EnergyTarget::energy_and_grad(&reg, &warm0.theta);
            }
            t0.elapsed().as_secs_f64() * 1e3 / 20.0
        };
        println!(
            "r15_3=cost shape={name} dim={dim} energy_ms={energy_ms:.4} energy_and_grad_ms={grad_ms:.4} speedup={:.3}",
            grad_ms / energy_ms.max(1e-9)
        );

        for kappa in KAPPAS {
            let sat = Satisficing::new(&reg, sat_config(tau, kappa), "vector-regression", "sum")
                .expect("satisficing config");
            // Every κ starts from the *same* reference point and spends the same
            // short entry budget on its own potential, so the confinement is the
            // only variable in the sweep.
            let warm = warm_entry(
                &sat,
                &warm0.theta,
                WarmEntryConfig {
                    max_steps: ENTER_STEPS,
                    lr: WARM_LR,
                    tau,
                    knee: KneeRule::default(),
                },
            )
            .expect("entry");
            let start_loss = sat.loss(&warm.theta).unwrap_or(f64::NAN);

            // R14's kernel: isotropically preconditioned local pCNL.
            let pcnl = run_chain_with_covariances(
                &sat,
                &prior_c,
                &prior_c,
                pcnl_config(dim),
                warm.theta.clone(),
                101,
            )
            .expect("pcnl chain");

            let hit = run_hit_and_run(&sat, &prior_c, hitrun_config(), warm.theta.clone(), 101)
                .expect("hit-and-run chain");
            let losses: Vec<f64> = hit
                .draws
                .iter()
                .map(|d| sat.loss(d).unwrap_or(f64::NAN))
                .collect();
            let n = losses.len().max(1) as f64;
            let excess = losses.iter().map(|l| (l - tau).max(0.0)).sum::<f64>() / n;
            let in_region = losses.iter().filter(|l| **l <= tau).count() as f64 / n;
            let mean_loss = losses.iter().sum::<f64>() / n;
            println!(
                "r15_3=sweep shape={name} dim={dim} kappa={kappa} tau={tau:.6} enter_steps={} start_loss={start_loss:.6} start_in_region={} pcn_accept={:.4} hitrun_accept={:.4} hitrun_evals={} excess={excess:.6} in_region={in_region:.4} mean_loss={mean_loss:.6} acf1={:.4} step={:.6}",
                warm.steps,
                usize::from(start_loss <= tau),
                pcnl.accepted as f64 / pcnl.proposals.max(1) as f64,
                hit.mean_accept,
                hit.grad_evals,
                acf1(&losses),
                hit.step_size
            );
        }
    }
    println!("runtime_ok");
}

// ---------------------------------------------------------------------------
// `compare`: ID / class-holdout OOD audit of the samplers.
// ---------------------------------------------------------------------------

/// The subspace-split target in the chart `θ = θ_ref + √c ⊙ (B z + σ_w w)`,
/// with `z, w` under their own `N(0, I)` priors, so the lifted prior is exactly
/// the model's diagonal prior on the tangent block and `σ_w` shrinks the
/// complement (the S7 complement-prior-shrinkage audit).
struct ShellSplit<'a> {
    reg: &'a VectorRegression,
    theta_ref: Vec<f32>,
    basis: &'a Basis,
    sqrt_c: Vec<f64>,
    sigma_w: f64,
    evals: Cell<u64>,
}

impl ShellSplit<'_> {
    fn lift(&self, z: &[f32], w: &[f32]) -> Vec<f32> {
        let p = self.sqrt_c.len();
        let mut out = vec![0.0f32; p];
        self.basis.apply(z, &mut out);
        for (o, wi) in out.iter_mut().zip(w) {
            *o += (self.sigma_w as f32) * wi;
        }
        for ((o, a), s) in out.iter_mut().zip(&self.theta_ref).zip(&self.sqrt_c) {
            *o = a + (*s as f32) * *o;
        }
        out
    }
}

impl FullPotential for ShellSplit<'_> {
    fn dim(&self) -> usize {
        self.basis.dim()
    }

    fn p(&self) -> usize {
        self.basis.p()
    }

    fn phi(&self, z: &[f32], w: &[f32]) -> f64 {
        self.evals.set(self.evals.get() + 1);
        let theta = self.lift(z, w);
        match self.reg.energy(&theta) {
            Some(u) if u.is_finite() => u + prior_phi(z) + prior_phi(w),
            _ => f64::INFINITY,
        }
    }

    fn complement(&self, v: &[f32], out: &mut [f32]) {
        let mut coords = vec![0.0f32; self.basis.dim()];
        self.basis.project(v, &mut coords);
        let mut along = vec![0.0f32; self.basis.p()];
        self.basis.apply(&coords, &mut along);
        for (o, (vi, ai)) in out.iter_mut().zip(v.iter().zip(&along)) {
            *o = vi - ai;
        }
    }
}

/// One alternating `z`/`w` pCN sweep with the `K_ω` refresh mixture.
struct SplitRun {
    theta: Vec<f32>,
    z_accept: f64,
    w_accept: f64,
    refresh_accept: f64,
    evals: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_split(
    split: &ShellSplit<'_>,
    z0: Vec<f32>,
    w0: Vec<f32>,
    seed: u64,
    beta_w: f64,
    omega: f64,
    steps: usize,
) -> SplitRun {
    let r = split.dim();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut z = z0;
    let mut w = w0;
    let mut phi = split.phi(&z, &w);
    let betas = vec![BETA_Z; r];
    let refreshers = vec![1.0f64; r];
    let mut z_acc = 0usize;
    let mut w_acc = 0usize;
    let mut refresh_acc = 0usize;
    let mut refreshes = 0usize;
    for _ in 0..steps {
        let (step, rubric) = if omega > 0.0 && rand::Rng::random::<f64>(&mut rng) < omega {
            refreshes += 1;
            (
                mh_pcn_z_full(split, &mut z, &w, phi, &refreshers, &mut rng),
                "refresh",
            )
        } else {
            (mh_pcn_z_full(split, &mut z, &w, phi, &betas, &mut rng), "z")
        };
        phi = step.phi;
        match rubric {
            "refresh" => refresh_acc += usize::from(step.accepted),
            _ => z_acc += usize::from(step.accepted),
        }
        let wstep = mh_pcn_w_full(split, &z, &mut w, phi, beta_w, &mut rng);
        phi = wstep.phi;
        w_acc += usize::from(wstep.accepted);
    }
    let _ = phi;
    SplitRun {
        theta: split.lift(&z, &w),
        z_accept: z_acc as f64 / steps as f64,
        w_accept: w_acc as f64 / steps as f64,
        refresh_accept: if refreshes == 0 {
            f64::NAN
        } else {
            refresh_acc as f64 / refreshes as f64
        },
        evals: split.evals.get(),
    }
}

fn run_compare() {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let shapes = VectorShapes::new(input, q).expect("full shapes");
    let dim = shapes.flat_size();
    let synthetic = SyntheticTeacher::new(input, q, 20261127);

    // Every fixture row with its label and targets, built once so the same
    // physical row carries the same targets in either campaign.
    let mut ladder: Vec<LadderRow> = Vec::new();
    for (split, name) in [(Split::Train, "train"), (Split::Test, "test")] {
        let x = table.x(split);
        let labels = table.y(split);
        let n = x.len() / input;
        for i in 0..n {
            let embedding = x[i * input..(i + 1) * input].to_vec();
            let targets: Vec<f64> = synthetic
                .targets(
                    &embedding,
                    NOISE,
                    9000 + i as u64 + 10_000 * u64::from(name == "test"),
                )
                .into_iter()
                .map(f64::from)
                .collect();
            ladder.push((embedding, targets, labels[i], name == "train"));
        }
    }
    let pick = |keep: &dyn Fn(&LadderRow) -> bool| -> EvalSplit {
        let rows: Vec<(Vec<f32>, Vec<f64>)> = ladder
            .iter()
            .filter(|row| keep(row))
            .map(|row| (row.0.clone(), row.1.clone()))
            .collect();
        EvalSplit::new(input, &rows)
    };

    // Declared class-holdout: class 3 never enters the fit pool.
    let fit = pick(&|row| row.3 && row.2 != HELD_OUT_CLASS);
    let id = pick(&|row| !row.3 && row.2 != HELD_OUT_CLASS);
    let ood = pick(&|row| row.2 == HELD_OUT_CLASS);

    let reg = regression(shapes, &fit).expect("regression target");
    let prior_c: Vec<f64> = shapes
        .prior_scales()
        .iter()
        .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
        .collect();
    let sqrt_c: Vec<f64> = prior_c.iter().map(|c| c.sqrt()).collect();

    println!(
        "r15_3_cmp=protocol fixture=ultrabert_20ng4 held_out_class={HELD_OUT_CLASS} fit_rows={} id_rows={} ood_rows={} params={dim} members={MEMBERS} seeds={} tau_factor={TAU_FACTOR} knee_kappa={KNEE_KAPPA} strict_kappa={STRICT_KAPPA} hitrun_moves={HITRUN_MOVES} hitrun_width={HITRUN_WIDTH} subspace_rank={SUBSPACE_RANK} split_steps={SPLIT_STEPS} beta_z={BETA_Z} beta_w_rule=one_over_sqrt_p omega={OMEGA} complement_shrink={COMPLEMENT_SHRINK} importance_temperature_rule=percent_of_mean_member_loss",
        fit.rows,
        id.rows,
        ood.rows,
        SEED_FAMILIES.len()
    );

    // arm -> split -> metric
    let mut table_out: BTreeMap<(&'static str, &'static str, &'static str), Vec<f64>> =
        BTreeMap::new();

    for &family in &SEED_FAMILIES {
        // The R14 knee ensemble first (its members' own losses are what the
        // shell is defined against), then `τ = 1.05 × mean_m L_m`.  Defining τ
        // from one member would make it look tighter or looser than the
        // ensemble it is compared with; the ensemble's own mean loss is the
        // level the samplers have to match.
        let mut members: Vec<Vec<f32>> = Vec::new();
        let mut member_losses: Vec<f64> = Vec::new();
        let mut member_stops: Vec<&'static str> = Vec::new();
        for k in 0..MEMBERS as u64 {
            let seed = family + 11 * k;
            let start = flat(&init_flat_prior(&shapes, PRIOR_SIGMA, seed));
            let sat = Satisficing::new(
                &reg,
                sat_config(1.0, KNEE_KAPPA),
                "vector-regression",
                "sum",
            )
            .expect("config");
            let warm = warm_entry(
                &sat,
                &start,
                WarmEntryConfig {
                    max_steps: WARM_STEPS,
                    lr: WARM_LR,
                    tau: 1.0,
                    knee: KneeRule::default(),
                },
            )
            .expect("warm entry");
            member_losses.push(reg.energy(&warm.theta).unwrap_or(f64::NAN));
            member_stops.push(warm.stop.label());
            members.push(warm.theta);
        }
        let mean_member_loss = member_losses.iter().sum::<f64>() / MEMBERS as f64;
        let tau = TAU_FACTOR * mean_member_loss;
        // Every sampler starts from the ensemble's best member, so a chain that
        // lands outside `{L ≤ τ}` is the kernel's doing, not a bad start.
        let best = (0..MEMBERS)
            .min_by(|&a, &b| member_losses[a].total_cmp(&member_losses[b]))
            .unwrap_or(0);
        let uniform = vec![1.0 / MEMBERS as f64; MEMBERS];
        // S10's temperature is declared *relative to the member-loss level*:
        // these losses are summed NLLs of order 500, and a fixed `0.05` (the
        // value R15.1/R15.2 use on normalised losses of order 1) makes
        // `exp(-Δ/T)` underflow — the measured weights are then exactly
        // one-hot and the comparator degenerates to "pick the best member".
        // `5 %` of the mean loss is the same statement at any scale.
        let importance_temperature = IMPORTANCE_TEMPERATURE * mean_member_loss;
        let iw = seed_importance_weights(&member_losses, importance_temperature)
            .expect("importance weights");
        let ess = kish_ess(&iw).expect("kish ess");

        let (id_mean, id_var) = ensemble_stats(&members, &shapes, &id, &uniform);
        let (ood_mean, ood_var) = ensemble_stats(&members, &shapes, &ood, &uniform);
        let id_var_t: Vec<f64> = id_var.iter().map(|v| v + NOISE * NOISE).collect();
        let ood_var_t: Vec<f64> = ood_var.iter().map(|v| v + NOISE * NOISE).collect();

        let mut arms: Vec<(&'static str, Arm)> = Vec::new();
        arms.push(("knee", Arm::Weights(members[best].clone())));

        // `knee-swa`: the members averaged in weight space after their knee stop.
        let mut swa = vec![0.0f32; dim];
        for m in &members {
            for (a, b) in swa.iter_mut().zip(m) {
                *a += *b / MEMBERS as f32;
            }
        }
        arms.push(("knee-swa", Arm::Weights(swa)));

        // The ensemble mean (uniform and S10-weighted) as arms, so the mixture
        // comparators appear in the same table as the samplers.
        arms.push(("knee-mean", Arm::Mixture(uniform.clone())));
        arms.push(("importance-knee", Arm::Mixture(iw.clone())));

        // Plain hit-and-run from the first member (R14's OOD arm).
        let strict = Satisficing::new(
            &reg,
            sat_config(tau, STRICT_KAPPA),
            "vector-regression",
            "sum",
        )
        .expect("strict config");
        let last_in_region =
            |sat: &Satisficing<&VectorRegression>, draws: &[Vec<f32>], fallback: Vec<f32>| {
                draws
                    .iter()
                    .rev()
                    .find(|d| sat.loss(d).is_some_and(|l| l <= tau))
                    .cloned()
                    .unwrap_or(fallback)
            };
        let plain = run_hit_and_run(
            &strict,
            &prior_c,
            hitrun_config(),
            members[best].clone(),
            family + 700,
        )
        .expect("plain hit-and-run");
        let plain_in = plain
            .draws
            .iter()
            .filter(|d| strict.loss(d).is_some_and(|l| l <= tau))
            .count();
        arms.push((
            "hitrun",
            Arm::Weights(last_in_region(&strict, &plain.draws, plain.theta.clone())),
        ));

        // Informed basis from the member differences, then the two subspace
        // kernels from the same anchor.
        let diffs: Vec<Vec<f32>> = members[1..]
            .iter()
            .map(|m| {
                m.iter()
                    .zip(&members[best])
                    .map(|(a, b)| a - b)
                    .collect::<Vec<f32>>()
            })
            .collect();
        let basis = pca_basis(&diffs, SUBSPACE_RANK, family).expect("informed basis");
        println!(
            "r15_3_cmp=basis family={family} rank={} p={} gram_error={:.3e} anchor_norm={:.6}",
            basis.dim(),
            basis.p(),
            basis.gram_error(),
            members[best]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
        );

        let sub = run_subspace_hit_and_run(
            &strict,
            &prior_c,
            &basis,
            0.5,
            hitrun_config(),
            members[best].clone(),
            family + 800,
        )
        .expect("subspace hit-and-run");
        let sub_in = sub
            .draws
            .iter()
            .filter(|d| strict.loss(d).is_some_and(|l| l <= tau))
            .count();
        arms.push((
            "sub-hitrun",
            Arm::Weights(last_in_region(&strict, &sub.draws, sub.theta.clone())),
        ));

        // Subspace-split pCN: the anchor is the first member, `z = 0`, `w = 0`.
        let anchor = members[best].clone();
        let z0 = vec![0.0f32; basis.dim()];
        let w0 = vec![0.0f32; basis.p()];
        for (arm, omega, sigma_w) in [
            ("split-pcn", 0.0, 1.0),
            ("split-komega", OMEGA, 1.0),
            ("split-shrink", 0.0, COMPLEMENT_SHRINK),
        ] {
            let split = ShellSplit {
                reg: &reg,
                theta_ref: anchor.clone(),
                basis: &basis,
                sqrt_c: sqrt_c.clone(),
                sigma_w,
                evals: Cell::new(0),
            };
            let beta_w = BETA_W_REF / (basis.p() as f64).sqrt();
            let run = run_split(
                &split,
                z0.clone(),
                w0.clone(),
                family + 900,
                beta_w,
                omega,
                SPLIT_STEPS,
            );
            println!(
                "r15_3_cmp=split family={family} arm={arm} beta_w={beta_w:.6} omega={omega} sigma_w={sigma_w} z_accept={:.4} w_accept={:.4} refresh_accept={:.4} evals={} loss={:.6}",
                run.z_accept,
                run.w_accept,
                run.refresh_accept,
                run.evals,
                reg.energy(&run.theta).unwrap_or(f64::NAN)
            );
            arms.push((arm, Arm::Weights(run.theta)));
        }

        println!(
            "r15_3_cmp=teacher family={family} tau={tau:.6} mean_member_loss={mean_member_loss:.6} best_member={best} member_stops={:?} importance_temperature={importance_temperature:.6} kish_ess={ess:.4} weights={:?} member_losses={:?} anchor_loss={:.6} anchor_in_region={} plain_in_region={plain_in}/{} sub_in_region={sub_in}/{}",
            member_stops,
            iw.iter()
                .map(|w| (w * 1e4).round() / 1e4)
                .collect::<Vec<_>>(),
            member_losses
                .iter()
                .map(|l| (l * 1e6).round() / 1e6)
                .collect::<Vec<_>>(),
            member_losses[best],
            usize::from(member_losses[best] <= tau),
            plain.draws.len(),
            sub.draws.len()
        );

        // Score every arm on both splits with the ensemble's predictive
        // variance (the arms' own variance convention).
        let arm_pred = |arm: &Arm, split: &EvalSplit| -> Vec<f64> {
            match arm {
                Arm::Weights(theta) => member_prediction(&shapes, theta, split),
                Arm::Mixture(w) => {
                    let preds: Vec<Vec<f64>> = members
                        .iter()
                        .map(|m| member_prediction(&shapes, m, split))
                        .collect();
                    weighted_stats(&preds, w).0
                }
            }
        };
        for (name, arm) in &arms {
            for (split, eval, var) in [("id", &id, &id_var_t), ("ood", &ood, &ood_var_t)] {
                let mean = arm_pred(arm, eval);
                let (rmse, cov, nll) = score_preds(&mean, eval, var);
                println!(
                    "r15_3_cmp=arm family={family} split={split} arm={name} rmse={rmse:.6} cov90={cov:.4} nll={nll:.6}"
                );
                for (metric, value) in [("rmse", rmse), ("cov90", cov), ("nll", nll)] {
                    table_out
                        .entry((name, split, metric))
                        .or_default()
                        .push(value);
                }
            }
        }
        let _ = (&id_mean, &ood_mean);
    }

    for ((arm, split, metric), values) in &table_out {
        let (mean, se) = mean_se(values);
        println!(
            "r15_3_cmp=aggregate split={split} arm={arm} metric={metric} mean={mean:.6} se_across_seeds={se:.6}"
        );
    }
    println!("runtime_ok");
}

// ---------------------------------------------------------------------------
// `softplus` / `flat`: the boundary layer's thickness against δ, κ and dimension.
// ---------------------------------------------------------------------------

/// Linear-interpolation quantile of an already-sorted series.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() || sorted.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Least-squares `ln(width) = a + b·ln(δ)` over the declared `δ` ladder.
/// Returns `(b, r²)`, or `NaN` when a point is not positive.
fn loglog_slope(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    // `*y <= 0.0` alone would call a NaN point positive (`NaN <= 0.0` is
    // false), so the NaN half stays explicit.
    if xs.len() < 2 || xs.len() != ys.len() || ys.iter().any(|y| *y <= 0.0 || y.is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    let lx: Vec<f64> = xs.iter().map(|x| x.ln()).collect();
    let ly: Vec<f64> = ys.iter().map(|y| y.ln()).collect();
    let n = lx.len() as f64;
    let mx = lx.iter().sum::<f64>() / n;
    let my = ly.iter().sum::<f64>() / n;
    let sxx: f64 = lx.iter().map(|x| (x - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let sxy: f64 = lx.iter().zip(&ly).map(|(x, y)| (x - mx) * (y - my)).sum();
    let b = sxy / sxx;
    let sst: f64 = ly.iter().map(|y| (y - my).powi(2)).sum();
    let sse: f64 = lx
        .iter()
        .zip(&ly)
        .map(|(x, y)| (y - (my + b * (x - mx))).powi(2))
        .sum();
    let r2 = if sst <= 0.0 {
        f64::NAN
    } else {
        1.0 - sse / sst
    };
    (b, r2)
}

/// The shared layer campaign.  `tag` is the row prefix (`soft` for the softplus
/// arm, `flat` for the flat-inside arm) and `hinge` is the family both the
/// measurement cells and the (unconstrained) reference chain use.  Everything
/// else — fixture, `τ` rule, `δ` ladder, seeds, draws — is identical, so the two
/// logs differ only by the hinge and are directly comparable row for row.
fn run_softplus(tag: &str, hinge: Hinge) {
    let fixture = std::path::Path::new("docs/fixtures/ultrabert_20ng4_embeddings.safetensors");
    let table = EmbeddingTable::load(fixture).expect("20ng fixture");
    let input = table.dim();
    let q = 2usize;
    let synthetic = SyntheticTeacher::new(input, q, 20261127);

    let mut ladder: Vec<(Vec<f32>, Vec<f64>)> = Vec::new();
    let x = table.x(Split::Train);
    let n = x.len() / input;
    for i in 0..n {
        let embedding = x[i * input..(i + 1) * input].to_vec();
        let targets: Vec<f64> = synthetic
            .targets(&embedding, NOISE, 9000 + i as u64)
            .into_iter()
            .map(f64::from)
            .collect();
        ladder.push((embedding, targets));
    }
    let fit = EvalSplit::new(input, &ladder);

    println!(
        "r15_3={tag}_protocol fixture=ultrabert_20ng4 fit_rows={} shapes={} kappas={:?} deltas={:?} alpha={SOFT_ALPHA} tau_alpha={SOFT_TAU_ALPHA} seeds={SOFT_SEEDS:?} tau_rule=entry_plus_ref_sd_sqrt_kappa_over_delta sd_factor0={SOFT_TAU_SD_FACTOR0} kappa_ref={SOFT_TAU_KAPPA} delta_ref={SOFT_TAU_DELTA} tau_delta_scale={SOFT_TAU_DELTA_SCALE} draws={SOFT_DRAWS} members={MEMBERS} warm_steps={WARM_STEPS} enter_steps={ENTER_STEPS} hitrun_moves={HITRUN_MOVES} hitrun_width={HITRUN_WIDTH} prior_sigma={PRIOR_SIGMA} thread_seed=101",
        fit.rows,
        SHAPES
            .iter()
            .map(|(n, w, f, l)| format!("{n}(w{w},ff{f},l{l})"))
            .collect::<Vec<_>>()
            .join(","),
        SOFT_KAPPAS,
        SOFT_DELTAS
    );

    for (name, width, ff, layers) in SHAPES {
        let shapes = VectorShapes::with_width(input, q, width, ff, layers, 4).expect("shapes");
        let dim = shapes.flat_size();
        let reg = regression(shapes, &fit).expect("regression target");
        let prior_c: Vec<f64> = shapes
            .prior_scales()
            .iter()
            .map(|s| PRIOR_SIGMA * PRIOR_SIGMA * s * s)
            .collect();
        let start = flat(&init_flat_prior(&shapes, PRIOR_SIGMA, 101));
        let knee_sat = Satisficing::new(
            &reg,
            sat_config(1.0, KNEE_KAPPA),
            "vector-regression",
            "sum",
        )
        .expect("config");
        let warm0 = warm_entry(
            &knee_sat,
            &start,
            WarmEntryConfig {
                max_steps: WARM_STEPS,
                lr: WARM_LR,
                tau: 1.0,
                knee: KneeRule::default(),
            },
        )
        .expect("reference warm entry");
        let reference_loss = reg.energy(&warm0.theta).unwrap_or(f64::NAN);

        // Where the boundary goes is the difference between measuring a layer
        // and measuring nothing.  Three placements were measured and rejected
        // first: `τ = 1.05 ×` the knee-stopped Adam point sits far below the
        // sampler's bulk (`u ≈ −19 … −30`); a `τ` taken from a *separately
        // started* free chain does not transfer, because a 60-move local chain
        // stays in the basin it started in (`u ≈ −9`); and the median of a
        // reference chain *started in this basin* still leaves every draw inside
        // (`inside = 1.0000`, `u_mean ≈ −4`), because the descent entry stops at
        // the loss minimum, one bulk width or more below any median.  What works
        // is to place `τ` one *measured* bulk width above that entry point:
        // `τ = L(entry) + sd(reference chain)`, so the boundary sits inside the
        // draws and the ramp's width is identifiable.  Declared as a rule
        // (`tau_rule=entry_plus_ref_sd_sqrt_kappa`, per-cell `κ` in
        // `SOFT_TAU_SD_FACTOR0`), measured per shape at the *pinned*
        // tilt `SOFT_TAU_ALPHA` — not at the campaign tilt — so that lowering
        // `α` in the measurement cells does not move `τ` with it.
        // A τ above the bulk leaves the reference distribution unchanged to
        // within `α·τ` (the hinge is then numerically zero everywhere the chain
        // goes), so the reference run enters unconstrained at `τ = 1e9`.
        let free_sat = Satisficing::new(
            &reg,
            SatisficingConfig {
                tau: 1e9,
                kappa: SOFT_TAU_KAPPA,
                alpha: SOFT_TAU_ALPHA,
                delta: SOFT_TAU_DELTA,
                hinge,
            },
            "vector-regression",
            "sum",
        )
        .expect("reference config");
        let free_warm = warm_entry(
            &free_sat,
            &warm0.theta,
            WarmEntryConfig {
                max_steps: ENTER_STEPS,
                lr: WARM_LR,
                tau: 1e9,
                knee: KneeRule::default(),
            },
        )
        .expect("reference entry");
        let free = run_hit_and_run(
            &free_sat,
            &prior_c,
            soft_hitrun_config(),
            free_warm.theta.clone(),
            101,
        )
        .expect("reference chain");
        let mut free_losses: Vec<f64> = free
            .draws
            .iter()
            .map(|d| free_sat.loss(d).unwrap_or(f64::NAN))
            .collect();
        free_losses.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let entry_loss = free_sat.loss(&free_warm.theta).unwrap_or(f64::NAN);
        let ref_mean = free_losses.iter().sum::<f64>() / free_losses.len().max(1) as f64;
        let ref_sd = (free_losses
            .iter()
            .map(|l| (l - ref_mean).powi(2))
            .sum::<f64>()
            / (free_losses.len().max(2) - 1) as f64)
            .sqrt();
        let tau_ref =
            entry_loss + soft_tau_sd_factor(SOFT_TAU_KAPPA, SOFT_TAU_DELTA_SCALE) * ref_sd;
        println!(
            "r15_3={tag}_reference shape={name} dim={dim} tau_ref20={tau_ref:.6} alpha_ref={SOFT_TAU_ALPHA} reference_loss={reference_loss:.6} entry_loss={entry_loss:.6} ref_mean={ref_mean:.6} ref_sd={ref_sd:.6} ref_min={:.6} ref_max={:.6} warm_steps={} warm_stop={}",
            free_losses.first().copied().unwrap_or(f64::NAN),
            free_losses.last().copied().unwrap_or(f64::NAN),
            warm0.steps,
            warm0.stop.label()
        );

        for kappa in SOFT_KAPPAS {
            // One width row per seed family: the log-log fit below is fitted on
            // the per-seed slopes, and the reported fractions are means over the
            // chains, so a single autocorrelated chain cannot carry the claim.
            let mut seed_widths: Vec<Vec<f64>> =
                vec![Vec::with_capacity(SOFT_DELTAS.len()); SOFT_SEEDS.len()];
            let mut mean_widths: Vec<f64> = Vec::with_capacity(SOFT_DELTAS.len());
            let mut mean_insides: Vec<f64> = Vec::with_capacity(SOFT_DELTAS.len());
            for delta in SOFT_DELTAS {
                // The boundary this cell is measured against: the reference entry
                // plus `sd_factor(κ, δ)` bulk widths, so the soft and the stiff
                // cells can both sit on their own ramp (`SOFT_TAU_SD_FACTOR0`).
                let tau = entry_loss + soft_tau_sd_factor(kappa, delta) * ref_sd;
                let sat = Satisficing::new(
                    &reg,
                    SatisficingConfig {
                        tau,
                        kappa,
                        alpha: SOFT_ALPHA,
                        delta,
                        hinge,
                    },
                    "vector-regression",
                    "sum",
                )
                .expect("satisficing config");
                let warm = warm_entry(
                    &sat,
                    &warm0.theta,
                    WarmEntryConfig {
                        max_steps: ENTER_STEPS,
                        lr: WARM_LR,
                        tau,
                        knee: KneeRule::default(),
                    },
                )
                .expect("entry");
                let start_u = sat.loss(&warm.theta).unwrap_or(f64::NAN) - tau;
                let mut widths: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                let mut insides: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                let mut layers: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                let mut outers: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                let mut crosses: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                let mut u_means: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
                for seed in SOFT_SEEDS {
                    let hit = run_hit_and_run(
                        &sat,
                        &prior_c,
                        soft_hitrun_config(),
                        warm.theta.clone(),
                        seed,
                    )
                    .expect("hit-and-run chain");
                    let us: Vec<f64> = hit
                        .draws
                        .iter()
                        .map(|d| sat.loss(d).unwrap_or(f64::NAN) - tau)
                        .collect();
                    let mut sorted = us.clone();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let n = us.len().max(1) as f64;
                    let u_mean = us.iter().sum::<f64>() / n;
                    let u_sd = if us.len() > 1 {
                        (us.iter().map(|u| (u - u_mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
                    } else {
                        f64::NAN
                    };
                    let width80 = quantile(&sorted, 0.9) - quantile(&sorted, 0.1);
                    let inside = us.iter().filter(|u| **u <= 0.0).count() as f64 / n;
                    let layer = us.iter().filter(|u| **u > 0.0 && **u <= delta).count() as f64 / n;
                    let outer = us.iter().filter(|u| **u > delta).count() as f64 / n;
                    // Boundary crossings between successive draws: the hard hinge
                    // makes this impossible (the chain is born and dies on one
                    // side), so its growth with δ is the layer becoming traversable.
                    let crossings = us
                        .windows(2)
                        .filter(|w| (w[0] <= 0.0) != (w[1] <= 0.0))
                        .count() as f64
                        / (us.len().max(2) - 1) as f64;
                    widths.push(width80);
                    insides.push(inside);
                    layers.push(layer);
                    outers.push(outer);
                    crosses.push(crossings);
                    u_means.push(u_mean);
                    println!(
                        "r15_3={tag}_seed shape={name} dim={dim} kappa={kappa} delta={delta} seed={seed} enter_steps={} start_u={start_u:.6} u_mean={u_mean:.6} u_sd={u_sd:.6} width80={width80:.6} inside={inside:.4} layer={layer:.4} outer={outer:.4} cross={crossings:.4} accept={:.4} evals={} step={:.6}",
                        warm.steps, hit.mean_accept, hit.grad_evals, hit.step_size
                    );
                }
                for (si, w) in widths.iter().enumerate() {
                    seed_widths[si].push(*w);
                }
                let (width_mean, width_se) = mean_se(&widths);
                let (inside_mean, inside_se) = mean_se(&insides);
                let (layer_mean, layer_se) = mean_se(&layers);
                let layer_max = layers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let (outer_mean, outer_se) = mean_se(&outers);
                let (cross_mean, cross_se) = mean_se(&crosses);
                let (u_mean_seed_mean, _) = mean_se(&u_means);
                mean_widths.push(width_mean);
                mean_insides.push(inside_mean);
                println!(
                    "r15_3={tag} shape={name} dim={dim} kappa={kappa} delta={delta} tau={tau:.6} alpha={SOFT_ALPHA} seeds={} enter_steps={warm_steps} start_u={start_u:.6} u_mean={u_mean_seed_mean:.6} width80={width_mean:.6} width80_se={width_se:.6} inside={inside_mean:.4} inside_se={inside_se:.4} layer={layer_mean:.4} layer_se={layer_se:.4} layer_max={layer_max:.4} outer={outer_mean:.4} outer_se={outer_se:.4} cross={cross_mean:.4} cross_se={cross_se:.4}",
                    SOFT_SEEDS.len(),
                    warm_steps = warm.steps
                );
            }
            let mut slopes: Vec<f64> = Vec::with_capacity(SOFT_SEEDS.len());
            for row in &seed_widths {
                slopes.push(loglog_slope(&SOFT_DELTAS, row).0);
            }
            let (slope, slope_se) = mean_se(&slopes);
            let (_, r2) = loglog_slope(&SOFT_DELTAS, &mean_widths);
            println!(
                "r15_3={tag}law shape={name} dim={dim} kappa={kappa} slope={slope:.4} slope_se={slope_se:.4} r2={r2:.4} widths={:?} inside={:?} slopes={:?}",
                mean_widths
                    .iter()
                    .map(|w| format!("{w:.6}"))
                    .collect::<Vec<_>>(),
                mean_insides
                    .iter()
                    .map(|w| format!("{w:.4}"))
                    .collect::<Vec<_>>(),
                slopes.iter().map(|s| format!("{s:.4}")).collect::<Vec<_>>()
            );
        }
    }
    println!("runtime_ok");
}

fn main() {
    let campaign = std::env::args().nth(1).unwrap_or_default();
    match campaign.as_str() {
        "" | "sweep" => run_sweep(),
        "compare" => run_compare(),
        "softplus" => run_softplus("soft", Hinge::Softplus),
        "flat" => run_softplus("flat", Hinge::FlatSoftplus),
        other => {
            eprintln!(
                "r15_shell_geometry: unknown campaign '{other}' (expected no argument, 'compare', 'softplus' or 'flat')"
            );
            std::process::exit(2);
        }
    }
}
