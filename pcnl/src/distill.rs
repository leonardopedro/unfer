//! R14/P4–P5 — inter-basin posterior-predictive distillation.
//!
//! Two output spaces, two honest compressors:
//!
//! * classification / stochastic policies: average the members in probability
//!   space, `p_ens = M⁻¹ Σ_m p(·|x,θ_m)`, then fit a single student by
//!   `KL(p_ens ‖ p_student)`.  The gradient with respect to the student logits
//!   is `p_student − p_ens`, and the dark-knowledge / Jensen–Shannon gap
//!   `H(p_ens) − mean_m H(p_m) = mean_m KL(p_m ‖ p_ens) ≥ 0` is reported as a
//!   fidelity number (see [`crate::ensemble_diag::js_dark_knowledge_gap`]).
//! * numerical vectors: average the values **and** fit a per-coordinate spread
//!   model, because `+v` and `−v` average to `0` under mean-only distillation.
//!   [`squared_error_ambiguity`](crate::ensemble_diag::squared_error_ambiguity)
//!   is the identity that makes the split explicit.
//!
//! Distillation transfers functions only on the transfer input support; the
//! campaigns must check OOD fidelity separately, and teacher outputs never
//! enter the evidence log.
//!
//! R15.7 adds the **joint** counterpart to the per-coordinate spread: a
//! [`SharedStateHead`] whose covariance is `D_s (B Bᵀ) D_s` with one factor `B`
//! shared by all rows and one random state `ξ` shared by all coordinates of a
//! draw, plus [`gaussian_kl_dense`] to score it against a member covariance that
//! a diagonal model cannot represent.

use crate::ensemble_diag::kl_divergence;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Numerically stable softmax.
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>, String> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("distill: softmax needs finite non-empty logits".into());
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|z| (z - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Err("distill: softmax normalizer is not finite".into());
    }
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

/// Equal-weight ensemble distribution `p_ens = M⁻¹ Σ_m p_m`.
pub fn ensemble_probs(members: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let first = members.first().ok_or("distill: no members")?;
    let k = first.len();
    if k == 0 || members.iter().any(|p| p.len() != k) {
        return Err("distill: member distributions differ in dimension".into());
    }
    let mut mean = vec![0.0; k];
    for p in members {
        for (acc, v) in mean.iter_mut().zip(p) {
            if !v.is_finite() || *v < 0.0 {
                return Err("distill: member distribution has a negative/non-finite entry".into());
            }
            *acc += *v;
        }
    }
    for v in &mut mean {
        *v /= members.len() as f64;
    }
    Ok(mean)
}

/// `∂/∂z KL(t ‖ softmax(z)) = softmax(z) − t`.
pub fn softmax_kl_grad(student_logits: &[f64], teacher: &[f64]) -> Result<Vec<f64>, String> {
    let p = softmax(student_logits)?;
    if p.len() != teacher.len() {
        return Err("distill: teacher and student dimensions differ".into());
    }
    if teacher.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err("distill: teacher probabilities must be finite and >= 0".into());
    }
    Ok(p.iter().zip(teacher).map(|(p, t)| p - t).collect())
}

/// A linear softmax student `z = W x + b`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoftmaxStudent {
    features: usize,
    classes: usize,
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
}

impl SoftmaxStudent {
    pub fn new(features: usize, classes: usize) -> Result<Self, String> {
        if features == 0 || classes == 0 {
            return Err("distill: student dimensions must be non-zero".into());
        }
        Ok(Self {
            features,
            classes,
            weights: vec![0.0; classes * features],
            bias: vec![0.0; classes],
        })
    }

    pub fn features(&self) -> usize {
        self.features
    }
    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn logits(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != self.features {
            return Err("distill: input dimension mismatch".into());
        }
        let mut z = self.bias.clone();
        for (c, zc) in z.iter_mut().enumerate() {
            let row = &self.weights[c * self.features..(c + 1) * self.features];
            *zc += row.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
        }
        Ok(z)
    }

    pub fn probs(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        softmax(&self.logits(x)?)
    }

    /// One KL-SGD step on `(x, teacher_probs)`; returns the pre-step KL.
    pub fn step(&mut self, x: &[f64], teacher: &[f64], lr: f64) -> Result<f64, String> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err("distill: lr must be finite and > 0".into());
        }
        let z = self.logits(x)?;
        let p = softmax(&z)?;
        let kl = kl_divergence(teacher, &p).ok_or("distill: KL is not finite")?;
        for (c, (&pc, &tc)) in p.iter().zip(teacher).enumerate() {
            let g = pc - tc;
            if g == 0.0 {
                continue;
            }
            self.bias[c] -= lr * g;
            for (f, &xf) in x.iter().enumerate() {
                self.weights[c * self.features + f] -= lr * g * xf;
            }
        }
        Ok(kl)
    }
}

/// Fitted student plus the per-epoch mean KL trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistillRecord {
    pub student: SoftmaxStudent,
    pub epochs: usize,
    pub trace: Vec<f64>,
    pub final_kl: f64,
}

/// Fit a softmax student to cached teacher distributions.
pub fn fit_softmax_student(
    features: usize,
    classes: usize,
    data: &[(Vec<f64>, Vec<f64>)],
    epochs: usize,
    lr: f64,
) -> Result<DistillRecord, String> {
    if data.is_empty() || epochs == 0 {
        return Err("distill: empty data or zero epochs".into());
    }
    let mut student = SoftmaxStudent::new(features, classes)?;
    let mut trace = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        let mut sum = 0.0;
        for (x, t) in data {
            sum += student.step(x, t, lr)?;
        }
        trace.push(sum / data.len() as f64);
    }
    let final_kl = *trace.last().unwrap();
    Ok(DistillRecord {
        student,
        epochs,
        trace,
        final_kl,
    })
}

/// Mean and per-coordinate epistemic spread of vector outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorEnsembleStats {
    pub mean: Vec<f32>,
    pub spread: Vec<f32>,
}

pub fn vector_stats(outputs: &[Vec<f32>]) -> Result<VectorEnsembleStats, String> {
    let first = outputs.first().ok_or("distill: no vector outputs")?;
    let q = first.len();
    if q == 0 || outputs.iter().any(|o| o.len() != q) {
        return Err("distill: vector outputs differ in dimension".into());
    }
    if outputs.iter().flatten().any(|v| !v.is_finite()) {
        return Err("distill: non-finite vector output".into());
    }
    let m = outputs.len() as f64;
    let mut mean = vec![0.0f64; q];
    for o in outputs {
        for (acc, v) in mean.iter_mut().zip(o) {
            *acc += f64::from(*v);
        }
    }
    for v in &mut mean {
        *v /= m;
    }
    let mut var = vec![0.0f64; q];
    for o in outputs {
        for (acc, (v, mu)) in var.iter_mut().zip(o.iter().zip(&mean)) {
            let d = f64::from(*v) - mu;
            *acc += d * d;
        }
    }
    for v in &mut var {
        *v /= m;
    }
    Ok(VectorEnsembleStats {
        mean: mean.into_iter().map(|v| v as f32).collect(),
        spread: var.into_iter().map(|v| v.sqrt() as f32).collect(),
    })
}

/// Per-coordinate spread head `s²(x) = exp(a_c + b_c·f_c(x))`, fitted to the
/// teacher's per-coordinate spread.  It gives the distilled vector student an
/// uncertainty that mean-only distillation would collapse.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpreadHead {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    /// Floor added to the fitted variance to keep it strictly positive.
    pub floor: f64,
}

impl SpreadHead {
    pub fn fit(
        means: &[Vec<f64>],
        spreads: &[Vec<f64>],
        epochs: usize,
        lr: f64,
    ) -> Result<Self, String> {
        let first = means.first().ok_or("distill: no spread data")?;
        let q = first.len();
        if q == 0
            || means.iter().any(|m| m.len() != q)
            || spreads.len() != means.len()
            || spreads.iter().any(|s| s.len() != q)
        {
            return Err("distill: spread data dimensions disagree".into());
        }
        if epochs == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err("distill: spread fit needs epochs > 0 and lr > 0".into());
        }
        let mut a = vec![0.0; q];
        let mut b = vec![0.0; q];
        let floor = 1e-12;
        for _ in 0..epochs {
            let mut ga = vec![0.0; q];
            let mut gb = vec![0.0; q];
            for (m, s) in means.iter().zip(spreads) {
                for c in 0..q {
                    let target = (s[c] * s[c]).max(floor).ln();
                    let pred = a[c] + b[c] * m[c];
                    let g = pred - target;
                    ga[c] += g;
                    gb[c] += g * m[c];
                }
            }
            let n = means.len() as f64;
            for c in 0..q {
                a[c] -= lr * ga[c] / n;
                b[c] -= lr * gb[c] / n;
            }
        }
        Ok(Self { a, b, floor })
    }

    pub fn variance(&self, mean: &[f64]) -> Result<Vec<f64>, String> {
        if mean.len() != self.a.len() || mean.len() != self.b.len() {
            return Err("distill: spread head dimension mismatch".into());
        }
        Ok(mean
            .iter()
            .enumerate()
            .map(|(c, m)| (self.a[c] + self.b[c] * m).exp() + self.floor)
            .collect())
    }
}

/// Rank-normalized weight distance is not a functional distance; this helper
/// exists so a report can say which one it used.
pub fn permutation_invariant_function_gap(
    member_outputs: &[Vec<f64>],
    reference: &[f64],
) -> Option<f64> {
    if member_outputs.is_empty() {
        return None;
    }
    let mut worst = 0.0f64;
    for o in member_outputs {
        if o.len() != reference.len() {
            return None;
        }
        for (a, b) in o.iter().zip(reference) {
            worst = worst.max((a - b).abs());
        }
    }
    Some(worst)
}

// ---------------------------------------------------------------------------
// R15.1 — offline transfer pools, the exact Gaussian-KL objective and the
// seed-importance comparator.  These are the pure pieces the
// `r15_distill_gap` example trains on; nothing here reads the test split.
// ---------------------------------------------------------------------------

/// Exact `KL(N(μ_t, v_t) ‖ N(μ_s, v_s))`
/// `= ½[ln(v_s/v_t) + (v_t + (μ_s − μ_t)²)/v_s − 1]`.
///
/// The arguments are the *teacher* (first) and the *student* (second), so the
/// direction is the one the R15.1 plan writes down: the teacher's variance
/// enters the numerator of the squared term and the student's variance
/// normalises it.  `None` for a non-positive or non-finite variance.
pub fn gaussian_kl(
    mean_teacher: f64,
    var_teacher: f64,
    mean_student: f64,
    var_student: f64,
) -> Option<f64> {
    if !(var_teacher.is_finite() && var_teacher > 0.0)
        || !(var_student.is_finite() && var_student > 0.0)
        || !mean_teacher.is_finite()
        || !mean_student.is_finite()
    {
        return None;
    }
    Some(
        0.5 * ((var_student / var_teacher).ln()
            + (var_teacher + (mean_student - mean_teacher).powi(2)) / var_student
            - 1.0),
    )
}

/// Sum of [`gaussian_kl`] over `q` coordinates of `rows` vector outputs.
pub fn gaussian_kl_rows(
    teacher_mean: &[f64],
    teacher_var: &[f64],
    student_mean: &[f64],
    student_var: &[f64],
    q: usize,
) -> Option<f64> {
    if q == 0
        || !teacher_mean.len().is_multiple_of(q)
        || teacher_mean.len() != teacher_var.len()
        || teacher_mean.len() != student_mean.len()
        || teacher_mean.len() != student_var.len()
    {
        return None;
    }
    let mut total = 0.0;
    for i in 0..teacher_mean.len() {
        total += gaussian_kl(
            teacher_mean[i],
            teacher_var[i],
            student_mean[i],
            student_var[i],
        )?;
    }
    Some(total)
}

/// Per-transfer-term PAC-Bayes complexity `gaussKLDiag / N_transfer`.
pub fn gauss_kl_per_transfer(total_kl: f64, n_transfer: usize) -> Option<f64> {
    if n_transfer == 0 || !total_kl.is_finite() || total_kl < 0.0 {
        return None;
    }
    Some(total_kl / n_transfer as f64)
}

/// A provenance-carrying transfer pool.
///
/// Every row carries the teacher's mean and per-coordinate variance at that
/// input, and a `labeled` flag that says whether the row's targets are the
/// true labels (`true`) or the teacher's prediction (`false`).  The test split
/// is never an input to any builder here, and the manifest records the pool
/// size, its source and its jitter/mixup parameters so two students trained on
/// different pools cannot share an identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransferPool {
    pub input: usize,
    pub output: usize,
    pub rows: usize,
    pub x: Vec<f32>,
    pub teacher_mean: Vec<f32>,
    pub teacher_var: Vec<f32>,
    pub labeled: Vec<bool>,
    /// Human-readable provenance for the manifest (`mixup+jitter`, `labeled/unlabeled`).
    pub source: String,
}

impl TransferPool {
    fn validate(&self) -> Result<(), String> {
        if self.input == 0 || self.output == 0 || self.rows == 0 {
            return Err("distill: transfer pool dimensions must be non-zero".into());
        }
        if self.x.len() != self.rows * self.input
            || self.teacher_mean.len() != self.rows * self.output
            || self.teacher_var.len() != self.rows * self.output
            || self.labeled.len() != self.rows
        {
            return Err("distill: transfer pool arrays disagree with its row count".into());
        }
        if self.x.iter().any(|v| !v.is_finite())
            // `*v <= 0.0` alone would let a NaN variance through (`NaN <= 0.0`
            // is false), so the finiteness half stays explicit.
            || self.teacher_var.iter().any(|v| *v <= 0.0 || !v.is_finite())
            || self.teacher_mean.iter().any(|v| !v.is_finite())
        {
            return Err(
                "distill: transfer pool holds a non-finite value or a non-positive variance".into(),
            );
        }
        Ok(())
    }

    /// Row `i`'s embedding.
    pub fn embedding(&self, i: usize) -> &[f32] {
        &self.x[i * self.input..(i + 1) * self.input]
    }

    /// Row `i`'s teacher mean and variance.
    pub fn targets(&self, i: usize) -> (&[f32], &[f32]) {
        let at = i * self.output;
        (
            &self.teacher_mean[at..at + self.output],
            &self.teacher_var[at..at + self.output],
        )
    }
}

/// Deterministic 64-bit linear congruential generator, so a pool is a pure
/// function of its seed and the corpus (no clock, no OS entropy).
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn uniform(&mut self) -> f64 {
        // 53 mantissa bits in [0, 1).
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        // Box–Muller with a floor on the radius.
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Build a convex-mixup + Gaussian-jitter pool around `rows` labelled inputs.
///
/// For each of `copies` passes over the corpus, every row is mixed with its
/// cyclic successor at a weight drawn uniformly from `[0.2, 0.8]` and then
/// jittered coordinate-wise by `N(0, jitter_sigma²)`.  The teacher is the
/// caller's closure (the ensemble, in a campaign), so this module never
/// imports a model.  `None` from the teacher skips the row.
pub fn mixup_jitter_pool(
    x: &[f32],
    input: usize,
    output: usize,
    copies: usize,
    jitter_sigma: f64,
    seed: u64,
    teacher: impl Fn(&[f32]) -> Option<(Vec<f64>, Vec<f64>)>,
) -> Result<TransferPool, String> {
    if input == 0 || output == 0 || copies == 0 {
        return Err("distill: a pool needs input, output and copies > 0".into());
    }
    if !x.len().is_multiple_of(input) || x.is_empty() {
        return Err("distill: mixup corpus is empty or not a whole number of embeddings".into());
    }
    if !jitter_sigma.is_finite() || jitter_sigma < 0.0 {
        return Err("distill: jitter sigma must be finite and >= 0".into());
    }
    let n = x.len() / input;
    let mut rng = Lcg(seed);
    let mut out = TransferPool {
        input,
        output,
        rows: 0,
        x: Vec::with_capacity(n * copies * input),
        teacher_mean: Vec::with_capacity(n * copies * output),
        teacher_var: Vec::with_capacity(n * copies * output),
        labeled: Vec::with_capacity(n * copies),
        source: format!("mixup+jitter copies={copies} jitter_sigma={jitter_sigma} seed={seed}"),
    };
    for _ in 0..copies {
        for i in 0..n {
            let j = (i + 1) % n;
            let lam = 0.2 + 0.6 * rng.uniform();
            let mut row = Vec::with_capacity(input);
            for c in 0..input {
                let a = f64::from(x[i * input + c]);
                let b = f64::from(x[j * input + c]);
                let mixed = lam * a + (1.0 - lam) * b;
                row.push((mixed + jitter_sigma * rng.normal()) as f32);
            }
            let Some((mean, var)) = teacher(&row) else {
                continue;
            };
            if mean.len() != output || var.len() != output {
                return Err("distill: teacher returned the wrong output width".into());
            }
            out.x.extend_from_slice(&row);
            out.teacher_mean.extend(mean.iter().map(|v| *v as f32));
            out.teacher_var.extend(var.iter().map(|v| *v as f32));
            out.labeled.push(true);
            out.rows += 1;
        }
    }
    out.validate()?;
    Ok(out)
}

/// Split `rows` labelled inputs into an explicit labelled/unlabelled partition.
///
/// The first `ceil(labeled_fraction · rows)` corpus rows keep their true
/// labels; every corpus row (including those) also appears with the teacher's
/// targets.  A training arm reads `labeled` to decide which target to use, so
/// the partition is data, not a hidden convention.  `test_x` must not appear
/// here: this builder's only corpus is the training split the caller passes.
pub fn labeled_unlabeled_pool(
    x: &[f32],
    input: usize,
    output: usize,
    true_y: &[f32],
    labeled_fraction: f64,
    teacher: impl Fn(&[f32]) -> Option<(Vec<f64>, Vec<f64>, usize)>,
) -> Result<TransferPool, String> {
    if input == 0 || output == 0 {
        return Err("distill: a pool needs input and output > 0".into());
    }
    if !x.len().is_multiple_of(input) || x.is_empty() {
        return Err("distill: corpus is empty or not a whole number of embeddings".into());
    }
    let n = x.len() / input;
    if true_y.len() != n * output {
        return Err("distill: true_y must match the corpus".into());
    }
    if !(labeled_fraction > 0.0 && labeled_fraction <= 1.0) {
        return Err("distill: labeled_fraction must be in (0, 1]".into());
    }
    let labeled_rows = ((n as f64 * labeled_fraction).ceil() as usize).clamp(1, n);
    let mut out = TransferPool {
        input,
        output,
        rows: 0,
        x: Vec::with_capacity(n * 2 * input),
        teacher_mean: Vec::with_capacity(n * 2 * output),
        teacher_var: Vec::with_capacity(n * 2 * output),
        labeled: Vec::with_capacity(n * 2),
        source: format!("labeled/unlabeled labeled_fraction={labeled_fraction}"),
    };
    for i in 0..n {
        let row = &x[i * input..(i + 1) * input];
        let Some((mean, var, _)) = teacher(row) else {
            continue;
        };
        if mean.len() != output || var.len() != output {
            return Err("distill: teacher returned the wrong output width".into());
        }
        // True-label row (only for the labelled part of the partition).
        if i < labeled_rows {
            out.x.extend_from_slice(row);
            for c in 0..output {
                out.teacher_mean.push(true_y[i * output + c]);
            }
            // A true label has no epistemic spread; the observation noise is
            // added by the trainer, so the stored variance is a neutral unit.
            out.teacher_var.extend(std::iter::repeat_n(1.0f32, output));
            out.labeled.push(true);
            out.rows += 1;
        }
        // Teacher-target row for every corpus input.
        out.x.extend_from_slice(row);
        out.teacher_mean.extend(mean.iter().map(|v| *v as f32));
        out.teacher_var.extend(var.iter().map(|v| *v as f32));
        out.labeled.push(false);
        out.rows += 1;
    }
    out.validate()?;
    Ok(out)
}

/// Softmax of `logits / temperature`, the post-hoc calibration map.
///
/// `temperature > 1` flattens, `temperature < 1` sharpens.  `None` for a
/// non-positive/non-finite temperature or non-finite logits, so a bad fit cannot
/// silently produce a distribution.
pub fn temperature_probs(logits: &[f64], temperature: f64) -> Option<Vec<f64>> {
    if logits.is_empty() || !temperature.is_finite() || temperature <= 0.0 {
        return None;
    }
    if logits.iter().any(|l| !l.is_finite()) {
        return None;
    }
    let scaled: Vec<f64> = logits.iter().map(|l| l / temperature).collect();
    softmax(&scaled).ok()
}

/// Mean negative log-likelihood of `softmax(logits / temperature)` at `labels`.
pub fn temperature_nll(logits: &[Vec<f64>], labels: &[usize], temperature: f64) -> Option<f64> {
    if logits.is_empty() || logits.len() != labels.len() {
        return None;
    }
    let mut total = 0.0;
    for (row, &y) in logits.iter().zip(labels) {
        if y >= row.len() {
            return None;
        }
        let p = temperature_probs(row, temperature)?;
        total -= p[y].max(1e-300).ln();
    }
    Some(total / logits.len() as f64)
}

/// One scalar temperature fitted on a held-out split by minimising its NLL.
///
/// The grid is `241` points in `log T ∈ [-2.5, 2.5]` (`T ∈ [0.082, 12.2]`), which
/// is deterministic and needs no optimizer state; the returned NLL is the
/// grid optimum's, so callers can compare a point fit against its calibrated
/// version without re-evaluating.  `None` on malformed input or if no grid point
/// yields a finite NLL.
pub fn fit_temperature(logits: &[Vec<f64>], labels: &[usize]) -> Option<(f64, f64)> {
    if logits.is_empty() || logits.len() != labels.len() {
        return None;
    }
    if logits.iter().any(|r| r.is_empty()) {
        return None;
    }
    const POINTS: usize = 241;
    let mut best: Option<(f64, f64)> = None;
    for i in 0..POINTS {
        let x = -2.5 + 5.0 * i as f64 / (POINTS - 1) as f64;
        let t = x.exp();
        let Some(nll) = temperature_nll(logits, labels, t) else {
            continue;
        };
        if !nll.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, b)| nll < b) {
            best = Some((t, nll));
        }
    }
    best
}

/// Self-normalised seed-importance weights `w_m ∝ exp(−Φ(θ_m))`.
///
/// `losses` are the members' satisficing objectives (lower is better).  The
/// softmax is evaluated at the minimum, so a large common offset does not
/// overflow.  `None` for an empty set or a non-finite loss.
pub fn seed_importance_weights(losses: &[f64], temperature: f64) -> Option<Vec<f64>> {
    if losses.is_empty() || !temperature.is_finite() || temperature <= 0.0 {
        return None;
    }
    if losses.iter().any(|l| !l.is_finite()) {
        return None;
    }
    let min = losses.iter().copied().fold(f64::INFINITY, f64::min);
    let exps: Vec<f64> = losses
        .iter()
        .map(|l| (-(l - min) / temperature).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return None;
    }
    Some(exps.into_iter().map(|e| e / sum).collect())
}

/// Kish effective sample size `(Σ w)² / Σ w²` of normalised weights.
pub fn kish_ess(weights: &[f64]) -> Option<f64> {
    if weights.is_empty() || weights.iter().any(|w| !w.is_finite()) {
        return None;
    }
    let sum: f64 = weights.iter().sum();
    let sq: f64 = weights.iter().map(|w| w * w).sum();
    // NaN must stay a refusal: `sq <= 0.0` is false for NaN, which would make
    // the call return `Some(NaN)`.
    if sq.is_nan() || sq <= 0.0 {
        return None;
    }
    Some(sum * sum / sq)
}

/// Weighted teacher mean **and** variance at one input: the mean is
/// `Σ_m w_m μ_m`, the variance is the law of total variance
/// `Σ_m w_m (v_m + μ_m²) − (Σ_m w_m μ_m)²`, which is what a mixture's spread is
/// rather than the average of the per-member spreads.
pub fn importance_weighted_teacher(
    means: &[Vec<f64>],
    variances: &[Vec<f64>],
    weights: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let first = means.first()?;
    let q = first.len();
    if q == 0
        || means.len() != variances.len()
        || means.len() != weights.len()
        || means.iter().any(|m| m.len() != q)
        || variances.iter().any(|v| v.len() != q)
    {
        return None;
    }
    let mut mean = vec![0.0; q];
    let mut second = vec![0.0; q];
    for ((m, v), w) in means.iter().zip(variances).zip(weights) {
        for c in 0..q {
            mean[c] += w * m[c];
            second[c] += w * (v[c] + m[c] * m[c]);
        }
    }
    let var = (0..q)
        .map(|c| (second[c] - mean[c] * mean[c]).max(1e-12))
        .collect();
    Some((mean, var))
}

// ---------------------------------------------------------------------------
// R15.7 — the shared-state (`ξ`) covariance head.
// ---------------------------------------------------------------------------

/// Sample covariance (`ddof = 1`) of `draws`, one `q`-vector per member, in
/// row-major `q×q` form.  A covariance needs at least two members.
pub fn member_covariance(draws: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let m = draws.len();
    if m < 2 {
        return Err("distill: a covariance needs at least two members".into());
    }
    let q = draws[0].len();
    if q == 0 || draws.iter().any(|d| d.len() != q) {
        return Err("distill: member draws differ in dimension".into());
    }
    if draws.iter().flatten().any(|v| !v.is_finite()) {
        return Err("distill: member draws must be finite".into());
    }
    let mut mean = vec![0.0; q];
    for d in draws {
        for c in 0..q {
            mean[c] += d[c] / m as f64;
        }
    }
    let mut cov = vec![0.0; q * q];
    for d in draws {
        for i in 0..q {
            for j in 0..q {
                cov[i * q + j] += (d[i] - mean[i]) * (d[j] - mean[j]);
            }
        }
    }
    let denom = (m - 1) as f64;
    for v in cov.iter_mut() {
        *v /= denom;
    }
    Ok(cov)
}

/// Exact `KL(N(μ_t, Σ_t) ‖ N(μ_s, Σ_s))` in nats, both covariances row-major
/// `q×q` and positive definite.  Teacher first, like [`gaussian_kl`] and
/// [`gaussian_kl_rows`], whose diagonal case this generalises: a diagonal
/// covariance cannot see a correlation at all, which is why `R15.7` needs this.
pub fn gaussian_kl_dense(
    mean_teacher: &[f64],
    cov_teacher: &[f64],
    mean_student: &[f64],
    cov_student: &[f64],
) -> Result<f64, String> {
    let q = mean_teacher.len();
    if q == 0
        || mean_student.len() != q
        || cov_teacher.len() != q * q
        || cov_student.len() != q * q
    {
        return Err("distill: dense KL dimensions disagree".into());
    }
    let t = DMatrix::from_row_slice(q, q, cov_teacher);
    let s = DMatrix::from_row_slice(q, q, cov_student);
    let chol_t = t
        .clone()
        .cholesky()
        .ok_or("distill: teacher covariance is not positive definite")?;
    let chol_s = s
        .clone()
        .cholesky()
        .ok_or("distill: student covariance is not positive definite")?;
    // tr(Σ_s⁻¹ Σ_t)
    let solved = chol_s.solve(&t);
    let mut tr = 0.0;
    for i in 0..q {
        tr += solved[(i, i)];
    }
    let mut diff = nalgebra::DVector::from_row_slice(mean_teacher);
    diff -= nalgebra::DVector::from_row_slice(mean_student);
    // `z = Σ_s⁻¹ d`, so the quadratic form is `dᵀ z` — not `zᵀ z`, which would be
    // `dᵀ Σ_s⁻² d`.
    let z = chol_s.solve(&diff);
    let quad = diff.dot(&z);
    let mut ln_det_t = 0.0;
    let mut ln_det_s = 0.0;
    for i in 0..q {
        ln_det_t += 2.0 * chol_t.l()[(i, i)].abs().ln();
        ln_det_s += 2.0 * chol_s.l()[(i, i)].abs().ln();
    }
    let kl = 0.5 * (tr + quad - q as f64 + ln_det_s - ln_det_t);
    if kl.is_finite() {
        Ok(kl)
    } else {
        Err("distill: dense KL is not finite".into())
    }
}

/// A **joint** output covariance that a single forward pass can sample:
/// `Σ_row = D_s·(B Bᵀ + floor·I)·D_s`, where `D_s` holds the row's own
/// per-coordinate scales and `B` is a `q × rank` factor **shared by every row**.
///
/// The distinction from [`SpreadHead`] is the point of the type.  `SpreadHead`
/// fits `q` independent variances, so its covariance is diagonal and its draw is
/// `q` independent numbers; when the ensemble's members disagree *together*
/// (member 1 high on both coordinates, member 2 low on both), no diagonal model
/// can represent that, and a single-pass student built on it emits an incoherent
/// sample.  `B Bᵀ` carries exactly that shared part, and `ξ ∼ N(0, I_rank)` is
/// the state all coordinates of one draw are conditioned on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedStateHead {
    q: usize,
    rank: usize,
    /// `q × rank` factor `B`, row-major.
    factor: Vec<f64>,
    /// Numerical floor added to the shape's diagonal (kept out of [`Self::draw`]).
    floor: f64,
}

impl SharedStateHead {
    /// Fit the shared shape from member draws, one `Vec<Vec<f64>>` of `q`-vectors
    /// per row.  Each row's covariance is normalised to unit mean eigenvalue
    /// before pooling, so a row with a large overall spread does not dominate the
    /// *shape*; the row's own scale is then supplied at serving time by `D_s`.
    pub fn fit_from_members(
        rows: &[Vec<Vec<f64>>],
        rank: usize,
        floor: f64,
    ) -> Result<Self, String> {
        if rows.is_empty() {
            return Err("distill: shared-state fit needs rows".into());
        }
        if rank == 0 {
            return Err("distill: shared-state rank must be positive".into());
        }
        if !floor.is_finite() || floor < 0.0 {
            return Err("distill: shared-state floor must be finite and >= 0".into());
        }
        let q = rows[0][0].len();
        let mut acc = vec![0.0; q * q];
        let mut used = 0usize;
        for draws in rows {
            let cov = member_covariance(draws)?;
            if cov.len() != q * q {
                return Err("distill: shared-state rows differ in dimension".into());
            }
            let tr: f64 = (0..q).map(|i| cov[i * q + i]).sum();
            if !(tr > 0.0) {
                continue;
            }
            let unit = q as f64 / tr;
            for (a, c) in acc.iter_mut().zip(&cov) {
                *a += c * unit;
            }
            used += 1;
        }
        if used == 0 {
            return Err("distill: every row has a degenerate member covariance".into());
        }
        for a in acc.iter_mut() {
            *a /= used as f64;
        }
        // Symmetrise before the eigendecomposition (the pool is symmetric up to
        // floating point, and `symmetric_eigen` reads only one triangle).
        for i in 0..q {
            for j in (i + 1)..q {
                let m = 0.5 * (acc[i * q + j] + acc[j * q + i]);
                acc[i * q + j] = m;
                acc[j * q + i] = m;
            }
        }
        let shape = DMatrix::from_row_slice(q, q, &acc);
        let eig = shape.symmetric_eigen();
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .partial_cmp(&eig.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let r = rank.min(q);
        let mut factor = vec![0.0; q * r];
        for (k, &j) in order.iter().take(r).enumerate() {
            let lam = eig.eigenvalues[j].max(0.0).sqrt();
            for i in 0..q {
                factor[i * r + k] = eig.eigenvectors[(i, j)] * lam;
            }
        }
        Ok(Self {
            q,
            rank: r,
            factor,
            floor,
        })
    }

    pub fn q(&self) -> usize {
        self.q
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn floor(&self) -> f64 {
        self.floor
    }

    /// `B Bᵀ` — the shared correlation shape, unit mean eigenvalue at fit time.
    pub fn shape(&self) -> Vec<f64> {
        let mut s = vec![0.0; self.q * self.q];
        for i in 0..self.q {
            for j in 0..self.q {
                s[i * self.q + j] = (0..self.rank)
                    .map(|k| self.factor[i * self.rank + k] * self.factor[j * self.rank + k])
                    .sum();
            }
        }
        s
    }

    /// `Σ = D_s (B Bᵀ + floor·I) D_s` for one row's per-coordinate scales.
    pub fn covariance(&self, scales: &[f64]) -> Result<Vec<f64>, String> {
        if scales.len() != self.q || scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err("distill: shared-state scales must be positive and match q".into());
        }
        let mut s = self.shape();
        for i in 0..self.q {
            s[i * self.q + i] += self.floor;
        }
        for i in 0..self.q {
            for j in 0..self.q {
                s[i * self.q + j] *= scales[i] * scales[j];
            }
        }
        Ok(s)
    }

    /// One joint draw: `y_c = s_c·(B ξ)_c`, all coordinates conditioned on the
    /// same `ξ`.
    pub fn draw(&self, scales: &[f64], xi: &[f64]) -> Result<Vec<f64>, String> {
        if xi.len() != self.rank {
            return Err("distill: shared state has the wrong length".into());
        }
        if scales.len() != self.q || scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err("distill: shared-state scales must be positive and match q".into());
        }
        if xi.iter().any(|v| !v.is_finite()) {
            return Err("distill: shared state must be finite".into());
        }
        Ok((0..self.q)
            .map(|i| {
                scales[i]
                    * (0..self.rank)
                        .map(|k| self.factor[i * self.rank + k] * xi[k])
                        .sum::<f64>()
            })
            .collect())
    }

    /// `KL(N(0, Σ_target) ‖ N(0, Σ_row))` — the covariance-only comparison, with
    /// the mean left out because a distilled student's mean error is measured
    /// separately and this asks only about coherence.
    pub fn kl_to_covariance(&self, scales: &[f64], target_cov: &[f64]) -> Result<f64, String> {
        let cov = self.covariance(scales)?;
        let zero = vec![0.0; self.q];
        gaussian_kl_dense(&zero, target_cov, &zero, &cov)
    }
}

#[cfg(test)]
mod r15_tests {
    use super::*;

    /// Deterministic standard-normal stream (Box–Muller over a 64-bit LCG).
    fn normal_stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed | 1;
        let mut spare: Option<f64> = None;
        move || {
            if let Some(s) = spare.take() {
                return s;
            }
            let mut uniform = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (u, v) = (uniform(), uniform());
            let r = (-2.0 * u.ln()).sqrt();
            spare = Some(r * (2.0 * std::f64::consts::PI * v).sin());
            r * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    #[test]
    fn dense_kl_reduces_to_the_scalar_form() {
        // q = 1 is the marginal identity, signs and constants included.
        let dense = gaussian_kl_dense(&[0.0], &[4.0], &[0.0], &[1.0]).unwrap();
        assert!((dense - gaussian_kl(0.0, 4.0, 0.0, 1.0).unwrap()).abs() < 1e-12);
        // Equal covariances: 0 for any q.
        let cov = vec![2.0, 0.3, 0.3, 1.0];
        assert!(
            gaussian_kl_dense(&[1.0, -1.0], &cov, &[1.0, -1.0], &cov)
                .unwrap()
                .abs()
                < 1e-12
        );
        // Diagonal teacher and student: exactly the sum of the per-coordinate KLs.
        let kl = gaussian_kl_dense(
            &[1.0, 2.0],
            &[2.0, 0.0, 0.0, 2.0],
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 3.0],
        )
        .unwrap();
        let rows = gaussian_kl_rows(
            &[1.0, 2.0],
            &[2.0, 2.0],
            &[0.0, 0.0],
            &[1.0, 3.0],
            2,
        )
        .unwrap();
        assert!((kl - rows).abs() < 1e-12, "dense {kl} vs rows {rows}");
        // A covariance that is not positive definite is refused, not approximated.
        assert!(gaussian_kl_dense(&[0.0], &[1.0], &[0.0], &[-1.0]).is_err());
    }

    #[test]
    fn shared_state_fit_recovers_a_pooled_correlation() {
        // Ten rows, three members each, common correlation 0.8 on the pool: the
        // fit must see the shape through the row-wise normalisation.
        let mut n = normal_stream(7);
        let rows: Vec<Vec<Vec<f64>>> = (0..10)
            .map(|k| {
                (0..3)
                    .map(|_| {
                        let a = n();
                        let b = 0.8 * a + 0.6 * n();
                        let scale = 1.0 + 0.1 * k as f64;
                        vec![scale * a, scale * b]
                    })
                    .collect()
            })
            .collect();
        let head = SharedStateHead::fit_from_members(&rows, 2, 0.0).unwrap();
        assert_eq!(head.q(), 2);
        assert_eq!(head.rank(), 2);
        let shape = head.shape();
        let corr = shape[1] / (shape[0] * shape[3]).sqrt();
        assert!(corr > 0.4, "pooled correlation {corr} did not survive the fit");
        // Unit mean eigenvalue after the row-wise normalisation.
        let mean_eig = 0.5 * (shape[0] + shape[3]);
        assert!((mean_eig - 1.0).abs() < 0.25, "mean eigenvalue {mean_eig}");
    }

    #[test]
    fn shared_state_beats_the_diagonal_on_a_correlated_target() {
        // The target disagrees with itself coherently: a diagonal model is the
        // best it can do, and the shared factor is exact.
        let target = vec![1.0, 0.9, 0.9, 1.0];
        let head = SharedStateHead::fit_from_members(
            &[vec![vec![1.0, 1.0], vec![-1.0, -1.0], vec![0.0, 0.0]]],
            1,
            0.05,
        )
        .unwrap();
        let kl = head.kl_to_covariance(&[1.0, 1.0], &target).unwrap();
        // Best diagonal (unit variances): KL(N(0,I) ‖ N(0,Σ)) > 0 for any off-diagonal.
        let diagonal = gaussian_kl_dense(&[0.0; 2], &[1.0, 0.0, 0.0, 1.0], &[0.0; 2], &target).unwrap();
        assert!(kl < diagonal, "shared {kl} should beat diagonal {diagonal}");
        assert!(diagonal > 0.1);
    }

    #[test]
    fn shared_state_draws_reproduce_its_covariance() {
        let head = SharedStateHead::fit_from_members(
            &[vec![vec![1.0, -1.0], vec![-1.0, 1.0], vec![0.0, 0.0]]],
            1,
            0.0,
        )
        .unwrap();
        let scales = [1.0, 2.0];
        let want = head.covariance(&scales).unwrap();
        let mut n = normal_stream(11);
        let draws: Vec<Vec<f64>> = (0..2000)
            .map(|_| head.draw(&scales, &[n()]).unwrap())
            .collect();
        let got = member_covariance(&draws).unwrap();
        // rank 1 with one member pattern: correlation is ±1 by construction.
        let corr = |c: &[f64]| c[1] / (c[0] * c[3]).sqrt();
        assert!((corr(&got) - corr(&want)).abs() < 0.05, "{}" , corr(&got));
        assert!((got[0] / want[0] - 1.0).abs() < 0.15);
    }

    #[test]
    fn shared_state_rejects_degenerate_requests() {
        let rows = [vec![vec![0.0, 0.0], vec![0.0, 0.0]]];
        assert!(SharedStateHead::fit_from_members(&rows, 1, 0.0).is_err());
        assert!(SharedStateHead::fit_from_members(&rows, 0, 0.0).is_err());
        let head = SharedStateHead::fit_from_members(
            &[vec![vec![1.0, 0.0], vec![-1.0, 0.0], vec![0.0, 1.0]]],
            1,
            0.0,
        )
        .unwrap();
        assert!(head.draw(&[1.0, 1.0], &[]).is_err());
        assert!(head.draw(&[0.0, 1.0], &[0.0]).is_err());
        assert!(head.draw(&[1.0], &[0.0]).is_err());
        assert!(head.covariance(&[1.0, f64::NAN]).is_err());
        assert!(member_covariance(&[vec![1.0, 1.0]]).is_err());
    }

    #[test]
    fn gaussian_kl_matches_its_closed_forms() {
        // Equal Gaussians: 0.
        assert_eq!(gaussian_kl(1.0, 4.0, 1.0, 4.0), Some(0.0));
        // Same variance, shift d: d² / (2 v).
        assert!((gaussian_kl(0.0, 2.0, 3.0, 2.0).unwrap() - 9.0 / 4.0).abs() < 1e-15);
        // Scaled variance only: ½[ln(s) + 1/s − 1].
        let kl = gaussian_kl(0.0, 1.0, 0.0, 4.0).unwrap();
        assert!((kl - 0.5 * (4.0f64.ln() + 0.25 - 1.0)).abs() < 1e-15);
        // KL is non-negative on a small grid.
        for a in [-1.0, 0.0, 2.0] {
            for b in [-1.0, 0.5, 3.0] {
                for va in [0.5, 1.0, 3.0] {
                    for vb in [0.5, 1.0, 3.0] {
                        assert!(gaussian_kl(a, va, b, vb).unwrap() >= -1e-15);
                    }
                }
            }
        }
        // Non-positive variances are refused, not silently floored.
        assert_eq!(gaussian_kl(0.0, 0.0, 0.0, 1.0), None);
    }

    #[test]
    fn kl_rows_and_pac_bayes_complexity_scale_with_transfer_size() {
        let tm = [0.0, 1.0];
        let tv = [1.0, 1.0];
        let sm = [0.0, 1.0];
        let sv = [1.0, 1.0];
        assert_eq!(gaussian_kl_rows(&tm, &tv, &sm, &sv, 2), Some(0.0));
        assert_eq!(gauss_kl_per_transfer(12.0, 240), Some(0.05));
        assert_eq!(gauss_kl_per_transfer(12.0, 0), None);
        assert_eq!(gaussian_kl_rows(&tm, &tv, &sm, &sv, 3), None);
    }

    #[test]
    fn mixup_pool_is_deterministic_and_stays_off_the_corpus() {
        let x = [1.0f32, 0.0, 0.0, 1.0];
        let teacher = |r: &[f32]| Some((vec![f64::from(r[0]), 1.0], vec![0.5, 0.5]));
        let a = mixup_jitter_pool(&x, 2, 2, 2, 0.1, 7, teacher).unwrap();
        let b = mixup_jitter_pool(&x, 2, 2, 2, 0.1, 7, teacher).unwrap();
        assert_eq!(a, b, "the pool is a pure function of its seed");
        assert_eq!(a.rows, 4);
        assert_eq!(a.x.len(), 8);
        assert_eq!(a.source, "mixup+jitter copies=2 jitter_sigma=0.1 seed=7");
        // A zero-jitter, weight-1 mixup at copies=1 would return the corpus; the
        // declared lam ∈ [0.2, 0.8] keeps every row a genuine mixture.
        assert!(
            a.x.chunks(2)
                .all(|r| !(r[1] == 0.0 && r[0] == 1.0) && !(r[0] == 0.0 && r[1] == 1.0))
        );
    }

    #[test]
    fn labeled_partition_keeps_both_target_kinds() {
        let x = [1.0f32, 0.0, 0.0, 1.0];
        let true_y = [10.0f32, -10.0];
        let teacher = |r: &[f32]| Some((vec![f64::from(r[0])], vec![0.25], 0usize));
        let pool = labeled_unlabeled_pool(&x, 2, 1, &true_y, 0.5, teacher).unwrap();
        assert_eq!(pool.rows, 3, "one labelled row plus two teacher rows");
        assert_eq!(pool.labeled, vec![true, false, false]);
        assert_eq!(
            pool.teacher_mean[0], 10.0,
            "the labelled row keeps the true label"
        );
        assert_eq!(pool.source, "labeled/unlabeled labeled_fraction=0.5");
    }

    #[test]
    fn seed_importance_weights_normalise_and_ess_has_its_limits() {
        let w = seed_importance_weights(&[1.0, 1.0, 1.0], 1.0).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((kish_ess(&w).unwrap() - 3.0).abs() < 1e-12);
        // A large common offset must not overflow the softmax.
        let w = seed_importance_weights(&[1e6, 1e6 + 1.0], 1.0).unwrap();
        assert!(w.iter().all(|v| v.is_finite()));
        // Degenerate inputs are refused.
        assert_eq!(seed_importance_weights(&[], 1.0), None);
        assert_eq!(seed_importance_weights(&[1.0], 0.0), None);
        assert_eq!(kish_ess(&[]), None);
    }

    #[test]
    fn temperature_one_reproduces_softmax() {
        let logits = vec![0.4, -1.0, 2.0];
        let p = temperature_probs(&logits, 1.0).unwrap();
        let want = softmax(&logits).unwrap();
        for (a, b) in p.iter().zip(&want) {
            assert!((a - b).abs() < 1e-15);
        }
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Rejected inputs.
        assert_eq!(temperature_probs(&logits, 0.0), None);
        assert_eq!(temperature_probs(&logits, f64::NAN), None);
        assert_eq!(temperature_probs(&[f64::INFINITY], 1.0), None);
    }

    #[test]
    fn temperature_scaling_fixes_an_overconfident_point_fit() {
        // Half the dev rows are confidently wrong ([3,0,0] labelled class 1),
        // where flattening strictly lowers NLL; sharpening is what wins on an
        // all-correct split, which is why a dev split must contain the model's
        // errors.
        let logits = vec![vec![3.0, 0.0, 0.0], vec![3.0, 0.0, 0.0]];
        let labels = vec![0usize, 1];
        let at_one = temperature_nll(&logits, &labels, 1.0).unwrap();
        let (t, nll) = fit_temperature(&logits, &labels).unwrap();
        assert!(t > 1.0, "fitted T {t} should flatten the head");
        assert!(nll < at_one, "fitted NLL {nll} vs {at_one}");
        // An all-correct split is sharpened towards the grid's lower end: the
        // fit is a likelihood optimum, not a calibration guarantee.
        let all_right = vec![vec![3.0, 0.0, 0.0]];
        let (t, _) = fit_temperature(&all_right, &[0usize]).unwrap();
        assert!(t < 1.0, "all-correct dev split sharpens, got T {t}");
        // An already-flat head is not sharpened much: with zero logits every T
        // gives the uniform distribution, so the fit is indifferent.
        let flat = vec![vec![0.0, 0.0, 0.0]];
        let (_, nll) = fit_temperature(&flat, &[1usize]).unwrap();
        assert!((nll - 3.0f64.ln()).abs() < 1e-12);
        // Malformed input is refused rather than clamped.
        assert_eq!(fit_temperature(&logits, &[0usize]), None);
        assert_eq!(fit_temperature(&logits, &[3usize, 0, 0]), None);
    }

    #[test]
    fn importance_weighted_teacher_uses_the_law_of_total_variance() {
        let means = vec![vec![0.0], vec![2.0]];
        let vars = vec![vec![1.0], vec![1.0]];
        let (m, v) = importance_weighted_teacher(&means, &vars, &[0.5, 0.5]).unwrap();
        assert!((m[0] - 1.0).abs() < 1e-15);
        // ½(1+0) + ½(1+4) − 1² = 3 − 1 = 2, not the average spread 1.
        assert!((v[0] - 2.0).abs() < 1e-15);
    }
}
