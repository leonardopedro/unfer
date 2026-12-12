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
//! a diagonal model cannot represent.  [`JointScaleShapeHead`] is the same shape
//! on top of a predicted scale, with one closed-form calibration, because §R15.7
//! found the scale — not the correlation — to be the binding error.

use crate::ensemble_diag::kl_divergence;
use nalgebra::{DMatrix, DVector};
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

/// How members are combined into the ensemble predictive.
///
/// Exactly one variant is active in `pcnl/RESEARCH_PLAN.md` (2026-12-11d): the
/// equal-weight mean of member *probabilities*. Logit averaging/pooling and the
/// exponential, Wilks and inverse-entropy rules exist below as names only so a
/// reader can reject them by name; [`CombinationRule::from_label`] refuses every
/// one of them. They are paused — in no grid, comparator or gate — and may return
/// only by an explicit plan amendment predeclaring a gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombinationRule {
    /// $p_\text{prior}(y\mid x)=\frac1M\sum_k p_k(y\mid x)$, each member at $1/M$.
    EqualProbability,
}

impl CombinationRule {
    pub fn label(self) -> &'static str {
        match self {
            Self::EqualProbability => "equal-probability",
        }
    }

    /// The recorded label for a paused rule, for error messages and logs.
    pub const PAUSED_LABELS: &'static [&'static str] = &[
        "logit-weighted",
        "logit-averaged",
        "logit-pooled",
        "exponential",
        "wilks",
        "inverse-entropy",
    ];

    pub fn from_label(s: &str) -> Result<Self, String> {
        match s {
            "equal-probability" | "equal" => Ok(Self::EqualProbability),
            paused if Self::PAUSED_LABELS.contains(&paused) => Err(format!(
                "combination rule {paused:?} is paused in RESEARCH_PLAN.md (2026-12-11d); \
                 the ensemble predictive is the equal-weight probability mean"
            )),
            other => Err(format!("unknown combination rule {other:?}")),
        }
    }
}

/// Stage 2 of `pcnl/RESEARCH_PLAN.md` — the record of how the prior predictive
/// $p_\text{prior}$ was formed from the member ensemble.
///
/// The rule is fixed by construction: members are temperature-calibrated
/// individually (`temperatures`, fitted on a calibration split only and clipped
/// to $[0.5,5]$), turned into probability distributions, and averaged with
/// weight $1/M$ each — the ensemble read as a statistical sample. Logits are
/// never averaged across members and no member is weighted by fit, entropy or
/// any other score. The mean is then smoothed,
/// $p\leftarrow(1-\epsilon)p+\epsilon/|\mathcal{Y}|$.
///
/// `identity()` is the checkable half (same pattern as
/// [`crate::manifest::DistillManifest`]): it changes whenever the base, member
/// seeds, count, temperatures, $\epsilon$ or combination rule changes, so a
/// student distilled from a different prior cannot present as a replay.
#[derive(Clone, Debug, PartialEq)]
pub struct EnsemblePrior {
    base_id: String,
    member_seeds: Vec<u64>,
    epsilon: f64,
    temperatures: Vec<f64>,
    combination: CombinationRule,
}

impl EnsemblePrior {
    /// Temperature clip of Stage 2 item 1: fitted grid points outside
    /// $[0.5, 5]$ are clipped, never silently used raw.
    pub const TEMP_MIN: f64 = 0.5;
    pub const TEMP_MAX: f64 = 5.0;

    pub fn new(
        base_id: impl Into<String>,
        member_seeds: Vec<u64>,
        epsilon: f64,
    ) -> Result<Self, String> {
        if member_seeds.is_empty() {
            return Err("distill: an EnsemblePrior needs at least one member seed".into());
        }
        if !epsilon.is_finite() || !(0.0..1.0).contains(&epsilon) {
            return Err(format!(
                "distill: epsilon {epsilon} outside [0, 1); 1 would erase the predictive"
            ));
        }
        let m = member_seeds.len();
        Ok(Self {
            base_id: base_id.into(),
            member_seeds,
            epsilon,
            temperatures: vec![1.0; m],
            combination: CombinationRule::EqualProbability,
        })
    }

    pub fn base_id(&self) -> &str {
        &self.base_id
    }

    pub fn member_seeds(&self) -> &[u64] {
        &self.member_seeds
    }

    pub fn m(&self) -> usize {
        self.member_seeds.len()
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn temperatures(&self) -> &[f64] {
        &self.temperatures
    }

    pub fn combination(&self) -> CombinationRule {
        self.combination
    }

    /// Fit each member's temperature on calibration rows only
    /// (`member_cal_logits[m][row][class]`), via [`fit_temperature`], clipped to
    /// $[0.5, 5]$. Test rows must never enter here (plan §5).
    pub fn fit_temperatures(
        &mut self,
        member_cal_logits: &[Vec<Vec<f64>>],
        labels: &[usize],
    ) -> Result<(), String> {
        if member_cal_logits.len() != self.m() {
            return Err(format!(
                "distill: {} members but {} calibration logit sets",
                self.m(),
                member_cal_logits.len()
            ));
        }
        let mut fitted = Vec::with_capacity(self.m());
        for logits in member_cal_logits {
            let (t, _) = fit_temperature(logits, labels)
                .ok_or("distill: temperature fit failed on a member's calibration rows")?;
            fitted.push(t.clamp(Self::TEMP_MIN, Self::TEMP_MAX));
        }
        self.temperatures = fitted;
        Ok(())
    }

    /// Set temperatures directly (e.g. the uncalibrated control $T\equiv1$, or a
    /// refit after quantization — Stage 2b item 8, where a refit is mandatory).
    pub fn set_temperatures(&mut self, temperatures: Vec<f64>) -> Result<(), String> {
        if temperatures.len() != self.m() {
            return Err(format!(
                "distill: {} members but {} temperatures",
                self.m(),
                temperatures.len()
            ));
        }
        if temperatures.iter().any(|t| !t.is_finite() || *t <= 0.0) {
            return Err("distill: temperatures must be finite and positive".into());
        }
        self.temperatures = temperatures;
        Ok(())
    }

    /// $(1-\epsilon)p + \epsilon/|\mathcal{Y}|$; identity at $\epsilon=0$.
    pub fn smooth(&self, p: &[f64]) -> Vec<f64> {
        let k = p.len() as f64;
        p.iter()
            .map(|v| (1.0 - self.epsilon) * v + self.epsilon / k)
            .collect()
    }

    /// The prior predictive from member **probabilities**: equal-weight mean,
    /// then smoothing. Each row must be a distribution (non-negative, summing
    /// to 1); a member supplying logits instead is a caller bug, caught here
    /// rather than averaged.
    pub fn predictive_from_probs(&self, member_probs: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        if member_probs.len() != self.m() {
            return Err(format!(
                "distill: {} members but {} probability rows supplied",
                self.m(),
                member_probs.len()
            ));
        }
        for p in member_probs {
            let sum: f64 = p.iter().sum();
            if !sum.is_finite() || (sum - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "distill: member row sums to {sum}, not a probability distribution"
                ));
            }
        }
        Ok(self.smooth(&ensemble_probs(member_probs)?))
    }

    /// The prior predictive from member **logits**: each member is calibrated
    /// by its own $T_k$ into a probability distribution first
    /// ($p_k=\mathrm{softmax}(z_k/T_k)$), and only then are the probabilities
    /// averaged with equal weight. Logits themselves are never pooled.
    pub fn predictive_from_logits(&self, member_logits: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        if member_logits.len() != self.m() {
            return Err(format!(
                "distill: {} members but {} logit rows supplied",
                self.m(),
                member_logits.len()
            ));
        }
        let mut probs = Vec::with_capacity(self.m());
        for (z, &t) in member_logits.iter().zip(&self.temperatures) {
            probs.push(
                temperature_probs(z, t).ok_or("distill: a member's logits cannot be calibrated")?,
            );
        }
        self.predictive_from_probs(&probs)
    }

    /// FNV-1a over the full provenance record (base, seeds, $\epsilon$,
    /// temperatures, combination rule).
    pub fn identity(&self) -> u64 {
        use crate::manifest::Fnv;
        let mut h = Fnv::new();
        h.write(b"pcnl/ensemble-prior/v1");
        h.write(self.base_id.as_bytes());
        h.write(&[0xff]);
        for s in &self.member_seeds {
            h.write(&s.to_le_bytes());
        }
        h.write(&self.epsilon.to_bits().to_le_bytes());
        for t in &self.temperatures {
            h.write(&t.to_bits().to_le_bytes());
        }
        h.write(self.combination.label().as_bytes());
        h.finish()
    }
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
    if q == 0 || mean_student.len() != q || cov_teacher.len() != q * q || cov_student.len() != q * q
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
            // NaN or non-positive trace: nothing to normalise (see the
            // neg_cmp_op_on_partial_ord note on the between-variance weights).
            if tr.is_nan() || tr <= 0.0 {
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

/// The **joint** head `R15.7` Finding 2 asks for: a row's own scales come from
/// the deployed `x`-conditioned variance model (as the `gauss-kl` student
/// already predicts them), the correlation shape is one shared factor, and a
/// single global calibration `c` corrects the level, so
///
/// ```text
/// Σ_row = c² · D_s (B Bᵀ + floor·I) D_s.
/// ```
///
/// Splitting it this way is what separates the two errors §R15.7 measured: the
/// marginal head's *scale* is `~4×` too small while its correlation is absent,
/// so a shape on top of the wrong level cannot help and a level on top of no
/// shape can.  With `Σ_row` fixed up to `c`, the KL to a row's member covariance
/// is `½(c⁻² a_row + q ln c² + const)` with `a_row = tr(Σ_row⁻¹ Σ_target)`, and
/// summing over rows gives the closed-form minimiser
/// `c² = Σ_r a_row / (n·q)` — one calibration, fitted where it is used, not a
/// per-row oracle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointScaleShapeHead {
    q: usize,
    shape: SharedStateHead,
    /// The global scale `c` (`√` of the fitted `c²`).
    scale: f64,
}

impl JointScaleShapeHead {
    /// Fit the shape from member draws and the calibration from the rows'
    /// predicted variances.  `predicted_variance[r][c]` is the deployed model's
    /// variance at row `r`, coordinate `c` — a *model* output, so a caller that
    /// wants an honest estimate must fit on rows it does not score.
    pub fn fit(
        rows: &[Vec<Vec<f64>>],
        predicted_variance: &[Vec<f64>],
        rank: usize,
        floor: f64,
    ) -> Result<Self, String> {
        if rows.is_empty() || rows.len() != predicted_variance.len() {
            return Err("distill: joint head needs one predicted variance per row".into());
        }
        let q = rows[0][0].len();
        let shape = SharedStateHead::fit_from_members(rows, rank, floor)?;
        let mut acc = 0.0;
        for (draws, var) in rows.iter().zip(predicted_variance) {
            if var.len() != q || var.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                return Err("distill: joint head variance must be positive and match q".into());
            }
            let scales: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
            let cov = DMatrix::from_row_slice(q, q, &shape.covariance(&scales)?);
            let target = DMatrix::from_row_slice(q, q, &member_covariance(draws)?);
            let chol = cov
                .cholesky()
                .ok_or("distill: joint head covariance is not positive definite")?;
            let solved = chol.solve(&target);
            acc += (0..q).map(|i| solved[(i, i)]).sum::<f64>();
        }
        let n = rows.len() as f64;
        let c2 = acc / (n * q as f64);
        if !(c2.is_finite() && c2 > 0.0) {
            return Err("distill: joint-head calibration is not finite and positive".into());
        }
        Ok(Self {
            q,
            shape,
            scale: c2.sqrt(),
        })
    }

    pub fn q(&self) -> usize {
        self.q
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn shape(&self) -> &SharedStateHead {
        &self.shape
    }

    /// `c² · D_s (B Bᵀ + floor·I) D_s` for one row's scales.
    pub fn covariance(&self, scales: &[f64]) -> Result<Vec<f64>, String> {
        let mut cov = self.shape.covariance(scales)?;
        for v in cov.iter_mut() {
            *v *= self.scale * self.scale;
        }
        Ok(cov)
    }

    /// `KL(N(0, Σ_target) ‖ N(0, Σ_row))`, the same covariance-only comparison
    /// [`SharedStateHead::kl_to_covariance`] makes.
    pub fn kl_to_covariance(&self, scales: &[f64], target_cov: &[f64]) -> Result<f64, String> {
        let cov = self.covariance(scales)?;
        let zero = vec![0.0; self.q];
        gaussian_kl_dense(&zero, target_cov, &zero, &cov)
    }
}

/// The **per-row** scale variant `R15.7c`'s residual error asks for: the joint
/// head above fits one global calibration `c`, and the where-used run measured
/// that calibration near one (`0.98–1.22`) while the dense KL stayed `6–7%` of
/// the way to the oracle-scale ceiling — so the surviving error is *relative*,
/// which a single multiplier cannot represent.  Here the level is a log-linear
/// function of the row's own deployed variance prediction,
///
/// ```text
/// log c_r² = w₀ + Σ_c w_c · log v_c(x),        Σ_row = c_r² · D_s(B Bᵀ + floor·I)D_s,
/// ```
///
/// `w` is a plain least-squares fit to the rows' KL-optimal per-row calibration
/// `c_r² = tr(Σ_row⁻¹Σ_target)/q` (the [`JointScaleShapeHead`] closed form, per
/// row instead of summed), so the head is *fitted* where it is scored and its
/// inputs are the deployed model's outputs.  `w_c = 0` for every `c` and
/// `w₀ = ln c²` recovers the global joint head exactly, which is what makes the
/// two arms comparable.
///
/// A least-squares extrapolation can leave the calibrated range, so the exponent
/// is clipped to `c² ∈ [1e-4, 1e4]`: outside that the head is reporting that the
/// deployed variance is wrong by more than two decades, which no calibration
/// factor should paper over.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerRowScaleHead {
    q: usize,
    shape: SharedStateHead,
    /// `q + 1` coefficients: intercept then one per log coordinate variance.
    weights: Vec<f64>,
}

impl PerRowScaleHead {
    /// Fit the shared shape and the log-linear scale map.  `predicted_variance`
    /// is the deployed model's variance per row, coordinate `c` — the same input
    /// [`JointScaleShapeHead::fit`] takes, so the two arms share their features
    /// and differ only in the number of calibration parameters.
    pub fn fit(
        rows: &[Vec<Vec<f64>>],
        predicted_variance: &[Vec<f64>],
        rank: usize,
        floor: f64,
    ) -> Result<Self, String> {
        if rows.is_empty() || rows.len() != predicted_variance.len() {
            return Err("distill: per-row head needs one predicted variance per row".into());
        }
        let q = rows[0][0].len();
        let shape = SharedStateHead::fit_from_members(rows, rank, floor)?;
        let n = rows.len();
        let d = q + 1;
        let mut design = DMatrix::zeros(n, d);
        let mut response = DVector::zeros(n);
        let mut usable = 0usize;
        for (draws, var) in rows.iter().zip(predicted_variance) {
            if var.len() != q || var.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                return Err("distill: per-row head variance must be positive and match q".into());
            }
            let scales: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
            let cov = DMatrix::from_row_slice(q, q, &shape.covariance(&scales)?);
            let target = DMatrix::from_row_slice(q, q, &member_covariance(draws)?);
            let chol = cov
                .cholesky()
                .ok_or("distill: per-row head covariance is not positive definite")?;
            let solved = chol.solve(&target);
            let trace: f64 = (0..q).map(|i| solved[(i, i)]).sum();
            let c2 = trace / q as f64;
            if !(c2.is_finite() && c2 > 0.0) {
                return Err("distill: per-row head calibration is not finite and positive".into());
            }
            design[(usable, 0)] = 1.0;
            for c in 0..q {
                design[(usable, c + 1)] = var[c].ln();
            }
            response[usable] = c2.ln();
            usable += 1;
        }
        if usable == 0 {
            return Err("distill: per-row head has no usable rows".into());
        }
        let design = design.rows(0, usable).into_owned();
        let response = response.rows(0, usable).into_owned();
        // `SVD` rather than the normal equations: the log-variance columns are
        // strongly collinear when a row's coordinates move together, and the
        // truncated solve reports that instead of amplifying rounding.
        let w = design
            .clone()
            .svd(true, true)
            .solve(&response, 1e-10)
            .map_err(|_| "distill: per-row head least squares failed".to_string())?;
        if w.iter().any(|v| !v.is_finite()) {
            return Err("distill: per-row head coefficients are not finite".into());
        }
        Ok(Self {
            q,
            shape,
            weights: w.iter().copied().collect(),
        })
    }

    pub fn q(&self) -> usize {
        self.q
    }

    /// Intercept then one coefficient per log coordinate variance.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn shape(&self) -> &SharedStateHead {
        &self.shape
    }

    /// `c_r² = exp(w·[1, log v])`, clipped to `[1e-4, 1e4]`.
    pub fn scale_sq(&self, variance: &[f64]) -> Result<f64, String> {
        if variance.len() != self.q || variance.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("distill: per-row head variance must be positive and match q".into());
        }
        let mut e = self.weights[0];
        for (c, v) in variance.iter().enumerate() {
            e += self.weights[c + 1] * v.ln();
        }
        let e = e.clamp(-9.210_340_319_177_246, 9.210_340_319_177_246);
        Ok(e.exp())
    }

    /// `c_r² · D_s (B Bᵀ + floor·I) D_s` for one row's predicted variances.
    pub fn covariance(&self, variance: &[f64]) -> Result<Vec<f64>, String> {
        let c2 = self.scale_sq(variance)?;
        let scales: Vec<f64> = variance.iter().map(|v| v.sqrt()).collect();
        let mut cov = self.shape.covariance(&scales)?;
        for v in cov.iter_mut() {
            *v *= c2;
        }
        Ok(cov)
    }

    /// `KL(N(0, Σ_target) ‖ N(0, Σ_row))`, the covariance-only comparison the
    /// other two heads report.
    pub fn kl_to_covariance(&self, variance: &[f64], target_cov: &[f64]) -> Result<f64, String> {
        let cov = self.covariance(variance)?;
        let zero = vec![0.0; self.q];
        gaussian_kl_dense(&zero, target_cov, &zero, &cov)
    }
}

// ---------------------------------------------------------------------------
// R15.8 — Wilks-weighted claim-and-vote combination of the member outputs.
// ---------------------------------------------------------------------------

/// Regularised upper incomplete gamma `Q(a, x) = Γ(a, x)/Γ(a)`, the tail the
/// `χ²_k` survival function needs (`Q(k/2, x/2)`).  Series below `x < a + 1`,
/// continued fraction above, both to `1e-14`.
pub fn gamma_q(a: f64, x: f64) -> Result<f64, String> {
    if !(a.is_finite() && a > 0.0) || !x.is_finite() || x < 0.0 {
        return Err("distill: gamma_q needs a > 0 and x >= 0".into());
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    // ln Γ(a) by Lanczos (g = 7, n = 9), enough for the weights below.
    let ln_gamma = |a: f64| -> f64 {
        const C: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        let z = a - 1.0;
        let mut series = C[0];
        for (i, c) in C.iter().enumerate().skip(1) {
            series += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + series.ln()
    };
    let gln = ln_gamma(a);
    if x < a + 1.0 {
        // Series for P(a, x), then Q = 1 − P.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - gln).exp();
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        // Lentz continued fraction for Q(a, x) directly.
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        Ok(((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0))
    }
}

/// Member probabilities from Wilks' theorem applied to the optimised penalty:
/// `2(Φ_m − Φ_min) ~ χ²_k`, so `p_m = Q(k/2, Φ_m − Φ_min)` and the weights sum to
/// one.  `k = 1` is the one-constraint reading; `k` at the parameter count makes
/// every `p_m ≈ 1`, which is the degenerate uniform limit and is worth measuring.
pub fn wilks_weights(penalties: &[f64], k: usize) -> Result<Vec<f64>, String> {
    if penalties.is_empty() || k == 0 {
        return Err("distill: wilks weights need penalties and k > 0".into());
    }
    if penalties.iter().any(|p| !p.is_finite()) {
        return Err("distill: wilks penalties must be finite".into());
    }
    let min = penalties.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut p = Vec::with_capacity(penalties.len());
    for &phi in penalties {
        let delta = (phi - min).max(0.0);
        p.push(gamma_q(k as f64 / 2.0, delta)?);
    }
    let total: f64 = p.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return Err("distill: wilks weights are all zero".into());
    }
    Ok(p.into_iter().map(|v| v / total).collect())
}

/// What one call to [`claim_vote`] produced.
#[derive(Clone, Debug, PartialEq)]
pub struct VoteOutcome {
    /// Vote-mass-weighted mean of the claims.
    pub mean: Vec<f64>,
    /// The claims that survived the rounds.
    pub claims: Vec<Vec<f64>>,
    /// Vote mass per claim, same order as `claims`.
    pub mass: Vec<f64>,
    /// Combination weight per claim, normalised to one.  Equals `mass` when the
    /// between-member variance term is off.
    pub share: Vec<f64>,
    /// Models that voted rather than creating a claim in the final round.
    pub votes: usize,
}

/// Two-round claim-and-vote combination of `M` member outputs.
///
/// Round 1 walks a random order and each member either joins the nearest claim
/// inside `radius` or proposes its own output as a new claim, so the proposal
/// set exists after one pass.  Round 2 re-walks a second random order with every
/// claim visible — the guarantee the rule is named for, that each member sees all
/// proposed outputs at least once before its vote counts — and only round-2 votes
/// carry mass.  A member whose own output is outside `radius` of every claim
/// creates a claim in round 2 as well, so the rule can never force agreement.
/// `weights` are the members' probabilities (see [`wilks_weights`]).
/// `radius` is in output units and is normally a declared multiple of the row's
/// member spread; nothing here estimates it.
pub fn claim_vote(
    preds: &[Vec<f64>],
    weights: &[f64],
    radius: f64,
    rounds: usize,
    seed: u64,
) -> Result<VoteOutcome, String> {
    claim_vote_core(preds, weights, radius, rounds, seed, None)
}

/// [`claim_vote`] with a **between-member variance** term in the combination.
///
/// The mass-weighted rule above already knows how many votes a claim holds but
/// not how tightly those voters agree: two claims can hold the same mass while
/// one is a tight cluster and the other a loose coalition at the edge of the
/// radius.  Each claim's *between-member variance* is the weighted mean squared
/// distance of its own voters from the claim position,
///
/// ```text
/// b_c = Σ_{i∈V_c} (w_i/mass_c) ‖x_i − x_c‖²,
/// ```
/// and it is normalised by `s²`, the row's total member variance about its mean,
/// so the term is a fraction of the spread the radius is already a multiple of.
/// The combination then weights each claim by
///
/// ```text
/// W_c = mass_c / (damping + b_c/s²),
/// ```
/// so a claim whose voters sit exactly on it keeps full weight and one whose
/// voters are spread across the full spread is divided by `1 + damping` at most.
/// `damping` is a declared noise floor in units of `s²`: it keeps a claim with a
/// single voter (`b_c = 0` exactly, which otherwise has infinite precision) from
/// dominating, and `damping → ∞` recovers [`claim_vote`] exactly, which is the
/// control arm.
pub fn claim_vote_with_between_variance(
    preds: &[Vec<f64>],
    weights: &[f64],
    radius: f64,
    rounds: usize,
    seed: u64,
    damping: f64,
) -> Result<VoteOutcome, String> {
    if !(damping.is_finite() && damping > 0.0) {
        return Err("distill: the between-variance damping must be finite and positive".into());
    }
    claim_vote_core(preds, weights, radius, rounds, seed, Some(damping))
}

fn claim_vote_core(
    preds: &[Vec<f64>],
    weights: &[f64],
    radius: f64,
    rounds: usize,
    seed: u64,
    damping: Option<f64>,
) -> Result<VoteOutcome, String> {
    let m = preds.len();
    if m == 0 {
        return Err("distill: claim_vote needs members".into());
    }
    let q = preds[0].len();
    if q == 0 || preds.iter().any(|p| p.len() != q) {
        return Err("distill: member outputs differ in dimension".into());
    }
    if weights.len() != m {
        return Err("distill: one weight per member is required".into());
    }
    if preds.iter().flatten().any(|v| !v.is_finite()) {
        return Err("distill: member outputs must be finite".into());
    }
    if !(radius.is_finite() && radius >= 0.0) {
        return Err("distill: the agreement radius must be finite and >= 0".into());
    }
    if rounds == 0 {
        return Err("distill: claim_vote needs at least one round".into());
    }
    let mut claims: Vec<Vec<f64>> = Vec::new();
    let mut state = seed | 1;
    let mut order: Vec<usize> = (0..m).collect();
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let mut assign: Vec<usize> = vec![usize::MAX; m];
    let mut votes = 0usize;
    for round in 1..=rounds {
        // Fisher–Yates, so each round is a different random order.
        for i in (1..m).rev() {
            let j = (next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        assign = vec![usize::MAX; m];
        votes = 0;
        for &i in &order {
            let mut best = usize::MAX;
            let mut best_d = f64::INFINITY;
            for (c, claim) in claims.iter().enumerate() {
                let d = preds[i]
                    .iter()
                    .zip(claim)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            if best != usize::MAX && best_d <= radius {
                assign[i] = best;
                if round == rounds {
                    votes += 1;
                }
            } else {
                // Not close enough to any claim: propose this output.
                claims.push(preds[i].clone());
                assign[i] = claims.len() - 1;
            }
        }
    }
    let mut mass = vec![0.0f64; claims.len()];
    for (i, &c) in assign.iter().enumerate() {
        if c != usize::MAX {
            mass[c] += weights[i];
        }
    }
    let total: f64 = mass.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return Err("distill: no vote mass was assigned".into());
    }
    let mut share: Vec<f64> = mass.iter().map(|m| m / total).collect();
    if let Some(damping) = damping {
        // The row's total member variance about its mean, per coordinate — the
        // scale the between-claim term is expressed in.
        let mut centre = vec![0.0; q];
        for p in preds {
            for c in 0..q {
                centre[c] += p[c] / m as f64;
            }
        }
        let spread_sq: f64 = preds
            .iter()
            .map(|p| {
                p.iter()
                    .zip(&centre)
                    .map(|(v, c)| (v - c) * (v - c))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (m * q) as f64;
        // Within-claim variance: the weighted mean squared distance of a claim's
        // own voters from that claim's weighted centroid (not from the claim
        // position, which is one voter's output and so sits at an extreme).
        let mut between = vec![0.0f64; claims.len()];
        for c in 0..claims.len() {
            if mass[c] <= 0.0 {
                continue;
            }
            let mut centroid = vec![0.0; q];
            for (i, &a) in assign.iter().enumerate() {
                if a != c {
                    continue;
                }
                for k in 0..q {
                    centroid[k] += weights[i] / mass[c] * preds[i][k];
                }
            }
            for (i, &a) in assign.iter().enumerate() {
                if a != c {
                    continue;
                }
                let d2: f64 = preds[i]
                    .iter()
                    .zip(&centroid)
                    .map(|(v, m)| (v - m) * (v - m))
                    .sum();
                between[c] += weights[i] / mass[c] * d2;
            }
        }
        let floor = if spread_sq > 0.0 { spread_sq } else { 1.0 };
        let raw: Vec<f64> = mass
            .iter()
            .zip(&between)
            .map(|(m, b)| m / (damping + b / floor))
            .collect();
        let raw_total: f64 = raw.iter().sum();
        // Not `!(raw_total > 0.0)`: clippy's neg_cmp_op_on_partial_ord reads a
        // negated comparison on f64 as a likely NaN oversight. This one is
        // intended — a NaN or non-positive total leaves nothing to share — so
        // the two cases are both spelled out.
        if raw_total.is_nan() || raw_total <= 0.0 {
            return Err("distill: the between-variance weights are all zero".into());
        }
        share = raw.iter().map(|v| v / raw_total).collect();
    }
    let mut mean = vec![0.0; q];
    for (c, claim) in claims.iter().enumerate() {
        for (a, b) in mean.iter_mut().zip(claim) {
            *a += share[c] * b;
        }
    }
    Ok(VoteOutcome {
        mean,
        claims,
        mass,
        share,
        votes,
    })
}

/// What one call to [`soft_vote`] or [`answer_vote`] produced.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftVoteOutcome {
    /// The combined distribution over the proposals, `q = Σ_m p_m q_m`.
    pub q: Vec<f64>,
    /// Normalised member weights `p_m`, from [`wilks_weights`].
    pub weights: Vec<f64>,
    /// The proposal `q` puts the most mass on.
    pub argmax: usize,
    /// The `q`-weighted mean of the proposal positions, `Σ_c q_c x_c`.
    pub mean: Vec<f64>,
    /// Shannon entropy of `q`, in nats.
    pub entropy: f64,
    /// `max_c q_c`.
    pub top: f64,
}

fn soft_vote_outcome(
    q: Vec<f64>,
    weights: Vec<f64>,
    positions: &[Vec<f64>],
) -> Result<SoftVoteOutcome, String> {
    let dim = positions[0].len();
    let mut mean = vec![0.0; dim];
    for (c, x) in positions.iter().enumerate() {
        for (a, b) in mean.iter_mut().zip(x) {
            *a += q[c] * b;
        }
    }
    let argmax = (0..q.len())
        .max_by(|&a, &b| q[a].partial_cmp(&q[b]).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0);
    let entropy = -q
        .iter()
        .filter(|v| **v > 0.0)
        .map(|v| v * v.ln())
        .sum::<f64>();
    let top = q.iter().cloned().fold(0.0, f64::max);
    Ok(SoftVoteOutcome {
        q,
        weights,
        argmax,
        mean,
        entropy,
        top,
    })
}

fn check_soft_vote_inputs(
    scores: &[Vec<f64>],
    positions: &[Vec<f64>],
    penalties: &[f64],
) -> Result<usize, String> {
    let k = scores.len();
    if k == 0 {
        return Err("distill: soft_vote needs proposals".into());
    }
    if scores.iter().any(|row| row.len() != k) {
        return Err("distill: soft_vote needs a square K x K score matrix".into());
    }
    if positions.len() != k {
        return Err("distill: one position per proposal is required".into());
    }
    let dim = positions[0].len();
    if dim == 0 || positions.iter().any(|p| p.len() != dim) {
        return Err("distill: proposal positions differ in dimension".into());
    }
    if positions.iter().flatten().any(|v| !v.is_finite())
        || scores.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("distill: score-matrix entries must be finite".into());
    }
    if penalties.len() != k {
        return Err("distill: one penalty per member is required".into());
    }
    Ok(dim)
}

/// The plain answer vote: every member puts all of its weight on the single
/// proposal it scores best, and the proposals collect `q_c = Σ_{m: argmin = c} p_m`.
///
/// This is the `T → 0` limit of [`soft_vote`] with `scores[m][c]` the member's
/// penalty at proposal `c`, and it is the control the soft arm is measured
/// against: the difference between the two is exactly what scoring every answer
/// — instead of only choosing one — buys.
pub fn answer_vote(
    scores: &[Vec<f64>],
    positions: &[Vec<f64>],
    penalties: &[f64],
    k: usize,
) -> Result<SoftVoteOutcome, String> {
    check_soft_vote_inputs(scores, positions, penalties)?;
    let weights = wilks_weights(penalties, k)?;
    let mut q = vec![0.0f64; scores.len()];
    for (m, row) in scores.iter().enumerate() {
        let mut best = 0usize;
        for (c, v) in row.iter().enumerate() {
            if *v < row[best] {
                best = c;
            }
        }
        q[best] += weights[m];
    }
    let total: f64 = q.iter().sum();
    for v in q.iter_mut() {
        *v /= total;
    }
    soft_vote_outcome(q, weights, positions)
}

/// The all-see-all two-round probability vote (§R15.8b): every member returns a
/// distribution over **all** proposals, and the combination is the weighted
/// mixture of those distributions.
///
/// `scores[m][c]` is member `m`'s penalty at proposal `c` (zero at its own
/// answer in the usual case), and each row becomes
///
/// ```text
/// q_m(c) ∝ exp(−scores[m][c] / (2 σ²)),   σ² = temperature · spread²,
/// ```
///
/// with `spread²` the proposals' mean squared distance from their centroid per
/// coordinate, so `temperature` is scale-free: one proposal spread is one unit.
/// The member weights are the Wilks survival weights of `penalties` at `k`
/// degrees of freedom, the same [`wilks_weights`] the claim rule uses, and the
/// returned `q = Σ_m p_m q_m` is the combined distribution.  An all-identical
/// proposal set (zero spread) combines uniformly, which is the same answer the
/// zero-distance scores give; `temperature` must be finite and positive, and
/// [`answer_vote`] is the declared `T → 0` control.
pub fn soft_vote(
    scores: &[Vec<f64>],
    positions: &[Vec<f64>],
    penalties: &[f64],
    k: usize,
    temperature: f64,
) -> Result<SoftVoteOutcome, String> {
    let dim = check_soft_vote_inputs(scores, positions, penalties)?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err("distill: the soft-vote temperature must be finite and positive".into());
    }
    let weights = wilks_weights(penalties, k)?;
    let m = scores.len();
    let mut centre = vec![0.0; dim];
    for p in positions {
        for (a, b) in centre.iter_mut().zip(p) {
            *a += b / m as f64;
        }
    }
    let spread_sq = positions
        .iter()
        .map(|p| {
            p.iter()
                .zip(&centre)
                .map(|(v, c)| (v - c) * (v - c))
                .sum::<f64>()
        })
        .sum::<f64>()
        / (m * dim) as f64;
    let sigma_sq = temperature * spread_sq;
    let mut q = vec![0.0f64; m];
    if sigma_sq.is_nan() || sigma_sq <= 0.0 {
        for v in q.iter_mut() {
            *v = 1.0 / m as f64;
        }
        return soft_vote_outcome(q, weights, positions);
    }
    for (row, &p) in scores.iter().zip(&weights) {
        let min = row.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut z = 0.0f64;
        let mut soft = Vec::with_capacity(m);
        for &s in row {
            let v = (-(s - min) / (2.0 * sigma_sq)).exp();
            z += v;
            soft.push(v);
        }
        for (c, v) in soft.into_iter().enumerate() {
            q[c] += p * v / z;
        }
    }
    let total: f64 = q.iter().sum();
    for v in q.iter_mut() {
        *v /= total;
    }
    soft_vote_outcome(q, weights, positions)
}

#[cfg(test)]
mod r15_tests {
    use super::*;

    #[test]
    fn chi_square_survival_matches_closed_forms() {
        // Q(1, x) = e^{-x}, Q(2, x) = e^{-x}(1 + x), Q(1/2, x) = erfc(√x).
        assert!((gamma_q(1.0, 2.0).unwrap() - (-2.0f64).exp()).abs() < 1e-13);
        assert!((gamma_q(2.0, 2.0).unwrap() - 3.0 * (-2.0f64).exp()).abs() < 1e-13);
        let erfc = |x: f64| 1.0 - erf(x);
        assert!((gamma_q(0.5, 1.5).unwrap() - erfc(1.5f64.sqrt())).abs() < 1e-12);
        // χ²₂ median: Q(1, ln 2) = ½.
        assert!((gamma_q(1.0, 2.0f64.ln()).unwrap() - 0.5).abs() < 1e-12);
        assert!((gamma_q(3.0, 0.0).unwrap() - 1.0).abs() < 1e-15);
        assert!(gamma_q(0.0, 1.0).is_err());
        assert!(gamma_q(1.0, -1.0).is_err());
    }

    fn erf(x: f64) -> f64 {
        // Series/continued-fraction-free test helper: integrate nothing, use the
        // tanh approximation's inverse? No — use a 60-term power series, ample
        // for |x| <= 1.3.
        let mut sum = 0.0;
        let mut term = x;
        let mut n = 0usize;
        loop {
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-18 || n > 60 {
                break;
            }
            n += 1;
            term *= -x * x / n as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    }

    #[test]
    fn wilks_weights_are_monotone_and_normalised() {
        let w = wilks_weights(&[0.0, 0.05, 0.2], 1).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(w[0] > w[1] && w[1] > w[2], "{w:?}");
        // Identical penalties: uniform.
        let w = wilks_weights(&[0.3, 0.3, 0.3], 2).unwrap();
        for v in &w {
            assert!((v - 1.0 / 3.0).abs() < 1e-12);
        }
        // A large k pushes every weight to uniform, which is the degenerate
        // limit the campaign measures rather than assumes.
        let w = wilks_weights(&[0.0, 0.2], 57_378).unwrap();
        assert!((w[0] - 0.5).abs() < 1e-6, "{w:?}");
        assert!(wilks_weights(&[0.0], 0).is_err());
        assert!(wilks_weights(&[f64::NAN], 1).is_err());
    }

    #[test]
    fn per_row_head_recovers_a_known_log_linear_scale_map() {
        // `q = 1`, so the shared shape is the scalar `1` and the head's model
        // variance is exactly its input `v`; a target member covariance of
        // `c²v` then makes the KL-optimal per-row calibration exactly `c²`.
        // Three points on a line in `(ln v, ln c²)` are fitted exactly by the
        // two-coefficient log-linear map.
        let mut rows = Vec::new();
        let mut variances = Vec::new();
        let mut targets = Vec::new();
        for v in [0.6f64, 0.9, 1.4, 2.0, 2.7] {
            let c2 = (0.2 + 0.5 * v.ln()).exp();
            let c = (c2 * v).sqrt();
            // `[-1, 0, 1]` has unit sample variance, so the member covariance is
            // exactly `c²` in one dimension.
            rows.push(vec![vec![-c], vec![0.0], vec![c]]);
            variances.push(vec![v]);
            targets.push(c2);
        }
        let head = PerRowScaleHead::fit(&rows, &variances, 1, 0.0).unwrap();
        for (r, var) in variances.iter().enumerate() {
            let got = head.scale_sq(var).unwrap();
            assert!(
                (got / targets[r] - 1.0).abs() < 1e-9,
                "row {r}: c² = {got} vs {}",
                targets[r]
            );
        }
        // The identifiable coefficients: slope on `ln v` and the intercept.
        assert!(
            (head.weights()[1] - 0.5).abs() < 1e-9,
            "{:?}",
            head.weights()
        );
        assert!(
            (head.weights()[0] - 0.2).abs() < 1e-9,
            "{:?}",
            head.weights()
        );
        // One global calibration cannot represent the map: its single `c²` is the
        // arithmetic mean and misses the smallest row by ~30%.
        let joint = JointScaleShapeHead::fit(&rows, &variances, 1, 0.0).unwrap();
        let worst = (0..5)
            .map(|r| (joint.scale() * joint.scale() / targets[r] - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(
            worst > 0.2,
            "global c² = {}, worst relative error {worst}",
            joint.scale() * joint.scale()
        );
    }

    #[test]
    fn per_row_head_refuses_degenerate_requests() {
        let rows = vec![vec![vec![0.0, 0.0], vec![1.0, 1.0]]];
        let var = vec![vec![1.0, 1.0]];
        assert!(PerRowScaleHead::fit(&rows, &var, 1, 0.01).is_ok());
        assert!(PerRowScaleHead::fit(&[], &[], 1, 0.01).is_err());
        assert!(PerRowScaleHead::fit(&rows, &[], 1, 0.01).is_err());
        assert!(PerRowScaleHead::fit(&rows, &[vec![0.0, 1.0]], 1, 0.01).is_err());
        assert!(PerRowScaleHead::fit(&rows, &[vec![1.0, f64::NAN]], 1, 0.01).is_err());
        let head = PerRowScaleHead::fit(&rows, &var, 1, 0.01).unwrap();
        assert!(head.scale_sq(&[1.0]).is_err());
        assert!(head.scale_sq(&[1.0, -1.0]).is_err());
    }

    #[test]
    fn soft_vote_is_the_weighted_mixture_of_the_scored_rows() {
        // Two proposals on a line, two members with different penalties: each
        // row's softmax is hand-checkable and the combination is their average.
        let positions = vec![vec![0.0], vec![1.0]];
        let scores = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        // spread² = 0.25, so σ² = 0.25 at temperature one.
        let out = soft_vote(&scores, &positions, &[0.0, 0.1], 8, 1.0).unwrap();
        // k = 8 makes the Wilks weights near-uniform but not exactly so.
        assert!((out.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(out.weights[0] > out.weights[1]);
        let e = (-1.0f64 / 0.5).exp();
        let row0 = [1.0 / (1.0 + e), e / (1.0 + e)];
        let row1 = [e / (1.0 + e), 1.0 / (1.0 + e)];
        for c in 0..2 {
            let want = out.weights[0] * row0[c] + out.weights[1] * row1[c];
            assert!((out.q[c] - want).abs() < 1e-12, "{:?}", out.q);
        }
        assert!((out.q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(out.argmax, 0);
        assert!((out.mean[0] - out.q[1]).abs() < 1e-12);
        let want_entropy = -out.q.iter().map(|v| v * v.ln()).sum::<f64>();
        assert!((out.entropy - want_entropy).abs() < 1e-12);
        assert!((out.top - out.q[0]).abs() < 1e-12);
        // Equal penalties are equal weights at any k.
        let flat = soft_vote(&scores, &positions, &[0.2, 0.2], 2, 1.0).unwrap();
        assert!((flat.weights[0] - 0.5).abs() < 1e-12);
        // The zero-spread case is uniform, which is also the zero-score limit.
        let same = soft_vote(&scores, &[vec![0.5], vec![0.5]], &[0.0, 0.0], 1, 1.0).unwrap();
        assert!((same.q[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn soft_vote_recovers_the_answer_vote_as_the_temperature_vanishes() {
        // Three proposals, three members that each prefer their own answer: the
        // cold limit is the plain answer vote, and with equal penalties that is
        // one third of the mass per proposal.
        let positions = vec![vec![0.0], vec![1.0], vec![3.0]];
        let mut scores = vec![vec![0.0f64; 3]; 3];
        for (m, row) in scores.iter_mut().enumerate() {
            for (c, s) in row.iter_mut().enumerate() {
                if c != m {
                    let d = positions[m][0] - positions[c][0];
                    *s = 0.5 * d * d;
                }
            }
        }
        let hot = answer_vote(&scores, &positions, &[0.0, 0.0, 0.0], 2).unwrap();
        let cold = soft_vote(&scores, &positions, &[0.0, 0.0, 0.0], 2, 1e-9).unwrap();
        for c in 0..3 {
            assert!((hot.q[c] - 1.0 / 3.0).abs() < 1e-12);
            assert!((cold.q[c] - hot.q[c]).abs() < 1e-8, "{:?}", cold.q);
        }
        // Cold: one vote per member, three proposals with equal weight — the
        // uniform distribution, which is the most spread a three-point vote can
        // be.  Warm: every row is nearly flat, so the mixture stays near uniform
        // but leans toward each member's own answer, so its entropy is lower.
        assert!((cold.entropy - 3f64.ln()).abs() < 1e-8, "{}", cold.entropy);
        let warm = soft_vote(&scores, &positions, &[0.0, 0.0, 0.0], 2, 4.0).unwrap();
        assert!(
            warm.entropy < cold.entropy - 1e-6 && warm.top > 1.0 / 3.0,
            "{} {} {}",
            warm.entropy,
            cold.entropy,
            warm.top
        );
        // A member that is visibly worse loses weight, and its preferred answer
        // loses mass with it.
        let weighted = answer_vote(&scores, &positions, &[0.0, 0.0, 5.0], 8).unwrap();
        assert!(weighted.q[2] < weighted.q[0], "{:?}", weighted.q);
    }

    #[test]
    fn soft_vote_refuses_degenerate_requests() {
        let positions = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        let scores = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let p = [0.0, 0.1];
        assert!(soft_vote(&scores, &positions, &p, 1, 1.0).is_ok());
        assert!(soft_vote(&[], &[], &[], 1, 1.0).is_err());
        assert!(soft_vote(&scores, &positions, &[0.0], 1, 1.0).is_err());
        assert!(soft_vote(&scores, &positions[..1], &p, 1, 1.0).is_err());
        assert!(soft_vote(&scores, &positions, &p, 1, 0.0).is_err());
        assert!(soft_vote(&scores, &positions, &p, 1, -1.0).is_err());
        assert!(soft_vote(&scores, &positions, &p, 1, f64::NAN).is_err());
        assert!(soft_vote(&scores, &positions, &p, 0, 1.0).is_err());
        let ragged = vec![vec![0.0, 1.0], vec![1.0]];
        assert!(answer_vote(&ragged, &positions, &p, 1).is_err());
        let not_square = vec![vec![0.0, 1.0, 2.0], vec![1.0, 0.0, 1.0]];
        assert!(answer_vote(&not_square, &positions, &p, 1).is_err());
        let bad_positions = vec![vec![0.0, f64::NAN], vec![1.0, 1.0]];
        assert!(answer_vote(&scores, &bad_positions, &p, 1).is_err());
        assert!(answer_vote(&scores, &positions, &[f64::INFINITY, 0.0], 1).is_err());
    }

    #[test]
    fn between_variance_term_rejects_a_loose_claim() {
        // Two claims of equal mass, the second spread across the whole radius.
        let preds = vec![vec![0.0], vec![0.2], vec![5.0], vec![6.0]];
        let w = [0.25; 4];
        let mass_weighted = claim_vote(&preds, &w, 1.2, 2, 5).unwrap();
        assert_eq!(mass_weighted.claims.len(), 2);
        let tight = claim_vote_with_between_variance(&preds, &w, 1.2, 2, 5, 0.5).unwrap();
        assert_eq!(tight.claims.len(), 2);
        // The loose claim keeps its vote mass but loses combination weight.
        assert_eq!(tight.mass, mass_weighted.mass);
        assert_eq!(tight.share.len(), 2);
        let loose = (0..2).min_by(|&a, &b| {
            (tight.claims[a][0] - 5.5)
                .abs()
                .partial_cmp(&(tight.claims[b][0] - 5.5).abs())
                .unwrap()
        });
        let loose = loose.unwrap();
        let total: f64 = tight.mass.iter().sum();
        assert!(
            tight.share[loose] < tight.mass[loose] / total,
            "share {} vs mass {}",
            tight.share[loose],
            tight.mass[loose] / total
        );
        assert!(tight.share[1 - loose] > tight.mass[1 - loose] / total);
        assert!(tight.mean[0].is_finite());
        // A large damping floor is the control arm.
        let damped = claim_vote_with_between_variance(&preds, &w, 1.2, 2, 5, 1e12).unwrap();
        assert!((damped.mean[0] - mass_weighted.mean[0]).abs() < 1e-9);
        assert!(claim_vote_with_between_variance(&preds, &w, 1.2, 2, 5, 0.0).is_err());
        // All-equal members: the term is exactly the mass-weighted mean.
        let equal = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let a = claim_vote(&equal, &[0.5, 0.5], 1.0, 2, 1).unwrap();
        let b = claim_vote_with_between_variance(&equal, &[0.5, 0.5], 1.0, 2, 1, 0.5).unwrap();
        assert_eq!(a.mean, b.mean);
    }

    #[test]
    fn claim_vote_reproduces_the_uniform_mean_when_the_members_agree() {
        let preds = vec![vec![1.0, 2.0], vec![1.1, 2.1], vec![0.9, 1.9]];
        let w = vec![1.0 / 3.0; 3];
        let out = claim_vote(&preds, &w, 1.0, 2, 7).unwrap();
        assert_eq!(out.claims.len(), 1);
        assert!((out.mean[0] - 1.0).abs() < 1e-12);
        assert!((out.mean[1] - 2.0).abs() < 1e-12);
        // One round is enough when everything agrees.
        let one = claim_vote(&preds, &w, 1.0, 1, 7).unwrap();
        assert_eq!(one.mean, out.mean);
    }

    #[test]
    fn claim_vote_keeps_a_disagreeing_member_out_of_the_mean() {
        // Two members on one claim, a third far away: it is a claim of its own
        // and, with every weight equal, the mean keeps half the mass on it.
        let preds = vec![vec![0.0], vec![0.1], vec![10.0]];
        let w = vec![1.0 / 3.0; 3];
        let out = claim_vote(&preds, &w, 0.5, 2, 11).unwrap();
        assert_eq!(out.claims.len(), 2);
        let total: f64 = out.mass.iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
        // A claim sits at the output of the member that proposed it, not at the
        // mean of its voters, so the near pair's claim is `0.0` or `0.1`
        // depending on the order — the *mass* split is what is deterministic.
        let mut sorted = out.mass.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((sorted[0] - 1.0 / 3.0).abs() < 1e-12, "{sorted:?}");
        assert!((sorted[1] - 2.0 / 3.0).abs() < 1e-12, "{sorted:?}");
        assert!(out.mean[0] >= 3.3 && out.mean[0] <= 3.4, "{}", out.mean[0]);
        // A zero weight removes the far claim's mass entirely.
        let out = claim_vote(&preds, &[0.4, 0.4, 0.0], 0.5, 2, 11).unwrap();
        assert!(
            out.mean[0] >= 0.0 && out.mean[0] <= 0.1 + 1e-12,
            "{}",
            out.mean[0]
        );
    }

    #[test]
    fn claim_vote_two_rounds_let_a_member_see_later_proposals() {
        // The order is random, so the *guarantee* is structural: after round 1
        // the claim set is fixed, and round 2 is a full-visibility vote.  A
        // member that created a claim in round 1 may join another one in round 2
        // only by being inside the radius, so claims only ever shrink.
        let preds = vec![vec![0.0], vec![0.3], vec![0.6], vec![0.9]];
        let w = vec![0.25; 4];
        let two = claim_vote(&preds, &w, 0.35, 2, 3).unwrap();
        let one = claim_vote(&preds, &w, 0.35, 1, 3).unwrap();
        assert!(two.claims.len() <= 4);
        assert!(one.claims.len() <= 4);
        // With this radius every member is within reach of a neighbour, so
        // neither variant invents a claim from nothing.
        assert!(two.mass.iter().all(|m| *m > 0.0));
        assert!(two.mean[0].is_finite());
    }

    #[test]
    fn claim_vote_rejects_degenerate_requests() {
        let preds = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        assert!(claim_vote(&preds, &[0.5, 0.5], 1.0, 0, 1).is_err());
        assert!(claim_vote(&preds, &[0.5], 1.0, 1, 1).is_err());
        assert!(claim_vote(&preds, &[0.5, 0.5], -1.0, 1, 1).is_err());
        assert!(claim_vote(&[], &[], 1.0, 1, 1).is_err());
        assert!(claim_vote(&[vec![0.0, 0.0], vec![1.0]], &[0.5, 0.5], 1.0, 1, 1).is_err());
    }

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
        let rows = gaussian_kl_rows(&[1.0, 2.0], &[2.0, 2.0], &[0.0, 0.0], &[1.0, 3.0], 2).unwrap();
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
        assert!(
            corr > 0.4,
            "pooled correlation {corr} did not survive the fit"
        );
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
        let diagonal =
            gaussian_kl_dense(&[0.0; 2], &[1.0, 0.0, 0.0, 1.0], &[0.0; 2], &target).unwrap();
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
        assert!((corr(&got) - corr(&want)).abs() < 0.05, "{}", corr(&got));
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

    /// Eight rows, twenty members each, one true correlation `0.5` and per-row
    /// scales that differ by row — `0.5` and `2` on the second coordinate — so a
    /// test exercises both the pooled shape and `D_s`.
    fn correlated_rows(seed: u64) -> Vec<Vec<Vec<f64>>> {
        let mut n = normal_stream(seed);
        (0..8)
            .map(|k| {
                let s = 1.0 + 0.15 * k as f64;
                (0..20)
                    .map(|_| {
                        let a = n();
                        let b = 0.5 * a + 0.75f64.sqrt() * n();
                        vec![s * a, 2.0 * s * b]
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn joint_head_calibrates_a_miscalibrated_scale() {
        // The true variance is what the head is told, times a factor `f`; the KL
        // minimiser is then exactly `c² = 1/f`, so the test states the answer.
        let rows = correlated_rows(23);
        let truth: Vec<Vec<f64>> = rows
            .iter()
            .map(|d| {
                let c = member_covariance(d).unwrap();
                vec![c[0], c[3]]
            })
            .collect();
        for (factor, want) in [(1.0, 1.0), (4.0, 0.5), (0.25, 2.0)] {
            let predicted: Vec<Vec<f64>> = truth
                .iter()
                .map(|v| vec![factor * v[0], factor * v[1]])
                .collect();
            let joint = JointScaleShapeHead::fit(&rows, &predicted, 2, 0.01).unwrap();
            assert_eq!(joint.q(), 2);
            assert_eq!(joint.shape().rank(), 2);
            assert!(
                (joint.scale() / want - 1.0).abs() < 0.2,
                "factor {factor}: scale {} vs {want}",
                joint.scale()
            );
            // The calibration can only help: the uncalibrated shape sits at `c = 1`.
            let plain = joint.shape();
            let mut regret = 0.0;
            for (r, draws) in rows.iter().enumerate() {
                let target = member_covariance(draws).unwrap();
                let scales: Vec<f64> = predicted[r].iter().map(|v| v.sqrt()).collect();
                regret += joint.kl_to_covariance(&scales, &target).unwrap()
                    - plain.kl_to_covariance(&scales, &target).unwrap();
            }
            assert!(regret <= 1e-9, "factor {factor}: calibration lost {regret}");
        }
    }

    #[test]
    fn joint_head_refuses_degenerate_requests() {
        let rows = correlated_rows(29);
        let var: Vec<Vec<f64>> = rows.iter().map(|_| vec![1.0, 1.0]).collect();
        assert!(JointScaleShapeHead::fit(&rows, &var[..rows.len() - 1], 2, 0.0).is_err());
        let zero = vec![vec![1.0, 0.0]; rows.len()];
        assert!(JointScaleShapeHead::fit(&rows, &zero, 2, 0.0).is_err());
        let nan = vec![vec![1.0, f64::NAN]; rows.len()];
        assert!(JointScaleShapeHead::fit(&rows, &nan, 2, 0.0).is_err());
        let head = JointScaleShapeHead::fit(&rows, &var, 2, 0.0).unwrap();
        assert!(head.covariance(&[1.0]).is_err());
        assert!(
            head.kl_to_covariance(&[1.0, 1.0], &[1.0, 0.0, 0.0])
                .is_err()
        );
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

    #[test]
    fn ensemble_prior_is_the_equal_weight_probability_mean() {
        // Sole active rule (2026-12-11d): probabilities at 1/M each, then smoothing.
        let mut prior = EnsemblePrior::new("ultrabert-20ng4", vec![101, 202], 0.0).unwrap();
        let p = prior
            .predictive_from_probs(&[vec![0.9, 0.1], vec![0.1, 0.9]])
            .unwrap();
        assert_eq!(p, vec![0.5, 0.5]);
        // smoothing: (1-eps) p + eps/K, and the result is still a distribution
        prior = EnsemblePrior::new("ultrabert-20ng4", vec![101, 202], 0.01).unwrap();
        let p = prior
            .predictive_from_probs(&[vec![1.0, 0.0], vec![1.0, 0.0]])
            .unwrap();
        assert!((p[0] - 0.995).abs() < 1e-15 && (p[1] - 0.005).abs() < 1e-15);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // wrong member count / non-distributions are refused, not averaged
        assert!(prior.predictive_from_probs(&[vec![0.5, 0.5]]).is_err());
        assert!(
            prior
                .predictive_from_probs(&[vec![2.0, 1.0], vec![0.5, 0.5]])
                .is_err()
        );
        assert!(EnsemblePrior::new("b", vec![], 0.0).is_err());
        assert!(EnsemblePrior::new("b", vec![1], 1.0).is_err());
        assert!(EnsemblePrior::new("b", vec![1], -0.1).is_err());
    }

    #[test]
    fn ensemble_prior_calibrates_each_member_then_averages_probabilities() {
        // Per-member temperature first, probability averaging second; logits are
        // never pooled. With T = (1, 1) this must differ from softmax(mean logit)
        // whenever the members disagree in scale.
        let mut prior = EnsemblePrior::new("b", vec![1, 2], 0.0).unwrap();
        let z1 = vec![4.0, 0.0];
        let z2 = vec![0.0, 0.4];
        let p = prior
            .predictive_from_logits(&[z1.clone(), z2.clone()])
            .unwrap();
        let p1 = temperature_probs(&z1, 1.0).unwrap();
        let p2 = temperature_probs(&z2, 1.0).unwrap();
        let expect = [(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0];
        assert!((p[0] - expect[0]).abs() < 1e-15);
        let mean_logit = vec![(z1[0] + z2[0]) / 2.0, (z1[1] + z2[1]) / 2.0];
        let pooled = softmax(&mean_logit).unwrap();
        assert!(
            (p[0] - pooled[0]).abs() > 0.05,
            "equal probability mean {p:?} must not be the logit-pooled {pooled:?}"
        );
        // a fitted temperature actually moves the member's distribution
        prior.set_temperatures(vec![2.0, 1.0]).unwrap();
        let p_hot = prior
            .predictive_from_logits(&[z1.clone(), z2.clone()])
            .unwrap();
        assert!((p_hot[0] - p[0]).abs() > 0.01);
        assert!(prior.set_temperatures(vec![1.0]).is_err());
        assert!(prior.set_temperatures(vec![1.0, 0.0]).is_err());
    }

    #[test]
    fn ensemble_prior_temperature_fit_clips_to_the_declared_band() {
        // Calibration rows whose unconstrained optimum sits outside [0.5, 5]:
        // always-right with huge margins wants T -> 0; always-wrong wants T large.
        // The record clips to the declared band either way.
        let mut right = EnsemblePrior::new("b", vec![7], 0.0).unwrap();
        right
            .fit_temperatures(&[vec![vec![30.0, 0.0]; 20]], &[0usize; 20])
            .unwrap();
        assert!(
            (right.temperatures()[0] - EnsemblePrior::TEMP_MIN).abs() < 1e-12,
            "confident-and-right clips to TEMP_MIN, got {}",
            right.temperatures()[0]
        );
        let mut wrong = EnsemblePrior::new("b", vec![8], 0.0).unwrap();
        let half: Vec<usize> = vec![0usize; 10]
            .into_iter()
            .chain(vec![1usize; 10])
            .collect();
        wrong
            .fit_temperatures(&[vec![vec![30.0, 0.0]; 20]], &half)
            .unwrap();
        assert!(
            (wrong.temperatures()[0] - EnsemblePrior::TEMP_MAX).abs() < 1e-12,
            "confident-and-wrong clips to TEMP_MAX, got {}",
            wrong.temperatures()[0]
        );
    }

    #[test]
    fn ensemble_prior_identity_covers_every_provenance_field() {
        let base = EnsemblePrior::new("ultrabert", vec![101, 202], 0.001).unwrap();
        let id = base.identity();
        let variants = [
            EnsemblePrior::new("agnews", vec![101, 202], 0.001).unwrap(),
            EnsemblePrior::new("ultrabert", vec![101, 303], 0.001).unwrap(),
            EnsemblePrior::new("ultrabert", vec![101], 0.001).unwrap(),
            EnsemblePrior::new("ultrabert", vec![101, 202], 0.01).unwrap(),
            {
                let mut v = base.clone();
                v.set_temperatures(vec![1.0, 2.0]).unwrap();
                v
            },
        ];
        for v in &variants {
            assert_ne!(v.identity(), id);
        }
        assert_eq!(base.identity(), id);
    }

    #[test]
    fn paused_combination_rules_are_refused_by_name() {
        assert_eq!(
            CombinationRule::from_label("equal-probability").unwrap(),
            CombinationRule::EqualProbability
        );
        for paused in CombinationRule::PAUSED_LABELS {
            let err = CombinationRule::from_label(paused).unwrap_err();
            assert!(err.contains("paused"), "{paused}: {err}");
        }
        assert!(CombinationRule::from_label("magic").is_err());
    }
}
