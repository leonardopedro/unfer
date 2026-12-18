//! A frozen text encoder plus a trainable categorical head.
//!
//! The encoder is not part of the posterior.  It produces a fixed
//! `N × D` embedding table — here UltraBERT-Embed-150M's CLS vectors,
//! L2-normalised — and the only parameters this module knows about are the
//! head's weights and biases.  The head is a multi-layer perceptron:
//!
//! ```text
//! p_i  = softmax(W_L tanh(… tanh(W_1 e_i + b_1) …) + b_L)
//! loss = NLL, or the strictly proper Brier score Σ_c (p_ic − y_ic)²
//! ```
//!
//! It sits on the `Potential` seam the rest of the crate samples:
//! [`crate::target::SubspaceTarget`] lifts a `z` through an
//! [`crate::subspace::AffineSubspace`] and MH-pCN moves it with the exact
//! target value, so the head's posterior can be explored without touching
//! the 150M-parameter encoder.  `LossKind::Brier` is a **generalized Bayes**
//! target, not a literal likelihood; it is a strictly proper score
//! and is `LossKind::Brier`.  [`EmbeddingTable::calibration_split`] holds rows out
//! of the fit set and optionally corrupts their labels; [`CalibratedMlpPotential`]
//! combines NLL on the fit rows with Brier on that held-out calibration side.
//! Freezing the encoder is a *different* posterior from one that integrates its
//! weights, and the reports say so.
//!
//! [`MlpHeadPotential::with_class_weights`] reweights rows so each present class
//! contributes the same total likelihood weight.  It is used by continual replay,
//! where the current classes otherwise have more rows than the replayed ones;
//! the weights sum to the row count, so the Bayes temperature is unchanged.
//!
//! The fixture format is one safetensors file with:
//!
//! * `embeddings` `[N, D]` f32 — fixed, finite encoder outputs;
//! * `labels` `[N]` u32 or i64 — class indices in `0..C`;
//! * `split` `[N]` u8 — `0` is train, `1` is test.
//!
//! No preprocessing is hidden here: the caller supplies normalised
//! embeddings and an explicit split, and the loader rejects non-finite
//! values, out-of-range labels and an empty side rather than silently
//! substituting zeros.

use crate::normalize::NormGrad;
use crate::target::Potential;
use candle_core::{D, Device, Tensor, Var};
use safetensors::tensor::{Dtype, SafeTensors};
use std::path::Path;

#[derive(Debug)]
pub enum EmbeddingError {
    Io(String),
    Format(String),
    Shape(String),
    Value(String),
    Candle(String),
}

impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(m) => write!(f, "embedding fixture I/O: {m}"),
            Self::Format(m) => write!(f, "embedding fixture format: {m}"),
            Self::Shape(m) => write!(f, "embedding fixture shape: {m}"),
            Self::Value(m) => write!(f, "embedding fixture value: {m}"),
            Self::Candle(m) => write!(f, "embedding tensor: {m}"),
        }
    }
}

impl std::error::Error for EmbeddingError {}

fn f32s(t: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<f32>, EmbeddingError> {
    if t.dtype() != Dtype::F32 {
        return Err(EmbeddingError::Format(format!(
            "`{name}` is {:?}, expected F32",
            t.dtype()
        )));
    }
    Ok(t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn u32s(t: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<u32>, EmbeddingError> {
    match t.dtype() {
        Dtype::U32 => Ok(t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()),
        Dtype::I64 => {
            let mut out = Vec::with_capacity(t.data().len() / 8);
            for c in t.data().as_chunks::<8>().0 {
                let v = i64::from_le_bytes(*c);
                if !(0..=u32::MAX as i64).contains(&v) {
                    return Err(EmbeddingError::Value(format!(
                        "`{name}` contains {v}, outside the u32 label range"
                    )));
                }
                out.push(v as u32);
            }
            Ok(out)
        }
        other => Err(EmbeddingError::Format(format!(
            "`{name}` is {other:?}, expected U32 or I64"
        ))),
    }
}

/// A split of the frozen table.  Both sides are materialised separately so a
/// likelihood evaluation never slices a tensor at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}

/// The head's scalar objective.
///
/// `Nll` is the ordinary categorical likelihood.  `Brier` is the plain Brier
/// proper score `Σ_c (p_c − y_c)²`; using it as the negative log target gives a
/// **generalized** posterior, not a literal likelihood, and its predictive is
/// pulled toward calibrated probabilities because the Brier risk is strictly
/// proper.  The reports label which objective produced a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossKind {
    Nll,
    Brier,
    /// Stage 25 of `pcnl/RESEARCH_PLAN.md`: cross-entropy against a supplied
    /// **target distribution** per row, `−Σ_c t_c log p_c`, instead of a one-hot
    /// label.  [`MlpHeadPotential::with_soft_targets`] sets it together with the
    /// target matrix; without targets it behaves as `Nll`.
    Soft,
}

impl LossKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nll => "nll",
            Self::Brier => "brier",
            Self::Soft => "soft-nll",
        }
    }
}

/// Fixed encoder outputs and labels, split once at load.
#[derive(Clone, Debug)]
pub struct EmbeddingTable {
    dim: usize,
    classes: usize,
    train_x: Vec<f32>,
    train_y: Vec<u32>,
    test_x: Vec<f32>,
    test_y: Vec<u32>,
}

impl EmbeddingTable {
    /// Read and validate a safetensors fixture (see the module docs).
    pub fn load(path: &Path) -> Result<Self, EmbeddingError> {
        let buf = std::fs::read(path)
            .map_err(|e| EmbeddingError::Io(format!("read {}: {e}", path.display())))?;
        let st = SafeTensors::deserialize(&buf)
            .map_err(|e| EmbeddingError::Format(format!("deserialize: {e}")))?;
        let embeddings = st
            .tensor("embeddings")
            .map_err(|e| EmbeddingError::Format(format!("missing `embeddings`: {e}")))?;
        let labels = st
            .tensor("labels")
            .map_err(|e| EmbeddingError::Format(format!("missing `labels`: {e}")))?;
        let split = st
            .tensor("split")
            .map_err(|e| EmbeddingError::Format(format!("missing `split`: {e}")))?;
        if embeddings.shape().len() != 2 {
            return Err(EmbeddingError::Shape(format!(
                "`embeddings` must be [N, D], got {:?}",
                embeddings.shape()
            )));
        }
        let n = embeddings.shape()[0];
        let dim = embeddings.shape()[1];
        if n == 0 || dim == 0 {
            return Err(EmbeddingError::Shape("empty embedding table".into()));
        }
        if labels.shape() != [n] || split.shape() != [n] {
            return Err(EmbeddingError::Shape(format!(
                "expected labels/split [{n}], got {:?}/{:?}",
                labels.shape(),
                split.shape()
            )));
        }
        let x = f32s(&embeddings, "embeddings")?;
        let y = u32s(&labels, "labels")?;
        if split.dtype() != Dtype::U8 {
            return Err(EmbeddingError::Format(format!(
                "`split` is {:?}, expected U8",
                split.dtype()
            )));
        }
        let which = split.data().to_vec();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::Value("non-finite embedding".into()));
        }
        let classes = y.iter().copied().max().map(|m| m as usize + 1).unwrap_or(0);
        if classes == 0 {
            return Err(EmbeddingError::Value("no labels".into()));
        }
        if y.iter().any(|&v| v as usize >= classes) {
            return Err(EmbeddingError::Value("label outside 0..C".into()));
        }
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_x = Vec::new();
        let mut test_y = Vec::new();
        for i in 0..n {
            match which[i] {
                0 => {
                    train_x.extend_from_slice(&x[i * dim..(i + 1) * dim]);
                    train_y.push(y[i]);
                }
                1 => {
                    test_x.extend_from_slice(&x[i * dim..(i + 1) * dim]);
                    test_y.push(y[i]);
                }
                other => {
                    return Err(EmbeddingError::Value(format!(
                        "split[{i}] = {other}, expected 0 or 1"
                    )));
                }
            }
        }
        if train_y.is_empty() || test_y.is_empty() {
            return Err(EmbeddingError::Value(
                "both train and test splits must be non-empty".into(),
            ));
        }
        Ok(Self {
            dim,
            classes,
            train_x,
            train_y,
            test_x,
            test_y,
        })
    }

    /// Small in-memory table, used by the finite checks.  `rows` are
    /// `(embedding, label, is_test)`.
    pub fn from_rows(
        dim: usize,
        classes: usize,
        rows: &[(Vec<f32>, u32, bool)],
    ) -> Result<Self, EmbeddingError> {
        if dim == 0 || classes == 0 {
            return Err(EmbeddingError::Shape("dim and classes must be > 0".into()));
        }
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_x = Vec::new();
        let mut test_y = Vec::new();
        for (row, class, test) in rows {
            if row.len() != dim {
                return Err(EmbeddingError::Shape(format!(
                    "row has {} values, expected {dim}",
                    row.len()
                )));
            }
            if *class as usize >= classes {
                return Err(EmbeddingError::Value(format!(
                    "label {class} outside 0..{classes}"
                )));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(EmbeddingError::Value("non-finite embedding".into()));
            }
            if *test {
                test_x.extend_from_slice(row);
                test_y.push(*class);
            } else {
                train_x.extend_from_slice(row);
                train_y.push(*class);
            }
        }
        if train_y.is_empty() || test_y.is_empty() {
            return Err(EmbeddingError::Value(
                "both train and test splits must be non-empty".into(),
            ));
        }
        Ok(Self {
            dim,
            classes,
            train_x,
            train_y,
            test_x,
            test_y,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn n_train(&self) -> usize {
        self.train_y.len()
    }

    pub fn n_test(&self) -> usize {
        self.test_y.len()
    }

    /// A stratified training subset, `per_class` rows per class, with the test
    /// split unchanged.  Used to put a deliberately small labelled set under
    /// the head posterior; `per_class` must not exceed the smallest class.
    pub fn train_subset(&self, per_class: usize, seed: u64) -> Result<Self, EmbeddingError> {
        if per_class == 0 {
            return Err(EmbeddingError::Value("per_class must be > 0".into()));
        }
        use rand::seq::SliceRandom;
        use rand::{SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed ^ 0x7a11_5eed);
        let n = self.train_y.len();
        let mut take = vec![false; n];
        let mut sampled = false;
        for class in 0..self.classes {
            let mut ids: Vec<usize> = (0..n)
                .filter(|&i| self.train_y[i] as usize == class)
                .collect();
            if ids.is_empty() {
                continue;
            }
            if ids.len() < per_class {
                return Err(EmbeddingError::Value(format!(
                    "class {class} has {} training rows, fewer than {per_class}",
                    ids.len()
                )));
            }
            ids.shuffle(&mut rng);
            for &i in &ids[..per_class] {
                take[i] = true;
            }
            sampled = true;
        }
        if !sampled {
            return Err(EmbeddingError::Value("no training rows to sample".into()));
        }
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        for (i, &kept) in take.iter().enumerate().take(n) {
            if kept {
                train_x.extend_from_slice(&self.train_x[i * self.dim..(i + 1) * self.dim]);
                train_y.push(self.train_y[i]);
            }
        }
        Ok(Self {
            dim: self.dim,
            classes: self.classes,
            train_x,
            train_y,
            test_x: self.test_x.clone(),
            test_y: self.test_y.clone(),
        })
    }

    /// Concatenate the training rows of two compatible tables.  The test split
    /// is copied from `self`; replay uses this to keep a bounded set of old
    /// examples beside the current task.
    pub fn concat_train(&self, other: &Self) -> Result<Self, EmbeddingError> {
        if self.dim != other.dim || self.classes != other.classes {
            return Err(EmbeddingError::Shape(
                "cannot concatenate tables with different dimensions or classes".into(),
            ));
        }
        let mut train_x = self.train_x.clone();
        train_x.extend_from_slice(&other.train_x);
        let mut train_y = self.train_y.clone();
        train_y.extend_from_slice(&other.train_y);
        Ok(Self {
            dim: self.dim,
            classes: self.classes,
            train_x,
            train_y,
            test_x: self.test_x.clone(),
            test_y: self.test_y.clone(),
        })
    }

    /// Training rows whose labels are in `classes`, with the full test split
    /// unchanged.  Used for sequential class/task batches: the likelihood sees
    /// only those labels, while every metric still covers all test classes.
    pub fn training_for_classes(&self, classes: &[u32]) -> Result<Self, EmbeddingError> {
        if classes.is_empty() {
            return Err(EmbeddingError::Value("class list is empty".into()));
        }
        if let Some(&bad) = classes.iter().find(|&&c| c as usize >= self.classes) {
            return Err(EmbeddingError::Value(format!(
                "class {bad} outside 0..{}",
                self.classes
            )));
        }
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        for (i, &y) in self.train_y.iter().enumerate() {
            if classes.contains(&y) {
                train_x.extend_from_slice(&self.train_x[i * self.dim..(i + 1) * self.dim]);
                train_y.push(y);
            }
        }
        if train_y.is_empty() {
            return Err(EmbeddingError::Value(
                "no training rows for the requested classes".into(),
            ));
        }
        Ok(Self {
            dim: self.dim,
            classes: self.classes,
            train_x,
            train_y,
            test_x: self.test_x.clone(),
            test_y: self.test_y.clone(),
        })
    }

    /// Re-partition all rows into a new stratified train/test split with
    /// `test_per_class` rows per class on the test side.  The original fixture
    /// has 60 train + 30 test rows per class; this method pools them so a
    /// calibration result is not tied to one 120-row test set.
    pub fn resplit(&self, test_per_class: usize, seed: u64) -> Result<Self, EmbeddingError> {
        if test_per_class == 0 {
            return Err(EmbeddingError::Value("test_per_class must be > 0".into()));
        }
        use rand::seq::SliceRandom;
        use rand::{SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed ^ 0x5e9_11e7);
        let n_train = self.train_y.len();
        let n = n_train + self.test_y.len();
        let mut x = Vec::with_capacity(n * self.dim);
        let mut y = Vec::with_capacity(n);
        for split in [Split::Train, Split::Test] {
            x.extend_from_slice(self.x(split));
            y.extend_from_slice(self.y(split));
        }
        let mut is_test = vec![false; n];
        for class in 0..self.classes {
            let mut ids: Vec<usize> = (0..n).filter(|&i| y[i] as usize == class).collect();
            if ids.len() <= test_per_class {
                return Err(EmbeddingError::Value(format!(
                    "class {class} has {} rows; need more than {test_per_class} to keep a train row",
                    ids.len()
                )));
            }
            ids.shuffle(&mut rng);
            for &i in &ids[..test_per_class] {
                is_test[i] = true;
            }
        }
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_x = Vec::new();
        let mut test_y = Vec::new();
        for i in 0..n {
            let row = &x[i * self.dim..(i + 1) * self.dim];
            if is_test[i] {
                test_x.extend_from_slice(row);
                test_y.push(y[i]);
            } else {
                train_x.extend_from_slice(row);
                train_y.push(y[i]);
            }
        }
        Ok(Self {
            dim: self.dim,
            classes: self.classes,
            train_x,
            train_y,
            test_x,
            test_y,
        })
    }

    /// Split the training rows into a fit set and a held-out calibration set,
    /// then corrupt the calibration labels with probability `label_noise`.
    /// The test split is copied unchanged to both sides, so every metric is
    /// still computed on the clean test labels.  Returns
    /// `(fit, calibration, n_flipped)`; `per_class` calibration rows are taken
    /// per class and the fit side keeps the rest.
    ///
    /// A class with **no** training rows is skipped: a class-holdout table has
    /// one by construction, and there are no rows of it to hold out.  A present
    /// class with `≤ per_class` rows is still an error, because holding it out
    /// would empty the fit side of it.
    pub fn calibration_split(
        &self,
        per_class: usize,
        seed: u64,
        label_noise: f64,
    ) -> Result<(Self, Self, usize), EmbeddingError> {
        if per_class == 0 {
            return Err(EmbeddingError::Value("per_class must be > 0".into()));
        }
        if !(0.0..=1.0).contains(&label_noise) {
            return Err(EmbeddingError::Value(
                "label_noise must be in [0, 1]".into(),
            ));
        }
        use rand::seq::SliceRandom;
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed ^ 0xca11_b5eed);
        let n = self.train_y.len();
        let mut is_cal = vec![false; n];
        for class in 0..self.classes {
            let mut ids: Vec<usize> = (0..n)
                .filter(|&i| self.train_y[i] as usize == class)
                .collect();
            if ids.is_empty() {
                // Declared but absent (class holdout): nothing to take.
                continue;
            }
            if ids.len() <= per_class {
                return Err(EmbeddingError::Value(format!(
                    "class {class} has {} training rows; need more than {per_class} to keep a fit row",
                    ids.len()
                )));
            }
            ids.shuffle(&mut rng);
            for &i in &ids[..per_class] {
                is_cal[i] = true;
            }
        }
        let mut fit_x = Vec::new();
        let mut fit_y = Vec::new();
        let mut cal_x = Vec::new();
        let mut cal_y = Vec::new();
        let mut flipped = 0usize;
        for (i, &cal) in is_cal.iter().enumerate().take(n) {
            let row = &self.train_x[i * self.dim..(i + 1) * self.dim];
            if cal {
                let mut y = self.train_y[i];
                if self.classes > 1 && rng.random::<f64>() < label_noise {
                    let offset = rng.random_range(1..self.classes) as u32;
                    y = (y + offset) % self.classes as u32;
                    flipped += 1;
                }
                cal_x.extend_from_slice(row);
                cal_y.push(y);
            } else {
                fit_x.extend_from_slice(row);
                fit_y.push(self.train_y[i]);
            }
        }
        let fit = Self {
            dim: self.dim,
            classes: self.classes,
            train_x: fit_x,
            train_y: fit_y,
            test_x: self.test_x.clone(),
            test_y: self.test_y.clone(),
        };
        let cal = Self {
            dim: self.dim,
            classes: self.classes,
            train_x: cal_x,
            train_y: cal_y,
            test_x: self.test_x.clone(),
            test_y: self.test_y.clone(),
        };
        Ok((fit, cal, flipped))
    }

    pub fn x(&self, split: Split) -> &[f32] {
        match split {
            Split::Train => &self.train_x,
            Split::Test => &self.test_x,
        }
    }

    pub fn y(&self, split: Split) -> &[u32] {
        match split {
            Split::Train => &self.train_y,
            Split::Test => &self.test_y,
        }
    }
}

/// `(accuracy %, mean NLL, mean Brier)` from row-major probabilities.
fn metrics_from_probs(
    table: &EmbeddingTable,
    p: &[f32],
    split: Split,
) -> Result<(f64, f64, f64), EmbeddingError> {
    let y = table.y(split);
    let c = table.classes;
    let mut hits = 0usize;
    let mut nll = 0.0f64;
    let mut brier = 0.0f64;
    for (i, &t) in y.iter().enumerate() {
        let row = &p[i * c..(i + 1) * c];
        let best = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(j, _)| j)
            .unwrap_or(0);
        if best == t as usize {
            hits += 1;
        }
        nll -= (row[t as usize] as f64).max(1e-12).ln();
        brier += crate::readout::brier(
            &row.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            t as usize,
        );
    }
    let n = y.len() as f64;
    Ok((100.0 * hits as f64 / n, nll / n, brier / n))
}

/// A multi-layer perceptron head: `D → h₁ → … → hₖ → C`, with `tanh`
/// activations and every weight and bias in the sampled vector.
///
/// This is the only head in `examples/ultrabert_head_pcnl`.  The layout is
/// row-major weights then biases per layer, in order, so `flat_size` is
/// `Σ(in·out + out)`.  No layer is frozen: the pCNL target sees the whole
/// flat vector.
#[derive(Clone, Debug)]
pub struct MlpHeadPotential {
    dim: usize,
    classes: usize,
    hidden: Vec<usize>,
    loss: LossKind,
    x: Vec<f32>,
    y: Vec<u32>,
    /// Optional per-row likelihood weights.  `with_class_weights` fills this
    /// so every present class contributes the same total weight; `None` is the
    /// ordinary unweighted mean over rows.
    weights: Option<Vec<f32>>,
    /// Stage 2b of `pcnl/RESEARCH_PLAN.md`: the nGPT-lite convention, matching
    /// `model::Variant::Cosine` — the input rows are normalized, each weight
    /// matrix enters as `W/(‖W‖_F + ε)`, and every hidden activation is
    /// re-normalized.  The output layer's logits are left unnormalized, because
    /// a unit-norm logit row would fix the softmax's scale.  Off by default, so
    /// every pre-Stage-2b number is unchanged.
    normalize: bool,
    /// Stage 25: the `[N, C]` row-major target distribution used by
    /// `LossKind::Soft`.  `None` for every other objective.
    soft: Option<Vec<f32>>,
}

impl MlpHeadPotential {
    pub fn new(table: &EmbeddingTable, hidden: &[usize]) -> Result<Self, EmbeddingError> {
        Self::new_with_loss(table, hidden, LossKind::Nll)
    }

    pub fn new_with_loss(
        table: &EmbeddingTable,
        hidden: &[usize],
        loss: LossKind,
    ) -> Result<Self, EmbeddingError> {
        if hidden.is_empty() {
            return Err(EmbeddingError::Shape(
                "an MLP head needs at least one hidden layer".into(),
            ));
        }
        if hidden.contains(&0) {
            return Err(EmbeddingError::Shape("a hidden layer has width 0".into()));
        }
        Ok(Self {
            dim: table.dim,
            classes: table.classes,
            hidden: hidden.to_vec(),
            loss,
            x: table.train_x.clone(),
            y: table.train_y.clone(),
            weights: None,
            normalize: false,
            soft: None,
        })
    }

    /// Stage 25: fit this head to per-row target distributions instead of one-hot
    /// labels.  `targets` is row-major `[N, classes]` over the **train** rows; it
    /// switches the objective to [`LossKind::Soft`].  The stored labels stay, so
    /// `n_terms()` and every accuracy metric keep their meaning.
    pub fn with_soft_targets(mut self, targets: Vec<f32>) -> Result<Self, EmbeddingError> {
        if targets.len() != self.y.len() * self.classes {
            return Err(EmbeddingError::Shape(format!(
                "soft targets have {} values, expected {} rows × {} classes",
                targets.len(),
                self.y.len(),
                self.classes
            )));
        }
        if !targets.iter().all(|t| t.is_finite() && *t >= 0.0) {
            return Err(EmbeddingError::Value(
                "soft targets must be finite and non-negative".into(),
            ));
        }
        self.soft = Some(targets);
        self.loss = LossKind::Soft;
        Ok(self)
    }

    /// Serve this head in the normalized (`model::Variant::Cosine`) convention.
    ///
    /// This is a different architecture, not a reparameterisation: the forward
    /// map sees only the direction of every matrix, so the radial component is a
    /// gauge direction (Stage 2b, gate G3b(a)).
    pub fn with_normalization(mut self) -> Self {
        self.normalize = true;
        self
    }

    /// Whether this head uses the normalized convention.
    pub fn normalized(&self) -> bool {
        self.normalize
    }

    /// Reweight the rows so each present class carries `n / n_present` total
    /// weight.  The weights sum to `n`, so `n_terms()` and the Bayes
    /// temperature `λ · N · mean_loss` keep their meaning; only the relative
    /// class contributions change.  A class absent from this table gets no
    /// weight, which is what replay has at the start of the stream.
    pub fn with_class_weights(mut self) -> Self {
        let mut counts = vec![0usize; self.classes];
        for &t in &self.y {
            counts[t as usize] += 1;
        }
        let present = counts.iter().filter(|&&c| c > 0).count();
        if present == 0 {
            return self;
        }
        let n = self.y.len() as f32;
        let per_class = n / present as f32;
        self.weights = Some(
            self.y
                .iter()
                .map(|&t| per_class / counts[t as usize] as f32)
                .collect(),
        );
        self
    }

    pub fn class_weights(&self) -> Option<&[f32]> {
        self.weights.as_deref()
    }

    pub fn loss(&self) -> LossKind {
        self.loss
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn hidden(&self) -> &[usize] {
        &self.hidden
    }

    /// `(in, out)` for each affine layer, in execution order.
    pub fn layers(&self) -> Vec<(usize, usize)> {
        let mut widths = Vec::with_capacity(self.hidden.len() + 2);
        widths.push(self.dim);
        widths.extend_from_slice(&self.hidden);
        widths.push(self.classes);
        widths.windows(2).map(|w| (w[0], w[1])).collect()
    }

    pub fn flat_size(&self) -> usize {
        self.layers().iter().map(|&(i, o)| i * o + o).sum()
    }

    fn onehot(&self) -> Result<Tensor, EmbeddingError> {
        // Stage 25: the target matrix is the soft distribution when one is set.
        if let Some(soft) = &self.soft {
            return Tensor::from_vec(
                soft.clone(),
                (self.y.len(), self.classes),
                crate::device::stage_device(),
            )
            .map_err(|e| EmbeddingError::Candle(e.to_string()));
        }
        let mut v = vec![0.0f32; self.y.len() * self.classes];
        for (i, &t) in self.y.iter().enumerate() {
            v[i * self.classes + t as usize] = 1.0;
        }
        Tensor::from_vec(
            v,
            (self.y.len(), self.classes),
            crate::device::stage_device(),
        )
        .map_err(|e| EmbeddingError::Candle(e.to_string()))
    }

    fn weighted_mean(&self, per_row: &Tensor) -> candle_core::Result<Tensor> {
        match &self.weights {
            Some(w) => {
                let wt = Tensor::from_vec(w.clone(), w.len(), crate::device::stage_device())?;
                let sum = w.iter().sum::<f32>().max(f32::MIN_POSITIVE) as f64;
                per_row
                    .broadcast_mul(&wt)?
                    .sum_all()?
                    .affine(1.0 / sum, 0.0)
            }
            None => per_row.mean_all(),
        }
    }

    fn objective(
        &self,
        logits: &Tensor,
        y: &Tensor,
        onehot: &Tensor,
    ) -> candle_core::Result<Tensor> {
        match self.loss {
            LossKind::Nll if self.weights.is_none() => candle_nn::loss::cross_entropy(logits, y),
            LossKind::Nll => {
                let p = candle_nn::ops::softmax(logits, D::Minus1)?;
                let per_row = p.log()?.broadcast_mul(onehot)?.sum(D::Minus1)?;
                self.weighted_mean(&per_row)?.affine(-1.0, 0.0)
            }
            LossKind::Brier => {
                let p = candle_nn::ops::softmax(logits, D::Minus1)?;
                let per_row = p.broadcast_sub(onehot)?.sqr()?.sum(D::Minus1)?;
                self.weighted_mean(&per_row)
            }
            LossKind::Soft => {
                let p = candle_nn::ops::softmax(logits, D::Minus1)?;
                let per_row = p.log()?.broadcast_mul(onehot)?.sum(D::Minus1)?;
                self.weighted_mean(&per_row)?.affine(-1.0, 0.0)
            }
        }
    }

    fn tensors(&self) -> Result<(Tensor, Tensor), EmbeddingError> {
        let dev = crate::device::stage_device();
        let x = Tensor::from_vec(self.x.clone(), (self.y.len(), self.dim), &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        let y = Tensor::from_vec(self.y.clone(), self.y.len(), &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        Ok((x, y))
    }

    fn logits(
        theta: &Tensor,
        x: &Tensor,
        hidden: &[usize],
        dim: usize,
        classes: usize,
    ) -> candle_core::Result<Tensor> {
        Self::logits_with(theta, x, hidden, dim, classes, false, NormGrad::Stopped)
    }

    /// The forward pass with the normalization convention stated explicitly.
    ///
    /// `normalize = true` is the Stage 2b nGPT-lite head: input rows on the
    /// sphere, each matrix used as `Ŵ = W/(‖W‖_F + ε)`, hidden activations
    /// re-normalized after the non-linearity, and the final logits left
    /// unnormalized.  `norm` chooses the Frobenius derivative; values agree, so
    /// only a *training* arm cares.
    fn logits_with(
        theta: &Tensor,
        x: &Tensor,
        hidden: &[usize],
        dim: usize,
        classes: usize,
        normalize: bool,
        norm: NormGrad,
    ) -> candle_core::Result<Tensor> {
        let mut widths = Vec::with_capacity(hidden.len() + 2);
        widths.push(dim);
        widths.extend_from_slice(hidden);
        widths.push(classes);
        let mut at = 0usize;
        let mut h = if normalize {
            crate::normalize::normalize_last(x)?
        } else {
            x.clone()
        };
        for (i, pair) in widths.windows(2).enumerate() {
            let (fin, fout) = (pair[0], pair[1]);
            let w = theta.narrow(0, at, fin * fout)?.reshape((fin, fout))?;
            let w = if normalize {
                crate::normalize::normalize_fro_with(&w, norm)?
            } else {
                w
            };
            at += fin * fout;
            let b = theta.narrow(0, at, fout)?;
            at += fout;
            let z = h.matmul(&w)?.broadcast_add(&b)?;
            h = if i + 1 == widths.len() - 1 {
                z
            } else if normalize {
                crate::normalize::normalize_last(&z.tanh()?)?
            } else {
                z.tanh()?
            };
        }
        Ok(h)
    }

    /// Softmax probabilities at explicit rows (a calibration or test block, not
    /// necessarily one of the table's own splits).
    pub fn proba_rows(
        &self,
        theta: &[f32],
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<Vec<f64>>, EmbeddingError> {
        let expected = self.flat_size();
        if theta.len() != expected {
            return Err(EmbeddingError::Shape(format!(
                "MLP head has {} values, expected {expected}",
                theta.len()
            )));
        }
        if rows == 0 || x.len() != rows * self.dim {
            return Err(EmbeddingError::Shape(format!(
                "expected {rows}×{} rows, got {} values",
                self.dim,
                x.len()
            )));
        }
        let dev = crate::device::stage_device();
        let x = Tensor::from_vec(x.to_vec(), (rows, self.dim), &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        let t = Tensor::from_vec(theta.to_vec(), expected, &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        let logits = Self::logits_with(
            &t,
            &x,
            &self.hidden,
            self.dim,
            self.classes,
            self.normalize,
            NormGrad::Stopped,
        )
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        let p = candle_nn::ops::softmax(&logits, D::Minus1)
            .and_then(|p| p.to_vec2::<f32>())
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        Ok(p.into_iter()
            .map(|row| row.into_iter().map(f64::from).collect())
            .collect())
    }
}

/// Softmax probabilities of an [`MlpHeadPotential`] on one split.
pub fn predict_proba_mlp(
    table: &EmbeddingTable,
    theta: &[f32],
    hidden: &[usize],
    split: Split,
) -> Result<Vec<f32>, EmbeddingError> {
    let n = table.y(split).len();
    let pot = MlpHeadPotential::new(table, hidden)?;
    let expected = pot.flat_size();
    if theta.len() != expected {
        return Err(EmbeddingError::Shape(format!(
            "MLP head has {} values, expected {expected}",
            theta.len()
        )));
    }
    let dev = crate::device::stage_device();
    let x = Tensor::from_vec(table.x(split).to_vec(), (n, table.dim), &dev)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    let t = Tensor::from_vec(theta.to_vec(), expected, &dev)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    let logits = MlpHeadPotential::logits(&t, &x, hidden, table.dim, table.classes)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    let probs = candle_nn::ops::softmax(&logits, D::Minus1)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    probs
        .flatten_all()
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| EmbeddingError::Candle(e.to_string()))
}

/// Raw logits of an [`MlpHeadPotential`] on one split, as an `[N, C]` tensor.
///
/// Temperature scaling and categorical KL both need the pre-softmax values; the
/// returned tensor is a fresh `f32` graph node with no dependency on `theta`'s
/// storage identity, so callers that differentiate must build it from their own
/// `Var` (see [`KlHeadPotential`]).
pub fn mlp_logits(
    table: &EmbeddingTable,
    theta: &[f32],
    hidden: &[usize],
    split: Split,
) -> Result<Tensor, EmbeddingError> {
    let n = table.y(split).len();
    let pot = MlpHeadPotential::new(table, hidden)?;
    let expected = pot.flat_size();
    if theta.len() != expected {
        return Err(EmbeddingError::Shape(format!(
            "MLP head has {} values, expected {expected}",
            theta.len()
        )));
    }
    let dev = crate::device::stage_device();
    let x = Tensor::from_vec(table.x(split).to_vec(), (n, table.dim), &dev)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    let t = Tensor::from_vec(theta.to_vec(), expected, &dev)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
    MlpHeadPotential::logits(&t, &x, hidden, table.dim, table.classes)
        .map_err(|e| EmbeddingError::Candle(e.to_string()))
}

/// `(accuracy %, mean NLL, mean Brier)` of an MLP head on one split.
pub fn metrics_mlp(
    table: &EmbeddingTable,
    theta: &[f32],
    hidden: &[usize],
    split: Split,
) -> Result<(f64, f64, f64), EmbeddingError> {
    let p = predict_proba_mlp(table, theta, hidden, split)?;
    metrics_from_probs(table, &p, split)
}

impl Potential for MlpHeadPotential {
    fn n_terms(&self) -> usize {
        self.y.len()
    }

    fn mean_loss(&self, theta: &Tensor) -> f64 {
        let (x, y) = match self.tensors() {
            Ok(v) => v,
            Err(_) => return f64::INFINITY,
        };
        let onehot = match self.onehot() {
            Ok(v) => v,
            Err(_) => return f64::INFINITY,
        };
        MlpHeadPotential::logits_with(
            theta,
            &x,
            &self.hidden,
            self.dim,
            self.classes,
            self.normalize,
            NormGrad::Stopped,
        )
        .and_then(|logits| self.objective(&logits, &y, &onehot))
        .and_then(|l| l.to_scalar::<f32>())
        .map(|l| l as f64)
        .ok()
        .filter(|l| l.is_finite())
        .unwrap_or(f64::INFINITY)
    }

    fn mean_grad_with(&self, theta: &Tensor, norm: NormGrad) -> Option<Tensor> {
        let (x, y) = self.tensors().ok()?;
        let onehot = self.onehot().ok()?;
        let var = Var::from_tensor(theta).ok()?;
        let logits = MlpHeadPotential::logits_with(
            var.as_tensor(),
            &x,
            &self.hidden,
            self.dim,
            self.classes,
            self.normalize,
            norm,
        )
        .ok()?;
        let loss = self.objective(&logits, &y, &onehot).ok()?;
        let value = loss.to_scalar::<f32>().ok()?;
        if !value.is_finite() {
            return None;
        }
        let grads = loss.backward().ok()?;
        grads.get(var.as_tensor())?.flatten_all().ok()
    }

    fn label(&self) -> &'static str {
        "ultrabert-mlp-head"
    }
}

/// NLL on a fit split plus the Brier proper score on a held-out calibration
/// split.  The two terms are averaged by their row counts, so the target is
/// one potential over the same flat head vector; the calibration rows never
/// enter the fit likelihood.
#[derive(Clone, Debug)]
pub struct CalibratedMlpPotential {
    fit: MlpHeadPotential,
    cal: MlpHeadPotential,
}

impl CalibratedMlpPotential {
    pub fn new(
        fit_table: &EmbeddingTable,
        cal_table: &EmbeddingTable,
        hidden: &[usize],
    ) -> Result<Self, EmbeddingError> {
        if fit_table.dim != cal_table.dim
            || fit_table.classes != cal_table.classes
            || fit_table.train_y.is_empty()
            || cal_table.train_y.is_empty()
        {
            return Err(EmbeddingError::Shape(
                "calibration and fit tables must be non-empty and compatible".into(),
            ));
        }
        Ok(Self {
            fit: MlpHeadPotential::new_with_loss(fit_table, hidden, LossKind::Nll)?,
            cal: MlpHeadPotential::new_with_loss(cal_table, hidden, LossKind::Brier)?,
        })
    }

    pub fn flat_size(&self) -> usize {
        self.fit.flat_size()
    }
}

/// Categorical cross-entropy from a fixed teacher distribution to an MLP head:
/// `mean_i KL(t_i ‖ p_i)` over the table's training rows.
///
/// The teacher side is data — row-major probabilities on `table`'s train rows,
/// each row summing to one — and the student is the same `D → h₁ → … → C` head
/// as [`MlpHeadPotential`], so a distilled head has the same parameter vector,
/// same `flat_size`, and same serving cost as a label-trained one.  This is the
/// target of the neural categorical-KL trainer: any [`Potential`] optimizer or
/// sampler can move it.  `mean_loss` reports the KL itself (the teacher entropy
/// is a constant subtracted from the cross-entropy), so the gradient is exactly
/// that of the cross-entropy.
#[derive(Clone, Debug)]
pub struct KlHeadPotential {
    dim: usize,
    classes: usize,
    hidden: Vec<usize>,
    x: Vec<f32>,
    t: Vec<f32>,
    rows: usize,
    flat: usize,
    teacher_entropy: f64,
}

impl KlHeadPotential {
    pub fn new(
        table: &EmbeddingTable,
        hidden: &[usize],
        teacher_probs: &[f32],
    ) -> Result<Self, EmbeddingError> {
        let rows = table.train_y.len();
        let classes = table.classes;
        if rows == 0 || classes == 0 {
            return Err(EmbeddingError::Shape(
                "KL head needs a non-empty training side".into(),
            ));
        }
        if teacher_probs.len() != rows * classes {
            return Err(EmbeddingError::Shape(format!(
                "teacher has {} values, expected {} rows x {classes} classes",
                teacher_probs.len(),
                rows
            )));
        }
        let mut entropy = 0.0f64;
        for (i, row) in teacher_probs.chunks(classes).enumerate() {
            let sum: f32 = row.iter().sum();
            for &p in row {
                if !p.is_finite() || p < 0.0 {
                    return Err(EmbeddingError::Value(format!(
                        "teacher row {i} has a negative/non-finite entry"
                    )));
                }
                if p > 0.0 {
                    let p = f64::from(p);
                    entropy -= p * p.ln();
                }
            }
            if (sum - 1.0).abs() > 1e-3 {
                return Err(EmbeddingError::Value(format!(
                    "teacher row {i} sums to {sum}, not 1"
                )));
            }
        }
        let head = MlpHeadPotential::new(table, hidden)?;
        Ok(Self {
            dim: table.dim,
            classes,
            hidden: hidden.to_vec(),
            x: table.train_x.clone(),
            t: teacher_probs.to_vec(),
            rows,
            flat: head.flat_size(),
            teacher_entropy: entropy / rows as f64,
        })
    }

    pub fn flat_size(&self) -> usize {
        self.flat
    }

    /// Independent terms: one per transfer row.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The teacher distribution the head is being pulled towards.
    pub fn teacher(&self) -> &[f32] {
        &self.t
    }

    fn tensors(&self) -> Result<(Tensor, Tensor), EmbeddingError> {
        let dev = crate::device::stage_device();
        let x = Tensor::from_vec(self.x.clone(), (self.rows, self.dim), &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        let t = Tensor::from_vec(self.t.clone(), (self.rows, self.classes), &dev)
            .map_err(|e| EmbeddingError::Candle(e.to_string()))?;
        Ok((x, t))
    }

    fn cross_entropy(
        theta: &Tensor,
        x: &Tensor,
        t: &Tensor,
        hidden: &[usize],
        dim: usize,
        classes: usize,
    ) -> candle_core::Result<Tensor> {
        let logits = MlpHeadPotential::logits(theta, x, hidden, dim, classes)?;
        let log_p = candle_nn::ops::softmax(&logits, D::Minus1)?.log()?;
        let rows = x.dim(0)? as f64;
        log_p
            .broadcast_mul(t)?
            .sum(D::Minus1)?
            .sum_all()?
            .affine(-1.0 / rows, 0.0)
    }
}

impl Potential for KlHeadPotential {
    fn n_terms(&self) -> usize {
        self.rows
    }

    fn mean_loss(&self, theta: &Tensor) -> f64 {
        let Ok((x, t)) = self.tensors() else {
            return f64::INFINITY;
        };
        KlHeadPotential::cross_entropy(theta, &x, &t, &self.hidden, self.dim, self.classes)
            .and_then(|l| l.to_scalar::<f32>())
            .map(|ce| f64::from(ce) - self.teacher_entropy)
            .ok()
            .filter(|l| l.is_finite())
            .unwrap_or(f64::INFINITY)
    }

    fn mean_grad_with(&self, theta: &Tensor, _norm: NormGrad) -> Option<Tensor> {
        let (x, t) = self.tensors().ok()?;
        let var = Var::from_tensor(theta).ok()?;
        let loss = KlHeadPotential::cross_entropy(
            var.as_tensor(),
            &x,
            &t,
            &self.hidden,
            self.dim,
            self.classes,
        )
        .ok()?;
        if !loss.to_scalar::<f32>().ok()?.is_finite() {
            return None;
        }
        let grads = loss.backward().ok()?;
        grads.get(var.as_tensor())?.flatten_all().ok()
    }

    fn label(&self) -> &'static str {
        "ultrabert-mlp-head-kl"
    }
}

impl Potential for CalibratedMlpPotential {
    fn n_terms(&self) -> usize {
        self.fit.n_terms() + self.cal.n_terms()
    }

    fn mean_loss(&self, theta: &Tensor) -> f64 {
        let n_fit = self.fit.n_terms() as f64;
        let n_cal = self.cal.n_terms() as f64;
        let total = n_fit + n_cal;
        (n_fit * self.fit.mean_loss(theta) + n_cal * self.cal.mean_loss(theta)) / total
    }

    fn mean_grad_with(&self, theta: &Tensor, norm: NormGrad) -> Option<Tensor> {
        let n_fit = self.fit.n_terms() as f64;
        let n_cal = self.cal.n_terms() as f64;
        let total = n_fit + n_cal;
        let g_fit = self
            .fit
            .mean_grad_with(theta, norm)?
            .affine(n_fit / total, 0.0)
            .ok()?;
        let g_cal = self
            .cal
            .mean_grad_with(theta, norm)?
            .affine(n_cal / total, 0.0)
            .ok()?;
        g_fit.add(&g_cal).ok()
    }

    fn label(&self) -> &'static str {
        "ultrabert-mlp-fit-nll-cal-brier"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> EmbeddingTable {
        EmbeddingTable::from_rows(
            2,
            3,
            &[
                (vec![1.0, 0.0], 0, false),
                (vec![0.0, 1.0], 1, false),
                (vec![1.0, 1.0], 2, false),
                (vec![1.0, 0.0], 0, true),
                (vec![0.0, 1.0], 1, true),
            ],
        )
        .unwrap()
    }

    #[test]
    fn mlp_zero_head_is_uniform_and_gradient_matches_fd() {
        let t = tiny();
        let hidden = [4usize, 3];
        let pot = MlpHeadPotential::new(&t, &hidden).unwrap();
        assert_eq!(pot.layers(), vec![(2, 4), (4, 3), (3, 3)]);
        assert_eq!(pot.flat_size(), 2 * 4 + 4 + 4 * 3 + 3 + 3 * 3 + 3);
        let zero = vec![0.0f32; pot.flat_size()];
        let p = predict_proba_mlp(&t, &zero, &hidden, Split::Test).unwrap();
        for row in p.chunks(3) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            for &v in row {
                assert!((v - 1.0 / 3.0).abs() < 1e-6, "{v}");
            }
        }
        let mut theta = zero.clone();
        for (i, v) in theta.iter_mut().enumerate() {
            *v = 0.02 * (i as f32 * 0.41).sin();
        }
        let tensor =
            Tensor::from_vec(theta.clone(), &[theta.len()], crate::device::stage_device()).unwrap();
        let g = pot
            .mean_grad_with(&tensor, NormGrad::Exact)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let h = 1e-3f32;
        for i in [0usize, 5, 20, pot.flat_size() - 1] {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let lp = pot.mean_loss(
                &Tensor::from_vec(plus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let lm = pot.mean_loss(
                &Tensor::from_vec(minus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let fd = (lp - lm) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 3e-4,
                "coord {i}: finite difference {fd}, gradient {}",
                g[i]
            );
        }
    }

    #[test]
    fn soft_targets_reduce_to_nll_and_gradient_matches_fd() {
        // Stage 25: with one-hot targets `LossKind::Soft` must equal `LossKind::Nll` exactly,
        // and with non-trivial targets its gradient must still match a finite difference.
        let t = tiny();
        let hidden = [4usize, 3];
        let nll = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Nll).unwrap();
        let mut onehot = vec![0.0f32; t.n_train() * 3];
        for (r, &c) in t.train_y.iter().enumerate() {
            onehot[r * 3 + c as usize] = 1.0;
        }
        let same = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Nll)
            .unwrap()
            .with_soft_targets(onehot.clone())
            .unwrap();
        assert_eq!(same.loss(), LossKind::Soft);
        let mut theta = vec![0.0f32; nll.flat_size()];
        for (i, v) in theta.iter_mut().enumerate() {
            *v = 0.05 * (i as f32 * 0.37).sin();
        }
        let tensor =
            Tensor::from_vec(theta.clone(), &[theta.len()], crate::device::stage_device()).unwrap();
        let a = nll.mean_loss(&tensor);
        let b = same.mean_loss(&tensor);
        assert!((a - b).abs() < 1e-6, "one-hot soft {b} vs nll {a}");
        // A non-trivial target: the objective is cross-entropy against that distribution.
        let soft_rows: Vec<f32> = (0..t.n_train() * 3)
            .map(|i| 0.2 + 0.6 * ((i as f32) * 0.7).sin().abs())
            .map(|v| v / 1.5)
            .collect();
        let pot = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Nll)
            .unwrap()
            .with_soft_targets(soft_rows.clone())
            .unwrap();
        let g = pot
            .mean_grad_with(&tensor, NormGrad::Exact)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let h = 1e-3f32;
        for i in [0usize, 7, pot.flat_size() - 1] {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let lp = pot.mean_loss(
                &Tensor::from_vec(plus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let lm = pot.mean_loss(
                &Tensor::from_vec(minus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let fd = (lp - lm) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 3e-4,
                "coord {i}: finite difference {fd}, gradient {}",
                g[i]
            );
        }
        // A target matrix of the wrong length is refused, not silently reshaped.
        assert!(
            MlpHeadPotential::new(&t, &hidden)
                .unwrap()
                .with_soft_targets(vec![0.5; 3])
                .is_err()
        );
    }

    #[test]
    fn brier_objective_and_gradient_are_finite() {
        let t = tiny();
        let hidden = [4usize, 3];
        let pot = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Brier).unwrap();
        let zero = vec![0.0f32; pot.flat_size()];
        let at_zero = pot.mean_loss(
            &Tensor::from_vec(zero.clone(), &[zero.len()], crate::device::stage_device()).unwrap(),
        );
        assert!((at_zero - 2.0 / 3.0).abs() < 1e-6, "{at_zero}");
        let mut theta = vec![0.0f32; pot.flat_size()];
        for (i, v) in theta.iter_mut().enumerate() {
            *v = 0.02 * (i as f32 * 0.29).cos();
        }
        let tensor =
            Tensor::from_vec(theta.clone(), &[theta.len()], crate::device::stage_device()).unwrap();
        let g = pot
            .mean_grad_with(&tensor, NormGrad::Exact)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let h = 1e-3f32;
        for i in [0usize, 9, pot.flat_size() - 1] {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let lp = pot.mean_loss(
                &Tensor::from_vec(plus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let lm = pot.mean_loss(
                &Tensor::from_vec(minus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let fd = (lp - lm) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 3e-4,
                "coord {i}: {fd} vs {}",
                g[i]
            );
        }
    }

    #[test]
    fn class_weights_equalize_present_classes_and_keep_the_gradient() {
        let t = EmbeddingTable::from_rows(
            2,
            2,
            &[
                (vec![1.0, 0.0], 0, false),
                (vec![0.9, 0.1], 0, false),
                (vec![0.0, 1.0], 1, false),
                (vec![1.0, 0.0], 0, true),
            ],
        )
        .unwrap();
        let pot = MlpHeadPotential::new_with_loss(&t, &[3], LossKind::Brier)
            .unwrap()
            .with_class_weights();
        let w = pot.class_weights().unwrap();
        assert_eq!(w.len(), 3);
        assert!((w[0] - 0.75).abs() < 1e-6);
        assert!((w[1] - 0.75).abs() < 1e-6);
        assert!((w[2] - 1.5).abs() < 1e-6);
        assert!((w.iter().sum::<f32>() - 3.0).abs() < 1e-6);
        assert!((w[0] + w[1] - w[2]).abs() < 1e-6);

        let mut theta = vec![0.02f32; pot.flat_size()];
        for (i, v) in theta.iter_mut().enumerate() {
            *v = 0.02 * (i as f32 * 0.31).sin();
        }
        let tensor =
            Tensor::from_vec(theta.clone(), &[theta.len()], crate::device::stage_device()).unwrap();
        let g = pot
            .mean_grad_with(&tensor, NormGrad::Exact)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let h = 1e-3f32;
        for i in [0usize, 7, pot.flat_size() - 1] {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let lp = pot.mean_loss(
                &Tensor::from_vec(plus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let lm = pot.mean_loss(
                &Tensor::from_vec(minus, &[theta.len()], crate::device::stage_device()).unwrap(),
            );
            let fd = (lp - lm) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 3e-4,
                "weighted coord {i}: {fd} vs {}",
                g[i]
            );
        }
    }

    #[test]
    fn full_target_matches_restricted_at_zero_complement() {
        use crate::subspace::{AffineSubspace, Basis};
        use crate::target::{FullPotential, PotentialFullTarget, SubspaceTarget, ZPotential};
        let t = tiny();
        let pot = MlpHeadPotential::new(&t, &[4, 3]).unwrap();
        let p = pot.flat_size();
        let subspace =
            AffineSubspace::isotropic(vec![0.0; p], Basis::random(p, 2, 7).unwrap(), 0.05).unwrap();
        let restricted = SubspaceTarget::with_potential(subspace.clone(), 1.0, pot.clone());
        let full = PotentialFullTarget::new(subspace, 1.0, pot);
        let w = vec![0.0f32; p];
        for z in [vec![0.0, 0.0], vec![0.3, -0.7], vec![-1.2, 0.4]] {
            let a = restricted.phi(&z);
            let b = full.phi(&z, &w);
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn train_subset_is_balanced() {
        let t = tiny();
        let s = t.train_subset(1, 3).unwrap();
        assert_eq!(s.n_train(), 3);
        assert_eq!(s.n_test(), t.n_test());
        let mut seen = std::collections::BTreeSet::new();
        for &y in s.y(Split::Train) {
            seen.insert(y);
        }
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn concat_train_keeps_both_sides_and_the_test_split() {
        let t = tiny();
        let a = t.training_for_classes(&[0]).unwrap();
        let b = t.training_for_classes(&[1]).unwrap();
        let both = a.concat_train(&b).unwrap();
        assert_eq!(both.n_train(), 2);
        assert_eq!(both.y(Split::Train), &[0, 1]);
        assert_eq!(both.n_test(), t.n_test());
    }

    #[test]
    fn training_for_classes_keeps_only_the_requested_labels() {
        let t = tiny();
        let one = t.training_for_classes(&[2]).unwrap();
        assert_eq!(one.n_train(), 1);
        assert_eq!(one.y(Split::Train), &[2]);
        assert_eq!(one.n_test(), t.n_test());
        assert!(t.training_for_classes(&[]).is_err());
        assert!(t.training_for_classes(&[9]).is_err());
    }

    #[test]
    fn resplit_is_stratified_and_reproducible() {
        let t = EmbeddingTable::from_rows(
            2,
            2,
            &[
                (vec![1.0, 0.0], 0, false),
                (vec![0.9, 0.1], 0, false),
                (vec![0.8, 0.2], 0, false),
                (vec![0.0, 1.0], 1, false),
                (vec![0.1, 0.9], 1, false),
                (vec![0.2, 0.8], 1, false),
                (vec![1.0, 0.0], 0, true),
                (vec![0.0, 1.0], 1, true),
            ],
        )
        .unwrap();
        let a = t.resplit(2, 13).unwrap();
        let b = t.resplit(2, 13).unwrap();
        assert_eq!(a.n_train(), 4);
        assert_eq!(a.n_test(), 4);
        assert_eq!(a.y(Split::Train), b.y(Split::Train));
        assert_eq!(a.y(Split::Test), b.y(Split::Test));
        assert_eq!(a.y(Split::Test).iter().filter(|&&y| y == 0).count(), 2);
        assert_eq!(a.y(Split::Test).iter().filter(|&&y| y == 1).count(), 2);
        assert!(t.resplit(0, 13).is_err());
        assert!(t.resplit(4, 13).is_err());
    }

    #[test]
    fn calibration_split_holds_out_rows_and_flips_labels() {
        let t = EmbeddingTable::from_rows(
            2,
            2,
            &[
                (vec![1.0, 0.0], 0, false),
                (vec![0.9, 0.1], 0, false),
                (vec![0.8, 0.2], 0, false),
                (vec![0.0, 1.0], 1, false),
                (vec![0.1, 0.9], 1, false),
                (vec![0.2, 0.8], 1, false),
                (vec![1.0, 0.0], 0, true),
            ],
        )
        .unwrap();
        let (fit, cal, flipped) = t.calibration_split(1, 7, 1.0).unwrap();
        assert_eq!(fit.n_train(), 4);
        assert_eq!(cal.n_train(), 2);
        assert_eq!(flipped, 2);
        assert_eq!(fit.n_test(), t.n_test());
        assert_eq!(cal.n_test(), t.n_test());
        assert_eq!(cal.y(Split::Test), t.y(Split::Test));
        assert!(cal.y(Split::Train).iter().all(|&y| y == 1 || y == 0));
    }

    #[test]
    fn calibration_split_skips_a_class_that_is_absent() {
        // Two of three declared classes present: the absent one is skipped and
        // the present ones are split normally.
        let t = EmbeddingTable::from_rows(
            1,
            3,
            &[
                (vec![0.1], 0, false),
                (vec![0.2], 0, false),
                (vec![0.3], 1, false),
                (vec![0.4], 1, false),
                (vec![0.5], 0, true),
            ],
        )
        .unwrap();
        let (fit, cal, flipped) = t.calibration_split(1, 7, 0.0).unwrap();
        assert_eq!(fit.n_train(), 2);
        assert_eq!(cal.n_train(), 2);
        assert_eq!(flipped, 0);
        let mut kept = cal.y(Split::Train).to_vec();
        kept.sort_unstable();
        assert_eq!(kept, vec![0, 1]);
        // A present class with too few rows is still refused.
        assert!(t.calibration_split(2, 7, 0.0).is_err());
    }

    #[test]
    fn calibration_split_rejects_an_empty_fit_side() {
        let t = tiny();
        assert!(t.calibration_split(1, 7, 0.0).is_err());
        assert!(t.calibration_split(0, 7, 0.0).is_err());
        assert!(t.calibration_split(1, 7, 1.5).is_err());
    }

    #[test]
    fn calibrated_potential_averages_fit_nll_and_cal_brier() {
        let t = tiny();
        let hidden = [4usize, 3];
        let fit = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Nll).unwrap();
        let cal = MlpHeadPotential::new_with_loss(&t, &hidden, LossKind::Brier).unwrap();
        let both = CalibratedMlpPotential::new(&t, &t, &hidden).unwrap();
        let theta = Tensor::from_vec(
            (0..both.flat_size())
                .map(|i| 0.01 * (i as f32 * 0.17).sin())
                .collect::<Vec<_>>(),
            both.flat_size(),
            crate::device::stage_device(),
        )
        .unwrap();
        let expected = 0.5 * fit.mean_loss(&theta) + 0.5 * cal.mean_loss(&theta);
        assert!((both.mean_loss(&theta) - expected).abs() < 1e-6);
    }

    #[test]
    fn kl_head_is_the_kl_to_the_teacher_and_its_gradient_matches_fd() {
        let t = tiny();
        let hidden = [4usize, 3];
        let head = MlpHeadPotential::new(&t, &hidden).unwrap();
        let size = head.flat_size();
        // Three training rows of a valid teacher distribution.
        let teacher: [f32; 9] = [
            0.6,
            0.3,
            0.1, //
            0.2,
            0.5,
            0.3, //
            1.0 / 3.0,
            1.0 / 3.0,
            1.0 / 3.0,
        ];
        let kl = KlHeadPotential::new(&t, &hidden, &teacher).unwrap();
        assert_eq!(kl.flat_size(), size);
        assert_eq!(kl.n_terms(), 3);
        assert_eq!(kl.teacher(), &teacher);

        let mut theta = vec![0.0f32; size];
        for (i, v) in theta.iter_mut().enumerate() {
            *v = 0.02 * (i as f32 * 0.41).sin();
        }
        let tensor =
            Tensor::from_vec(theta.clone(), &[size], crate::device::stage_device()).unwrap();
        let p = predict_proba_mlp(&t, &theta, &hidden, Split::Train).unwrap();
        let mut want = 0.0f64;
        for r in 0..3 {
            for c in 0..3 {
                let tt = teacher[r * 3 + c] as f64;
                let pp = p[r * 3 + c] as f64;
                want += tt * (tt / pp).ln();
            }
        }
        want /= 3.0;
        assert!(
            (kl.mean_loss(&tensor) - want).abs() < 1e-5,
            "{} vs {want}",
            kl.mean_loss(&tensor)
        );

        let g = kl
            .mean_grad_with(&tensor, NormGrad::Exact)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let h = 1e-3f32;
        for i in [0usize, 5, 20, size - 1] {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += h;
            minus[i] -= h;
            let lp = kl.mean_loss(
                &Tensor::from_vec(plus, &[size], crate::device::stage_device()).unwrap(),
            );
            let lm = kl.mean_loss(
                &Tensor::from_vec(minus, &[size], crate::device::stage_device()).unwrap(),
            );
            let fd = (lp - lm) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 3e-4,
                "coord {i}: finite difference {fd}, gradient {}",
                g[i]
            );
        }

        // Malformed teachers are refused, not renormalised.
        assert!(KlHeadPotential::new(&t, &hidden, &[0.5, 0.5]).is_err());
        assert!(KlHeadPotential::new(&t, &hidden, &[0.0; 9]).is_err());
        // A row that sums to 0.8 is refused (the KL would not be a KL).
        assert!(
            KlHeadPotential::new(&t, &hidden, &[0.5, 0.3, 0.0, 0.2, 0.5, 0.3, 1.0, 0.0, 0.0])
                .is_err()
        );
    }

    #[test]
    fn a_bad_split_is_rejected() {
        let err = EmbeddingTable::from_rows(
            2,
            2,
            &[(vec![0.0, 0.0], 0, false), (vec![0.0, 0.0], 1, false)],
        );
        assert!(matches!(err, Err(EmbeddingError::Value(_))));
    }
}
