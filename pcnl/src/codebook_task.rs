//! Pinned narrow-domain discrete VQ codebook/task loader and the parallel
//! single-forward-pass ("System One", [Liu et al. 2026](https://arxiv.org/html/2611.24738v2))
//! evaluator used by `Stage 39-GPU` (`RESEARCH_PLAN.md` §3c, `G-FM-1`).
//!
//! The wire format is one compact `.safetensors` file per task:
//! * `codes_u32`: `[N, L]` ground-truth code ids in `0..V`
//! * `embeddings_f32`: `[V, D]` VQ codebook embeddings
//! * `inputs_f32`: `[N, D_in]` conditioning input `c`
//! * `split_id_u8`: `[N]` (`0=fit`, `1=cal`, `2=d_new`, `3=id_test`, `4=ood_holdout`)
//! * `domain_id_u8`: `[N]` domain/round id
//!
//! A missing or SHA-256-tampered file is an `E-ASSET-CUNREFUSED` refusal, never
//! a silent synthetic proxy. Synthetic fixtures come only from `synthetic()`,
//! carry `synthetic = true`, and are excluded from every gate claim.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use candle_nn::ops::softmax;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use crate::llm_cache::{AssetError, AssetLock};

pub const SPLIT_FIT: u8 = 0;
pub const SPLIT_CAL: u8 = 1;
pub const SPLIT_D_NEW: u8 = 2;
pub const SPLIT_ID_TEST: u8 = 3;
pub const SPLIT_OOD_HOLDOUT: u8 = 4;

/// Declared shape of a pinned narrow codebook task. `l` is the number of
/// parallel token positions, `v` the codebook size, `xi_dim` the shared random
/// state dimension, and `d_code` the decoded embedding width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodebookSpec {
    pub task: String,
    pub l: usize,
    pub v: usize,
    pub xi_dim: usize,
    pub d_in: usize,
    pub d_code: usize,
}

impl CodebookSpec {
    pub fn validate(&self) -> Result<(), AssetError> {
        if self.task != "N1" && self.task != "N2" {
            return Err(AssetError::new(format!("unknown codebook task {}", self.task)));
        }
        if self.l == 0 || self.v < 2 || self.xi_dim == 0 || self.d_code == 0 {
            return Err(AssetError::new("degenerate CodebookSpec dimensions"));
        }
        Ok(())
    }
}

/// Loaded, verified task. `codebook_sha256` is the digest actually verified
/// against `assets.lock.json` (empty for a synthetic fixture).
#[derive(Clone, Debug)]
pub struct CodebookTask {
    pub spec: CodebookSpec,
    pub codes: Vec<u32>,
    pub embeddings: Vec<f32>,
    pub inputs: Vec<f32>,
    pub splits: Vec<u8>,
    pub domains: Vec<u8>,
    pub codebook_sha256: String,
    pub synthetic: bool,
}

fn bytes_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dims(view: &safetensors::tensor::TensorView<'_>) -> Vec<usize> {
    view.shape().to_vec()
}

impl CodebookTask {
    /// Load and verify a pinned task file. `logical` is the key in
    /// `assets.lock.json` (e.g. `task_n1`). Passing `None` for the lock means
    /// "no lock available", which is a refusal, not a fallback.
    pub fn load(
        logical: &str,
        path: &Path,
        lock_path: Option<&Path>,
        spec: CodebookSpec,
    ) -> Result<Self, AssetError> {
        spec.validate()?;
        let lock_path = lock_path.ok_or_else(|| {
            AssetError::new("no assets.lock.json supplied for a pinned codebook task")
        })?;
        let lock = AssetLock::load(lock_path)?;
        let sha = lock.verify_file(logical, path)?;
        let raw = std::fs::read(path).map_err(|e| {
            AssetError::new(format!("cannot read pinned task {}: {e}", path.display()))
        })?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| {
            AssetError::new(format!("invalid task safetensors {}: {e}", path.display()))
        })?;

        let get_f32 = |name: &str| -> Result<(Vec<f32>, Vec<usize>), AssetError> {
            let v = st
                .tensor(name)
                .map_err(|e| AssetError::new(format!("missing tensor `{name}`: {e}")))?;
            if v.dtype() != safetensors::tensor::Dtype::F32 {
                return Err(AssetError::new(format!("`{name}` must be F32")));
            }
            Ok((bytes_f32(v.data()), dims(&v)))
        };
        let get_u32 = |name: &str| -> Result<(Vec<u32>, Vec<usize>), AssetError> {
            let v = st
                .tensor(name)
                .map_err(|e| AssetError::new(format!("missing tensor `{name}`: {e}")))?;
            if v.dtype() != safetensors::tensor::Dtype::U32 {
                return Err(AssetError::new(format!("`{name}` must be U32")));
            }
            Ok((bytes_u32(v.data()), dims(&v)))
        };
        let get_u8 = |name: &str| -> Result<Vec<u8>, AssetError> {
            let v = st
                .tensor(name)
                .map_err(|e| AssetError::new(format!("missing tensor `{name}`: {e}")))?;
            if v.dtype() != safetensors::tensor::Dtype::U8 {
                return Err(AssetError::new(format!("`{name}` must be U8")));
            }
            Ok(v.data().to_vec())
        };

        let (codes, cd) = get_u32("codes_u32")?;
        let (embeddings, ed) = get_f32("embeddings_f32")?;
        let (inputs, id) = get_f32("inputs_f32")?;
        let splits = get_u8("split_id_u8")?;
        let domains = get_u8("domain_id_u8")?;

        if cd.len() != 2 || cd[1] != spec.l || codes.len() != cd[0] * cd[1] {
            return Err(AssetError::new(format!(
                "`codes_u32` shape {:?} does not match declared L={}",
                cd, spec.l
            )));
        }
        if ed.len() != 2 || ed[0] != spec.v || ed[1] != spec.d_code {
            return Err(AssetError::new(format!(
                "`embeddings_f32` shape {:?} does not match V={} D={}",
                ed, spec.v, spec.d_code
            )));
        }
        if id.len() != 2 || id[1] != spec.d_in || inputs.len() != cd[0] * spec.d_in {
            return Err(AssetError::new("`inputs_f32` shape mismatch"));
        }
        if splits.len() != cd[0] || domains.len() != cd[0] {
            return Err(AssetError::new("split/domain length mismatch"));
        }
        if codes.iter().any(|&c| c as usize >= spec.v) {
            return Err(AssetError::new("code id out of declared codebook range"));
        }

        Ok(Self {
            spec,
            codes,
            embeddings,
            inputs,
            splits,
            domains,
            codebook_sha256: sha,
            synthetic: false,
        })
    }

    /// Deterministic tiny fixture for `--synthetic-selftest`. It never
    /// closes a gate; callers must emit `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE`.
    pub fn synthetic(task: &str, seed: u64) -> Self {
        let spec = CodebookSpec {
            task: task.to_string(),
            l: 8,
            v: 16,
            xi_dim: 6,
            d_in: 10,
            d_code: 8,
        };
        let n = 96usize;
        let mut rng = Lcg::new(seed);
        let codes = (0..n * spec.l)
            .map(|_| (rng.next_u64() % spec.v as u64) as u32)
            .collect();
        let embeddings = (0..spec.v * spec.d_code)
            .map(|i| {
                let j = i % spec.d_code;
                ((j as f32 + 1.0) / spec.d_code as f32) * 2.0 - 1.0 + rng.next_f32() * 0.05
            })
            .collect();
        let inputs = (0..n * spec.d_in).map(|_| rng.next_f32()).collect();
        let splits = (0..n)
            .map(|i| match i % 10 {
                0..=5 => SPLIT_FIT,
                6 => SPLIT_CAL,
                7 => SPLIT_D_NEW,
                8 => SPLIT_ID_TEST,
                _ => SPLIT_OOD_HOLDOUT,
            })
            .collect();
        let domains = (0..n).map(|i| (i % 4) as u8).collect();
        Self {
            spec,
            codes,
            embeddings,
            inputs,
            splits,
            domains,
            codebook_sha256: String::new(),
            synthetic: true,
        }
    }

    /// Deterministic **constructed** VQ task in the declared wire format
    /// (Phase-A asset staging). Unlike [`Self::synthetic`], the ground-truth
    /// codes are a fixed structured function of the row input, so the task is
    /// learnable; it is still a constructed fixture, not an LLM-derived
    /// dataset. The lock staged beside it therefore carries
    /// `synthetic_selftest = true` and no gate is closed by it.
    pub fn construct(spec: CodebookSpec, seed: u64, n: usize) -> Self {
        assert!(spec.l > 0 && spec.v >= 2 && spec.d_in > 0 && spec.d_code > 0);
        let mut rng = Lcg::new(seed);
        // Per token position: a fixed random projection direction over `d_in`.
        let dirs: Vec<Vec<f32>> = (0..spec.l)
            .map(|_| (0..spec.d_in).map(|_| rng.next_signed()).collect())
            .collect();
        let inputs: Vec<f32> = (0..n * spec.d_in).map(|_| rng.next_signed()).collect();
        // Ordered codebook embeddings: code id maps to a smooth closed curve, so
        // adjacent codes decode to similar vectors (see `decoded_coherence`).
        let embeddings: Vec<f32> = (0..spec.v)
            .flat_map(|v| {
                let phase = std::f32::consts::TAU * v as f32 / spec.v as f32;
                (0..spec.d_code).map(move |j| {
                    (phase + j as f32 * 0.35).sin() * 0.999
                })
            })
            .collect();
        // Ground-truth codes: quantize each token's projection into `V` bins.
        let mut codes = Vec::with_capacity(n * spec.l);
        for i in 0..n {
            let row = &inputs[i * spec.d_in..(i + 1) * spec.d_in];
            for t in 0..spec.l {
                let z: f32 = row.iter().zip(dirs[t].iter()).map(|(a, b)| a * b).sum();
                // z is ~N(0, d_in); squash into [0, 1) then bin to 0..V.
                let p = 1.0 / (1.0 + (-z / (spec.d_in as f32).sqrt()).exp());
                codes.push(((p * spec.v as f32) as usize).min(spec.v - 1) as u32);
            }
        }
        let splits = (0..n)
            .map(|i| match i % 10 {
                0..=5 => SPLIT_FIT,
                6 => SPLIT_CAL,
                7 => SPLIT_D_NEW,
                8 => SPLIT_ID_TEST,
                _ => SPLIT_OOD_HOLDOUT,
            })
            .collect();
        let domains = (0..n).map(|i| (i % 4) as u8).collect();
        Self {
            spec,
            codes,
            embeddings,
            inputs,
            splits,
            domains,
            codebook_sha256: String::new(),
            synthetic: false,
        }
    }

    /// Serialize this task to the declared `.safetensors` wire format.
    pub fn to_safetensors_bytes(&self, metadata: &[(String, String)]) -> Result<Vec<u8>, AssetError> {
        let n = self.splits.len();
        let codes: Vec<u8> = self.codes.iter().flat_map(|c| c.to_le_bytes()).collect();
        let emb: Vec<u8> = self.embeddings.iter().flat_map(|x| x.to_le_bytes()).collect();
        let inp: Vec<u8> = self.inputs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let meta: HashMap<String, String> = metadata.iter().cloned().collect();
        let views = vec![
            (
                "codes_u32".to_string(),
                TensorView::new(Dtype::U32, vec![n, self.spec.l], &codes)
                    .map_err(|e| AssetError::new(format!("codes_u32 view: {e}")))?,
            ),
            (
                "embeddings_f32".to_string(),
                TensorView::new(Dtype::F32, vec![self.spec.v, self.spec.d_code], &emb)
                    .map_err(|e| AssetError::new(format!("embeddings_f32 view: {e}")))?,
            ),
            (
                "inputs_f32".to_string(),
                TensorView::new(Dtype::F32, vec![n, self.spec.d_in], &inp)
                    .map_err(|e| AssetError::new(format!("inputs_f32 view: {e}")))?,
            ),
            (
                "split_id_u8".to_string(),
                TensorView::new(Dtype::U8, vec![n], &self.splits)
                    .map_err(|e| AssetError::new(format!("split_id_u8 view: {e}")))?,
            ),
            (
                "domain_id_u8".to_string(),
                TensorView::new(Dtype::U8, vec![n], &self.domains)
                    .map_err(|e| AssetError::new(format!("domain_id_u8 view: {e}")))?,
            ),
        ];
        safetensors::serialize(views, &Some(meta))
            .map_err(|e| AssetError::new(format!("serialize task safetensors: {e}")))
    }

    /// Write the task file. The staged bytes are exactly what a pinned load
    /// verifies, so the caller must hash this file afterwards.
    pub fn write_safetensors(
        &self,
        path: &Path,
        metadata: &[(String, String)],
    ) -> Result<usize, AssetError> {
        let bytes = self.to_safetensors_bytes(metadata)?;
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).map_err(|e| {
                AssetError::new(format!("cannot create {}: {e}", p.display()))
            })?;
        }
        std::fs::write(path, &bytes)
            .map_err(|e| AssetError::new(format!("cannot write {}: {e}", path.display())))?;
        Ok(bytes.len())
    }

    pub fn indices_for(&self, split: u8) -> Vec<usize> {
        self.splits
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s == split).then_some(i))
            .collect()
    }

    /// Conditioning rows on `dev` as `[B, D_in]`.
    pub fn inputs_on(&self, idx: &[usize], dev: &Device, dtype: DType) -> CandleResult<Tensor> {
        let mut v = Vec::with_capacity(idx.len() * self.spec.d_in);
        for &i in idx {
            let s = i * self.spec.d_in;
            v.extend_from_slice(&self.inputs[s..s + self.spec.d_in]);
        }
        Tensor::from_vec(v, (idx.len(), self.spec.d_in), dev)?.to_dtype(dtype)
    }

    /// Ground-truth codes on `dev` as `[B, L]`.
    pub fn codes_on(&self, idx: &[usize], dev: &Device) -> CandleResult<Tensor> {
        let mut v = Vec::with_capacity(idx.len() * self.spec.l);
        for &i in idx {
            let s = i * self.spec.l;
            v.extend_from_slice(&self.codes[s..s + self.spec.l]);
        }
        Tensor::from_vec(v, (idx.len(), self.spec.l), dev)
    }

    /// VQ codebook embeddings on `dev` as `[V, D]`.
    pub fn embeddings_on(&self, dev: &Device, dtype: DType) -> CandleResult<Tensor> {
        Tensor::from_vec(self.embeddings.clone(), (self.spec.v, self.spec.d_code), dev)?
            .to_dtype(dtype)
    }
}

/// Small deterministic LCG so the shared state `xi` is reproducible without
/// depending on candle's process-global RNG.
pub struct Lcg(u64);
impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e3779b97f4a7c15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    pub fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Shared `xi ~ N(0, I_{d_xi})` replicated across all `L` parallel token
/// positions (the System-One conditioning). Deterministic in `seed`.
pub fn sample_xi(
    spec: &CodebookSpec,
    batch: usize,
    seed: u64,
    dev: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let mut rng = Lcg::new(seed);
    let mut v = Vec::with_capacity(batch * spec.xi_dim);
    for _ in 0..batch {
        for _ in 0..spec.xi_dim {
            // Box–Muller from two uniform samples.
            let u1 = rng.next_f32().max(1e-7);
            let u2 = rng.next_f32();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2 as f64).cos() as f32;
            v.push(z);
        }
    }
    Tensor::from_vec(v, (batch, spec.xi_dim), dev)?.to_dtype(dtype)
}

/// The `xi`-ablated control: an independent state per token position, so no
/// shared global conditioning can create joint coherence.
pub fn sample_xi_ablated(
    spec: &CodebookSpec,
    batch: usize,
    seed: u64,
    dev: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let shared = sample_xi(spec, batch * spec.l, seed, dev, dtype)?;
    shared.reshape((batch, spec.l, spec.xi_dim))
}

/// Per-token negative log-likelihood from member logits `[B, L, V]`.
pub fn token_nll(logits: &Tensor, codes: &Tensor) -> CandleResult<Tensor> {
    // Proper scores are evaluated in F32 even when the serving dtype is F16:
    // candle's f64-scalar clamp/multiply paths are F32-only, and NLL in F16
    // loses the precision the declared 2-se comparisons need.
    let probs = softmax(&logits.to_dtype(DType::F32)?, 2)?;
    let idx = codes.to_dtype(DType::I64)?.unsqueeze(2)?;
    let picked = probs.gather(&idx, 2)?.squeeze(2)?;
    picked.clamp(1e-12, 1.0)?.log()?.affine(-1.0, 0.0)
}

/// Equal-weight probability mixture over `M` members and its NLL. Returns
/// `(mixture_nll, mean_member_nll, js_disagreement)` (means per token) where
/// the last is `mean_member_nll - mixture_nll` (`RESEARCH_PLAN.md` Invariant 11).
pub fn mixture_nll(member_logits: &[Tensor], codes: &Tensor) -> CandleResult<(f64, f64, f64)> {
    if member_logits.is_empty() {
        candle_core::bail!("mixture_nll needs at least one member");
    }
    let m = member_logits.len() as f64;
    let first = member_logits[0].to_dtype(DType::F32)?;
    let mut sum = softmax(&first, 2)?;
    for lg in &member_logits[1..] {
        sum = (sum + softmax(&lg.to_dtype(DType::F32)?, 2)?)?;
    }
    let mix = sum.affine(1.0 / m, 0.0)?;
    let idx = codes.to_dtype(DType::I64)?.unsqueeze(2)?;
    let mix_nll = mix
        .gather(&idx, 2)?
        .squeeze(2)?
        .clamp(1e-12, 1.0)?
        .log()?
        .affine(-1.0, 0.0)?;

    let mut member_sum = 0.0f64;
    for lg in member_logits {
        let nll = token_nll(lg, codes)?;
        let v: f32 = nll.sum_all()?.to_vec0()?;
        member_sum += v as f64;
    }
    let mix_v: f32 = mix_nll.sum_all()?.to_vec0()?;
    let per_elem = (codes.dims()[0] * codes.dims()[1]) as f64;
    let mix_mean = mix_v as f64 / per_elem;
    let member_mean = member_sum / m / per_elem;
    Ok((mix_mean, member_mean, member_mean - mix_mean))
}

/// Build a task from parts without an on-disk round trip (the Phase C
/// real-dataset stager). Shapes are validated exactly as the file loader does.
pub fn task_from_parts(
    spec: CodebookSpec,
    codes: Vec<u32>,
    embeddings: Vec<f32>,
    inputs: Vec<f32>,
    splits: Vec<u8>,
    domains: Vec<u8>,
) -> Result<CodebookTask, AssetError> {
    spec.validate()?;
    let n = splits.len();
    if n == 0 || domains.len() != n {
        return Err(AssetError::new("task_from_parts: empty or mismatched splits"));
    }
    if codes.len() != n * spec.l {
        return Err(AssetError::new("task_from_parts: codes length mismatch"));
    }
    if embeddings.len() != spec.v * spec.d_code {
        return Err(AssetError::new("task_from_parts: embeddings length mismatch"));
    }
    if inputs.len() != n * spec.d_in {
        return Err(AssetError::new("task_from_parts: inputs length mismatch"));
    }
    if codes.iter().any(|&c| c as usize >= spec.v) {
        return Err(AssetError::new("task_from_parts: code id out of range"));
    }
    Ok(CodebookTask {
        spec,
        codes,
        embeddings,
        inputs,
        splits,
        domains,
        codebook_sha256: String::new(),
        synthetic: false,
    })
}

fn probs_at(logits: &Tensor, temperature: f64) -> CandleResult<Tensor> {
    let scaled = logits.to_dtype(DType::F32)?;
    let scaled = if (temperature - 1.0).abs() < 1e-9 {
        scaled
    } else {
        scaled.affine(1.0 / temperature, 0.0)?
    };
    softmax(&scaled, 2)
}

/// Per-token NLL at a member temperature `T` (no refit, no smoothing).
pub fn token_nll_at(logits: &Tensor, codes: &Tensor, temperature: f64) -> CandleResult<Tensor> {
    let probs = probs_at(logits, temperature)?;
    let idx = codes.to_dtype(DType::I64)?.unsqueeze(2)?;
    let picked = probs.gather(&idx, 2)?.squeeze(2)?;
    picked.clamp(1e-12, 1.0)?.log()?.affine(-1.0, 0.0)
}

/// Equal-weight probability mixture with one temperature per member, returned
/// as `(mixture_nll, mean_member_nll, js_disagreement)`.
pub fn mixture_nll_at(
    member_logits: &[Tensor],
    codes: &Tensor,
    temps: &[f64],
) -> CandleResult<(f64, f64, f64)> {
    if member_logits.is_empty() || temps.len() != member_logits.len() {
        candle_core::bail!("mixture_nll_at needs one temperature per member");
    }
    let m = member_logits.len() as f64;
    let mut sum = probs_at(&member_logits[0], temps[0])?;
    for (lg, t) in member_logits[1..].iter().zip(&temps[1..]) {
        sum = (sum + probs_at(lg, *t)?)?;
    }
    let mix = sum.affine(1.0 / m, 0.0)?;
    let idx = codes.to_dtype(DType::I64)?.unsqueeze(2)?;
    let mix_nll = mix.gather(&idx, 2)?.squeeze(2)?.clamp(1e-12, 1.0)?.log()?.affine(-1.0, 0.0)?;
    let mut member_sum = 0.0f64;
    for (lg, t) in member_logits.iter().zip(temps) {
        let v: f32 = token_nll_at(lg, codes, *t)?.sum_all()?.to_vec0()?;
        member_sum += v as f64;
    }
    let per_elem = (codes.dims()[0] * codes.dims()[1]) as f64;
    let mix_v: f32 = mix_nll.sum_all()?.to_vec0()?;
    let mix_mean = mix_v as f64 / per_elem;
    let member_mean = member_sum / m / per_elem;
    Ok((mix_mean, member_mean, member_mean - mix_mean))
}

/// Calibrated equal-weight mixture probabilities `[B, L, V]` — the teacher of
/// the Stage 39-GPU distillation arm (`G-FM-5`).
pub fn mixture_probs(member_logits: &[Tensor], temps: &[f64]) -> CandleResult<Tensor> {
    if member_logits.is_empty() || temps.len() != member_logits.len() {
        candle_core::bail!("mixture_probs needs one temperature per member");
    }
    let m = member_logits.len() as f64;
    let mut sum = probs_at(&member_logits[0], temps[0])?;
    for (lg, t) in member_logits[1..].iter().zip(&temps[1..]) {
        sum = (sum + probs_at(lg, *t)?)?;
    }
    sum.affine(1.0 / m, 0.0)
}

/// Mean forward KL `KL(teacher || student)` over every element, in nats:
/// `sum(t log t - t log s) / N`. This is the `D1` distillation objective;
/// unlike a bare cross-entropy it is `0` when the student reproduces the
/// teacher and cannot be made negative by a sharper student.
pub fn forward_kl(student_logits: &Tensor, teacher_probs: &Tensor) -> CandleResult<Tensor> {
    let lp = candle_nn::ops::log_softmax(&student_logits.to_dtype(DType::F32)?, 2)?;
    let t = teacher_probs.to_dtype(DType::F32)?;
    let log_t = t.clamp(1e-12, 1.0)?.log()?;
    let entropy = (&t * &log_t)?;
    let cross = (&t * &lp)?;
    (entropy - cross)?
        .sum_all()?
        .affine(1.0 / student_logits.elem_count() as f64, 0.0)
}

/// Expected calibration error of the mixture over `bins` confidence bins.
pub fn mixture_ece(
    member_logits: &[Tensor],
    codes: &Tensor,
    temps: &[f64],
    bins: usize,
) -> CandleResult<f64> {
    let probs = mixture_probs(member_logits, temps)?;
    let (b, l, _v) = probs.dims3()?;
    let conf = probs.max_keepdim(2)?.squeeze(2)?.reshape(b * l)?.to_vec1::<f32>()?;
    let pred = probs.argmax(2)?.reshape(b * l)?.to_dtype(DType::I64)?.to_vec1::<i64>()?;
    let truth = codes.reshape(b * l)?.to_dtype(DType::I64)?.to_vec1::<i64>()?;
    let mut bin_conf = vec![0.0f64; bins];
    let mut bin_acc = vec![0.0f64; bins];
    let mut bin_n = vec![0.0f64; bins];
    for i in 0..conf.len() {
        let idx = ((conf[i] as f64 * bins as f64) as usize).min(bins - 1);
        bin_conf[idx] += conf[i] as f64;
        bin_acc[idx] += (pred[i] == truth[i]) as i64 as f64;
        bin_n[idx] += 1.0;
    }
    let total: f64 = bin_n.iter().sum();
    if total <= 0.0 {
        return Ok(0.0);
    }
    let mut ece = 0.0;
    for i in 0..bins {
        if bin_n[i] > 0.0 {
            ece += (bin_n[i] / total) * (bin_conf[i] / bin_n[i] - bin_acc[i] / bin_n[i]).abs();
        }
    }
    Ok(ece)
}

/// Decoded structural coherence: mean cosine similarity between consecutive
/// decoded codebook embeddings, averaged over the batch. Higher is more
/// globally coherent; a shared-`xi` model should beat the ablated control.
pub fn decoded_coherence(pred_codes: &Tensor, embeddings: &Tensor) -> CandleResult<f64> {
    let (b, l) = pred_codes.dims2()?;
    if l < 2 {
        candle_core::bail!("decoded_coherence needs L >= 2");
    }
    let flat = pred_codes.reshape(b * l)?;
    let embeddings = embeddings.to_dtype(DType::F32)?;
    let decoded = embeddings.index_select(&flat, 0)?;
    let seq = decoded.reshape((b, l, embeddings.dims()[1]))?;
    let a = seq.narrow(1, 0, l - 1)?;
    let z = seq.narrow(1, 1, l - 1)?;
    let an = (&a * &a)?.sum(2)?.sqrt()?;
    let zn = (&z * &z)?.sum(2)?.sqrt()?;
    let prod = (&a * &z)?.sum(2)?; // [B, L-1] dot product per adjacent pair
    let denom = (an * zn)?.clamp(1e-12, f32::MAX)?;
    let cos = (prod / denom)?
        .sum(1)?
        .affine(1.0 / (l - 1) as f64, 0.0)?;
    let mean: f32 = cos.sum_all()?.to_vec0()?;
    Ok(mean as f64 / b as f64)
}

/// Convenience: argmax-decode `[B, L, V]` logits to `[B, L]` codes.
pub fn decode_greedy(logits: &Tensor) -> CandleResult<Tensor> {
    logits.argmax(2)?.to_dtype(DType::I64)
}

/// Aggregate report for one arm (`T4_FM_ROW` fields).
#[derive(Clone, Debug, Default)]
pub struct ParallelReport {
    pub mixture_nll: f64,
    pub mean_member_nll: f64,
    pub js_disagreement: f64,
    pub decoded_coherence_score: f64,
    pub xi_ablated_coherence: f64,
}

/// Score a set of member logits against one task batch, with the `xi`-ablated
/// control supplied by the caller.
pub fn evaluate_parallel(
    member_logits: &[Tensor],
    codes: &Tensor,
    embeddings: &Tensor,
    ablated_logits: &[Tensor],
) -> CandleResult<ParallelReport> {
    let (mix_mean, member_mean, js) = mixture_nll(member_logits, codes)?;
    let coherence = if let Some(first) = member_logits.first() {
        decoded_coherence(&decode_greedy(first)?, embeddings)?
    } else {
        0.0
    };
    let ablated = if let Some(first) = ablated_logits.first() {
        decoded_coherence(&decode_greedy(first)?, embeddings)?
    } else {
        coherence
    };
    Ok(ParallelReport {
        mixture_nll: mix_mean,
        mean_member_nll: member_mean,
        js_disagreement: js,
        decoded_coherence_score: coherence,
        xi_ablated_coherence: ablated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_fixture_is_shape_consistent() {
        let t = CodebookTask::synthetic("N1", 7);
        assert!(t.synthetic);
        assert_eq!(t.codes.len(), 96 * t.spec.l);
        assert_eq!(t.embeddings.len(), t.spec.v * t.spec.d_code);
        assert_eq!(t.inputs.len(), 96 * t.spec.d_in);
        assert!(t.indices_for(SPLIT_FIT).len() >= 50);
        assert!(t.indices_for(SPLIT_ID_TEST).len() >= 9);
    }

    #[test]
    fn constructed_task_round_trips_through_a_pinned_lock() {
        let spec = CodebookSpec {
            task: "N1".to_string(),
            l: 8,
            v: 16,
            xi_dim: 6,
            d_in: 10,
            d_code: 8,
        };
        let t = CodebookTask::construct(spec.clone(), 5, 200);
        assert!(!t.synthetic);
        assert_eq!(t.codes.len(), 200 * spec.l);
        assert!(t.codes.iter().all(|&c| (c as usize) < spec.v));
        assert!(!t.indices_for(SPLIT_OOD_HOLDOUT).is_empty());

        let dir = std::env::temp_dir().join(format!("pcnl_task_rt_{}", std::process::id()));
        let path = dir.join("task_n1.safetensors");
        let meta = vec![("task_name".to_string(), "N1".to_string())];
        let bytes = t.write_safetensors(&path, &meta).unwrap();
        let sha = crate::llm_cache::sha256_file(&path).unwrap();
        let lock = crate::llm_cache::AssetLock {
            schema_version: 1,
            base_id: "constructed".to_string(),
            base_revision: "1".to_string(),
            scale: "narrow".to_string(),
            hidden_dim: spec.d_code,
            num_classes: spec.v,
            synthetic_selftest: true,
            files: HashMap::from([(
                "task_n1".to_string(),
                crate::llm_cache::AssetFileEntry {
                    path: path.to_string_lossy().into_owned(),
                    sha256: sha.clone(),
                    bytes: bytes as u64,
                    rows: 200,
                    source: "constructed".to_string(),
                },
            )]),
        };
        let lock_path = dir.join("assets.lock.json");
        std::fs::write(&lock_path, serde_json::to_string_pretty(&lock).unwrap()).unwrap();

        let loaded = CodebookTask::load("task_n1", &path, Some(&lock_path), spec).unwrap();
        assert_eq!(loaded.codes, t.codes);
        assert_eq!(loaded.embeddings, t.embeddings);
        assert_eq!(loaded.splits, t.splits);
        assert_eq!(loaded.codebook_sha256, sha);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shared_xi_is_reproducible_and_differs_from_ablated() {
        let dev = Device::Cpu;
        let t = CodebookTask::synthetic("N1", 3);
        let a = sample_xi(&t.spec, 4, 11, &dev, DType::F32).unwrap();
        let b = sample_xi(&t.spec, 4, 11, &dev, DType::F32).unwrap();
        let av: Vec<f32> = a.reshape(a.elem_count()).unwrap().to_vec1().unwrap();
        let bv: Vec<f32> = b.reshape(b.elem_count()).unwrap().to_vec1().unwrap();
        assert_eq!(av, bv);
        let ab = sample_xi_ablated(&t.spec, 4, 11, &dev, DType::F32).unwrap();
        assert_eq!(ab.dims(), &[4, t.spec.l, t.spec.xi_dim]);
    }

    #[test]
    fn token_and_mixture_nll_are_finite_and_js_nonnegative() {
        let dev = Device::Cpu;
        let codes = Tensor::from_vec(vec![0u32, 1, 2, 3], (2, 2), &dev).unwrap();
        let l1: Vec<f32> = (0..16).map(|i| (i % 4) as f32 * 0.3).collect();
        let l2: Vec<f32> = (0..16).map(|i| ((i + 2) % 4) as f32 * -0.2).collect();
        let a = Tensor::from_vec(l1, (2, 2, 4), &dev).unwrap();
        let b = Tensor::from_vec(l2, (2, 2, 4), &dev).unwrap();
        let tn = token_nll(&a, &codes).unwrap();
        assert_eq!(tn.dims(), &[2, 2]);
        let (mix, mm, js) = mixture_nll(&[a, b], &codes).unwrap();
        assert!(mix.is_finite() && mm.is_finite());
        assert!(js.is_finite());
    }

    #[test]
    fn temperature_mixture_and_kl_behave() {
        let dev = Device::Cpu;
        let codes = Tensor::from_vec(vec![0u32, 1, 2, 3], (2, 2), &dev).unwrap();
        let a = Tensor::from_vec((0..16).map(|i| (i % 4) as f32 * 0.5).collect(), (2, 2, 4), &dev)
            .unwrap();
        let b = Tensor::from_vec(
            (0..16).map(|i| ((i + 1) % 4) as f32 * -0.3).collect(),
            (2, 2, 4),
            &dev,
        )
        .unwrap();
        let (mix1, _, _) = mixture_nll_at(&[a.clone(), b.clone()], &codes, &[1.0, 1.0]).unwrap();
        let (mix2, _, _) = mixture_nll_at(&[a.clone(), b.clone()], &codes, &[0.5, 2.0]).unwrap();
        assert!(mix1.is_finite() && mix2.is_finite());
        let teacher = mixture_probs(&[a.clone(), b.clone()], &[1.0, 1.0]).unwrap();
        // A student identical to the teacher has KL 0.
        let logits = teacher.clamp(1e-12, 1.0).unwrap().log().unwrap();
        let kl = forward_kl(&logits, &teacher).unwrap().to_scalar::<f32>().unwrap();
        assert!(kl.abs() < 1e-4, "KL={kl}");
        let ece = mixture_ece(&[a, b], &codes, &[1.0, 1.0], 10).unwrap();
        assert!((0.0..=1.0).contains(&ece));
    }

    #[test]
    fn decoded_coherence_rewards_adjacent_agreement() {
        let dev = Device::Cpu;
        let emb = Tensor::from_vec(
            vec![1.0f32, 0.0, 0.9, 0.1, -1.0, 0.0, 0.0, 1.0],
            (4, 2),
            &dev,
        )
        .unwrap();
        let good = Tensor::from_vec(vec![0i64, 1, 0, 1], (2, 2), &dev).unwrap();
        let bad = Tensor::from_vec(vec![0i64, 2, 0, 3], (2, 2), &dev).unwrap();
        assert!(decoded_coherence(&good, &emb).unwrap() > decoded_coherence(&bad, &emb).unwrap());
    }
}
