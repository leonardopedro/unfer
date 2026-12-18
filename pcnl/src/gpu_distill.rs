//! Mode B GPU/device ensemble training, proper-scoring metrics (including
//! Jensen–Shannon disagreement decomposition), and single-student distillation
//! engines `D1`, `D2`, and `D3` (`plan §3c–§3d`, Stages 32–37).

use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor, Var};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::bayes::equal_weight_predictive;
use crate::distill::fit_temperature;
use crate::ensemble_diag::{
    brier_multiclass, ece_multiclass, effective_rank, js_dark_knowledge_gap, tv_distance,
};
use crate::gpu_ensemble::StackedAdapters;
use crate::gpu_optim::GpuAdam;
use crate::gpu_quant::gpu_block_roundtrip;

#[derive(Clone, Debug)]
pub struct ConfigAxisSpec {
    pub rank: usize,
    pub normalized: bool,
    pub data_shard_parts: usize,
    pub prompt_bias_scale: f64,
    pub alpha: f64,
    pub seed: u64,
    pub steps: usize,
    pub lr: f64,
    pub lambda: f64,
    pub bandwidth_eta: f64,
}

impl Default for ConfigAxisSpec {
    fn default() -> Self {
        Self {
            rank: 8,
            normalized: false,
            data_shard_parts: 1,
            prompt_bias_scale: 0.0,
            alpha: 0.5,
            seed: 101,
            steps: 30,
            lr: 5e-3,
            lambda: 0.0,
            bandwidth_eta: 0.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EnsembleMetrics {
    pub nll: f64,
    pub mean_member_nll: f64,
    pub js_disagreement: f64,
    pub brier: f64,
    pub ece: f64,
    pub accuracy: f64,
    pub pairwise_tv: f64,
    pub effective_rank: f64,
    pub entropy: f64,
}

/// Active matmul dtype on device (`F16` on CUDA Tensor Cores when requested; `F32` on CPU
/// where half-precision matmul is not uniformly supported).
pub fn active_compute_dtype(dev: &Device, prefer_f16: bool) -> DType {
    if prefer_f16 && dev.is_cuda() {
        DType::F16
    } else {
        DType::F32
    }
}

/// Compute strictly proper-scoring ensemble metrics under Invariant 11 (equal-weight
/// probability mixture) plus exact Jensen–Shannon disagreement decomposition.
/// `member_probs` has shape `[M][N][C]`.
pub fn compute_ensemble_metrics(
    member_probs: &[Vec<Vec<f64>>],
    labels: &[usize],
) -> EnsembleMetrics {
    let m = member_probs.len();
    let n = labels.len();
    if m == 0 || n == 0 {
        return EnsembleMetrics {
            nll: 0.0,
            mean_member_nll: 0.0,
            js_disagreement: 0.0,
            brier: 0.0,
            ece: 0.0,
            accuracy: 0.0,
            pairwise_tv: 0.0,
            effective_rank: 1.0,
            entropy: 0.0,
        };
    }

    let mut mix_probs = Vec::with_capacity(n);
    let mut member_nll_sum = 0.0f64;
    let mut mix_nll_sum = 0.0f64;
    let mut entropy_sum = 0.0f64;
    let mut correct = 0usize;

    for row_i in 0..n {
        let y = labels[row_i];
        let row_members: Vec<&[f64]> = member_probs.iter().map(|mk| mk[row_i].as_slice()).collect();
        for mk in &row_members {
            member_nll_sum -= mk[y].max(1e-12).ln();
        }
        let mix = equal_weight_predictive(&row_members);
        mix_nll_sum -= mix[y].max(1e-12).ln();
        let pred = mix
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        if pred == y {
            correct += 1;
        }
        let h: f64 = mix
            .iter()
            .map(|&p| if p > 1e-12 { -p * p.ln() } else { 0.0 })
            .sum();
        entropy_sum += h;
        mix_probs.push(mix);
    }

    let mean_member_nll = member_nll_sum / (m * n) as f64;
    let nll = mix_nll_sum / n as f64;
    // Exact identity: mean_member_nll - mixture_nll == JS(p_1,...,p_M) >= 0.
    let js_disagreement = (mean_member_nll - nll).max(0.0);
    let brier = brier_multiclass(&mix_probs, labels).unwrap_or(0.0);
    let (ece, _) = ece_multiclass(&mix_probs, labels).unwrap_or((0.0, 0.0));
    let accuracy = correct as f64 / n as f64;

    let pairwise_tv = if m < 2 {
        0.0
    } else {
        let mut tv_acc = 0.0;
        let mut pairs = 0usize;
        for row_i in 0..n {
            let rows: Vec<&[f64]> = member_probs.iter().map(|mk| mk[row_i].as_slice()).collect();
            for a in 0..m {
                for b in (a + 1)..m {
                    tv_acc += tv_distance(rows[a], rows[b]).unwrap_or(0.0);
                    pairs += 1;
                }
            }
        }
        tv_acc / pairs.max(1) as f64
    };

    let flat_members: Vec<Vec<f64>> = member_probs
        .iter()
        .map(|mk| mk.iter().flat_map(|r| r.iter().copied()).collect())
        .collect();
    let eff_rank = effective_rank(&flat_members).unwrap_or(1.0);

    EnsembleMetrics {
        nll,
        mean_member_nll,
        js_disagreement,
        brier,
        ece,
        accuracy,
        pairwise_tv,
        effective_rank: eff_rank,
        entropy: entropy_sum / n as f64,
    }
}

pub struct ModeBEnsemble {
    pub adapters: StackedAdapters,
    pub bias: Var, // [M, C] prompt/configuration shift
    pub normalized: bool,
    pub alpha: f64,
    pub temps: Vec<f64>,
}

fn normalize_adapters(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    let na = a.sqr()?.sum_keepdim((1, 2))?.sqrt()?.affine(1.0, 1e-6)?;
    let nb = b.sqr()?.sum_keepdim((1, 2))?.sqrt()?.affine(1.0, 1e-6)?;
    Ok((a.broadcast_div(&na)?, b.broadcast_div(&nb)?))
}

#[allow(clippy::too_many_arguments)]
fn forward_member_logits_raw(
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    x: &Tensor,
    base_logits: &Tensor,
    normalized: bool,
    alpha: f64,
    compute_dtype: DType,
) -> Result<Tensor> {
    let (m, _, _) = a.dims3()?;
    let (n, din) = x.dims2()?;
    let c = base_logits.dims2()?.1;

    let (aa, bb) = if normalized {
        normalize_adapters(a, b)?
    } else {
        (a.clone(), b.clone())
    };
    let xs = x
        .to_dtype(compute_dtype)?
        .unsqueeze(0)?
        .broadcast_as((m, n, din))?;
    let a_c = aa.to_dtype(compute_dtype)?;
    let b_c = bb.to_dtype(compute_dtype)?;
    let delta = xs
        .broadcast_matmul(&a_c)?
        .broadcast_matmul(&b_c)?
        .to_dtype(DType::F32)?;
    let base32 = base_logits
        .to_dtype(DType::F32)?
        .unsqueeze(0)?
        .broadcast_as((m, n, c))?;
    let bias32 = bias
        .to_dtype(DType::F32)?
        .unsqueeze(1)?
        .broadcast_as((m, n, c))?;
    let sum = (base32 + delta.affine(alpha, 0.0)?)?;
    sum + bias32
}

pub fn train_mode_b_ensemble(
    x_fit: &Tensor,
    base_logits_fit: &Tensor,
    y_fit: &[usize],
    m: usize,
    spec: &ConfigAxisSpec,
    dev: &Device,
    prefer_f16: bool,
) -> Result<ModeBEnsemble> {
    let compute_dtype = active_compute_dtype(dev, prefer_f16);
    let (n, din) = x_fit.dims2()?;
    let c = base_logits_fit.dims2()?.1;
    let mut rng = StdRng::seed_from_u64(spec.seed);

    let mut a_init = vec![0.0f32; m * din * spec.rank];
    let mut b_init = vec![0.0f32; m * spec.rank * c];
    let mut bias_init = vec![0.0f32; m * c];
    let scale_a = (1.0 / (din as f64).sqrt()) * 0.05;
    let scale_b = 0.05;
    for v in &mut a_init {
        *v = (rng.random::<f64>() * 2.0 - 1.0) as f32 * scale_a as f32;
    }
    for v in &mut b_init {
        *v = (rng.random::<f64>() * 2.0 - 1.0) as f32 * scale_b as f32;
    }
    if spec.prompt_bias_scale > 0.0 {
        for v in &mut bias_init {
            *v = (rng.random::<f64>() * 2.0 - 1.0) as f32 * spec.prompt_bias_scale as f32;
        }
    }

    let a_var = Var::from_tensor(&Tensor::from_vec(a_init, (m, din, spec.rank), dev)?)?;
    let b_var = Var::from_tensor(&Tensor::from_vec(b_init, (m, spec.rank, c), dev)?)?;
    let bias_var = Var::from_tensor(&Tensor::from_vec(bias_init, (m, c), dev)?)?;

    let mut one_hot = vec![0.0f32; m * n * c];
    let mut mask_vals = vec![1.0f32; m * n];
    let parts = spec.data_shard_parts.max(1);
    for k in 0..m {
        for i in 0..n {
            let keep = if parts <= 1 {
                true
            } else {
                // Disjoint/overlapping deterministic shard mask across members (Stage 19 principle).
                (i + k) % parts != 0
            };
            if !keep {
                mask_vals[k * n + i] = 0.0;
            }
            let y = y_fit[i];
            if y < c {
                one_hot[(k * n + i) * c + y] = 1.0;
            }
        }
    }
    let y_oh = Tensor::from_vec(one_hot, (m, n, c), dev)?;
    let mask_t = Tensor::from_vec(mask_vals, (m, n), dev)?;
    let denom = mask_t.sum_all()?.to_scalar::<f32>()?.max(1.0) as f64;

    let mut opt_a = GpuAdam::new(&[m, din, spec.rank], dev, spec.lr)?;
    let mut opt_b = GpuAdam::new(&[m, spec.rank, c], dev, spec.lr)?;
    let mut opt_bias = GpuAdam::new(&[m, c], dev, spec.lr)?;

    let adapters_for_rep = StackedAdapters {
        a: a_var.clone(),
        b: b_var.clone(),
        m,
        din,
        rank: spec.rank,
        dout: c,
    };

    for _step in 0..spec.steps {
        let logits = forward_member_logits_raw(
            adapters_for_rep.a.as_tensor(),
            adapters_for_rep.b.as_tensor(),
            bias_var.as_tensor(),
            x_fit,
            base_logits_fit,
            spec.normalized,
            spec.alpha,
            compute_dtype,
        )?;
        let log_probs = candle_nn::ops::log_softmax(&logits, 2)?;
        let per_row_nll = (y_oh.clone() * log_probs)?.sum(2)?.neg()?; // [M, N]
        let masked_nll = (per_row_nll * mask_t.clone())?;
        let mut loss = masked_nll.sum_all()?.affine(1.0 / denom, 0.0)?;
        if spec.lambda > 0.0 && m >= 2 {
            // Add GPU-resident adapter delta repulsion norm penalty inside computation graph.
            let delta = adapters_for_rep
                .a
                .as_tensor()
                .broadcast_matmul(adapters_for_rep.b.as_tensor())?; // [M, din, C]
            let flat = delta.reshape((m, din * c))?;
            let sq = flat.matmul(&flat.t()?)?;
            let dnorm = flat.sqr()?.sum(1)?;
            let dist_sq = dnorm
                .unsqueeze(1)?
                .broadcast_add(&dnorm.unsqueeze(0)?)?
                .broadcast_sub(&sq.affine(2.0, 0.0)?)?;
            let h2 = (spec.bandwidth_eta * spec.bandwidth_eta).max(1e-4) * (din * c) as f64 * 0.01;
            let rep = dist_sq.affine(-1.0 / (2.0 * h2), 0.0)?.exp()?.mean_all()?;
            loss = (loss + rep.affine(spec.lambda, 0.0)?)?;
        }
        let grads = loss.backward()?;
        if let Some(ga) = grads.get(&adapters_for_rep.a) {
            opt_a.step(&adapters_for_rep.a, ga)?;
        }
        if let Some(gb) = grads.get(&adapters_for_rep.b) {
            opt_b.step(&adapters_for_rep.b, gb)?;
        }
        if spec.prompt_bias_scale > 0.0
            && let Some(gbias) = grads.get(&bias_var)
        {
            opt_bias.step(&bias_var, gbias)?;
        }
    }

    Ok(ModeBEnsemble {
        adapters: adapters_for_rep,
        bias: bias_var,
        normalized: spec.normalized,
        alpha: spec.alpha,
        temps: vec![1.0; m],
    })
}

impl ModeBEnsemble {
    pub fn member_logits_vec(
        &self,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        self.member_logits_with_weights(
            self.adapters.a.as_tensor(),
            self.adapters.b.as_tensor(),
            x,
            base_logits,
            compute_dtype,
        )
    }

    fn member_logits_with_weights(
        &self,
        a: &Tensor,
        b: &Tensor,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let logits = forward_member_logits_raw(
            a,
            b,
            self.bias.as_tensor(),
            x,
            base_logits,
            self.normalized,
            self.alpha,
            compute_dtype,
        )?;
        let (m, n, c) = logits.dims3()?;
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![vec![vec![0.0f64; c]; n]; m];
        for k in 0..m {
            for i in 0..n {
                for j in 0..c {
                    out[k][i][j] = flat[(k * n + i) * c + j] as f64;
                }
            }
        }
        Ok(out)
    }

    pub fn calibrate_members(
        &mut self,
        cal_x: &Tensor,
        cal_base_logits: &Tensor,
        cal_labels: &[usize],
        compute_dtype: DType,
    ) -> Result<()> {
        let raw = self.member_logits_vec(cal_x, cal_base_logits, compute_dtype)?;
        for (k, logits_k) in raw.iter().enumerate() {
            let t_opt = fit_temperature(logits_k, cal_labels)
                .map(|(t, _)| t.clamp(0.5, 5.0))
                .unwrap_or(1.0);
            self.temps[k] = t_opt;
        }
        Ok(())
    }

    pub fn predict_member_probs(
        &self,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let raw = self.member_logits_vec(x, base_logits, compute_dtype)?;
        Ok(apply_temperatures(&raw, &self.temps))
    }

    /// Evaluate served quantization (`bits`, `block_size`, `restore_radius`, optional `swap_members`),
    /// returning both raw-served metrics and post-quantization $T_k$-refit metrics plus quantized
    /// `dot_snr_db`, `rho`, and `rel_frob_err`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_served_quantization(
        &self,
        cal_x: &Tensor,
        cal_base_logits: &Tensor,
        cal_labels: &[usize],
        eval_x: &Tensor,
        eval_base_logits: &Tensor,
        eval_labels: &[usize],
        bits: Option<u8>,
        block_size: usize,
        restore_radius: bool,
        swap_members: bool,
        compute_dtype: DType,
    ) -> Result<ServedQuantEval> {
        let m = self.adapters.m;
        let (a_base, b_base) = if self.normalized {
            normalize_adapters(self.adapters.a.as_tensor(), self.adapters.b.as_tensor())?
        } else {
            (
                self.adapters.a.as_tensor().clone(),
                self.adapters.b.as_tensor().clone(),
            )
        };

        let (a_work, b_work) = if swap_members && m >= 2 {
            let mut perm_a = Vec::with_capacity(m);
            let mut perm_b = Vec::with_capacity(m);
            for k in 0..m {
                let src = (k + 1) % m;
                perm_a.push(a_base.narrow(0, src, 1)?);
                perm_b.push(b_base.narrow(0, src, 1)?);
            }
            (
                Tensor::cat(&perm_a.iter().collect::<Vec<_>>(), 0)?,
                Tensor::cat(&perm_b.iter().collect::<Vec<_>>(), 0)?,
            )
        } else {
            (a_base, b_base)
        };

        let (a_q, b_q, rho, rel_err, snr_db) = if let Some(b_bits) = bits {
            let rep_a = gpu_block_roundtrip(
                &a_work.reshape((m * self.adapters.din, self.adapters.rank))?,
                b_bits,
                block_size,
                restore_radius,
                Some(eval_x),
            )?;
            let rep_b = gpu_block_roundtrip(&b_work, b_bits, block_size, restore_radius, None)?;
            (
                rep_a
                    .tensor
                    .reshape((m, self.adapters.din, self.adapters.rank))?,
                rep_b.tensor,
                0.5 * (rep_a.rho + rep_b.rho),
                0.5 * (rep_a.rel_frob_err + rep_b.rel_frob_err),
                rep_a.dot_snr_db,
            )
        } else {
            (a_work, b_work, 1.0, 0.0, 99.0)
        };

        let eval_raw =
            self.member_logits_with_weights(&a_q, &b_q, eval_x, eval_base_logits, compute_dtype)?;
        let raw_probs = apply_temperatures(&eval_raw, &self.temps);
        let raw_metrics = compute_ensemble_metrics(&raw_probs, eval_labels);

        let cal_raw =
            self.member_logits_with_weights(&a_q, &b_q, cal_x, cal_base_logits, compute_dtype)?;
        let mut refit_temps = vec![1.0; m];
        for (k, logits_k) in cal_raw.iter().enumerate() {
            refit_temps[k] = fit_temperature(logits_k, cal_labels)
                .map(|(t, _)| t.clamp(0.5, 5.0))
                .unwrap_or(1.0);
        }
        let refit_probs = apply_temperatures(&eval_raw, &refit_temps);
        let refit_metrics = compute_ensemble_metrics(&refit_probs, eval_labels);

        Ok(ServedQuantEval {
            raw_metrics,
            refit_metrics,
            rho,
            rel_frob_err: rel_err,
            dot_snr_db: snr_db,
        })
    }

    pub fn predict_mixture_tensor(
        &self,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Tensor> {
        let logits = forward_member_logits_raw(
            self.adapters.a.as_tensor(),
            self.adapters.b.as_tensor(),
            self.bias.as_tensor(),
            x,
            base_logits,
            self.normalized,
            self.alpha,
            compute_dtype,
        )?;
        let (m, n, c) = logits.dims3()?;
        let t_vals: Vec<f32> = self.temps.iter().map(|&t| (1.0 / t) as f32).collect();
        let inv_t =
            Tensor::from_vec(t_vals, (m, 1, 1), logits.device())?.broadcast_as((m, n, c))?;
        let scaled = (logits * inv_t)?;
        let probs = candle_nn::ops::softmax(&scaled, 2)?;
        probs.mean(0) // [N, C] equal-weight mixture on device
    }
}

#[derive(Clone, Debug)]
pub struct ServedQuantEval {
    pub raw_metrics: EnsembleMetrics,
    pub refit_metrics: EnsembleMetrics,
    pub rho: f64,
    pub rel_frob_err: f64,
    pub dot_snr_db: f64,
}

fn apply_temperatures(raw_logits: &[Vec<Vec<f64>>], temps: &[f64]) -> Vec<Vec<Vec<f64>>> {
    raw_logits
        .iter()
        .zip(temps)
        .map(|(mk, &t)| {
            mk.iter()
                .map(|row| {
                    let max = row.iter().map(|&v| v / t).fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = row.iter().map(|&v| (v / t - max).exp()).collect();
                    let s: f64 = exps.iter().sum::<f64>().max(1e-12);
                    exps.into_iter().map(|e| e / s).collect()
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Debug)]
pub enum DistillEngine {
    D1CachedKl,
    D2OnlineKl,
    D3PeerRlcd { kappa_dist: f64, h_floor: f64 },
}

impl DistillEngine {
    pub fn name(&self) -> &'static str {
        match self {
            Self::D1CachedKl => "D1",
            Self::D2OnlineKl => "D2",
            Self::D3PeerRlcd { .. } => "D3",
        }
    }
}

pub struct ModeBStudent {
    pub a: Var,
    pub b: Var,
    pub bias: Var,
    pub alpha: f64,
    pub temperature: f64,
}

#[derive(Clone, Debug)]
pub struct StudentReport {
    pub engine: String,
    pub metrics_id: EnsembleMetrics,
    pub metrics_ood: Option<EnsembleMetrics>,
    pub jsd_teacher_id: f64,
    pub js_retained_id: f64,
    pub temperature: f64,
    pub reward_mean: Option<f64>,
    pub kappa_dist: Option<f64>,
    pub entropy_student: f64,
    pub h_floor_ok: bool,
    pub wall_seconds: f64,
}

impl ModeBStudent {
    pub fn logits_tensor(
        &self,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Tensor> {
        let x_c = x.to_dtype(compute_dtype)?;
        let a_c = self.a.as_tensor().to_dtype(compute_dtype)?;
        let b_c = self.b.as_tensor().to_dtype(compute_dtype)?;
        let delta = x_c.matmul(&a_c)?.matmul(&b_c)?.to_dtype(DType::F32)?;
        let base32 = base_logits.to_dtype(DType::F32)?;
        let bias32 = self.bias.as_tensor().broadcast_as(base32.shape())?;
        let sum = (base32 + delta.affine(self.alpha, 0.0)?)?;
        sum + bias32
    }

    pub fn probs_vec(
        &self,
        x: &Tensor,
        base_logits: &Tensor,
        compute_dtype: DType,
    ) -> Result<Vec<Vec<f64>>> {
        let logits = self.logits_tensor(x, base_logits, compute_dtype)?;
        let (n, c) = logits.dims2()?;
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            raw.push((0..c).map(|j| flat[i * c + j] as f64).collect::<Vec<f64>>());
        }
        Ok(apply_temperatures(&[raw], &[self.temperature]).remove(0))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn distill_single_student(
    teacher: &ModeBEnsemble,
    transfer_x: &Tensor,
    transfer_base_logits: &Tensor,
    cal_x: &Tensor,
    cal_base_logits: &Tensor,
    cal_labels: &[usize],
    id_x: &Tensor,
    id_base_logits: &Tensor,
    id_labels: &[usize],
    ood: Option<(&Tensor, &Tensor, &[usize])>,
    teacher_id_metrics: &EnsembleMetrics,
    engine: &DistillEngine,
    rank_s: usize,
    steps: usize,
    lr: f64,
    seed: u64,
    dev: &Device,
    prefer_f16: bool,
) -> Result<(ModeBStudent, StudentReport)> {
    let t0 = Instant::now();
    let compute_dtype = active_compute_dtype(dev, prefer_f16);
    let (n_tr, din) = transfer_x.dims2()?;
    let c = transfer_base_logits.dims2()?.1;
    let mut rng = StdRng::seed_from_u64(seed);
    let a_init: Vec<f32> = (0..din * rank_s)
        .map(|_| (rng.random::<f64>() * 2.0 - 1.0) as f32 * 0.03)
        .collect();
    let b_init: Vec<f32> = (0..rank_s * c)
        .map(|_| (rng.random::<f64>() * 2.0 - 1.0) as f32 * 0.03)
        .collect();
    let student_a = Var::from_tensor(&Tensor::from_vec(a_init, (din, rank_s), dev)?)?;
    let student_b = Var::from_tensor(&Tensor::from_vec(b_init, (rank_s, c), dev)?)?;
    let student_bias = Var::from_tensor(&Tensor::zeros((1, c), DType::F32, dev)?)?;

    let mut opt_a = GpuAdam::new(&[din, rank_s], dev, lr)?;
    let mut opt_b = GpuAdam::new(&[rank_s, c], dev, lr)?;
    let mut opt_bias = GpuAdam::new(&[1, c], dev, lr)?;

    let cached_teacher_probs = match engine {
        DistillEngine::D1CachedKl => Some(
            teacher
                .predict_mixture_tensor(transfer_x, transfer_base_logits, compute_dtype)?
                .detach(),
        ),
        _ => None,
    };

    let alpha = teacher.alpha;
    let mut last_reward: Option<f64> = None;
    let mut kappa_val: Option<f64> = None;

    let batch = n_tr.clamp(1, 256);
    for step in 0..steps {
        let start = (step * batch) % n_tr;
        let len = batch.min(n_tr - start);
        let xb = transfer_x.narrow(0, start, len)?;
        let lb = transfer_base_logits.narrow(0, start, len)?;

        let p_teacher = match &cached_teacher_probs {
            Some(cached) => cached.narrow(0, start, len)?,
            None => teacher
                .predict_mixture_tensor(&xb, &lb, compute_dtype)?
                .detach(),
        };

        let x_c = xb.to_dtype(compute_dtype)?;
        let a_c = student_a.as_tensor().to_dtype(compute_dtype)?;
        let b_c = student_b.as_tensor().to_dtype(compute_dtype)?;
        let delta = x_c.matmul(&a_c)?.matmul(&b_c)?.to_dtype(DType::F32)?;
        let logits_s = ((lb.to_dtype(DType::F32)? + delta.affine(alpha, 0.0)?)?
            + student_bias.as_tensor().broadcast_as((len, c))?)?;

        let log_q = candle_nn::ops::log_softmax(&logits_s, 1)?;
        let q = candle_nn::ops::softmax(&logits_s, 1)?;
        let p_safe = p_teacher.clamp(1e-7f32, 1.0f32)?;
        let log_p = p_safe.log()?;
        let kl = (p_safe * (log_p - log_q.clone())?)?.sum(1)?.mean_all()?;

        let loss = match engine {
            DistillEngine::D1CachedKl | DistillEngine::D2OnlineKl => kl,
            DistillEngine::D3PeerRlcd { kappa_dist, .. } => {
                // External ensemble critic scores student policy rollouts in closed form:
                // E_{a~q}[log p_prior(a|x)] - kappa * KL(p_prior || q).
                kappa_val = Some(*kappa_dist);
                let reward = (q * p_teacher.clamp(1e-7f32, 1.0f32)?.log()?)?
                    .sum(1)?
                    .mean_all()?;
                last_reward = Some(reward.to_scalar::<f32>()? as f64);
                (kl.affine(*kappa_dist, 0.0)? - reward)?
            }
        };

        let grads = loss.backward()?;
        if let Some(ga) = grads.get(&student_a) {
            opt_a.step(&student_a, ga)?;
        }
        if let Some(gb) = grads.get(&student_b) {
            opt_b.step(&student_b, gb)?;
        }
        if let Some(gbias) = grads.get(&student_bias) {
            opt_bias.step(&student_bias, gbias)?;
        }
    }

    let mut student = ModeBStudent {
        a: student_a,
        b: student_b,
        bias: student_bias,
        alpha,
        temperature: 1.0,
    };

    // Fit scalar temperature T_s on cal split.
    let cal_logits_t = student.logits_tensor(cal_x, cal_base_logits, compute_dtype)?;
    let (n_cal, c_cal) = cal_logits_t.dims2()?;
    let cal_flat = cal_logits_t.flatten_all()?.to_vec1::<f32>()?;
    let cal_raw: Vec<Vec<f64>> = (0..n_cal)
        .map(|i| (0..c_cal).map(|j| cal_flat[i * c_cal + j] as f64).collect())
        .collect();
    student.temperature = fit_temperature(&cal_raw, cal_labels)
        .map(|(t, _)| t.clamp(0.25, 5.0))
        .unwrap_or(1.0);

    let id_probs_s = student.probs_vec(id_x, id_base_logits, compute_dtype)?;
    let metrics_id = compute_ensemble_metrics(std::slice::from_ref(&id_probs_s), id_labels);
    let teacher_id_probs = teacher.predict_member_probs(id_x, id_base_logits, compute_dtype)?;
    let mut jsd_sum = 0.0;
    for row_i in 0..id_labels.len() {
        let row_group: Vec<Vec<f64>> = teacher_id_probs
            .iter()
            .map(|mk| mk[row_i].clone())
            .collect();
        let t_mean =
            equal_weight_predictive(&row_group.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
        jsd_sum += js_dark_knowledge_gap(&[t_mean, id_probs_s[row_i].clone()]).unwrap_or(0.0);
    }
    let jsd_teacher_id = jsd_sum / id_labels.len().max(1) as f64;
    let js_retained_id = if teacher_id_metrics.js_disagreement > 1e-6 {
        (teacher_id_metrics.mean_member_nll - metrics_id.nll) / teacher_id_metrics.js_disagreement
    } else {
        0.0
    };

    let metrics_ood = if let Some((ox, ob, ol)) = ood {
        let ood_probs_s = student.probs_vec(ox, ob, compute_dtype)?;
        Some(compute_ensemble_metrics(&[ood_probs_s], ol))
    } else {
        None
    };

    let h_floor_ok = match engine {
        DistillEngine::D3PeerRlcd { h_floor, .. } => metrics_id.entropy >= *h_floor,
        _ => true,
    };

    let wall_seconds = t0.elapsed().as_secs_f64();
    let report = StudentReport {
        engine: engine.name().to_string(),
        entropy_student: metrics_id.entropy,
        metrics_id,
        metrics_ood,
        jsd_teacher_id,
        js_retained_id,
        temperature: student.temperature,
        reward_mean: last_reward,
        kappa_dist: kappa_val,
        h_floor_ok,
        wall_seconds,
    };
    Ok((student, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_disagreement_and_distill_engines_work() {
        let dev = Device::Cpu;
        let n = 32usize;
        let d = 16usize;
        let c = 4usize;
        let mut x_vec = vec![0.0f32; n * d];
        let mut l_vec = vec![0.0f32; n * c];
        let mut labels = Vec::with_capacity(n);
        for i in 0..n {
            let y = i % c;
            labels.push(y);
            for j in 0..d {
                x_vec[i * d + j] =
                    if j % c == y { 1.0 } else { -0.2 } + ((i as f32) * 0.01).sin() * 0.1;
            }
            for k in 0..c {
                l_vec[i * c + k] = if k == y { 0.4 } else { -0.1 };
            }
        }
        let x = Tensor::from_vec(x_vec, (n, d), &dev).unwrap();
        let bl = Tensor::from_vec(l_vec, (n, c), &dev).unwrap();
        let spec = ConfigAxisSpec {
            data_shard_parts: 3,
            steps: 25,
            ..Default::default()
        };
        let mut ens = train_mode_b_ensemble(&x, &bl, &labels, 4, &spec, &dev, false).unwrap();
        ens.calibrate_members(&x, &bl, &labels, DType::F32).unwrap();
        let probs = ens.predict_member_probs(&x, &bl, DType::F32).unwrap();
        let m = compute_ensemble_metrics(&probs, &labels);
        assert!(m.js_disagreement >= 0.0);
        assert!((m.mean_member_nll - m.nll - m.js_disagreement).abs() < 1e-9);

        for eng in [
            DistillEngine::D1CachedKl,
            DistillEngine::D2OnlineKl,
            DistillEngine::D3PeerRlcd {
                kappa_dist: 1.0,
                h_floor: 0.05,
            },
        ] {
            let (_st, rep) = distill_single_student(
                &ens, &x, &bl, &x, &bl, &labels, &x, &bl, &labels, None, &m, &eng, 8, 20, 1e-2, 42,
                &dev, false,
            )
            .unwrap();
            assert!(rep.jsd_teacher_id.is_finite());
            assert!(rep.entropy_student > 0.0);
        }
    }
}
