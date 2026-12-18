//! GPU serving scaffold for the low-bit LLM tiers (`plan §3b G-GPU-5`,
//! `Stage 34`). The byte-exact oracle remains CPU `src/quantize.rs`.

use candle_core::{DType, Result, Tensor};

#[derive(Clone, Debug)]
pub struct GpuQuantReport {
    pub tensor: Tensor,
    pub rho: f64,
    pub max_over_rms: f64,
    pub rel_frob_err: f64,
    pub dot_snr_db: f64,
}

/// Single-scale round-trip on device (preserved for existing Stage 31 callers).
pub fn gpu_roundtrip(w: &Tensor, bits: u8) -> Result<(Tensor, f64)> {
    let shape = w.shape().dims().to_vec();
    let flat = w.to_dtype(DType::F32)?.reshape(w.elem_count())?;
    let max = flat.abs()?.max(0)?.to_scalar::<f32>()? as f64;
    let qmax = ((1u64 << (bits - 1)) - 1) as f64;
    let scale = if max == 0.0 { 1.0 } else { max / qmax };
    let q = flat.affine(1.0 / scale, 0.0)?.round()?.clamp(-qmax, qmax)?;
    let out = q.affine(scale, 0.0)?.reshape(shape)?;
    Ok((out, scale))
}

/// Block-scaled or per-tensor (`block_size == 0`) symmetric quantization on `w.device()`,
/// matching `crate::quantize::quantize` + optional `restore_radius` and measuring
/// quantized dot-product SNR (`10 * log10(Var(y) / MSE(y, y_hat))`) when `sample_x`
/// (`[B, din]`) is provided and `w` is rank-2 `[din, dout]`.
pub fn gpu_block_roundtrip(
    w: &Tensor,
    bits: u8,
    block_size: usize,
    restore_radius: bool,
    sample_x: Option<&Tensor>,
) -> Result<GpuQuantReport> {
    assert!((2..=16).contains(&bits), "bits {bits} outside 2..=16");
    let orig_dtype = w.dtype();
    let shape = w.shape().dims().to_vec();
    let n = w.elem_count().max(1);
    let blk = if block_size == 0 || block_size >= n {
        n
    } else {
        block_size
    };
    let flat = w.to_dtype(DType::F32)?.reshape(n)?;
    let levels = ((1u32 << (bits - 1)) - 1) as f64;

    // Pad only if n is not divisible by blk so chunked GPU reductions stay branchless.
    let n_blocks = n.div_ceil(blk);
    let padded_len = n_blocks * blk;
    let padded = if padded_len == n {
        flat.clone()
    } else {
        let pad = Tensor::zeros(padded_len - n, DType::F32, w.device())?;
        Tensor::cat(&[&flat, &pad], 0)?
    };
    let blocks = padded.reshape((n_blocks, blk))?;
    let amax = blocks.abs()?.max(1)?; // [n_blocks]
    let eps_zero = amax.eq(0.0f32)?.to_dtype(DType::F32)?;
    let safe_amax = (amax + eps_zero)?; // zero blocks get scale 1.0/levels -> exact 0
    let scales = (&safe_amax / levels)?.unsqueeze(1)?; // [n_blocks, 1]
    let scaled = blocks.broadcast_div(&scales)?;
    let q = scaled.round()?.clamp(-levels, levels)?;
    let deq_padded = q.broadcast_mul(&scales)?.reshape(padded_len)?;
    let deq = deq_padded.narrow(0, 0, n)?;

    let w_norm_sq = flat.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
    let w_norm = w_norm_sq.sqrt();
    let q_norm = (deq.sqr()?.sum_all()?.to_scalar::<f32>()? as f64).sqrt();
    let raw_rho = if w_norm == 0.0 { 1.0 } else { q_norm / w_norm };

    let final_flat = if restore_radius && q_norm > 0.0 && w_norm > 0.0 {
        deq.affine(w_norm / q_norm, 0.0)?
    } else {
        deq
    };
    let diff_norm = (&final_flat - &flat)?
        .sqr()?
        .sum_all()?
        .to_scalar::<f32>()? as f64;
    let rel_frob_err = if w_norm == 0.0 {
        0.0
    } else {
        diff_norm.sqrt() / w_norm
    };
    let final_norm = (final_flat.sqr()?.sum_all()?.to_scalar::<f32>()? as f64).sqrt();
    let rho = if w_norm == 0.0 {
        1.0
    } else if restore_radius {
        final_norm / w_norm
    } else {
        raw_rho
    };
    let w_rms = if n == 0 || w_norm == 0.0 {
        0.0
    } else {
        w_norm / (n as f64).sqrt()
    };
    let w_max = flat.abs()?.max(0)?.to_scalar::<f32>()? as f64;
    let max_over_rms = if w_rms == 0.0 { 0.0 } else { w_max / w_rms };

    let w_q = final_flat.reshape(shape.clone())?.to_dtype(orig_dtype)?;

    let dot_snr_db = if let Some(x) = sample_x {
        if shape.len() == 2 && x.rank() == 2 && x.dims2()?.1 == shape[0] {
            let x32 = x.to_dtype(DType::F32)?;
            let w32 = w.to_dtype(DType::F32)?;
            let wq32 = w_q.to_dtype(DType::F32)?;
            let y_true = x32.matmul(&w32)?;
            let y_quant = x32.matmul(&wq32)?;
            let y_mean = y_true.mean_all()?.to_scalar::<f32>()? as f64;
            let sig_var = y_true
                .affine(1.0, -y_mean)?
                .sqr()?
                .mean_all()?
                .to_scalar::<f32>()? as f64;
            let err_mse = (y_true - y_quant)?.sqr()?.mean_all()?.to_scalar::<f32>()? as f64;
            10.0 * (sig_var.max(1e-12) / err_mse.max(1e-12)).log10()
        } else {
            0.0
        }
    } else {
        0.0
    };

    Ok(GpuQuantReport {
        tensor: w_q,
        rho,
        max_over_rms,
        rel_frob_err,
        dot_snr_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{QuantSpec, quantize, restore_radius};
    use candle_core::Device;

    #[test]
    fn gpu_block_roundtrip_matches_cpu_quantize() {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..70)
            .map(|i| ((i as f32) * 0.37 - 11.0).sin() * 1.8)
            .collect();
        let w = Tensor::from_vec(data.clone(), (10, 7), &dev).unwrap();
        let x = Tensor::randn(0f32, 1f32, (8, 10), &dev).unwrap();

        for &blk in &[0usize, 32usize] {
            for &restore in &[false, true] {
                let cpu_q = quantize(&data, QuantSpec::new(4, blk));
                let cpu_vals = if restore {
                    restore_radius(&cpu_q, crate::quantize::frobenius(&data))
                } else {
                    cpu_q.values.clone()
                };
                let gpu_rep = gpu_block_roundtrip(&w, 4, blk, restore, Some(&x)).unwrap();
                let gpu_vals = gpu_rep
                    .tensor
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_diff = cpu_vals
                    .iter()
                    .zip(&gpu_vals)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "blk={blk} restore={restore} max_diff={max_diff}"
                );
                if restore {
                    assert!((gpu_rep.rho - 1.0).abs() < 1e-4);
                }
                assert!(gpu_rep.dot_snr_db.is_finite());
            }
        }
    }
}
