//! Heterogeneous full-weight compact model zoo for `Stage 39-GPU`
//! (`RESEARCH_PLAN.md` §3c, `G-FM-1..G-FM-3`, `G-FM-5`).
//!
//! Unlike the superseded frozen-base + LoRA track, **every weight of every
//! member moves**. Members are deliberately heterogeneous — hyperspherically
//! normalized `nGPT` variants plus RMSNorm, Conv+Attn and MLP-Mixer/SSM-like
//! comparators — so maximal functional diversity is available without a
//! shared-backbone agreement collapse. Admission is strictly under a data
//! loss ceiling `Phi(theta_k) <= tau` (Invariant 3), and each member carries a
//! provenance tuple hashed into the run manifest.

use std::collections::BTreeMap;

use candle_core::{DType, Device, Result, Tensor, Var};
use candle_nn::ops::sigmoid;

use crate::codebook_task::{CodebookSpec, token_nll};
use crate::gpu_quant::{GpuQuantReport, gpu_block_roundtrip};
use crate::llm_cache::sha256_bytes;
use crate::normalize::normalize_last;

/// Compact full-model scales. Parameter counts are the declared S0–S3 buckets;
/// the actual tensors are small enough for a synthetic selftest and for the
/// pinned narrow task, and are reported verbatim rather than extrapolated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    S0,
    S1,
    S2,
    S3,
}

impl Scale {
    pub fn declared_params(self) -> usize {
        match self {
            Self::S0 => 5_000_000,
            Self::S1 => 20_000_000,
            Self::S2 => 60_000_000,
            Self::S3 => 120_000_000,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::S0 => "S0",
            Self::S1 => "S1",
            Self::S2 => "S2",
            Self::S3 => "S3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchFamily {
    /// Hyperspherical, all layer outputs re-normalized (Fishman et al. 2026).
    Ngpt,
    /// nGPT with a latent-token xi injection path.
    NgptLatentXi,
    /// Standard RMSNorm-style transformer surrogate.
    RmsNorm,
    /// Convolution-plus-attention surrogate (local mixing ahead of the head).
    ConvAttn,
    /// MLP-Mixer / gated-SSM surrogate (token mixing ahead of the head).
    MlpMixerSsm,
}

impl ArchFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ngpt => "ngpt",
            Self::NgptLatentXi => "ngpt_latent_xi",
            Self::RmsNorm => "rmsnorm",
            Self::ConvAttn => "conv_attn",
            Self::MlpMixerSsm => "mlp_mixer_ssm",
        }
    }
    pub fn normalized(self) -> bool {
        matches!(self, Self::Ngpt | Self::NgptLatentXi)
    }
}

/// Complete declaration of one full model. The hash of these fields is the
/// member's provenance tuple `M_k` (logged into the manifest).
#[derive(Clone, Debug)]
pub struct MemberSpec {
    pub scale: Scale,
    pub arch: ArchFamily,
    pub seed: u64,
    pub shard: usize,
    pub xi_dim: usize,
    pub l: usize,
    pub v: usize,
    pub d_in: usize,
    pub width: usize,
    pub depth: usize,
}

impl MemberSpec {
    pub fn provenance_hash(&self) -> String {
        let s = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.scale.label(),
            self.arch.label(),
            self.seed,
            self.shard,
            self.xi_dim,
            self.l,
            self.v,
            self.d_in,
            self.width,
            self.depth,
            if self.arch.normalized() { "norm" } else { "plain" }
        );
        sha256_bytes(s.as_bytes())
    }

    /// Declared width/depth bases of the scale ladder (`Phase D`, plan
    /// `2026-12-23b`). `small` is the `2026-12-23` Phase C cell; `s0`/`s1` are
    /// the `S0`/`S1` buckets with all weights still moving.
    pub fn ladder_bases(label: &str) -> (usize, usize) {
        match label {
            "s0" => (320, 6),
            "s1" => (768, 8),
            _ => (24, 1),
        }
    }

    /// A declared heterogeneous member for position `k` of an M-member grid.
    /// The family cycle is the diversity axis; `seed` and `shard` add the
    /// seed/data axes without sharing a frozen backbone.
    pub fn heterogeneous(k: usize, spec: &CodebookSpec, seed: u64) -> Self {
        Self::heterogeneous_at(k, spec, seed, 24, 1)
    }

    /// The same member at an explicit width/depth base; `k` still varies both
    /// (the structural axis), so a ladder cell is not a seed-only control.
    pub fn heterogeneous_at(
        k: usize,
        spec: &CodebookSpec,
        seed: u64,
        base_width: usize,
        base_depth: usize,
    ) -> Self {
        let families = [
            ArchFamily::Ngpt,
            ArchFamily::RmsNorm,
            ArchFamily::ConvAttn,
            ArchFamily::NgptLatentXi,
            ArchFamily::MlpMixerSsm,
        ];
        let scale = match k % 4 {
            0 => Scale::S1,
            1 => Scale::S0,
            2 => Scale::S1,
            _ => Scale::S2,
        };
        Self {
            scale,
            arch: families[k % families.len()],
            seed: seed ^ (k as u64).wrapping_mul(0x9e3779b97f4a7c15),
            shard: k % 3,
            xi_dim: spec.xi_dim,
            l: spec.l,
            v: spec.v,
            d_in: spec.d_in,
            // Per-member structural variation stays proportional at every
            // scale, so the diversity axis is unchanged by the ladder.
            width: base_width + (base_width / 4 + 1) * (k % 3),
            depth: base_depth + (k % 2),
        }
    }

    /// Seed-only homogeneous control (same architecture and width, different
    /// seeds) used by `G-FM-2`.
    pub fn homogeneous(k: usize, spec: &CodebookSpec, seed: u64) -> Self {
        Self::homogeneous_at(k, spec, seed, 32, 2)
    }

    /// The seed-only control at an explicit width/depth base.
    pub fn homogeneous_at(
        k: usize,
        spec: &CodebookSpec,
        seed: u64,
        base_width: usize,
        base_depth: usize,
    ) -> Self {
        Self {
            scale: Scale::S1,
            arch: ArchFamily::Ngpt,
            seed: seed ^ (k as u64).wrapping_mul(7919),
            shard: 0,
            xi_dim: spec.xi_dim,
            l: spec.l,
            v: spec.v,
            d_in: spec.d_in,
            width: base_width,
            depth: base_depth,
        }
    }
}

/// One fully-moving compact model. All projections are `Var`s so a caller can
/// train them with ordinary candle autodiff; there is no shared base and no
/// adapter mask.
pub struct FullModelMember {
    pub spec: MemberSpec,
    w_in: Var,
    w_pos: Var,
    w_xi: Var,
    w_layers: Vec<Var>,
    w_mix: Option<Var>,
    w_out: Var,
    w_bit: Var,
}

impl FullModelMember {
    pub fn new(spec: MemberSpec, dev: &Device, dtype: DType) -> Result<Self> {
        let s = 0.08f64;
        let mk = |shape: (usize, usize)| -> Result<Var> {
            let t = Tensor::randn(0f32, s as f32, shape, dev)?.to_dtype(dtype)?;
            Var::from_tensor(&t.to_dtype(DType::F32)?)
        };
        let w_in = mk((spec.d_in, spec.width))?;
        let w_pos = mk((spec.l, spec.width))?;
        let w_xi = mk((spec.xi_dim, spec.width))?;
        let mut w_layers = Vec::with_capacity(spec.depth);
        for _ in 0..spec.depth {
            w_layers.push(mk((spec.width, spec.width))?);
        }
        let w_mix = match spec.arch {
            ArchFamily::ConvAttn | ArchFamily::MlpMixerSsm => Some(mk((spec.width, spec.width))?),
            _ => None,
        };
        let w_out = mk((spec.width, spec.v))?;
        let w_bit = mk((spec.width, 1))?;
        Ok(Self { spec, w_in, w_pos, w_xi, w_layers, w_mix, w_out, w_bit })
    }

    /// All trainable parameter tensors, for autodiff/gate drivers.
    pub fn vars(&self) -> Vec<&Var> {
        let mut out = vec![&self.w_in, &self.w_pos, &self.w_xi];
        out.extend(self.w_layers.iter());
        if let Some(m) = &self.w_mix {
            out.push(m);
        }
        out.push(&self.w_out);
        out.push(&self.w_bit);
        out
    }

    /// Number of trainable scalar parameters actually allocated.
    pub fn param_count_total(&self) -> usize {
        let n = |v: &Var| v.as_tensor().elem_count();
        n(&self.w_in)
            + n(&self.w_pos)
            + n(&self.w_xi)
            + self.w_layers.iter().map(n).sum::<usize>()
            + self.w_mix.as_ref().map(n).unwrap_or(0)
            + n(&self.w_out)
            + n(&self.w_bit)
    }

    /// State bytes if served at `bits` per parameter (no metadata).
    pub fn served_bytes(&self, bits: usize) -> u64 {
        (self.param_count_total() as u64 * bits as u64 + 7) / 8
    }

    /// `[B, L, V]` parallel logits from conditioning `c [B, D_in]` and a
    /// shared `xi [B, xi_dim]` (or an ablated `[B, L, xi_dim]`).
    pub fn forward(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Tensor> {
        let cproj = c.matmul(&self.w_in.as_tensor().to_dtype(dtype)?)?;
        let xiproj = xi.broadcast_matmul(&self.w_xi.as_tensor().to_dtype(dtype)?)?;
        let pos = self.w_pos.as_tensor().to_dtype(dtype)?;
        let base = cproj.unsqueeze(1)?.broadcast_add(&pos.unsqueeze(0)?)?;
        let xi_term = if xiproj.rank() == 2 {
            xiproj.unsqueeze(1)?
        } else {
            xiproj
        };
        let mut h = base.broadcast_add(&xi_term)?;

        for w in &self.w_layers {
            h = h.broadcast_matmul(&w.as_tensor().to_dtype(dtype)?)?;
            if self.spec.arch.normalized() {
                h = normalize_last(&h)?;
            } else {
                // RMSNorm surrogate: scale by RMS, no mean subtraction.
                let rms = h.sqr()?.mean_keepdim(candle_core::D::Minus1)?.sqrt()?;
                h = h.broadcast_div(&(rms + crate::normalize::EPS)?)?;
            }
        }
        if let Some(mix) = &self.w_mix {
            // Token mixing along L: h[B,L,W] -> mix[L,L] transposed.
            h = h.broadcast_matmul(&mix.as_tensor().to_dtype(dtype)?)?;
        }
        h.broadcast_matmul(&self.w_out.as_tensor().to_dtype(dtype)?)
    }

    /// Hidden state `[B, L, W]` immediately before the output head. Exposed so
    /// the deferred `Stage 40-GPU` looped wrapper can iterate weight-tied
    /// depth on the same representation without duplicating the projection.
    pub fn hidden_from(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Tensor> {
        let cproj = c.matmul(&self.w_in.as_tensor().to_dtype(dtype)?)?;
        let xiproj = xi.broadcast_matmul(&self.w_xi.as_tensor().to_dtype(dtype)?)?;
        let pos = self.w_pos.as_tensor().to_dtype(dtype)?;
        let base = cproj.unsqueeze(1)?.broadcast_add(&pos.unsqueeze(0)?)?;
        let xi_term = if xiproj.rank() == 2 {
            xiproj.unsqueeze(1)?
        } else {
            xiproj
        };
        let mut h = base.broadcast_add(&xi_term)?;
        for w in &self.w_layers {
            h = h.broadcast_matmul(&w.as_tensor().to_dtype(dtype)?)?;
            if self.spec.arch.normalized() {
                h = normalize_last(&h)?;
            } else {
                let rms = h.sqr()?.mean_keepdim(candle_core::D::Minus1)?.sqrt()?;
                h = h.broadcast_div(&(rms + crate::normalize::EPS)?)?;
            }
        }
        Ok(h)
    }

    /// One weight-tied recurrent step on an existing hidden state (the same
    /// layer stack as `hidden_from`, reused at every loop iteration).
    pub fn recur(&self, h: &Tensor, dtype: DType) -> Result<Tensor> {
        let mut h = h.clone();
        for w in &self.w_layers {
            h = h.broadcast_matmul(&w.as_tensor().to_dtype(dtype)?)?;
            if self.spec.arch.normalized() {
                h = normalize_last(&h)?;
            } else {
                let rms = h.sqr()?.mean_keepdim(candle_core::D::Minus1)?.sqrt()?;
                h = h.broadcast_div(&(rms + crate::normalize::EPS)?)?;
            }
        }
        if let Some(mix) = &self.w_mix {
            h = h.broadcast_matmul(&mix.as_tensor().to_dtype(dtype)?)?;
        }
        Ok(h)
    }

    /// `[B, L, V]` logits from an already-computed hidden state.
    pub fn readout(&self, h: &Tensor, dtype: DType) -> Result<Tensor> {
        h.broadcast_matmul(&self.w_out.as_tensor().to_dtype(dtype)?)
    }

    /// Hidden width of this member.
    pub fn width(&self) -> usize {
        self.w_in.as_tensor().dims()[1]
    }

    /// Calibrated binary output mode bit `b_k in [0,1]` for mixed-mode
    /// dispatch (`Invariant 17`, `G-FM-4c`). Averaged over token positions.
    pub fn mode_bit(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Tensor> {
        let cproj = c.matmul(&self.w_in.as_tensor().to_dtype(dtype)?)?;
        let xiproj = xi.broadcast_matmul(&self.w_xi.as_tensor().to_dtype(dtype)?)?;
        let pos = self.w_pos.as_tensor().to_dtype(dtype)?;
        let base = cproj.unsqueeze(1)?.broadcast_add(&pos.unsqueeze(0)?)?;
        let xi_term = if xiproj.rank() == 2 { xiproj.unsqueeze(1)? } else { xiproj };
        let mut h = base.broadcast_add(&xi_term)?;
        for w in &self.w_layers {
            h = h.broadcast_matmul(&w.as_tensor().to_dtype(dtype)?)?;
            if self.spec.arch.normalized() {
                h = normalize_last(&h)?;
            }
        }
        let raw = h.broadcast_matmul(&self.w_bit.as_tensor().to_dtype(dtype)?)?;
        sigmoid(&raw.squeeze(2)?.mean(1)?)
    }

    /// Held-out token NLL under this member (`Phi(theta_k)`).
    pub fn heldout_nll(&self, logits: &Tensor, codes: &Tensor) -> Result<f64> {
        let nll = token_nll(logits, codes)?;
        let f: f32 = nll.mean_all()?.to_vec0()?;
        Ok(f as f64)
    }

    /// Serve this member at `bits` (block-32 or per-tensor when `block == 0`),
    /// with radial restore on normalized members. **Every** weight matrix is
    /// quantized, so `ServedMember::forward` runs the served artifact itself and
    /// the same-RAM contests of `G-FM-3` are measured rather than inferred.
    ///
    /// `sample_x` is the calibration activation batch `[B, d_in]`; the
    /// dot-product SNR is only defined when it is supplied, because it is a
    /// property of the *output* of the quantized layer, not of its weights.
    pub fn serve_quantized(
        &self,
        bits: u8,
        block: usize,
        sample_x: Option<&Tensor>,
    ) -> Result<ServedMember> {
        let mut reports = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let restore = self.spec.arch.normalized();
        let mut put = |name: String, v: &Var| -> Result<()> {
            let w = v.as_tensor();
            // Only the input projection sees `sample_x`; other matrices get the
            // per-tensor SNR that needs no activation, and report 0 otherwise.
            let sample = sample_x.filter(|_| name == "w_in");
            let rep = gpu_block_roundtrip(w, bits, block, restore, sample)?;
            tensors.insert(name.clone(), rep.tensor.clone());
            reports.insert(name, rep);
            Ok(())
        };
        put("w_in".to_string(), &self.w_in)?;
        put("w_pos".to_string(), &self.w_pos)?;
        put("w_xi".to_string(), &self.w_xi)?;
        for (i, w) in self.w_layers.iter().enumerate() {
            put(format!("layer.{i}"), w)?;
        }
        if let Some(m) = &self.w_mix {
            put("mix".to_string(), m)?;
        }
        put("w_out".to_string(), &self.w_out)?;
        put("w_bit".to_string(), &self.w_bit)?;
        Ok(ServedMember { spec: self.spec.clone(), tensors, reports })
    }
}

impl ServedMember {
    /// `[B, L, V]` logits from the **served** (quantized) weights.
    pub fn forward(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Tensor> {
        let get = |k: &str| -> Result<Tensor> {
            self.tensors
                .get(k)
                .ok_or_else(|| candle_core::Error::Msg(format!("served member missing `{k}`")))?
                .to_dtype(dtype)
        };
        let cproj = c.matmul(&get("w_in")?)?;
        let xiproj = xi.broadcast_matmul(&get("w_xi")?)?;
        let pos = get("w_pos")?;
        let base = cproj.unsqueeze(1)?.broadcast_add(&pos.unsqueeze(0)?)?;
        let xi_term = if xiproj.rank() == 2 { xiproj.unsqueeze(1)? } else { xiproj };
        let mut h = base.broadcast_add(&xi_term)?;
        for i in 0..self.spec.depth {
            h = h.broadcast_matmul(&get(&format!("layer.{i}"))?)?;
            if self.spec.arch.normalized() {
                h = normalize_last(&h)?;
            } else {
                let rms = h.sqr()?.mean_keepdim(candle_core::D::Minus1)?.sqrt()?;
                h = h.broadcast_div(&(rms + crate::normalize::EPS)?)?;
            }
        }
        if self.tensors.contains_key("mix") {
            h = h.broadcast_matmul(&get("mix")?)?;
        }
        h.broadcast_matmul(&get("w_out")?)
    }
}

/// A quantized member held as device tensors (the served artifact).
pub struct ServedMember {
    pub spec: MemberSpec,
    pub tensors: BTreeMap<String, Tensor>,
    pub reports: BTreeMap<String, GpuQuantReport>,
}

impl ServedMember {
    /// Dot-product SNR of the quantized input projection: `10 log10(Var(y) /
    /// MSE(y, ŷ))` of a real forward pass on the supplied activation batch.
    /// `0.0` when no activation sample was supplied — the reader must check
    /// `dot_snr_measured()` before quoting it.
    pub fn dot_snr_db(&self) -> f64 {
        self.reports
            .get("w_in")
            .map(|r| r.dot_snr_db)
            .unwrap_or(0.0)
    }
    /// True when the input-projection SNR came from a real activation batch.
    pub fn dot_snr_measured(&self) -> bool {
        self.reports
            .get("w_in")
            .map(|r| r.dot_snr_db != 0.0)
            .unwrap_or(false)
    }
    pub fn mean_rel_frob_err(&self) -> f64 {
        let n = self.reports.len().max(1) as f64;
        self.reports.values().map(|r| r.rel_frob_err).sum::<f64>() / n
    }
}

/// Centered-kernel-alignment dissimilarity `1 - CKA` between the hidden
/// activation Gram matrices of two members on the same inputs (`G-FM-2`).
/// Returns 0 for identical representations and ~1 for orthogonal ones.
pub fn cka_dissimilarity(a: &Tensor, b: &Tensor) -> Result<f64> {
    let gram = |x: &Tensor| -> Result<Tensor> {
        let flat = x.reshape((x.dims()[0], x.elem_count() / x.dims()[0]))?;
        let fm = flat.broadcast_sub(&flat.mean(0)?.unsqueeze(0)?)?;
        fm.matmul(&fm.t()?)
    };
    // Host readouts are F32: candle's scalar extraction from an F16 CUDA
    // storage asks for an f32 slice and refuses with "unexpected dtype".
    let ga = gram(a)?.to_dtype(DType::F32)?;
    let gb = gram(b)?.to_dtype(DType::F32)?;
    let dot = (ga.clone() * gb.clone())?.sum_all()?.to_scalar::<f32>()? as f64;
    let na = (ga.clone() * ga)?.sum_all()?.to_scalar::<f32>()? as f64;
    let nb = (gb.clone() * gb)?.sum_all()?.to_scalar::<f32>()? as f64;
    if na <= 1e-12 || nb <= 1e-12 {
        return Ok(1.0);
    }
    Ok((1.0 - dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0))
}

/// RAM ratio of `m` served INT4 members against one unquantized FP16 model
/// of identical parameter count (`G-FM-3(a)`): `m*4bits / 16bits = m/4`.
pub fn ram_bytes_ratio_vs_1x_fp16(m: usize, bits: usize) -> f64 {
    m as f64 * bits as f64 / 16.0
}

/// Loss-ceiling admission `Phi(theta_k) <= tau` (`Invariant 3`).
pub fn admit_under_ceiling(nll: f64, tau: f64) -> bool {
    nll.is_finite() && nll <= tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook_task::CodebookSpec;

    fn spec() -> CodebookSpec {
        CodebookSpec {
            task: "N1".into(),
            l: 6,
            v: 8,
            xi_dim: 4,
            d_in: 5,
            d_code: 4,
        }
    }

    #[test]
    fn heterogeneous_members_have_distinct_provenance() {
        let s = spec();
        let a = MemberSpec::heterogeneous(0, &s, 101);
        let b = MemberSpec::heterogeneous(1, &s, 101);
        let c = MemberSpec::homogeneous(0, &s, 101);
        assert_ne!(a.provenance_hash(), b.provenance_hash());
        assert_ne!(a.provenance_hash(), c.provenance_hash());
        assert!(a.arch.normalized());
        assert!(!b.arch.normalized());
    }

    #[test]
    fn forward_shapes_and_mode_bit_are_valid() {
        let dev = Device::Cpu;
        let s = spec();
        let ms = MemberSpec::heterogeneous(0, &s, 7);
        let m = FullModelMember::new(ms, &dev, DType::F32).unwrap();
        let c = Tensor::randn(0f32, 1f32, (3, s.d_in), &dev).unwrap();
        let xi = Tensor::randn(0f32, 1f32, (3, s.xi_dim), &dev).unwrap();
        let logits = m.forward(&c, &xi, DType::F32).unwrap();
        assert_eq!(logits.dims(), &[3, s.l, s.v]);
        let bit = m.mode_bit(&c, &xi, DType::F32).unwrap();
        assert_eq!(bit.dims(), &[3]);
        let vals: Vec<f32> = bit.to_vec1().unwrap();
        assert!(vals.iter().all(|&b| b >= 0.0 && b <= 1.0));
    }

    #[test]
    fn quantized_member_reports_snr_and_ram_ratio() {
        let dev = Device::Cpu;
        let s = spec();
        let m = FullModelMember::new(MemberSpec::heterogeneous(1, &s, 9), &dev, DType::F32).unwrap();
        // Without an activation batch the dot-product SNR is undefined and the
        // report must say so rather than quote a 0.0 dB measurement.
        let unmeasured = m.serve_quantized(4, 32, None).unwrap();
        assert!(!unmeasured.dot_snr_measured());
        let x = Tensor::randn(0f32, 1f32, (8, s.d_in), &dev).unwrap();
        let xi = Tensor::randn(0f32, 1f32, (8, s.xi_dim), &dev).unwrap();
        let served = m.serve_quantized(4, 32, Some(&x)).unwrap();
        assert!(served.dot_snr_measured());
        assert!(served.dot_snr_db().is_finite());
        // The served artifact is a real forward pass on quantized weights.
        let logits = served.forward(&x, &xi, DType::F32).unwrap();
        assert_eq!(logits.dims(), &[8, s.l, s.v]);
        let plain = m.forward(&x, &xi, DType::F32).unwrap();
        let diff = (logits - plain).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff > 0.0, "quantization must change the forward map");
        assert!((ram_bytes_ratio_vs_1x_fp16(4, 4) - 1.0).abs() < 1e-12);
        assert!((ram_bytes_ratio_vs_1x_fp16(8, 4) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn cka_is_one_for_identical_and_admit_enforces_ceiling() {
        let dev = Device::Cpu;
        let x = Tensor::randn(0f32, 1f32, (6, 4), &dev).unwrap();
        let d = cka_dissimilarity(&x, &x).unwrap();
        assert!(d.abs() < 1e-4, "self CKA dissimilarity={d}");
        assert!(admit_under_ceiling(1.2, 1.5));
        assert!(!admit_under_ceiling(1.6, 1.5));
    }
}
