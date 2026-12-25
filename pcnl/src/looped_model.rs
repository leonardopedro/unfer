//! Weight-tied recurrent depth for the deferred `Stage 40-GPU`
//! (`G-LOOP-1..3`, `RESEARCH_PLAN.md` §3c). NOT a current priority: this is a
//! mechanics implementation only, and no gate is closed by it.
//!
//! A compact full model's layer stack is repeated `R in {1,2,4,8}` times at
//! `1x` parameter RAM, optionally with a lightweight `HybridLink`-style
//! continuous hidden-state feedback bridge (`< 5%` of member params). Hypersphere
//! re-projection keeps normalized (`nGPT`) hidden norms bounded across loops;
//! unnormalized controls are available for the `INT4` SNR comparison. All
//! reported compute is the honest `R x` FLOPs (`Invariant 7`).

use candle_core::{DType, Device, Result, Tensor, Var};

use crate::full_ensemble::FullModelMember;
use crate::normalize::normalize_last;

#[derive(Clone, Copy, Debug)]
pub struct LoopSpec {
    pub r: usize,
    pub hybrid_link: bool,
}

impl Default for LoopSpec {
    fn default() -> Self {
        Self { r: 1, hybrid_link: false }
    }
}

#[derive(Clone, Debug)]
pub struct LoopReport {
    pub loop_count_r: usize,
    pub effective_depth: usize,
    pub hybridlink_params: usize,
    pub loop_flops_multiplier: f64,
    pub loop_int4_drift: f64,
    pub hidden_norm_max: f64,
}

pub struct LoopedModel<'a> {
    member: &'a FullModelMember,
    link: Option<Var>,
    spec: LoopSpec,
}

impl<'a> LoopedModel<'a> {
    pub fn new(spec: LoopSpec, member: &'a FullModelMember, dev: &Device) -> Result<Self> {
        if spec.r == 0 || spec.r > 8 {
            candle_core::bail!("loop count R must be in 1..=8");
        }
        let link = if spec.hybrid_link {
            // A one-parameter continuous hidden-state feedback gain (1 scalar,
            // strictly < 5% of even the smallest declared member) rather than
            // a dense projection that would breach that budget on toy members.
            Some(Var::from_tensor(&Tensor::from_vec(
                vec![0.1f32],
                (1,),
                dev,
            )?)?)
        } else {
            None
        };
        Ok(Self { member, link, spec })
    }

    pub fn hybridlink_params(&self) -> usize {
        self.link.as_ref().map(|v| v.as_tensor().elem_count()).unwrap_or(0)
    }

    /// Hidden states after each iteration, starting with the unlooped pass.
    pub fn hidden_trace(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Vec<Tensor>> {
        let mut h = self.member.hidden_from(c, xi, dtype)?;
        let mut out = vec![h.clone()];
        for _ in 1..self.spec.r {
            h = self.member.recur(&h, dtype)?;
            if let Some(link) = &self.link {
                let gain = link.as_tensor().to_dtype(dtype)?;
                h = h.broadcast_mul(&gain)?;
                if self.member.spec.arch.normalized() {
                    h = normalize_last(&h)?;
                }
            }
            out.push(h.clone());
        }
        Ok(out)
    }

    /// `[B, L, V]` logits after `R` weight-tied iterations.
    pub fn forward(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<Tensor> {
        let trace = self.hidden_trace(c, xi, dtype)?;
        self.member.readout(trace.last().expect("R >= 1"), dtype)
    }

    /// Declared telemetry for `T4_LOOP_ROW`. `loop_int4_drift` is the relative
    /// change of the largest hidden norm from loop 1 to loop R; a normalized
    /// (`nGPT`) model keeps it near zero. It is a mechanics readout, not a
    /// quantized weight round-trip measurement.
    pub fn report(&self, c: &Tensor, xi: &Tensor, dtype: DType) -> Result<LoopReport> {
        let trace = self.hidden_trace(c, xi, dtype)?;
        let norms: Vec<f64> = trace
            .iter()
            .map(|h| {
                h.to_dtype(DType::F32)
                    .and_then(|x| x.sqr()?.sum_keepdim(candle_core::D::Minus1)?.sqrt()?.max_all()?.to_scalar::<f32>())
                    .map(|v| v as f64)
                    .unwrap_or(f64::NAN)
            })
            .collect();
        let first = norms.first().copied().unwrap_or(1.0).max(1e-12);
        let last = norms.last().copied().unwrap_or(first);
        Ok(LoopReport {
            loop_count_r: self.spec.r,
            effective_depth: self.member.spec.depth * self.spec.r,
            hybridlink_params: self.hybridlink_params(),
            loop_flops_multiplier: self.spec.r as f64,
            loop_int4_drift: (last - first).abs() / first,
            hidden_norm_max: norms.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook_task::CodebookSpec;
    use crate::full_ensemble::MemberSpec;

    fn member(normalized: bool) -> FullModelMember {
        let spec = CodebookSpec {
            task: "N1".into(),
            l: 4,
            v: 6,
            xi_dim: 3,
            d_in: 5,
            d_code: 4,
        };
        let ms = if normalized {
            MemberSpec::heterogeneous(0, &spec, 7)
        } else {
            MemberSpec::heterogeneous(1, &spec, 7)
        };
        FullModelMember::new(ms, &Device::Cpu, DType::F32).unwrap()
    }

    #[test]
    fn loop_counts_produce_valid_logits_and_honest_flops() {
        let m = member(true);
        let c = Tensor::randn(0f32, 1f32, (3, m.spec.d_in), &Device::Cpu).unwrap();
        let xi = Tensor::randn(0f32, 1f32, (3, m.spec.xi_dim), &Device::Cpu).unwrap();
        for r in [1usize, 2, 4, 8] {
            let lm = LoopedModel::new(LoopSpec { r, hybrid_link: false }, &m, &Device::Cpu).unwrap();
            let logits = lm.forward(&c, &xi, DType::F32).unwrap();
            assert_eq!(logits.dims(), &[3, m.spec.l, m.spec.v]);
            let rep = lm.report(&c, &xi, DType::F32).unwrap();
            assert_eq!(rep.loop_count_r, r);
            assert_eq!(rep.effective_depth, m.spec.depth * r);
            assert!((rep.loop_flops_multiplier - r as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn hybrid_link_budget_and_trace_length() {
        let m = member(true);
        let lm = LoopedModel::new(LoopSpec { r: 4, hybrid_link: true }, &m, &Device::Cpu).unwrap();
        assert!(lm.hybridlink_params() * 20 <= m.param_count_total());
        let c = Tensor::randn(0f32, 1f32, (2, m.spec.d_in), &Device::Cpu).unwrap();
        let xi = Tensor::randn(0f32, 1f32, (2, m.spec.xi_dim), &Device::Cpu).unwrap();
        assert_eq!(lm.hidden_trace(&c, &xi, DType::F32).unwrap().len(), 4);
    }

    #[test]
    fn normalized_hidden_norms_stay_bounded_across_loops() {
        let m = member(true);
        let c = Tensor::randn(0f32, 1f32, (4, m.spec.d_in), &Device::Cpu).unwrap();
        let xi = Tensor::randn(0f32, 1f32, (4, m.spec.xi_dim), &Device::Cpu).unwrap();
        let lm = LoopedModel::new(LoopSpec { r: 8, hybrid_link: false }, &m, &Device::Cpu).unwrap();
        let rep = lm.report(&c, &xi, DType::F32).unwrap();
        assert!(rep.hidden_norm_max <= 1.1, "norm={}", rep.hidden_norm_max);
        assert!(rep.loop_int4_drift < 0.05, "drift={}", rep.loop_int4_drift);
    }
}
