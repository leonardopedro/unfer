//! Device-resident stacked members for the GPU-native tiers (plan §3b,
//! G-GPU-6/7). Adapters for all `M` members are one `[M, ...]` tensor, so a
//! single batched matmul replaces `M` serial tiny kernel launches.
use candle_core::{DType, Device, Result, Tensor, Var};

pub struct StackedAdapters {
    pub a: Var,
    pub b: Var,
    pub m: usize,
    pub din: usize,
    pub rank: usize,
    pub dout: usize,
}

impl StackedAdapters {
    pub fn new(
        m: usize,
        din: usize,
        dout: usize,
        rank: usize,
        std: f64,
        dev: &Device,
    ) -> Result<Self> {
        let a = Tensor::randn(0f32, std as f32, (m, din, rank), dev)?;
        let b = Tensor::randn(0f32, std as f32, (m, rank, dout), dev)?;
        Ok(Self {
            a: Var::from_tensor(&a)?,
            b: Var::from_tensor(&b)?,
            m,
            din,
            rank,
            dout,
        })
    }

    /// `[B, din]` -> `[M, B, dout]` in one batched pair of matmuls.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _) = x.dims2()?;
        let xs = x.unsqueeze(0)?.broadcast_as((self.m, b, self.din))?;
        xs.broadcast_matmul(self.a.as_tensor())?
            .broadcast_matmul(self.b.as_tensor())
    }

    /// Mixed-precision forward: casts F32-master weights to `dtype` for the
    /// matmuls while the optimizer keeps F32 master state (plan G31c).
    pub fn forward_as(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        let (b, _) = x.dims2()?;
        let xs = x
            .to_dtype(dtype)?
            .unsqueeze(0)?
            .broadcast_as((self.m, b, self.din))?;
        let aa = self.a.as_tensor().to_dtype(dtype)?;
        let bb = self.b.as_tensor().to_dtype(dtype)?;
        xs.broadcast_matmul(&aa)?.broadcast_matmul(&bb)
    }

    /// GPU-only function-space repulsion gradient over stacked `ΔW = B A`.
    /// Returns `[M, din, dout]`; no host roundtrip.
    pub fn repulsion_grad(&self, h: f64) -> Result<Tensor> {
        let delta = self.b.as_tensor().broadcast_matmul(self.a.as_tensor())?; // [M,din,dout]
        let flat = delta.reshape((self.m, self.din * self.dout))?;
        let norm = flat.sqr()?.sum(1)?.sqrt()?;
        let unit = flat.broadcast_div(&norm.unsqueeze(1)?)?;
        let sim = unit.matmul(&unit.t()?)?; // [M,M]
        let keep = (sim * -(1.0 / (h * h)))?.exp()?;
        let keep = keep.sum(1)?;
        keep.unsqueeze(1)?.unsqueeze(1)?.broadcast_mul(&delta)
    }

    pub fn delta_bytes(&self) -> u64 {
        self.m as u64 * self.din as u64 * self.dout as u64 * 4
    }
}
