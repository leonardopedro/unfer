//! Device-resident Adam for the GPU-native tiers (plan §3b, G-GPU-6).
//!
//! Parameters, first/second moments and the whole step loop stay on the
//! selected device. The only host reads are the final reported metrics, never
//! per-step `to_vec1`/`to_scalar` syncs.
use candle_core::{DType, Device, Result, Tensor, Var};

#[derive(Debug, Default)]
pub struct TransferCounters {
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
}

pub struct GpuAdam {
    m: Tensor,
    v: Tensor,
    t: usize,
    lr: f64,
    b1: f64,
    b2: f64,
    eps: f64,
}

impl GpuAdam {
    pub fn new(shape: &[usize], dev: &Device, lr: f64) -> Result<Self> {
        Ok(Self {
            m: Tensor::zeros(shape, DType::F32, dev)?,
            v: Tensor::zeros(shape, DType::F32, dev)?,
            t: 0,
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
        })
    }

    /// One Adam step entirely in VRAM. `grad` must already be on `dev`.
    ///
    /// The two moments are **detached** after each update. Candle records an
    /// op for every tensor, so a moment rebuilt from itself (`m <- a*m + b*g`)
    /// keeps the whole per-step chain alive: the state grows by one full
    /// parameter copy per variable per step and never shrinks. That was the
    /// measured device ramp (`2026-12-23f`): `s0, m = 4` went from `2693 MB`
    /// at 20 steps to an out-of-memory failure at 200. `detach()` shares the
    /// storage of the new tensor and drops its history, so the state is one
    /// copy again. The update itself is unchanged.
    pub fn step(&mut self, var: &Var, grad: &Tensor) -> Result<()> {
        self.t += 1;
        let g = grad.to_dtype(DType::F32)?;
        self.m = (&self.m * self.b1 + g.affine(1.0 - self.b1, 0.0)?)?.detach();
        self.v = (&self.v * self.b2 + (&g * &g)?.affine(1.0 - self.b2, 0.0)?)?.detach();
        let bc1 = 1.0 - self.b1.powi(self.t as i32);
        let bc2 = 1.0 - self.b2.powi(self.t as i32);
        let mhat = (&self.m * (1.0 / bc1))?;
        let vhat = (&self.v * (1.0 / bc2))?;
        let denom = (vhat.sqrt()? + self.eps)?;
        let update = (&mhat / &denom)?;
        let next = (var.as_tensor() - update.affine(self.lr, 0.0)?)?.detach();
        var.set(&next)
    }

    pub fn state_bytes(&self) -> u64 {
        2 * self.m.elem_count() as u64 * 4 // F32 moments
    }
}
