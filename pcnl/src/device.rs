//! Device selection for the `RESEARCH_PLAN.md` stages (CPU by default, GPU
//! when explicitly requested), shared by the library and the examples.
//!
//! The T1 gates were measured on the CPU device; they stay the reference tier.
//! The GPU tier is a *paired* arm: set `AVM_PCNL_DEVICE=gpu` in a build that
//! has `--features cuda` to run the same stage on `Device::cuda_if_available(0)`.
//! With the feature absent or the variable unset/anything else, this returns
//! exactly the CPU device, so the recorded CPU numbers do not move.
//!
//! A single `OnceLock` is deliberate: every tensor in a stage (including
//! tensors built inside library helpers) must resolve to the same device, and
//! the selector is read on hot paths.
use candle_core::Device;
use std::sync::OnceLock;

static STAGE_DEVICE: OnceLock<Device> = OnceLock::new();

/// The device this stage runs on, resolved once per process.
pub fn stage_device() -> &'static Device {
    STAGE_DEVICE.get_or_init(|| {
        #[cfg(feature = "cuda")]
        {
            if std::env::var("AVM_PCNL_DEVICE").ok().as_deref() == Some("gpu") {
                // Strict acquisition (plan §3b, G-GPU-3): a missing device is
                // a refusal, never a silent CPU fallback.
                return Device::new_cuda(0).expect(
                    "E-GPU-1: AVM_PCNL_DEVICE=gpu but CUDA device 0 could not be acquired",
                );
            }
        }
        Device::Cpu
    })
}

/// Label used in gate logs and manifest provenance.
pub fn stage_device_label() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        if std::env::var("AVM_PCNL_DEVICE").ok().as_deref() == Some("gpu") {
            return "gpu";
        }
    }
    "cpu"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_device_is_cpu() {
        // The test binary is built without the cuda feature in normal runs;
        // with the feature present, the env var is unset in `cargo test`.
        if std::env::var_os("AVM_PCNL_DEVICE").is_none() {
            assert!(matches!(stage_device(), Device::Cpu));
            assert_eq!(stage_device_label(), "cpu");
        }
    }
}
