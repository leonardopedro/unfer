//! Inverse-free Shift-Invert Rational Krylov (SIRK) solver for Fock spaces.
//!
//! Generates the forward sequence `w_k = (H - z_k I) w_{k-1}` on the CPU,
//! then projects onto a reduced Hamiltonian and time-evolves the dense
//! subspace with a unitary Padé `exp`. Key pieces:
//!
//! - [`forward_sirk`] — the Krylov basis builder with bounded expansion
//!   (`SirkOpts`) to survive combinatorial explosions.
//! - [`brst`] — BRST projection onto the physical (gauge-invariant) sector.
//! - [`linalg`] — Gram whitening via Hermitian eigendecomposition (replaces
//!   the Cholesky that panicked on degenerate Gram matrices).
//! - [`evolve`] — restarted Krylov (`evolve_restarted`) with state
//!   reconstruction for long evolutions.
//! - [`tensor_state`] / [`registry`] / [`device`] — GPU offload via
//!   candle-core CUDA tensors and device selection (`cuda_if_available`).

pub mod auto;
pub mod brst;
pub mod certificate;
pub mod device;
pub mod evolve;
pub mod forward_sirk;
pub mod joint_sirk;
pub mod linalg;
pub mod mass_gap_spec;
pub mod ns_certificate;
// M5: Kani harnesses for the pure mass-gap core. `cargo kani` sets the
// `kani` cfg and verifies lib targets only (its CLI has no `--tests`), so
// the harnesses live here rather than in `tests/`. A plain build compiles an
// empty module, and no `#[test]` lives there, so suite counts do not move.
#[cfg(kani)]
mod mass_gap_kani;
pub mod qed_certificate;
pub mod qym_certificate;
pub mod registry;
pub mod sm_bridge;
pub mod sm_brst_fock;
pub mod sm_brst_quotient;
pub mod sm_constraints_bridge;
pub mod sm_defect;
pub mod sm_manifest;
pub mod tensor_state;

pub use certificate::{
    Certificate, DiagonalExclusion, GapCertificate, InertiaCount, LanczosRitz, MatchingExclusion,
    Ordering, PhysicalGapCertificate, SpectrumCertificate, SpectrumCluster, certified_ground_state,
    certified_mass_gap, certified_ritz_values, certify_spectrum, emit_gap_certificate_ndjson,
    emit_gap_certificate_ndjson_with, emit_physical_gap_ndjson, emit_physical_gap_ndjson_with,
    emit_ritz_bands_ndjson, inertia_below, inertia_below_with, lanczos_ritz,
};
pub use device::best_device;
pub use evolve::evolve_restarted;
pub use forward_sirk::{
    ForwardSirkResult, SirkOpts, certified_mass_gap_parity, mass_gap_from_sectors,
    solve_forward_sirk, solve_forward_sirk_truncated, solve_forward_sirk_with_matvec,
    solve_forward_sirk_with_opts, truncated_matvec,
};
pub use linalg::{GRAM_REL_TOL, SirkError, Whitening, whiten_gram};
pub use registry::StateDictionary;
pub use tensor_state::TensorState;

use nested_fock_algebra::{Hamiltonian, QuantumState};
use num_complex::Complex64;

/// Legacy MatrixFreeOperator trait for backward compatibility.
pub trait MatrixFreeOperator: Sync {
    fn apply(&self, x: &QuantumState) -> QuantumState;

    fn inner_product(a: &QuantumState, b: &QuantumState) -> Complex64 {
        QuantumState::inner_product(a, b)
    }

    fn scale_and_add(a: &mut QuantumState, b: &QuantumState, scale: Complex64) {
        a.scale_and_add(b, scale);
    }

    fn norm(a: &QuantumState) -> f64 {
        QuantumState::inner_product(a, a).re.sqrt()
    }
}

impl MatrixFreeOperator for Hamiltonian {
    fn apply(&self, x: &QuantumState) -> QuantumState {
        self.apply(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use nested_fock_algebra::{InnerBosonicState, OuterState};

    #[test]
    fn test_state_registry() {
        let mut registry = StateDictionary::new();
        let mut s1 = OuterState::vacuum();
        let mut b1 = InnerBosonicState::vacuum();
        b1.modes.insert(0, 1);
        s1.bosonic.insert(b1, 1);

        let idx1 = registry.get_or_insert(s1.clone());
        let idx2 = registry.get_or_insert(OuterState::vacuum());
        let idx3 = registry.get_or_insert(s1);

        assert_eq!(idx1, 0);
        assert_eq!(idx2, 1);
        assert_eq!(idx3, 0);
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn test_tensor_inner_product() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let mut registry = StateDictionary::new();

        let mut qs1 = QuantumState::vacuum();
        let mut s1 = OuterState::vacuum();
        let mut b1 = InnerBosonicState::vacuum();
        b1.modes.insert(0, 1);
        s1.bosonic.insert(b1, 1);
        qs1.components.insert(s1, Complex64::new(0.5, 0.5));

        let mut qs2 = QuantumState::vacuum();
        qs2.components
            .insert(OuterState::vacuum(), Complex64::new(1.0, 0.0));

        // Pre-register all states
        registry.register(&qs1);
        registry.register(&qs2);

        let ts1 = TensorState::from_quantum_state(&qs1, &mut registry, &device)?;
        let ts2 = TensorState::from_quantum_state(&qs2, &mut registry, &device)?;

        let prod = ts1.inner_product(&ts2)?;
        // <qs1 | qs2> = qs1[vac]* qs2[vac] = 1.0* * 1.0 = 1.0
        // QuantumState::vacuum() starts with 1.0 at vac.
        assert!((prod.re - 1.0).abs() < 1e-10);
        assert!(prod.im.abs() < 1e-10);

        Ok(())
    }
}
