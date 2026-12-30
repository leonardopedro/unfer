//! Canonical Lagrangian Navier–Stokes inner Hamiltonians (`NSN-1`).
//!
//! This module promotes the one-parcel, weak-compressibility penalty and
//! barotropic acoustic-fiber inner operators out of the `fock_sirk` test
//! helpers into the library.  Every operator is built with
//! [`crate::exact_inner::InnerExpr`] and keeps all inner scalar constants:
//! no normal-ordering, scalar subtraction, occupation cutoff or amplitude
//! pruning is performed here.
//!
//! * [`one_parcel_expression`] is
//!   `h = ½ Σ_m P_m² + ν Σ_m Q_m² + Σ_m f_m P_m` with `ω = √(2ν)`,
//!   `Q_m = ω^{-1/2}(a_m + a_m†)/√2` and `P_m = ω^{1/2} i(a_m† − a_m)/√2`
//!   (`[Q_m, P_m] = i`).  This is a displaced harmonic oscillator; it carries
//!   no nonlinearity and no pressure.
//! * [`penalty_family_expression`] adds the weak-compressibility penalty
//!   `V_κ = κ (det F − 1)²` with `det F = Π_m (1 + Q_m)`.  At finite `κ` this
//!   is the quadratic-in-`(J − 1)` special case, not the `κ → ∞` incompressible
//!   limit.
//! * [`acoustic_fiber_expression`] is the gapless linearized compressible
//!   fiber `h_ac(k) = π²/(2ρ̄) + ½ ρ̄ c² k² s²` in one bosonic canonical pair.
//!   Its frequency `c |k|` vanishes as `k → 0`; it is not a mass gap.
//! * [`d_gamma_enclosure`] applies the single outer `dΓ` lift to any inner
//!   state, preserving constants and all terms.
//!
//! The classical Navier–Stokes PDE regularity, cavitation `J → 0⁺`, shocks
//! and the non-barotropic extension remain outside this library layer.

use crate::exact_inner::{
    ActionError, ActionLimits, InnerExpr, InnerLadder, NestedVector,
};
use num_complex::Complex64;

/// The canonical oscillator frequency `ω = √(2ν)` of a parcel mode.
pub fn parcel_frequency(nu: f64) -> f64 {
    (2.0 * nu).sqrt()
}

/// The canonical parcel coordinate `Q_m = ω^{-1/2}(a_m + a_m†)/√2`.
pub fn parcel_coordinate(nu: f64, mode: u32) -> InnerExpr {
    let omega = parcel_frequency(nu);
    let inv = Complex64::from(1.0 / (2.0 * omega).sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(inv),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(inv),
    ])
}

/// The canonical parcel momentum `P_m = ω^{1/2} i(a_m† − a_m)/√2`.
pub fn parcel_momentum(nu: f64, mode: u32) -> InnerExpr {
    let omega = parcel_frequency(nu);
    let c = Complex64::new(0.0, (omega / 2.0).sqrt());
    InnerExpr::Sum(vec![
        InnerExpr::Ladder(InnerLadder::BosonCreate(mode)).scaled(c),
        InnerExpr::Ladder(InnerLadder::BosonAnnihilate(mode)).scaled(-c),
    ])
}

/// The canonical one-parcel Lagrangian operator
/// `h = ½ Σ_m P_m² + ν Σ_m Q_m² + Σ_m f_m P_m`.
pub fn one_parcel_expression(nu: f64, force: [f64; 3]) -> InnerExpr {
    let mut terms = Vec::new();
    for mode in 0..3u32 {
        let q = parcel_coordinate(nu, mode);
        let p = parcel_momentum(nu, mode);
        terms.push(
            InnerExpr::Product(vec![p.clone(), p.clone()])
                .scaled(Complex64::from(0.5)),
        );
        terms.push(
            InnerExpr::Product(vec![q.clone(), q]).scaled(Complex64::from(nu)),
        );
        terms.push(p.scaled(Complex64::from(force[mode as usize])));
    }
    InnerExpr::Sum(terms)
}

/// The Galerkin determinant polynomial `det F − 1 = Π_m (1 + Q_m) − 1`.
pub fn volume_expression(nu: f64) -> InnerExpr {
    let one = InnerExpr::Scalar(Complex64::from(1.0));
    let mut product = one.clone();
    for mode in 0..3u32 {
        product = InnerExpr::Product(vec![
            product,
            InnerExpr::Sum(vec![one.clone(), parcel_coordinate(nu, mode)]),
        ]);
    }
    InnerExpr::Sum(vec![
        product,
        InnerExpr::Scalar(Complex64::from(-1.0)),
    ])
}

/// The one-parcel operator with weak-compressibility penalty
/// `V_κ = κ (det F − 1)²`.
pub fn penalty_family_expression(nu: f64, force: [f64; 3], kappa: f64) -> InnerExpr {
    let one_parcel = one_parcel_expression(nu, force);
    if kappa == 0.0 {
        return one_parcel;
    }
    let volume = volume_expression(nu);
    let penalty = InnerExpr::Product(vec![volume.clone(), volume])
        .scaled(Complex64::from(kappa));
    InnerExpr::Sum(vec![one_parcel, penalty])
}

/// The linearized compressible barotropic acoustic fiber in one bosonic
/// canonical pair (`[s, π] = i`):
/// `h_ac(k) = π²/(2ρ̄) + ½ ρ̄ c² k² s²`.
///
/// The frequency is `c |k|`, which is **gapless** as `k → 0`; this is not a
/// confined oscillator with a positive mass gap.
pub fn acoustic_fiber_expression(rho_bar: f64, sound_speed: f64, momentum: f64) -> InnerExpr {
    let s = InnerExpr::coordinate(0);
    let pi = InnerExpr::momentum(0);
    let stiffness = 0.5 * rho_bar * sound_speed * sound_speed * momentum * momentum;
    InnerExpr::Sum(vec![
        InnerExpr::Product(vec![pi.clone(), pi])
            .scaled(Complex64::from(1.0 / (2.0 * rho_bar))),
        InnerExpr::Product(vec![s.clone(), s]).scaled(Complex64::from(stiffness)),
    ])
}

/// Apply the single outer `dΓ` lift to an inner Hamiltonian without dropping
/// any term or scalar constant.
pub fn d_gamma_enclosure(
    h: &InnerExpr,
    state: &NestedVector,
    limits: ActionLimits,
) -> Result<NestedVector, ActionError> {
    h.d_gamma(state, limits)
}
