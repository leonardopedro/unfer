//! Stage 0–1 of `pcnl/RESEARCH_PLAN.md`: the adapter's canonical gauge and the
//! declared distances.
//!
//! A rank-`r` adapter is stored as a pair `(A, B)` with `ΔW = B A`, `A` of shape
//! `r × d_in` with orthonormal rows and `B` of shape `d_out × r`. The product is
//! invariant under `(A, B) ↦ (A Rᵀ, B R)` for orthogonal `R`, so the pair carries
//! `r(r−1)/2` gauge directions that a distance, a buffer entry or a quantizer
//! must not see. [`canonical_pair`] fixes the gauge by the SVD of `ΔW` and a sign
//! convention, which makes the pair unique up to a row permutation:
//!
//! ```text
//! ΔW = U S Vᵀ  ⇒  A = Vᵀ_r  (orthonormal rows),  B = U_r S_r.
//! ```
//!
//! Everything here is a pure function of `ΔW`, so a test asserts invariance by
//! rebuilding an adapter under a random orthogonal `R` and comparing.
//!
//! The distances are the ones the plan promotes: [`d_w`] (adapter product,
//! gauge-invariant and scale-covariant), [`principal_angles`] (subspace) and
//! [`d_f`] (function space, the gauge-free primary). The latent distance is
//! [`latent_cosine_distance`]; with a readout-only adapter it is identically `0`
//! (`1` in the plan's `1−cos` form for a zero-centred proxy), which is the
//! declared control rather than a diversity term.

use nalgebra::{DMatrix, DVector};

/// A canonical rank-`r` adapter: `ΔW = b * a`, `a` has orthonormal rows.
#[derive(Clone, Debug)]
pub struct Adapter {
    /// `r × d_in`, orthonormal rows, sign-fixed.
    pub a: DMatrix<f64>,
    /// `d_out × r`.
    pub b: DMatrix<f64>,
}

impl Adapter {
    /// The adapter product `ΔW = b a` (`d_out × d_in`).
    pub fn delta(&self) -> DMatrix<f64> {
        &self.b * &self.a
    }

    /// Number of trainable values, `r(d_in + d_out)`.
    pub fn n_params(&self) -> usize {
        self.a.nrows() * (self.a.ncols() + self.b.nrows())
    }
}

/// Sign-fix a row: first non-zero entry positive, so `A` and `−A` are not two
/// canonical pairs.
fn sign_fix(a: &mut DMatrix<f64>, b: &mut DMatrix<f64>) {
    for row in 0..a.nrows() {
        let first = (0..a.ncols())
            .map(|c| a[(row, c)])
            .find(|v| v.abs() > 1e-12);
        if first.is_some_and(|v| v < 0.0) {
            for c in 0..a.ncols() {
                a[(row, c)] = -a[(row, c)];
            }
            for r in 0..b.nrows() {
                b[(r, row)] = -b[(r, row)];
            }
        }
    }
}

/// **The canonical pair** of `ΔW` at rank `r`: `ΔW = b a` with `a aᵀ = I_r`.
///
/// `a` is the row space of `ΔW` (the first `r` right singular vectors), `b` is
/// the projection `ΔW aᵀ`, and both are sign-fixed. The pair is unique up to a
/// permutation of the `r` rows when the singular values are distinct; degenerate
/// singular values give an orthogonal family, which is reported by
/// [`singular_gap`] rather than silently resolved.
pub fn canonical_pair(delta: &DMatrix<f64>, r: usize) -> Adapter {
    assert!(
        r >= 1 && r <= delta.nrows().min(delta.ncols()),
        "rank {r} out of range"
    );
    // The right singular vectors of `ΔW` are the left ones of `ΔWᵀ`, and taking
    // them from the transposed factorization keeps the ordering tied to the
    // singular values without depending on how a wide `m < n` factorization
    // lays out `v_t`.
    let u_t = delta
        .transpose()
        .svd(true, false)
        .u
        .expect("u requested on the transpose");
    let mut a = DMatrix::zeros(r, delta.ncols());
    for i in 0..r {
        for c in 0..delta.ncols() {
            a[(i, c)] = u_t[(c, i)];
        }
    }
    // `B = ΔW Aᵀ` is the projection onto the row space; with `A Aᵀ = I` the pair
    // reconstructs `ΔW` to rounding error.
    let mut b = delta * a.transpose();
    sign_fix(&mut a, &mut b);
    Adapter { a, b }
}

/// `s_r / s_1`, the relative gap at the truncation rank. Above ~`0.1` the rank
/// is not well separated and the canonical pair is one of an orthogonal family.
pub fn singular_gap(delta: &DMatrix<f64>, r: usize) -> f64 {
    let s = delta.clone().svd(false, false).singular_values;
    if s.is_empty() || s[0] == 0.0 || r >= s.len() {
        return 0.0;
    }
    s[r] / s[0]
}

/// `d_W(ΔW) = ‖ΔW‖_F / √(d_in d_out)` — the plan's scale-covariant adapter
/// distance to the *zero* adapter; the pairwise form is
/// `d_W(ΔW − ΔW_b)`.
pub fn d_w(delta: &DMatrix<f64>) -> f64 {
    let n = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    n / ((delta.nrows() * delta.ncols()) as f64).sqrt()
}

/// `d_W(ΔW − ΔW_b)`, the pairwise distance Stage 1 uses.
pub fn dw_between(x: &DMatrix<f64>, y: &DMatrix<f64>) -> f64 {
    assert_eq!(x.shape(), y.shape(), "adapter shapes disagree");
    d_w(&(x - y))
}

/// Cosines of the principal angles between the row spaces of two canonical `A`s,
/// largest first.
///
/// `cos θ_i` are the singular values of `A₁ A₂ᵀ`; `θ_1 = 0` means a shared
/// direction. The plan requires this to be invariant under a change of the
/// orthonormal basis, which it is by construction.
pub fn principal_angles(a1: &DMatrix<f64>, a2: &DMatrix<f64>) -> Vec<f64> {
    assert_eq!(a1.ncols(), a2.ncols(), "different ambient dimension");
    assert_eq!(a1.nrows(), a2.nrows(), "different rank");
    let m = a1 * a2.transpose();
    let mut cos: Vec<f64> = m
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .collect();
    cos.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    cos.iter().map(|c| c.clamp(-1.0, 1.0)).collect()
}

/// The subspace distance `1 − mean(cos θ_i) ∈ [0, 1]` (0 for identical row
/// spaces, 1 for orthogonal ones).
pub fn subspace_distance(a1: &DMatrix<f64>, a2: &DMatrix<f64>) -> f64 {
    let cos = principal_angles(a1, a2);
    if cos.is_empty() {
        return 0.0;
    }
    1.0 - cos.iter().sum::<f64>() / cos.len() as f64
}

/// **The primary, gauge-free distance.** `d_f(f, f_b) = (mean_x ‖f(x)−f_b(x)‖²)^{1/2}`.
///
/// Predictions are per row, so a classifier passes its probability rows and a
/// regressor its outputs; the function is whatever the arm serves.
pub fn d_f(pred: &[Vec<f64>], pred_b: &[Vec<f64>]) -> f64 {
    assert_eq!(pred.len(), pred_b.len(), "different row counts");
    if pred.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0;
    for (p, q) in pred.iter().zip(pred_b) {
        assert_eq!(p.len(), q.len(), "different output widths");
        acc += p.iter().zip(q).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    }
    (acc / pred.len() as f64).sqrt()
}

/// `1 − cos(z, z_b)` on the declared latent proxy.
///
/// A zero vector has no direction, and with a readout-only adapter every member's
/// proxy is the *same* vector, so the plan's control is `0` here. Returning `0`
/// rather than `1` for the zero case keeps the control honest instead of
/// manufacturing a distance from an undefined direction.
pub fn latent_cosine_distance(z: &[f64], z_b: &[f64]) -> f64 {
    assert_eq!(z.len(), z_b.len(), "different latent widths");
    let nz = z.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nb = z_b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if nz == 0.0 || nb == 0.0 {
        return 0.0;
    }
    let dot: f64 = z.iter().zip(z_b).map(|(x, y)| x * y).sum();
    (1.0 - dot / (nz * nb)).clamp(0.0, 2.0)
}

/// Rank member indices by the **data** objective $\Phi$ alone, lowest first.
///
/// Ties keep the incumbent order (`sort_by_key` is stable), which is the plan's
/// elite-buffer tie rule. Admission and ranking never see the penalised
/// objective: a diversity term may decide *where* the next member trains, not
/// who is elite.
pub fn rank_by_phi(phi: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..phi.len()).collect();
    idx.sort_by(|&a, &b| {
        phi[a]
            .partial_cmp(&phi[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx
}

/// The elite buffer: the `k` best $\Phi$ entries, as references to their
/// $\Delta W$.
///
/// `phi.len()` must equal `deltas.len()`. `k = 0` is the empty buffer (the
/// $\lambda$-free control); `k ≥ n` is the whole set, the declared
/// "buffer is the ensemble" control.
pub fn elite_buffer<'a>(
    deltas: &'a [DMatrix<f64>],
    phi: &[f64],
    k: usize,
) -> Vec<&'a DMatrix<f64>> {
    assert_eq!(deltas.len(), phi.len(), "one Phi value per member");
    rank_by_phi(phi)
        .into_iter()
        .take(k)
        .map(|i| &deltas[i])
        .collect()
}

/// Re-parameterize `(A, B) ↦ (A Rᵀ, B R)` for an orthogonal `r × r` matrix `R`.
///
/// A test hook: the product, `d_W` and the canonical pair must not move, and
/// [`principal_angles`] must not move either. Storing the uncanonicalised pair is
/// what makes a buffer entry a specific representative of a gauge orbit, which
/// the buffer's fit-row hash cannot repair.
pub fn rotate(adapter: &Adapter, r_orth: &DMatrix<f64>) -> Adapter {
    assert_eq!(r_orth.nrows(), r_orth.ncols(), "R must be square");
    assert_eq!(
        r_orth.nrows(),
        adapter.a.nrows(),
        "R and adapter rank disagree"
    );
    Adapter {
        a: r_orth * &adapter.a,
        b: &adapter.b * r_orth.transpose(),
    }
}

/// A seeded orthogonal matrix by Gram–Schmidt on a Gaussian matrix.
///
/// Deterministic so a test failure is reproducible; no test depends on the
/// distribution beyond orthogonality, which is asserted in the tests.
pub fn random_orthogonal(r: usize, seed: u64) -> DMatrix<f64> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = StandardNormal;
    let mut m = DMatrix::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            m[(i, j)] = <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng);
        }
    }
    // Modified Gram–Schmidt, column by column.
    for j in 0..r {
        let mut col = DVector::zeros(r);
        for i in 0..r {
            col[i] = m[(i, j)];
        }
        for k in 0..j {
            let mut qk = DVector::zeros(r);
            for i in 0..r {
                qk[i] = m[(i, k)];
            }
            let dot = qk.dot(&col);
            col -= qk * dot;
        }
        let n = col.norm();
        let col = if n > 1e-12 {
            col / n
        } else {
            DVector::zeros(r)
        };
        for i in 0..r {
            m[(i, j)] = col[i];
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta(d_out: usize, d_in: usize, r: usize, seed: u64) -> DMatrix<f64> {
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let normal = StandardNormal;
        let l = DMatrix::from_fn(d_out, r, |_, _| {
            <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng)
        });
        let rr = DMatrix::from_fn(r, d_in, |_, _| {
            <StandardNormal as Distribution<f64>>::sample(&normal, &mut rng)
        });
        l * rr
    }

    fn max_abs(m: &DMatrix<f64>) -> f64 {
        m.iter().map(|v| v.abs()).fold(0.0, f64::max)
    }

    #[test]
    fn canonical_pair_reconstructs_the_product() {
        let d = delta(20, 30, 4, 7);
        let ad = canonical_pair(&d, 4);
        let resid = max_abs(&(ad.delta() - &d));
        assert!(resid < 1e-10, "ΔW must be reproduced; residual {resid:e}");
        assert_eq!(ad.a.nrows(), 4);
        // a aᵀ = I
        let g = &ad.a * ad.a.transpose();
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (g[(i, j)] - want).abs() < 1e-10,
                    "gram {i},{j} = {}",
                    g[(i, j)]
                );
            }
        }
    }

    #[test]
    fn gauge_rotation_moves_nothing_observable() {
        let d = delta(20, 30, 4, 11);
        let ad = canonical_pair(&d, 4);
        let q = random_orthogonal(4, 99);
        let rotated = rotate(&ad, &q);
        // the product, the norm and the canonical pair are gauge-invariants
        assert!((max_abs(&(rotated.delta() - &d))) < 1e-10);
        assert!((d_w(&rotated.delta()) - d_w(&d)).abs() < 1e-12);
        let again = canonical_pair(&rotated.delta(), 4);
        assert!((max_abs(&(again.delta() - &d))) < 1e-10);
        // and so is the subspace
        assert!(subspace_distance(&ad.a, &again.a) < 1e-10);
        assert!(subspace_distance(&ad.a, &ad.a) < 1e-12);
    }

    #[test]
    fn canonical_pair_is_orthogonally_invariant_off_the_manifold() {
        // A pair that is *not* canonical is still mapped to the same canonical
        // pair, which is the property the buffer relies on.
        let d = delta(12, 9, 3, 5);
        let ad = canonical_pair(&d, 3);
        let noisy = Adapter {
            a: &ad.a * 1.7,
            b: &ad.b * 0.4,
        };
        let product = noisy.delta();
        let c = canonical_pair(&product, 3);
        assert!(max_abs(&(c.delta() - &product)) < 1e-10);
        // the row space is untouched by the non-canonical scaling
        assert!(subspace_distance(&c.a, &ad.a) < 1e-10);
    }

    #[test]
    fn d_w_is_scale_covariant_and_zero_on_identical() {
        let d = delta(10, 14, 2, 3);
        assert_eq!(dw_between(&d, &d), 0.0);
        assert!((d_w(&(d.clone() * 2.0)) - 2.0 * d_w(&d)).abs() < 1e-12);
        // a random pair is not at distance zero
        let e = delta(10, 14, 2, 4);
        assert!(dw_between(&d, &e) > 0.0);
    }

    #[test]
    fn zero_adapter_is_rank_deficient_but_well_defined() {
        let z = DMatrix::zeros(6, 5);
        let ad = canonical_pair(&z, 2);
        assert_eq!(max_abs(&ad.delta()), 0.0);
        assert_eq!(d_w(&z), 0.0);
        assert_eq!(singular_gap(&z, 1), 0.0);
    }

    #[test]
    fn principal_angles_are_one_for_identical_and_small_for_shared() {
        let d = delta(8, 12, 3, 21);
        let ad = canonical_pair(&d, 3);
        let q = random_orthogonal(3, 5);
        let rot = Adapter {
            a: &q * &ad.a,
            b: &ad.b * q.transpose(),
        };
        // the same subspace, a different basis
        assert!(subspace_distance(&ad.a, &rot.a) < 1e-10);
        let other = canonical_pair(&delta(8, 12, 3, 22), 3);
        assert!(subspace_distance(&ad.a, &other.a) > 0.1);
    }

    #[test]
    fn d_f_and_latent_controls() {
        let p = vec![vec![0.7, 0.3], vec![0.2, 0.8]];
        assert_eq!(d_f(&p, &p), 0.0);
        let q = vec![vec![0.6, 0.4], vec![0.2, 0.8]];
        // one row differs by 0.1 in two coordinates: sqrt(0.02 / 2) = 0.1
        assert!((d_f(&p, &q) - 0.1).abs() < 1e-12);
        // readout-only control: the same proxy for every member
        let z = vec![0.3, -0.1, 0.9];
        assert_eq!(latent_cosine_distance(&z, &z), 0.0);
        // and a zero proxy has no direction, so the control stays at zero
        assert_eq!(latent_cosine_distance(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn elite_buffer_ranks_by_phi_and_keeps_ties() {
        let a = delta(4, 5, 2, 1);
        let b = delta(4, 5, 2, 2);
        let c = delta(4, 5, 2, 3);
        let deltas = vec![a.clone(), b.clone(), c.clone()];
        // ties keep the incumbent order: index 1 before index 0
        let order = rank_by_phi(&[2.0, 1.0, 1.0]);
        assert_eq!(order, vec![1, 2, 0]);
        let buf = elite_buffer(&deltas, &[2.0, 1.0, 1.0], 2);
        assert_eq!(buf.len(), 2);
        assert_eq!(buf[0], &b);
        assert_eq!(buf[1], &c);
        // k=0 is the empty control, k>=n is the whole set
        assert!(elite_buffer(&deltas, &[3.0, 2.0, 1.0], 0).is_empty());
        assert_eq!(elite_buffer(&deltas, &[3.0, 2.0, 1.0], 9).len(), 3);
        // the ranking is not the penalised objective: Phi alone decides
        assert_eq!(rank_by_phi(&[0.1, 0.0, 0.2]), vec![1, 0, 2]);
        assert_eq!(a, delta(4, 5, 2, 1));
    }

    #[test]
    fn random_orthogonal_is_orthogonal() {
        for r in [1usize, 3, 6] {
            let q = random_orthogonal(r, 17 + r as u64);
            let g = q.transpose() * &q;
            for i in 0..r {
                for j in 0..r {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((g[(i, j)] - want).abs() < 1e-10);
                }
            }
        }
    }
}
