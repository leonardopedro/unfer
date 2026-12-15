//! Stage 2b of `pcnl/RESEARCH_PLAN.md`: the quantization gates that can be
//! closed without a training campaign.
//!
//! What is asserted here is the part of gate G3b that is a property of the
//! architecture rather than of a dataset:
//!
//! * **G3b(a)** — a per-matrix radial rescale is a gauge change in the
//!   normalized (`Variant::Cosine`) forward map and a real change in the
//!   standard one. The crate's existing pins only cover the *global* rescale;
//!   the per-matrix case is the one quantization needs.
//! * **the `1/‖W‖` law** — under an exact normalization derivative the loss is
//!   degree-0 homogeneous and the gradient is degree-−1, which is why a
//!   norm-shrinking quantizer multiplies the effective step and why the radius is
//!   restored after dequantization.
//! * **radial-free quantization** — with the radius restored, the served matrix
//!   has the same forward value as the raw quantization in the normalized model,
//!   and a different one in the standard model.

use candle_core::{Device, Tensor};
use pcnl::bayes::softmax;
use pcnl::model::{Shapes, Variant, init_flat, loss_and_grad, loss_and_grad_norm};
use pcnl::normalize::NormGrad;
use pcnl::quantize::{QuantSpec, Quantized, frobenius, quantize, restore_radius};

fn tiny() -> Shapes {
    Shapes {
        vocab: 9,
        d: 8,
        ff: 16,
        layers: 2,
    }
}

fn dev() -> &'static Device {
    pcnl::device::stage_device()
}

fn batch() -> (Tensor, Tensor) {
    let tokens = Tensor::from_vec(vec![0u32, 1, 2, 0, 3, 4], &[2, 3], &dev()).expect("tokens");
    let targets = Tensor::from_vec(vec![3u32, 5], &[2], &dev()).expect("targets");
    (tokens, targets)
}

fn loss_at(theta: &Tensor, variant: Variant, tokens: &Tensor, targets: &Tensor) -> f64 {
    loss_and_grad(theta, &tiny(), variant, tokens, targets)
        .expect("loss")
        .0
}

/// Rescale one layout block of the flat vector by `c`.
fn rescaled(theta: &[f32], shapes: &Shapes, which: usize, c: f32) -> Vec<f32> {
    let mut v = theta.to_vec();
    let (start, len, _) = shapes.layout()[which];
    for x in &mut v[start..start + len] {
        *x *= c;
    }
    v
}

fn tensor(v: &[f32]) -> Tensor {
    Tensor::from_vec(v.to_vec(), v.len(), &dev()).expect("cpu tensor")
}

/// G3b(a): the normalized forward sees only each matrix's direction, so a
/// per-matrix rescale is free; the standard forward does not.
#[test]
fn g3b_a_per_matrix_radial_rescale_is_free_only_when_normalized() {
    let shapes = tiny();
    let (tokens, targets) = batch();
    let theta = init_flat(&shapes, 0.4, 21).to_vec1::<f32>().expect("flat");
    let base = tensor(&theta);

    // Every affine block, not only the embedding: matrices and rows both.
    for (which, (_, _, shape)) in shapes.layout().iter().enumerate() {
        let l0 = loss_at(&base, Variant::Cosine, &tokens, &targets);
        for c in [0.37f32, 2.9] {
            let moved = tensor(&rescaled(&theta, &shapes, which, c));
            let l = loss_at(&moved, Variant::Cosine, &tokens, &targets);
            assert!(
                (l - l0).abs() <= 1e-3 * l0.abs().max(1.0),
                "block {which} {shape:?}: cosine loss moved {l0} -> {l} under c={c}"
            );
        }
    }

    // The same matrix rescale is *not* free in the standard variant. Use a
    // weight block (block 0 is the embedding; LN can absorb an input rescale).
    let l0 = loss_at(&base, Variant::Standard, &tokens, &targets);
    let moved = tensor(&rescaled(&theta, &shapes, 1, 2.9));
    let l = loss_at(&moved, Variant::Standard, &tokens, &targets);
    assert!(
        (l - l0).abs() > 1e-4,
        "standard loss should move under a matrix rescale: {l0} vs {l}"
    );
}

/// The measured `1/‖W‖` slope, under the exact normalization derivative: a
/// global rescale by `c` leaves the loss fixed and divides the gradient norm by
/// `c`. This is the law that makes [`restore_radius`] mandatory.
#[test]
fn gradient_norm_scales_inverse_to_the_radius() {
    let shapes = tiny();
    let (tokens, targets) = batch();
    let theta = init_flat(&shapes, 0.3, 5);
    let (l0, g0) = loss_and_grad_norm(
        &theta,
        &shapes,
        Variant::Cosine,
        &tokens,
        &targets,
        NormGrad::Exact,
    )
    .expect("grad");
    let n0 = g0
        .sqr()
        .expect("sq")
        .sum_all()
        .expect("sum")
        .to_scalar::<f32>()
        .expect("s")
        .sqrt();
    for c in [0.25f64, 4.0] {
        let scaled = theta.affine(c, 0.0).expect("affine");
        let (l, g) = loss_and_grad_norm(
            &scaled,
            &shapes,
            Variant::Cosine,
            &tokens,
            &targets,
            NormGrad::Exact,
        )
        .expect("grad");
        let n = g
            .sqr()
            .expect("sq")
            .sum_all()
            .expect("sum")
            .to_scalar::<f32>()
            .expect("s")
            .sqrt();
        assert!((l - l0).abs() <= 1e-3 * l0.abs().max(1.0), "loss at c={c}");
        let ratio = (n * c as f32) / n0;
        assert!(
            (ratio - 1.0).abs() < 0.03,
            "c={c}: c·‖g(cθ)‖/‖g(θ)‖ = {ratio}, expected 1"
        );
    }
}

/// Quantize every affine block of the flat vector, per block, and return the
/// rebuilt vector plus the per-matrix reconstruction records.
fn quantized_flat(theta: &[f32], shapes: &Shapes, spec: QuantSpec) -> (Vec<f32>, Vec<Quantized>) {
    let mut out = theta.to_vec();
    let mut records = Vec::new();
    for (start, len, _) in shapes.layout() {
        let q = quantize(&theta[start..start + len], spec);
        out[start..start + len].copy_from_slice(&q.values);
        records.push(q);
    }
    (out, records)
}

/// Restore every block's radius to its original Frobenius norm.
fn restored_flat(theta: &[f32], shapes: &Shapes, records: &[Quantized]) -> Vec<f32> {
    let mut out = theta.to_vec();
    for (i, (start, len, _)) in shapes.layout().iter().enumerate() {
        let norm = frobenius(&theta[*start..*start + *len]);
        let r = restore_radius(&records[i], norm);
        out[*start..*start + *len].copy_from_slice(&r);
    }
    out
}

/// The radial part of a quantization error is free in the normalized model: raw
/// and radius-restored artifacts score the same. In the standard model they do
/// not, and that contrast is the stage's whole point.
#[test]
fn radial_error_is_free_in_the_normalized_forward() {
    let shapes = tiny();
    let (tokens, targets) = batch();
    let theta = init_flat(&shapes, 0.4, 33).to_vec1::<f32>().expect("flat");
    let spec = QuantSpec::new(4, 32);
    let (raw, records) = quantized_flat(&theta, &shapes, spec);
    let restored = restored_flat(&theta, &shapes, &records);

    // the quantizer does lose radius at this width
    let rho_dev = records
        .iter()
        .map(|q| (q.rho - 1.0).abs())
        .fold(0.0f64, f64::max);
    assert!(
        rho_dev > 1e-4,
        "4-bit rho should move: max |ρ−1| = {rho_dev}"
    );

    for variant in [Variant::Cosine, Variant::Standard] {
        let l_raw = loss_at(&tensor(&raw), variant, &tokens, &targets);
        let l_restored = loss_at(&tensor(&restored), variant, &tokens, &targets);
        let gap = (l_raw - l_restored).abs();
        if variant == Variant::Cosine {
            assert!(
                gap < 1e-3,
                "cosine: radial error should be free, raw {l_raw} vs restored {l_restored}"
            );
        } else {
            assert!(
                gap > 1e-5,
                "standard: radial error must not be free, raw {l_raw} vs restored {l_restored}"
            );
        }
    }
}

/// More bits must move the served function closer to fp32 on both variants; a
/// quantizer that fails this is broken, not "geometry-limited".
#[test]
fn served_fidelity_improves_with_bits() {
    let shapes = tiny();
    let (tokens, targets) = batch();
    let theta = init_flat(&shapes, 0.4, 41).to_vec1::<f32>().expect("flat");
    for variant in [Variant::Cosine, Variant::Standard] {
        let l0 = loss_at(&tensor(&theta), variant, &tokens, &targets);
        let (q4, _) = quantized_flat(&theta, &shapes, QuantSpec::new(4, 0));
        let (q8, _) = quantized_flat(&theta, &shapes, QuantSpec::new(8, 0));
        let e4 = (loss_at(&tensor(&q4), variant, &tokens, &targets) - l0).abs();
        let e8 = (loss_at(&tensor(&q8), variant, &tokens, &targets) - l0).abs();
        assert!(e8 <= e4 + 1e-9, "{variant:?}: 8-bit {e8} vs 4-bit {e4}");
    }
}

/// A tiny sanity check that the classifier-side helpers are not involved: the
/// canary probability vector used by Stage 4 is the same softmax this stage's
/// models use.
#[test]
fn softmax_is_the_stage4_softmax() {
    let p = softmax(&[0.0, 0.0]);
    assert!((p[0] - 0.5).abs() < 1e-15 && (p[1] - 0.5).abs() < 1e-15);
}
