//! Real-dataset VQ codebook construction for `Stage 39-GPU` `Task N1`
//! (`RESEARCH_PLAN.md` §3c, the predeclared Phase C asset).
//!
//! §3c names `CIFAR-10` as the `Task N1` narrow domain. This module turns the
//! published CIFAR-10 binary release into the declared task wire format:
//!
//! * `codes_u32 [N, L]` — nearest codebook entry per patch of each image,
//! * `embeddings_f32 [V, D]` — the codebook centroids projected to `D` dims,
//! * `inputs_f32 [N, D_in]` — a pooled grayscale view of the image.
//!
//! Nothing here is random or hand-written: the codes come from the images, and
//! the codebook comes from k-means over the patches of the release. The
//! predeclared provenance string records the digest of the batch files read, so
//! a staged task can be traced back to the bytes it came from.
//!
//! The codebook is a **VQ tokenizer stand-in**: it is `256` entries fitted on
//! `8×8` patches, as §3c declares. It is not an LLM and makes no claim to be
//! one — the claim it supports is only that the task the driver runs is derived
//! from a published external dataset.

use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::codebook_task::Lcg;
use crate::llm_cache::AssetError;

/// One CIFAR-10 image: 3 planar `32×32` channels, row-major, plus its label.
#[derive(Clone)]
pub struct CifarImage {
    pub label: u8,
    pub rgb: Vec<u8>,
}

/// The loaded release: the five train batches and the test batch.
pub struct Cifar10 {
    pub train: Vec<CifarImage>,
    pub test: Vec<CifarImage>,
    /// Digest over the batch files read, in name order.
    pub batches_sha256: String,
}

const IMAGE_BYTES: usize = 3 * 32 * 32;
const RECORD_BYTES: usize = 1 + IMAGE_BYTES;

fn read_batch(path: &Path) -> Result<Vec<CifarImage>, AssetError> {
    let raw = std::fs::read(path)
        .map_err(|e| AssetError::new(format!("cannot read {}: {e}", path.display())))?;
    if raw.is_empty() || raw.len() % RECORD_BYTES != 0 {
        return Err(AssetError::new(format!(
            "{} is not a CIFAR-10 binary batch ({} bytes is not a multiple of {})",
            path.display(),
            raw.len(),
            RECORD_BYTES
        )));
    }
    Ok(raw
        .chunks_exact(RECORD_BYTES)
        .map(|r| CifarImage {
            label: r[0],
            rgb: r[1..].to_vec(),
        })
        .collect())
}

/// Locate the batch files inside `dir` (either the extracted
/// `cifar-10-batches-bin/` directory itself or its parent).
fn batch_dir(dir: &Path) -> PathBuf {
    let nested = dir.join("cifar-10-batches-bin");
    if nested.join("test_batch.bin").exists() {
        nested
    } else {
        dir.to_path_buf()
    }
}

impl Cifar10 {
    /// Read the published binary release. Train batches `1..=5` and
    /// `test_batch.bin` are required; a missing file is a refusal, never a
    /// smaller fallback.
    pub fn read(dir: &Path) -> Result<Self, AssetError> {
        let dir = batch_dir(dir);
        let mut files = Vec::new();
        for i in 1..=5 {
            files.push(dir.join(format!("data_batch_{i}.bin")));
        }
        files.push(dir.join("test_batch.bin"));
        for f in &files {
            if !f.exists() {
                return Err(AssetError::new(format!(
                    "missing CIFAR-10 batch {}",
                    f.display()
                )));
            }
        }
        let mut sha = crate::llm_cache::Sha256::new();
        let mut train = Vec::new();
        for f in &files[..5] {
            let raw = std::fs::read(f)
                .map_err(|e| AssetError::new(format!("cannot read {}: {e}", f.display())))?;
            sha.update(&raw);
            train.extend(read_batch(f)?);
        }
        let raw = std::fs::read(&files[5])
            .map_err(|e| AssetError::new(format!("cannot read {}: {e}", files[5].display())))?;
        sha.update(&raw);
        let test = read_batch(&files[5])?;
        Ok(Self {
            train,
            test,
            batches_sha256: sha.finalize_hex(),
        })
    }
}

/// `[grid*grid, (32/grid)^2 * 3]` patch matrix of one image, values in `[-1, 1]`.
pub fn image_patches(img: &CifarImage, grid: usize) -> Vec<f32> {
    let side = 32 / grid;
    let mut out = Vec::with_capacity(grid * grid * side * side * 3);
    for gy in 0..grid {
        for gx in 0..grid {
            for c in 0..3 {
                for y in 0..side {
                    for x in 0..side {
                        let py = gy * side + y;
                        let px = gx * side + x;
                        let v = img.rgb[c * 1024 + py * 32 + px] as f32 / 127.5 - 1.0;
                        out.push(v);
                    }
                }
            }
        }
    }
    out
}

/// `[side*side]` pooled grayscale view of one image, values in `[-1, 1]`.
pub fn image_gray_input(img: &CifarImage, side: usize) -> Vec<f32> {
    let block = 32 / side;
    let mut out = Vec::with_capacity(side * side);
    let area = (block * block * 3) as f32;
    for by in 0..side {
        for bx in 0..side {
            let mut acc = 0.0f32;
            for c in 0..3 {
                for y in 0..block {
                    for x in 0..block {
                        let py = by * block + y;
                        let px = bx * block + x;
                        acc += img.rgb[c * 1024 + py * 32 + px] as f32;
                    }
                }
            }
            out.push(acc / area / 127.5 - 1.0);
        }
    }
    out
}

/// A k-means codebook over patch vectors (the VQ tokenizer).
#[derive(Clone, Debug)]
pub struct KMeans {
    pub k: usize,
    pub dim: usize,
    pub centers: Vec<f32>,
}

impl KMeans {
    /// Lloyd's algorithm on `n` rows of `dim` floats. Initialisation is a
    /// deterministic selection of `k` distinct rows, so the same data and seed
    /// always give the same codebook.
    pub fn fit(
        data: &[f32],
        n: usize,
        dim: usize,
        k: usize,
        iters: usize,
        seed: u64,
    ) -> Result<Self, AssetError> {
        if n < k || dim == 0 || k == 0 {
            return Err(AssetError::new(format!(
                "k-means needs n >= k, got n={n} k={k}"
            )));
        }
        if data.len() != n * dim {
            return Err(AssetError::new("k-means data length mismatch"));
        }
        let mut rng = Lcg::new(seed);
        let mut centers = vec![0.0f32; k * dim];
        let mut used = vec![false; n];
        for c in 0..k {
            let mut idx = (rng.next_u64() % n as u64) as usize;
            let mut guard = 0;
            while used[idx] && guard < 64 {
                idx = (idx + 1) % n;
                guard += 1;
            }
            used[idx] = true;
            centers[c * dim..(c + 1) * dim].copy_from_slice(&data[idx * dim..(idx + 1) * dim]);
        }
        let mut assign = vec![0u32; n];
        for _ in 0..iters {
            // Assignment is the expensive part and is embarrassingly parallel.
            assign.par_iter_mut().enumerate().for_each(|(i, a)| {
                let x = &data[i * dim..(i + 1) * dim];
                *a = nearest(&centers, k, dim, x);
            });
            let mut sums = vec![0.0f64; k * dim];
            let mut counts = vec![0u64; k];
            for i in 0..n {
                let c = assign[i] as usize;
                counts[c] += 1;
                let x = &data[i * dim..(i + 1) * dim];
                let s = &mut sums[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    s[d] += x[d] as f64;
                }
            }
            for c in 0..k {
                if counts[c] == 0 {
                    // Keep an empty cluster where it is: a deterministic
                    // fallback is better than a random restart.
                    continue;
                }
                let inv = 1.0 / counts[c] as f64;
                for d in 0..dim {
                    centers[c * dim + d] = (sums[c * dim + d] * inv) as f32;
                }
            }
        }
        Ok(Self { k, dim, centers })
    }

    pub fn assign(&self, x: &[f32]) -> u32 {
        nearest(&self.centers, self.k, self.dim, x)
    }

    /// Mean squared distance of every row to its nearest centre.
    pub fn distortion(&self, data: &[f32], n: usize) -> f64 {
        let dim = self.dim;
        let sum: f64 = (0..n)
            .into_par_iter()
            .map(|i| {
                let x = &data[i * dim..(i + 1) * dim];
                let c = self.assign(x) as usize;
                let mut acc = 0.0f64;
                for d in 0..dim {
                    let e = x[d] - self.centers[c * dim + d];
                    acc += (e * e) as f64;
                }
                acc
            })
            .sum();
        sum / n.max(1) as f64
    }
}

fn nearest(centers: &[f32], k: usize, dim: usize, x: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let z = &centers[c * dim..(c + 1) * dim];
        let mut acc = 0.0f32;
        for d in 0..dim {
            let e = x[d] - z[d];
            acc += e * e;
        }
        if acc < best_d {
            best_d = acc;
            best = c;
        }
    }
    best as u32
}

/// Top-`out` principal directions of the centre matrix, by orthogonal
/// power iteration on its covariance. Returns a `[out, dim]` orthonormal basis
/// (`basis[j*dim + d]`).
pub fn top_pca(centers: &[f32], k: usize, dim: usize, out: usize, seed: u64) -> Vec<f32> {
    let out = out.min(dim);
    // Covariance `[dim, dim]` of the (mean-centred) centres.
    let mut mean = vec![0.0f64; dim];
    for c in 0..k {
        for d in 0..dim {
            mean[d] += centers[c * dim + d] as f64;
        }
    }
    for m in mean.iter_mut() {
        *m /= k.max(1) as f64;
    }
    let mut cov = vec![0.0f64; dim * dim];
    for c in 0..k {
        for i in 0..dim {
            let xi = centers[c * dim + i] as f64 - mean[i];
            for j in i..dim {
                let xj = centers[c * dim + j] as f64 - mean[j];
                cov[i * dim + j] += xi * xj;
            }
        }
    }
    for i in 0..dim {
        for j in 0..i {
            cov[i * dim + j] = cov[j * dim + i];
        }
    }

    let mut rng = Lcg::new(seed);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(out);
    for _ in 0..out {
        let mut v: Vec<f64> = (0..dim).map(|_| rng.next_signed() as f64).collect();
        deflate(&mut v, &basis);
        for _ in 0..80 {
            let mut next = matvec(&cov, dim, &v);
            deflate(&mut next, &basis);
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-12 {
                break;
            }
            for x in next.iter_mut() {
                *x /= norm;
            }
            v = next;
        }
        deflate(&mut v, &basis);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-12 {
            // Degenerate (rank-deficient centres): extend with a coordinate axis.
            v = vec![0.0; dim];
            v[basis.len() % dim] = 1.0;
            deflate(&mut v, &basis);
            let n2 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in v.iter_mut() {
                *x /= n2;
            }
        } else {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        basis.push(v);
    }
    basis.concat().into_iter().map(|x| x as f32).collect()
}

fn matvec(m: &[f64], dim: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; dim];
    for i in 0..dim {
        let mut acc = 0.0f64;
        for j in 0..dim {
            acc += m[i * dim + j] * v[j];
        }
        out[i] = acc;
    }
    out
}

fn deflate(v: &mut [f64], basis: &[Vec<f64>]) {
    for prev in basis {
        let dot: f64 = prev.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        for (x, p) in v.iter_mut().zip(prev.iter()) {
            *x -= dot * p;
        }
    }
}

/// Project `rows` (`n × dim`) onto the `[out, dim]` basis.
pub fn project_rows(rows: &[f32], n: usize, dim: usize, basis: &[f32], out: usize) -> Vec<f32> {
    let out = out.min(basis.len() / dim.max(1));
    let mut res = vec![0.0f32; n * out];
    for i in 0..n {
        for j in 0..out {
            let b = &basis[j * dim..(j + 1) * dim];
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += rows[i * dim + d] * b[d];
            }
            res[i * out + j] = acc;
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_two_blobs() {
        let mut data = Vec::new();
        for i in 0..200 {
            let (a, b) = if i < 100 { (0.0, 10.0) } else { (10.0, 0.0) };
            let t = i as f32 * 0.01;
            data.extend_from_slice(&[a + t, b]);
        }
        let km = KMeans::fit(&data, 200, 2, 2, 20, 7).unwrap();
        // Within-blob spread is the spread of `t in [0, 1)`; the between-blob
        // separation is 10, so any distortion well below 1 is a clean split.
        assert!(km.distortion(&data, 200) < 0.2, "distortion {}", km.distortion(&data, 200));
        assert_ne!(km.assign(&[0.0, 10.0]), km.assign(&[10.0, 0.0]));
    }

    #[test]
    fn pca_basis_is_orthonormal_and_ordered() {
        // Centres on a line along axis 0: the first direction must be ~e0.
        let (k, dim) = (16usize, 6usize);
        let mut centers = Vec::new();
        for c in 0..k {
            let mut row = vec![0.0f32; dim];
            row[0] = c as f32;
            row[1] = (c as f32) * 0.001;
            centers.extend_from_slice(&row);
        }
        let basis = top_pca(&centers, k, dim, 3, 11);
        assert_eq!(basis.len(), 18);
        assert!((basis[0].abs() - 1.0).abs() < 1e-3, "first dir {:?}", &basis[..dim]);
        for j in 0..3 {
            for i in 0..j {
                let dot: f32 = (0..dim)
                    .map(|d| basis[j * dim + d] * basis[i * dim + d])
                    .sum();
                assert!(dot.abs() < 1e-4, "not orthogonal: {dot}");
            }
        }
    }

    #[test]
    fn patch_and_input_shapes_match_the_spec() {
        let img = CifarImage {
            label: 3,
            rgb: (0..IMAGE_BYTES).map(|i| (i % 251) as u8).collect(),
        };
        assert_eq!(image_patches(&img, 4).len(), 16 * 8 * 8 * 3);
        assert_eq!(image_gray_input(&img, 8).len(), 64);
        let p = image_patches(&img, 4);
        assert!(p.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }
}
