//! Asset staging for `Stage 39-GPU`: build the narrow discrete VQ codebook task
//! (`AVM_TASK_N1`) in the declared wire format and pin its SHA-256 in
//! `assets.lock.json` (`AVM_ASSETS_LOCK`).
//!
//! Two modes:
//!
//! * `--cifar10 <dir>` (**Phase C**, `RESEARCH_PLAN.md` `2026-12-22b`): the real
//!   `CIFAR-10` release, the task §3c names. `L = 16` codes are the nearest
//!   entries of a `V = 256` codebook fitted by k-means on the real `8×8` patches
//!   of the train split, `d_in = 64` is the `8×8` grayscale average-pool, and
//!   `d_code = 32` is the top-32 PCA projection of the centroids. The lock is
//!   written with `synthetic_selftest = false` and a `source` string carrying
//!   the CIFAR-10 batch digest and the k-means seed.
//! * no flag: the deterministic **constructed** fixture, whose lock carries
//!   `synthetic_selftest = true` so the driver refuses to call it a gate.
//!
//! Usage:
//!   cargo run --release -p pcnl --example stage_task_n1 -- [outdir]
//!   cargo run --release -p pcnl --example stage_task_n1 -- --cifar10 DIR [outdir]
//! Writes `task_n1.safetensors` (`task_n1_cifar10.safetensors` in CIFAR mode)
//! and `assets.lock.json` (`assets.cifar10.lock.json`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use pcnl::codebook_task::{
    CodebookSpec, CodebookTask, SPLIT_CAL, SPLIT_D_NEW, SPLIT_FIT, SPLIT_ID_TEST, SPLIT_OOD_HOLDOUT,
    task_from_parts,
};
use pcnl::llm_cache::{AssetFileEntry, AssetLock, sha256_file};
use pcnl::vq_codebook::{Cifar10, KMeans, image_gray_input, image_patches, project_rows, top_pca};

const ROWS: usize = 2048;
const SEED: u64 = 39_001;

/// Real-asset split boundaries over the 45 000-row official train split.
const FIT_END: usize = 35_000;
const CAL_END: usize = 40_000;
const DNEW_END: usize = 42_500;
const ID_END: usize = 45_000;
/// Rows taken from the official test split for `ood_holdout`.
const OOD_ROWS: usize = 5_000;

const PATCH_GRID: usize = 4; // 4×4 patches of 8×8×3 pixels
const GRAY_SIDE: usize = 8; // 8×8 pooled conditioning input

fn real_spec() -> CodebookSpec {
    CodebookSpec {
        task: "N1".to_string(),
        l: PATCH_GRID * PATCH_GRID,
        v: 256,
        xi_dim: 8,
        d_in: GRAY_SIDE * GRAY_SIDE,
        d_code: 32,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cifar = args
        .iter()
        .position(|a| a == "--cifar10")
        .map(|i| args.get(i + 1).cloned().unwrap_or_default());
    // Optional: the published archive digest, so the provenance string names
    // the release the batch files came from.
    let archive_sha = args
        .iter()
        .position(|a| a == "--archive-sha256")
        .and_then(|i| args.get(i + 1).cloned());
    // The first positional argument that is not the value of a flag.
    let mut positional: Option<String> = None;
    let mut skip_next = false;
    for a in args.iter().skip(1) {
        if skip_next {
            skip_next = false;
            continue;
        }
        match a.as_str() {
            "--cifar10" | "--archive-sha256" => skip_next = true,
            s if !s.starts_with("--") => {
                positional = Some(s.to_string());
                break;
            }
            _ => {}
        }
    }
    let outdir = positional
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("pcnl/fixtures"));
    std::fs::create_dir_all(&outdir)?;

    if let Some(dir) = cifar {
        stage_cifar(Path::new(&dir), &outdir, archive_sha.as_deref())
    } else {
        stage_constructed(&outdir)
    }
}

fn stage_cifar(
    dir: &Path,
    outdir: &Path,
    archive_sha: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let spec = real_spec();
    spec.validate()?;
    let started = std::time::Instant::now();
    let data = Cifar10::read(dir)?;
    eprintln!(
        "cifar10: {} train / {} test images, batches sha256 {}",
        data.train.len(),
        data.test.len(),
        data.batches_sha256
    );

    let patch_dim = 32 / PATCH_GRID * (32 / PATCH_GRID) * 3;
    // k-means sample: every 3rd of the first 9 000 train images.
    let mut sample = Vec::new();
    let mut sample_rows = 0usize;
    for img in data.train.iter().take(9_000).step_by(3) {
        sample.extend_from_slice(&image_patches(img, PATCH_GRID));
        sample_rows += PATCH_GRID * PATCH_GRID;
    }
    let km = KMeans::fit(&sample, sample_rows, patch_dim, spec.v, 15, SEED)?;
    let distortion = km.distortion(&sample, sample_rows);
    eprintln!(
        "kmeans: k={} dim={} rows={} distortion={:.5} ({:.1}s)",
        spec.v,
        patch_dim,
        sample_rows,
        distortion,
        started.elapsed().as_secs_f64()
    );

    // Codebook embeddings: top-32 PCA projection of the centroids (§3c `d_code`).
    let basis = top_pca(&km.centers, spec.v, patch_dim, spec.d_code, SEED + 1);
    let embeddings = project_rows(&km.centers, spec.v, patch_dim, &basis, spec.d_code);

    let mut codes = Vec::new();
    let mut inputs = Vec::new();
    let mut splits = Vec::new();
    let mut domains = Vec::new();
    let mut push = |img: &pcnl::vq_codebook::CifarImage, split: u8| {
        let p = image_patches(img, PATCH_GRID);
        for t in 0..spec.l {
            codes.push(km.assign(&p[t * patch_dim..(t + 1) * patch_dim]));
        }
        inputs.extend_from_slice(&image_gray_input(img, GRAY_SIDE));
        splits.push(split);
        domains.push(img.label);
    };
    for (i, img) in data.train.iter().enumerate() {
        let split = if i < FIT_END {
            SPLIT_FIT
        } else if i < CAL_END {
            SPLIT_CAL
        } else if i < DNEW_END {
            SPLIT_D_NEW
        } else if i < ID_END {
            SPLIT_ID_TEST
        } else {
            continue;
        };
        push(img, split);
    }
    for img in data.test.iter().take(OOD_ROWS) {
        push(img, SPLIT_OOD_HOLDOUT);
    }
    let n = splits.len();

    let task = task_from_parts(
        spec.clone(),
        codes,
        embeddings,
        inputs,
        splits,
        domains,
    )?;
    let source = format!(
        "cifar-10 binary release (archive sha256 {}): {} train + {} test images; L={} codes from k-means V={} on {patch_dim}-dim 8x8x3 patches of the train split (seed {SEED}, distortion {distortion:.6}); d_in={} 8x8 grayscale; d_code={} top-PCA of centroids; batches sha256 {}",
        archive_sha.unwrap_or("unspecified"),
        data.train.len(),
        data.test.len(),
        spec.l,
        spec.v,
        spec.d_in,
        spec.d_code,
        data.batches_sha256
    );
    // No tensor metadata block: `safetensors` serializes its metadata map from
    // a `HashMap`, so identical data would hash differently between runs. The
    // provenance lives in the lock (`source`), which is what the pin names.
    let path = outdir.join("task_n1_cifar10.safetensors");
    let bytes = task.write_safetensors(&path, &[])?;
    let sha = sha256_file(&path)?;

    let lock = AssetLock {
        schema_version: 1,
        base_id: "pcnl-vq-task-n1-cifar10".to_string(),
        base_revision: "1".to_string(),
        scale: "narrow".to_string(),
        hidden_dim: spec.d_code,
        num_classes: spec.v,
        // Derived from the published dataset, not constructed: the driver may
        // now label a CUDA run FULL_MODEL_GPU.
        synthetic_selftest: false,
        files: HashMap::from([(
            "task_n1".to_string(),
            AssetFileEntry {
                path: path.to_string_lossy().into_owned(),
                sha256: sha.clone(),
                bytes: bytes as u64,
                rows: n,
                source: source.clone(),
            },
        )]),
    };
    let lock_path = outdir.join("assets.cifar10.lock.json");
    std::fs::write(&lock_path, serde_json::to_string_pretty(&lock)?)?;

    println!(
        "{}",
        serde_json::json!({
            "kind": "TASK_N1_STAGED",
            "mode": "cifar10",
            "task": path.to_string_lossy(),
            "lock": lock_path.to_string_lossy(),
            "bytes": bytes,
            "sha256": sha,
            "rows": n,
            "l": spec.l,
            "v": spec.v,
            "kmeans_distortion": distortion,
            "cifar10_batches_sha256": data.batches_sha256,
            "synthetic_selftest": false,
            "staging_seconds": started.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn stage_constructed(outdir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let spec = CodebookSpec {
        task: "N1".to_string(),
        l: 16,
        v: 256,
        xi_dim: 8,
        d_in: 64,
        d_code: 32,
    };
    spec.validate()?;

    let task = CodebookTask::construct(spec.clone(), SEED, ROWS);
    let metadata = vec![
        ("task_name".to_string(), spec.task.clone()),
        ("l".to_string(), spec.l.to_string()),
        ("v".to_string(), spec.v.to_string()),
        ("xi_dim".to_string(), spec.xi_dim.to_string()),
        ("d_in".to_string(), spec.d_in.to_string()),
        ("d_code".to_string(), spec.d_code.to_string()),
        ("rows".to_string(), ROWS.to_string()),
        ("seed".to_string(), SEED.to_string()),
        ("synthetic_selftest".to_string(), "true".to_string()),
        (
            "source".to_string(),
            "pcnl stage_task_n1: deterministic constructed VQ task (no external dataset)"
                .to_string(),
        ),
        ("created_utc".to_string(), "2026-12-22".to_string()),
    ];

    let path = outdir.join("task_n1.safetensors");
    let bytes = task.write_safetensors(&path, &metadata)?;
    let sha = sha256_file(&path)?;

    let lock = AssetLock {
        schema_version: 1,
        base_id: "pcnl-vq-task-n1".to_string(),
        base_revision: "1".to_string(),
        scale: "narrow".to_string(),
        hidden_dim: spec.d_code,
        num_classes: spec.v,
        // Constructed asset: the driver must keep every gate open.
        synthetic_selftest: true,
        files: HashMap::from([(
            "task_n1".to_string(),
            AssetFileEntry {
                path: path.to_string_lossy().into_owned(),
                sha256: sha.clone(),
                bytes: bytes as u64,
                rows: ROWS,
                source: "constructed (deterministic structured VQ task)".to_string(),
            },
        )]),
    };
    let lock_path = outdir.join("assets.lock.json");
    std::fs::write(&lock_path, serde_json::to_string_pretty(&lock)?)?;

    println!(
        "{}",
        serde_json::json!({
            "kind": "TASK_N1_STAGED",
            "mode": "constructed",
            "task": path.to_string_lossy(),
            "lock": lock_path.to_string_lossy(),
            "bytes": bytes,
            "sha256": sha,
            "rows": ROWS,
            "synthetic_selftest": true,
            "claim": "SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE",
        })
    );
    Ok(())
}
