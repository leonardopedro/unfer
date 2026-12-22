//! Phase-A asset staging for `Stage 39-GPU`: build the narrow discrete VQ
//! codebook task (`AVM_TASK_N1`) in the declared wire format and pin its
//! SHA-256 in `assets.lock.json` (`AVM_ASSETS_LOCK`).
//!
//! The task is **constructed**, not LLM-derived: the ground-truth codes are a
//! fixed structured function of the row input. The written lock therefore
//! carries `synthetic_selftest = true`, and `t4_fullmodel_ensemble` reports
//! `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE` for it. No `G-FM` gate is closed.
//!
//! Usage:
//!   cargo run -p pcnl --example stage_task_n1 -- [outdir]
//! Writes `task_n1.safetensors` and `assets.lock.json` into `outdir`
//! (default `pcnl/fixtures/`).

use std::collections::HashMap;
use std::path::PathBuf;

use pcnl::codebook_task::{CodebookSpec, CodebookTask};
use pcnl::llm_cache::{AssetFileEntry, AssetLock, sha256_file};

const ROWS: usize = 2048;
const SEED: u64 = 39_001;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let outdir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| {
        "pcnl/fixtures".to_string()
    }));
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
            "pcnl stage_task_n1: deterministic constructed VQ task (no external LLM dataset)"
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
