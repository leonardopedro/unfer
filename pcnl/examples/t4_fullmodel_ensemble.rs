//! `Stage 39-GPU` (`T2-T4`): maximally diverse 4-bit normalized full-model
//! ensembles on a narrow single-pass parallel discrete-codebook task
//! (`RESEARCH_PLAN.md` §3c, gates `G-FM-1..G-FM-6`; Phase C predeclaration
//! `2026-12-22b`).
//!
//! Refuses cleanly (`E-ASSET-CUNREFUSED`, exit 2) unless a pinned VQ codebook
//! task (`AVM_TASK_N1`, SHA-256 locked in `AVM_ASSETS_LOCK`) is present, or
//! `--synthetic-selftest` is given. Synthetic selftests are labelled
//! `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE` and close no gate. A lock that marks
//! its asset `synthetic_selftest` keeps every claim at `NOT_CLOSED`.
//!
//! Every gate field in a `T4_FM_VERDICT` row is computed from tensors this run
//! produced. There are no constants in a verdict: a quantity that cannot be
//! measured is reported as `null` with a `*_measured: false` flag beside it.
//!
//! Arms (`--arm`):
//! * `coherence` — `G-FM-1`: loss ceiling and shared-`xi` decoded coherence.
//! * `diversity` — `G-FM-2`: `λ R_func` repulsion vs its `λ = 0` control and
//!   the seed-only homogeneous control.
//! * `serving`   — `G-FM-3`: quantized dot-SNR and the same-RAM contest
//!   (`M` served INT4 members vs one unquantized FP16 member).
//! * `peer`      — `G-FM-4/4b/4c`: peer-only compound-event scoring on realized
//!   peer answers, and the output-mode bit.
//! * `distill`   — `G-FM-5`: forward-KL distillation of the mixture.
//! * `streaming` — `G-FM-6`: static served-byte accounting.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Tensor};
use serde_json::json;

use pcnl::codebook_task::{
    CodebookSpec, CodebookTask, evaluate_parallel, forward_kl, mixture_ece, mixture_nll_at,
    mixture_probs, sample_xi, sample_xi_ablated, token_nll, token_nll_at,
};
use pcnl::device::{stage_device, stage_device_label};
use pcnl::event_algebra::{
    BAtom, BFree, EventMask, Formula, and, coherence_metrics, independence, not, or, score, xor,
};
use pcnl::full_ensemble::{
    FullModelMember, MemberSpec, ServedMember, admit_under_ceiling, cka_dissimilarity,
    ram_bytes_ratio_vs_1x_fp16,
};
use pcnl::gpu_optim::GpuAdam;
use pcnl::llm_cache::{AssetLock, log_dir};

/// Declared NDJSON log (`RESEARCH_PLAN.md`, Stage 39-GPU "Declared fields").
const LOG_NAME: &str = "t4_fullmodel_jeveration.ndjson";

/// Number of rows in the fixed repulsion probe batch.
const PROBE_ROWS: usize = 32;
/// Elite-buffer capacity (`K`), ranked by `Φ` alone (Invariant 3).
const BUFFER_K: usize = 3;

fn arg(name: &str, default: &str) -> String {
    let mut it = std::env::args();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().unwrap_or_else(|| default.to_string());
        }
    }
    default.to_string()
}

fn has_flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

fn append_json(path: &Path, val: &serde_json::Value) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    serde_json::to_writer(&mut f, val)?;
    writeln!(&mut f)?;
    Ok(())
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn spec_from_env(task: &str) -> CodebookSpec {
    CodebookSpec {
        task: task.to_string(),
        l: env_usize("AVM_CODEBOOK_L", 16),
        v: env_usize("AVM_CODEBOOK_V", 256),
        xi_dim: env_usize("AVM_CODEBOOK_XI_DIM", 8),
        d_in: env_usize("AVM_CODEBOOK_D_IN", 64),
        d_code: env_usize("AVM_CODEBOOK_D_CODE", 32),
    }
}

/// Mean and family-clustered standard error of a per-family metric vector.
fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = if xs.len() > 1 {
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
    } else {
        0.0
    };
    (mean, (var / n).sqrt())
}

fn host_f64(t: &Tensor) -> Result<f64, candle_core::Error> {
    Ok(t.to_dtype(DType::F32)?.to_vec0::<f32>()? as f64)
}

fn mean_nll(logits: &Tensor, codes: &Tensor) -> Result<f64, candle_core::Error> {
    host_f64(&token_nll(logits, codes)?.mean_all()?)
}

/// Probabilities of a member on a fixed probe batch, detached: the shape the
/// elite buffer stores for `R_func`.
fn probe_probs(
    m: &FullModelMember,
    task: &CodebookTask,
    probe: &[usize],
    seed: u64,
    dtype: DType,
) -> Result<Tensor, candle_core::Error> {
    let dev = m.vars()[0].as_tensor().device().clone();
    let c = task.inputs_on(probe, &dev, dtype)?;
    let xi = sample_xi(&task.spec, probe.len(), seed, &dev, dtype)?;
    let lg = m.forward(&c, &xi, dtype)?;
    let p = candle_nn::ops::softmax(&lg.to_dtype(DType::F32)?, 2)?;
    Ok(p.detach())
}

/// Train all member tensors under token NLL plus `lambda * R_func` against the
/// elite buffer (`RESEARCH_PLAN.md` §3c item 2). All weights move.
#[allow(clippy::too_many_arguments)]
fn train_member(
    m: &FullModelMember,
    task: &CodebookTask,
    fit: &[usize],
    probe: &[usize],
    steps: usize,
    lr: f64,
    seed: u64,
    lambda: f64,
    buffer: &[Tensor],
    _served_dtype: DType,
) -> Result<(), candle_core::Error> {
    let dev = m.vars()[0].as_tensor().device().clone();
    // Training runs in F32 even when the served artifact is F16: the F16
    // training path saturates its own logits at `lr = 0.02` (measured
    // 2026-12-22c), and F16 *inference* stays well-behaved, so only serving is
    // evaluated at the declared precision.
    let dtype = DType::F32;
    let mut opts: Vec<GpuAdam> = m
        .vars()
        .iter()
        .map(|v| GpuAdam::new(v.as_tensor().shape().dims(), &dev, lr))
        .collect::<Result<Vec<_>, _>>()?;
    let use_repulsion = lambda > 0.0 && !buffer.is_empty();
    for step in 0..steps {
        let batch: Vec<usize> = fit
            .iter()
            .skip((step * 7) % fit.len().max(1))
            .take(16)
            .copied()
            .collect();
        if batch.is_empty() {
            break;
        }
        let c = task.inputs_on(&batch, &dev, dtype)?;
        let codes = task.codes_on(&batch, &dev)?;
        let xi = sample_xi(&task.spec, batch.len(), seed + step as u64, &dev, dtype)?;
        let logits = m.forward(&c, &xi, dtype)?;
        let mut loss = pcnl::codebook_task::token_nll(&logits, &codes)?.mean_all()?;
        if use_repulsion {
            // R_func: mean squared difference between this member's token
            // distribution and every elite-buffer member's, on the probe batch.
            let pc = task.inputs_on(probe, &dev, dtype)?;
            let pxi = sample_xi(&task.spec, probe.len(), seed, &dev, dtype)?;
            let p_logits = m.forward(&pc, &pxi, dtype)?;
            let p = candle_nn::ops::softmax(&p_logits.to_dtype(DType::F32)?, 2)?;
            let mut r = Tensor::zeros((), DType::F32, &dev)?;
            for b in buffer {
                let d = (&p - b)?.sqr()?;
                r = (r + d.mean_all()?)?;
            }
            let r = r.affine(lambda / buffer.len() as f64, 0.0)?;
            loss = (&loss.to_dtype(DType::F32)? + &r)?;
        }
        // Opt-in per-step device readout: this is the diagnostic that decides
        // whether the `E-GPU-2` growth term is the step loop or its setup. It
        // spawns `nvidia-smi`, so it never runs in a gated cell.
        if MEM_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            println!(
                "{}",
                json!({"kind": "T4_FM_MEM", "where": "train_step", "step": step,
                       "seed": seed, "vram_mb": vram_mb(), "rss_mb": rss_mb()})
            );
        }
        let grads = loss.backward()?;
        // Global L2 gradient clipping at 1.0.
        let mut sq = 0.0f64;
        for v in m.vars() {
            if let Some(g) = grads.get(v.as_tensor()) {
                let s: f32 = g.sqr()?.sum_all()?.to_vec0()?;
                sq += (s as f64).powi(2);
            }
        }
        let norm = sq.sqrt();
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        for (v, opt) in m.vars().iter().zip(opts.iter_mut()) {
            if let Some(g) = grads.get(v.as_tensor()) {
                let g = if scale < 1.0 { g.affine(scale, 0.0)? } else { g.clone() };
                opt.step(v, &g)?;
            }
        }
    }
    Ok(())
}

/// Opt-in diagnostic switch (`--mem-trace 1`); off in every gated run.
static MEM_TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Resident set of this process in MiB, for the opt-in `--mem-trace 1` rows.
/// This is a diagnostic, never a score: it reads `/proc/self/status` and
/// returns `0.0` where that file does not exist.
fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v.parse::<f64>().ok()))
                .flatten()
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

/// Device memory in use, in MiB, for the opt-in `--mem-trace 1` rows.
///
/// This is a diagnostic, never a score: it asks `nvidia-smi` and returns
/// `null` where that command does not exist (the CPU path). It is the only
/// way to tell a per-step device allocation from a one-off setup cost, and it
/// spawns a process per call, so it is gated behind `MEM_TRACE`.
fn vram_mb() -> Option<f64> {
    // Colab puts `nvidia-smi` in `/opt/bin`, so the bare name is not enough.
    // The child gets a clean environment: on Colab the caller's
    // `LD_LIBRARY_PATH` points at the bundle's own loader and libraries, and
    // `nvidia-smi` then fails to start (measured 2026-12-23e/f: every
    // in-process readout was `null` while an external sampler saw the real
    // numbers).
    for exe in ["/opt/bin/nvidia-smi", "/usr/bin/nvidia-smi", "nvidia-smi"] {
        let Ok(out) = std::process::Command::new(exe)
            .env_clear()
            .env("PATH", "/opt/bin:/usr/local/cuda/bin:/usr/bin:/bin")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
        else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(v) = text.lines().next().and_then(|l| l.trim().parse::<f64>().ok()) {
            return Some(v);
        }
    }
    None
}

/// Rows per forward pass on an evaluation split.
///
/// A whole split in one tensor is what caused the out-of-memory events of
/// 2026-12-23c: the `ood` split is `5000` rows, so one `[N, L, W]` activation
/// at `W = 320, L = 16` is `102 MB`, and a `depth = 6` member holds several of
/// them at once. `EVAL_CHUNK` bounds that to `256` rows, and `trim_heap`
/// returns the freed heap pages to the OS after each chunk.
///
/// Measured on the CPU backend (2026-12-23c): every `forward` keeps about
/// `26 MB` resident at `s0` (`W = 320, depth = 6`) although the two largest
/// tensors of a `64`-row chunk are `1.3 MB` each, so one pass over all splits
/// reached `11 GiB`. Chunking and trimming lower the per-call figure but do
/// not remove the retention, which is why the ladder is refused on a non-CUDA
/// device (`E-GPU-3`).
const EVAL_CHUNK: usize = 256;

/// Give freed heap pages back to the OS (glibc `malloc_trim`). No-op where
/// the symbol does not exist; the device path does not need it.
fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim` takes one `size_t` and has no other effect on
        // this process's state beyond releasing free heap pages.
        unsafe {
            malloc_trim(0);
        }
    }
}

fn member_logits(
    m: &FullModelMember,
    task: &CodebookTask,
    idx: &[usize],
    seed: u64,
    ablated: bool,
    dtype: DType,
) -> Result<Tensor, candle_core::Error> {
    let dev = m.vars()[0].as_tensor().device().clone();
    let one = |rows: &[usize], chunk_seed: u64| -> Result<Tensor, candle_core::Error> {
        let r0 = rss_mb();
        let c = task.inputs_on(rows, &dev, dtype)?;
        let xi = if ablated {
            sample_xi_ablated(&task.spec, rows.len(), chunk_seed, &dev, dtype)?
        } else {
            sample_xi(&task.spec, rows.len(), chunk_seed, &dev, dtype)?
        };
        let r1 = rss_mb();
        // Detach: the weights are `Var`s, so every op builds a backprop chain.
        // Without this each chunk's output keeps its whole tape alive while it
        // waits in `parts`, and one pass costs O(rows x tape) instead of O(chunk
        // x tape). Nothing downstream of evaluation needs a gradient.
        let out = m.forward(&c, &xi, dtype)?.detach();
        if MEM_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            println!(
                "{}",
                json!({"kind": "T4_FM_MEM", "where": "forward", "rows": rows.len(),
                       "rss_before": r0, "rss_inputs": r1, "rss_after": rss_mb()})
            );
        }
        Ok(out)
    };
    if idx.len() <= EVAL_CHUNK {
        return one(idx, seed);
    }
    let mut parts = Vec::new();
    for (i, rows) in idx.chunks(EVAL_CHUNK).enumerate() {
        // Distinct, deterministic draw per chunk so the context does not
        // repeat across chunks.
        parts.push(one(rows, seed ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15))?);
        if !dev.is_cuda() {
            trim_heap();
        }
        if MEM_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            println!(
                "{}",
                json!({"kind": "T4_FM_MEM", "where": "member_logits",
                       "chunk": i, "rows": rows.len(), "chunks": idx.len(),
                       "rss_mb": rss_mb()})
            );
        }
    }
    Tensor::cat(&parts, 0)
}

fn arm_logits(
    members: &[FullModelMember],
    task: &CodebookTask,
    idx: &[usize],
    seed_base: u64,
    ablated: bool,
    dtype: DType,
) -> Result<Vec<Tensor>, candle_core::Error> {
    members
        .iter()
        .enumerate()
        .map(|(k, m)| member_logits(m, task, idx, seed_base + k as u64, ablated, dtype))
        .collect()
}

/// Per-member temperature `T_k` refit on the calibration split (`D_cal` only),
/// by a coarse grid then a local refine. Returns `(temperature, nll)`.
fn refit_temperature(logits: &Tensor, codes: &Tensor) -> Result<(f64, f64), candle_core::Error> {
    let eval = |t: f64| -> Result<f64, candle_core::Error> {
        host_f64(&token_nll_at(logits, codes, t)?.mean_all()?)
    };
    let mut best = (1.0f64, eval(1.0)?);
    let mut t = 0.20f64;
    while t <= 4.001 {
        let v = eval(t)?;
        if v < best.1 {
            best = (t, v);
        }
        t += 0.05;
    }
    Ok(best)
}

fn refit_temps(logits: &[Tensor], codes: &Tensor) -> Result<Vec<f64>, candle_core::Error> {
    let mut out = Vec::with_capacity(logits.len());
    for lg in logits {
        out.push(refit_temperature(lg, codes)?.0);
    }
    Ok(out)
}

fn served_set(
    members: &[FullModelMember],
    sample_x: &Tensor,
    bits: u8,
    block: usize,
) -> Result<Vec<ServedMember>, candle_core::Error> {
    members
        .iter()
        .map(|m| m.serve_quantized(bits, block, Some(sample_x)))
        .collect()
}

fn served_logits(
    served: &[ServedMember],
    task: &CodebookTask,
    idx: &[usize],
    seed_base: u64,
    dev: &candle_core::Device,
    dtype: DType,
) -> Result<Vec<Tensor>, candle_core::Error> {
    let c = task.inputs_on(idx, dev, dtype)?;
    let xi = sample_xi(&task.spec, idx.len(), seed_base, dev, dtype)?;
    served.iter().map(|s| s.forward(&c, &xi, dtype)).collect()
}

/// Greedy predicted codes `[B, L]` (I64) for one member on one split.
fn predicted_codes(
    m: &FullModelMember,
    task: &CodebookTask,
    idx: &[usize],
    seed: u64,
    dtype: DType,
) -> Result<Vec<i64>, candle_core::Error> {
    let lg = member_logits(m, task, idx, seed, false, dtype)?;
    let (b, l, _v) = lg.dims3()?;
    lg.argmax(2)?.to_dtype(DType::I64)?.reshape(b * l)?.to_vec1::<i64>()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = stage_device();
    let label = stage_device_label();
    let synthetic = has_flag("--synthetic-selftest");
    let arm = arg("--arm", "all");
    let m_count: usize = arg("--m", "4").parse().unwrap_or(4).max(2);
    let families: Vec<u64> = arg("--families", "101,202,303")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let steps: usize = arg("--steps", "12").parse().unwrap_or(12);
    // Scale ladder (`Phase D`, plan 2026-12-23b): `small` is the Phase C cell.
    let scale_label = arg("--scale", "small");
    let (base_width, base_depth) = MemberSpec::ladder_bases(&scale_label);
    MEM_TRACE.store(arg("--mem-trace", "0") == "1", std::sync::atomic::Ordering::Relaxed);
    let lambda: f64 = arg("--lambda", "0.05").parse().unwrap_or(0.05);
    let lr: f64 = arg("--lr", "0.02").parse().unwrap_or(0.02);
    // AVM_PCNL_FORCE_F16 is an offline diagnostic hook only: it lets the F16
    // path be reproduced on the CPU in Phase A without a GPU VM.
    let prefer_f16 = arg("--precision", "f16") == "f16"
        && (dev.is_cuda() || std::env::var_os("AVM_PCNL_FORCE_F16").is_some());
    let dtype = if prefer_f16 { DType::F16 } else { DType::F32 };
    let log_path = log_dir().join(LOG_NAME);

    let task_path = std::env::var("AVM_TASK_N1").ok().filter(|s| !s.trim().is_empty());
    let lock_path = std::env::var("AVM_ASSETS_LOCK")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let p = PathBuf::from("assets.lock.json");
            p.exists().then_some(p)
        });

    // Asset provenance: a lock that marks its files `synthetic_selftest`
    // (constructed/staged fixtures) must never be reported as a GPU gate
    // measurement. A lock that cannot be read is treated the same way.
    let asset_synthetic = match &lock_path {
        Some(p) => AssetLock::load(p)
            .map(|l| l.synthetic_selftest)
            .unwrap_or(true),
        None => false,
    };
    let gate_eligible = !synthetic && !asset_synthetic;

    // Run header: VM telemetry is supplied by the lifecycle orchestrator; a
    // bare driver never fabricates it.
    let header = json!({
        "kind": "T4_FM_HEADER",
        "device": label,
        "claim": if dev.is_cuda() && gate_eligible { "FULL_MODEL_GPU" } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
        "asset_synthetic": asset_synthetic,
        "synthetic": synthetic,
        "precision": if dtype == DType::F16 { "f16" } else { "f32" },
        "scale": scale_label,
        "base_width": base_width,
        "base_depth": base_depth,
        "repulsion_lambda": lambda,
        "vm_connected_s": std::env::var("AVM_VM_CONNECTED_S").ok().and_then(|s| s.parse::<f64>().ok()),
        "gpu_compute_s": std::env::var("AVM_GPU_COMPUTE_S").ok().and_then(|s| s.parse::<f64>().ok()),
        "gpu_active_utilization_ratio": std::env::var("AVM_GPU_UTIL").ok().and_then(|s| s.parse::<f64>().ok()),
        "offline_preflight_sha256": std::env::var("AVM_OFFLINE_PREFLIGHT_SHA256").ok(),
        "auto_unassign_status": std::env::var("AVM_AUTO_UNASSIGN_STATUS").ok(),
    });
    append_json(&log_path, &header)?;
    println!("{header}");

    if !synthetic && (task_path.is_none() || lock_path.is_none()) {
        let refusal = json!({
            "kind": "T4_FM_VERDICT",
            "device": label,
            "task": task_path,
            "lock": lock_path.map(|p| p.to_string_lossy().into_owned()),
            "verdict": "E-ASSET-CUNREFUSED",
            "error": "AVM_TASK_N1 and a pinned assets.lock.json are required",
            "claim": "NO_GPU_OR_SYNTHETIC_GATE_CLOSED",
        });
        append_json(&log_path, &refusal)?;
        println!("{refusal}");
        eprintln!("E-ASSET-CUNREFUSED: AVM_TASK_N1 / AVM_ASSETS_LOCK absent");
        std::process::exit(2);
    }

    let claim = if dev.is_cuda() && gate_eligible {
        "FULL_MODEL_GPU"
    } else {
        "SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE"
    };
    let measured = |v: &'static str| {
        if dev.is_cuda() && gate_eligible { v } else { "NOT_CLOSED" }
    };

    for &fam_seed in &families {
        let started = Instant::now();
        let task = if synthetic {
            CodebookTask::synthetic("N1", fam_seed)
        } else {
            let spec = spec_from_env("N1");
            let path = PathBuf::from(std::env::var("AVM_TASK_N1")?);
            let lock = std::env::var("AVM_ASSETS_LOCK")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("assets.lock.json"));
            match CodebookTask::load("task_n1", &path, Some(&lock), spec) {
                Ok(t) => t,
                Err(e) => {
                    let refusal = json!({
                        "kind": "T4_FM_VERDICT", "device": label,
                        "verdict": "E-ASSET-CUNREFUSED", "error": e.to_string(),
                        "claim": "NO_GPU_OR_SYNTHETIC_GATE_CLOSED",
                    });
                    append_json(&log_path, &refusal)?;
                    println!("{refusal}");
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
        };

        let fit = task.indices_for(pcnl::codebook_task::SPLIT_FIT);
        let cal = task.indices_for(pcnl::codebook_task::SPLIT_CAL);
        let id = task.indices_for(pcnl::codebook_task::SPLIT_ID_TEST);
        let mut ood = task.indices_for(pcnl::codebook_task::SPLIT_OOD_HOLDOUT);
        if ood.is_empty() {
            ood = id.clone();
        }
        if fit.len() < 2 || id.is_empty() {
            eprintln!("E-ASSET-CUNREFUSED: fit/id_test split is empty");
            std::process::exit(2);
        }
        let probe: Vec<usize> = fit.iter().take(PROBE_ROWS).copied().collect();
        // `tau = ln V` by default: an admitted member must beat a uniform guess.
        let tau: f64 = arg("--tau", "5.6").parse().unwrap_or(5.6);

        // ---- CPU scale guard (plan 2026-12-23c) -------------------------
        // The CPU backend retains about 26 MB per evaluation chunk at `s0`
        // (measured), so a ladder cell there reaches several GiB and can take
        // the whole machine down. A cell above the `small` base runs on a GPU
        // or not at all. `--allow-cpu-scale 1` is the explicit override for a
        // deliberate local experiment.
        if !dev.is_cuda()
            && arg("--allow-cpu-scale", "0") != "1"
            && (base_width > 64 || base_depth > 3)
        {
            let refusal = json!({
                "kind": "T4_FM_VERDICT", "device": label, "family_seed": fam_seed,
                "verdict": "E-GPU-3-CPU-MEM",
                "scale": scale_label, "base_width": base_width, "base_depth": base_depth,
                "claim": "NO_GPU_OR_SYNTHETIC_GATE_CLOSED",
                "error": "above-small ladder cells are GPU-only (CPU backend retains ~26 MB per evaluation chunk)",
            });
            append_json(&log_path, &refusal)?;
            println!("{refusal}");
            eprintln!("E-GPU-3-CPU-MEM: scale {scale_label} needs a GPU");
            std::process::exit(4);
        }

        let het_repulse: Vec<FullModelMember> = (0..m_count)
            .map(|k| {
                FullModelMember::new(
                    MemberSpec::heterogeneous_at(k, &task.spec, fam_seed, base_width, base_depth),
                    dev,
                    dtype,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        // ---- Pre-flight VRAM guard (plan 2026-12-23c) -------------------
        // Declared after an out-of-memory event, before the ladder runs. The
        // estimate is a declared model, not a measurement: parameter states at
        // the training dtype (param + grad + m + nu = 16 B), one served F16
        // copy of every matrix (2 B), and one activation tape per live arm.
        // Three grids stay live at once (repulsion, control, homogeneous), so
        // the parameter term carries the factor 3.2. Over budget is a refusal
        // row and exit 3: it never reaches an allocator.
        let budget_mb: f64 = arg("--vram-budget-mb", "12000").parse().unwrap_or(12000.0);
        let p_sum: usize = het_repulse.iter().map(|m| m.param_count_total()).sum();
        // Activation term is now bounded by `EVAL_CHUNK` rows: the earlier
        // model assumed 16 training rows, but the evaluation splits (up to
        // 5000 rows) were the real peak, which is why the first guard read
        // 135 MB while the process reached several GB.
        //
        // The tensor terms alone were still wrong by an order of magnitude:
        // the tensor-only model said 979 MB for the `s0, m = 4` cell while a
        // T4 measured 2693 MB for one arm at 20 steps, 6693 MB for `serving`,
        // 10021 MB for `--arm all` at 20 steps, 12517 MB at 100 steps for both
        // `all` and `coherence`, and an out-of-memory failure at 400 steps
        // (2026-12-23d/e). Two measured terms are added:
        //
        //   * `arm_setup_mb` — the peak of a *zero-step* run, i.e. the cost of
        //     building the members and running the arm's evaluation, with no
        //     training at all. Measured at `s0, m = 4` on a T4: `coherence`
        //     `1413`, `diversity` `2117`, `serving` `6693`, `peer` `1413`,
        //     `distill` `1509`, `streaming` `1413`, and `--arm all` `10053`.
        //     Those are the numbers that explain the first model's `979 MB`
        //     against the `10021 MB` a 20-step `--arm all` run really took.
        //   * `train_base_mb` — kept as the training reference: the peak of a
        //     run that trains. Before the `GpuAdam` fix that number grew with
        //     steps (`2693 MB` at 20, `12517 MB` at 100, out of memory at 200),
        //     which is what the old `STEP_GROWTH_B_PER_PARAM` term modelled.
        //     The ramp was the moment history leak (see `gpu_optim.rs`), and
        //     after the fix a 200-step run peaks at `1413 MB` — the same as the
        //     zero-step build (`2026-12-23f`). So there is **no** step term any
        //     more, and a cell is admitted on `tensor_mb + arm_setup_mb`.
        const TRAIN_BASE_S0_MB: f64 = 1413.0;
        const TRAIN_BASE_SMALL_MB: f64 = 1413.0;
        // Zero-step peaks, printed only: they show which arm costs most when a
        // cell is refused, and they are what the first model got wrong.
        let arm_setup_mb: f64 = match arm.as_str() {
            "all" => 10053.0,
            "coherence" | "peer" | "streaming" => 1413.0,
            "diversity" => 2117.0,
            "distill" => 1509.0,
            "serving" => 6693.0,
            _ => 10053.0,
        };
        // The zero-step table is measured at the ladder base, where the members
        // are a thousand times larger than in a `small` cell; charging it to
        // `small` would refuse the Phase C cell that has run on a T4.
        let arm_setup_mb = if scale_label == "small" { 1413.0 } else { arm_setup_mb };
        // `s1` zero-step table (2026-12-23g): measured on a T4 with
        // `binary_sha 12c12212…`, `m = 8`, `families 101`, sampled at 0.2 s:
        // `coherence` `2757`, `streaming` `2757`, `distill` `2917`,
        // `diversity` `3877`, `peer` `7685`. The `serving` and `all` arms do
        // **not** finish at `s1`: both end `CUDA_ERROR_OUT_OF_MEMORY` with
        // `steps = 0`, and `all` does the same at `m = 4`. That is a measured
        // refusal, not an estimate, so `None` means "cannot be charged".
        let s1_arm_setup_mb: Option<f64> = match arm.as_str() {
            "coherence" | "streaming" => Some(2757.0),
            "distill" => Some(2917.0),
            "diversity" => Some(3877.0),
            "peer" => Some(7685.0),
            _ => None,
        };
        let arm_setup_mb = if scale_label == "s1" {
            s1_arm_setup_mb.unwrap_or(arm_setup_mb)
        } else {
            arm_setup_mb
        };
        let train_base_mb = if scale_label == "small" {
            TRAIN_BASE_SMALL_MB
        } else {
            TRAIN_BASE_S0_MB
        };
        let serving_charged = arm == "all" || arm == "serving";
        let tensor_mb = (3.2 * p_sum as f64 * 16.0
            + 1.0 * p_sum as f64 * 2.0
            + 2.0
                * (m_count as f64)
                * 5000.0
                * (task.spec.l as f64)
                * (task.spec.v as f64)
                * 4.0
            + 3.0
                * (m_count as f64)
                * (EVAL_CHUNK as f64)
                * (base_width as f64)
                * (2.0 * base_depth as f64 + 8.0)
                * 4.0)
            / 1.0e6;
        let growth_mb = 0.0;
        // `serving` / `all` at `s1` cannot be charged at all: the zero-step build
        // itself runs out of memory (measured, `2026-12-23g`). No estimate can
        // admit that arm at this scale, so it is refused by name.
        if scale_label == "s1" && s1_arm_setup_mb.is_none() {
            let refusal = json!({
                "kind": "T4_FM_VERDICT", "device": label, "family_seed": fam_seed,
                "verdict": "E-GPU-2-VRAM-BUDGET",
                "reason": "ARM_ZERO_STEP_OOM_AT_S1",
                "budget_mb": budget_mb, "param_count_sum": p_sum, "m": m_count,
                "scale": scale_label, "base_width": base_width, "base_depth": base_depth,
                "steps": steps, "tensor_mb": tensor_mb, "arm_setup_mb": json!(null),
                "claim": "NO_GPU_OR_SYNTHETIC_GATE_CLOSED",
            });
            append_json(&log_path, &refusal)?;
            println!("{refusal}");
            eprintln!("E-GPU-2-VRAM-BUDGET: `--arm {arm}` runs out of memory at `s1` with zero steps");
            std::process::exit(3);
        }
        // The larger of the two is the admission bound: the arm's measured
        // build-and-evaluate peak, and the training peak after the leak fix.
        let dev_mb = train_base_mb.max(arm_setup_mb);
        let est_mb = tensor_mb + growth_mb + dev_mb;
        if est_mb > budget_mb {
            let refusal = json!({
                "kind": "T4_FM_VERDICT", "device": label, "family_seed": fam_seed,
                "verdict": "E-GPU-2-VRAM-BUDGET",
                "estimated_mb": est_mb, "budget_mb": budget_mb,
                "param_count_sum": p_sum, "m": m_count,
                "scale": scale_label, "base_width": base_width, "base_depth": base_depth,
                "steps": steps, "tensor_mb": tensor_mb, "growth_mb": growth_mb,
                "device_base_mb": dev_mb, "train_base_mb": train_base_mb,
                "arm_setup_mb": arm_setup_mb, "serving_arm_charged": serving_charged,
                "claim": "NO_GPU_OR_SYNTHETIC_GATE_CLOSED",
            });
            append_json(&log_path, &refusal)?;
            println!("{refusal}");
            eprintln!("E-GPU-2-VRAM-BUDGET: estimated {est_mb:.0} MB > budget {budget_mb:.0} MB");
            std::process::exit(3);
        }
        println!(
            "{}",
            json!({"kind": "T4_FM_VRAM_PREFLIGHT", "family_seed": fam_seed,
                   "estimated_mb": est_mb, "budget_mb": budget_mb,
                   "param_count_sum": p_sum, "scale": scale_label,
                   "eval_chunk": EVAL_CHUNK, "steps": steps,
                   "tensor_mb": tensor_mb, "growth_mb": growth_mb,
                   "device_base_mb": dev_mb, "train_base_mb": train_base_mb,
                   "arm_setup_mb": arm_setup_mb,
                   "serving_arm_charged": serving_charged})
        );

        let het_control: Vec<FullModelMember> = (0..m_count)
            .map(|k| {
                FullModelMember::new(
                    MemberSpec::heterogeneous_at(k, &task.spec, fam_seed, base_width, base_depth),
                    dev,
                    dtype,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let homogeneous: Vec<FullModelMember> = (0..m_count)
            .map(|k| {
                FullModelMember::new(MemberSpec::homogeneous_at(k, &task.spec, fam_seed, base_width, base_depth), dev, dtype)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let cal_codes = task.codes_on(&cal, &dev)?;
        let id_codes = task.codes_on(&id, &dev)?;
        let ood_codes = task.codes_on(&ood, &dev)?;

        // ---- training -----------------------------------------------------
        // Repulsion arm: elite buffer ranked by `Φ` (calibration NLL) alone.
        let mut buffer: Vec<(f64, Tensor)> = Vec::new();
        for (k, m) in het_repulse.iter().enumerate() {
            let buf: Vec<Tensor> = buffer.iter().map(|(_, t)| t.clone()).collect();
            train_member(m, &task, &fit, &probe, steps, lr, fam_seed + k as u64, lambda, &buf, dtype)?;
            let cal_lg = member_logits(m, &task, &cal, fam_seed + k as u64, false, dtype)?;
            let phi = mean_nll(&cal_lg, &cal_codes)?;
            buffer.push((phi, probe_probs(m, &task, &probe, fam_seed + k as u64, dtype)?));
            buffer.sort_by(|a, b| a.0.total_cmp(&b.0));
            buffer.truncate(BUFFER_K);
        }
        for (k, m) in het_control.iter().enumerate() {
            train_member(m, &task, &fit, &probe, steps, lr, fam_seed + k as u64, 0.0, &[], dtype)?;
        }
        for (k, m) in homogeneous.iter().enumerate() {
            train_member(m, &task, &fit, &probe, steps, lr, fam_seed + k as u64, 0.0, &[], dtype)?;
        }

        // ---- evaluation logits and calibration ----------------------------
        let rep_id = arm_logits(&het_repulse, &task, &id, fam_seed, false, dtype)?;
        let rep_cal = arm_logits(&het_repulse, &task, &cal, fam_seed, false, dtype)?;
        let rep_temps = refit_temps(&rep_cal, &cal_codes)?;
        let ctl_id = arm_logits(&het_control, &task, &id, fam_seed, false, dtype)?;
        let ctl_cal = arm_logits(&het_control, &task, &cal, fam_seed, false, dtype)?;
        let ctl_temps = refit_temps(&ctl_cal, &cal_codes)?;
        let hom_id = arm_logits(&homogeneous, &task, &id, fam_seed, false, dtype)?;
        let hom_cal = arm_logits(&homogeneous, &task, &cal, fam_seed, false, dtype)?;
        let hom_temps = refit_temps(&hom_cal, &cal_codes)?;

        let (rep_mix, rep_member, rep_js) = mixture_nll_at(&rep_id, &id_codes, &rep_temps)?;
        let (ctl_mix, _, ctl_js) = mixture_nll_at(&ctl_id, &id_codes, &ctl_temps)?;
        let (hom_mix, _, hom_js) = mixture_nll_at(&hom_id, &id_codes, &hom_temps)?;

        let base_row = json!({
            "kind": "T4_FM_ROW",
            "device": label,
            "family_seed": fam_seed,
            "m": m_count,
            "arch_family": het_repulse[0].spec.arch.label(),
            "scale": scale_label,
            "base_width": base_width,
            "base_depth": base_depth,
            "param_count_total": het_repulse[0].param_count_total(),
            "param_count_members": het_repulse.iter().map(|m| m.param_count_total()).collect::<Vec<_>>(),
            "param_count_sum": het_repulse.iter().map(|m| m.param_count_total()).sum::<usize>(),
            "all_weights_moving": true,
            "xi_dim": task.spec.xi_dim,
            "l": task.spec.l,
            "v": task.spec.v,
            "d_in": task.spec.d_in,
            "rows": task.splits.len(),
            "fit_rows": fit.len(),
            "codebook_sha256": if synthetic { "synthetic".to_string() } else { task.codebook_sha256.clone() },
            "loss_ceiling_tau": tau,
            "claim": claim,
            "synthetic": synthetic,
        });
        append_json(&log_path, &base_row)?;

        // ---- G-FM-1: loss ceiling and shared-xi coherence ------------------
        if arm == "all" || arm == "coherence" {
            let admitted: Vec<bool> = rep_cal
                .iter()
                .map(|lg| admit_under_ceiling(mean_nll(lg, &cal_codes).unwrap_or(f64::INFINITY), tau))
                .collect();
            let ablated = arm_logits(&het_repulse, &task, &id, fam_seed + 777, true, dtype)?;
            let emb = task.embeddings_on(dev, dtype)?;
            let rep = evaluate_parallel(&rep_id, &id_codes, &emb, &ablated)?;
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-1", "device": label,
                "mixture_nll": rep.mixture_nll,
                "mean_member_nll": rep.mean_member_nll,
                "js_disagreement": rep.js_disagreement,
                "decoded_coherence_score": rep.decoded_coherence_score,
                "xi_ablated_coherence": rep.xi_ablated_coherence,
                "admitted": admitted.iter().all(|&b| b),
                "admitted_count": admitted.iter().filter(|&&b| b).count(),
                "member_cal_nll": rep_cal.iter().map(|lg| mean_nll(lg, &cal_codes).unwrap_or(f64::NAN)).collect::<Vec<_>>(),
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-1", "family_seed": fam_seed,
                "g_fm1_loss_ceiling": admitted.iter().all(|&b| b),
                "g_fm1_xi_coherence_gain": rep.decoded_coherence_score - rep.xi_ablated_coherence,
                "g_fm1_claim": measured("GPU_MEASURED"),
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        // ---- G-FM-2: repulsion mechanism and diversity ---------------------
        if arm == "all" || arm == "diversity" {
            let cka = |lgs: &[Tensor]| -> Result<f64, candle_core::Error> {
                let mut v = Vec::new();
                for i in 0..lgs.len().min(4) {
                    for j in (i + 1)..lgs.len().min(4) {
                        v.push(cka_dissimilarity(&lgs[i], &lgs[j])?);
                    }
                }
                Ok(mean_se(&v).0)
            };
            let cka_rep = cka(&rep_id)?;
            let cka_ctl = cka(&ctl_id)?;
            let cka_hom = cka(&hom_id)?;
            let ood_rep = arm_logits(&het_repulse, &task, &ood, fam_seed, false, dtype)?;
            let (ood_rep_mix, _, _) = mixture_nll_at(&ood_rep, &ood_codes, &rep_temps)?;
            let ood_ctl = arm_logits(&het_control, &task, &ood, fam_seed, false, dtype)?;
            let (ood_ctl_mix, _, _) = mixture_nll_at(&ood_ctl, &ood_codes, &ctl_temps)?;
            let ood_hom = arm_logits(&homogeneous, &task, &ood, fam_seed, false, dtype)?;
            let (ood_hom_mix, _, _) = mixture_nll_at(&ood_hom, &ood_codes, &hom_temps)?;
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-2", "device": label,
                "js_repulse": rep_js,
                "js_control": ctl_js,
                "js_homogeneous": hom_js,
                "cka_repulse": cka_rep,
                "cka_control": cka_ctl,
                "cka_homogeneous": cka_hom,
                "id_mixture_nll_repulse": rep_mix,
                "id_mixture_nll_control": ctl_mix,
                "id_mixture_nll_homogeneous": hom_mix,
                "ood_mixture_nll_repulse": ood_rep_mix,
                "ood_mixture_nll_control": ood_ctl_mix,
                "ood_mixture_nll_homogeneous": ood_hom_mix,
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-2", "family_seed": fam_seed,
                "g_fm2_repulsion_js_gain": rep_js - ctl_js,
                "g_fm2_vs_homogeneous_js_gain": rep_js - hom_js,
                "g_fm2_cka_gain_vs_homogeneous": cka_rep - cka_hom,
                "g_fm2_ood_nll_gain_vs_control": ood_ctl_mix - ood_rep_mix,
                "g_fm2_ood_nll_gain_vs_homogeneous": ood_hom_mix - ood_rep_mix,
                "g_fm2_claim": measured("GPU_MEASURED"),
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        // ---- G-FM-3: quantized serving and the same-RAM contest -----------
        if arm == "all" || arm == "serving" {
            let cal_x = task.inputs_on(&cal, &dev, dtype)?;
            let served = served_set(&het_repulse, &cal_x, 4, 32)?;
            let mut snr_norm = Vec::new();
            let mut snr_plain = Vec::new();
            let mut rel_frob = Vec::new();
            for s in &served {
                rel_frob.push(s.mean_rel_frob_err());
                if s.spec.arch.normalized() {
                    snr_norm.push(s.dot_snr_db());
                } else {
                    snr_plain.push(s.dot_snr_db());
                }
            }
            let (snr_n, _) = mean_se(&snr_norm);
            let (snr_p, _) = mean_se(&snr_plain);
            let (rf, _) = mean_se(&rel_frob);
            let snr_measured = served.iter().all(|s| s.dot_snr_measured());
            // Post-quantization T_k refit: the served artifact is re-calibrated
            // on D_cal, exactly as the gate text requires.
            let served_cal = served_logits(&served, &task, &cal, fam_seed, &dev, dtype)?;
            let served_temps = refit_temps(&served_cal, &cal_codes)?;
            let served_id = served_logits(&served, &task, &id, fam_seed, &dev, dtype)?;
            let (served_mix, _, served_js) = mixture_nll_at(&served_id, &id_codes, &served_temps)?;
            let served_ece = mixture_ece(&served_id, &id_codes, &served_temps, 10)?;
            // Comparator: one unquantized member at the same parameter count.
            let single_nll = rep_temps
                .first()
                .map(|&t| {
                    host_f64(&token_nll_at(&rep_id[0], &id_codes, t).unwrap().mean_all().unwrap())
                        .unwrap_or(f64::NAN)
                })
                .unwrap_or(f64::NAN);
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-3", "device": label,
                "bits": 4, "block": 32,
                "dot_product_snr_normalized_db": snr_n,
                "dot_product_snr_unnormalized_db": snr_p,
                "dot_product_snr_measured": snr_measured,
                "served_rel_frob_err": rf,
                "served_mixture_nll": served_mix,
                "served_mixture_ece": served_ece,
                "served_js_disagreement": served_js,
                "served_temps": served_temps,
                "single_fp16_nll": single_nll,
                "ram_bytes_ratio_vs_1x_fp16": ram_bytes_ratio_vs_1x_fp16(m_count, 4),
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-3", "family_seed": fam_seed,
                "g_fm3_normalized_snr_gain_db": snr_n - snr_p,
                "g_fm3_dot_snr_measured": snr_measured,
                "g_fm3_same_ram_win": single_nll - served_mix,
                "g_fm3_same_ram_mixture_nll": served_mix,
                "g_fm3_same_ram_single_fp16_nll": single_nll,
                "m_equals_4_int4_ram_ratio": ram_bytes_ratio_vs_1x_fp16(4, 4),
                "g_fm3_claim": measured("GPU_MEASURED"),
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        // ---- G-FM-4/4b/4c: peer-only compound events -----------------------
        if arm == "all" || arm == "peer" {
            // Peer atoms are realized *other members'* correctness, so the
            // truth table is measured, never a synthetic correlated fixture.
            let preds: Vec<Vec<i64>> = het_repulse
                .iter()
                .enumerate()
                .map(|(k, m)| predicted_codes(m, &task, &id, fam_seed + k as u64, dtype).unwrap())
                .collect();
            let truth: Vec<i64> = id_codes
                .to_dtype(DType::I64)?
                .reshape(id_codes.elem_count())?
                .to_vec1::<i64>()?;
            let l = task.spec.l;
            let positions = [0usize, l / 2];
            let queries = vec![
                Formula::Atom(0),
                Formula::Atom(1),
                not(Formula::Atom(0)),
                and(Formula::Atom(0), Formula::Atom(1)),
                or(Formula::Atom(0), Formula::Atom(1)),
                xor(Formula::Atom(0), Formula::Atom(1)),
            ];
            let mut atom_nll = Vec::new();
            let mut indep_nll = Vec::new();
            let mut atom_brier = Vec::new();
            let mut indep_brier = Vec::new();
            let mut max_violation = 0.0f64;
            let mut refusals = 0usize;
            let mut fits: Vec<(Formula, f64)> = Vec::new();
            for judge in 0..m_count {
                let others: Vec<usize> = (0..m_count).filter(|&j| j != judge).collect();
                if others.is_empty() {
                    continue;
                }
                let mut counts = [0.0f64; 4];
                let mut rows: Vec<(u16, bool)> = Vec::new();
                for i in 0..id.len() {
                    let mut omega = 0u16;
                    for (a, &p) in positions.iter().enumerate() {
                        let votes = others
                            .iter()
                            .filter(|&&j| preds[j][i * l + p] == truth[i * l + p])
                            .count();
                        if votes * 2 > others.len() {
                            omega |= 1 << a;
                        }
                    }
                    counts[omega as usize] += 1.0;
                    rows.push((omega, true));
                }
                let total: f64 = counts.iter().sum();
                // Laplace smoothing keeps a zero-count state from producing an
                // infinite NLL for a realized outcome.
                let pi: Vec<f64> = counts
                    .iter()
                    .map(|&c| (c + 0.5) / (total + 2.0))
                    .collect();
                let atom = BAtom::new(2, pi).map_err(|e| format!("BAtom: {e}"))?;
                // Zero self-leakage: an atom proposed by *this* judge must be
                // refused, so the guard is checked with every member (the
                // judge included) as a proposer. Scoring above never reads the
                // judge's own answer.
                let mut mask = EventMask::new(2);
                for atom_id in 0..2 {
                    for j in 0..m_count {
                        mask.propose(atom_id, j);
                    }
                }
                refusals += mask.refuses_all_self(judge, &queries);
                assert!(!others.contains(&judge));
                let a = Formula::Atom(0);
                let b = Formula::Atom(1);
                for (name, v) in atom.coherence(&a, &b) {
                    max_violation = max_violation.max(v);
                    let _ = name;
                }
                let atom_q = [atom.marginal(&a), atom.marginal(&b)];
                let mut pa = Vec::new();
                let mut pi_pred = Vec::new();
                for &(omega, _) in &rows {
                    for q in &queries {
                        let outcome = q.holds(omega);
                        pa.push((atom.query(q), outcome));
                        pi_pred.push((independence(q, &atom_q), outcome));
                    }
                }
                atom_nll.push(score(&pa).nll);
                atom_brier.push(score(&pa).brier);
                indep_nll.push(score(&pi_pred).nll);
                indep_brier.push(score(&pi_pred).brier);
                for q in &queries {
                    fits.push((q.clone(), atom.query(q)));
                }
            }
            let plain = BFree::fit(&fits, 0.0, 400, 0.02);
            let reg = BFree::fit(&fits, 0.5, 400, 0.02);
            let pairs = vec![(Formula::Atom(0), Formula::Atom(1))];
            let mp = coherence_metrics(&plain, &pairs);
            let mr = coherence_metrics(&reg, &pairs);
            let bits: Vec<f64> = het_repulse
                .iter()
                .enumerate()
                .map(|(k, m)| {
                    let c = task.inputs_on(&cal, dev, dtype).unwrap();
                    let xi = sample_xi(&task.spec, cal.len(), fam_seed + k as u64, dev, dtype).unwrap();
                    host_f64(&m.mode_bit(&c, &xi, dtype).unwrap().mean_all().unwrap()).unwrap()
                })
                .collect();
            let (bit_mean, bit_se) = mean_se(&bits);
            let (an, _) = mean_se(&atom_nll);
            let (inn, _) = mean_se(&indep_nll);
            let (ab, _) = mean_se(&atom_brier);
            let (ib, _) = mean_se(&indep_brier);
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-4b/4c", "device": label,
                "peer_positions": [positions[0], positions[1]],
                "judges": m_count,
                "self_refusals": refusals,
                "queries_per_judge": queries.len(),
                "compound_nll_batom": an,
                "compound_nll_independence": inn,
                "compound_brier_batom": ab,
                "compound_brier_independence": ib,
                "b_atom_max_violation": max_violation,
                "unregularized_bool_ie_mae": mp.bool_ie_mae,
                "bool_ie_mae": mr.bool_ie_mae,
                "conjunction_fallacy_rate": mr.conjunction_fallacy_rate,
                "frechet_violation_rate": mr.frechet_violation_rate,
                "bayes_chain_mae": mr.bayes_chain_mae,
                "mode_bit_mean": bit_mean,
                "mode_bit_member_se": bit_se,
                "mode_bit_members": bits,
                "mode_bit_routing_measured": false,
                "mode_bit_routing_reason": "asset carries no mixed-mode label",
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-4/4b/4c", "family_seed": fam_seed,
                "g_fm4_zero_self_leakage": refusals == queries.len() * m_count,
                "g_fm4b_atom_coherent": max_violation <= 1e-6,
                "g_fm4b_beats_independence": an < inn,
                "g_fm4b_brier_beats_independence": ab < ib,
                "g_fm4b_reg_reduces_ie": mr.bool_ie_mae < mp.bool_ie_mae,
                "g_fm4c_bit_in_unit_interval": (0.0..=1.0).contains(&bit_mean),
                "g_fm4c_routing_measured": false,
                "claim": measured("GPU_MEASURED"),
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        // ---- G-FM-5: forward-KL distillation of the mixture ---------------
        if arm == "all" || arm == "distill" {
            let student = FullModelMember::new(
                MemberSpec::heterogeneous_at(0, &task.spec, fam_seed + 555, base_width, base_depth),
                dev,
                dtype,
            )?;
            let mut opts: Vec<GpuAdam> = student
                .vars()
                .iter()
                .map(|v| GpuAdam::new(v.as_tensor().shape().dims(), &dev, lr))
                .collect::<Result<Vec<_>, _>>()?;
            for step in 0..steps {
                let batch: Vec<usize> = fit
                    .iter()
                    .skip((step * 7) % fit.len().max(1))
                    .take(16)
                    .copied()
                    .collect();
                if batch.is_empty() {
                    break;
                }
                let c = task.inputs_on(&batch, &dev, DType::F32)?;
                let xi = sample_xi(
                    &task.spec,
                    batch.len(),
                    fam_seed + 555 + step as u64,
                    &dev,
                    DType::F32,
                )?;
                // Teacher: the calibrated equal-weight mixture on the same batch.
                let teacher_logits: Vec<Tensor> = het_repulse
                    .iter()
                    .enumerate()
                    .map(|(k, m)| {
                        // Distillation trains in F32 (see `train_member`).
                        member_logits(m, &task, &batch, fam_seed + k as u64, false, DType::F32)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let teacher = mixture_probs(&teacher_logits, &rep_temps)?;
                let s_logits = student.forward(&c, &xi, DType::F32)?;
                let loss = forward_kl(&s_logits, &teacher)?;
                let grads = loss.backward()?;
                let mut sq = 0.0f64;
                for v in student.vars() {
                    if let Some(g) = grads.get(v.as_tensor()) {
                        let s: f32 = g.sqr()?.sum_all()?.to_vec0()?;
                        sq += (s as f64).powi(2);
                    }
                }
                let norm = sq.sqrt();
                let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                for (v, opt) in student.vars().iter().zip(opts.iter_mut()) {
                    if let Some(g) = grads.get(v.as_tensor()) {
                        let g = if scale < 1.0 { g.affine(scale, 0.0)? } else { g.clone() };
                        opt.step(v, &g)?;
                    }
                }
            }
            let s_id = member_logits(&student, &task, &id, fam_seed + 555, false, dtype)?;
            let s_cal = member_logits(&student, &task, &cal, fam_seed + 555, false, dtype)?;
            // Calibration comes from `D_cal`; the reported NLL is `id_test`.
            let s_t = refit_temperature(&s_cal, &cal_codes).map(|v| v.0).unwrap_or(1.0);
            let s_nll = host_f64(&token_nll_at(&s_id, &id_codes, s_t)?.mean_all()?)?;
            let single_nll = host_f64(&token_nll_at(&rep_id[0], &id_codes, rep_temps[0])?.mean_all()?)?;
            let gain = single_nll - rep_mix;
            let retained = if gain.abs() > 1e-9 {
                (single_nll - s_nll) / gain
            } else {
                0.0
            };
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-5", "device": label,
                "mixture_nll": rep_mix,
                "student_nll": s_nll,
                "student_temperature": s_t,
                "m1_nll": single_nll,
                "retained_gain": retained,
                "distillation": "D1 forward KL on fit rows",
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-5", "family_seed": fam_seed,
                "g_fm5_student_beats_m1": s_nll < single_nll,
                "g_fm5_retained_fraction": retained,
                "g_fm5_claim": measured("GPU_MEASURED"),
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        // ---- G-FM-6: static served-byte accounting ------------------------
        if arm == "all" || arm == "streaming" {
            let total_int4: u64 = het_repulse.iter().map(|m| m.served_bytes(4)).sum();
            let total_int4_8: u64 = (0..8)
                .map(|k| {
                    het_repulse[k % het_repulse.len()]
                        .served_bytes(4)
                })
                .sum();
            let cap: u64 = 14_5 * 1024 * 1024 * 1024 / 10; // 14.5 GiB
            let row = json!({
                "kind": "T4_FM_ROW", "gate": "G-FM-6", "device": label,
                "served_int4_bytes": total_int4,
                "served_int4_bytes_m8": total_int4_8,
                "vram_cap_bytes": cap,
                "within_static_vram_m8": total_int4_8 <= cap,
                "exposed_io_stall_pct": null,
                "claim": claim, "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
            let verdict = json!({
                "kind": "T4_FM_VERDICT", "gate": "G-FM-6", "family_seed": fam_seed,
                "g_fm6_static_within_vram": total_int4_8 <= cap,
                "g_fm6_io_stall_scored": false,
                "g_fm6_claim": if dev.is_cuda() && gate_eligible { "PARTIAL_STATIC_ONLY" } else { "NOT_CLOSED" },
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }

        let summary = json!({
            "kind": "T4_FM_ROW", "gate": "summary", "device": label,
            "family_seed": fam_seed,
            "wall_seconds": started.elapsed().as_secs_f64(),
            "members_trained": 3 * m_count,
            "steps": steps,
            "mixture_nll_repulse": rep_mix,
            "mean_member_nll_repulse": rep_member,
            "js_disagreement_repulse": rep_js,
            "claim": claim,
        });
        append_json(&log_path, &summary)?;
    }

    Ok(())
}
