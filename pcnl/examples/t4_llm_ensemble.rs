//! Stages 32–34 (`T2-T4`): asset-gated LLM configuration ensemble driver (Mode B).
//! Refuses cleanly (`E-ASSET-CUNREFUSED`, exit 2) when `AVM_LLM_BASE` or `AVM_TASK_A`
//! is missing or fails SHA-256 verification.

use std::io::Write;
use std::time::Instant;

use serde_json::json;

use pcnl::device::{stage_device, stage_device_label};
use pcnl::gpu_distill::{
    ConfigAxisSpec, active_compute_dtype, compute_ensemble_metrics, train_mode_b_ensemble,
};
use pcnl::llm_cache::{
    SPLIT_CAL, SPLIT_FIT, SPLIT_ID_TEST, SPLIT_OOD_HOLDOUT, load_verified_task, log_dir,
};

fn arg(name: &str, default: &str) -> String {
    let mut it = std::env::args();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().unwrap_or_else(|| default.to_string());
        }
    }
    default.to_string()
}

fn log_filename(arm: &str) -> &'static str {
    match arm {
        "diversity" => "t4_llm_diversity.ndjson",
        "serving" => "t4_llm_serving.ndjson",
        _ => "t4_llm_config_scale.ndjson",
    }
}

fn append_json(path: &std::path::Path, val: &serde_json::Value) -> std::io::Result<()> {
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = stage_device();
    let label = stage_device_label();
    let arm = arg("--arm", "config");
    let log_path = log_dir().join(log_filename(&arm));

    let (_base_id, cache) = match load_verified_task("AVM_TASK_A", "task_a") {
        Ok(ok) => ok,
        Err(err) => {
            let refusal = json!({
                "kind": match arm.as_str() {
                    "diversity" => "T4_DIV_VERDICT",
                    "serving" => "T4_SERVE_VERDICT",
                    _ => "T4_CONFIG_VERDICT",
                },
                "device": label,
                "arm": arm,
                "base": std::env::var("AVM_LLM_BASE").ok(),
                "task": std::env::var("AVM_TASK_A").ok(),
                "verdict": "E-ASSET-CUNREFUSED",
                "error": err.to_string(),
            });
            append_json(&log_path, &refusal)?;
            println!("{refusal}");
            eprintln!("{err}");
            std::process::exit(2);
        }
    };

    let ms: Vec<usize> = arg("--m", "1,4,8,16")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let families: Vec<u64> = arg("--families", "101,202,303")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let steps: usize = arg("--steps", "30").parse().unwrap_or(30);
    let rank: usize = arg("--rank", "8").parse().unwrap_or(8);
    let prefer_f16 = arg("--precision", "f16") == "f16";
    let compute_dtype = active_compute_dtype(dev, prefer_f16);

    let fit_idx = cache.split_indices(SPLIT_FIT);
    let cal_idx = cache.split_indices(SPLIT_CAL);
    let id_idx = cache.split_indices(SPLIT_ID_TEST);
    let ood_raw = cache.split_indices(SPLIT_OOD_HOLDOUT);
    let ood_idx = if ood_raw.is_empty() { &id_idx } else { &ood_raw };

    let (x_fit, bl_fit, y_fit) = cache.gather_tensors(&fit_idx, dev, compute_dtype)?;
    let (x_cal, bl_cal, y_cal) = cache.gather_tensors(&cal_idx, dev, compute_dtype)?;
    let (x_id, bl_id, y_id) = cache.gather_tensors(&id_idx, dev, compute_dtype)?;
    let (x_ood, bl_ood, y_ood) = cache.gather_tensors(ood_idx, dev, compute_dtype)?;
    let synthetic = cache.is_synthetic();
    let claim = cache.claim_label();

    match arm.as_str() {
        "diversity" => {
            let m = *ms.iter().max().unwrap_or(&8).max(&4);
            let lambdas = [0.0f64, 0.01, 0.03, 0.1];
            let mut fit_acc_max = 0.0f64;
            let mut best_rep_nll = f64::INFINITY;
            let mut ctrl_nlls = Vec::new();
            let mut rep_nlls = Vec::new();
            for &fam in &families {
                for &lam in &lambdas {
                    let t0 = Instant::now();
                    let spec = ConfigAxisSpec {
                        rank,
                        normalized: false,
                        data_shard_parts: 3,
                        prompt_bias_scale: 0.05,
                        alpha: 0.5,
                        seed: fam ^ ((lam * 1000.0) as u64 + 17),
                        steps,
                        lr: 5e-3,
                        lambda: lam,
                        bandwidth_eta: 0.5,
                    };
                    let mut ens = train_mode_b_ensemble(
                        &x_fit, &bl_fit, &y_fit, m, &spec, dev, prefer_f16,
                    )?;
                    ens.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
                    let fit_m = compute_ensemble_metrics(
                        &ens.predict_member_probs(&x_fit, &bl_fit, compute_dtype)?,
                        &y_fit,
                    );
                    let id_m = compute_ensemble_metrics(
                        &ens.predict_member_probs(&x_id, &bl_id, compute_dtype)?,
                        &y_id,
                    );
                    fit_acc_max = fit_acc_max.max(fit_m.accuracy);
                    if lam == 0.0 {
                        ctrl_nlls.push(id_m.nll);
                    } else {
                        rep_nlls.push(id_m.nll);
                        best_rep_nll = best_rep_nll.min(id_m.nll);
                    }
                    let row = json!({
                        "kind": "T4_DIV_ROW",
                        "device": label,
                        "base_id": cache.base_id,
                        "scale": cache.scale,
                        "family": fam,
                        "m": m,
                        "lambda": lam,
                        "fit_acc": fit_m.accuracy,
                        "id_nll": id_m.nll,
                        "mean_member_nll": id_m.mean_member_nll,
                        "js_disagreement": id_m.js_disagreement,
                        "pairwise_tv": id_m.pairwise_tv,
                        "effective_rank": id_m.effective_rank,
                        "ece": id_m.ece,
                        "wall_seconds": t0.elapsed().as_secs_f64(),
                        "synthetic": synthetic,
                    });
                    append_json(&log_path, &row)?;
                }
            }
            let mean_ctrl = ctrl_nlls.iter().sum::<f64>() / ctrl_nlls.len().max(1) as f64;
            let mean_rep = rep_nlls.iter().sum::<f64>() / rep_nlls.len().max(1) as f64;
            let g33a = fit_acc_max < 0.95;
            let verdict = json!({
                "kind": "T4_DIV_VERDICT",
                "device": label,
                "base_id": cache.base_id,
                "scale": cache.scale,
                "g33a_non_interp": g33a,
                "mean_ctrl_nll": mean_ctrl,
                "mean_rep_nll": mean_rep,
                "best_rep_nll": best_rep_nll,
                "synthetic": synthetic,
                "claim": if dev.is_cuda() && !synthetic { claim } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }
        "serving" => {
            let m = *ms.iter().max().unwrap_or(&8).max(&4);
            let grid: [(&str, Option<u8>, usize, bool, bool); 6] = [
                ("fp16", None, 0, false, false),
                ("int8_block32", Some(8), 32, true, false),
                ("int4_block32", Some(4), 32, true, false),
                ("int4_pertensor", Some(4), 0, true, false),
                ("int2_block32", Some(2), 32, true, false),
                ("swap", None, 0, false, true),
            ];
            let mut nll_by_mode: std::collections::HashMap<(&str, bool), Vec<f64>> =
                std::collections::HashMap::new();
            for &fam in &families {
                for &norm in &[false, true] {
                    let spec = ConfigAxisSpec {
                        rank,
                        normalized: norm,
                        data_shard_parts: 3,
                        prompt_bias_scale: 0.05,
                        alpha: 0.5,
                        seed: fam,
                        steps,
                        lr: 5e-3,
                        lambda: 0.0,
                        bandwidth_eta: 0.5,
                    };
                    let mut ens = train_mode_b_ensemble(
                        &x_fit, &bl_fit, &y_fit, m, &spec, dev, prefer_f16,
                    )?;
                    ens.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
                    for &(gname, bits, blk, restore, swap) in &grid {
                        let ev = ens.evaluate_served_quantization(
                            &x_cal,
                            &bl_cal,
                            &y_cal,
                            &x_id,
                            &bl_id,
                            &y_id,
                            bits,
                            blk,
                            restore,
                            swap,
                            compute_dtype,
                        )?;
                        nll_by_mode
                            .entry((gname, norm))
                            .or_default()
                            .push(ev.refit_metrics.nll);
                        let row = json!({
                            "kind": "T4_SERVE_ROW",
                            "device": label,
                            "base_id": cache.base_id,
                            "scale": cache.scale,
                            "family": fam,
                            "m": m,
                            "normalized": norm,
                            "quantizer": gname,
                            "bits": bits,
                            "block": blk,
                            "rho": ev.rho,
                            "rel_frob_err": ev.rel_frob_err,
                            "dot_product_snr_db": ev.dot_snr_db,
                            "raw_nll": ev.raw_metrics.nll,
                            "raw_ece": ev.raw_metrics.ece,
                            "refit_nll": ev.refit_metrics.nll,
                            "refit_ece": ev.refit_metrics.ece,
                            "js_disagreement": ev.refit_metrics.js_disagreement,
                            "synthetic": synthetic,
                        });
                        append_json(&log_path, &row)?;
                    }
                }
            }
            let mean_for = |g: &str| -> f64 {
                let mut v = Vec::new();
                for &norm in &[false, true] {
                    if let Some(xs) = nll_by_mode.get(&(g, norm)) {
                        v.extend_from_slice(xs);
                    }
                }
                v.iter().sum::<f64>() / v.len().max(1) as f64
            };
            let fp16_m = mean_for("fp16");
            let int8_m = mean_for("int8_block32");
            let int4_m = mean_for("int4_block32");
            let int2_m = mean_for("int2_block32");
            let swap_m = mean_for("swap");
            let verdict = json!({
                "kind": "T4_SERVE_VERDICT",
                "device": label,
                "base_id": cache.base_id,
                "scale": cache.scale,
                "fp16_nll": fp16_m,
                "int8_nll": int8_m,
                "int4_nll": int4_m,
                "int2_nll": int2_m,
                "swap_nll": swap_m,
                "g34a_ladder_ok": int8_m <= int4_m + 1e-3 && int4_m <= int2_m + 1e-3 && swap_m > fp16_m,
                "g34b_delta_nll": (int4_m - fp16_m).abs(),
                "synthetic": synthetic,
                "claim": if dev.is_cuda() && !synthetic { claim } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }
        _ => {
            // Stage 32: config scaling
            let regimes: [(&str, usize, bool, usize, f64); 4] = [
                ("seed-only", rank, false, 1, 0.0),
                ("structural", rank * 2, true, 1, 0.0),
                ("data-shard", rank, false, 3, 0.0),
                ("multi-axis", rank * 2, true, 3, 0.08),
            ];
            let mut max_m_seed_nll = Vec::new();
            let mut max_m_multi_nll = Vec::new();
            let max_m = *ms.iter().max().unwrap_or(&16);
            for &fam in &families {
                for &(rname, rr, norm, parts, pscale) in &regimes {
                    for &m in &ms {
                        if rname != "seed-only" && m == 1 {
                            continue;
                        }
                        let t0 = Instant::now();
                        let spec = ConfigAxisSpec {
                            rank: rr,
                            normalized: norm,
                            data_shard_parts: parts,
                            prompt_bias_scale: pscale,
                            alpha: 0.5,
                            seed: fam ^ (m as u64 * 97),
                            steps,
                            lr: 5e-3,
                            lambda: 0.0,
                            bandwidth_eta: 0.5,
                        };
                        let mut ens = train_mode_b_ensemble(
                            &x_fit, &bl_fit, &y_fit, m, &spec, dev, prefer_f16,
                        )?;
                        ens.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
                        let id_m = compute_ensemble_metrics(
                            &ens.predict_member_probs(&x_id, &bl_id, compute_dtype)?,
                            &y_id,
                        );
                        let ood_m = compute_ensemble_metrics(
                            &ens.predict_member_probs(&x_ood, &bl_ood, compute_dtype)?,
                            &y_ood,
                        );
                        if m == max_m && rname == "seed-only" {
                            max_m_seed_nll.push(id_m.nll);
                        }
                        if m == max_m && rname == "multi-axis" {
                            max_m_multi_nll.push(id_m.nll);
                        }
                        let row = json!({
                            "kind": "T4_CONFIG_ROW",
                            "device": label,
                            "base_id": cache.base_id,
                            "scale": cache.scale,
                            "regime": rname,
                            "family": fam,
                            "m": m,
                            "compute_dtype": format!("{compute_dtype:?}"),
                            "id_nll": id_m.nll,
                            "mean_member_nll": id_m.mean_member_nll,
                            "js_disagreement": id_m.js_disagreement,
                            "id_ece": id_m.ece,
                            "id_acc": id_m.accuracy,
                            "ood_nll": ood_m.nll,
                            "ood_js_disagreement": ood_m.js_disagreement,
                            "pairwise_tv": id_m.pairwise_tv,
                            "effective_rank": id_m.effective_rank,
                            "wall_seconds": t0.elapsed().as_secs_f64(),
                            "synthetic": synthetic,
                        });
                        append_json(&log_path, &row)?;
                    }
                }
            }
            let mean_seed = max_m_seed_nll.iter().sum::<f64>() / max_m_seed_nll.len().max(1) as f64;
            let mean_multi = max_m_multi_nll.iter().sum::<f64>() / max_m_multi_nll.len().max(1) as f64;
            let verdict = json!({
                "kind": "T4_CONFIG_VERDICT",
                "device": label,
                "base_id": cache.base_id,
                "scale": cache.scale,
                "max_m": max_m,
                "seed_only_nll": mean_seed,
                "multi_axis_nll": mean_multi,
                "synthetic": synthetic,
                "claim": if dev.is_cuda() && !synthetic { claim } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
            });
            append_json(&log_path, &verdict)?;
            println!("{verdict}");
        }
    }

    Ok(())
}
