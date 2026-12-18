//! Stage 37 (`T2-T4`): End-to-end ensemble-to-single-student compression frontier (Mode B).
//! Compares `(i) M=1` single configuration, `(ii) M`-member FP16 ensemble, `(iii) M`-member
//! `INT4/block32` served ensemble, and `(iv)` single distilled $S_\text{prior}$ across `D1`/`D2`/`D3`.
//! Refuses cleanly (`E-ASSET-CUNREFUSED`, exit 2) without `AVM_LLM_BASE` and `AVM_TASK_A`.

use std::io::Write;

use serde_json::json;

use pcnl::device::{stage_device, stage_device_label};
use pcnl::gpu_distill::{
    ConfigAxisSpec, DistillEngine, active_compute_dtype, compute_ensemble_metrics,
    distill_single_student, train_mode_b_ensemble,
};
use pcnl::gpu_quant::gpu_block_roundtrip;
use pcnl::llm_cache::{
    ModeBCache, SPLIT_CAL, SPLIT_FIT, SPLIT_ID_TEST, SPLIT_OOD_HOLDOUT, SPLIT_TRANSFER,
    load_verified_task, log_dir,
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
    let log_path = log_dir().join("t4_llm_distill_frontier.ndjson");

    let (_base_id, cache_a) = match load_verified_task("AVM_TASK_A", "task_a") {
        Ok(ok) => ok,
        Err(err) => {
            let refusal = json!({
                "kind": "T4_DISTILL_VERDICT",
                "device": label,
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

    let transfer_cache: Option<ModeBCache> = std::env::var("AVM_TASK_B_DISTILL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .and_then(|_| load_verified_task("AVM_TASK_B_DISTILL", "task_b_distill").ok())
        .map(|(_, c)| c);

    let m: usize = arg("--m", "16").parse().unwrap_or(16).max(2);
    let steps: usize = arg("--steps", "35").parse().unwrap_or(35);
    let rank_s: usize = arg("--rank-s", "16").parse().unwrap_or(16);
    let prefer_f16 = arg("--precision", "f16") == "f16";
    let compute_dtype = active_compute_dtype(dev, prefer_f16);
    let synthetic = cache_a.is_synthetic();

    let fit_idx = cache_a.split_indices(SPLIT_FIT);
    let cal_idx = cache_a.split_indices(SPLIT_CAL);
    let id_idx = cache_a.split_indices(SPLIT_ID_TEST);
    let ood_raw = cache_a.split_indices(SPLIT_OOD_HOLDOUT);
    let ood_idx = if ood_raw.is_empty() {
        &id_idx
    } else {
        &ood_raw
    };

    let (x_fit, bl_fit, y_fit) = cache_a.gather_tensors(&fit_idx, dev, compute_dtype)?;
    let (x_cal, bl_cal, y_cal) = cache_a.gather_tensors(&cal_idx, dev, compute_dtype)?;
    let (x_id, bl_id, y_id) = cache_a.gather_tensors(&id_idx, dev, compute_dtype)?;
    let (x_ood, bl_ood, y_ood) = cache_a.gather_tensors(ood_idx, dev, compute_dtype)?;

    let (x_tr, bl_tr) = if let Some(ref tc) = transfer_cache {
        let tr_idx = tc.split_indices(SPLIT_TRANSFER);
        let use_idx = if tr_idx.is_empty() {
            (0..tc.n_rows).collect()
        } else {
            tr_idx
        };
        let (x, bl, _) = tc.gather_tensors(&use_idx, dev, compute_dtype)?;
        (x, bl)
    } else {
        (x_fit.clone(), bl_fit.clone())
    };

    // (i) M=1 single configuration baseline.
    let single_spec = ConfigAxisSpec {
        rank: 8,
        normalized: false,
        data_shard_parts: 1,
        prompt_bias_scale: 0.0,
        alpha: 0.5,
        seed: 101,
        steps,
        lr: 5e-3,
        lambda: 0.0,
        bandwidth_eta: 0.5,
    };
    let mut single =
        train_mode_b_ensemble(&x_fit, &bl_fit, &y_fit, 1, &single_spec, dev, prefer_f16)?;
    single.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
    let m1_id = compute_ensemble_metrics(
        &single.predict_member_probs(&x_id, &bl_id, compute_dtype)?,
        &y_id,
    );
    let m1_ood = compute_ensemble_metrics(
        &single.predict_member_probs(&x_ood, &bl_ood, compute_dtype)?,
        &y_ood,
    );
    append_json(
        &log_path,
        &json!({
            "kind": "T4_DISTILL_ROW",
            "artifact": "M=1_baseline",
            "device": label,
            "base_id": cache_a.base_id,
            "id_nll": m1_id.nll,
            "id_ece": m1_id.ece,
            "ood_nll": m1_ood.nll,
            "synthetic": synthetic,
        }),
    )?;

    // (ii) & (iii) Established M-member multi-axis ensemble (FP16 & INT4/block32).
    let ens_spec = ConfigAxisSpec {
        rank: 8,
        normalized: true,
        data_shard_parts: 3,
        prompt_bias_scale: 0.08,
        alpha: 0.5,
        seed: 202,
        steps,
        lr: 5e-3,
        lambda: 0.0,
        bandwidth_eta: 0.5,
    };
    let mut ens = train_mode_b_ensemble(&x_fit, &bl_fit, &y_fit, m, &ens_spec, dev, prefer_f16)?;
    ens.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
    let ens_id = compute_ensemble_metrics(
        &ens.predict_member_probs(&x_id, &bl_id, compute_dtype)?,
        &y_id,
    );
    let ens_int4_eval = ens.evaluate_served_quantization(
        &x_cal,
        &bl_cal,
        &y_cal,
        &x_id,
        &bl_id,
        &y_id,
        Some(4),
        32,
        true,
        false,
        compute_dtype,
    )?;
    append_json(
        &log_path,
        &json!({
            "kind": "T4_DISTILL_ROW",
            "artifact": format!("M={m}_ensemble_fp16"),
            "device": label,
            "id_nll": ens_id.nll,
            "mean_member_nll": ens_id.mean_member_nll,
            "js_disagreement": ens_id.js_disagreement,
            "id_ece": ens_id.ece,
            "int4_id_nll": ens_int4_eval.refit_metrics.nll,
            "int4_dot_snr_db": ens_int4_eval.dot_snr_db,
            "synthetic": synthetic,
        }),
    )?;

    // (iv) Single distilled student S_prior across D1 / D2 / D3 + INT4 served student check.
    let engines = [
        DistillEngine::D1CachedKl,
        DistillEngine::D2OnlineKl,
        DistillEngine::D3PeerRlcd {
            kappa_dist: 1.0,
            h_floor: 0.15,
        },
    ];
    let mut best_student_nll = f64::INFINITY;
    let mut d1_nll = f64::INFINITY;
    let mut d3_nll = f64::INFINITY;
    let mut d3_h_ok = false;
    let mut student_int4_delta = 0.0f64;

    for eng in &engines {
        let (st, rep) = distill_single_student(
            &ens,
            &x_tr,
            &bl_tr,
            &x_cal,
            &bl_cal,
            &y_cal,
            &x_id,
            &bl_id,
            &y_id,
            Some((&x_ood, &bl_ood, &y_ood)),
            &ens_id,
            eng,
            rank_s,
            steps,
            5e-3,
            505,
            dev,
            prefer_f16,
        )?;
        let aq = gpu_block_roundtrip(st.a.as_tensor(), 4, 32, true, None)?;
        let bq = gpu_block_roundtrip(st.b.as_tensor(), 4, 32, true, None)?;
        let st_int4 = pcnl::gpu_distill::ModeBStudent {
            a: candle_core::Var::from_tensor(&aq.tensor)?,
            b: candle_core::Var::from_tensor(&bq.tensor)?,
            bias: st.bias,
            alpha: st.alpha,
            temperature: st.temperature,
        };
        let int4_m =
            compute_ensemble_metrics(&[st_int4.probs_vec(&x_id, &bl_id, compute_dtype)?], &y_id);
        student_int4_delta = (int4_m.nll - rep.metrics_id.nll).abs();

        best_student_nll = best_student_nll.min(rep.metrics_id.nll);
        match eng {
            DistillEngine::D1CachedKl => d1_nll = rep.metrics_id.nll,
            DistillEngine::D3PeerRlcd { .. } => {
                d3_nll = rep.metrics_id.nll;
                d3_h_ok = rep.h_floor_ok;
            }
            _ => {}
        }
        append_json(
            &log_path,
            &json!({
                "kind": "T4_DISTILL_ROW",
                "artifact": format!("S_prior_{}", rep.engine),
                "device": label,
                "engine": rep.engine,
                "id_nll": rep.metrics_id.nll,
                "int4_id_nll": int4_m.nll,
                "id_ece": rep.metrics_id.ece,
                "ood_nll": rep.metrics_ood.as_ref().map(|o| o.nll),
                "mean_member_nll": ens_id.mean_member_nll,
                "js_disagreement": ens_id.js_disagreement,
                "js_retained": rep.js_retained_id,
                "jsd_teacher": rep.jsd_teacher_id,
                "reward_mean": rep.reward_mean,
                "kappa_dist": rep.kappa_dist,
                "entropy_student": rep.entropy_student,
                "h_floor_ok": rep.h_floor_ok,
                "wall_seconds": rep.wall_seconds,
                "synthetic": synthetic,
            }),
        )?;
    }

    let gain_total = (m1_id.nll - ens_id.nll).max(1e-9);
    let gain_retained = (m1_id.nll - best_student_nll) / gain_total;
    let verdict = json!({
        "kind": "T4_DISTILL_VERDICT",
        "device": label,
        "base_id": cache_a.base_id,
        "m1_id_nll": m1_id.nll,
        "ens_id_nll": ens_id.nll,
        "best_student_id_nll": best_student_nll,
        "gain_retention": gain_retained,
        "d1_nll": d1_nll,
        "d3_nll": d3_nll,
        "d3_h_floor_ok": d3_h_ok,
        "student_int4_delta_nll": student_int4_delta,
        "synthetic": synthetic,
        "claim": if dev.is_cuda() && !synthetic { cache_a.claim_label() } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
    });
    append_json(&log_path, &verdict)?;
    println!("{verdict}");
    Ok(())
}
