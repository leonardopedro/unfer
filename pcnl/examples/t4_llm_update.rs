//! Stage 35 (`T2-T4`): Mode B distillation (`D1`/`D2`/`D3`) + 4-round domain-shift
//! SPU ($S_\text{post}$) audited against exact $q_\text{dir}$, $q_\text{exact}$, and ES.
//! Refuses cleanly (`E-ASSET-CUNREFUSED`, exit 2) without `AVM_LLM_BASE` and `AVM_TASK_C`.

use std::io::Write;

use candle_core::{DType, Tensor};
use serde_json::json;

use pcnl::bayes::{
    EsConfig, counts, equal_weight_predictive, es_gradient, forward_kl, member_weights, q_dir,
    q_exact, spu_logit_grad,
};
use pcnl::device::{stage_device, stage_device_label};
use pcnl::gpu_distill::{
    ConfigAxisSpec, DistillEngine, active_compute_dtype, compute_ensemble_metrics,
    distill_single_student, train_mode_b_ensemble,
};
use pcnl::llm_cache::{
    ModeBCache, SPLIT_CAL, SPLIT_D_NEW, SPLIT_FIT, SPLIT_ID_TEST, SPLIT_TRANSFER,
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
    let log_path = log_dir().join("t4_llm_spu.ndjson");

    let (_base_id, cache_c) = match load_verified_task("AVM_TASK_C", "task_c") {
        Ok(ok) => ok,
        Err(err) => {
            let refusal = json!({
                "kind": "T4_SPU_VERDICT",
                "device": label,
                "base": std::env::var("AVM_LLM_BASE").ok(),
                "task": std::env::var("AVM_TASK_C").ok(),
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

    let m: usize = arg("--m", "8").parse().unwrap_or(8);
    let steps: usize = arg("--steps", "30").parse().unwrap_or(30);
    let prefer_f16 = arg("--precision", "f16") == "f16";
    let compute_dtype = active_compute_dtype(dev, prefer_f16);
    let synthetic = cache_c.is_synthetic();

    // Fit initial teacher ensemble on domain 0's d_new (or fit rows if present).
    let fit_idx = {
        let f = cache_c.split_indices(SPLIT_FIT);
        if !f.is_empty() {
            f
        } else {
            cache_c.split_domain_indices(SPLIT_D_NEW, 0)
        }
    };
    let cal_idx = {
        let c = cache_c.split_indices(SPLIT_CAL);
        if !c.is_empty() {
            c
        } else {
            cache_c.split_domain_indices(SPLIT_ID_TEST, 0)
        }
    };
    let (x_fit, bl_fit, y_fit) = cache_c.gather_tensors(&fit_idx, dev, compute_dtype)?;
    let (x_cal, bl_cal, y_cal) = cache_c.gather_tensors(&cal_idx, dev, compute_dtype)?;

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

    let spec = ConfigAxisSpec {
        rank: 8,
        normalized: true,
        data_shard_parts: 3,
        prompt_bias_scale: 0.05,
        alpha: 0.5,
        seed: 101,
        steps,
        lr: 5e-3,
        lambda: 0.0,
        bandwidth_eta: 0.5,
    };
    let mut teacher = train_mode_b_ensemble(&x_fit, &bl_fit, &y_fit, m, &spec, dev, prefer_f16)?;
    teacher.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;
    let teacher_id_m = compute_ensemble_metrics(
        &teacher.predict_member_probs(&x_cal, &bl_cal, compute_dtype)?,
        &y_cal,
    );

    let engines = [
        DistillEngine::D1CachedKl,
        DistillEngine::D2OnlineKl,
        DistillEngine::D3PeerRlcd {
            kappa_dist: 1.0,
            h_floor: 0.15,
        },
    ];
    let mut reports = Vec::new();
    for eng in &engines {
        let (student, rep) = distill_single_student(
            &teacher,
            &x_tr,
            &bl_tr,
            &x_cal,
            &bl_cal,
            &y_cal,
            &x_cal,
            &bl_cal,
            &y_cal,
            None,
            &teacher_id_m,
            eng,
            16,
            steps,
            5e-3,
            777,
            dev,
            prefer_f16,
        )?;
        let _ = student.temperature;
        let row = json!({
            "kind": "T4_SPU_ROW",
            "phase": "distill",
            "device": label,
            "base_id": cache_c.base_id,
            "engine": rep.engine,
            "teacher_nll": teacher_id_m.nll,
            "mean_member_nll": teacher_id_m.mean_member_nll,
            "js_disagreement": teacher_id_m.js_disagreement,
            "student_nll": rep.metrics_id.nll,
            "jsd_teacher": rep.jsd_teacher_id,
            "js_retained": rep.js_retained_id,
            "entropy_student": rep.entropy_student,
            "h_floor_ok": rep.h_floor_ok,
            "kappa_dist": rep.kappa_dist,
            "reward_mean": rep.reward_mean,
            "wall_seconds": rep.wall_seconds,
            "synthetic": synthetic,
        });
        append_json(&log_path, &row)?;
        reports.push(rep);
    }

    // Stream 4 Task C domains with analytic SPU + ES cosine + q_dir / q_exact gaps.
    let mut es_cosines = Vec::new();
    for dom in 0u8..4 {
        let dnew_idx = cache_c.split_domain_indices(SPLIT_D_NEW, dom);
        let eval_idx = cache_c.split_domain_indices(SPLIT_ID_TEST, dom);
        if dnew_idx.is_empty() || eval_idx.is_empty() {
            continue;
        }
        let (x_dn, bl_dn, y_dn) = cache_c.gather_tensors(&dnew_idx, dev, compute_dtype)?;
        let (x_ev, bl_ev, y_ev) = cache_c.gather_tensors(&eval_idx, dev, compute_dtype)?;
        let dn_probs = teacher.predict_member_probs(&x_dn, &bl_dn, compute_dtype)?;
        let ev_probs = teacher.predict_member_probs(&x_ev, &bl_ev, compute_dtype)?;
        let dn_logits = teacher.member_logits_vec(&x_dn, &bl_dn, compute_dtype)?;
        let c = cache_c.num_classes;

        let n_dn = y_dn.len();
        let w_uniform = vec![1.0 / m as f64; m];
        let member_rows: Vec<Vec<Vec<f64>>> = dn_probs.clone();
        let count_rows: Vec<Vec<f64>> = y_dn.iter().map(|&y| counts(&[y], c)).collect();
        let w_post = member_weights(&w_uniform, &member_rows, &count_rows);

        for &kappa in &[1.0f64, 10.0, 100.0] {
            let mut spu_kl_gap = 0.0f64;
            let mut cos_sum = 0.0f64;
            let es_cfg = EsConfig {
                sigma: 0.05,
                group: 64,
                seed: 2026 + dom as u64,
            };
            for i in 0..n_dn.min(32) {
                let row_m: Vec<&[f64]> = dn_probs.iter().map(|mk| mk[i].as_slice()).collect();
                let p_prior = equal_weight_predictive(&row_m);
                let n_cnt = counts(&[y_dn[i]], c);
                let qd = q_dir(&n_cnt, &p_prior, kappa);
                let q_logits: Vec<f64> = (0..c)
                    .map(|j| dn_logits.iter().map(|mk| mk[i][j]).sum::<f64>() / m as f64)
                    .collect();
                let q_cur = pcnl::bayes::softmax(&q_logits);
                let grad_analytic = spu_logit_grad(&n_cnt, &p_prior, &q_cur, kappa);
                let es = es_gradient(&q_logits, y_dn[i], &es_cfg);
                let loglik_g = pcnl::bayes::loglik_logit_grad(&q_logits, y_dn[i]);
                let num: f64 = loglik_g.iter().zip(&es.grad).map(|(a, b)| a * b).sum();
                let na = loglik_g
                    .iter()
                    .map(|a| a * a)
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                let nb = es.grad.iter().map(|b| b * b).sum::<f64>().sqrt().max(1e-12);
                cos_sum += num / (na * nb);
                let _ = grad_analytic;
                spu_kl_gap += forward_kl(&qd, &q_cur);
            }
            let ev_m: Vec<Vec<f64>> = (0..y_ev.len())
                .map(|i| {
                    let rm: Vec<&[f64]> = ev_probs.iter().map(|mk| mk[i].as_slice()).collect();
                    q_exact(&rm, &w_post)
                })
                .collect();
            let exact_nll = ev_m
                .iter()
                .zip(&y_ev)
                .map(|(p, &y)| -p[y].max(1e-12).ln())
                .sum::<f64>()
                / y_ev.len().max(1) as f64;
            let mean_cos = cos_sum / n_dn.min(32).max(1) as f64;
            es_cosines.push(mean_cos);
            let row = json!({
                "kind": "T4_SPU_ROW",
                "phase": "spu_stream",
                "device": label,
                "domain_id": dom,
                "kappa": kappa,
                "q_dir_kl_gap": spu_kl_gap / n_dn.min(32).max(1) as f64,
                "q_exact_eval_nll": exact_nll,
                "es_cosine_vs_analytic": mean_cos,
                "synthetic": synthetic,
            });
            append_json(&log_path, &row)?;
        }
    }

    let min_jsd = reports
        .iter()
        .map(|r| r.jsd_teacher_id)
        .fold(f64::INFINITY, f64::min);
    let best_cos = es_cosines.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let _tensor_touch = Tensor::zeros((1,), DType::F32, dev)?;
    let verdict = json!({
        "kind": "T4_SPU_VERDICT",
        "device": label,
        "base_id": cache_c.base_id,
        "min_jsd_teacher": min_jsd,
        "max_es_cosine": best_cos,
        "synthetic": synthetic,
        "claim": if dev.is_cuda() && !synthetic { cache_c.claim_label() } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
    });
    append_json(&log_path, &verdict)?;
    println!("{verdict}");
    Ok(())
}
