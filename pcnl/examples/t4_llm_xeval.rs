//! Stage 36 (`T2-T4`): Peer-Only RLCD cross-evaluation, sequence preference slates,
//! `PairMask` / `UK-XEVAL-SELF` enforcement, and Fréchet-bounded joint escalation $J_k$.
//! Refuses cleanly (`E-ASSET-CUNREFUSED`, exit 2) without `AVM_LLM_BASE` and `AVM_TASK_B`.

#![allow(clippy::type_complexity)]

use std::io::Write;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;

use pcnl::device::{stage_device, stage_device_label};
use pcnl::evaluate::{
    PairMask, Preference, PreferenceItem, SelfEvaluation, auc, check_pair, coherent, cross_pairs,
    fit_dependence, frechet_bounds, independence_joint, joint_at_least_two, measured_pair_moment,
};
use pcnl::gpu_distill::{ConfigAxisSpec, active_compute_dtype, train_mode_b_ensemble};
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

fn argmax(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = stage_device();
    let label = stage_device_label();
    let log_path = log_dir().join("t4_llm_xeval.ndjson");

    let (_base_id, cache) = match load_verified_task("AVM_TASK_B", "task_b") {
        Ok(ok) => ok,
        Err(err) => {
            let refusal = json!({
                "kind": "T4_XEVAL_VERDICT",
                "device": label,
                "base": std::env::var("AVM_LLM_BASE").ok(),
                "task": std::env::var("AVM_TASK_B").ok(),
                "verdict": "E-ASSET-CUNREFUSED",
                "error": err.to_string(),
            });
            append_json(&log_path, &refusal)?;
            println!("{refusal}");
            eprintln!("{err}");
            std::process::exit(2);
        }
    };

    let m: usize = arg("--m", "8").parse().unwrap_or(8).max(3);
    let steps: usize = arg("--steps", "30").parse().unwrap_or(30);
    let prefer_f16 = arg("--precision", "f16") == "f16";
    let compute_dtype = active_compute_dtype(dev, prefer_f16);
    let synthetic = cache.is_synthetic();

    // Enforce UK-XEVAL-SELF non-self-judging invariant (Invariant 12).
    let mask = PairMask::new(m);
    let mut self_refused = 0usize;
    for j in 0..m {
        if matches!(check_pair(j, j), Err(SelfEvaluation { .. })) && !mask.allows(j, j) {
            self_refused += 1;
        }
    }
    let off_diag = cross_pairs(m);
    let uk_xeval_self_exact = self_refused == m && off_diag.len() == m * (m - 1);

    let fit_idx = cache.split_indices(SPLIT_FIT);
    let cal_idx = cache.split_indices(SPLIT_CAL);
    let id_idx = cache.split_indices(SPLIT_ID_TEST);
    let ood_raw = cache.split_indices(SPLIT_OOD_HOLDOUT);
    let ood_idx = if ood_raw.is_empty() {
        &id_idx
    } else {
        &ood_raw
    };

    let (x_fit, bl_fit, y_fit) = cache.gather_tensors(&fit_idx, dev, compute_dtype)?;
    let (x_cal, bl_cal, y_cal) = cache.gather_tensors(&cal_idx, dev, compute_dtype)?;
    let (x_id, bl_id, y_id) = cache.gather_tensors(&id_idx, dev, compute_dtype)?;
    let (x_ood, bl_ood, y_ood) = cache.gather_tensors(ood_idx, dev, compute_dtype)?;

    let spec = ConfigAxisSpec {
        rank: 8,
        normalized: true,
        data_shard_parts: 3, // Disagreement principle (Stage 19)
        prompt_bias_scale: 0.12,
        alpha: 0.8,
        seed: 303,
        steps,
        lr: 8e-3,
        lambda: 0.0,
        bandwidth_eta: 0.5,
    };
    let mut ens = train_mode_b_ensemble(&x_fit, &bl_fit, &y_fit, m, &spec, dev, prefer_f16)?;
    ens.calibrate_members(&x_cal, &bl_cal, &y_cal, compute_dtype)?;

    let build_slates = |probs: &[Vec<Vec<f64>>],
                        labels: &[usize]|
     -> (Vec<PreferenceItem>, f64, Vec<Vec<f64>>, Vec<Vec<bool>>) {
        let mut items = Vec::new();
        let mut ties = 0usize;
        let mut total = 0usize;
        let mut p_sets = Vec::new();
        let mut bool_sets = Vec::new();
        for row_i in 0..labels.len() {
            let y_true = labels[row_i];
            let choices: Vec<usize> = probs.iter().map(|mk| argmax(&mk[row_i])).collect();
            let mut p_corr = Vec::with_capacity(m);
            let mut b_corr = Vec::with_capacity(m);
            for k in 0..m {
                p_corr.push(probs[k][row_i][choices[k]].clamp(1e-4, 1.0 - 1e-4));
                b_corr.push(choices[k] == y_true);
            }
            p_sets.push(p_corr);
            bool_sets.push(b_corr);

            for &(judge, prop) in off_diag.iter().take(m * 2) {
                let prop_other = (prop + 1) % m;
                if prop_other == judge {
                    continue;
                }
                let a0 = choices[prop];
                let a1 = choices[prop_other];
                total += 1;
                if a0 == a1 {
                    ties += 1;
                    continue;
                }
                let z0 = probs[prop][row_i][a0].max(1e-6).ln();
                let z1 = probs[prop_other][row_i][a1].max(1e-6).ln();
                // Judge picks favourite using its own calibrated distribution over {a0, a1} (Invariant 13).
                let chosen = if probs[judge][row_i][a0] >= probs[judge][row_i][a1] {
                    0
                } else {
                    1
                };
                items.push((vec![z0, z1], chosen));
            }
        }
        (items, ties as f64 / total.max(1) as f64, p_sets, bool_sets)
    };

    let fit_probs = ens.predict_member_probs(&x_fit, &bl_fit, compute_dtype)?;
    let id_probs = ens.predict_member_probs(&x_id, &bl_id, compute_dtype)?;
    let ood_probs = ens.predict_member_probs(&x_ood, &bl_ood, compute_dtype)?;

    let (fit_items, tie_fit, _, _) = build_slates(&fit_probs, &y_fit);
    let (id_items, tie_id, id_psets, id_bsets) = build_slates(&id_probs, &y_id);
    let (ood_items, tie_ood, _, _) = build_slates(&ood_probs, &y_ood);

    let mut pref = Preference::new();
    let untrained_id = pref.nll(&id_items);
    pref.fit(&fit_items, 200, 0.05);
    let trained_id = pref.nll(&id_items);
    let trained_ood = pref.nll(&ood_items);
    let agree_id = pref.agreement(&id_items);

    let mut rng = StdRng::seed_from_u64(909);
    let shuffled_items: Vec<PreferenceItem> = fit_items
        .iter()
        .map(|(z, _)| (z.clone(), rng.random_range(0..z.len())))
        .collect();
    let mut shuf_pref = Preference::new();
    shuf_pref.fit(&shuffled_items, 200, 0.05);
    let shuffled_id = shuf_pref.nll(&id_items);

    // Joint escalation gate J_k (Invariant 14).
    let obs_pair = measured_pair_moment(&id_bsets);
    let w_dep = fit_dependence(&id_psets, obs_pair);
    let mut j_scores = Vec::with_capacity(id_psets.len());
    let mut ind_scores = Vec::with_capacity(id_psets.len());
    let mut labels_j = Vec::with_capacity(id_psets.len());
    let mut frechet_ok = 0usize;
    for (ps, bs) in id_psets.iter().zip(&id_bsets) {
        let j_val = joint_at_least_two(ps, w_dep);
        let (lo, hi) = frechet_bounds(ps);
        let _ = (lo, hi);
        if coherent(ps, j_val) {
            frechet_ok += 1;
        }
        j_scores.push(j_val);
        ind_scores.push(independence_joint(ps));
        let ok2 = bs.iter().filter(|&&b| b).count() >= 2;
        labels_j.push(if ok2 { 1.0 } else { 0.0 });
    }
    let auc_j = auc(&j_scores, &labels_j);
    let auc_ind = auc(&ind_scores, &labels_j);

    let row = json!({
        "kind": "T4_XEVAL_ROW",
        "device": label,
        "base_id": cache.base_id,
        "scale": cache.scale,
        "m": m,
        "uk_xeval_self_exact": uk_xeval_self_exact,
        "tie_fit": tie_fit,
        "tie_id": tie_id,
        "tie_ood": tie_ood,
        "pref_b": pref.b,
        "untrained_id_nll": untrained_id,
        "trained_id_nll": trained_id,
        "trained_ood_nll": trained_ood,
        "shuffled_id_nll": shuffled_id,
        "agreement_id": agree_id,
        "frechet_coherent_share": frechet_ok as f64 / id_psets.len().max(1) as f64,
        "dependence_w": w_dep,
        "auc_joint": auc_j,
        "auc_independence": auc_ind,
        "synthetic": synthetic,
    });
    append_json(&log_path, &row)?;

    let verdict = json!({
        "kind": "T4_XEVAL_VERDICT",
        "device": label,
        "base_id": cache.base_id,
        "g36a_non_tie_and_self_refusal": uk_xeval_self_exact && tie_fit < 0.5 && tie_id < 0.5,
        "g36b_beats_controls": trained_id < untrained_id && trained_id < shuffled_id && trained_id < 2.0f64.ln(),
        "g36c_frechet_100pct": frechet_ok == id_psets.len(),
        "g36d_auc_joint": auc_j,
        "synthetic": synthetic,
        "claim": if dev.is_cuda() && !synthetic { cache.claim_label() } else { "NO_GPU_OR_SYNTHETIC_GATE_CLOSED" },
    });
    append_json(&log_path, &verdict)?;
    println!("{verdict}");
    Ok(())
}
