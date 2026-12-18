//! Stage 8 of [`RESEARCH_PLAN.md`](../RESEARCH_PLAN.md), declared 2026-12-12q: the
//! machine half of gate G8, "three families, paired, predeclared MDE, no post-hoc grid
//! extension".
//!
//! The test reads the four cross-evaluation logs, parses every line, requires the
//! declared family set and one verdict row, recomputes the aggregate means and standard
//! errors from the family rows, and recomputes every gate that is a function of those
//! rows under the plan's `>= 2 se` rule. A disagreement means the plan and its log have
//! drifted apart.
//!
//! Scope: `g9b` is structural (the self-pair refusal) and is only required to be present
//! and `true`. The older campaign logs get the parse check only.

use std::path::{Path, PathBuf};

use serde_json::Value;

const FAMILIES: [u64; 3] = [101, 202, 303];
const TOL: f64 = 1e-9;

fn log_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../logs/pcnl_hap_gates")
}

fn rows(name: &str) -> Vec<Value> {
    let path = log_dir().join(name);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{name}: bad line: {e}")))
        .collect()
}

fn kind(v: &Value) -> &str {
    v.get("kind")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("row without kind: {v}"))
}

fn num(v: &Value, key: &str) -> f64 {
    v.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("missing number {key} in {v}"))
}

fn boolean(v: &Value, key: &str) -> bool {
    v.get(key)
        .and_then(Value::as_bool)
        .unwrap_or_else(|| panic!("missing bool {key} in {v}"))
}

/// Mean and standard error over families; the standard error uses the `n-1` denominator
/// like the examples' own `mean_se`.
fn mean_se(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    (m, (var / n).sqrt())
}

fn column(rows: &[Value], key: &str) -> Vec<f64> {
    rows.iter().map(|r| num(r, key)).collect()
}

/// Split a log into its family rows and its single verdict row, and check the declared
/// family set.
fn split(name: &str, all: &[Value], row_kind: &str, verdict_kind: &str) -> (Vec<Value>, Value) {
    let fams: Vec<&Value> = all.iter().filter(|v| kind(v) == row_kind).collect();
    let verdicts: Vec<&Value> = all.iter().filter(|v| kind(v) == verdict_kind).collect();
    assert_eq!(fams.len(), 3, "{name}: expected three family rows");
    assert_eq!(verdicts.len(), 1, "{name}: expected one verdict row");
    let mut got: Vec<u64> = fams
        .iter()
        .map(|v| v.get("family").and_then(Value::as_u64).expect("family"))
        .collect();
    got.sort_unstable();
    assert_eq!(got, FAMILIES.to_vec(), "{name}: undeclared family set");
    assert_eq!(
        verdicts[0]
            .get("splits")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(1),
        "{name}: one split per verdict"
    );
    for v in &fams {
        assert_eq!(
            v.get("members").and_then(Value::as_u64),
            Some(3),
            "{name}: M=3"
        );
    }
    (fams.into_iter().cloned().collect(), verdicts[0].clone())
}

fn close(name: &str, what: &str, logged: f64, recomputed: f64) {
    assert!(
        (logged - recomputed).abs() <= TOL * logged.abs().max(1.0),
        "{name}: {what} logged {logged} recomputed {recomputed}"
    );
}

#[test]
fn every_gate_log_line_parses() {
    let dir = log_dir();
    let mut seen = 0usize;
    for entry in std::fs::read_dir(&dir).expect("log dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("ndjson") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read log");
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value =
                serde_json::from_str(line).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(v.is_object(), "{}: row is not an object", path.display());
            seen += 1;
        }
    }
    assert!(seen > 50, "only {seen} rows found under {}", dir.display());
}

#[test]
fn stage_7_verdicts_replay_from_their_rows() {
    let name = "cross_eval.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVAL_ROW", "XEVAL_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");

    let ece = mean_se(&column(&fam, "ece_cross"));
    let d = mean_se(&column(&fam, "d_nll"));
    let d_rl = mean_se(&column(&fam, "d_nll_rl"));
    close(name, "ece_cross mean", num(&v, "ece_cross"), ece.0);
    close(name, "ece_cross se", num(&v, "ece_cross_se"), ece.1);
    close(name, "d_nll mean", num(&v, "d_nll"), d.0);
    close(name, "d_nll se", num(&v, "d_nll_se"), d.1);
    close(name, "d_nll_rl mean", num(&v, "d_nll_rl"), d_rl.0);
    close(name, "d_nll_rl se", num(&v, "d_nll_rl_se"), d_rl.1);

    let g9a = ece.0 <= 0.05 && d.0 < 0.0 && d.0.abs() >= 2.0 * d.1;
    assert_eq!(boolean(&v, "g9a"), g9a, "{name}: g9a");

    let model = column(&fam, "j_brier_model");
    let indep = column(&fam, "j_brier_indep");
    let base = column(&fam, "j_brier_base");
    let paired = |a: &[f64], b: &[f64]| -> (f64, f64) {
        let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let m = diff.iter().sum::<f64>() / diff.len() as f64;
        (m, mean_se(&diff).1)
    };
    let (vi, vi_se) = paired(&indep, &model);
    let (vb, vb_se) = paired(&base, &model);
    let violations: u64 = fam
        .iter()
        .map(|r| num(r, "coherence_violations") as u64)
        .sum();
    let g9c = violations == 0 && vi >= 2.0 * vi_se && vb >= 2.0 * vb_se;
    assert_eq!(boolean(&v, "g9c"), g9c, "{name}: g9c");

    let ece_rl = mean_se(&column(&fam, "ece_cross_rl"));
    let g9d = d_rl.0 < 0.0 && d_rl.0.abs() >= 2.0 * d_rl.1 && ece_rl.0 < ece.0;
    assert_eq!(boolean(&v, "g9d"), g9d, "{name}: g9d");

    let off = mean_se(
        &fam.iter()
            .map(|r| num(r, "nll_cross") - num(r, "nll_cross_rl"))
            .collect::<Vec<_>>(),
    );
    let selfg = mean_se(
        &fam.iter()
            .map(|r| num(r, "self_nll_sup") - num(r, "self_nll_rl"))
            .collect::<Vec<_>>(),
    );
    let g9e = off.0 >= selfg.0 - 1e-6;
    assert_eq!(boolean(&v, "g9e"), g9e, "{name}: g9e");
    close(name, "rl_off_gain", num(&v, "rl_off_gain"), off.0);
    close(name, "rl_self_gain", num(&v, "rl_self_gain"), selfg.0);
}

#[test]
fn stage_7b_void_verdicts_replay() {
    let name = "cross_eval_belief_void.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALB_ROW", "XEVALB_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");
    let d = mean_se(&column(&fam, "d_nll_bel"));
    let ab = mean_se(&column(&fam, "d_nll_ab"));
    let ece = mean_se(&column(&fam, "bel_ece"));
    close(name, "bel_ece mean", num(&v, "bel_ece"), ece.0);
    close(name, "d_nll_bel mean", num(&v, "d_nll_bel"), d.0);
    close(name, "d_nll_ab mean", num(&v, "d_nll_ab"), ab.0);
    let g9f = d.0 < 0.0 && d.0.abs() >= 2.0 * d.1 && ece.0 <= 0.05;
    let g9g = ab.0 < 0.0 && ab.0.abs() >= 2.0 * ab.1;
    assert_eq!(boolean(&v, "g9f"), g9f, "{name}: g9f");
    assert_eq!(boolean(&v, "g9g"), g9g, "{name}: g9g");
    // The void arm must stay above its base rate: that is why it closes nothing.
    assert!(
        mean_se(&column(&fam, "bel_nll")).0 > 0.693,
        "{name}: not the void run"
    );
}

#[test]
fn stage_7c_void_verdicts_replay() {
    let name = "cross_eval_belief_std.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALC_ROW", "XEVALC_VERDICT");
    let floor = mean_se(&column(&fam, "base_rate_nll")).0;
    let bel = mean_se(&column(&fam, "bel_nll"));
    let bonly = mean_se(&column(&fam, "bonly_nll"));
    let fits = bel.0 <= floor + 1e-9 && bonly.0 <= floor + 1e-9;
    assert_eq!(boolean(&v, "fits"), fits, "{name}: fits");
    assert!(!fits, "{name}: the 7c run is recorded as void");
    let d = mean_se(&column(&fam, "d_nll_bel"));
    let ab = mean_se(&column(&fam, "d_nll_ab"));
    let ece = mean_se(&column(&fam, "bel_ece"));
    let g9f = fits && d.0 < 0.0 && d.0.abs() >= 2.0 * d.1 && ece.0 <= 0.05;
    let g9g = fits && ab.0 < 0.0 && ab.0.abs() >= 2.0 * ab.1;
    assert_eq!(boolean(&v, "g9f"), g9f, "{name}: g9f");
    assert_eq!(boolean(&v, "g9g"), g9g, "{name}: g9g");
    close(name, "base_rate_nll", num(&v, "base_rate_nll"), floor);
}

#[test]
fn stage_7d_verdicts_replay() {
    let name = "cross_eval_belief_rows.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALD_ROW", "XEVALD_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");
    let floor = mean_se(&column(&fam, "base_rate_nll")).0;
    let bel = mean_se(&column(&fam, "bel_nll"));
    let bonly = mean_se(&column(&fam, "bonly_nll"));
    let train = mean_se(&column(&fam, "train_rate")).0;
    let gate = mean_se(&column(&fam, "gate_rate")).0;
    let present = train >= 0.05 && gate >= 0.05;
    let fits = present && bel.0 <= floor + 1e-9 && bonly.0 <= floor + 1e-9;
    assert_eq!(boolean(&v, "fits"), fits, "{name}: fits");
    assert!(present, "{name}: the 7d rows must carry both labels");
    let d = mean_se(&column(&fam, "d_nll_bel"));
    let ab = mean_se(&column(&fam, "d_nll_ab"));
    let ece = mean_se(&column(&fam, "bel_ece"));
    let g9f = fits && d.0 < 0.0 && d.0.abs() >= 2.0 * d.1 && ece.0 <= 0.05;
    let g9g = fits && ab.0 < 0.0 && ab.0.abs() >= 2.0 * ab.1;
    assert_eq!(boolean(&v, "g9f"), g9f, "{name}: g9f");
    assert_eq!(boolean(&v, "g9g"), g9g, "{name}: g9g");
    close(name, "base_rate_nll", num(&v, "base_rate_nll"), floor);
}

#[test]
fn stage_7g_verdicts_replay() {
    let name = "cross_eval_joint.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALG_ROW", "XEVALG_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");
    let model = mean_se(&column(&fam, "j_brier_model"));
    let indep = mean_se(&column(&fam, "j_brier_indep"));
    let base = mean_se(&column(&fam, "j_brier_base"));
    let w = mean_se(&column(&fam, "w_joint"));
    close(name, "j_brier_model", num(&v, "j_brier_model"), model.0);
    close(name, "j_brier_indep", num(&v, "j_brier_indep"), indep.0);
    close(name, "j_brier_base", num(&v, "j_brier_base"), base.0);
    close(name, "w_joint", num(&v, "w_joint"), w.0);
    let violations: u64 = fam
        .iter()
        .map(|r| num(r, "coherence_violations") as u64)
        .sum();
    assert_eq!(violations, 0, "{name}: every J must stay coherent");
    let paired_se = |a: &[f64], b: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fb = column(&fam, "j_brier_base");
    let fi = column(&fam, "j_brier_indep");
    let fm = column(&fam, "j_brier_model");
    let g9k = base.0 - model.0 >= 2.0 * paired_se(&fb, &fm);
    let g9l = w.0 <= 1e-9 || indep.0 - model.0 >= 2.0 * paired_se(&fi, &fm);
    assert_eq!(boolean(&v, "g9k"), g9k, "{name}: g9k");
    assert_eq!(boolean(&v, "g9l"), g9l, "{name}: g9l");
    // The recorded reading: on healthy rows the joint beats a constant and the
    // measured dependence is positive, because a set shares one prompt.
    assert!(model.0 < base.0, "{name}: J must beat the base rate");
    assert!(
        w.0 > 0.5,
        "{name}: the shared prompt must show as dependence"
    );
}

#[test]
fn stage_9_preference_verdicts_replay() {
    let name = "preference.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_ROW", "PREF_VERDICT");
    let hold = mean_se(&column(&fam, "holdout_nll"));
    let untrained = mean_se(&column(&fam, "untrained_nll"));
    let uniform = mean_se(&column(&fam, "uniform_nll"));
    let b = mean_se(&column(&fam, "map_b"));
    close(name, "holdout_nll", num(&v, "holdout_nll"), hold.0);
    close(name, "untrained_nll", num(&v, "untrained_nll"), untrained.0);
    close(name, "map_b", num(&v, "map_b"), b.0);
    assert_eq!(num(&v, "bytes"), 8.0, "{name}: the map is one f64");
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fh = column(&fam, "holdout_nll");
    let fu = column(&fam, "untrained_nll");
    let ff = column(&fam, "uniform_nll");
    let g9r = uniform.0 - hold.0 >= 2.0 * paired(&ff, &fh);
    let g9s = untrained.0 - hold.0 >= 2.0 * paired(&fu, &fh);
    assert_eq!(boolean(&v, "g9r"), g9r, "{name}: g9r");
    assert_eq!(boolean(&v, "g9s"), g9s, "{name}: g9s");
    // The recorded reading: trusting the proposer's number is far worse than uniform,
    // and the fit answers by shrinking toward uniform. The gain is real but tiny.
    assert!(
        untrained.0 > uniform.0 + 0.05,
        "{name}: untrained must lose badly"
    );
    assert!(
        b.0 < 0.1,
        "{name}: the fit must switch the proposer's number off"
    );
    assert!(uniform.0 - hold.0 < 0.01, "{name}: the gain must be small");
}

#[test]
fn stage_10_answer_identity_is_void_by_construction() {
    // Deviation (xiv): the declared feature is constant, so the two-feature map is the
    // one-feature map and the arm closes nothing. The log must say so, not the prose.
    let name = "preference_identity.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_ID_ROW", "PREF_ID_VERDICT");
    for r in &fam {
        assert_eq!(num(r, "map_c"), 0.0, "{name}: c must not move");
        assert!(
            num(r, "identity_span") < 1e-4,
            "{name}: f(a) is 1/4 for every a to five places"
        );
        assert_eq!(
            num(r, "holdout_nll"),
            num(r, "one_feature_nll"),
            "{name}: the arm reduces to Stage 9 exactly"
        );
    }
    let hold = mean_se(&column(&fam, "holdout_nll"));
    let uniform = mean_se(&column(&fam, "uniform_nll"));
    close(name, "holdout_nll", num(&v, "holdout_nll"), hold.0);
    assert_eq!(num(&v, "map_c"), 0.0, "{name}: c");
    assert_eq!(num(&v, "bytes"), 16.0, "{name}: two f64");
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fh = column(&fam, "holdout_nll");
    let ff = column(&fam, "uniform_nll");
    let g10a = uniform.0 - hold.0 >= 2.0 * paired(&ff, &fh);
    assert_eq!(boolean(&v, "g10a"), g10a, "{name}: g10a");
    // G10b passes on a zero difference with zero spread: recorded as vacuous, so the
    // gate must be exactly the declared `>=` form and not a real margin.
    let one = mean_se(&column(&fam, "one_feature_nll"));
    let f1 = column(&fam, "one_feature_nll");
    let g10b = one.0 - hold.0 >= 2.0 * paired(&f1, &fh);
    assert_eq!(boolean(&v, "g10b"), g10b, "{name}: g10b");
    assert!(paired(&f1, &fh) == 0.0, "{name}: g10b's pass is vacuous");
}

#[test]
fn stage_11_peer_support_cannot_train() {
    // Deviation (xv): `b` stays at the declared untrained 1.0, because every fit row's
    // candidates carry the same peer support, and 95% of the hand-out rows do too.
    let name = "preference_peer.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_PEER_ROW", "PREF_PEER_VERDICT");
    let hold = mean_se(&column(&fam, "holdout_nll"));
    let uniform = mean_se(&column(&fam, "uniform_nll"));
    let one = mean_se(&column(&fam, "one_feature_nll"));
    let shuf = mean_se(&column(&fam, "shuffled_nll"));
    close(name, "holdout_nll", num(&v, "holdout_nll"), hold.0);
    close(name, "one_feature_nll", num(&v, "one_feature_nll"), one.0);
    for r in &fam {
        assert_eq!(num(r, "map_b"), 1.0, "{name}: the fit never moved");
        assert_eq!(
            num(r, "holdout_nll"),
            num(r, "shuffled_nll"),
            "{name}: the comparator is the same untrained map"
        );
        assert!(num(r, "tied_share") > 0.9, "{name}: most hand-out rows tie");
    }
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fh = column(&fam, "holdout_nll");
    let ff = column(&fam, "uniform_nll");
    let g11a = uniform.0 - hold.0 >= 2.0 * paired(&ff, &fh);
    let g11b = one.0 - hold.0 >= 2.0 * paired(&column(&fam, "one_feature_nll"), &fh);
    let g11c = shuf.0 - hold.0 >= 2.0 * paired(&column(&fam, "shuffled_nll"), &fh);
    assert_eq!(boolean(&v, "g11a"), g11a, "{name}: g11a");
    assert_eq!(boolean(&v, "g11b"), g11b, "{name}: g11b");
    assert_eq!(boolean(&v, "g11c"), g11c, "{name}: g11c");
    assert!(!g11a && !g11b, "{name}: both NLL gates fail");
    assert!(g11c, "{name}: g11c is the declared vacuous `0 >= 0` pass");
}

#[test]
fn stage_12_content_feature_cannot_separate_equal_answers() {
    // The answer on this fixture is a label: two members that agree give the same
    // answer, so the content feature ties on every fit item and the fit cannot move.
    let name = "preference_content.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_CONT_ROW", "PREF_CONT_VERDICT");
    let hold = mean_se(&column(&fam, "holdout_nll"));
    let uniform = mean_se(&column(&fam, "uniform_nll"));
    let one = mean_se(&column(&fam, "one_feature_nll"));
    let shuf = mean_se(&column(&fam, "shuffled_nll"));
    close(name, "holdout_nll", num(&v, "holdout_nll"), hold.0);
    close(name, "uniform_nll", num(&v, "uniform_nll"), uniform.0);
    close(name, "one_feature_nll", num(&v, "one_feature_nll"), one.0);
    close(name, "shuffled_nll", num(&v, "shuffled_nll"), shuf.0);
    for r in &fam {
        assert_eq!(num(r, "map_b"), 1.0, "{name}: the fit never moved");
        assert_eq!(num(r, "tied_share_fit"), 1.0, "{name}: every fit item ties");
        assert!(
            num(r, "tied_share_test") > 0.9,
            "{name}: most hand-out rows tie"
        );
        assert_eq!(
            num(r, "holdout_nll"),
            num(r, "shuffled_nll"),
            "{name}: the shuffled refit is the same untrained map"
        );
    }
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fh = column(&fam, "holdout_nll");
    let fu = column(&fam, "uniform_nll");
    let fs = column(&fam, "shuffled_nll");
    // Deviation (xv): `diff > 2 se` and `diff > 0`.
    let d_uniform = uniform.0 - hold.0;
    let d_shuf = shuf.0 - hold.0;
    let g12a = d_uniform > 0.0 && d_uniform > 2.0 * paired(&fu, &fh);
    let g12c = d_shuf > 0.0 && d_shuf > 2.0 * paired(&fs, &fh);
    assert_eq!(boolean(&v, "g12a"), g12a, "{name}: g12a");
    assert_eq!(boolean(&v, "g12c"), g12c, "{name}: g12c");
    assert!(g12a, "{name}: the untrained map beats uniform");
    assert!(!g12c, "{name}: a zero difference must fail");
    assert!(!boolean(&v, "g12b") && !boolean(&v, "g12d"), "{name}");
}

#[test]
fn stage_13_weak_base_verdicts_replay() {
    // Stage 13 repeats the preference target on Stage 6's weak-base pair. The declared
    // premise was that the 10-step member does not repair the 2-step base; the log
    // records that it does (accuracy `1.000`), and the gates are scored anyway because
    // the declared void clause names the base, not the members.
    let name = "preference_weak.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_WEAK_ROW", "PREF_WEAK_VERDICT");
    close(
        name,
        "base_fit_accuracy",
        num(&v, "base_fit_accuracy"),
        mean_se(&column(&fam, "base_fit_accuracy")).0,
    );
    for r in &fam {
        assert_eq!(
            num(r, "member_fit_accuracy"),
            1.0,
            "{name}: the declared premise is falsified by the log"
        );
        assert!(
            num(r, "cont_tied_share") > 0.97,
            "{name}: the content feature ties on almost every fit item"
        );
        assert!(
            num(r, "cont_b") > 1.0,
            "{name}: the content fit still moves"
        );
    }
    assert!(!boolean(&v, "void"), "{name}: the declared void clause");
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fu = column(&fam, "uniform_nll");
    let fc = column(&fam, "conf_holdout_nll");
    let fcu = column(&fam, "conf_untrained_nll");
    let ft = column(&fam, "cont_holdout_nll");
    let ftu = column(&fam, "cont_untrained_nll");
    let fts = column(&fam, "cont_shuffled_nll");
    let fa = column(&fam, "cont_agreement");
    let fch = column(&fam, "chance");
    let d13a = mean_se(&fu).0 - mean_se(&fc).0;
    let d13b = mean_se(&fcu).0 - mean_se(&fc).0;
    let d13c = mean_se(&ftu).0 - mean_se(&ft).0;
    let d13d = mean_se(&fts).0 - mean_se(&ft).0;
    let d13e = mean_se(&fa).0 - mean_se(&fch).0;
    // Deviation (xv): `diff > 2 se` and `diff > 0`.
    let g13a = d13a > 0.0 && d13a > 2.0 * paired(&fu, &fc);
    let g13b = d13b > 0.0 && d13b > 2.0 * paired(&fcu, &fc);
    let g13c = d13c > 0.0 && d13c > 2.0 * paired(&ftu, &ft);
    let g13d = d13d > 0.0 && d13d > 2.0 * paired(&fts, &ft);
    let g13e = d13e > 0.0 && d13e > 2.0 * paired(&fa, &fch);
    assert_eq!(boolean(&v, "g13a"), g13a, "{name}: g13a");
    assert_eq!(boolean(&v, "g13b"), g13b, "{name}: g13b");
    assert_eq!(boolean(&v, "g13c"), g13c, "{name}: g13c");
    assert_eq!(boolean(&v, "g13d"), g13d, "{name}: g13d");
    assert_eq!(boolean(&v, "g13e"), g13e, "{name}: g13e");
    // Both arms beat their own untrained copy, which is what this stage asked.
    assert!(g13a, "{name}: the confidence map beats uniform");
    assert!(g13b && g13c, "{name}: both fits move away from `b=1`");
    assert!(g13e, "{name}: content picks the favourite above chance");
}

#[test]
fn stage_14_nonfitting_members_verdicts_replay() {
    // Stage 14 removes the member refinement, so the members are the weak bases. The log
    // must show that they do not interpolate — the point of the arm — and the content
    // feature must train on a much larger non-tied set than Stage 13's `2.1%`.
    let name = "preference_nonfit.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_NONFIT_ROW", "PREF_NONFIT_VERDICT");
    assert!(!boolean(&v, "void"), "{name}: the declared void clause");
    assert_eq!(num(&v, "member_steps"), 0.0, "{name}: no refinement");
    for r in &fam {
        assert!(
            num(r, "member_fit_accuracy") < 1.0,
            "{name}: the members must not interpolate"
        );
        assert_eq!(
            num(r, "member_fit_accuracy"),
            num(r, "base_fit_accuracy"),
            "{name}: with no refinement the member is the base"
        );
        assert!(
            num(r, "cont_tied_share") < 0.5,
            "{name}: most fit items carry two different labels"
        );
        assert!(
            num(r, "cont_b") < 12.0,
            "{name}: the slope is not Stage 13's tiny-set fit"
        );
    }
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fu = column(&fam, "uniform_nll");
    let fc = column(&fam, "conf_holdout_nll");
    let fcu = column(&fam, "conf_untrained_nll");
    let ft = column(&fam, "cont_holdout_nll");
    let ftu = column(&fam, "cont_untrained_nll");
    let fts = column(&fam, "cont_shuffled_nll");
    let fa = column(&fam, "cont_agreement");
    let fch = column(&fam, "chance");
    let d14a = mean_se(&fu).0 - mean_se(&fc).0;
    let d14b = mean_se(&fcu).0 - mean_se(&fc).0;
    let d14c = mean_se(&ftu).0 - mean_se(&ft).0;
    let d14d = mean_se(&fts).0 - mean_se(&ft).0;
    let d14e = mean_se(&fa).0 - mean_se(&fch).0;
    // Deviation (xv): `diff > 2 se` and `diff > 0`.
    let g14a = d14a > 0.0 && d14a > 2.0 * paired(&fu, &fc);
    let g14b = d14b > 0.0 && d14b > 2.0 * paired(&fcu, &fc);
    let g14c = d14c > 0.0 && d14c > 2.0 * paired(&ftu, &ft);
    let g14d = d14d > 0.0 && d14d > 2.0 * paired(&fts, &ft);
    let g14e = d14e > 0.0 && d14e > 2.0 * paired(&fa, &fch);
    assert_eq!(boolean(&v, "g14a"), g14a, "{name}: g14a");
    assert_eq!(boolean(&v, "g14b"), g14b, "{name}: g14b");
    assert_eq!(boolean(&v, "g14c"), g14c, "{name}: g14c");
    assert_eq!(boolean(&v, "g14d"), g14d, "{name}: g14d");
    assert_eq!(boolean(&v, "g14e"), g14e, "{name}: g14e");
    assert!(
        g14a && g14b && g14c && g14d && g14e,
        "{name}: the non-interpolating arm passes every gate"
    );
}

#[test]
fn stage_15_class_holdout_verdicts_replay() {
    // Stage 15 fits one content map per held-out class, on the items that carry no
    // candidate of that class, and scores the items that do. The log must show that all
    // four folds of every family were scored, that the slope stayed near Stage 14's, and
    // that the declared gates follow from the rows.
    let name = "preference_transfer.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_TRANSFER_ROW", "PREF_TRANSFER_VERDICT");
    assert!(!boolean(&v, "void"), "{name}: the declared void clause");
    assert_eq!(num(&v, "member_steps"), 0.0, "{name}: Stage 14's members");
    assert_eq!(num(&v, "refused_folds"), 0.0, "{name}: no fold is refused");
    for r in &fam {
        assert_eq!(num(r, "folds"), 4.0, "{name}: one fold per class");
        assert_eq!(num(r, "refused_folds"), 0.0, "{name}: no refused fold");
        assert!(
            num(r, "hold_b_min") <= num(r, "hold_b") && num(r, "hold_b") <= num(r, "hold_b_max"),
            "{name}: the mean slope lies inside its fold range"
        );
        assert!(
            num(r, "hold_b_min") >= 1.5 && num(r, "hold_b_max") <= 5.0,
            "{name}: every fold slope stays in the declared range"
        );
        assert!(
            num(r, "hold_nll") < num(r, "hold_untrained_nll")
                && num(r, "hold_nll") < num(r, "hold_shuffled_nll"),
            "{name}: the held-out map beats both comparators"
        );
        assert!(
            num(r, "hold_agreement") > num(r, "chance"),
            "{name}: the held-out map picks the favourite above chance"
        );
        assert!(
            num(r, "items_per_fold") > 100.0,
            "{name}: the fold scores a useful number of items"
        );
    }
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fu = column(&fam, "uniform_nll");
    let fh = column(&fam, "hold_nll");
    let fhu = column(&fam, "hold_untrained_nll");
    let fhs = column(&fam, "hold_shuffled_nll");
    let fa = column(&fam, "hold_agreement");
    let fch = column(&fam, "chance");
    let d15a = mean_se(&fhu).0 - mean_se(&fh).0;
    let d15b = mean_se(&fhs).0 - mean_se(&fh).0;
    let d15c = mean_se(&fu).0 - mean_se(&fh).0;
    let d15d = mean_se(&fa).0 - mean_se(&fch).0;
    // Deviation (xv): `diff > 2 se` and `diff > 0`.
    let g15a = d15a > 0.0 && d15a > 2.0 * paired(&fhu, &fh);
    let g15b = d15b > 0.0 && d15b > 2.0 * paired(&fhs, &fh);
    let g15c = d15c > 0.0 && d15c > 2.0 * paired(&fu, &fh);
    let g15d = d15d > 0.0 && d15d > 2.0 * paired(&fa, &fch);
    assert_eq!(boolean(&v, "g15a"), g15a, "{name}: g15a");
    assert_eq!(boolean(&v, "g15b"), g15b, "{name}: g15b");
    assert_eq!(boolean(&v, "g15c"), g15c, "{name}: g15c");
    assert_eq!(boolean(&v, "g15d"), g15d, "{name}: g15d");
    assert!(
        g15a && g15b && g15c && g15d,
        "{name}: the class-holdout arm passes every gate"
    );
    // The recorded reading: the slope is Stage 14's, so the scale transfers to a class the
    // fit never saw.
    assert!(
        (mean_se(&column(&fam, "hold_b")).0 - 3.009).abs() < 0.5,
        "{name}: the held-out slope stays near Stage 14's"
    );
}

#[test]
fn stage_16_family_transfer_verdicts_replay() {
    // Stage 16 fits the content map on one member family's fit items and scores another
    // family's test items. The log must show the six ordered pairs, no refused pair, and
    // gates that follow from the pairs. The recorded reading is that the cross score is
    // the in-family score, so the map does not depend on the fitting family.
    let name = "preference_family.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|v| kind(v) == "PREF_FAMILY_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<Value> = all
        .iter()
        .filter(|v| kind(v) == "PREF_FAMILY_VERDICT")
        .cloned()
        .collect();
    assert_eq!(fam.len(), 6, "{name}: six ordered pairs");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict");
    let v = &verdicts[0];
    assert!(!boolean(v, "void"), "{name}: the declared void clause");
    assert_eq!(num(v, "refused_pairs"), 0.0, "{name}: no pair is refused");
    let mut seen: Vec<(u64, u64)> = fam
        .iter()
        .map(|r| {
            (
                r.get("train_family")
                    .and_then(Value::as_u64)
                    .expect("train_family"),
                r.get("test_family")
                    .and_then(Value::as_u64)
                    .expect("test_family"),
            )
        })
        .collect();
    seen.sort_unstable();
    let mut want: Vec<(u64, u64)> = Vec::new();
    for a in FAMILIES {
        for b in FAMILIES {
            if a != b {
                want.push((a, b));
            }
        }
    }
    assert_eq!(seen, want, "{name}: the declared ordered pairs");
    for r in &fam {
        assert!(
            num(r, "holdout_nll") < num(r, "untrained_nll")
                && num(r, "holdout_nll") < num(r, "shuffled_nll")
                && num(r, "holdout_nll") < num(r, "uniform_nll"),
            "{name}: the cross map beats every comparator"
        );
        assert!(
            num(r, "holdout_nll") > num(r, "own_family_nll") - 0.002
                && num(r, "holdout_nll") < num(r, "own_family_nll") + 0.002,
            "{name}: the cross score stays with the in-family score"
        );
    }
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let fnl = column(&fam, "holdout_nll");
    let fun = column(&fam, "untrained_nll");
    let fsh = column(&fam, "shuffled_nll");
    let funi = column(&fam, "uniform_nll");
    let fag = column(&fam, "agreement");
    let fch = column(&fam, "chance");
    let d16a = mean_se(&fun).0 - mean_se(&fnl).0;
    let d16b = mean_se(&fsh).0 - mean_se(&fnl).0;
    let d16c = mean_se(&funi).0 - mean_se(&fnl).0;
    let d16d = mean_se(&fag).0 - mean_se(&fch).0;
    // Deviation (xv): `diff > 2 se` and `diff > 0`.
    assert_eq!(
        boolean(v, "g16a"),
        d16a > 0.0 && d16a > 2.0 * paired(&fun, &fnl),
        "{name}: g16a"
    );
    assert_eq!(
        boolean(v, "g16b"),
        d16b > 0.0 && d16b > 2.0 * paired(&fsh, &fnl),
        "{name}: g16b"
    );
    assert_eq!(
        boolean(v, "g16c"),
        d16c > 0.0 && d16c > 2.0 * paired(&funi, &fnl),
        "{name}: g16c"
    );
    assert_eq!(
        boolean(v, "g16d"),
        d16d > 0.0 && d16d > 2.0 * paired(&fag, &fch),
        "{name}: g16d"
    );
    assert!(
        boolean(v, "g16a") && boolean(v, "g16b") && boolean(v, "g16c") && boolean(v, "g16d"),
        "{name}: the cross-family arm passes every gate"
    );
    close(
        name,
        "map_b",
        num(v, "map_b"),
        mean_se(&column(&fam, "map_b")).0,
    );
    close(name, "holdout_nll", num(v, "holdout_nll"), mean_se(&fnl).0);
}

#[test]
fn stage_17_split_member_verdicts_replay() {
    // Stage 17 gives each member its own third of the fit rows. The premise is that every
    // member fits its own third; the gain gates must follow from the rows. The recorded
    // reading is that the gain survives, but only on the items the split leaves untied.
    let name = "preference_strong.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "PREF_STRONG_ROW", "PREF_STRONG_VERDICT");
    assert!(!boolean(&v, "void"), "{name}: the declared void clause");
    let own_min = num(&v, "own_third_min");
    assert_eq!(
        boolean(&v, "g17a"),
        own_min >= 0.90,
        "{name}: g17a is the premise"
    );
    assert!(own_min >= 0.90, "{name}: every member fits its own third");
    let mut worst = f64::INFINITY;
    for r in &fam {
        let own: Vec<f64> = r
            .get("own_third_accuracy")
            .and_then(Value::as_array)
            .expect("own_third_accuracy")
            .iter()
            .map(|x| x.as_f64().expect("accuracy"))
            .collect();
        assert_eq!(own.len(), 3, "{name}: one accuracy per member");
        for a in own {
            worst = worst.min(a);
        }
        assert!(
            num(r, "cont_holdout_nll") < num(r, "cont_untrained_nll")
                && num(r, "cont_holdout_nll") < num(r, "cont_shuffled_nll"),
            "{name}: the content map beats both comparators"
        );
    }
    close(name, "own_third_min", own_min, worst);
    let paired = |a: &[f64], c: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(c).map(|(x, y)| x - y).collect();
        mean_se(&diff).1
    };
    let ctl = column(&fam, "cont_holdout_nll");
    let cun = column(&fam, "cont_untrained_nll");
    let csh = column(&fam, "cont_shuffled_nll");
    let cunif = column(&fam, "uniform_nll");
    let cag = column(&fam, "cont_agreement");
    let cch = column(&fam, "chance");
    let d17b = mean_se(&cun).0 - mean_se(&ctl).0;
    let d17c = mean_se(&csh).0 - mean_se(&ctl).0;
    let d17d = mean_se(&cunif).0 - mean_se(&ctl).0;
    let d17e = mean_se(&cag).0 - mean_se(&cch).0;
    assert_eq!(
        boolean(&v, "g17b"),
        d17b > 0.0 && d17b > 2.0 * paired(&cun, &ctl),
        "{name}: g17b"
    );
    assert_eq!(
        boolean(&v, "g17c"),
        d17c > 0.0 && d17c > 2.0 * paired(&csh, &ctl),
        "{name}: g17c"
    );
    assert_eq!(
        boolean(&v, "g17d"),
        d17d > 0.0 && d17d > 2.0 * paired(&cunif, &ctl),
        "{name}: g17d"
    );
    assert_eq!(
        boolean(&v, "g17e"),
        d17e > 0.0 && d17e > 2.0 * paired(&cag, &cch),
        "{name}: g17e"
    );
    assert!(
        boolean(&v, "g17b") && boolean(&v, "g17c") && boolean(&v, "g17d") && boolean(&v, "g17e"),
        "{name}: the split arm passes every gain gate"
    );
    // The recorded reading: the split leaves most items tied, so the slope is large.
    assert!(
        num(&v, "cont_tied_share") > 0.8,
        "{name}: the members still agree on most items"
    );
    assert!(
        num(&v, "cont_b") > 10.0,
        "{name}: the gain sits on the untied items"
    );
}

#[test]
fn stage_7i_verdicts_replay() {
    let name = "cross_eval_gate.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XVGATE_ROW", "XVGATE_VERDICT");
    assert_eq!(num(&v, "tau"), 0.9, "{name}: the threshold is declared");
    let aj = mean_se(&column(&fam, "auc_j"));
    let ai = mean_se(&column(&fam, "auc_indep"));
    close(name, "auc_j", num(&v, "auc_j"), aj.0);
    close(name, "auc_indep", num(&v, "auc_indep"), ai.0);
    close(
        name,
        "tau_coverage",
        num(&v, "tau_coverage"),
        mean_se(&column(&fam, "tau_coverage")).0,
    );
    let diff: Vec<f64> = column(&fam, "auc_j")
        .iter()
        .zip(column(&fam, "auc_indep"))
        .map(|(a, b)| a - b)
        .collect();
    let g9n = aj.0 - 0.5 >= 2.0 * aj.1;
    let g9o = aj.0 - ai.0 >= 2.0 * mean_se(&diff).1;
    assert_eq!(boolean(&v, "g9n"), g9n, "{name}: g9n");
    assert_eq!(boolean(&v, "g9o"), g9o, "{name}: g9o");
    // The recorded reading: J ranks the event well above chance, but no better than the
    // independence score, so the gate does not need the dependence weight.
    assert!(aj.0 > 0.9, "{name}: J must rank well above chance");
    assert!(
        aj.0 - ai.0 < 2.0 * mean_se(&diff).1,
        "{name}: the tie with independence"
    );
}

#[test]
fn stage_7f_verdicts_replay() {
    let name = "cross_eval_calibrator.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALF_ROW", "XEVALF_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");
    let cal = mean_se(&column(&fam, "cal_nll"));
    let ece = mean_se(&column(&fam, "cal_ece"));
    let db = mean_se(&column(&fam, "d_nll_cal_b"));
    let down = mean_se(&column(&fam, "d_nll_cal_own"));
    close(name, "cal_nll", num(&v, "cal_nll"), cal.0);
    close(name, "cal_ece", num(&v, "cal_ece"), ece.0);
    close(name, "d_nll_cal_b", num(&v, "d_nll_cal_b"), db.0);
    close(name, "d_nll_cal_b_se", num(&v, "d_nll_cal_b_se"), db.1);
    close(name, "d_nll_cal_own", num(&v, "d_nll_cal_own"), down.0);
    let bytes = num(&v, "cal_bytes") as usize;
    assert_eq!(bytes, 16, "{name}: the shipped calibrator is two f64");
    let g9j = db.0 <= 1e-9 && down.0 < 0.0 && bytes == 16;
    assert_eq!(boolean(&v, "g9j"), g9j, "{name}: g9j");
    // The recorded reading: never worse than arm B, and better than the proposer.
    assert!(db.0 <= 1e-9, "{name}: the calibrator is worse than arm B");
    assert!(
        down.0 < -0.05,
        "{name}: too small a gain to be the 7d arm B"
    );
}

#[test]
fn stage_7e_verdicts_replay() {
    let name = "cross_eval_prompt.ndjson";
    let all = rows(name);
    let (fam, v) = split(name, &all, "XEVALE_ROW", "XEVALE_VERDICT");
    assert!(boolean(&v, "g9b"), "{name}: g9b");
    let floor = mean_se(&column(&fam, "base_rate_nll")).0;
    let a2 = mean_se(&column(&fam, "a2_nll"));
    let cap = mean_se(&column(&fam, "c_nll"));
    let a2_fits = a2.0 <= floor + 1e-9;
    let c_fits = cap.0 <= floor + 1e-9;
    assert_eq!(boolean(&v, "a2_fits"), a2_fits, "{name}: a2_fits");
    assert_eq!(boolean(&v, "c_fits"), c_fits, "{name}: c_fits");
    let ab = mean_se(&column(&fam, "d_nll_a2b"));
    let cb = mean_se(&column(&fam, "d_nll_cb"));
    let g9h = a2_fits && ab.0 <= -2.0 * ab.1;
    let g9i = c_fits && cb.0 <= -2.0 * cb.1;
    assert_eq!(boolean(&v, "g9h"), g9h, "{name}: g9h");
    assert_eq!(boolean(&v, "g9i"), g9i, "{name}: g9i");
    // The recorded reading: the capacity-controlled arm fits but loses to recalibration.
    assert!(c_fits, "{name}: arm C is the arm that fits");
    assert!(cb.0 > 0.0, "{name}: arm C must lose to arm B on this proxy");
    close(name, "a2_nll", num(&v, "a2_nll"), a2.0);
    close(name, "c_nll", num(&v, "c_nll"), cap.0);
}

#[test]
fn stage_18_strength_sweep_verdicts_replay() {
    // Stage 18 sweeps the member budget with no refinement. The anchor at S=2 must pass, the
    // drop from the weakest to the strongest budget must be more than 2 se, and the premise
    // G18a is expected to FAIL: the base classifies every fit row by S=20, so the rise is
    // not strict. The recorded reading is that the fitted map gets worse at every budget
    // while the untrained comparator degrades faster, so the gain is not the map's quality.
    let name = "preference_strength.ndjson";
    let all = rows(name);
    // Stage 18 logs one row per family AND budget, so `split` (three family rows) does not
    // apply here: the rows are collected by kind directly.
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_STRENGTH_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_STRENGTH_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let budgets: Vec<f64> = v
        .get("base_steps")
        .and_then(Value::as_array)
        .expect("base_steps")
        .iter()
        .map(|x| x.as_f64().expect("budget"))
        .collect();
    assert_eq!(budgets.len(), 4, "{name}: four declared budgets");
    assert_eq!(
        fam.len(),
        3 * budgets.len(),
        "{name}: one row per family and budget"
    );
    let families: Vec<f64> = fam.iter().map(|r| num(r, "family")).collect();
    let mut gain: Vec<Vec<f64>> = Vec::new();
    let mut shuf_gain: Vec<Vec<f64>> = Vec::new();
    let mut agree_gain: Vec<Vec<f64>> = Vec::new();
    let mut hold_mean: Vec<f64> = Vec::new();
    let mut acc_mean: Vec<f64> = Vec::new();
    let mut tied_mean: Vec<f64> = Vec::new();
    for &s in &budgets {
        let sub: Vec<Value> = fam
            .iter()
            .filter(|r| num(r, "base_steps") == s)
            .cloned()
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families at S={s}");
        assert!(
            sub.iter().all(|r| !boolean(r, "void")),
            "{name}: no budget is void"
        );
        let hold = column(&sub, "cont_holdout_nll");
        let unt = column(&sub, "cont_untrained_nll");
        let shuf = column(&sub, "cont_shuffled_nll");
        let ag = column(&sub, "cont_agreement");
        let ch = column(&sub, "chance");
        gain.push(unt.iter().zip(&hold).map(|(a, b)| a - b).collect());
        shuf_gain.push(shuf.iter().zip(&hold).map(|(a, b)| a - b).collect());
        agree_gain.push(ag.iter().zip(&ch).map(|(a, b)| a - b).collect());
        hold_mean.push(mean_se(&hold).0);
        acc_mean.push(mean_se(&column(&sub, "member_accuracy")).0);
        tied_mean.push(mean_se(&column(&sub, "cont_tied_share")).0);
    }
    // G18a: the premise is a STRICT rise on every family, and the run falsifies it.
    let strict = families.iter().all(|f| {
        budgets.windows(2).all(|w| {
            let at = |s: f64| {
                num(
                    fam.iter()
                        .find(|r| num(r, "family") == *f && num(r, "base_steps") == s)
                        .expect("cell"),
                    "member_accuracy",
                )
            };
            at(w[1]) > at(w[0])
        })
    });
    assert_eq!(
        boolean(&v, "g18a"),
        strict,
        "{name}: g18a is the strict-rise premise"
    );
    assert!(
        !strict,
        "{name}: the recorded premise fails at the flat end"
    );
    assert!(
        acc_mean.windows(2).all(|w| w[1] >= w[0]),
        "{name}: accuracy never falls"
    );
    assert_eq!(
        acc_mean[2], acc_mean[3],
        "{name}: the two strong budgets tie"
    );
    assert!(
        tied_mean.windows(2).all(|w| w[1] > w[0]),
        "{name}: the tie share rises"
    );
    // G18b: the anchor at the weakest budget.
    let d18b = mean_se(&gain[0]);
    assert_eq!(
        boolean(&v, "g18b"),
        d18b.0 > 0.0 && d18b.0 > 2.0 * d18b.1,
        "{name}: g18b"
    );
    assert!(
        boolean(&v, "g18b"),
        "{name}: the weak-base cell still beats untrained"
    );
    assert!(
        mean_se(&shuf_gain[0]).0 > 2.0 * mean_se(&shuf_gain[0]).1,
        "{name}: and the shuffled refit"
    );
    assert!(
        mean_se(&agree_gain[0]).0 > 2.0 * mean_se(&agree_gain[0]).1,
        "{name}: and chance"
    );
    // G18c: the drop between the two ends.
    let last = budgets.len() - 1;
    let drop: Vec<f64> = gain[0]
        .iter()
        .zip(&gain[last])
        .map(|(a, b)| a - b)
        .collect();
    let d18c = mean_se(&drop);
    assert_eq!(
        boolean(&v, "g18c"),
        d18c.0 > 0.0 && d18c.0 > 2.0 * d18c.1,
        "{name}: g18c"
    );
    assert!(
        boolean(&v, "g18c"),
        "{name}: the gain falls at the strong end"
    );
    close(name, "drop", num(&v, "drop"), d18c.0);
    close(name, "drop_se", num(&v, "drop_se"), d18c.1);
    // The recorded reading: the fitted map degrades monotonically towards uniform.
    let uni = num(&v, "uniform_nll");
    assert!(
        hold_mean.windows(2).all(|w| w[1] > w[0]),
        "{name}: the fitted map gets worse at every budget"
    );
    assert!(
        hold_mean[last] < uni && hold_mean[0] < hold_mean[last],
        "{name}: from a real gain to near uniform"
    );
    let slopes: Vec<f64> = v
        .get("cont_b")
        .and_then(Value::as_array)
        .expect("cont_b")
        .iter()
        .map(|x| x.as_f64().expect("slope"))
        .collect();
    assert_eq!(slopes.len(), budgets.len(), "{name}: one slope per budget");
    assert!(
        slopes.iter().all(|b| *b > 0.0),
        "{name}: every budget fits a slope"
    );
    assert!(
        slopes[1] > 2.0 * slopes[0] && slopes[last] > 2.0 * slopes[0],
        "{name}: the slope grows as the tie share grows, then plateaus"
    );
    assert!(
        slopes.iter().cloned().fold(f64::NEG_INFINITY, f64::max) <= slopes[2],
        "{name}: S=20 holds the largest slope"
    );
}

#[test]
fn stage_19_overlap_sweep_verdicts_replay() {
    // Stage 19 holds the member budget at 300 steps and varies only the share of fit rows
    // each member sees: `parts=3` gives each member one third (Stage 17's split), `parts=2`
    // one half, and `parts=1` the whole fit set. The premise G19a must pass (the tie share
    // rises with the shared share), G19b must pass (the gain falls from the split to the
    // full overlap), and G19c is VOID, because the full-overlap cell ties every fit item:
    // three independently seeded full fits propose the same label on every row, so that
    // cell cannot train a map at all.
    let name = "preference_overlap.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_OVERLAP_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_OVERLAP_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let parts: Vec<f64> = v
        .get("parts")
        .and_then(Value::as_array)
        .expect("parts")
        .iter()
        .map(|x| x.as_f64().expect("parts cell"))
        .collect();
    assert_eq!(parts, vec![3.0, 2.0, 1.0], "{name}: three declared cells");
    assert_eq!(
        fam.len(),
        3 * parts.len(),
        "{name}: one row per family and cell"
    );
    let families: Vec<f64> = fam.iter().map(|r| num(r, "family")).collect();
    let cell = |f: f64, p: f64| -> Value {
        fam.iter()
            .find(|r| num(r, "family") == f && num(r, "parts") == p)
            .expect("cell")
            .clone()
    };
    let mut gain: Vec<Vec<f64>> = Vec::new();
    let mut tie_mean: Vec<f64> = Vec::new();
    let mut hold_mean: Vec<f64> = Vec::new();
    for &p in &parts {
        let sub: Vec<Value> = fam
            .iter()
            .filter(|r| num(r, "parts") == p)
            .cloned()
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families at parts={p}");
        let hold = column(&sub, "cont_holdout_nll");
        let unt = column(&sub, "cont_untrained_nll");
        gain.push(unt.iter().zip(&hold).map(|(a, b)| a - b).collect());
        hold_mean.push(mean_se(&hold).0);
        tie_mean.push(mean_se(&column(&sub, "cont_tied_share")).0);
    }
    // G19a: the tie share rises strictly with the shared share, on every family.
    let strict = families.iter().all(|f| {
        parts.windows(2).all(|w| {
            num(&cell(*f, w[1]), "cont_tied_share") > num(&cell(*f, w[0]), "cont_tied_share")
        })
    });
    assert_eq!(
        boolean(&v, "g19a"),
        strict,
        "{name}: g19a is the strict-rise premise"
    );
    assert!(boolean(&v, "g19a"), "{name}: the recorded premise passes");
    assert!(
        tie_mean.windows(2).all(|w| w[1] > w[0]),
        "{name}: the tie share rises"
    );
    // The void cell: every family ties every fit item, so its map cannot train.
    let void: Vec<bool> = fam
        .iter()
        .filter(|r| num(r, "parts") == 1.0)
        .map(|r| boolean(r, "void"))
        .collect();
    assert!(
        void.iter().all(|x| *x),
        "{name}: the full-overlap cell is void"
    );
    for &f in &families {
        let r = cell(f, 1.0);
        assert_eq!(num(&r, "cont_b"), 1.0, "{name}: the tied cell fits b=1");
        assert_eq!(
            num(&r, "cont_tied_share"),
            1.0,
            "{name}: every fit item ties"
        );
        assert_eq!(
            num(&r, "cont_holdout_nll"),
            num(&r, "cont_untrained_nll"),
            "{name}: a tied cell cannot move the map"
        );
    }
    // G19b: the drop between the two ends, scored as declared even though the far end is void.
    let last = parts.len() - 1;
    let drop: Vec<f64> = gain[0]
        .iter()
        .zip(&gain[last])
        .map(|(a, b)| a - b)
        .collect();
    let d19b = mean_se(&drop);
    assert_eq!(
        boolean(&v, "g19b"),
        d19b.0 > 0.0 && d19b.0 > 2.0 * d19b.1,
        "{name}: g19b"
    );
    assert!(
        boolean(&v, "g19b"),
        "{name}: the gain falls at full overlap"
    );
    close(name, "drop", num(&v, "drop"), d19b.0);
    close(name, "drop_se", num(&v, "drop_se"), d19b.1);
    // G19c: void because one end is tied, not scored.
    assert!(boolean(&v, "g19c_void"), "{name}: g19c is void");
    assert!(!boolean(&v, "g19c"), "{name}: a void gate is not a pass");
    // The recorded reading: the fitted map degrades monotonically towards uniform, and the
    // middle cell keeps a real but smaller gain.
    let uni = num(&v, "uniform_nll");
    assert!(
        hold_mean.windows(2).all(|w| w[1] > w[0]),
        "{name}: the fitted map gets worse as more rows are shared"
    );
    assert!(
        hold_mean[last] < uni,
        "{name}: even the tied cell is not worse than uniform"
    );
    let mid = mean_se(&gain[1]);
    assert!(
        mid.0 > 0.0 && mid.0 > 2.0 * mid.1,
        "{name}: the half-overlap cell still trains"
    );
    let slopes: Vec<f64> = v
        .get("cont_b")
        .and_then(Value::as_array)
        .expect("cont_b")
        .iter()
        .map(|x| x.as_f64().expect("slope"))
        .collect();
    assert_eq!(slopes.len(), parts.len(), "{name}: one slope per cell");
    assert!(
        slopes.windows(2).all(|w| w[1] < w[0]),
        "{name}: the slope falls as the members agree"
    );
    assert_eq!(slopes[last], 1.0, "{name}: the tied cell cannot leave b=1");
}

#[test]
fn stage_20_serving_bit_width_verdicts_replay() {
    // Stage 20 serves Stage 19's `parts=3` members at three bit-widths: fp32 (the control),
    // block-scaled int4, and int4 with each member's Frobenius norm restored. The premise
    // G20a must pass (the quantized members keep their own rows), G20b must pass (the int4
    // cell still beats untrained, its shuffled refit and chance), and G20c must pass (the
    // control-minus-int4 gain does not pass the stage rule, i.e. 4-bit serving does not
    // measurably move the gain). The recorded reading is that the served tensor carries a
    // `~9%` relative error and the map moves by about `4e-4` nats.
    let name = "preference_quant.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_QUANT_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_QUANT_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let cells: Vec<String> = v
        .get("cells")
        .and_then(Value::as_array)
        .expect("cells")
        .iter()
        .map(|x| x.as_str().expect("cell label").to_string())
        .collect();
    assert_eq!(
        cells,
        vec!["fp32", "int4", "int4+radius"],
        "{name}: three declared cells"
    );
    assert_eq!(
        fam.len(),
        3 * cells.len(),
        "{name}: one row per family and cell"
    );
    assert_eq!(num(&v, "block"), 32.0, "{name}: block 32 as declared");
    let mut gain: Vec<Vec<f64>> = Vec::new();
    let mut shuf_gain: Vec<Vec<f64>> = Vec::new();
    let mut agree_gain: Vec<Vec<f64>> = Vec::new();
    let mut rel_mean: Vec<f64> = Vec::new();
    let mut acc_mean: Vec<f64> = Vec::new();
    let mut hold_mean: Vec<f64> = Vec::new();
    for c in &cells {
        let sub: Vec<Value> = fam
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(c.as_str()))
            .cloned()
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families in cell {c}");
        assert!(
            sub.iter().all(|r| !boolean(r, "void")),
            "{name}: no cell is void"
        );
        let hold = column(&sub, "cont_holdout_nll");
        let unt = column(&sub, "cont_untrained_nll");
        let shuf = column(&sub, "cont_shuffled_nll");
        let ag = column(&sub, "cont_agreement");
        let ch = column(&sub, "chance");
        gain.push(unt.iter().zip(&hold).map(|(a, b)| a - b).collect());
        shuf_gain.push(shuf.iter().zip(&hold).map(|(a, b)| a - b).collect());
        agree_gain.push(ag.iter().zip(&ch).map(|(a, b)| a - b).collect());
        rel_mean.push(mean_se(&column(&sub, "quant_rel_err")).0);
        acc_mean.push(mean_se(&column(&sub, "member_accuracy")).0);
        hold_mean.push(mean_se(&hold).0);
    }
    // The control serves the trained weights themselves, so its relative error is zero.
    assert_eq!(rel_mean[0], 0.0, "{name}: the fp32 control loses nothing");
    assert!(
        rel_mean[1] > 0.05 && rel_mean[1] < 0.2,
        "{name}: the 4-bit tensor carries a real but small error"
    );
    assert_eq!(
        rel_mean[1], rel_mean[2],
        "{name}: radius restore changes no value's error"
    );
    // G20a: the premise, on every family and on both quantized cells.
    let premise = fam
        .iter()
        .filter(|r| r.get("cell").and_then(Value::as_str) != Some("fp32"))
        .all(|r| num(r, "member_accuracy") >= 0.95);
    assert_eq!(boolean(&v, "g20a"), premise, "{name}: g20a is the premise");
    assert!(
        boolean(&v, "g20a"),
        "{name}: the quantized members keep their rows"
    );
    assert!(
        acc_mean.iter().all(|a| *a >= 0.95),
        "{name}: and the mean accuracy stays above the premise"
    );
    // G20b: the int4 cell's three gain comparisons, as declared.
    let g = mean_se(&gain[1]);
    let gs = mean_se(&shuf_gain[1]);
    let ga = mean_se(&agree_gain[1]);
    let g20b = g.0 > 0.0 && g.0 > 2.0 * g.1 && gs.0 > 2.0 * gs.1 && ga.0 > 2.0 * ga.1;
    assert_eq!(boolean(&v, "g20b"), g20b, "{name}: g20b");
    assert!(
        boolean(&v, "g20b"),
        "{name}: the 4-bit cell still trains a map"
    );
    assert!(
        !boolean(&v, "g20b_void"),
        "{name}: no void on the gated cell"
    );
    // G20c: the no-loss gate on the control-to-int4 drop.
    let drop: Vec<f64> = gain[0].iter().zip(&gain[1]).map(|(a, b)| a - b).collect();
    let d = mean_se(&drop);
    close(name, "drop", num(&v, "drop"), d.0);
    close(name, "drop_se", num(&v, "drop_se"), d.1);
    let g20c = !(d.0 > 0.0 && d.0 > 2.0 * d.1);
    assert_eq!(
        boolean(&v, "g20c"),
        g20c,
        "{name}: g20c is the no-loss gate"
    );
    assert!(
        boolean(&v, "g20c"),
        "{name}: 4-bit serving does not lower the gain"
    );
    assert!(!boolean(&v, "g20c_void"), "{name}: no void on the drop");
    // The recorded reading: the radius cell sits on the int4 cell, and the fitted map is
    // within a thousandth of a nat of the control's at both bit-widths.
    let radius: Vec<f64> = gain[1].iter().zip(&gain[2]).map(|(a, b)| a - b).collect();
    let dr = mean_se(&radius);
    assert!(
        dr.0.abs() <= 2.0 * dr.1,
        "{name}: radius restore does not move the gain"
    );
    assert!(
        (hold_mean[1] - hold_mean[0]).abs() < 1e-3,
        "{name}: the 4-bit map matches the control's to a thousandth of a nat"
    );
}

#[test]
fn stage_21_shared_item_set_verdicts_replay() {
    // Stage 21 scores the fp32 and int4 cells of Stage 20 on **one shared item set**, so the
    // serving comparison is paired per item instead of per family. The first run of the
    // declared recipe returned an exact zero because the content feature reads no served
    // weight; the correction (declared before the second run) gates on the logit map, whose
    // feature is the proposer's logit, and keeps the content arm as an identity check.
    let name = "preference_paired.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_PAIRED_ROW")
        .cloned()
        .collect();
    let diffs: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_PAIRED_DIFF")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_PAIRED_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let cells: Vec<String> = v
        .get("cells")
        .and_then(Value::as_array)
        .expect("cells")
        .iter()
        .map(|x| x.as_str().expect("cell label").to_string())
        .collect();
    assert_eq!(cells, vec!["fp32", "int4"], "{name}: two declared cells");
    assert_eq!(
        fam.len(),
        3 * cells.len(),
        "{name}: one row per family and cell"
    );
    assert_eq!(diffs.len(), 3, "{name}: one paired difference per family");
    assert_eq!(num(&v, "block"), 32.0, "{name}: block 32 as declared");
    assert!(
        fam.iter().all(|r| !boolean(r, "void")),
        "{name}: no cell is void"
    );
    // G21a: the premise is the recorded member accuracy and the tie share.
    let premise = fam.iter().all(|r| num(r, "member_accuracy") >= 0.95)
        && fam.iter().all(|r| num(r, "cont_tied_share") < 1.0);
    assert_eq!(boolean(&v, "g21a"), premise, "{name}: g21a is the premise");
    assert!(boolean(&v, "g21a"), "{name}: both cells keep their members");
    // The plan is shared: paired rows of the two cells carry the same item count, and the
    // content map's per-item difference is exactly zero (G21d).
    for r in &fam {
        assert!(
            num(r, "scored_items") > 0.0,
            "{name}: the plan scores items"
        );
    }
    assert_eq!(
        num(&v, "paired_content_max_abs"),
        0.0,
        "{name}: the content arm is invariant on a shared record"
    );
    assert!(boolean(&v, "g21d"), "{name}: g21d records that identity");
    // G21b: the paired logit-map difference does not pass the stage rule.
    let d = num(&v, "paired_loss_diff");
    let ds = num(&v, "paired_loss_diff_se");
    let g21b = !(d > 0.0 && d > 2.0 * ds);
    assert_eq!(boolean(&v, "g21b"), g21b, "{name}: g21b is the stage rule");
    assert!(
        boolean(&v, "g21b"),
        "{name}: the 4-bit cell loses nothing per item"
    );
    // G21c: the pairing pays, and every family row shows it.
    let unpaired = num(&v, "unpaired_loss_diff_se");
    assert!(
        ds <= 0.5 * unpaired,
        "{name}: paired se {ds} should beat half the unpaired one {unpaired}"
    );
    assert_eq!(boolean(&v, "g21c"), ds <= 0.5 * unpaired, "{name}: g21c");
    assert!(boolean(&v, "g21c"), "{name}: pairing narrows the error");
    for r in &diffs {
        assert!(
            num(r, "se") < num(r, "se_unpaired"),
            "{name}: every family pairs tighter than it pools"
        );
    }
    // The recorded reading: the paired difference is far inside the unpaired error.
    assert!(d.abs() < unpaired, "{name}: the paired difference is small");
}

#[test]
fn stage_22_angular_grid_verdicts_replay() {
    // Stage 22 puts Stage 2b's angular grid on Stage 20's split-row members and compares it
    // against the block-scaled int4 cell. G22a is the premise (the angular members keep
    // their own rows), G22b is the stage rule on the angular gain, and G22c is the
    // comparison: the block grid's gain minus the angular one must not pass the stage rule
    // in the positive direction. The recorded direction is the other way — the angular grid
    // is `0.00195` nats *ahead* — which is why the replay checks the sign too.
    let name = "preference_angular.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_ANGULAR_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_ANGULAR_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let cells: Vec<String> = v
        .get("cells")
        .and_then(Value::as_array)
        .expect("cells")
        .iter()
        .map(|x| x.as_str().expect("cell label").to_string())
        .collect();
    assert_eq!(
        cells,
        vec!["int4", "angular4"],
        "{name}: two declared cells"
    );
    assert_eq!(
        fam.len(),
        3 * cells.len(),
        "{name}: one row per family and cell"
    );
    assert!(
        fam.iter().all(|r| !boolean(r, "void")),
        "{name}: no cell is void"
    );
    let int4: Vec<Value> = fam
        .iter()
        .filter(|r| r.get("cell").and_then(Value::as_str) == Some("int4"))
        .cloned()
        .collect();
    let ang: Vec<Value> = fam
        .iter()
        .filter(|r| r.get("cell").and_then(Value::as_str) == Some("angular4"))
        .cloned()
        .collect();
    assert_eq!(int4.len(), 3, "{name}: three families in int4");
    assert_eq!(ang.len(), 3, "{name}: three families in angular4");
    // The angular grid carries the larger relative error, as recorded.
    let rel_int4 = mean_se(&column(&int4, "quant_rel_err")).0;
    let rel_ang = mean_se(&column(&ang, "quant_rel_err")).0;
    assert!(
        rel_ang > rel_int4,
        "{name}: angular {rel_ang} should exceed block {rel_int4}"
    );
    close(name, "quant_rel_err", num(&v, "quant_rel_err"), rel_ang);
    // G22a: the premise, on every family.
    let premise = ang.iter().all(|r| num(r, "member_accuracy") >= 0.95);
    assert_eq!(boolean(&v, "g22a"), premise, "{name}: g22a is the premise");
    assert!(
        boolean(&v, "g22a"),
        "{name}: the angular members keep their rows"
    );
    // G22b: the stage rule on the angular gain, its shuffled refit and chance.
    let hold = column(&ang, "cont_holdout_nll");
    let unt = column(&ang, "cont_untrained_nll");
    let shuf = column(&ang, "cont_shuffled_nll");
    let ag = column(&ang, "cont_agreement");
    let ch = column(&ang, "chance");
    let gain: Vec<f64> = unt.iter().zip(&hold).map(|(a, b)| a - b).collect();
    let shuf_gain: Vec<f64> = shuf.iter().zip(&hold).map(|(a, b)| a - b).collect();
    let agree_gain: Vec<f64> = ag.iter().zip(&ch).map(|(a, b)| a - b).collect();
    let g = mean_se(&gain);
    let gs = mean_se(&shuf_gain);
    let ga = mean_se(&agree_gain);
    close(name, "cont_gain", num(&v, "cont_gain"), g.0);
    let g22b = g.0 > 0.0 && g.0 > 2.0 * g.1 && gs.0 > 2.0 * gs.1 && ga.0 > 2.0 * ga.1;
    assert_eq!(boolean(&v, "g22b"), g22b, "{name}: g22b is the stage rule");
    assert!(boolean(&v, "g22b"), "{name}: the angular cell trains a map");
    // G22c: the drop is the block grid's gain minus the angular one.
    let hold_i = column(&int4, "cont_holdout_nll");
    let unt_i = column(&int4, "cont_untrained_nll");
    let gain_i: Vec<f64> = unt_i.iter().zip(&hold_i).map(|(a, b)| a - b).collect();
    let drop: Vec<f64> = gain_i.iter().zip(&gain).map(|(a, b)| a - b).collect();
    let d = mean_se(&drop);
    close(name, "drop", num(&v, "drop"), d.0);
    close(name, "drop_se", num(&v, "drop_se"), d.1);
    let g22c = !(d.0 > 0.0 && d.0 > 2.0 * d.1);
    assert_eq!(
        boolean(&v, "g22c"),
        g22c,
        "{name}: g22c is the no-loss gate"
    );
    assert!(boolean(&v, "g22c"), "{name}: the angular grid is not worse");
    // The recorded reading: the drop is negative and outside `2 se`, i.e. angular is ahead.
    assert!(d.0 < 0.0 && d.0.abs() > 2.0 * d.1, "{name}: angular leads");
    assert!(
        !boolean(&v, "g22c_void"),
        "{name}: no void on the comparison"
    );
}

#[test]
fn stage_23_distilled_student_verdicts_replay() {
    // Stage 23 closes open item 7's second half: one student is distilled from the fp32
    // teachers and one from the int4 teachers, and both are scored against the fp32 teacher
    // ensemble. G23a is the premise (both students classify at least 0.90 of the test rows),
    // G23b is the stage rule on the paired jsd_teacher difference, G23c requires the served
    // teachers themselves to be distinguishable. The recorded reading is that the premise
    // FAILS on one family (int4 student 0.8917) while the other two gates pass — the failure
    // is reproduced here from the per-student rows, not assumed.
    let name = "preference_distill.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_ROW")
        .cloned()
        .collect();
    let diffs: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_DIFF")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(fam.len(), 6, "{name}: one row per family and student");
    assert_eq!(diffs.len(), 3, "{name}: one paired difference per family");
    let fp32: Vec<Value> = fam
        .iter()
        .filter(|r| r.get("student").and_then(Value::as_str) == Some("fp32"))
        .cloned()
        .collect();
    let int4: Vec<Value> = fam
        .iter()
        .filter(|r| r.get("student").and_then(Value::as_str) == Some("int4"))
        .cloned()
        .collect();
    assert_eq!(fp32.len(), 3, "{name}: three families from fp32 teachers");
    assert_eq!(int4.len(), 3, "{name}: three families from int4 teachers");
    // G23a: the declared premise, including the family that misses the floor.
    let acc_ok = fp32
        .iter()
        .chain(&int4)
        .all(|r| num(r, "test_accuracy") >= 0.90);
    assert_eq!(boolean(&v, "g23a"), acc_ok, "{name}: g23a is the premise");
    assert!(!boolean(&v, "g23a"), "{name}: the recorded premise fails");
    assert!(
        int4.iter().any(|r| num(r, "test_accuracy") < 0.90),
        "{name}: the int4 student misses the floor on a family"
    );
    assert!(
        fp32.iter().all(|r| num(r, "test_accuracy") >= 0.90),
        "{name}: the fp32 student does not"
    );
    // G23b: the paired divergence difference does not pass the stage rule.
    let d = num(&v, "paired_jsd_diff");
    let ds = num(&v, "paired_jsd_diff_se");
    let g23b = !(d > 0.0 && d > 2.0 * ds);
    assert_eq!(boolean(&v, "g23b"), g23b, "{name}: g23b is the stage rule");
    assert!(
        boolean(&v, "g23b"),
        "{name}: the int4 student is not measurably worse"
    );
    assert!(
        d.abs() < 2.0 * ds,
        "{name}: the paired difference is inside 2 se"
    );
    // Every family's paired difference agrees with the two students' own columns.
    for (r, (a, b)) in diffs.iter().zip(fp32.iter().zip(&int4)) {
        let row_diff = num(b, "jsd_teacher") - num(a, "jsd_teacher");
        close(name, "family diff", num(r, "mean"), row_diff);
        assert!(
            num(r, "teacher_jsd") > 0.0,
            "{name}: the served teachers are distinguishable in every family"
        );
    }
    // G23c: the served teachers are distinguishable, and the student noise dwarfs them.
    let t = num(&v, "teacher_jsd");
    let ts = num(&v, "teacher_jsd_se");
    let g23c = t > 0.0 && t > 2.0 * ts;
    assert_eq!(boolean(&v, "g23c"), g23c, "{name}: g23c is the signal gate");
    assert!(boolean(&v, "g23c"), "{name}: the 4-bit teachers do move");
    let js: Vec<f64> = v
        .get("jsd_teacher")
        .and_then(Value::as_array)
        .expect("jsd columns")
        .iter()
        .map(|x| x.as_f64().expect("jsd"))
        .collect();
    assert_eq!(js.len(), 2, "{name}: one jsd column per student");
    assert!(
        js.iter().all(|j| *j > 100.0 * t),
        "{name}: student noise is two orders above the teacher signal"
    );
}

#[test]
fn stage_24_student_budget_sweep_replay() {
    // Stage 24 asks whether the null of Stage 23 is a budget artifact: it sweeps the
    // distilled student's Adam budget over {300, 1200} and repeats the paired jsd_teacher
    // comparison. G24a is the premise (a better-trained student sits closer to its teachers),
    // G24b the paired question at the high budget, G24c the requirement that the paired
    // error falls. The recorded reading is that the premise and the sharpening gate FAIL:
    // more steps raise the student's own divergence from the teacher mean, because the
    // student's loss fits sampled labels.
    let name = "preference_distill_sweep.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_SWEEP_ROW")
        .cloned()
        .collect();
    let diffs: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_SWEEP_DIFF")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DISTILL_SWEEP_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let budgets: Vec<f64> = v
        .get("budgets")
        .and_then(Value::as_array)
        .expect("budgets")
        .iter()
        .map(|x| x.as_f64().expect("budget"))
        .collect();
    assert_eq!(budgets, vec![300.0, 1200.0], "{name}: the declared budgets");
    assert_eq!(
        fam.len(),
        12,
        "{name}: one row per family, budget and student"
    );
    assert_eq!(
        diffs.len(),
        6,
        "{name}: one paired difference per family and budget"
    );
    let jsd_rows = |steps: f64| -> Vec<Value> {
        fam.iter()
            .filter(|r| num(r, "student_steps") == steps)
            .cloned()
            .collect()
    };
    let lo = jsd_rows(300.0);
    let hi = jsd_rows(1200.0);
    assert_eq!(
        lo.len(),
        6,
        "{name}: three families and two students at 300"
    );
    assert_eq!(
        hi.len(),
        6,
        "{name}: three families and two students at 1200"
    );
    let jsd_of = |rows: &[Value], student: &str| -> f64 {
        mean_se(
            &rows
                .iter()
                .filter(|r| r.get("student").and_then(Value::as_str) == Some(student))
                .map(|r| num(r, "jsd_teacher"))
                .collect::<Vec<f64>>(),
        )
        .0
    };
    // G24a: the premise fails because the students move away from the mean, not towards it.
    for parent in ["fp32", "int4"] {
        assert!(
            jsd_of(&hi, parent) > jsd_of(&lo, parent),
            "{name}: {parent} student's jsd should rise with the budget"
        );
    }
    let acc_floor = hi.iter().all(|r| num(r, "test_accuracy") >= 0.95);
    let falls = ["fp32", "int4"]
        .iter()
        .all(|p| jsd_of(&hi, p) < jsd_of(&lo, p));
    assert_eq!(boolean(&v, "g24a"), acc_floor && falls, "{name}: g24a");
    assert!(!boolean(&v, "g24a"), "{name}: the recorded premise fails");
    assert!(!acc_floor, "{name}: the high budget misses the 0.95 floor");
    // G24b: the paired difference at the high budget does not pass the stage rule.
    let means: Vec<f64> = v
        .get("paired_jsd_diff")
        .and_then(Value::as_array)
        .expect("paired means")
        .iter()
        .map(|x| x.as_f64().expect("mean"))
        .collect();
    let ses: Vec<f64> = v
        .get("paired_jsd_diff_se")
        .and_then(Value::as_array)
        .expect("paired ses")
        .iter()
        .map(|x| x.as_f64().expect("se"))
        .collect();
    assert_eq!(means.len(), 2, "{name}: two budgets");
    assert_eq!(ses.len(), 2, "{name}: two budgets");
    let g24b = !(means[1] > 0.0 && means[1] > 2.0 * ses[1]);
    assert_eq!(boolean(&v, "g24b"), g24b, "{name}: g24b is the stage rule");
    assert!(
        boolean(&v, "g24b"),
        "{name}: the int4 student is not measurably worse"
    );
    // G24c: the paired error must fall, and it does not.
    let g24c = ses[1] < ses[0] && means[1].abs() < 2.0 * ses[1] && means[0].abs() < 2.0 * ses[0];
    assert_eq!(boolean(&v, "g24c"), g24c, "{name}: g24c");
    assert!(
        !boolean(&v, "g24c"),
        "{name}: the recorded sharpening gate fails"
    );
    assert!(
        ses[1] > ses[0],
        "{name}: the paired error rises with the budget"
    );
    // The paired error is far larger than the served-teacher gap, so the arm has no power
    // at that scale; the verdict and the rows agree on the teacher gap.
    let t = num(&v, "teacher_jsd");
    assert!(t > 0.0, "{name}: the teacher gap is recorded");
    assert!(
        ses[0] > 20.0 * t && ses[1] > 20.0 * t,
        "{name}: the paired error is at least 20x the teacher gap"
    );
    // Every per-family difference row agrees with the verdict's budget index, and the
    // pooled mean is the mean of the three family means (equal row counts).
    for (b, &mean_b) in means.iter().enumerate().take(budgets.len()) {
        let sub: Vec<&Value> = diffs
            .iter()
            .filter(|r| num(r, "budget") as usize == b)
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families at budget {b}");
        assert!(
            sub.iter().all(|r| num(r, "se") > 0.0),
            "{name}: every paired error is positive"
        );
        let fam_mean = sub.iter().map(|r| num(r, "mean")).sum::<f64>() / sub.len() as f64;
        close(name, "pooled mean", mean_b, fam_mean);
    }
}

#[test]
fn stage_25_soft_student_verdicts_replay() {
    // Stage 25 replaces the student's sampled-label loss with a soft target (the teacher mean
    // itself, `LossKind::Soft`). G25a is the premise (the student now tracks the mean), G25b
    // power (the paired error reaches the teacher gap's scale), G25c the question. The recorded
    // reading is that the premise FAILS: 300 steps leave the student ~0.011 nats from the mean,
    // only 1.6x closer than the sampled-label student, and the accuracy floor is missed.
    let name = "preference_soft_distill.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SOFT_DISTILL_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SOFT_DISTILL_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(fam.len(), 6, "{name}: three families and two students");
    let js: Vec<f64> = v
        .get("jsd_teacher")
        .and_then(Value::as_array)
        .expect("soft jsd")
        .iter()
        .map(|x| x.as_f64().expect("jsd"))
        .collect();
    let lab: Vec<f64> = v
        .get("jsd_teacher_labeled")
        .and_then(Value::as_array)
        .expect("labelled jsd")
        .iter()
        .map(|x| x.as_f64().expect("jsd"))
        .collect();
    let acc: Vec<f64> = v
        .get("test_accuracy")
        .and_then(Value::as_array)
        .expect("accuracy")
        .iter()
        .map(|x| x.as_f64().expect("acc"))
        .collect();
    assert_eq!(js.len(), 2, "{name}: two students");
    assert_eq!(lab.len(), 2, "{name}: two students");
    // The soft objective is closer than the sampled one, but not by the declared 10x.
    for i in 0..2 {
        assert!(
            js[i] < lab[i],
            "{name}: soft student {i} is closer than the labelled one"
        );
        assert!(
            js[i] > 0.1 * lab[i],
            "{name}: soft student {i} misses the 10x premise"
        );
    }
    let floor = acc.iter().all(|a| *a >= 0.90);
    let ten_x = (0..2).all(|i| js[i] <= 0.1 * lab[i]) && floor;
    assert_eq!(boolean(&v, "g25a"), ten_x, "{name}: g25a");
    assert!(!boolean(&v, "g25a"), "{name}: the recorded premise fails");
    assert!(!floor, "{name}: the accuracy floor is missed");
    // The paired error is far from the teacher gap, so G25b fails; the difference itself is
    // inside 2 se, so G25c passes. Both were scored before the void clause was applied.
    let d = num(&v, "paired_jsd_diff");
    let se = num(&v, "paired_jsd_diff_se");
    let t = num(&v, "teacher_jsd");
    assert_eq!(boolean(&v, "g25b"), se <= 3.0 * t, "{name}: g25b");
    assert!(
        !boolean(&v, "g25b"),
        "{name}: the error does not reach the gap's scale"
    );
    assert_eq!(boolean(&v, "g25c"), d.abs() < 2.0 * se, "{name}: g25c");
    assert!(
        boolean(&v, "g25c"),
        "{name}: no paired difference outside 2 se"
    );
    assert!(
        !boolean(&v, "g25b_void"),
        "{name}: the void flag stays false"
    );
    // Per-family rows agree with the verdict's per-student means.
    for (i, label) in ["fp32", "int4"].iter().enumerate() {
        let rows_i: Vec<&Value> = fam
            .iter()
            .filter(|r| r.get("student").and_then(Value::as_str) == Some(label))
            .collect();
        assert_eq!(rows_i.len(), 3, "{name}: three families for {label}");
        let m = rows_i.iter().map(|r| num(r, "jsd_teacher")).sum::<f64>() / 3.0;
        close(name, "soft jsd mean", js[i], m);
        let a = rows_i.iter().map(|r| num(r, "test_accuracy")).sum::<f64>() / 3.0;
        close(name, "soft accuracy mean", acc[i], a);
        assert_eq!(
            rows_i
                .iter()
                .map(|r| num(r, "fit_draws"))
                .collect::<Vec<f64>>(),
            vec![1.0, 1.0, 1.0],
            "{name}: one row per fit item"
        );
    }
}

#[test]
fn stage_26_soft_budget_verdicts_replay() {
    // Stage 26 sweeps the soft student's Adam budget over {300, 1200, 4000}. G26a is the
    // premise (the student reaches its own optimum), G26b power, G26c the question, and the
    // declared void clause says G26b/G26c are recorded VOID and unscored when G26a fails.
    // The recorded reading is that the premise FAILS: 13x the budget moves the divergence
    // nowhere (0.011 -> 0.012 -> 0.011), so the student family has a floor near 0.01 nats.
    let name = "preference_soft_sweep.ndjson";
    let all = rows(name);
    let fam: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SOFT_SWEEP_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SOFT_SWEEP_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    let budgets: Vec<f64> = v
        .get("budgets")
        .and_then(Value::as_array)
        .expect("budgets")
        .iter()
        .map(|x| x.as_f64().expect("budget"))
        .collect();
    assert_eq!(
        budgets,
        vec![300.0, 1200.0, 4000.0],
        "{name}: the declared budgets"
    );
    assert_eq!(
        fam.len(),
        18,
        "{name}: one row per family, budget and student"
    );
    let stored_js: Vec<Vec<f64>> = v
        .get("jsd_teacher")
        .and_then(Value::as_array)
        .expect("jsd")
        .iter()
        .map(|b| {
            b.as_array()
                .expect("budget row")
                .iter()
                .map(|x| x.as_f64().expect("jsd"))
                .collect()
        })
        .collect();
    let stored_acc: Vec<Vec<f64>> = v
        .get("test_accuracy")
        .and_then(Value::as_array)
        .expect("accuracy")
        .iter()
        .map(|b| {
            b.as_array()
                .expect("budget row")
                .iter()
                .map(|x| x.as_f64().expect("acc"))
                .collect()
        })
        .collect();
    assert_eq!(stored_js.len(), 3, "{name}: three budgets");
    assert_eq!(stored_js[0].len(), 2, "{name}: two students");
    let cell = |b: usize, label: &str, key: &str| -> f64 {
        let rs: Vec<f64> = fam
            .iter()
            .filter(|r| {
                num(r, "student_steps") == budgets[b]
                    && r.get("student").and_then(Value::as_str) == Some(label)
            })
            .map(|r| num(r, key))
            .collect();
        assert_eq!(
            rs.len(),
            3,
            "{name}: three families at budget {b} for {label}"
        );
        rs.iter().sum::<f64>() / 3.0
    };
    for (i, label) in ["fp32", "int4"].iter().enumerate() {
        for b in 0..budgets.len() {
            close(
                name,
                "soft jsd",
                stored_js[b][i],
                cell(b, label, "jsd_teacher"),
            );
            close(
                name,
                "soft accuracy",
                stored_acc[b][i],
                cell(b, label, "test_accuracy"),
            );
        }
    }
    // G26a: the floor and the monotone fall both fail.
    let hi = budgets.len() - 1;
    let floor =
        (0..2).all(|i| stored_js[hi][i] <= 1e-3) && stored_acc[hi].iter().all(|a| *a >= 0.90);
    let falls = (0..2).all(|i| (1..budgets.len()).all(|b| stored_js[b][i] < stored_js[b - 1][i]));
    assert_eq!(boolean(&v, "g26a"), floor && falls, "{name}: g26a");
    assert!(!boolean(&v, "g26a"), "{name}: the recorded premise fails");
    // Neither student's divergence falls, and the gap to 1e-3 is two orders of magnitude.
    for (i, &js_i) in stored_js[hi].iter().enumerate() {
        assert!(
            js_i > 1e-3,
            "{name}: student {i} never reaches the 1e-3 floor"
        );
    }
    // The void clause: G26b and G26c are void exactly when the premise fails, and they are
    // unscored (their flags stay false).
    assert!(boolean(&v, "void"), "{name}: the stage is void");
    assert_eq!(
        boolean(&v, "g26b_void"),
        boolean(&v, "void"),
        "{name}: g26b void flag"
    );
    assert_eq!(
        boolean(&v, "g26c_void"),
        boolean(&v, "void"),
        "{name}: g26c void flag"
    );
    assert!(!boolean(&v, "g26b"), "{name}: a void gate is not scored");
    assert!(!boolean(&v, "g26c"), "{name}: a void gate is not scored");
    // The reported error, for the record, is still far above the teacher gap at the top budget.
    let ses: Vec<f64> = v
        .get("paired_jsd_diff_se")
        .and_then(Value::as_array)
        .expect("paired ses")
        .iter()
        .map(|x| x.as_f64().expect("se"))
        .collect();
    assert_eq!(ses.len(), 3, "{name}: one error per budget");
    assert!(
        ses[hi] > 3.0 * num(&v, "teacher_jsd"),
        "{name}: the error stays above the gap's scale"
    );
}

#[test]
fn stage_27_learned_codebook_verdicts_replay() {
    // Stage 27 serves the members through a learned codebook: 16 unit codewords of 32 weights,
    // one index + one f32 radius per block, codeword table shared. G27a is the cost premise
    // (the codebook must be materially cheaper than int4), G27b the served question (paired
    // per-item logit-map loss), G27c the accuracy check. The recorded reading is that all
    // three pass but the arm is weak: the codebook's relative error is 0.90 against int4's
    // 0.03, while the paired difference is inside 2 se because the arm's map is near uniform.
    let name = "preference_codebook.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_CODEBOOK_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_CODEBOOK_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 6, "{name}: three families and two cells");
    assert_eq!(num(&v, "codebook_bits"), 4.0, "{name}: 16 codewords");
    assert_eq!(
        num(&v, "codebook_block"),
        32.0,
        "{name}: int4's block, for a like-for-like split"
    );
    let bpv: Vec<f64> = v
        .get("bits_per_value")
        .and_then(Value::as_array)
        .expect("bits per value")
        .iter()
        .map(|x| x.as_f64().expect("bits"))
        .collect();
    assert_eq!(bpv.len(), 2, "{name}: int4 then cb4");
    // The premise: at least 40% cheaper per served parameter.
    assert!(bpv[1] <= 0.6 * bpv[0], "{name}: {} vs {}", bpv[1], bpv[0]);
    assert!(boolean(&v, "g27a"), "{name}: the cost premise passes");
    // The codebook really does reconstruct far worse, so the passes are about power.
    let rel: Vec<f64> = v
        .get("quant_rel_err")
        .and_then(Value::as_array)
        .expect("rel err")
        .iter()
        .map(|x| x.as_f64().expect("rel"))
        .collect();
    assert_eq!(rel.len(), 2, "{name}: int4 then cb4");
    assert!(
        rel[1] > 10.0 * rel[0],
        "{name}: cb4 rel {} vs int4 {}",
        rel[1],
        rel[0]
    );
    // G27b: the paired difference does not pass the stage rule.
    let d = num(&v, "paired_nll_diff");
    let se = num(&v, "paired_nll_diff_se");
    assert_eq!(
        boolean(&v, "g27b"),
        !(d > 0.0 && d > 2.0 * se),
        "{name}: g27b"
    );
    assert!(
        boolean(&v, "g27b"),
        "{name}: the codebook is not measurably worse"
    );
    // The recorded reason: the arm's own loss is at the uniform floor, so it has no power.
    let hold: Vec<f64> = v
        .get("cont_holdout_nll")
        .and_then(Value::as_array)
        .expect("holdout nll")
        .iter()
        .map(|x| x.as_f64().expect("nll"))
        .collect();
    let uniform = num(&v, "uniform_nll");
    for (i, nll) in hold.iter().enumerate() {
        assert!(
            *nll > uniform - 0.01,
            "{name}: cell {i} holdout {nll} sits at the uniform floor {uniform}"
        );
    }
    // G27c is vacuous: both cells are at 1.0000 on the fit rows.
    let acc: Vec<f64> = v
        .get("member_accuracy")
        .and_then(Value::as_array)
        .expect("accuracy")
        .iter()
        .map(|x| x.as_f64().expect("acc"))
        .collect();
    assert_eq!(acc, vec![1.0, 1.0], "{name}: both cells at 1.0000");
    assert!(
        boolean(&v, "g27c"),
        "{name}: g27c passes only in that weak sense"
    );
    assert!(!boolean(&v, "void"), "{name}: the stage is not void");
    // Per-family rows agree with the verdict, and the pairing is the Stage 21 plan.
    for (i, label) in ["int4", "cb4"].iter().enumerate() {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(label))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let bpv_mean = sub.iter().map(|r| num(r, "bits_per_value")).sum::<f64>() / 3.0;
        close(name, "bits per value", bpv[i], bpv_mean);
        let rel_mean = sub.iter().map(|r| num(r, "quant_rel_err")).sum::<f64>() / 3.0;
        close(name, "rel err", rel[i], rel_mean);
        assert!(
            sub.iter().all(|r| num(r, "scored_items") == 2880.0),
            "{name}: every family scores the same 2880 items"
        );
    }
}

#[test]
fn stage_28_damage_ladder_verdicts_replay() {
    // Stage 28 serves damaged weights of known severity on one shared plan, to ask whether the
    // served preference arm can see damage at all. G28a is the power gate, G28b the ladder
    // order, G28c the 2-bit resolution; the declared void clause makes the last two void when
    // the power gate fails. The recorded reading is that G28a FAILS: the swap cell, at 1.41
    // relative distance from the trained vector, is 0.010 nats BETTER than fp32.
    let name = "preference_damage.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DAMAGE_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_DAMAGE_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 15, "{name}: three families and five cells");
    let labels: Vec<String> = v
        .get("cells")
        .and_then(Value::as_array)
        .expect("cells")
        .iter()
        .map(|x| x.as_str().expect("label").to_string())
        .collect();
    assert_eq!(
        labels,
        vec!["fp32", "int8", "int4", "int2", "swap"],
        "{name}: the declared ladder"
    );
    let read = |key: &str| -> Vec<f64> {
        v.get(key)
            .and_then(Value::as_array)
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    };
    let rel = read("quant_rel_err");
    let loss = read("mean_logit_item_loss");
    let diff = read("paired_loss_diff");
    let se = read("paired_loss_se");
    assert_eq!(rel.len(), 5, "{name}: five cells");
    // The served distances really do grow: 0 < int8 < int4 < int2 < swap.
    assert_eq!(rel[0], 0.0, "{name}: the reference is unquantized");
    assert!(
        rel[1] < rel[2] && rel[2] < rel[3] && rel[3] < rel[4],
        "{name}: {:?}",
        rel
    );
    assert!(
        rel[4] > 1.0,
        "{name}: the swap is farther than a 2-bit grid: {}",
        rel[4]
    );
    // The arm still does not order the damage: the worst-reconstructed cell scores best.
    assert!(
        loss[4] < loss[0],
        "{name}: swap loss {} vs fp32 {}",
        loss[4],
        loss[0]
    );
    assert!(
        diff[4] < 0.0 && diff[4] < -2.0 * se[4],
        "{name}: the swap improves at >2 se"
    );
    // G28a is the stage rule on the swap, so it fails; the later gates are void and unscored.
    assert_eq!(
        boolean(&v, "g28a"),
        diff[4] > 0.0 && diff[4] > 2.0 * se[4],
        "{name}: g28a is the stage rule"
    );
    assert!(
        !boolean(&v, "g28a"),
        "{name}: the recorded power gate fails"
    );
    assert_eq!(
        boolean(&v, "g28b_void"),
        !boolean(&v, "g28a"),
        "{name}: g28b void flag"
    );
    assert_eq!(
        boolean(&v, "g28c_void"),
        !boolean(&v, "g28a"),
        "{name}: g28c void flag"
    );
    assert!(!boolean(&v, "g28b"), "{name}: a void gate is unscored");
    assert!(!boolean(&v, "g28c"), "{name}: a void gate is unscored");
    // The 2-bit cell is inside 2 se, which is the resolution limit the stage reports.
    assert!(diff[3] < 2.0 * se[3], "{name}: int2 is invisible at 2 se");
    // Per-family rows agree with the verdict.
    for (i, label) in labels.iter().enumerate() {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(label.as_str()))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let rel_mean = sub.iter().map(|r| num(r, "quant_rel_err")).sum::<f64>() / 3.0;
        close(name, "rel err", rel[i], rel_mean);
        let loss_mean = sub
            .iter()
            .map(|r| num(r, "mean_logit_item_loss"))
            .sum::<f64>()
            / 3.0;
        close(name, "loss", loss[i], loss_mean);
        assert!(
            sub.iter().all(|r| num(r, "scored_items") == 2880.0),
            "{name}: every family scores 2880 items"
        );
    }
}

#[test]
fn stage_29_frozen_map_verdicts_replay() {
    // Stage 29 repeats the ladder under ONE map, fit on the fp32 fit items and frozen, so the
    // loss is a function of the served logits only. G29a is the power gate, G29b the ladder,
    // G29c the int4 revision; the void clause voids the last two when the power gate fails.
    // The recorded reading is that G29a FAILS again: the swap cell is still better by 0.0034
    // nats, so the confound is in the item plan, not the map.
    let name = "preference_frozen.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_FROZEN_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_FROZEN_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 15, "{name}: three families and five cells");
    let read = |key: &str| -> Vec<f64> {
        v.get(key)
            .and_then(Value::as_array)
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    };
    let loss = read("mean_frozen_loss");
    let diff = read("paired_loss_diff");
    let se = read("paired_loss_se");
    assert_eq!(loss.len(), 5, "{name}: five cells");
    assert_eq!(diff[0], 0.0, "{name}: the reference difference is zero");
    // The frozen map cannot rescue the swap: it is still measurably better.
    assert!(diff[4] < 0.0, "{name}: swap diff {}", diff[4]);
    assert!(diff[4] < -2.0 * se[4], "{name}: the swap improves at >2 se");
    assert_eq!(
        boolean(&v, "g29a"),
        diff[4] > 0.0 && diff[4] > 2.0 * se[4],
        "{name}: g29a is the stage rule"
    );
    assert!(
        !boolean(&v, "g29a"),
        "{name}: the recorded power gate fails"
    );
    assert!(boolean(&v, "g29b_void"), "{name}: g29b is void");
    assert!(boolean(&v, "g29c_void"), "{name}: g29c is void");
    assert!(!boolean(&v, "g29b"), "{name}: a void gate is unscored");
    assert!(!boolean(&v, "g29c"), "{name}: a void gate is unscored");
    // int4 is inside 2 se of fp32 on the frozen map, which is the reading the campaign keeps.
    assert!(
        diff[2].abs() < 2.0 * se[2],
        "{name}: int4 stays inside 2 se"
    );
    // Every row is aligned, and the per-family rows agree with the verdict.
    for r in &cells {
        assert!(boolean(r, "aligned"), "{name}: aligned item sets");
        assert_eq!(
            num(r, "scored_items"),
            2880.0,
            "{name}: 2880 items per family"
        );
    }
    for (i, label) in ["fp32", "int8", "int4", "int2", "swap"].iter().enumerate() {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(label))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let loss_mean = sub.iter().map(|r| num(r, "mean_frozen_loss")).sum::<f64>() / 3.0;
        close(name, "frozen loss", loss[i], loss_mean);
    }
}

#[test]
fn stage_30_external_label_verdicts_replay() {
    // Stage 30 fixes the label by the row's true class, so no served cell draws its own
    // label. G30a is the power gate, G30b the ladder, G30c the int4 question; the void
    // clause voids the last two when the power gate fails. The recorded reading is that
    // G30a FAILS at exactly zero: every judge scores every candidate, so the item set is
    // closed under a swap of the member index and the paired order does not line the
    // matched items up. `int2` damage IS visible on this arm.
    let name = "preference_external.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_EXTERNAL_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_EXTERNAL_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 15, "{name}: three families and five cells");
    let read = |key: &str| -> Vec<f64> {
        v.get(key)
            .and_then(Value::as_array)
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    };
    let loss = read("mean_external_loss");
    let diff = read("paired_loss_diff");
    let se = read("paired_loss_se");
    assert_eq!(loss.len(), 5, "{name}: five cells");
    assert_eq!(diff[0], 0.0, "{name}: the reference difference is zero");
    // The swap cannot be detected: the difference is zero to round-off.
    assert!(diff[4].abs() < 1e-12, "{name}: swap diff {}", diff[4]);
    assert_eq!(
        boolean(&v, "g30a"),
        diff[4] > 0.0 && diff[4] > 2.0 * se[4],
        "{name}: g30a is the stage rule"
    );
    assert!(
        !boolean(&v, "g30a"),
        "{name}: the recorded power gate fails"
    );
    assert!(boolean(&v, "g30b_void"), "{name}: g30b is void");
    assert!(boolean(&v, "g30c_void"), "{name}: g30c is void");
    assert!(!boolean(&v, "g30b"), "{name}: a void gate is unscored");
    assert!(!boolean(&v, "g30c"), "{name}: a void gate is unscored");
    // The quantization damage IS seen on this arm, unlike the split-row plan.
    assert!(diff[3] > 2.0 * se[3], "{name}: int2 is visible at 2 se");
    assert!(
        diff[2].abs() < 2.0 * se[2],
        "{name}: int4 stays inside 2 se"
    );
    // Every row is aligned, and the per-family rows agree with the verdict.
    for r in &cells {
        assert!(boolean(r, "aligned"), "{name}: aligned item sets");
        assert_eq!(
            num(r, "scored_items"),
            360.0,
            "{name}: 360 items per family"
        );
    }
    for (i, label) in ["fp32", "int8", "int4", "int2", "swap"].iter().enumerate() {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(*label))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let loss_mean = sub
            .iter()
            .map(|r| num(r, "mean_external_loss"))
            .sum::<f64>()
            / 3.0;
        close(name, "external loss", loss[i], loss_mean);
    }
}

#[test]
fn stage_31_served_set_verdicts_replay() {
    // Stage 31 keeps Stage 30's external label and adds a power control that changes the
    // served SET (`weak`: the same seeds, ten Adam steps) instead of permuting it. The
    // recorded reading is that G31a FAILS at 1.35 se: a ten-step model is not detectable on
    // this arm, while 2-bit quantization is. `swap` is exactly zero and carries no gate.
    let name = "preference_served_set.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SERVED_SET_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_SERVED_SET_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 18, "{name}: three families and six cells");
    let read = |key: &str| -> Vec<f64> {
        v.get(key)
            .and_then(Value::as_array)
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    };
    let loss = read("mean_weak_loss");
    let diff = read("paired_loss_diff");
    let se = read("paired_loss_se");
    assert_eq!(loss.len(), 6, "{name}: six cells");
    assert_eq!(diff[0], 0.0, "{name}: the reference difference is zero");
    assert_eq!(
        num(&v, "swapped_items"),
        1080.0,
        "{name}: 1080 paired items"
    );
    // The swap is zero by construction and is not a gate.
    assert!(diff[5].abs() < 1e-12, "{name}: swap diff {}", diff[5]);
    // G31a is the stage rule on the weak cell, and it fails below 2 se.
    assert_eq!(
        boolean(&v, "g31a"),
        diff[4] > 0.0 && diff[4] > 2.0 * se[4],
        "{name}: g31a is the stage rule"
    );
    assert!(
        !boolean(&v, "g31a"),
        "{name}: the recorded power gate fails"
    );
    assert!(
        diff[4] > 0.0 && diff[4] < 2.0 * se[4],
        "{name}: weak is positive but under 2 se"
    );
    assert!(boolean(&v, "g31b_void"), "{name}: g31b is void");
    assert!(boolean(&v, "g31c_void"), "{name}: g31c is void");
    assert!(!boolean(&v, "g31b"), "{name}: a void gate is unscored");
    assert!(!boolean(&v, "g31c"), "{name}: a void gate is unscored");
    // The arm does see 2-bit damage on this plan; that reading stands.
    assert!(diff[3] > 2.0 * se[3], "{name}: int2 is visible at 2 se");
    for r in &cells {
        assert!(boolean(r, "aligned"), "{name}: aligned item sets");
        assert_eq!(
            num(r, "scored_items"),
            360.0,
            "{name}: 360 items per family"
        );
        let is_weak = boolean(r, "weak");
        assert_eq!(
            num(r, "weak_steps") == 10.0,
            is_weak,
            "{name}: only the weak cell carries the budget"
        );
    }
    for (i, label) in ["fp32", "int8", "int4", "int2", "weak", "swap"]
        .iter()
        .enumerate()
    {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(*label))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let loss_mean = sub.iter().map(|r| num(r, "mean_weak_loss")).sum::<f64>() / 3.0;
        close(name, "weak loss", loss[i], loss_mean);
    }
}

#[test]
fn stage_32_anchor_verdicts_replay() {
    // Stage 32 measured the arm's power with one control far from the trained vector: an
    // untrained member set. The recorded verdict is that the arm responds (43.5 se) and that
    // int4 stays under the rule, so every earlier int4 null is bounded, not untested.
    let name = "preference_anchor.ndjson";
    let all = rows(name);
    let cells: Vec<Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_ANCHOR_ROW")
        .cloned()
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "PREF_ANCHOR_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(cells.len(), 6, "{name}: three families, two cells");
    let read = |key: &str| -> Vec<f64> {
        v.get(key)
            .and_then(Value::as_array)
            .expect("array")
            .iter()
            .map(|x| x.as_f64().expect("number"))
            .collect()
    };
    let loss = read("mean_anchor_loss");
    let diff = read("paired_loss_diff");
    let se = read("paired_loss_se");
    assert_eq!(loss.len(), 7, "{name}: seven cells recorded");
    assert_eq!(num(&v, "scored_items"), 1080.0, "{name}: 1080 paired items");
    assert!(!boolean(&v, "void"), "{name}: the premise held");
    // G32a is the stage rule on the anchor cell, and it passes.
    assert_eq!(
        boolean(&v, "g32a"),
        diff[6] > 0.0 && diff[6] > 2.0 * se[6],
        "{name}: g32a is the stage rule"
    );
    assert!(boolean(&v, "g32a"), "{name}: the power gate passes");
    assert!(
        diff[6] > 40.0 * se[6],
        "{name}: the anchor is far outside noise"
    );
    // The ladder and the serving null are scored, because the premise held.
    assert!(boolean(&v, "g32b"), "{name}: the ladder holds");
    assert!(boolean(&v, "g32c"), "{name}: int4 stays under the rule");
    assert!(!boolean(&v, "g32b_void"), "{name}: g32b is scored");
    assert!(!boolean(&v, "g32c_void"), "{name}: g32c is scored");
    assert!(
        diff[1] <= diff[2] && diff[2] <= diff[3],
        "{name}: int8 <= int4 <= int2"
    );
    assert!(diff[4] <= diff[6], "{name}: weak <= random");
    assert!(diff[2] < 2.0 * se[2], "{name}: int4 is inside 2 se");
    for r in &cells {
        assert!(boolean(r, "aligned"), "{name}: aligned item sets");
        assert_eq!(
            num(r, "scored_items"),
            360.0,
            "{name}: 360 items per family"
        );
        let anchor = boolean(r, "anchor");
        assert_eq!(
            num(r, "anchor_steps") == 0.0,
            anchor,
            "{name}: only the anchor carries zero steps"
        );
    }
    // Each family sees the anchor rise, and the means agree with the verdict row.
    for (i, label) in ["fp32", "random"].iter().enumerate() {
        let sub: Vec<&Value> = cells
            .iter()
            .filter(|r| r.get("cell").and_then(Value::as_str) == Some(*label))
            .collect();
        assert_eq!(sub.len(), 3, "{name}: three families for {label}");
        let m = sub.iter().map(|r| num(r, "mean_anchor_loss")).sum::<f64>() / 3.0;
        close(name, "anchor loss", loss[if i == 0 { 0 } else { 6 }], m);
    }
    for f in [101.0, 202.0, 303.0] {
        let get = |cell: &str| -> f64 {
            cells
                .iter()
                .find(|r| {
                    num(r, "family") == f && r.get("cell").and_then(Value::as_str) == Some(cell)
                })
                .map(|r| num(r, "mean_anchor_loss"))
                .expect("cell row")
        };
        assert!(
            get("random") > get("fp32"),
            "{name}: family {f} does not see the anchor"
        );
    }
}

#[test]
fn stage_33_site_width_is_void() {
    // Stage 33 declared a void clause for a base with no fit headroom. The 12-step base
    // classifies every fit row at all three widths, so the stage is void and unscored.
    let name = "stage33_site_width.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_ROW").collect();
    let verdicts: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_VERDICT").collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    assert_eq!(
        cells.len(),
        27,
        "{name}: three widths x three sites x three families"
    );
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 33.0, "{name}: stage 33");
    assert_eq!(num(&v, "base_steps"), 12.0, "{name}: the Stage 0 base");
    assert!(
        boolean(&v, "all_void"),
        "{name}: the void clause fired at every width"
    );
    for w in [32.0, 64.0, 128.0] {
        let sub: Vec<&&Value> = cells.iter().filter(|r| num(r, "width") == w).collect();
        assert_eq!(sub.len(), 9, "{name}: nine cells at h={w}");
        for r in &sub {
            assert_eq!(
                num(r, "base_fit_acc"),
                1.0,
                "{name}: h={w} base has no headroom"
            );
        }
        // The readout arm's three members depend on the base, not on the seed.
        for r in cells.iter().filter(|r| {
            num(r, "width") == w && r.get("site").and_then(Value::as_str) == Some("readout")
        }) {
            assert_eq!(
                num(r, "pairwise_tv"),
                0.0,
                "{name}: h={w} readout members are identical"
            );
        }
        // The verdict row marks this width void and void at every gate.
        let void_at = v
            .get("void")
            .and_then(Value::as_array)
            .expect("void array")
            .iter()
            .find(|e| num(e, "width") == w)
            .expect("width entry");
        assert!(boolean(void_at, "void"), "{name}: h={w} is void");
        for key in ["a", "b", "c"] {
            let gate = v
                .get(key)
                .and_then(Value::as_array)
                .expect("gate array")
                .iter()
                .find(|e| num(e, "width") == w)
                .expect("gate entry");
            assert_eq!(
                gate.get("verdict").and_then(Value::as_str),
                Some("VOID"),
                "{name}: h={w} {key} is void"
            );
        }
    }
}

#[test]
fn stage_34_site_weak_verdicts_replay() {
    // Stage 34 ran Stage 33's three gates on the 2-step base, where the base does leave
    // headroom. The first-layer site passes at every width; the readout site does not
    // substitute at 32 or 64; the site1 arm keeps its diversity everywhere.
    let name = "stage34_site_weak.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_WEAK_ROW").collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_WEAK_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    assert_eq!(
        cells.len(),
        27,
        "{name}: three widths x three sites x three families"
    );
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 34.0, "{name}: stage 34");
    assert_eq!(num(&v, "base_steps"), 2.0, "{name}: the weak base");
    assert!(
        !boolean(&v, "all_void"),
        "{name}: at least one width is scored"
    );
    let tol = num(&v, "tol");
    let gate = |key: &str, w: f64| -> Value {
        v.get(key)
            .and_then(Value::as_array)
            .expect("gate array")
            .iter()
            .find(|e| num(e, "width") == w)
            .expect("gate entry")
            .clone()
    };
    let nll_at = |w: f64, site: &str, f: f64| -> f64 {
        cells
            .iter()
            .find(|r| {
                num(r, "width") == w
                    && r.get("site").and_then(Value::as_str) == Some(site)
                    && num(r, "family") == f
            })
            .map(|r| num(r, "ens_nll"))
            .expect("cell row")
    };
    for w in [32.0, 64.0, 128.0] {
        let sub: Vec<&&Value> = cells.iter().filter(|r| num(r, "width") == w).collect();
        assert_eq!(sub.len(), 9, "{name}: nine cells at h={w}");
        for r in &sub {
            assert!(
                num(r, "base_fit_acc") < 1.0,
                "{name}: h={w} base must leave headroom to be scored"
            );
        }
        let da: Vec<f64> = [101.0, 202.0, 303.0]
            .iter()
            .map(|&f| nll_at(w, "site1", f) - nll_at(w, "full", f))
            .collect();
        let db: Vec<f64> = [101.0, 202.0, 303.0]
            .iter()
            .map(|&f| nll_at(w, "readout", f) - nll_at(w, "full", f))
            .collect();
        let (ma, sa) = mean_se(&da);
        let (mb, sb) = mean_se(&db);
        let ga = gate("a", w);
        let gb = gate("b", w);
        close(name, &format!("h={w} site1-full"), num(&ga, "diff"), ma);
        close(name, &format!("h={w} readout-full"), num(&gb, "diff"), mb);
        assert!(
            (num(&ga, "se") - sa).abs() <= 1e-9,
            "{name}: h={w} site1 se"
        );
        assert!(
            (num(&gb, "se") - sb).abs() <= 1e-9,
            "{name}: h={w} readout se"
        );
        // Both capacity gates are the predeclared tolerance, and the verdict follows it.
        for (g, d) in [(&ga, ma), (&gb, mb)] {
            let want = if d <= tol { "PASS" } else { "FAIL" };
            assert_eq!(
                g.get("verdict").and_then(Value::as_str),
                Some(want),
                "{name}: h={w} verdict does not follow the tolerance"
            );
        }
        assert_eq!(
            ga.get("verdict").and_then(Value::as_str),
            Some("PASS"),
            "{name}: the first-layer site is enough at h={w}"
        );
        // G34c: the site1 TV must be at least the full-fit TV in every family.
        let tv = |site: &str, f: f64| -> f64 {
            cells
                .iter()
                .find(|r| {
                    num(r, "width") == w
                        && r.get("site").and_then(Value::as_str) == Some(site)
                        && num(r, "family") == f
                })
                .map(|r| num(r, "pairwise_tv"))
                .expect("cell row")
        };
        let pairs = gate("c", w);
        let recorded = pairs.get("pairs").and_then(Value::as_array).expect("pairs");
        for (i, &f) in [101.0, 202.0, 303.0].iter().enumerate() {
            let pair = recorded[i].as_array().expect("pair");
            close(
                name,
                "site1 TV",
                pair[0].as_f64().expect("f64"),
                tv("site1", f),
            );
            close(
                name,
                "full TV",
                pair[1].as_f64().expect("f64"),
                tv("full", f),
            );
            assert!(
                tv("site1", f) >= tv("full", f),
                "{name}: h={w} family {f} TV"
            );
        }
        assert_eq!(
            pairs.get("verdict").and_then(Value::as_str),
            Some("PASS"),
            "{name}: diversity holds at h={w}"
        );
    }
    // The recorded readout results: it substitutes only at 128.
    let rb: Vec<String> = [32.0, 64.0, 128.0]
        .iter()
        .map(|&w| {
            gate("b", w)
                .get("verdict")
                .and_then(Value::as_str)
                .expect("verdict")
                .to_string()
        })
        .collect();
    assert_eq!(
        rb,
        vec!["FAIL", "FAIL", "PASS"],
        "{name}: readout-site verdicts"
    );
}

#[test]
fn stage_35_site_strong_is_void() {
    // Stage 35 ran the same three gates at h = 192/256 on the deployed 300-step base over
    // all 240 fit rows. The declared void clause fired at both widths, so the log must hold
    // one base-only row per width and no scored cell.
    let name = "stage35_site_strong.ndjson";
    let all = rows(name);
    let base: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_STRONG_BASE_ROW")
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_STRONG_VERDICT")
        .collect();
    assert!(
        all.iter().all(|r| kind(r) != "SITE_STRONG_ROW"),
        "{name}: no scored cell in a void stage"
    );
    assert_eq!(base.len(), 2, "{name}: one base row per width");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 35.0, "{name}: stage 35");
    assert_eq!(num(&v, "base_steps"), 300.0, "{name}: the deployed base");
    assert_eq!(
        num(&v, "base_rows"),
        240.0,
        "{name}: the base trains on every fit row"
    );
    assert!(
        boolean(&v, "all_void"),
        "{name}: both declared widths are void"
    );
    for w in [192.0, 256.0] {
        let row = base
            .iter()
            .find(|r| num(r, "width") == w)
            .unwrap_or_else(|| panic!("{name}: base row at h={w}"));
        assert_eq!(num(row, "base_steps"), 300.0, "{name}: h={w} base budget");
        assert!(
            num(row, "base_fit_acc") >= 1.0,
            "{name}: h={w} void requires the base to fit every row"
        );
        for key in ["a", "b", "c"] {
            let g = v
                .get(key)
                .and_then(Value::as_array)
                .expect("gate array")
                .iter()
                .find(|e| num(e, "width") == w)
                .expect("gate entry")
                .clone();
            assert_eq!(
                g.get("verdict").and_then(Value::as_str),
                Some("VOID"),
                "{name}: h={w} {key} must be void"
            );
        }
    }
}

#[test]
fn stage_36_site_half_base_verdicts_replay() {
    // Stage 36 kept the deployed 300-step budget but gave the base only 120 of the 240 rows,
    // so the base leaves headroom. Every gate passes at h = 192/256 and both differences are
    // negative: the first-layer site and a refit readout both beat the full-fit arm.
    let name = "stage36_site_half_base.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_HALF_ROW").collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_HALF_VERDICT")
        .collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    assert_eq!(
        cells.len(),
        18,
        "{name}: two widths x three sites x three families"
    );
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 36.0, "{name}: stage 36");
    assert_eq!(
        num(&v, "base_steps"),
        300.0,
        "{name}: the deployed base budget"
    );
    assert_eq!(
        num(&v, "base_rows"),
        120.0,
        "{name}: the base sees a stratified half"
    );
    assert_eq!(
        num(&v, "fit_rows"),
        240.0,
        "{name}: the members fit every train row"
    );
    assert!(!boolean(&v, "all_void"), "{name}: both widths are scored");
    let tol = num(&v, "tol");
    let gate = |key: &str, w: f64| -> Value {
        v.get(key)
            .and_then(Value::as_array)
            .expect("gate array")
            .iter()
            .find(|e| num(e, "width") == w)
            .expect("gate entry")
            .clone()
    };
    let cell = |w: f64, site: &str, f: f64| -> &Value {
        cells
            .iter()
            .find(|r| {
                num(r, "width") == w
                    && r.get("site").and_then(Value::as_str) == Some(site)
                    && num(r, "family") == f
            })
            .copied()
            .unwrap_or_else(|| panic!("{name}: cell h={w} {site} f={f}"))
    };
    for w in [192.0, 256.0] {
        let sub: Vec<&&Value> = cells.iter().filter(|r| num(r, "width") == w).collect();
        assert_eq!(sub.len(), 9, "{name}: nine cells at h={w}");
        for r in &sub {
            assert!(
                num(r, "base_fit_acc") < 1.0,
                "{name}: h={w} the base must leave headroom"
            );
            assert_eq!(num(r, "base_rows"), 120.0, "{name}: h={w} base rows");
            assert_eq!(num(r, "fit_rows"), 240.0, "{name}: h={w} fit rows");
        }
        let (ma, sa) = mean_se(
            &[101.0, 202.0, 303.0]
                .iter()
                .map(|&f| num(cell(w, "site1", f), "ens_nll") - num(cell(w, "full", f), "ens_nll"))
                .collect::<Vec<f64>>(),
        );
        let (mb, sb) = mean_se(
            &[101.0, 202.0, 303.0]
                .iter()
                .map(|&f| {
                    num(cell(w, "readout", f), "ens_nll") - num(cell(w, "full", f), "ens_nll")
                })
                .collect::<Vec<f64>>(),
        );
        let ga = gate("a", w);
        let gb = gate("b", w);
        close(name, &format!("h={w} site1-full"), num(&ga, "diff"), ma);
        close(name, &format!("h={w} readout-full"), num(&gb, "diff"), mb);
        assert!(
            (num(&ga, "se") - sa).abs() <= 1e-9,
            "{name}: h={w} site1 se"
        );
        assert!(
            (num(&gb, "se") - sb).abs() <= 1e-9,
            "{name}: h={w} readout se"
        );
        for (g, d) in [(&ga, ma), (&gb, mb)] {
            let want = if d <= tol { "PASS" } else { "FAIL" };
            assert_eq!(
                g.get("verdict").and_then(Value::as_str),
                Some(want),
                "{name}: h={w} verdict does not follow the tolerance"
            );
            // The measured direction: both cheap sites beat the full-fit arm here.
            assert!(d < 0.0, "{name}: h={w} the cheap site must beat full-fit");
        }
        let pairs = gate("c", w);
        let recorded = pairs.get("pairs").and_then(Value::as_array).expect("pairs");
        for (i, &f) in [101.0, 202.0, 303.0].iter().enumerate() {
            let pair = recorded[i].as_array().expect("pair");
            close(
                name,
                "site1 TV",
                pair[0].as_f64().expect("f64"),
                num(cell(w, "site1", f), "pairwise_tv"),
            );
            close(
                name,
                "full TV",
                pair[1].as_f64().expect("f64"),
                num(cell(w, "full", f), "pairwise_tv"),
            );
            assert!(
                num(cell(w, "site1", f), "pairwise_tv") >= num(cell(w, "full", f), "pairwise_tv"),
                "{name}: h={w} family {f} TV"
            );
        }
        assert_eq!(
            pairs.get("verdict").and_then(Value::as_str),
            Some("PASS"),
            "{name}: diversity holds at h={w}"
        );
    }
}

/// The shared body of Stages 37 and 38: both run Stage 36's arm, so the checks are the
/// same — headroom present, both differences recomputed from the family rows, both
/// negative, and the diversity pairs read back. Returns the recomputed differences per
/// width, in ascending width order.
fn check_half_base_arm(name: &str, stage: f64, widths: &[f64]) -> Vec<(f64, f64, f64)> {
    let (row_kind, base_kind, verdict_kind) = match stage {
        37.0 => (
            "SITE_CROSS_ROW",
            "SITE_CROSS_BASE_ROW",
            "SITE_CROSS_VERDICT",
        ),
        38.0 => ("SITE_WIDE_ROW", "SITE_WIDE_BASE_ROW", "SITE_WIDE_VERDICT"),
        39.0 => ("SITE_LEFT_ROW", "SITE_LEFT_BASE_ROW", "SITE_LEFT_VERDICT"),
        40.0 => (
            "SITE_PLATEAU_ROW",
            "SITE_PLATEAU_BASE_ROW",
            "SITE_PLATEAU_VERDICT",
        ),
        41.0 => (
            "SITE_AGNEWS_ROW",
            "SITE_AGNEWS_BASE_ROW",
            "SITE_AGNEWS_VERDICT",
        ),
        42.0 => ("SITE_LOW_ROW", "SITE_LOW_BASE_ROW", "SITE_LOW_VERDICT"),
        43.0 => (
            "SITE_FLOOR_ROW",
            "SITE_FLOOR_BASE_ROW",
            "SITE_FLOOR_VERDICT",
        ),
        other => panic!("{name}: no arm declared for stage {other}"),
    };
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == row_kind).collect();
    let verdicts: Vec<&Value> = all.iter().filter(|r| kind(r) == verdict_kind).collect();
    assert_eq!(verdicts.len(), 1, "{name}: one verdict row");
    assert_eq!(
        cells.len(),
        9 * widths.len(),
        "{name}: nine cells per width"
    );
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), stage, "{name}: stage number");
    assert_eq!(
        num(&v, "base_steps"),
        300.0,
        "{name}: the deployed base budget"
    );
    assert_eq!(
        num(&v, "base_rows"),
        120.0,
        "{name}: the base sees a stratified half"
    );
    assert_eq!(
        num(&v, "fit_rows"),
        240.0,
        "{name}: the members fit every train row"
    );
    assert!(!boolean(&v, "all_void"), "{name}: every width is scored");
    let tol = num(&v, "tol");
    let cell = |w: f64, site: &str, f: f64| -> &Value {
        cells
            .iter()
            .find(|r| {
                num(r, "width") == w
                    && r.get("site").and_then(Value::as_str) == Some(site)
                    && num(r, "family") == f
            })
            .copied()
            .unwrap_or_else(|| panic!("{name}: cell h={w} {site} f={f}"))
    };
    let gate = |key: &str, w: f64| -> Value {
        v.get(key)
            .and_then(Value::as_array)
            .expect("gate array")
            .iter()
            .find(|e| num(e, "width") == w)
            .expect("gate entry")
            .clone()
    };
    let mut out = Vec::new();
    for &w in widths {
        let sub: Vec<&&Value> = cells.iter().filter(|r| num(r, "width") == w).collect();
        assert_eq!(sub.len(), 9, "{name}: nine cells at h={w}");
        for r in &sub {
            assert!(
                num(r, "base_fit_acc") < 1.0,
                "{name}: h={w} the base must leave headroom to be scored"
            );
            assert_eq!(num(r, "base_rows"), 120.0, "{name}: h={w} base rows");
            assert_eq!(num(r, "fit_rows"), 240.0, "{name}: h={w} fit rows");
        }
        let (ma, sa) = mean_se(
            &[101.0, 202.0, 303.0]
                .iter()
                .map(|&f| num(cell(w, "site1", f), "ens_nll") - num(cell(w, "full", f), "ens_nll"))
                .collect::<Vec<f64>>(),
        );
        let (mb, sb) = mean_se(
            &[101.0, 202.0, 303.0]
                .iter()
                .map(|&f| {
                    num(cell(w, "readout", f), "ens_nll") - num(cell(w, "full", f), "ens_nll")
                })
                .collect::<Vec<f64>>(),
        );
        let ga = gate("a", w);
        let gb = gate("b", w);
        close(name, &format!("h={w} site1-full"), num(&ga, "diff"), ma);
        close(name, &format!("h={w} readout-full"), num(&gb, "diff"), mb);
        assert!(
            (num(&ga, "se") - sa).abs() <= 1e-9,
            "{name}: h={w} site1 se"
        );
        assert!(
            (num(&gb, "se") - sb).abs() <= 1e-9,
            "{name}: h={w} readout se"
        );
        for (g, d) in [(&ga, ma), (&gb, mb)] {
            let want = if d <= tol { "PASS" } else { "FAIL" };
            assert_eq!(
                g.get("verdict").and_then(Value::as_str),
                Some(want),
                "{name}: h={w} verdict does not follow the tolerance"
            );
            assert!(d < 0.0, "{name}: h={w} the cheap site must beat full-fit");
        }
        let pairs = gate("c", w);
        let recorded = pairs.get("pairs").and_then(Value::as_array).expect("pairs");
        for (i, &f) in [101.0, 202.0, 303.0].iter().enumerate() {
            let pair = recorded[i].as_array().expect("pair");
            close(
                name,
                "site1 TV",
                pair[0].as_f64().expect("f64"),
                num(cell(w, "site1", f), "pairwise_tv"),
            );
            close(
                name,
                "full TV",
                pair[1].as_f64().expect("f64"),
                num(cell(w, "full", f), "pairwise_tv"),
            );
            assert!(
                num(cell(w, "site1", f), "pairwise_tv") >= num(cell(w, "full", f), "pairwise_tv"),
                "{name}: h={w} family {f} TV"
            );
        }
        assert_eq!(
            pairs.get("verdict").and_then(Value::as_str),
            Some("PASS"),
            "{name}: diversity holds at h={w}"
        );
        out.push((w, ma, mb));
    }
    // The base rows written for a void width must be absent when every width is scored.
    assert!(
        all.iter().all(|r| kind(r) != base_kind),
        "{name}: a scored stage writes no base-only row"
    );
    out
}

#[test]
fn stage_37_site_crossing_verdicts_replay() {
    // Stage 37 adds the single width between 128 and 192 on Stage 36's arm. The deficit is
    // already negative at 160, so the readout crossing lies below it on this arm.
    let got = check_half_base_arm("stage37_site_crossing.ndjson", 37.0, &[160.0]);
    let (_, ma, mb) = got[0];
    assert!(
        mb < 0.0 && ma < 0.0,
        "stage 37: both differences negative at 160"
    );
}

#[test]
fn stage_39_site_cross_left_verdicts_replay() {
    // Stage 39 is the crossing's left end. Both differences must be negative and smaller in
    // magnitude than Stage 37's cell at 160 — that is what puts the crossing below 128.
    let got = check_half_base_arm("stage39_site_cross_left.ndjson", 39.0, &[128.0]);
    let (_, ma, mb) = got[0];
    let other = check_half_base_arm("stage37_site_crossing.ndjson", 37.0, &[160.0]);
    let (_, ma160, mb160) = other[0];
    assert!(
        ma < 0.0 && mb < 0.0,
        "stage 39: both differences negative at 128"
    );
    assert!(
        ma > ma160 && mb > mb160,
        "stage 39: both deficits must be smaller in magnitude than at 160"
    );
}

#[test]
fn stage_42_site_low_verdicts_replay() {
    // Stage 42 asked whether the advantage shrinks below 128. It does not: both deficits at
    // 96 and 64 are larger in magnitude than the 128 cell, which is the non-monotone shape
    // the stage found (deviation xxxviii).
    let got = check_half_base_arm("stage42_site_low.ndjson", 42.0, &[64.0, 96.0]);
    let other = check_half_base_arm("stage39_site_cross_left.ndjson", 39.0, &[128.0]);
    let (_, ma128, mb128) = other[0];
    for (w, ma, mb) in &got {
        assert!(
            *ma < ma128 && *mb < mb128,
            "stage 42: h={w} larger than at 128"
        );
    }
}

#[test]
fn stage_46_site_floor_reseed_verdicts_replay() {
    // Stage 46 took 32/48 onto base seeds 3301 and 4401. Every readout cell is negative, so
    // the crossing's lower bound is below 32 on every seed; the 32-against-48 slope holds on
    // 4401 and fails on 3301, so that shape is base-specific like the dip and the turnover.
    let name = "stage46_site_floor_reseed.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_FLOOR_ROW").collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_FLOOR_VERDICT")
        .collect();
    assert_eq!(cells.len(), 36, "{name}: nine cells per width per seed");
    assert_eq!(verdicts.len(), 2, "{name}: one verdict per base seed");
    let mut seeds = Vec::new();
    for v in &verdicts {
        let seed = v["base_seed"].as_u64().expect("verdict seed");
        seeds.push(seed);
        assert_eq!(num(v, "stage"), 46.0, "{name}: stage number");
        assert_eq!(
            num(v, "base_steps"),
            300.0,
            "{name}: the deployed base budget"
        );
        assert_eq!(
            num(v, "base_rows"),
            120.0,
            "{name}: the base sees a stratified half"
        );
        assert!(!boolean(v, "all_void"), "{name}: seed {seed} is scored");
        let mean = |w: f64, site: &str| -> f64 {
            let sub: Vec<&&Value> = cells
                .iter()
                .filter(|r| num(r, "width") == w && r["base_seed"].as_u64() == Some(seed))
                .collect();
            assert_eq!(sub.len(), 9, "{name}: seed {seed} h={w} nine cells");
            let d: Vec<f64> = [101.0, 202.0, 303.0]
                .iter()
                .map(|&f| {
                    let get = |s: &str| -> f64 {
                        let r = sub
                            .iter()
                            .find(|r| {
                                r.get("site").and_then(Value::as_str) == Some(s)
                                    && num(r, "family") == f
                            })
                            .unwrap_or_else(|| panic!("{name}: seed {seed} h={w} {s} f={f}"));
                        num(r, "ens_nll")
                    };
                    get(site) - get("full")
                })
                .collect();
            d.iter().sum::<f64>() / 3.0
        };
        let r32 = mean(32.0, "readout");
        let r48 = mean(48.0, "readout");
        // The sign is common to the seeds: the readout beats the full-fit arm at both widths.
        assert!(
            r32 < 0.0 && r48 < 0.0,
            "{name}: seed {seed} the cheap site wins at the bottom (32 {r32}, 48 {r48})"
        );
        // The slope between 32 and 48 is not: it narrows toward 32 on 4401 only.
        let narrower_at_32 = r32.abs() < r48.abs();
        match seed {
            4401 => assert!(narrower_at_32, "{name}: seed 4401 must narrow at 32"),
            3301 => assert!(
                !narrower_at_32,
                "{name}: seed 3301 widens at 32 (the failed clause, recorded as such)"
            ),
            other => panic!("{name}: undeclared seed {other}"),
        }
    }
    seeds.sort_unstable();
    assert_eq!(seeds, vec![3301, 4401], "{name}: the declared seeds");
}

#[test]
fn stage_47_site_upper_reseed_verdicts_replay() {
    // Stage 47 put 96/128 on a fourth base seed (5501, unused earlier). The readout is still
    // better at 96 there, so only 4401 has the crossing below 96; the 128 dip holds, so it is
    // seen on three of the four seeds.
    let name = "stage47_site_upper_reseed.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "SITE_UPPER_ROW").collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_UPPER_VERDICT")
        .collect();
    assert_eq!(cells.len(), 18, "{name}: nine cells per width");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict");
    let v = verdicts[0].clone();
    assert_eq!(
        v["base_seed"].as_u64(),
        Some(5501),
        "{name}: the declared seed"
    );
    assert_eq!(num(&v, "stage"), 47.0, "{name}: stage number");
    assert_eq!(
        num(&v, "base_steps"),
        300.0,
        "{name}: the deployed base budget"
    );
    assert_eq!(
        num(&v, "base_rows"),
        120.0,
        "{name}: the base sees a stratified half"
    );
    assert_eq!(
        num(&v, "fit_rows"),
        240.0,
        "{name}: the members fit every train row"
    );
    assert!(!boolean(&v, "all_void"), "{name}: the seed is scored");
    let mean = |w: f64, site: &str| -> f64 {
        let sub: Vec<&&Value> = cells.iter().filter(|r| num(r, "width") == w).collect();
        assert_eq!(sub.len(), 9, "{name}: h={w} nine cells");
        let d: Vec<f64> = [101.0, 202.0, 303.0]
            .iter()
            .map(|&f| {
                let get = |s: &str| -> f64 {
                    let r = sub
                        .iter()
                        .find(|r| {
                            r.get("site").and_then(Value::as_str) == Some(s)
                                && num(r, "family") == f
                        })
                        .unwrap_or_else(|| panic!("{name}: h={w} {s} f={f}"));
                    num(r, "ens_nll")
                };
                get(site) - get("full")
            })
            .collect();
        d.iter().sum::<f64>() / 3.0
    };
    let r96 = mean(96.0, "readout");
    let r128 = mean(128.0, "readout");
    // Clause 1: the cheap site still wins at 96, so the crossing is below 96 here.
    assert!(
        r96 < 0.0,
        "{name}: the readout beats the full-fit arm at 96 (got {r96})"
    );
    // Clause 2: the 128 dip holds, as on seeds 2201 and 3301.
    assert!(
        r128 < 0.0 && r128.abs() < r96.abs(),
        "{name}: the edge narrows at 128 (96 {r96}, 128 {r128})"
    );
    for key in ["a", "b", "c"] {
        let gate = v[key].as_array().expect("gate array");
        assert_eq!(gate.len(), 2, "{name}: gate {key} at both widths");
        for e in gate {
            assert_eq!(
                e.get("verdict").and_then(Value::as_str),
                Some("PASS"),
                "{name}: gate {key} at width {} passes",
                num(e, "width")
            );
        }
    }
}

#[test]
fn stage_48_site_census_verdicts_replay() {
    // Stage 48 reads the eleven deployed-arm logs and counts. It trains nothing, so this test
    // re-derives the count from the census rows: 27 cells, 54 arm cells, and the only positive
    // cells are seed 4401 at h = 96, both inside the 0.02 tolerance.
    let name = "stage48_site_census.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_CENSUS_ROW")
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_CENSUS_VERDICT")
        .collect();
    assert_eq!(cells.len(), 54, "{name}: 27 cells times two arms");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict");
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 48.0, "{name}: stage number");
    assert_eq!(num(&v, "logs"), 11.0, "{name}: the declared log list");
    assert_eq!(num(&v, "cells"), 27.0, "{name}: scored cells");
    assert_eq!(num(&v, "arm_cells"), 54.0, "{name}: scored arm cells");
    let tol = num(&v, "tol");
    assert!((tol - 0.02).abs() < TOL, "{name}: G1's tolerance");
    assert!(
        v["dropped"].as_array().unwrap().is_empty(),
        "{name}: nothing dropped"
    );

    let positive: Vec<&Value> = cells
        .iter()
        .copied()
        .filter(|r| num(r, "diff") > 0.0)
        .collect();
    assert_eq!(positive.len(), 2, "{name}: two positive arm cells");
    let mut where_: Vec<(u64, u64, String)> = positive
        .iter()
        .map(|r| {
            (
                r["base_seed"].as_u64().expect("seed"),
                num(r, "width") as u64,
                r["site"].as_str().expect("site").to_string(),
            )
        })
        .collect();
    where_.sort();
    assert_eq!(
        where_,
        vec![
            (4401, 96, "readout".to_string()),
            (4401, 96, "site1".to_string())
        ],
        "{name}: the flips are one seed at one width (G48a)"
    );
    for r in &positive {
        assert!(
            num(r, "diff") <= tol,
            "{name}: the flip stays inside tolerance (G48b)"
        );
        assert!(!boolean(r, "void"), "{name}: the cell is scored");
    }
    let adapter = positive
        .iter()
        .find(|r| r["site"].as_str() == Some("site1"))
        .expect("adapter cell");
    let readout = positive
        .iter()
        .find(|r| r["site"].as_str() == Some("readout"))
        .expect("readout cell");
    assert!(
        (num(adapter, "diff") - 0.0007642703053592123).abs() < 1e-12,
        "{name}: the adapter's largest cell is +0.0008"
    );
    assert!(
        num(readout, "diff") > num(adapter, "diff"),
        "{name}: the readout's flip is the larger one"
    );
    assert_eq!(v["a"].as_str(), Some("PASS"), "{name}: G48a");
    assert_eq!(v["b"].as_str(), Some("PASS"), "{name}: G48b");
    assert_eq!(v["c"].as_str(), Some("PASS"), "{name}: G48c");
    assert_eq!(
        v["flipping"].as_array().unwrap().len(),
        1,
        "{name}: one flipping cell"
    );
    let amax = v["adapter_max"].clone();
    assert_eq!(
        amax["base_seed"].as_u64(),
        Some(4401),
        "{name}: adapter max seed"
    );
    assert_eq!(num(&amax, "width"), 96.0, "{name}: adapter max width");
}

#[test]
fn stage_49_tv_census_verdicts_replay() {
    // Stage 49 reads the eleven deployed-arm logs and counts pairwise TV. It trains nothing,
    // so this test re-derives every gate from the 27 cell rows: diversity stays positive and
    // above the full-fit arm, and the wide band is HIGHER than the narrow band (G49d fails).
    let name = "stage49_tv_census.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "TV_CENSUS_ROW").collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "TV_CENSUS_VERDICT")
        .collect();
    assert_eq!(cells.len(), 27, "{name}: 27 scored cells");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict");
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 49.0, "{name}: stage number");
    assert_eq!(num(&v, "logs"), 11.0, "{name}: the declared log list");
    assert_eq!(num(&v, "cells"), 27.0, "{name}: scored cells");
    assert_eq!(num(&v, "rows"), 27.0, "{name}: one row per cell");
    assert!(
        v["dropped"].as_array().unwrap().is_empty(),
        "{name}: nothing dropped"
    );

    let mut min_site1 = f64::INFINITY;
    let mut min_full = f64::INFINITY;
    // seed -> (narrow sum/count, wide sum/count)
    let mut bands: std::collections::BTreeMap<u64, (f64, usize, f64, usize)> = Default::default();
    for r in &cells {
        assert!(!boolean(r, "void"), "{name}: every cell is scored");
        let site1 = r["site1_tv"].as_array().expect("site1_tv");
        let full = r["full_tv"].as_array().expect("full_tv");
        let readout = r["readout_tv"].as_array().expect("readout_tv");
        assert_eq!((site1.len(), full.len(), readout.len()), (3, 3, 3));
        for i in 0..3 {
            let a = site1[i].as_f64().unwrap();
            let b = full[i].as_f64().unwrap();
            assert!(a > 0.0, "{name}: site1 TV is strictly positive (G49a)");
            assert!(a >= b, "{name}: site1 TV >= full TV in every family (G49b)");
            assert_eq!(
                readout[i].as_f64().unwrap(),
                0.0,
                "{name}: the readout control has zero TV"
            );
        }
        let mean = |arr: &Vec<Value>| -> f64 {
            arr.iter().map(|x| x.as_f64().unwrap()).sum::<f64>() / 3.0
        };
        short_close(name, "site1_mean", num(r, "site1_mean"), mean(site1));
        short_close(name, "full_mean", num(r, "full_mean"), mean(full));
        short_close(name, "readout_mean", num(r, "readout_mean"), mean(readout));
        assert_eq!(
            num(r, "site1_above_full_families"),
            3.0,
            "{name}: site1 is above full in all three families"
        );
        let s1 = num(r, "site1_mean");
        let fm = num(r, "full_mean");
        min_site1 = min_site1.min(s1);
        min_full = min_full.min(fm);
        let seed = r["base_seed"].as_u64().expect("seed");
        let width = num(r, "width");
        let e = bands.entry(seed).or_insert((0.0, 0, 0.0, 0));
        if width <= 128.0 {
            e.0 += s1;
            e.1 += 1;
        } else if width >= 256.0 {
            e.2 += s1;
            e.3 += 1;
        }
    }
    short_close(name, "min_site1_mean", num(&v, "min_site1_mean"), min_site1);
    short_close(name, "min_full_mean", num(&v, "min_full_mean"), min_full);
    assert_eq!(v["a"].as_str(), Some("PASS"), "{name}: G49a passes");
    assert_eq!(v["b"].as_str(), Some("PASS"), "{name}: G49b passes");
    assert_eq!(v["c"].as_str(), Some("PASS"), "{name}: G49c passes");
    assert_eq!(v["d"].as_str(), Some("FAIL"), "{name}: G49d fails");

    // G49d: the wide band is higher than the narrow band on all three seeds with both bands.
    let recorded = v["bands"].as_array().expect("bands");
    assert_eq!(recorded.len(), 3, "{name}: three seeds hold both bands");
    let mut compare = 0usize;
    for b in recorded {
        let seed = b["base_seed"].as_u64().expect("band seed");
        let (ns, nn, ws, wn) = bands[&seed];
        assert!(nn > 0 && wn > 0, "{name}: seed {seed} holds both bands");
        let narrow = ns / nn as f64;
        let wide = ws / wn as f64;
        assert_eq!(num(b, "narrow_cells"), nn as f64);
        assert_eq!(num(b, "wide_cells"), wn as f64);
        short_close(name, "narrow_mean", num(b, "narrow_mean"), narrow);
        short_close(name, "wide_mean", num(b, "wide_mean"), wide);
        assert!(
            wide > narrow,
            "{name}: the wide band is higher than the narrow band on seed {seed}"
        );
        assert!(
            wide / narrow > 1.0 && wide / narrow < 1.2,
            "{name}: the wide band sits 7-11% above on seed {seed}"
        );
        compare += 1;
    }
    assert_eq!(compare, 3, "{name}: all three band seeds compared");
}

#[test]
fn stage_50_tv_census_off_verdicts_replay() {
    // Stage 50 repeats Stage 49's TV check on the four site logs outside the deployed arm.
    // It re-derives the gates from the 8 cell rows: 3 void (Stage 33), 5 scored (Stages 34, 41).
    // G50a-G50c pass; G50d fails because the declared power count counted family rows as cells.
    let name = "stage50_tv_census_off.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all.iter().filter(|r| kind(r) == "TV_OFF_ROW").collect();
    let verdicts: Vec<&Value> = all.iter().filter(|r| kind(r) == "TV_OFF_VERDICT").collect();
    assert_eq!(cells.len(), 8, "{name}: eight cell rows");
    assert_eq!(verdicts.len(), 1, "{name}: one verdict");
    let v = verdicts[0].clone();
    assert_eq!(num(&v, "stage"), 50.0, "{name}: stage number");
    assert_eq!(num(&v, "logs"), 4.0, "{name}: the declared log list");
    assert_eq!(num(&v, "cells"), 5.0, "{name}: five scored cells");
    assert_eq!(num(&v, "rows"), 8.0, "{name}: eight rows");
    assert!(
        v["dropped"].as_array().unwrap().is_empty(),
        "{name}: nothing dropped"
    );

    let mut scored = 0usize;
    let mut void_cells = 0usize;
    let mut scored_by_stage: std::collections::BTreeMap<u64, usize> = Default::default();
    let mut min_site1 = f64::INFINITY;
    let mut min_full = f64::INFINITY;
    for r in &cells {
        let site1 = r["site1_tv"].as_array().expect("site1_tv");
        let full = r["full_tv"].as_array().expect("full_tv");
        let readout = r["readout_tv"].as_array().expect("readout_tv");
        assert_eq!((site1.len(), full.len(), readout.len()), (3, 3, 3));
        let mean = |arr: &Vec<Value>| -> f64 {
            arr.iter().map(|x| x.as_f64().unwrap()).sum::<f64>() / 3.0
        };
        short_close(name, "site1_mean", num(r, "site1_mean"), mean(site1));
        short_close(name, "full_mean", num(r, "full_mean"), mean(full));
        short_close(name, "readout_mean", num(r, "readout_mean"), mean(readout));
        let mut above = 0u64;
        for i in 0..3 {
            let a = site1[i].as_f64().unwrap();
            let b = full[i].as_f64().unwrap();
            if a >= b {
                above += 1;
            }
            assert_eq!(
                readout[i].as_f64().unwrap(),
                0.0,
                "{name}: the readout control has zero TV"
            );
        }
        assert_eq!(num(r, "site1_above_full_families"), above as f64);
        if boolean(r, "void") {
            void_cells += 1;
            assert_eq!(
                num(r, "base_fit_acc"),
                1.0,
                "{name}: void means base acc 1.0"
            );
            assert_eq!(
                r["source_stage"].as_u64(),
                Some(33),
                "{name}: only Stage 33 is void"
            );
        } else {
            scored += 1;
            *scored_by_stage
                .entry(r["source_stage"].as_u64().expect("source_stage"))
                .or_insert(0) += 1;
            assert!(num(r, "site1_mean") > 0.0, "{name}: site1 TV > 0 (G50a)");
            assert_eq!(
                above, 3,
                "{name}: site1 TV >= full TV in every family (G50b)"
            );
            assert!(
                num(r, "base_fit_acc") < 1.0,
                "{name}: scored means headroom"
            );
            min_site1 = min_site1.min(num(r, "site1_mean"));
            min_full = min_full.min(num(r, "full_mean"));
        }
    }
    assert_eq!(
        (scored, void_cells),
        (5, 3),
        "{name}: scored and void counts"
    );
    assert_eq!(scored_by_stage.get(&34).copied(), Some(3));
    assert_eq!(scored_by_stage.get(&41).copied(), Some(2));
    short_close(name, "min_site1_mean", num(&v, "min_site1_mean"), min_site1);
    short_close(name, "min_full_mean", num(&v, "min_full_mean"), min_full);
    assert_eq!(v["a"].as_str(), Some("PASS"), "{name}: G50a passes");
    assert_eq!(v["b"].as_str(), Some("PASS"), "{name}: G50b passes");
    assert_eq!(v["c"].as_str(), Some("PASS"), "{name}: G50c passes");
    assert_eq!(
        v["d"].as_str(),
        Some("FAIL"),
        "{name}: G50d fails as declared"
    );
    let by = v["scored_by_stage"].as_array().expect("scored_by_stage");
    assert_eq!(by.len(), 2, "{name}: two scored source stages");
}

/// Local closeness helper for the TV census (the shared one takes a different argument order).
fn short_close(name: &str, what: &str, logged: f64, recomputed: f64) {
    assert!(
        (logged - recomputed).abs() <= 1e-9,
        "{name}: {what} logged {logged} vs recomputed {recomputed}"
    );
}

#[test]
fn stage_45_site_turnover_verdicts_replay() {
    // Stage 45 repeated 384/512 on base seeds 3301 and 4401. The turnover from Stage 40 (a
    // smaller readout edge at 512 than at 384) appears on neither seed, so it is base-specific.
    let name = "stage45_site_turnover.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_TURNOVER_ROW")
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_TURNOVER_VERDICT")
        .collect();
    assert_eq!(cells.len(), 36, "{name}: nine cells per width per seed");
    assert_eq!(verdicts.len(), 2, "{name}: one verdict per base seed");
    let mut seeds = Vec::new();
    for v in &verdicts {
        let seed = v["base_seed"].as_u64().expect("verdict seed");
        seeds.push(seed);
        assert_eq!(num(v, "stage"), 45.0, "{name}: stage number");
        assert_eq!(
            num(v, "base_steps"),
            300.0,
            "{name}: the deployed base budget"
        );
        assert_eq!(
            num(v, "base_rows"),
            120.0,
            "{name}: the base sees a stratified half"
        );
        assert!(!boolean(v, "all_void"), "{name}: seed {seed} is scored");
        let mean = |w: f64, site: &str| -> f64 {
            let sub: Vec<&&Value> = cells
                .iter()
                .filter(|r| num(r, "width") == w && r["base_seed"].as_u64() == Some(seed))
                .collect();
            assert_eq!(sub.len(), 9, "{name}: seed {seed} h={w} nine cells");
            let d: Vec<f64> = [101.0, 202.0, 303.0]
                .iter()
                .map(|&f| {
                    let get = |s: &str| -> f64 {
                        let r = sub
                            .iter()
                            .find(|r| {
                                r.get("site").and_then(Value::as_str) == Some(s)
                                    && num(r, "family") == f
                            })
                            .unwrap_or_else(|| panic!("{name}: seed {seed} h={w} {s} f={f}"));
                        num(r, "ens_nll")
                    };
                    get(site) - get("full")
                })
                .collect();
            d.iter().sum::<f64>() / 3.0
        };
        // No turnover on either seed: the readout's edge is larger at 512 than at 384.
        let r384 = mean(384.0, "readout");
        let r512 = mean(512.0, "readout");
        assert!(
            r512 < r384,
            "{name}: seed {seed} must not show the turnover (512 {r512} vs 384 {r384})"
        );
        // Both stay negative, so the sign is what is stable across seeds.
        assert!(
            r384 < 0.0 && r512 < 0.0,
            "{name}: seed {seed} the cheap site wins"
        );
    }
    seeds.sort_unstable();
    assert_eq!(seeds, vec![3301, 4401], "{name}: the declared seeds");
}

#[test]
fn stage_44_site_reseed_verdicts_replay() {
    // Stage 44 re-ran 96/128/160 on base seeds 3301 and 4401. The 128 dip reproduced on 3301
    // and failed on 4401, so it is base-specific. Each seed has its own verdict row, so the
    // checks are recomputed per seed from that seed's rows only.
    let name = "stage44_site_reseed.ndjson";
    let all = rows(name);
    let cells: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_RESEED_ROW")
        .collect();
    let verdicts: Vec<&Value> = all
        .iter()
        .filter(|r| kind(r) == "SITE_RESEED_VERDICT")
        .collect();
    assert_eq!(cells.len(), 54, "{name}: nine cells per width per seed");
    assert_eq!(verdicts.len(), 2, "{name}: one verdict per base seed");
    let mut seen_seeds: Vec<u64> = Vec::new();
    for v in &verdicts {
        let seed = v["base_seed"].as_u64().expect("verdict seed");
        seen_seeds.push(seed);
        assert_eq!(num(v, "stage"), 44.0, "{name}: stage number");
        assert_eq!(
            num(v, "base_steps"),
            300.0,
            "{name}: the deployed base budget"
        );
        assert_eq!(
            num(v, "base_rows"),
            120.0,
            "{name}: the base sees a stratified half"
        );
        assert_eq!(
            num(v, "fit_rows"),
            240.0,
            "{name}: the members fit every train row"
        );
        assert!(!boolean(v, "all_void"), "{name}: seed {seed} is scored");
        let tol = num(v, "tol");
        let diffs: Vec<(f64, f64, f64)> =
            [96.0, 128.0, 160.0]
                .iter()
                .map(|&w| {
                    let sub: Vec<&&Value> = cells
                        .iter()
                        .filter(|r| num(r, "width") == w && r["base_seed"].as_u64() == Some(seed))
                        .collect();
                    assert_eq!(sub.len(), 9, "{name}: seed {seed} h={w} nine cells");
                    let cell = |site: &str, f: f64| -> &&Value {
                        sub.iter()
                            .find(|r| {
                                r.get("site").and_then(Value::as_str) == Some(site)
                                    && num(r, "family") == f
                            })
                            .unwrap_or_else(|| panic!("{name}: seed {seed} h={w} {site} f={f}"))
                    };
                    for r in &sub {
                        assert!(
                            num(r, "base_fit_acc") < 1.0,
                            "{name}: seed {seed} h={w} the base must leave headroom"
                        );
                        assert_eq!(r["base_seed"].as_u64(), Some(seed), "{name}: seed tag");
                    }
                    let a = mean_se(&[101.0, 202.0, 303.0].map(|f| {
                        num(cell("site1", f), "ens_nll") - num(cell("full", f), "ens_nll")
                    }));
                    let b = mean_se(&[101.0, 202.0, 303.0].map(|f| {
                        num(cell("readout", f), "ens_nll") - num(cell("full", f), "ens_nll")
                    }));
                    let gate_b = v
                        .get("b")
                        .and_then(Value::as_array)
                        .expect("gate b")
                        .iter()
                        .find(|e| num(e, "width") == w)
                        .expect("gate b entry")
                        .clone();
                    close(
                        name,
                        &format!("seed {seed} h={w} readout-full"),
                        num(&gate_b, "diff"),
                        b.0,
                    );
                    let want = if b.0 <= tol { "PASS" } else { "FAIL" };
                    assert_eq!(
                        gate_b.get("verdict").and_then(Value::as_str),
                        Some(want),
                        "{name}: seed {seed} h={w} verdict follows the tolerance"
                    );
                    (w, a.0, b.0)
                })
                .collect();
        // The measured shape, per seed: the dip sits at 128 on 3301 and not on 4401.
        let at = |w: f64| diffs.iter().find(|d| d.0 == w).unwrap().2;
        let dip = at(128.0) > at(96.0) && at(128.0) > at(160.0);
        match seed {
            3301 => assert!(dip, "{name}: the 128 dip must hold on seed 3301"),
            4401 => assert!(
                !dip && at(96.0) > 0.0,
                "{name}: on seed 4401 the readout turns positive at 96 instead"
            ),
            other => panic!("{name}: undeclared seed {other}"),
        }
    }
    seen_seeds.sort_unstable();
    assert_eq!(seen_seeds, vec![3301, 4401], "{name}: the declared seeds");
}

#[test]
fn stage_43_site_floor_verdicts_replay() {
    // Stage 43 went below 64. Both differences shrink as the width falls and neither turns
    // positive, so the crossing is below 32; the failed "positive at 32" clause is recorded in
    // the plan, and this test pins what the log actually says.
    let got = check_half_base_arm("stage43_site_floor.ndjson", 43.0, &[32.0, 48.0]);
    let other = check_half_base_arm("stage42_site_low.ndjson", 42.0, &[64.0, 96.0]);
    let (_, ma64, mb64) = other[0];
    for (w, ma, mb) in &got {
        assert!(
            *ma < 0.0 && *mb < 0.0,
            "stage 43: h={w} no cell turns positive"
        );
        assert!(
            *ma > ma64 && *mb > mb64,
            "stage 43: h={w} smaller than at 64"
        );
    }
    let (_, ma32, mb32) = got[0];
    let (_, ma48, mb48) = got[1];
    assert!(
        ma32 > ma48 && mb32 > mb48,
        "stage 43: the advantage keeps shrinking toward 32"
    );
}

#[test]
fn stage_40_site_plateau_verdicts_replay() {
    // Stage 40 asked whether the growth stops at 512. It did for site1 and it did not for the
    // readout arm: the log must show that, and the deviation is the record of it.
    let got = check_half_base_arm("stage40_site_plateau.ndjson", 40.0, &[512.0]);
    let (_, ma, mb) = got[0];
    let other = check_half_base_arm("stage38_site_wide.ndjson", 38.0, &[320.0, 384.0]);
    let (_, ma384, mb384) = other[1];
    assert!(
        (ma - ma384).abs() < 0.01,
        "stage 40: site1 is flat from 384 to 512"
    );
    assert!(
        mb > mb384 + 0.05,
        "stage 40: the readout deficit falls back at 512 (the failed clause)"
    );
}

#[test]
fn stage_41_site_agnews_verdicts_replay() {
    // Stage 41 repeats 160 and 256 on a second corpus. Both differences must be negative at
    // both widths, and the fixture must be the AG News one, not 20NG4.
    let got = check_half_base_arm("stage41_site_agnews.ndjson", 41.0, &[160.0, 256.0]);
    for (w, ma, mb) in &got {
        assert!(
            *ma < 0.0 && *mb < 0.0,
            "stage 41: h={w} both differences negative"
        );
    }
    // The log names its corpus through the row kind: `SITE_AGNEWS_*` is the AG News arm, and
    // the plan and `AGNEWS_FIXTURE` hold the path. No other stage writes that kind.
    let all = rows("stage41_site_agnews.ndjson");
    let agnews = all
        .iter()
        .filter(|r| kind(r).starts_with("SITE_AGNEWS"))
        .count();
    assert_eq!(
        agnews,
        all.len(),
        "stage 41: every row carries the AG News kind"
    );
    for r in &all {
        assert_eq!(num(r, "stage"), 41.0, "stage 41: one stage per log");
    }
}

#[test]
fn stage_38_site_wide_verdicts_replay() {
    // Stage 38 asks whether the full-fit deficit keeps growing. The declared prediction was
    // that both differences are more negative than the 256 cell of Stage 36 and more
    // negative at 384 than at 320; both are read back from this log's own rows.
    let got = check_half_base_arm("stage38_site_wide.ndjson", 38.0, &[320.0, 384.0]);
    let stage36 = rows("stage36_site_half_base.ndjson");
    let cell36 = |site: &str, f: f64| -> f64 {
        stage36
            .iter()
            .filter(|r| kind(r) == "SITE_HALF_ROW")
            .find(|r| {
                num(r, "width") == 256.0
                    && r.get("site").and_then(Value::as_str) == Some(site)
                    && num(r, "family") == f
            })
            .map(|r| num(r, "ens_nll"))
            .expect("stage 36 cell at 256")
    };
    let at_256 = |site: &str| -> f64 {
        mean_se(
            &[101.0, 202.0, 303.0]
                .iter()
                .map(|&f| cell36(site, f) - cell36("full", f))
                .collect::<Vec<f64>>(),
        )
        .0
    };
    let (_, ma320, mb320) = got[0];
    let (_, ma384, mb384) = got[1];
    assert!(
        ma320 < at_256("site1") && mb320 < at_256("readout"),
        "stage 38: the deficit at 320 must be more negative than at 256"
    );
    assert!(
        ma384 < ma320 && mb384 < mb320,
        "stage 38: the deficit must be larger at 384 than at 320"
    );
}
