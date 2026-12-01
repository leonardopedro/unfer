//! R14/P5 on the **declared** R9 world split (2048/256/256/512 worlds).
//!
//! `r14_rl_edge0_multiseed` ran the P5 protocol on a reduced 24/8/8/16 world
//! split, which `docs/PCNL_STATUS.md` recorded as the main remaining limit.
//! This runner uses the declared manifest instead:
//!
//! * worlds `2048 train / 256 dev / 256 calibration / 512 test`, one frozen
//!   data seed (`20261115`, the R9 frozen manifest);
//! * `BatchUnit::Worlds` with `batch_worlds = 32` (every question of each
//!   sampled world) and `warm_start = 30` shared supervised updates — the
//!   declared R9 batch unit and warm start;
//! * `updates = 400` per arm. This is a **cost reduction**, fixed before the
//!   reported seeds ran and logged as such: the declared 2000-update budget
//!   was piloted on seed family `9001` and cost 8254.5 s for one family
//!   (`logs/pcnl_r14_gates/rl_edge0_declared_2000u_pilot.log`), i.e. ≈7 h for
//!   the three families on this host. The pilot's endpoints are recorded but
//!   **not** used here; all three reported families were trained under the
//!   400-update budget, with the same frozen world manifest;
//! * three paired training-seed families (`9001..9003`) over that one
//!   manifest, three members each (the R14 P5 protocol's `M = 3`).
//!
//! Arms and endpoints are the P5 set: RLCD single/ensemble, the supervised
//! CE+Brier ensemble, satisficing pCNL and hit-and-run on the Edge0 NLL, a
//! KL-distilled linear student on teacher-independent surface features, and an
//! init-only control.  Reported: RL-loss satisfaction, NLL, world-clustered
//! Brier on the test and calibration (shifted-world) splits, functional
//! diversity TV, effective rank, teacher–student KL/TV/Brier on both splits,
//! and world-clustered paired contrasts.
//!
//! Note on the plan's matched-compute controls: the radical / early-stopped /
//! SWA / trajectory-clustered-return comparators are the synthetic-MDP
//! campaign's (`r14_rl_multiseed`); the Edge0 endpoint is a static
//! prediction task, so here the "shifted dynamics" readout is the calibration
//! split and the controls are the supervised ensemble and the init-only prior.
//!
//! ```text
//! cargo run --offline --release -p pcnl --example r14_rl_edge0_declared
//! ```
//!
//! Defaults reproduce the declared row above (verified: `--families 9001` at
//! the default budget reprints family `9001`'s rows byte for byte).
//! `--updates N`, `--members N` and `--families a,b,c` exist for cheap
//! diagnostics of the same protocol, not for a full-budget campaign: R9 /
//! Edge0-RLCD is **retired** (2026-11-25; `pcnl/RESEARCH_PLAN.md`, no new Edge0
//! or four-path RLCD campaigns), and the 2000-update pilot stays logged and
//! unused.  Re-running it at `--updates 2000` over five families would be a new
//! retired-config campaign, so treat any such run as unapproved work.

use candle_core::{Device, Tensor};
use pcnl::distill::{ensemble_probs, fit_softmax_student};
use pcnl::edge0_campaign::{Arm, BatchUnit, CampaignConfig, Sample, build_samples, run};
use pcnl::edge0_model::{Edge0Config, ModelInput, forward};
use pcnl::edge0_potential::Edge0Potential;
use pcnl::edge0_world::{QuestionKind, Split};
use pcnl::ensemble_diag::{effective_rank, kl_divergence, tv_distance};
use pcnl::satisficing::{Hinge, Satisficing, SatisficingConfig};
use pcnl::target::Potential;
use pcnl::vector_model::{
    EnergyTarget, HitRunConfig, VectorSamplerConfig, run_chain_with_covariances, run_hit_and_run,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct EdgeTarget {
    potential: Edge0Potential,
    dim: usize,
}

impl EnergyTarget for EdgeTarget {
    fn dim(&self) -> usize {
        self.dim
    }
    fn energy_and_grad(&self, theta: &[f32]) -> Option<(f64, Vec<f32>)> {
        if theta.len() != self.dim {
            return None;
        }
        let t = Tensor::from_vec(theta.to_vec(), self.dim, &Device::Cpu).ok()?;
        let u = self.potential.mean_loss(&t);
        if !u.is_finite() {
            return None;
        }
        let g = self.potential.mean_grad(&t)?;
        Some((u, g.to_vec1::<f32>().ok()?))
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len().max(1) as f64
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let m = mean(xs);
    if xs.len() < 2 {
        return (m, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    (m, (var / xs.len() as f64).sqrt())
}

fn flat(theta: &Tensor) -> Vec<f32> {
    theta
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("values")
}

fn checkpoint_dir() -> PathBuf {
    PathBuf::from("target/r14_edge0_declared")
}

fn save_checkpoint(arm: &str, family: u64, member: usize, theta: &Tensor) -> PathBuf {
    let path = checkpoint_dir().join(format!("{arm}-{family}-{member}.safetensors"));
    std::fs::create_dir_all(path.parent().expect("parent")).expect("checkpoint dir");
    theta
        .save_safetensors("theta", &path)
        .expect("save checkpoint");
    path
}

fn load_checkpoint(path: &PathBuf) -> Tensor {
    let map = candle_core::safetensors::load(path, &Device::Cpu).expect("load checkpoint");
    map.get("theta").expect("theta tensor").clone()
}

fn marginals(theta: &Tensor, config: &Edge0Config, samples: &[Sample]) -> Vec<Vec<f64>> {
    samples
        .iter()
        .map(|s| {
            let input = ModelInput {
                state: &s.input_state,
                questions: std::slice::from_ref(&s.question),
            };
            forward(theta, config, &input)
                .expect("forward")
                .per_question[0]
                .marginal_vec()
                .expect("marginal")
        })
        .collect()
}

fn brier(probs: &[f64], truth: &[f64]) -> f64 {
    probs
        .iter()
        .zip(truth)
        .map(|(p, t)| (p - t) * (p - t))
        .sum()
}

fn world_means(samples: &[Sample], per_question: &[f64]) -> BTreeMap<u32, f64> {
    let mut acc: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
    for (s, v) in samples.iter().zip(per_question) {
        let slot = acc.entry(s.world).or_insert((0.0, 0));
        slot.0 += v;
        slot.1 += 1;
    }
    acc.into_iter()
        .map(|(w, (sum, n))| (w, sum / n as f64))
        .collect()
}

fn cluster_stats(means: &BTreeMap<u32, f64>) -> (f64, f64) {
    let vals: Vec<f64> = means.values().copied().collect();
    mean_se(&vals)
}

fn paired_worlds(a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>) -> (f64, f64) {
    let diffs: Vec<f64> = a
        .iter()
        .filter_map(|(w, av)| b.get(w).map(|bv| av - bv))
        .collect();
    mean_se(&diffs)
}

fn mean_tv(member_probs: &[Vec<Vec<f64>>]) -> f64 {
    let m = member_probs.len();
    if m < 2 {
        return 0.0;
    }
    let q = member_probs[0].len();
    let mut out = 0.0;
    let mut count = 0usize;
    for i in 0..m {
        for j in (i + 1)..m {
            for (pi, pj) in member_probs[i].iter().zip(member_probs[j].iter()).take(q) {
                out += tv_distance(pi, pj).unwrap_or(0.0);
                count += 1;
            }
        }
    }
    if count == 0 { 0.0 } else { out / count as f64 }
}

fn mean_probs(member_probs: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let q = member_probs[0].len();
    (0..q)
        .map(|k| {
            let ps: Vec<Vec<f64>> = member_probs.iter().map(|m| m[k].clone()).collect();
            ensemble_probs(&ps).expect("ensemble")
        })
        .collect()
}

fn features(s: &Sample) -> Vec<f64> {
    // Teacher-independent surface features (state-token buckets, token sums,
    // option/outcome counts) so the student is a standalone readout, not a copy
    // of the Edge0 backbone's last layer.
    let mut f = vec![0.0f64; 8];
    for &t in &s.input_state {
        f[(t as usize) % 4] += 1.0;
    }
    let n = s.input_state.len().max(1) as f64;
    for v in f.iter_mut().take(4) {
        *v /= n;
    }
    f[4] = s.input_state.iter().map(|&t| f64::from(t)).sum::<f64>() / n / 32.0;
    let qn = s.question.tokens.len().max(1) as f64;
    f[5] = s.question.tokens.iter().map(|&t| f64::from(t)).sum::<f64>() / qn / 32.0;
    f[6] = s.question.options.len() as f64 / 4.0;
    f[7] = s.question.kind.outcomes() as f64 / 4.0;
    f
}

fn noul<'a>(samples: &[&'a Sample]) -> Vec<&'a Sample> {
    samples
        .iter()
        .copied()
        .filter(|s| matches!(s.question.kind, QuestionKind::Noul))
        .collect()
}

fn teacher_probs(members: &[Tensor], config: &Edge0Config, s: &Sample) -> Vec<f64> {
    let ps: Vec<Vec<f64>> = members
        .iter()
        .map(|t| {
            let input = ModelInput {
                state: &s.input_state,
                questions: std::slice::from_ref(&s.question),
            };
            forward(t, config, &input).expect("forward").per_question[0]
                .marginal_vec()
                .expect("marginal")
        })
        .collect();
    ensemble_probs(&ps).expect("teacher")
}

/// Read `--flag value` or `--flag=value` from the command line.
fn arg_value(flag: &str) -> Option<String> {
    let mut it = std::env::args().skip(1);
    let prefix = format!("{flag}=");
    while let Some(a) = it.next() {
        if a == flag {
            return it.next();
        }
        if let Some(v) = a.strip_prefix(&prefix) {
            return Some(v.to_string());
        }
    }
    None
}

fn main() {
    // Defaults are the declared, already-reported configuration; the flags exist
    // only to run the same protocol at the R9 full budget (2000 updates, five
    // seed families) without a second copy of this runner.  The header prints
    // whatever was actually used, and the gate's shape check pins the reported
    // `updates=400 families=3 members=3`, so a variant run cannot pass as the
    // declared row.
    let updates: usize = match arg_value("--updates") {
        Some(v) => v.parse().expect("--updates must be a usize"),
        None => 400,
    };
    let members: usize = match arg_value("--members") {
        Some(v) => v.parse().expect("--members must be a usize"),
        None => 3,
    };
    let families: Vec<u64> = match arg_value("--families") {
        Some(v) => v
            .split(',')
            .map(|s| s.trim().parse().expect("--families must be u64 ids"))
            .collect(),
        None => vec![9001, 9002, 9003],
    };
    let base = CampaignConfig {
        seed: 0,
        data_seed: Some(20_261_115),
        batch_unit: BatchUnit::Worlds,
        worlds: [2048, 256, 256, 512],
        updates,
        warm_start: 30,
        batch_worlds: 32,
        ..CampaignConfig::default()
    };
    let config = base.model.clone();
    let dim = config.flat_size();
    let samples = build_samples(&base);
    let own = |split: Split| -> Vec<Sample> {
        samples
            .iter()
            .filter(|s| s.split == split)
            .cloned()
            .collect()
    };
    let train = own(Split::Train);
    let test = own(Split::Test);
    let cal = own(Split::Calibration);
    let potential = Edge0Potential::new(config.clone(), train.clone(), vec![true; dim]);
    let target = EdgeTarget { potential, dim };
    let tau = 1.05;
    let config_sat = SatisficingConfig {
        tau,
        kappa: 20.0,
        alpha: 0.0,
        delta: 0.1,
        hinge: Hinge::Huberized,
    };
    let strict = SatisficingConfig {
        kappa: 2_000_000.0,
        ..config_sat
    };
    let sat = Satisficing::new(&target, config_sat, "edge0-nll", "mean").expect("sat");
    let sat_strict = Satisficing::new(&target, strict, "edge0-nll", "mean").expect("strict");
    let prior_c = vec![1.0f64; dim];

    let mut kind_counts: BTreeMap<String, usize> = BTreeMap::new();
    for s in &test {
        *kind_counts
            .entry(s.question.kind.label().to_string())
            .or_default() += 1;
    }
    println!(
        "r14=p5-edge0-declared params={dim} families={} members={members} worlds={:?} data_seed={:?} batch_unit=worlds batch_worlds={} updates={} warm_start={} tau={tau} kappa_pcnl={} kappa_strict={}",
        families.len(),
        base.worlds,
        base.data_seed,
        base.batch_worlds,
        base.updates,
        base.warm_start,
        config_sat.kappa,
        strict.kappa
    );
    println!(
        "r14=rows train={} calibration={} test={} kinds_test={kind_counts:?}",
        train.len(),
        cal.len(),
        test.len()
    );
    println!(
        "r14=budget worlds=declared_r9 updates={} pilot_family=9001 pilot_updates=2000 pilot_wall_s=8254.5 pilot_used=false",
        base.updates
    );

    let mut arm_brier_test: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut arm_brier_cal: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut arm_in: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut arm_rank: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut arm_div: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut student_brier_test = Vec::new();
    let mut student_brier_cal = Vec::new();
    let mut teacher_brier_test = Vec::new();
    let mut teacher_brier_cal = Vec::new();
    let mut student_kl = Vec::new();
    let mut student_tv = Vec::new();
    let mut student_kl_cal = Vec::new();
    let mut student_tv_cal = Vec::new();
    let mut paired_e_s = Vec::new();
    let mut paired_pcnl = Vec::new();
    let mut paired_hit = Vec::new();
    let mut paired_student = Vec::new();
    let mut paired_student_cal = Vec::new();
    let mut wall = Vec::new();

    for &family in &families {
        let started = std::time::Instant::now();
        let mut rlcd: Vec<Tensor> = Vec::new();
        let mut supervised: Vec<Tensor> = Vec::new();
        for k in 0..members {
            let mut cfg = base.clone();
            cfg.seed = family * 1000 + k as u64;
            let report = run(&cfg).expect("edge0 campaign");
            let pick = |arm: Arm| {
                report
                    .trained
                    .iter()
                    .find(|(a, _)| *a == arm)
                    .map(|(_, t)| t.clone())
                    .expect("trained arm")
            };
            let r = pick(Arm::Rlcd);
            let s = pick(Arm::Supervised);
            save_checkpoint("rlcd", family, k, &r);
            save_checkpoint("supervised", family, k, &s);
            rlcd.push(load_checkpoint(
                &checkpoint_dir().join(format!("rlcd-{family}-{k}.safetensors")),
            ));
            supervised.push(load_checkpoint(
                &checkpoint_dir().join(format!("supervised-{family}-{k}.safetensors")),
            ));
        }

        // Satisficing tiers on the Edge0 NLL over the full 2048-world train set.
        let chain_cfg = VectorSamplerConfig {
            steps: 30,
            burn: 8,
            thin: 1,
            rho: 0.9,
            refresh: 0.01,
            prior_sigma: 1.0,
            draws: 1,
        };
        let hit_cfg = HitRunConfig {
            moves: 8,
            burn: 2,
            thin: 2,
            draws: 2,
            width: 1.0,
            max_expand: 16,
            max_shrink: 32,
        };
        let mut pcnl: Vec<Tensor> = Vec::new();
        let mut hitrun: Vec<Tensor> = Vec::new();
        let mut prior_only: Vec<Tensor> = Vec::new();
        let mut pcnl_accept = (0usize, 0usize);
        let mut hit_accept = (0usize, 0usize);
        let mut hit_in = (0usize, 0usize);
        for (k, warm) in rlcd.iter().enumerate().take(members) {
            let chain = run_chain_with_covariances(
                &sat,
                &prior_c,
                &prior_c,
                chain_cfg,
                flat(warm),
                family * 7919 + k as u64,
            )
            .expect("pcnl");
            pcnl_accept.0 += chain.accepted;
            pcnl_accept.1 += chain.proposals;
            let theta = Tensor::from_vec(chain.theta.clone(), dim, &Device::Cpu).expect("theta");
            save_checkpoint("pcnl", family, k, &theta);
            pcnl.push(load_checkpoint(
                &checkpoint_dir().join(format!("pcnl-{family}-{k}.safetensors")),
            ));

            let hr = run_hit_and_run(
                &sat_strict,
                &prior_c,
                hit_cfg.clone(),
                flat(warm),
                family * 7919 + 100 + k as u64,
            )
            .expect("hitrun");
            hit_accept.0 += hr.accepted;
            hit_accept.1 += hr.proposals;
            for d in &hr.draws {
                if sat.loss(d).map(|l| l <= strict.tau).unwrap_or(false) {
                    hit_in.0 += 1;
                }
                hit_in.1 += 1;
            }
            let theta = Tensor::from_vec(hr.theta.clone(), dim, &Device::Cpu).expect("theta");
            save_checkpoint("hitrun", family, k, &theta);
            hitrun.push(load_checkpoint(
                &checkpoint_dir().join(format!("hitrun-{family}-{k}.safetensors")),
            ));
            prior_only.push(pcnl::edge0_model::init(&config, family * 1000 + k as u64));
        }

        let arms: [(&str, &[Tensor]); 6] = [
            ("rlcd-single", &rlcd[..1]),
            ("rlcd-ensemble", &rlcd),
            ("supervised-ensemble", &supervised),
            ("satisficing-pcnl", &pcnl),
            ("satisficing-hitrun", &hitrun),
            ("init-only", &prior_only),
        ];
        let mut test_world: BTreeMap<&str, BTreeMap<u32, f64>> = BTreeMap::new();

        for (name, ts) in &arms {
            let losses: Vec<f64> = ts
                .iter()
                .map(|t| sat.loss(&flat(t)).unwrap_or(f64::NAN))
                .collect();
            let in_region =
                losses.iter().filter(|l| **l <= tau).count() as f64 / losses.len() as f64;
            let per_test: Vec<Vec<Vec<f64>>> =
                ts.iter().map(|t| marginals(t, &config, &test)).collect();
            let ensemble_test = mean_probs(&per_test);
            let brier_test: Vec<f64> = test
                .iter()
                .zip(&ensemble_test)
                .map(|(s, p)| brier(p, &s.truth))
                .collect();
            let wm_test = world_means(&test, &brier_test);
            let (b_test, se_test) = cluster_stats(&wm_test);
            let per_cal: Vec<Vec<Vec<f64>>> =
                ts.iter().map(|t| marginals(t, &config, &cal)).collect();
            let ensemble_cal = mean_probs(&per_cal);
            let brier_cal: Vec<f64> = cal
                .iter()
                .zip(&ensemble_cal)
                .map(|(s, p)| brier(p, &s.truth))
                .collect();
            let (b_cal, _) = cluster_stats(&world_means(&cal, &brier_cal));
            let div = mean_tv(&per_test);
            let per_member_flat: Vec<Vec<f64>> = per_test
                .iter()
                .map(|m| m.iter().flatten().copied().collect())
                .collect();
            let rank = effective_rank(&per_member_flat).unwrap_or(f64::NAN);
            println!(
                "family={family} arm={name} in_region={in_region:.3} nll_mean={:.5} brier_test={b_test:.5} brier_test_se={se_test:.5} brier_cal={b_cal:.5} diversity_tv={div:.4} eff_rank={rank:.3}",
                mean(&losses)
            );
            arm_brier_test.entry(name).or_default().push(b_test);
            arm_brier_cal.entry(name).or_default().push(b_cal);
            arm_in.entry(name).or_default().push(in_region);
            arm_rank.entry(name).or_default().push(rank);
            arm_div.entry(name).or_default().push(div);
            test_world.insert(name, wm_test);
        }

        // KL-distilled linear student on no-ul questions, both splits.
        let noul_train = noul(&train.iter().collect::<Vec<_>>());
        let noul_test = noul(&test.iter().collect::<Vec<_>>());
        let noul_cal = noul(&cal.iter().collect::<Vec<_>>());
        let data: Vec<(Vec<f64>, Vec<f64>)> = noul_train
            .iter()
            .map(|s| (features(s), teacher_probs(&rlcd, &config, s)))
            .collect();
        let record =
            fit_softmax_student(8, noul_train[0].truth.len(), &data, 400, 0.1).expect("student");
        let student = record.student;

        let score_split = |rows: &[&Sample]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut kl = Vec::new();
            let mut tv = Vec::new();
            let mut sb = Vec::new();
            let mut tb = Vec::new();
            for s in rows {
                let teacher = teacher_probs(&rlcd, &config, s);
                let sp = student.probs(&features(s)).expect("student");
                kl.push(kl_divergence(&teacher, &sp).unwrap_or(f64::NAN));
                tv.push(tv_distance(&teacher, &sp).unwrap_or(f64::NAN));
                tb.push(brier(&teacher, &s.truth));
                sb.push(brier(&sp, &s.truth));
            }
            (kl, tv, sb, tb)
        };
        let (kl, tv, sb, tb) = score_split(&noul_test);
        let (s_brier, _) = mean_se(&sb);
        let (t_brier, _) = mean_se(&tb);
        let (kl_mean, _) = mean_se(&kl);
        let (tv_mean, _) = mean_se(&tv);
        student_brier_test.push(s_brier);
        teacher_brier_test.push(t_brier);
        student_kl.push(kl_mean);
        student_tv.push(tv_mean);
        paired_student.push(s_brier - t_brier);

        let (kl_c, tv_c, sb_c, tb_c) = score_split(&noul_cal);
        let (s_brier_c, _) = mean_se(&sb_c);
        let (t_brier_c, _) = mean_se(&tb_c);
        let (kl_c_mean, _) = mean_se(&kl_c);
        let (tv_c_mean, _) = mean_se(&tv_c);
        student_brier_cal.push(s_brier_c);
        teacher_brier_cal.push(t_brier_c);
        student_kl_cal.push(kl_c_mean);
        student_tv_cal.push(tv_c_mean);
        paired_student_cal.push(s_brier_c - t_brier_c);

        let (e_s, e_s_se) = paired_worlds(&test_world["rlcd-ensemble"], &test_world["rlcd-single"]);
        let (p_v, p_se) = paired_worlds(
            &test_world["satisficing-pcnl"],
            &test_world["rlcd-ensemble"],
        );
        let (h_v, h_se) = paired_worlds(
            &test_world["satisficing-hitrun"],
            &test_world["rlcd-ensemble"],
        );
        paired_e_s.push(e_s);
        paired_pcnl.push(p_v);
        paired_hit.push(h_v);
        println!(
            "family={family} distillation noul_train={} noul_test={} noul_cal={} student_kl={kl_mean:.5} student_tv={tv_mean:.5} student_brier={s_brier:.5} teacher_brier={t_brier:.5} paired_delta={:+.5} cal_kl={kl_c_mean:.5} cal_tv={tv_c_mean:.5} cal_student_brier={s_brier_c:.5} cal_teacher_brier={t_brier_c:.5} cal_paired_delta={:+.5} pcnl_accept={}/{} hitrun_accept={}/{} hitrun_in={}/{} ensemble_minus_single={e_s:+.5}±{e_s_se:.5} pcnl_minus_ensemble={p_v:+.5}±{p_se:.5} hitrun_minus_ensemble={h_v:+.5}±{h_se:.5}",
            noul_train.len(),
            noul_test.len(),
            noul_cal.len(),
            s_brier - t_brier,
            s_brier_c - t_brier_c,
            pcnl_accept.0,
            pcnl_accept.1,
            hit_accept.0,
            hit_accept.1,
            hit_in.0,
            hit_in.1
        );
        let secs = started.elapsed().as_secs_f64();
        wall.push(secs);
        println!("family={family} wall_s={secs:.1}");
    }

    for (name, vals) in &arm_brier_test {
        let (m, s) = mean_se(vals);
        let (cm, _) = mean_se(arm_brier_cal.get(name).expect("cal"));
        let (im, _) = mean_se(arm_in.get(name).expect("in"));
        println!(
            "aggregate arm={name} brier_test_mean={m:.5} se={s:.5} brier_cal_mean={cm:.5} in_region_mean={im:.3}"
        );
    }
    for name in arm_brier_test.keys() {
        let (dm, dse) = mean_se(arm_div.get(name).expect("div"));
        let (rm, rse) = mean_se(arm_rank.get(name).expect("rank"));
        println!(
            "aggregate arm={name} diversity_tv_mean={dm:.4} se={dse:.4} eff_rank_mean={rm:.3} se={rse:.3}"
        );
    }
    let (sm, sse) = mean_se(&student_brier_test);
    let (tm, _) = mean_se(&teacher_brier_test);
    let (sd, sdse) = mean_se(&paired_student);
    let (klm, _) = mean_se(&student_kl);
    let (tvm, _) = mean_se(&student_tv);
    let (scm, _) = mean_se(&student_brier_cal);
    let (tcm, _) = mean_se(&teacher_brier_cal);
    let (sdc, sdcse) = mean_se(&paired_student_cal);
    let (klcm, _) = mean_se(&student_kl_cal);
    let (tvcm, _) = mean_se(&student_tv_cal);
    println!(
        "fidelity split=test student_brier_mean={sm:.5} se={sse:.5} teacher_brier_mean={tm:.5} paired_delta_mean={sd:+.5} se={sdse:.5} kl_mean={klm:.5} tv_mean={tvm:.5}"
    );
    println!(
        "fidelity split=cal student_brier_mean={scm:.5} teacher_brier_mean={tcm:.5} paired_delta_mean={sdc:+.5} se={sdcse:.5} kl_mean={klcm:.5} tv_mean={tvcm:.5}"
    );
    for (name, vals) in [
        ("ensemble_minus_single", &paired_e_s),
        ("pcnl_minus_ensemble", &paired_pcnl),
        ("hitrun_minus_ensemble", &paired_hit),
    ] {
        let (m, s) = mean_se(vals);
        println!("paired {name} delta_mean={m:+.5} se={s:.5}");
    }
    let (wall_mean, _) = mean_se(&wall);
    println!(
        "r14=scope declared R9 world split; linear softmax student on teacher-independent surface features; shifted readout = calibration split"
    );
    println!("seed_wall_clock_mean seconds={wall_mean:.1}");
    println!("runtime_ok");
}
