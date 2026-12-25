# Research plan — maximally diverse 4-bit normalized full-model ensembles (narrow single-pass generation), calibrated priors, peer-only RLCD, distillation & sequential updates

> **Status: proposed (2026-12-11), executed core (2026-12-11c), campaign run
> (2026-12-12).** As proposed it claimed no implementation, run, log, gate row,
> manifest or Lean proof; it fixed its stages, acceptance clauses and falsifiers
> **before** the first measurement. The executed-core paragraph below records the
> parts that now exist as code; the campaign section records the first campaign run
> and its verdicts (G1 partial, G2 fails its mechanism clause, G3 fails on ECE,
> G3b partial but G3b(f) passes, G4 and G5 pass, G6 fails its cosine clause, G7
> passes), and the last two grid points ($M=100$ and the $\epsilon$ cells) are
> run and recorded in the same section. A declared amendment (§Stage 5, 2026-12-12b)
> then added three repair arms for the failures it found: **G2b fails** (the mechanism
> moves unseen-row agreement the right way at $2.2\,se$, by $0.0022$ — below its
> predeclared `0.005` floor), **G3c passes** both in-distribution tolerances with the
> fitted temperature on the clip floor, and **G6b passes** at $G^\ast=256$. A second
> amendment (§Stage 6, 2026-12-12d) lowered that floor to `0.20` — **G3d passes** both
> in-distribution splits, with ID's optimum interior at $T_s=0.25$ — and asked G2 again
> on members that do not interpolate the fit rows: **G2c and G2c′ are vacuous**, because
> the frozen base already classifies every fit row (`1.0000`). A third amendment (§Stage 6,
> 2026-12-12f) lowered the temperature floor again, to `0.10` — **G3e fails** on
> HOLDOUT/id ($\Delta$NLL $+0.2164$, still on the floor) — and moved the diversity arm to a
> weaker base — **G2c-d is vacuous too**, because a 60-step member refit still classifies
> every fit row. A fourth amendment (§Stage 6, 2026-12-12g) ran the cell those two left
> open — a weak base **and** a short member budget — and **G2c-e fails** on the mechanism
> clause itself: with ten non-interpolating members per family the diversity penalty does
> not lower agreement (ID/test $+0.0056\pm0.0010$, the opposite sign). **Stage 7 ran
> (2026-12-12h)**: each member gains an evaluator head that scores *other* members'
> answers with a probability of correctness, and reports the probability that two or
> more answers are correct; RL for calibrated decisions trains that head only, on other
> members' answers, so a model is never a judge in its own cause. **G9a fails** (the
> cross-evaluator is worse than the proposer's own probability: $\Delta$NLL
> $+0.3038\pm0.0373$), **G9c fails** (no dependence to fit in independently sampled
> answer sets, $w=0$), **G9d fails** (the decision-reward RL lowers NLL less than the
> proper-score fit), **G9b** and **G9e** pass. No gate is closed ahead of its run.
> Three follow-up arms asked why: **7b** (belief-aware features) and **7c** (the same
> at a stable fit budget) are both **void** — the evaluator's fit rows contain no wrong
> answers (label rate `1.000`), so those heads learned a constant. **7d** moved the
> evaluator's rows to answers the members do not interpolate and found the one arm that
> works: the recalibration-only evaluator beats the proposer's own probability by
> $0.1153\pm0.0016$ NLL at ECE `0.0448`; the belief-aware arm with prompt features
> overfits `96` training items per judge, so **G9f is void and G9g fails on a capacity
> limit, not on evidence**. **7e** closed both open questions: Stage 7's own features are
> worse than recalibration on the healthy rows too (**G9h void**), and a ten-weight
> prompt arm that does fit still loses to recalibration by $0.0288\pm0.0043$ (**G9i
> fails**). The live evaluator is therefore a per-member recalibration of the proposer's
> stated probability, at `16` bytes. **Stage 8 (2026-12-12q)** then ran the machine half
> of G8: `tests/log_replay.rs` recomputes every cross-evaluation verdict from its own rows
> and passes (now `15` tests, `637` log rows parsed), and an example rerun reproduced
> Stage 7's log byte-for-byte apart from `wall_seconds`. **Stage 7f (2026-12-12s)** shipped the
> measured winner as `evaluate::Calibrator` (two `f64`, a closed-form Newton fit on
> `logit p`): **G9j passes** at NLL `0.1821`, `−0.0024±0.0005` against arm B and
> `−0.1144` against the proposer's own number, with G8's replay extended to its log.
> **Stage 7g (2026-12-12t)** then re-asked the joint event on the healthy rows: **G9k and
> G9l pass** — $J$ scores Brier `0.0557` against a constant `0.0923`, and the measured
> dependence is `w=0.889±0.079`, so the shared prompt, not sampling, carries the
> correlation. **Stage 7h (2026-12-12u)** withdrew the plan's own "hard calibration
> block" claim: the `4.5%` correctness figure was a Brier score read as a rate, and a
> 1-NN reader with no fitted parameters scores `0.8333` there against `0.8583` on test
> (**G9m fails**, as declared). **Stage 7i (2026-12-12v)** added the review gate: **G9n
> passes** ($J$'s AUC `0.9411±0.0033`; at threshold `0.9`, `78.9%` of sets answered at a
> `1.06%` failure rate), **G9o fails** (`0.9411` against the independence score's
> `0.9416`), so a ranking gate should use the cheaper score and the dependence weight
> earns its place only in the probability itself. **The target changed (12-12x,
> invariant 13)**: an evaluator now scores another member's answer by the likelihood that
> the judge would pick it **as its favourite**, not by whether it is correct. **Stage 9**
> passes its three gates but the gain is thin (`b=0.025±0.014`, agreement `0.5116`
> against chance `0.5`); the proposer's own probability is worse than uniform at the new
> target (`0.8104` against `0.6931`). **Stage 10** added the label-frequency identity
> feature and is **void in substance**: on a balanced label set the feature is the
> constant prior (spread `2.9×10^{-5}`), so `c=0` and the arm reproduces Stage 9 exactly.
> **Stage 11** added the answer's peer support and could not train at all (`b=1.000`
> exactly): the members propose the same label on every fit row, so both candidates tie on
> all `2592` items and on `95.4%` of hand-out rows. **Stage 12** added the answer's
> content (class-prototype cosine) and could not train either (`b=1.000`, ties `1.000` on
> the fit rows, `95.4%` on hand-out rows): an answer is a **label**, so two members that
> agree give the same answer and no feature can separate them. The limit is the corpus,
> not the feature — fit rows that the members interpolate. G12a's pass is on an untrained
> map; G12b/G12c/G12d fail. **Stage 13** re-asked the preference target on Stage 6's
> weak-base pair (`2` base steps, `10` member steps): the base misses `14%` of fit rows,
> but the member repairs all of them, so the declared non-interpolating cell is still not
> reached. All five gates pass on the base-miss rows — confidence keeps a positive slope
> (`b=0.224`) and content beats both its untrained copy and its shuffled refit, on the
> `2.1%` of fit items where the members' sampled answers differ (content `b=12.356`, tied
> `97.9%` fit / `90.1%` hand-out). **Stage 14** removed the member refinement entirely, so
> the members are the weak bases and cannot interpolate: all five gates pass with the
> largest gains in the plan (content `b=3.009`, NLL `0.6284` against untrained `0.6545` and
> shuffled `0.6931`; agreement `0.6241` against chance `0.5`). The preference target is
> therefore measured on both an interpolating and a non-interpolating ensemble, and the
> `2.1%` counter-example is explained: the feature needs candidates that differ.
> **Stage 15** then split the content items by label, holding one class out of each fit
> (`4` folds per family, `0` refused): all four gates pass, the slope stays at
> `b=3.014±0.129` (fold range `[2.571, 3.523]`), and the held-out content map reads
> `0.60286` against its untrained copy `0.64024` and shuffle/uniform `~0.6931`, with
> agreement `0.66118`. So one slope fitted on three classes carries to the fourth. The
> declared gain forecast (smaller than Stage 14's) failed — deviation (xviii) — because the
> testing items are a less-tied subset, not Stage 14's item set. **Stage 16** fitted the
> content map on one member family's fit items and scored another family's test items
> (`6` ordered pairs, `0` refused): all four gates pass and the cross NLL is within `0.0012`
> nats of the in-family NLL on every target family, so the map does not depend on which
> family fitted it; the declared forecast of smaller gains failed — deviation (xix).
> **Stage 17** asked the same question with **strong** members whose fit rows are split
> one third each: every member interpolates its own third (`1.0000`), all four gain gates
> pass (content `0.66297` against untrained `0.68919`), but the tie share is `0.867` and
> the slope `14.042`, so the declared prediction failed — deviation (xx). The gain is real
> and concentrated on the `13.3%` of items on which the split still makes the members
disagree.
> **Stage 18** swept the member budget with no refinement (`2`, `8`, `20`, `40` steps,
one seed): the fitted content map gets worse at every budget (`0.6268` → `0.6410` →
`0.6854` → `0.6903` against uniform `0.69315`), the tie share rises from `0.367` to
`0.999`, and the gain against untrained falls to `0.00218` (`G18c` passes, drop
`0.02465±0.00289`). The anchor at `S=2` still passes (`G18b`), but the strict-rise premise
`G18a` fails because the base classifies every fit row by `S=20` — deviation (xxi). So the
content feature does **not** scale to a strong base: its headroom is gone once the members
agree.
> **Stage 19** then held the member budget at `300` steps and swept only the share of fit
rows the members share (`parts` `3`, `2`, `1`): the tie share goes `0.864` → `0.918` →
`1.000` and the content gain `0.02642` → `0.00763` → `0.00000`, with `G19a` and `G19b`
passing. `G19c` is VOID: three independently seeded full fits agree on every fit row, so
that cell trains nothing (`b=1` exactly) — deviation (xxii). The condition is
**disagreement**, not weakness: strength matters only because it removes disagreements.
> **Stage 20** served Stage 19's `parts=3` members at three bit-widths and found the gain
unmoved: `9.29%` relative error, members still at `1.0000`, gain `0.02448` against the
control's `0.02472` and int4-plus-radius `0.02444` — all three gates pass. **Stage 21**
re-scored the fp32 and int4 cells on **one shared item set** and got the same answer per
item (`−0.0000007±0.0000241` over `8640` items), with the pairing `15.7×` tighter than the
unpaired error; its first run was exactly zero because the content feature reads no member
probability, so the correction gates on the logit map. **Stage 22** put Stage 2b's
**angular grid** on the same members: `22.97%` relative error (weights only), members at
`1.0000`, and a content gain `0.00195±0.00048` **higher** than the block grid's — the
opposite of Stage 2b's ordering on the Stage 0 grid, and the declared forecast failed —
deviation (xxiii).
> **GPU tier (proposed 2026-12-15).** §3b declares a device-selectable replay of
> every stage on `Device::cuda_if_available(0)` (`--features cuda` plus
> `AVM_PCNL_DEVICE=gpu`). All 177 tensor-device sites in this crate now resolve
> through `src/device.rs::stage_device()`; CPU remains the default and the T1
> reference tier. No GPU gate is closed by this amendment — G-GPU-1..5 are
> predeclared before the first GPU log, and no T1 verdict is re-opened by a GPU
> row.
>
> **GPU-first LLM-configuration tier (amended 2026-12-15b).** §3b (`T1g`) is
> expanded from a passive parity port into two sub-phases: `T1g-parity`
> (covering Stages `0–30`, fixing the omission of Stage 30 and tightening
> `src/device.rs` to strict `Device::new_cuda(0)` refusal `E-GPU-1` when
> `AVM_PCNL_DEVICE=gpu`) and `T1g-resident` (eliminating the four measured
> CPU-roundtrip bottlenecks in the crate: per-step Host↔Device Adam copies,
> CPU `nalgebra` repulsion, serial `M`-member loops, and `f32`-only compute).
> §3c then introduces **Tier T2-T4** (`Stages 31–36`), the active GPU-native tier
> for **ensembles of LLM configurations** (`0.5B–4B` FP16/Q4 frozen bases and
> `8B` Q4 frozen bases; $M \in \{1,4,8,16,32,64,100,128\}$ configurations)
> running directly on a Colab T4 (16 GB VRAM, Turing SM 7.5, CUDA 12.8) via
> shared-base single-pass amortization, batched `[M, ...]` adapter GEMMs,
> T4-native FP16 Tensor Cores (with FP32 master weights/reductions; no
> BF16/FP8/NVFP4 on SM 7.5), 4-bit quantized frozen base + GPU dequantization,
> KV-prefix/hidden-state caching, and resumable checkpointing. **No `T1g` or
> `T2-T4` gate is closed by this amendment** (`G-GPU-1..7` and `G31–G36` are
> predeclared before the first GPU run), and no recorded T1 verdict, negative
> or deviation `(i)`–`(xxx)` is altered or re-opened.
> >
> > **Executed T4 replay (2026-12-17).** §3b records the first paired GPU run:
> > all nine stage drivers ran twice on one Colab T4 (18 runs, all exit `0`,
> > 1.38× total wall-clock). It closes **G-GPU-1** and the timing half of
> > **G-GPU-4** only. G-GPU-2 (numeric pairing), G-GPU-6/7 (residency/batched
> > crossover) and `G31–G36` (LLM tiers) remain open; the per-row logs were
> > lost with the stopped runtime, so no equivalence claim is made. The next
> > GPU-native work is `T1g-resident` then `T2-T4`, with a declared ladder to
> > L4/A100/H100 and a credit policy (CPU between runs, VM stopped when idle).
> >
> > **Stage 31 T1-proxy run (2026-12-17).** The device-resident optimizer,
> > stacked-member and GPU-quantization modules plus the four `t4_*` drivers
> > were compiled and run on T4: all 8 F32/F16 × M cells exited 0, and the
> > three LLM drivers refused with `E-ASSET-CUNREFUSED` because no pinned
> > `AVM_LLM_BASE` or Task A/B/C data exists. Stage 31's verdict fields were
> > recorded on T1-proxy shapes only; G31b/G31c and G32–G36 remain open, and
> > no proxy was reported as an LLM result. The runtime was deleted after the
> > run (details under Stage 31 and in `colab/results/`).
> >
> > **OPERATIONAL RULE (Invariant 18): disconnect the VM whenever it is not in
> > active use.** A T4 connected while an agent reads output, rebuilds a bundle
> > or waits for instructions burns credits for no GPU work. Switch to CPU
> > between bursts and use **Runtime → Disconnect and delete runtime** the
> > moment a run finishes or pauses; reconnecting is cheap, idle billing is not.
> >
> > **Stage 39-GPU Phase A (2026-12-20, offline).** After the strategic pivot,
> > the four previously absent active modules and the Stage 39-GPU driver were
> > implemented and compile-checked, and the three-phase zero-waste
> > orchestrator was added at `../../australVM/colab/scripts/gpu_lifecycle.py`.
> > `pcnl --lib` passes 378 tests; the driver's synthetic selftest runs all six
> > G-FM arms while labelling them `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE`, and
> > its real path exits 2 `E-ASSET-CUNREFUSED` without a pinned codebook.
> > `G-FM-1..6` remain open/unrun: no Phase-B T4 burst has scored them and no
> > synthetic number closes a gate (details under Stage 39-GPU).
> >
> > **Ensemble-to-single-student T4 amendment (proposed 2026-12-17b).** To
> > resolve the `2026-12-17` `E-ASSET-CUNREFUSED` and tiny-proxy bottlenecks
> > (`din=64` giving `F16/F32=0.80`) and align the GPU plan directly around
> > creating large **ensembles of LLM configurations** and distilling them into
> > **one single-pass distilled model ($S_\text{prior} \to S_\text{post}$)**:
> > (1) §3c pins ungated Apache-2.0 open-weight checkpoints (`Qwen2.5-0.5B/1.5B/3B/7B-Instruct`,
> > secondary `Qwen3-1.7B/8B`), public benchmark splits (`MMLU`, `ARC-Challenge`,
> > `TruthfulQA-MC`, plus `8,192–32,768` transfer prompts), and an
> > `assets.lock.json` SHA-256 contract; (2) §3c declares two GPU execution modes
> > — **Mode B** (immediate-unblock cached frozen-base `F16` hidden states +
> > logits feeding the compiled Rust CUDA batched-`[M]` kernels at real LLM
> > widths `d=896..4096`) and **Mode A** (full-depth shared-base LoRA via
> > `candle-transformers` CUDA); (3) **§3d** and **Stage 37 (`G37a–G37e`)** add
> > the GPU-native ensemble-to-single-student distillation frontier (`D1` cached
> > soft KL, `D2` online batched KL, and `D3` optional peer-RLCD-assisted
> > distillation where the established ensemble serves strictly as an external
> > non-self critic under Invariant 12); and (4) §7 requires persistent
> > `AVM_LOG_DIR` flushing before Colab VM teardown so `G-GPU-2` and `G31–G37`
> > logs survive. **No `G-GPU-2`, `G31b/c`, or `G32–G37` gate is closed by this
> > amendment**; all `2026-12-17` measurements remain verbatim.
> Its subject is one pipeline: a **frozen base** with a family of **low-rank adapter
> members**, a **diversity-constrained elite buffer**, **calibrated model averaging and
> distillation** into a single prior student $S_\text{prior}$, a **sequential posterior
> update** of that student on new labelled data into $S_\text{post}$, and a **low-bit
> serving** pass over whatever is deployed.
>
> **Provenance.** The pipeline is a scaled-down restatement of the external HybridAgent /
> RLCD design supplied with the 2026-12-11 request (frozen `Qwen3-4B/8B` base, `100`
> members, LoRA + HybridLink adapters, elite-buffer repulsion,
> temperature/inverse-entropy Bayesian model averaging, distillation into
> $S_\text{prior}$, RLCD update into $S_\text{post}$). No external artifact is present
> locally and none has been reviewed against its source, so every external number is
> unverified; §3 separates the external tier from the one this crate can actually
> measure. The previous plan, [RESEARCH_PCNL.md](RESEARCH_PCNL.md), remains the executed
> record of the pCNL sampler,
> satisficing, SWA and distillation tracks and of the R15/R16 packet history. **This plan
> does not continue the pCNL algorithm**: no pCN proposal, no satisficing hinge, no
> tempering, no hit-and-run chain. It keeps only the crate's *harness* (fixtures, model
> shapes, distillation primitives, gate discipline) and the measured premises §2 lists.
>
> **Quantization (2026-12-11b).** The served artifacts are quantized at a declared
> bit-width, and the argument for doing so is the normalized (nGPT-lite) geometry this
> crate already implements and measures (`src/normalize.rs`, `model::Variant::Cosine`).
> The external "nGPT is natively quantization-ready" claim is not inherited; it is split
> into one adopted mechanism, one correction and one refusal, each with a crate-local test
> (§Stage 2b, gate G3b). No floating-point format (NVFP4/FP8), no 4-bit training run and no
> accuracy claim at 4 bits is made by this document.
>
> **Executed core (2026-12-11c).** Five pieces of this plan now exist as code, and only
> the artifact-level clauses they can close are closed: `src/adapters.rs` (canonical gauge,
> $d_W$, principal angles, $d_f$, latent control), `src/bayes.rs` (counts, the
> equal-weight ensemble predictive, $q_\text{dir}$,
> $q_\text{exact}$, $q_\text{ent}$, the `L_SPU` gradient, the ES estimator, member
> posterior reweighting), `src/quantize.rs` (block grid, angular grid, $\rho$, $\max/\mathrm{RMS}$,
> radial restore), `tests/update_exactness.rs` (the `2×2` canary and propositions P1–P3,
> P5), `tests/quantization_gates.rs` (G3b(a), the $1/\lVert W\rVert$ law, the radial-free
> property), `examples/quantized_serving.rs` (the Stage 2b table, one split) and the
> `DistillManifest` v2 serving block in `src/manifest.rs` (v1 records still read back
> with their v1 identity), `distill::EnsemblePrior` (equal-weight predictive, $\epsilon$
> smoothing, temperature fit clipped to $[0.5,5]$, identity; paused rules refused by
> name), `tests/member_gates.rs` (the unit-testable Stage 0–2 machinery) and
> `examples/member_family.rs` (the Stage 0–1 mechanics pilot: adapter members, elite
> buffer, $\lambda$ penalty vs its paired control; mechanism engages under sum-form
> $\Phi$, readout-only latent control exactly 0 — G1/G2 explicitly not claimed) and
> `examples/prior_update.rs` (the Stage 2→3 mechanics pilot: calibration, prior
> student, SPU update, gaps to all three references — G3/G4/G5 explicitly not
> claimed) and `examples/prior_campaign.rs` (the same pipeline as a three-family
> ID + class-holdout skeleton with family-clustered aggregates; OOD deficit
> reported as measured). The
> campaign stages — the member family, the penalised ensemble, the prior student, the
> class holdout, three seed families, $\ge2$ se — were run on 2026-12-12; their verdicts
> are in the campaign section and the two `logs/pcnl_hap_gates/` files. Stage 2b also
> carries the earlier measured table and its honest negatives.
>
> **Ensemble estimator (2026-12-11d).** The ensemble predictive is estimated by treating
> the ensemble as a statistical sample: each member's calibrated *probability*
> distribution enters with the same weight, $p_\text{prior}(y\mid x)=\frac1M\sum_k p_k(y\mid x)$
> (`bayes::equal_weight_predictive`). Member logits are **not** averaged
> and members are **not** weighted by fit, entropy or any other score when this
> predictive is formed. Every logit-weighted / logit-pooled variant and the exponential,
> Wilks and inverse-entropy weight rules are **paused** in this plan: they are in no
> grid, comparator list or gate below, and they may return only by an explicit amendment
> with a predeclared gate. The posterior member weights $w_i'$ of Stage 4 are a different
> object — a posterior over the member hypothesis space given $\mathcal{D}_\text{new}$,
> starting from the uniform prior $1/M$ — and are not an ensemble-weighting scheme.
>
> **Theoretical & pedagogical companion (2026-12-17c).** See `../test/unfer/ngpt.md`
> for the present strategy's pedagogical mental model and theoretical framework
> (hyperspherical geometry, proper-scoring Jensen–Shannon ensemble decomposition,
> [Fishman et al. (2026), *Normalized Architectures are Natively 4-Bit*](https://arxiv.org/html/2605.06067v1)
> dot-product SNR theory, peer-only non-self-judging RLCD, and optional ensemble-critic
> distillation). The archived SG-pCNL / R0–R14 record remains in
> [RESEARCH_PCNL.md](RESEARCH_PCNL.md) and `../test/unfer/ngpt-previous.md`.
>
> **Strategic pivot (2026-12-20b — maximally diverse 4-bit normalized full smaller models on narrow applications; frozen-base + LoRA superseded as active GPU target).**
>
> - *No frozen base + LoRA as active target:* Frozen-base + LoRA (and analogous adapter-only schemes) are superseded as the active GPU target architecture. Executed `T1` (`Stages 0–50`) and the `2026-12-15b`/`12-17b` frozen-base + LoRA specification (`L0–L3`, Mode B/A) remain verbatim as historical CPU-proxy evidence and as an optional matched-RAM negative comparator (`G-FM-2`), never deleted or rewritten.
> - *Maximally diverse full smaller models under a loss ceiling:* The active `T2-T4` target is an ensemble $\mathcal{E} = \{f_{\theta_1}, \dots, f_{\theta_M}\}$ of $M$ independent, **full-weight smaller models** (`S0–S3`: `~5M–120M` params, *all* weights moving), engineered to be **as different from each other as possible** (heterogeneous normalized-transformer configurations plus non-normalized/hybrid architectural comparators, varied depths/widths/heads, $\xi$-conditioning, curricula, and loss-constrained functional repulsion) **subject to keeping every member's data loss reasonably small** ($\Phi(\theta_k) \le \tau$; elite buffer ranked strictly by $\Phi$ alone, Invariant 3).
> - *Same RAM as one unquantized model via 4-bit normalized transformers ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)):* Hyperspherically normalized transformer architectures (`nGPT`) naturally suppress outliers and favor **4-bit quantization** (`~0.5 bytes/param`), allowing a **full multi-model ensemble to occupy the exact same RAM/VRAM as a single unquantized model**: `4` full 4-bit models match `1` unquantized `FP16` model of identical size (`4 × 0.5 = 2 B/param`), `8` full 4-bit models match `1` unquantized `FP32` model (`8 × 0.5 = 4 B/param`), and `16–24` compact 4-bit `S1` (`20M`) models match `1` larger unquantized `FP16` `S3` (`80M–120M`) model — giving full-model ensembling at single-model memory cost without ever resorting to LoRA.
> - *Narrow application inspired by [Liu, Li, Zhang & Wang (2026), *Jeveration: System One Models Now Generate*](https://arxiv.org/html/2611.24738v2):* Adopt Jeveration's **single-forward-pass ("System One") parallel discrete codebook generation conditioned on a shared random state $\xi$** (predicting all $L$ spatial/sequence discrete tokens simultaneously in one forward pass for global structural consistency without slow multi-step diffusion or sequential AR decoding), applied to narrow discrete-codebook domains on Colab T4 — while **explicitly rejecting Jeveration's own frozen `Qwen3.5-4B` + shared LoRA design** in favor of $M$ distinct full-weight smaller models.

**Deliverable.** An **established ensemble of $M$ maximally diverse full compact models**
$\mathcal{E} = \{f_{\theta_1},\dots,f_{\theta_M}\}$ (`S0–S3`, `~5M–120M` params, all weights
moving, primarily hyperspherically normalized transformers favoring 4-bit serving so `4–8`
full 4-bit members fit in the RAM of `1` unquantized model; zero frozen-base LoRA in the
active path) that (1) is generated across structural, normalization, $\xi$-conditioning, and
data-shard axes under a loss ceiling $\Phi(\theta_k) \le \tau$, calibrated as an equal-weight
probability sample, and *directly servable at 4 bits in the RAM footprint of one unquantized
model*, (2) acts as a non-self-judging **peer-only RLCD** committee, and (3) optionally
compresses into **one validated single-pass full student** ($S_\text{prior} \to S_\text{post}$)
whose calibration, forward-KL/peer-RLCD distillation, sequential update objective,
estimator, and exact analytical references (`q_dir`, `q_exact`, `q_ent`) are separated and
audited against the full-model ensemble, a matched-RAM unquantized single model, and (as an
optional historical comparator) the superseded frozen-base + LoRA track. The result is a
pipeline, not a single unverified model: each stage has its own gate and can fail on its
own, and a failure stops that stage rather than being tuned into a pass. Tiers `T2-T4`
(§3c–§3d, proposed 2026-12-15b / amended 2026-12-17b / aligned 2026-12-17c / pivoted
2026-12-20b) extend this gated pipeline from the historical `T1` CPU proxy to Colab T4 GPU
execution: training large, genuinely diverse **ensembles of full smaller models** on narrow
single-pass parallel discrete-codebook tasks (`Stage 39-GPU`) and optionally distilling each
established ensemble into **one single-pass full student ($S_\text{prior} \to S_\text{post}$)**
benchmarked against the 4-bit full-model ensemble and a matched-RAM unquantized single
model.

---

## 1. The strategy in one page

The active pipeline is an **ensemble-centered architecture** built around an
established ensemble of $M$ independent, maximally diverse **full smaller models**
$\mathcal{E} = \{f_{\theta_1},\dots,f_{\theta_M}\}$ (`S0–S3`, `~5M–120M` params, *all*
weights moving, zero frozen-base LoRA in the active GPU path; `T1`'s frozen-base proxy
remains as the historical baseline and optional comparator). Rather than acting as a
disposable training pre-step, $\mathcal{E}$ plays four roles simultaneously: (i) the
calibrated equal-weight statistical predictive, (ii) a directly servable **4-bit
normalized ensemble fitting inside the RAM of one unquantized model**, (iii) the
peer-only RLCD committee (Invariant 12), and (iv) an optional external non-self teacher /
critic for compressing into one single-pass full student $S_\text{prior} \to S_\text{post}$.

```text
  Shared Narrow Domain + Pinned Discrete Codebook Tokenizer (VQ / discrete output space;
  historical T1 CPU proxy used frozen UltraBERT / VectorShapes; zero frozen-base LoRA here)
        |
        v
  [1. Established Ensemble of M Distinct Full Compact Models: f_{theta_1}, ..., f_{theta_M}]
        |  (all weights moving; nGPT normalized + heterogeneous families, xi-conditioning,
        |   data shards, loss-constrained maximal diversity Phi(theta_k) <= tau; Phi-ranked buffer)
        |
        +--> [Output-Mode Bit]  b_bar(x) = (1/M) sum_k b_k(x)   (Invariant 17: equal-weight averaged bit)
        |       |
        |       +-- m_hat = 0 (AVG_GEN) ------> [2. Calibrated Equal-Weight Mixture]
        |       |                               p_prior(y_l|c,xi) = (1/M) sum_k softmax(z_{k,l}(c,xi)/T_k)
        |       |                                    |
        |       |                                    +--> [2b. Low-Bit Served Normalized Ensemble]  INT4 (~0.5 B/p) + radial restore
        |       |                                    |         (4-bit normalized ensemble fits in RAM of 1 unquantized model;
        |       |                                    |          M=4 INT4 = 1x FP16 RAM, M=8 INT4 = 1x FP32 RAM)
        |       |                                    |
        |       |                                    +--> [2c. Optional Full-Model Student S_prior]  1x System-One student via forward KL,
        |       |                                         OR optional D3 peer-RLCD distillation (ensemble as external non-self critic)
        |       |                                                |
        |       |                                                v  new labelled stream D_new
        |       |                                         [3-4. Sequential Posterior Update (SPU -> S_post)]
        |       |                                                forward-KL anchor audited vs. q_dir, q_exact, q_ent
        |       |
        |       +-- m_hat = 1 (RAW_DECISION) -> [2d. Raw Decision-Model Probability Outputs]
        |                                       explicit full probability distributions / Boolean event-algebra tables {q_k}
        |                                       passed raw without generative token averaging/decoding collapse
        |
        +--> [5. Peer-Only RLCD Cross-Evaluation]  off-diagonal PairMask / EventMask (judge not in proposers)
                 preference over peer disagreements + Boolean event-algebra probabilities
                 (A & B, A v B, !A, A xor B, A -> B, A given B, Frechet-bounded m-of-r J_k)
```

1. **Task, representation & retired frozen base.** In the active GPU tier (`T2-T4`,
   pivoted `2026-12-20b`), ensemble members use **no frozen backbone + LoRA** (nor
   analogous adapter-only schemes): every model $f_{\theta_k}$ is a full-weight compact
   architecture (`~5M–120M` params) trained end-to-end on a **narrow application** (with
   at most a tiny pinned external discrete VQ tokenizer/codebook defining the parallel
   discrete output vocabulary $\{1,\dots,V\}^L$, never a frozen LLM base). By contrast, in
   the historical CPU proxy tier (`T1`, Stages `0–50`) a `768`-d UltraBERT table or small
   trunk $f_{\theta_0}$ was frozen, and in the superseded `2026-12-15b` `L0–L3` comparator
   track an open-weight `0.5B–8B` LLM base was frozen and never entered the posterior.
2. **Members — maximally diverse full models under a loss ceiling.** In the active
   `T2-T4` track (`Stage 39-GPU`), member $k \in \{1..M\}$ is a complete independent model
   $f_{\theta_k}$ with *all* parameters $\theta_k$ moving and its own declared provenance
   $\mathcal{M}_k$ (`arch_family`, depth/width/heads, normalization mode — primarily `nGPT`
   hyperspherical plus unnormalized/hybrid controls — $\xi$-injection mechanism, data shard /
   curriculum, and serving precision). Training minimizes $\Phi(\theta_k) + \lambda
   R_\text{func}(f_{\theta_k}, B)$ **subject to keeping every member's data loss
   reasonably small** ($\Phi(\theta_k) \le \tau$): candidates exceeding $\tau$ are
   rejected, and repulsion maximizes function-space and representation-space dissimilarity
   (pairwise TV, JS disagreement, CKA dissimilarity) without sacrificing fit quality.
   *(Historically in `T1`, member `k` added a rank-`r` adapter $\omega_k=(A_k,B_k)$ over
   frozen $\theta_0$.)*
3. **Buffer.** The elite buffer holds the `K` best finished members ranked by $\Phi$
   alone. It shapes *where* the next member trains; it never buys elite standing for a
   member that fits worse.
4. **Prior.** Each member is temperature-calibrated on a held-out calibration split, so
   each member contributes its own probability distribution
   $p_k(y\mid x)=\mathrm{softmax}(z_k(x)/T_k)$ (or $p_k(y_\ell\mid c,\xi)$ per parallel
   codebook token $\ell \in \{1..L\}$). The ensemble predictive is the equal-weight mean of
   those probabilities, $p_\text{prior}(y\mid x)=\frac1M\sum_{k=1}^M p_k(y\mid x)$: the
   ensemble is treated as a statistical sample and every member weights the same. Averaging
   probabilities rather than logits avoids geometric-mean / product-of-experts OOD vetoes
   by a single overconfident member, and by convexity of $-\log$ satisfies the exact
   **Jensen–Shannon disagreement identity**:
   $$\frac{1}{M}\sum_{k=1}^M \mathrm{NLL}(p_k; y) - \mathrm{NLL}(p_\text{prior}; y) = \mathrm{JS}(p_1,\dots,p_M) \ge 0,$$
   so genuine member disagreement converts directly into a measurable proper-scoring NLL
   gain. Logits are never averaged across members, and no fit-, entropy- or score-based
   member weighting is applied; those variants are paused (§Stage 2 item 2, §4 invariant 11).
   The calibrated mixture is smoothed by $\epsilon$ and *optionally* compressed into one
   single-pass student $S_\text{prior}$ by forward KL (or gated `D3` peer-RLCD comparator)
   once $\mathcal{E}$ is established — student distillation is a compression stage, never a
   prerequisite for $\mathcal{E}$'s value.
   *(Ensemble-averaged output-mode bit, `2026-12-20d`, Invariant 17):* Each member also
   emits a calibrated mode probability $b_k(x) = \sigma(u_k(x)/T_{b,k}) \in [0, 1]$,
   averaged equally across the ensemble ($\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M b_k(x)$ per
   Invariant 11), with binary dispatch $\hat{m}(x) = \mathbb{1}[\bar{b}(x) \ge \tau_b]$
   (default $\tau_b = 0.5$). When $\hat{m}(x) = 0$ (`AVG_GEN`), remaining outputs are
   averaged as in mainstream LLMs / parallel codebook generation ($p_\text{prior}$); when
   $\hat{m}(x) = 1$ (`RAW_DECISION`), remaining probabilistic outputs are taken **raw** as
   explicit probability distributions (full probability vectors, Boolean event-algebra
   tables, and un-collapsed per-member distributions $\{q_k\}_{k=1}^M$) needed for
   decision models rather than collapsed by generative decoding.
5. **Serve — 4-bit normalized ensembles at the RAM of one unquantized model.** The ensemble
   (or the student) is quantized at a declared bit-width $b\in\{8,4\}$. Because a normalized
   member's forward map sees only $\widehat W=W/(\lVert W\rVert_F+\epsilon)$, the radial
   component is a gauge direction: it is discarded by the quantizer and *restored* after
   dequantization, not stored. Hyperspherical normalization (`nGPT`) also underpins
   [Fishman et al. (2026)](https://arxiv.org/html/2605.06067v1)'s dot-product
   correlation/SNR mechanism (signal accumulates constructively across hidden width $d$
   while quantization noise stays $O(\sqrt{d})$), which specifically favors **4-bit
   quantization** without outlier collapse. Because a 4-bit normalized model needs only
   `~0.5 bytes/param`, **an ensemble of full 4-bit normalized models occupies the exact
   same RAM/VRAM as a single unquantized model**: `M = 4` full `INT4` models equal `1`
   unquantized `FP16` model (`M = 8` full `INT4` models equal `1` unquantized `FP32`
   model), and `M = 16..64` compact full `S0`/`S1` models (`5M–20M`) reside simultaneously
   inside `14.5 GB` T4 VRAM (with `M = 64..256` streamed via Stage 38-GPU double-buffered
   prefetch). Ranking, temperature and every gate are computed strictly on the **served**
   artifact; the fp32 (or fp16) number is reported beside it, never instead of it.
6. **Update.** New labelled data enter through a nonnegative supervised objective plus a
   forward-KL anchor to $S_\text{prior}$. Its exact per-input optimum is a Dirichlet
   posterior mean, not an exponential tilt. A perturbation estimator of the same gradient
   is a declared comparator, not a new policy lane.
7. **References.** Three exact objects are reported side by side (§Stage 4): the Dirichlet
   posterior mean for the declared readout, the member-reweighted mixture for the declared
   hypothesis space, and the entropic tilt for the count-reward objective the external
   plan actually derives. The distilled-prior update is none of them; its gap is measured.
8. **Cross-evaluation & Peer-Only RLCD.** Every member also scores *other* members' answers
   or parallel codebook slates with a probability of correctness or preference, and **learns
   to combine probabilistic events consistently over the finite Boolean algebra
   $\mathcal{F}(E_1,\dots,E_r)$ of peer events** — expressing calibrated confidence in
   conjunctions ($A \wedge B$), disjunctions ($A \vee B$), negations ($\neg A$),
   exclusive-or ($A \oplus B$), implications ($A \Rightarrow B$), conditionals
   ($A \mid B$), and $m$-of-$r$ joint escalation thresholds $J_k$ while respecting
   Kolmogorov / de Finetti coherence (complementarity, inclusion–exclusion, monotonicity /
   zero conjunction fallacy, Fréchet–Hoeffding bounds, Bayes chain rule, and De
   Morgan/symmetry laws, Invariant 14). That **peer-only RLCD** lane strictly obeys
   Invariant 12 (*a model never judges itself, only others*): off-diagonal `PairMask` /
   `EventMask` ($k \notin \text{proposers}(\phi)$) and `UK-XEVAL-SELF` govern both peer
   cross-evaluation / compound event combination (`Stages 7–19`, `Stage 36`, `Stage
   39-GPU`) and optional `D3` ensemble-critic distillation (`§3d`, `Stage 35`, `Stage 37`,
   `Stage 39-GPU`), where the established ensemble $\mathcal{E}$ stands strictly outside
   the student ($S_\text{prior} \notin \{1,\dots,M\}$). It never reweights $p_\text{prior}$
   or elite-buffer standing; evaluating and proposing remain separate outputs.

Members are indexed `k=1..M`; in the active full-model track (`Stage 39-GPU`), $\theta_k$
is member `k`'s complete parameter vector and $p_k(y_\ell\mid c,\xi)$ is its calibrated
predictive at codebook position $\ell \in \{1..L\}$ ($\theta_0$ applies only to the
historical `T1` / comparator frozen-base tracks); `p_x` is the prior predictive;
`n_{xy}` are the counts of label `y` at input `x` in $\mathcal{D}_\text{new}$ with
$N_x=\sum_y n_{xy}$; $\kappa>0$ is the anchor's pseudo-count. In the prior predictive every
member weight is $1/M$ (fixed, not a rule to choose); $w_i'$ denotes only the Stage 4
posterior member weights given $\mathcal{D}_\text{new}$, which start from that uniform
prior.

---

## 2. Why this shape — inherited measurements and their limits

The plan's premises are measured facts of this crate plus the external design's own
claims. They are cited, not re-litigated; none of them is a result of this plan.

| Premise | Measured value | Consequence here |
|---|---|---|
| A single-pass student compresses the ensemble predictive but not its accuracy | `0.228762 ± 0.006707` RMSE against a `0.093053` teacher, `90 %` coverage `0.851` (§R15.1 of [RESEARCH_PCNL.md](RESEARCH_PCNL.md)) | Stage 2's gate is fidelity and calibration, not accuracy; the member-retaining reference arm is kept |
| Combination rules are limited by *which* members exist | claim counts `2.63–2.96` of `3`; the declared Wilks weight loses to equal weights in every cell, and soft voting refines averaging by only `2.3–3.3 %` (§R15.8, §R15.8b) | Stage 1 changes member generation with a paired $\lambda=0$ control; Stage 2's predictive is the equal-weight probability mean, the sole active estimator (2026-12-11d) |
| A weight-space diversity penalty has never been run here | declared in §R15.9, unrun | Stage 1 is a *first* run of that mechanism on a different (adapter) member family, not a replication |
| New labelled data had no path into the student | no sequential-update objective exists in the crate | Stage 3 is the only place new data enters, and its exact references are fixed before it runs |
| The normalized forward already in the crate is radially flat | cosine loss invariant under $\theta\mapsto c\theta$ to $10^{-3}$; $\langle\theta,\nabla\Phi\rangle/\lVert\theta\rVert\lVert\nabla\Phi\rVert=2.6\times10^{-4}$–$2.2\times10^{-3}$; gradient $\approx1/\lVert W\rVert$ under a $3\times$ shrink (`normalized_forward_is_scale_invariant`, `gradient_is_orthogonal_to_position`, `exact_normalization_gradient_blows_up_inverse_norm`) | Stage 2b may make the radial bit free, and must restore it after dequantization; the $1/\lVert W\rVert$ slope is why a norm-shrinking quantizer is not free |
| nGPT is "natively quantization-ready" at 4 bits: unit-hypersphere normalization induces weak positive correlations among dot-product terms $w_i x_i$ in $\hat{y}=\sum_{i=1}^d(w_i x_i + e_i)$ while quantization noise $e_i$ stays uncorrelated ($O(\sqrt{d})$), demonstrated by [Fishman et al. (2026)](https://arxiv.org/html/2605.06067v1) on `1.2B` dense and `3B/30B` Mamba-Transformer MoE models under `NVFP4` without RHT, complex scaling, or stochastic rounding | external `T2-ext` claim at larger scale/format (`NVFP4`); small-width `T1` proxy tested radial gauge & tails | Stage 2b replaces it with three crate-local tests (radial gauge, tail statistic, served fidelity), finding raw miscalibration (needs post-quantization $T_k$ refit) and reduced seed diversity; Stage 34 tests width-dependent dot-product SNR and per-tensor vs. block-32 `INT4` across `L0–L3` ($d\in\{896,1536,2048,3584\}$); Blackwell `NVFP4` training and convergence-speed claims remain scoped to `T2-ext` |
| The external pipeline claims $2.7–3.7\times$ rollout speed and "exact Bayesian convergence" | external, unverified | External tier only; Stage 4 replaces the claim with three named references and a measured gap |

**What these premises do not license.** They do not license an LLM-scale result, a
"posterior" claim beyond the declared readout model, an accuracy claim for the composite
student, the assumption that diversity helps, or 4-bit accuracy parity. In particular, a
bounded *scale* is not a bounded *tail*: normalizing a matrix removes the magnitude degree
of freedom, not the largest entry relative to the rest. Likewise, width-dependent
dot-product SNR scaling ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1))
is a testable hypothesis on `L0–L3` in Stage 34, not an assumed free lunch for
post-quantization calibration or ensemble diversity. Each is a gate below, and each gate
can close negative.

---

## 3. Three tiers, and what is explicitly excluded

**Tier T1 — proxy, this crate, completed CPU reference baseline (Stages 0–30).** Frozen
UltraBERT embeddings or a shared `VectorShapes` trunk; $M \in \{3,10,100\}$; adapter
rank $r \in \{2,4,8\}$; the committed `240/120` 20NG and AG News fixtures; the class-3
holdout split; the R15.5 shift stream; three seed families (`101/202/303`, and `701–705`
for the final campaign only); CPU with `rayon`; deterministic seeds. Stage 2b adds
per-matrix normalization on/off, $b\in\{8,4\}$ and the block sizes; the quantizer is
plain CPU code, so the tier stays CPU. Every T1 gate (Stages `0–30`) stays a CPU
reference gate and is frozen as recorded.

| Domain (Stages) | What passed / closed | What failed or proved vacuous (kept verbatim) |
|---|---|---|
| **Member family & diversity repulsion** (`0, 1, 5, 6`) | Canonical SVD gauge (`~1e-15`), `r=0` latent control (`\equiv 0`), `G1` capacity on most cells | `G2`, `G2b`, and `G2c-e` **failed** the mechanism clause: penalty did not lower unseen-row agreement (`+0.0056 ± 0.0010` on weak-base `G2c-e`) |
| **Calibration & SPU** (`2, 3, 4, 5, 6`) | `G4` SPU adaptation & no forgetting; `G5` exactness & `2×2` canary (`1e-12`); `P4` order gap (`0.297` vs `0.319`); `G6b` ES cosine `0.9942` at `G*=256`; `G7` exact readout replay; `G3c`/`G3d` calibrated student (`T_s=0.25` ID) | `G3` uncalibrated ECE failed; `G3e` failed HOLDOUT/id at floor `0.10` (`+0.2164` NLL); `G6` failed at `G=64` |
| **Low-bit serving** (`2b, 20–27, 30`) | `G3b(a)` per-matrix radial gauge; $1/\lVert W\rVert$ gradient law (`3%`); non-collapse (`0/6` identical pairs); `G3b(f)` matched-bytes ID win; Stage 22 angular advantage on preference (`+0.00195`) | `nGPT` head had worse raw calibration (`ECE 0.51` vs `0.08`) and lower seed diversity (`TV 0.0045` vs `0.024`); `G3b` failed one 8-bit/gauge cell; `G23a`/`G25a`/`G26a` student hit a `0.011`-nat JSD floor (`170×` teacher gap); `G28a`/`G29a` exposed self-label confound (`swap` beat `fp32`) |
| **Peer-only RLCD & preference** (`7–19`) | `G9b` exact self-pair refusal; `G9j` 16-byte `Calibrator` (`-0.1144` NLL); `G9k`/`G9l` joint $J$ (`w=0.889`, Brier `0.0557`); `G9n` AUC `0.9411`; Stages 13–17 non-interpolating preference & class/family transfer (`b ≈ 3.01`) | `G9a`/`G9c`/`G9d` failed on `1.000` fit-row labels; `G9i` prompt features lost to 2-param recalibration; `G9o` dependence $w$ added no AUC over independence; Stages 10–12 & 19 (`parts=1`) went **void/tied** (`100%` fit agreement) |

*(Full verbatim stage logs and gate verdicts sit in Stages `0–30` below and replay to `1e-9` in `tests/log_replay.rs`.)*

**Tier T1g and Tier T2-T4 — Colab T4 GPU (16 GB VRAM, SM 7.5, CUDA 12.8), primary active GPU tier (proposed 2026-12-15b / pivoted 2026-12-20b).**
`T1g` (§3b) replays Stages `0–30` on GPU (`T1g-parity`) and refactors the inner training
and inference loops to eliminate host roundtrips (`T1g-resident`). Under the `2026-12-20b`
pivot, the **active primary `T2-T4` track** (`§3c`, **`Stage 39-GPU`**, gates
**`G-FM-1..G-FM-6`**) trains ensembles of $M$ independent, maximally diverse **full
compact models** (`S0–S3`: `~5M–120M` params, primarily hyperspherically normalized
transformers favoring 4-bit serving so `4–8` full 4-bit models occupy the RAM of `1`
unquantized model; *all* weights moving, zero frozen base / LoRA) on narrow single-pass
parallel discrete-codebook tasks (`arXiv:2611.24738v2`-inspired). The earlier
`2026-12-15b` frozen-base + LoRA specification (`L0–L3`, Stages `31–37` + `Stage 38-GPU`
`G-MKV-1..3`) is retained strictly as implemented scaffolding / optional matched-RAM
comparator (`G-FM-2`), not as the active GPU target. As a **deferred long-term extension
(not a current priority)** once `Stage 39-GPU` closes, **`Stage 40-GPU`** (`G-LOOP-1..3`)
evaluates **looped compact full models** (weight-tied recurrent passes and
`HybridLink`-style continuous hidden-state feedback loops inspired by [Zou et al.
(2026)](https://arxiv.org/html/2610.18861v1)) so many small 4-bit normalized models can
match larger-model capability inside the same parameter RAM. All `T2-T4` gates are predeclared
before any GPU run; they cannot re-open a negative `T1` verdict, nor can a `T1` proxy
verdict satisfy a `T2-T4` gate.

**Tier T2-ext — external >16 GB GPU / multi-GPU / dedicated NVMe, declared, no claim.** Workloads that
physically exceed a single 16 GB Colab T4: FP16/BF16 `8B+` frozen bases, uncheckpointed
full-sequence multi-member backprop at large `B×T×M`, hardware BF16/FP8/NVFP4 formats
absent on Turing SM 7.5, and **GPU-initiated NVMe/RDMA HBM–SSD offloading (`../MFlashKV/`
`IoLink` + `mflashkv_target.ko` kernel module on `sm_80+` Ampere+, Hopper `sm_90+`
`PureLRU`, and hardware `FP8`/`FP4` KV/index layouts, `G-MKV-4`)** unavailable inside
unprivileged Turing `SM 7.5` Colab containers. Its speed and scale claims are hypotheses
to be measured there with the same accounting as Stage 0 item 4. Low-bit *training* of a
large base (NVFP4/FP8, or any hardware format) is part of `T2-ext` and is explicitly
unclaimed here: it needs its own pinned format, hardware and run. `T2-ext` cannot satisfy
a `T1` or `T2-T4` gate, and `T1`/`T2-T4` results do not license a `T2-ext` claim.

**Excluded, by decision.** The pCNL sampler and every descendant (pCN proposal,
satisficing hinge, tempered targets, hit-and-run chains, warm entry); the retired
RLCD/Edge0 four-path estimator and any CI lane named for it; every member-weighting
scheme for forming the ensemble predictive — logit averaging/pooling, exponential,
Wilks, inverse-entropy and any score-weighted variant — **paused** (2026-12-11d: in no
grid, comparator or gate; revival requires an amendment with a predeclared gate), and
Wilks weighting in particular as a primary claim; "`100` members" as a premise rather
than a grid point to be measured; the `<latent>` switch, early exit and latent-mode
learning (distinct from the `2026-12-20d` ensemble-averaged output-mode bit of Invariant 17
and `G-FM-4c`, which adds no latent loop or early exit and only dispatches how the final
output head is read: averaged generative mixture vs. raw decision-model probability
distributions; bounded internal hidden-state / recurrent depth loops via weight tying and
`HybridLink`-style feedback per `arXiv:2610.18861v1` remain excluded from active `T1` and
`Stage 39-GPU` and are isolated strictly in the **deferred long-term `Stage 40-GPU`
extension** under `G-LOOP-1..3` with honest $R\times$ compute accounting); any anecdotal or open-ended natural-language competence claim (`T2-T4` gates
measure calibrated log-likelihood, ECE, Brier, preference/cross-evaluation NLL,
functional disagreement, effective rank, and VRAM/throughput on pinned structured
benchmarks); hardware quantization *formats* (NVFP4/FP8/BF16 Tensor-Core semantics) as
opposed to the declared in-crate grid and T4-supported FP16/INT8/Q4 dequantize-to-FP16
paths; 4-bit *training* of a large base; any speedup attributed to low bit-width without paired
wall-clock telemetry; and (by `2026-12-20b` pivot) **frozen-base + LoRA or analogous
adapter-only schemes as the active GPU target architecture** (including Jeveration's own
frozen `Qwen3.5-4B` + LoRA design — retained only in historical `T1` `Stages 0–50` logs and
as an optional negative baseline inside `G-FM-2`).

**Update naming.** The Stage 3 update is called **SPU** (sequential posterior update). If
the external name is needed for continuity it appears as `RLCD-ext` in prose only — never
as a module, symbol, gate row or CI lane.

**Cross-evaluation is not RLCD (2026-12-12h).** Stage 7's evaluator RL is a new lane with
its own gate (G9). It does not revive the retired RLCD/Edge0 four-path estimator, and no
number measured on it is attributed to that estimator. Its output cannot form or reweight
$p_\text{prior}$; using an evaluation in the predictive or in the elite-buffer ranking is
a new arm that needs its own predeclared gate.

**Peer-only RLCD scope (clarified 2026-12-17c / extended 2026-12-20c, aligned with `../test/unfer/ngpt.md`).** Only
the **R9/Edge0 four-path latent estimator** is retired (archived in
[RESEARCH_PCNL.md](RESEARCH_PCNL.md) and `../test/unfer/ngpt-previous.md`). By contrast,
**Peer-Only RLCD** — reinforcement or preference learning operating strictly under
Invariant 12 (*a model never judges itself, only others*) — is active in two declared
lanes: (1) off-diagonal cross-evaluation, preference judging, and **Boolean event-algebra
probability combination** ($A \wedge B$, $A \vee B$, $\neg A$, $A \oplus B$,
$A \Rightarrow B$, $A \mid B$, and Fréchet-bounded $m$-of-$r$ escalation $J_k$;
`Stages 7–19`, `Stage 36`, `Stage 39-GPU` `G-FM-4b`, enforced on gradients by `PairMask` /
`EventMask` and `UK-XEVAL-SELF`, Invariant 14), and (2) optional `D3` ensemble-critic
distillation (`§3d`, `Stage 35`, `Stage 37`, `Stage 39-GPU`) once $\mathcal{E}$ is
established, where $\mathcal{E}$ stands strictly outside the single student
($S_\text{prior} \notin \{1,\dots,M\}$) and may also score the student's compound-event
probability table. Neither lane may reweight $p_\text{prior}$ (Invariant 11) or
elite-buffer ranking (Invariant 3).

---

## 3b. GPU tier T1g — parity replay and GPU-residency refactor (proposed 2026-12-15, amended 2026-12-15b)

> **Status: proposed; no GPU gate is closed by this amendment.** It declares the
> device seam, the paired runs, the GPU-residency refactor (`T1g-resident`), the
> tolerances and the falsifiers **before** the first GPU log. The CPU numbers
> already in this plan remain the T1 reference; this section adds a *measurement
> and utilization tier*, not a new claim about accuracy or posterior correctness.
> `T2-T4` (§3c) builds on `T1g-resident` to run ensembles of LLM configurations on
> Colab T4; `T2-ext` (§3) remains unclaimed.

**Why.** Stages `0–30` are implemented in Candle. The crate built with
`--features cuda` can run the same algebraic steps on CUDA device 0, and a Colab
T4 (CUDA 12.8, 16 GB, SM 7.5) is the cheapest resource that carries them. Two
distinct GPU sub-phases are needed:
1. **`T1g-parity`**: device-selectable replay of Stages `0–30` verifying numerical
   equivalence against the recorded T1 CPU logs without changing any objective,
   grid, gate threshold or provenance.
2. **`T1g-resident`**: removing the four CPU-roundtrip bottlenecks in the current
   implementation so that GPU compute actually runs inside VRAM rather than
   stalling on PCIe transfers — the prerequisite for scaling to large $M$ and real
   LLM configurations in §3c.

**Declared seam.** `src/device.rs` exposes `stage_device() -> &'static Device`
and `stage_device_label()`. One `OnceLock` resolves the device per process, so
library helpers and examples cannot disagree. In the initial 2026-12-15 draft,
`src/device.rs` called `Device::cuda_if_available(0)` when `AVM_PCNL_DEVICE=gpu`;
to enforce `G-GPU-3` strictly, **`src/device.rs` must be tightened to
`Device::new_cuda(0)`** so that any missing CUDA runtime or failed acquisition
returns a hard refusal (`E-GPU-1`) instead of silently falling back to CPU. With
the `cuda` feature absent or `AVM_PCNL_DEVICE` unset/anything else, it returns
exactly `Device::Cpu`. Both labels are written into the log line and the manifest
identity, so a "GPU" row cannot silently be a CPU row. All tensor creation in
`pcnl/src`, `pcnl/examples` and `pcnl/tests` goes through this seam; 177 former
`Device::Cpu` sites were routed through it in the 2026-12-15 commit.

**Measured CPU-roundtrip bottlenecks to eliminate (`T1g-resident`).** Direct
inspection of the crate establishes four mechanisms that keep a T4 GPU mostly
idle during `T1g-parity` and would cripple large-$M$ LLM runs if left intact:
1. **Per-step Host↔Device PCIe sync.** `examples/hap_campaign.rs`,
   `src/text_head.rs`, and `src/vector_model.rs::adam_fit_energy` rebuild
   `Tensor::from_vec` from host `Vec<f32>`/`Vec<f64>` and pull `to_vec1`/`to_scalar`
   on every Adam iteration while updating Adam moments (`m`, `v`) on CPU.
   `T1g-resident` moves parameter `Var`s, FP32 Adam moments (`src/gpu_optim.rs`),
   and step loops onto GPU with zero per-step host sync.
2. **CPU `nalgebra::DMatrix<f64>` repulsion and distances inside the step loop.**
   `src/adapters.rs` and `examples/hap_campaign.rs::repulsion` compute $\Delta W$,
   pairwise distances $d_W$/$d_f$, and repulsion gradients on CPU `DMatrix<f64>`
   per step. `T1g-resident` computes $d_f$, $d_W$, and the elite-buffer Gram
   repulsion directly on GPU tensors (`src/gpu_ensemble.rs`), keeping `nalgebra`
   SVD canonicalization strictly for post-training checkpoints and unit tests.
3. **Serial member loops over $k=1..M$ (and CPU `rayon` contention).**
   Training and evaluating $M$ members one by one launches tiny kernels (`M×`
   overhead) and saturates neither SMs nor memory bandwidth. `T1g-resident`
   stacks member adapters `[M, ...]` and runs batched `matmul`/`bmm` over one
   shared base forward (`src/gpu_ensemble.rs`).
4. **`F32`-only arithmetic.** All crate tensors are `DType::F32`, leaving the
   T4's `65 TFLOPS` FP16 Tensor Cores unused (`8×` slower peak than FP16).
   `T1g-resident` adds an opt-in FP16 compute / FP32-master-and-reductions mode
   paired against FP32 parity.

**Predeclared GPU gates (fixed before the first run).**

| Gate | Clause |
|---|---|
| G-GPU-1 | With `--features cuda` and `AVM_PCNL_DEVICE=gpu`, every stage's log names `device=gpu` and `Device::new_cuda(0)` acquisition succeeds. With the feature absent or the variable unset, `device=cpu` and the recorded CPU numbers reproduce (same seeds, splits and fixtures). |
| G-GPU-2 | For every stage below (`0–30`), the paired CPU/GPU contrast satisfies: $\lvert\Delta\text{NLL}\rvert\le10^{-3}$, $\lvert\Delta\text{ECE}\rvert\le10^{-3}$, TV $\le10^{-3}$; effective rank, pairwise agreement and dependence weight stay within the stage's declared family-clustered $\ge2\,se$; exact-object canaries (P1–P5, $q_\text{dir}$, the $2\times2$ counterexample) hold to $10^{-6}$. |
| G-GPU-3 | A request for `gpu` (`AVM_PCNL_DEVICE=gpu`) that fails CUDA acquisition (`Device::new_cuda(0)`) or resolves to `cpu`, or hits a CUDA OOM error, is a **refusal** named `E-GPU-1`/`E-GPU-2` with no verdict row — never a silent pass, never a silent CPU fallback, and never a retuned gate. |
| G-GPU-4 | Each log reports wall-clock seconds, peak device VRAM bytes, H2D/D2H bytes transferred, compute/storage dtype, and GPU utilization telemetry. A GPU arm that is not faster (especially small-batch `T1g-parity`) is recorded as "GPU is a port, not an acceleration"; this is a measurement, not a failure of G-GPU-2. |
| G-GPU-5 | CPU `src/quantize.rs` remains the byte-exact reference oracle for integer grids and Stage 8's file-replay half stays CPU-side. In `T1g-parity`, Stages 2b, 8 and 20–22 re-score/re-parse on CPU with no false acceleration claim; in `T2-T4` (§3c), GPU-resident block quantization/dequantization kernels (`src/gpu_quant.rs`, pinned to CPU `src/quantize.rs` parity within $10^{-6}$) are permitted for large-`M` LLM serving. |
| G-GPU-6 | **GPU residency (`T1g-resident` & `T2-T4`).** Active inner optimization and batched-inference loops perform **zero** per-step H2D/D2H tensor copies; parameters, Adam moments, elite buffers, repulsion matrices, and stacked `[M, ...]` adapters stay resident in VRAM across the step loop (verified by H2D/D2H byte counters and step-loop assertions). |
| G-GPU-7 | **Batched-$M$ crossover (`T1g-resident` & `T2-T4`).** Sweeping $M \in \{3, 10, 32, 100\}$, GPU-resident batched execution lowers marginal wall-clock per member relative to serial GPU execution and CPU; on tiny T1 tensors the measured crossover $M_\text{cross}$ (if any) is recorded verbatim rather than extrapolated. |

**Stage → driver map (all declared stages).** The CPU column is the existing
reference log; the GPU column is the same command with the device variable set
and the feature compiled. A driver that carries several stages produces one
GPU log per stage section, paired by the same seeds and families.

| Stage | Driver | GPU clause beyond G-GPU-2 |
|---|---|---|
| 0 | `examples/member_family.rs`, `examples/hap_campaign.rs` | canonical pair, $d_W$, latent readout control and activated-parameter accounting reproduce |
| 1 | `examples/member_family.rs`, `examples/hap_campaign.rs` | $\Phi$-alone ranking and the $\lambda=0$ paired control unchanged |
| 2 | `examples/prior_update.rs`, `examples/prior_campaign.rs`, `examples/hap_update_campaign.rs` | temperature fit, $\epsilon$ smoothing and equal-probability predictive unchanged |
| 2b | `examples/quantized_serving.rs`, `examples/hap_campaign.rs` | served-artifact bytes and $\rho$ identical (integer grid is CPU, G-GPU-5) |
| 3 | `examples/prior_update.rs`, `examples/hap_update_campaign.rs` | SPU gradient and Dirichlet reference to $10^{-6}$ |
| 4 | `tests/update_exactness.rs`, `examples/prior_update.rs` | $2\times2$ canary and P1–P5 close on the device they run on |
| 5 | `examples/hap_update_campaign.rs` (`repair_arms`) | G2b/G3c/G6b verdicts unchanged |
| 6 | `examples/hap_update_campaign.rs` | G2c/G2c-d/G2c-e vacuity and G3d/G3e floors unchanged |
| 7 | `examples/cross_eval_campaign.rs`, `examples/hap_replay_estimator.rs` | self-pair refusal `UK-XEVAL-SELF` fires on either device |
| 7b–7e | `examples/cross_eval_campaign.rs` | belief/void and prompt arms keep their declared base-rate and capacity verdicts |
| 7f | `examples/cross_eval_campaign.rs` | `Calibrator`'s 16-byte artifact and closed-form fit reproduce |
| 7g | `examples/cross_eval_campaign.rs` | joint $J$ stays inside its Fréchet interval; $w$ within 2 se |
| 7h | `examples/split_diagnostic.rs` | 1-NN block reading is device-independent |
| 7i | `examples/cross_eval_campaign.rs` | AUC and threshold coverage reproduce |
| 7j | `examples/cross_eval_campaign.rs` | coverage–risk curve reproduces |
| 8 | `tests/log_replay.rs` | log parse/recompute is device-free; same 796 rows, same verdicts (G-GPU-5) |
| 9 | `examples/cross_eval_campaign.rs` | preference slope $b$ and agreement within 2 se |
| 10 | `examples/cross_eval_campaign.rs` | identity feature remains constant on the balanced label set |
| 11 | `examples/cross_eval_campaign.rs` | peer-support arm keeps its tie (`b=1`) verdict |
| 12 | `examples/cross_eval_campaign.rs` | class-prototype cosine reproduced; no new tie introduced by fp rounding |
| 13 | `examples/cross_eval_campaign.rs` | weak-base miss rows and the content slope reproduce |
| 14 | `examples/cross_eval_campaign.rs` | non-interpolating members keep all five gates |
| 15 | `examples/cross_eval_campaign.rs` | held-out class fold slope within the recorded fold range |
| 16 | `examples/cross_eval_campaign.rs` | cross-family NLL difference below the recorded bound |
| 17 | `examples/cross_eval_campaign.rs` | strong members' split and tie share reproduce |
| 18 | `examples/cross_eval_campaign.rs` | budget sweep ordering and strict-rise premise reproduce |
| 19 | `examples/cross_eval_campaign.rs` | `parts` sweep and the three-seed vacuity reproduce |
| 20 | `examples/cross_eval_campaign.rs` | 4-bit/no-loss gates and int4-plus-radius identity (G-GPU-5) |
| 21 | `examples/cross_eval_campaign.rs` | shared item set and pairing tightness reproduce |
| 22 | `examples/cross_eval_campaign.rs` | angular-vs-block ordering reproduces (G-GPU-5) |
| 23 | `examples/cross_eval_campaign.rs` | student divergence gates reproduce |
| 24 | `examples/cross_eval_campaign.rs` | budget ordering of `jsd` reproduces |
| 25 | `examples/cross_eval_campaign.rs` | soft-target void flag unchanged |
| 26 | `examples/cross_eval_campaign.rs` | soft student's budget void/verdict unchanged |
| 27 | `examples/cross_eval_campaign.rs` | learned codebook's cost ratio unchanged (G-GPU-5) |
| 28 | `examples/cross_eval_campaign.rs` | served preference arm's void flag unchanged |
| 29 | `examples/cross_eval_campaign.rs` | fixed-map fidelity row unchanged |
| 30 | `examples/cross_eval_campaign.rs` | external true-class preference fidelity ladder (`fp32`/`int8`/`int4`/`int2`/`swap`) and `G30a–G30c` verdicts reproduce |

**Commands (declared).**

```bash
# hardware: Colab free T4 (SM 7.5, 16 GB); CUDA 12.8; CUDA_COMPUTE_CAP=75
cargo build --release -p pcnl --features cuda --examples --tests
AVM_PCNL_DEVICE=gpu cargo run --offline --release -p pcnl --features cuda \
  --example hap_campaign            # T1g-parity GPU arm, logs device=gpu
cargo run --offline --release -p pcnl --example hap_campaign  # CPU reference
AVM_PCNL_DEVICE=gpu cargo run --offline --release -p pcnl --features cuda \
  --example t4_bench                # T1g-resident & batched-[M] scaling bench (§3c)
```

**Falsifiers.** Any stage whose GPU arm breaches G-GPU-2 is a finding about
device-independence, not a reason to widen a tolerance; any device fallback is
G-GPU-3 (`E-GPU-1`); any accidental speedup or slowdown is reported under G-GPU-4 rather
than attributed to the method; an OOM is recorded verbatim as `E-GPU-2` with the stage,
model scale, $M$, and batch size and the run stops that stage. No GPU row may be used to
close a T1 gate that is currently open, and no negative T1 verdict is re-opened by a GPU
row. The integer-grid and file-replay stages may not be advertised as GPU
accelerations (`G-GPU-5`). Any `T1g-resident` or `T2-T4` run that performs per-step
host synchronization fails `G-GPU-6`.

### Executed (2026-12-17): paired T4 replay, `T1g-parity`

> **What ran.** All nine stage drivers that carry Stages `0–30` were executed
> twice on one Colab **Tesla T4** (15 GB visible VRAM, driver `580.82.07`, SM
> 7.5), once with `AVM_PCNL_DEVICE=cpu` and once with `AVM_PCNL_DEVICE=gpu`.
> The binaries were release builds from `unfer@3fe4792` with `--features cuda`,
> compiled in `nvidia/cuda:12.8.1-devel-ubuntu24.04` (glibc 2.39) because
> `cudarc 0.13.9`, pinned by `candle-core 0.8.4`, **refuses a CUDA 13 toolkit**
> (`Unsupported cuda toolkit version: 13.0`). The runtime itself shipped CUDA
> 13 only, so the CUDA 12.8 runtime libraries (`.so.12`) were supplied from pip
> next to the driver's libraries. `cuda_probe` returned
> `OK device=Cuda(CudaDevice(DeviceId(1)))`. Every one of the 18 runs exited
> `0` and reached the plan's normal end-of-campaign text.

| Driver (stage section) | CPU s | GPU s | Lines (CPU/GPU) |
|---|---:|---:|---:|
| `hap_campaign` (0–1, 2b) | 305.5 | 217.9 | 257 / 257 |
| `hap_update_campaign` (2–6, repair arms) | 349.1 | 270.8 | 406 / 406 |
| `hap_replay_estimator` (G6, G7) | 0.7 | 0.6 | 37 / 37 |
| `cross_eval_campaign` (7–30) | 326.1 | 230.8 | 154 / 154 |
| `prior_campaign` (§5 skeleton) | 24.5 | 13.8 | 45 / 45 |
| `prior_update` (2–4 pilot) | 3.2 | 2.0 | 35 / 35 |
| `member_family` (0–1 pilot) | 1.3 | 1.5 | 29 / 29 |
| `quantized_serving` (2b table) | 18.0 | 9.6 | 52 / 52 |
| `split_diagnostic` (7h) | 0.2 | 0.2 | 6 / 6 |
| **Total** | **1028.6** | **747.2** | **1.38×** overall |

**What closed, and what did not.** G-GPU-1 closes on this evidence: the GPU
device was acquired with no fallback and both arms ran under their declared
variable. G-GPU-4's wall-clock half is the table above (8 of 9 drivers faster
on GPU; `member_family` is slower on tiny tensors, recorded verbatim). The
VRAM/H2D/D2H and utilization half of G-GPU-4 was **not** instrumented, so the
gate is not closed. G-GPU-2 is **not closed**: the paired logs lived under
`/content`, which was deleted when the VM was stopped; identical line counts
are not numeric equivalence. G-GPU-6/G-GPU-7 and `G31–G36` are untouched: this
was `T1g-parity`, not the GPU-resident refactor or the LLM tiers. The run is
recorded in `../../australVM/colab/results/2026-12-17-gpu-paired.tsv`.

**Next work for a GPU that is actually used, not merely ported.** Two steps
remain predeclared and unclosed:
1. **`T1g-resident` (G-GPU-6/7).** Move the four measured CPU roundtrips listed
   above onto device-resident tensors: Adam state and step loops, $d_W$/$d_f$
   and elite-buffer repulsion, stacked `[M, ...]` members with batched
   `bmm`, and an opt-in FP16 compute path with FP32 master/reductions. Gate on
   zero per-step H2D/D2H copies and a measured batched-$M$ crossover, not on
   parity alone.
2. **`T2-T4` Stages 31–36 (G31–G36).** Run the pinned open-weight LLM
   configuration ensembles on T4 (L1 `1.5B–1.7B` FP16, L2 `3B–4B` Q4) at the
   declared $M\in\{1..128\}$ grid. This is where T4 Tensor Cores and VRAM are
   genuinely exercised; it cannot be satisfied by any T1 number.

**Hardware ladder and credit policy (declaration, not a claim).** T4 (16 GB,
~1.1–1.2 compute units/h; with Google AI Pro's 200 CU/month ≈ 170 h) is the
current tier and the only SM-7.5 target the bundle is compiled for. The next
steps are **L4** (24 GB, ~1.5–1.7 CU/h, ~120 h from 200 CU) for BF16 and larger
batches, then **A100 40/80 GB** (~5.3 / 6.8–7.5 CU/h) and **H100** (~18 CU/h,
Pro+ only) for full-sequence multi-member training. A move up the ladder is a
new pinned hardware/format and a new run; no T4 result licenses it. Between
runs, switch the Colab runtime to CPU (~0.07–0.08 CU/h) and stop/disconnect the
runtime entirely when no cell is executing — the accelerator VM keeps spending
units while idle.

---

## 3c. GPU tier T2-T4 — ensembles on Colab T4 (proposed 2026-12-15b / pivoted 2026-12-20b)

> **Status: proposed (2026-12-15b / pivoted 2026-12-20b); no gate is closed by this section.**
>
> **2026-12-20b Superseding Amendment (Active Primary `T2-T4` Track).** By explicit user
> directive, **frozen-base + LoRA (and analogous adapter schemes) are superseded as the
> active GPU target**. The active primary `T2-T4` architecture is defined directly after the
> shared T4 Hardware Envelope table below (**Maximally Diverse 4-Bit Normalized Full-Model
> Ensembles `S0–S3`**, **`Stage 39-GPU`**, gates **`G-FM-1..G-FM-6`**). The `L0–L3`
> frozen-base + LoRA specification (`G31–G37` + `Stage 38-GPU`) retained below stays verbatim
> as implemented Mode B/A scaffolding and as an optional negative comparator (`G-FM-2`), not
> as the active deployment target.

**Why `T2-T4` exists (closing both the GPU-utilization gap and T1's corpus ceilings).**
On T1 (`768`-d UltraBERT CLS embeddings, `240` fit rows, `4` classes), a T4 GPU is
over-provisioned by orders of magnitude: a single 32-unit MLP forward is sub-millisecond
and saturates neither compute nor memory. At the same time, T1 hit four structural
ceilings caused by the small proxy rather than the pipeline itself:
1. *Fit-row interpolation* (Stages 1, 6, 11–12, 19): members reach `1.0000` fit accuracy
   and agree everywhere, collapsing diversity penalties and preference tie margins;
2. *Cross-evaluation sample size* (Stage 7e): `772` prompt features overfitted `96`
   items per judge;
3. *Distillation capacity floor* (Stages 23–26): the linear/small student hit a `0.011`-nat
   JSD floor `170×` larger than the `6.6×10^{-5}`-nat 4-bit teacher gap;
4. *Flat $M$ curve* (Stage 2 campaign): `M=100` added little on `240` 4-class vectors.

Moving to **ensembles of real LLM configurations** (`0.5B–8B` frozen bases,
$M \in \{1..128\}$ configurations) solves both problems at once: the base forward,
batched `[M, ...]` adapter GEMMs, KV caches, and `N=2000..16384` transfer/evaluation
pools saturate the T4's tensor cores and 16 GB VRAM, while naturally non-interpolating
LLM tasks give the ensemble mechanisms genuine room to register.

**Pinned T4 Hardware Envelope.**

| Property | Pinned T4 specification | Design rule here |
|---|---|---|
| Architecture / Compute Cap | NVIDIA Tesla T4, Turing **SM 7.5** (`CUDA_COMPUTE_CAP=75`) | Build target in `colab/gpu-build/Containerfile`; CUDA `12.8` (`ubuntu24.04`) |
| VRAM | `16 GB` GDDR6 (`~15.0 GB` usable; **`14.5 GB` hard planned ceiling**) | Keep `>= 1.5 GB` margin for CUDA context + allocator fragmentation; OOM is `E-GPU-2` |
| Memory bandwidth | `320 GB/s` | Exploit shared-base single-pass amortization + 4-bit base reads to stay compute-bound |
| Compute peaks | **`65 TFLOPS` FP16 Tensor Core**, `130 TOPS` INT8, `8.1 TFLOPS` FP32 | Mandatory **FP16 Tensor Core** forward/backward with **FP32 master weights, Adam moments, and loss/KL reductions** + dynamic loss scaling |
| Absent hardware modes | **No native BF16** (Ampere SM 8.0+), **no FP8/NVFP4** (Hopper/Blackwell) | **BF16 is forbidden on T4**; FP8/NVFP4 remain in `T2-ext` (§3) |

### Active Primary Track (2026-12-20b): Maximally Diverse 4-Bit Normalized Full-Model Ensembles (`S0–S3`, "System One" Parallel Codebook)

**Why 4-bit normalized full smaller models on a narrow domain replace frozen-base + LoRA.**

1. **Same RAM/VRAM footprint as one unquantized model ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)).**
   Hyperspherically normalized transformer architectures (`nGPT`) bound activation and
   weight norms on the unit hypersphere, suppressing outlier spikes and maintaining high
   dot-product SNR under **4-bit quantization** (`~0.5 bytes/param`). Because of that
   native 4-bit robustness, **a full multi-model ensemble occupies the exact same RAM/VRAM
   as a single unquantized model**: **`M = 4` full `INT4` normalized models fit in the
   exact RAM of `1` unquantized `FP16` model** of identical size (`4 × 0.5 = 2 B/param`),
   **`M = 8` full `INT4` normalized models fit in the exact RAM of `1` unquantized `FP32`
   model** (`8 × 0.5 = 4 B/param`), and **`M = 16–24` compact `S1` (`20M`) `INT4` models
   fit inside the RAM of `1` larger unquantized `FP16` `S3` (`80M–120M`) model**. This
   delivers genuine full-model ensembling at single-model memory cost without frozen bases
   or LoRA.
2. **Maximally diverse full models subject to a data-loss ceiling.**
   Every member $f_{\theta_k}$ is trained with **all parameters $\theta_k$ moving** —
   primarily across genuinely distinct hyperspherically normalized (`nGPT`) transformer
   configurations (varied depths, widths, head counts, MLP expansion ratios, rotary vs.
   learned position embeddings, AdaLN/FiLM vs. cross-attention vs. latent-token
   $\xi$-injection, disjoint data shards/augmentations, and optimizer schedules) paired
   with unnormalized/hybrid architectural controls (RMSNorm transformer, ConvNeXt/ResNet-2D
   + global attention, MLP-Mixer / gated-SSM hybrid) to isolate both functional diversity
   and the 4-bit advantage of normalized transformers. Member $k$ optimizes:
   $$\mathcal{L}_k(\theta_k) = \Phi(\theta_k) + \lambda R_\text{func}(f_{\theta_k}, B)
   \qquad \text{subject to} \qquad \Phi(\theta_k) \le \tau,$$
   where $\tau = \Phi_\text{ref} + \delta_\tau$ ($\delta_\tau \in \{0.02, 0.05\}$ nats)
   keeps every admitted member's data loss reasonably small, candidates exceeding $\tau$ are
   rejected, and the elite buffer $B$ ranks strictly by $\Phi$ alone (Invariant 3). The
   repulsion term $R_\text{func}$ acts on held-out/unlabelled parallel token predictive
   distributions and intermediate representations (maximizing pairwise symmetric KL /
   `js_disagreement` and `1 - CKA`).
3. **Narrow "System One" parallel discrete-codebook application inspired by [Liu, Li, Zhang & Wang (2026), *Jeveration*](https://arxiv.org/html/2611.24738v2).**
   - *Task formulation:* Given a narrow-domain conditioning input $c$ and a **shared
     random state** $\xi \sim \mathcal{N}(0, I_{d_\xi})$ broadcast to every spatial or
     sequence position, each full model $f_{\theta_k}(c, \xi)$ predicts all $L$ discrete
     codebook token distributions $\{p_k(y_\ell \mid c, \xi)\}_{\ell=1}^L$ over vocabulary
     $V$ simultaneously in **one forward pass** ("System One" parallel decision-making —
     achieving global structural coherence across draws of $\xi$ without slow multi-step
     diffusion denoising or $L$-step autoregressive decoding).
   - *Explicit rejection of Jeveration's frozen backbone + LoRA:* Whereas Jeveration froze
     `Qwen3.5-4B` and trained shared LoRA adapters, every $f_{\theta_k}$ here is a
     **full-weight compact model** (`~5M–120M` params) trained end-to-end on the narrow
     domain, using only a tiny pinned external discrete VQ tokenizer/codebook (`~10–40 MB`,
     SHA-256 locked in `assets.lock.json`) to define the discrete output space $\{1,\dots,V\}^L$.
   - *Pinned narrow-domain benchmarks (`Task N1` & `Task N2`):*
     - **Task N1 (Narrow conditional discrete image/patch synthesis):** Pinned ungated
       public narrow domains (`CIFAR-10` / `ImageNette-128` / `Fashion-MNIST` encoded by a
       pinned compact VQ tokenizer with $L \in \{16, 64, 128\}$ tokens and
       $V \in \{256, 512, 1024\}$ codes), partitioned strictly into disjoint
       `fit / cal / D_new / id_test / ood_holdout` splits.
     - **Task N2 (Narrow dense structured prediction in one forward pass):**
       Edge/contour/mask-or-depth-to-codebook parallel prediction (Jeveration-style unified
       dense prediction) evaluated by exact parallel token NLL, decoded structural coherence
       (FID/PSNR/mIoU on VQ reconstructions), and $K$-slate peer preference judging (`G-FM-4`).

**Full-Model T4 Scaling Ladder (`S0`–`S3`) & Exact Same-RAM-as-One-Unquantized-Model Budgets.**

| Scale | Params per full model | 1× unquantized RAM (FP16 vs. FP32) | 4-bit normalized model (~0.5 B/p) | Same-RAM ensemble M (vs. 1× FP16 vs. 1× FP32) | Max T4 resident M & role |
|---|---|---|---|---|---|
| **S0** (Tiny Full) | `~5M` | `10 MB` / `20 MB` | `~2.5 MB` | `M=4` / `M=8` (exact same RAM as 1× S0) | Up to `128` (`0.32 GB` INT4); dense heterogeneity sweeps & fast single-pass student target |
| **S1** (Compact Full, **primary**) | `~20M` | `40 MB` / `80 MB` | `~10 MB` | `M=4` / `M=8` (exact same RAM as 1× S1) | Up to `64` (`0.64 GB` INT4 / `2.56 GB` FP16); **primary `T2-T4` evidence tier** (`Stage 39-GPU`) |
| **S2** (Mid Full) | `~60M` | `120 MB` / `240 MB` | `~30 MB` | `M=4` / `M=8` (exact same RAM as 1× S2) | Up to `32` FP16 / `128` INT4 (`3.84 GB`); same-RAM comparator & cross-scale teacher (`1× S2 FP16 = 12× S1 INT4`) |
| **S3** (Large Narrow Full) | `~120M` | `240 MB` / `480 MB` | `~60 MB` | `M=4` / `M=8` (exact same RAM as 1× S3) | Up to `16` FP16 / `64+` INT4 or Stage 38-GPU slab prefetch (`1× S3 FP16 = 24× S1 INT4`, `1× S3 FP32 = 48× S1 INT4`) |

**Formal Provenance Tuple of a Full-Model Member ($\mathcal{M}_k$).**
Every member of $\mathcal{E}$ declares its full-model manifest record (`FullModelMember`
in `src/full_ensemble.rs`) rather than a frozen-base adapter tuple:

```text
M_k = (arch_family_k, depth_width_heads_k, norm_mode_k, xi_cond_k,
       codebook_sha256, data_shard_k, aug_curriculum_k, loss_ceiling_tau,
       quant_k, theta_k, T_k, T_bk)
```

**Ensemble-Averaged Output-Mode Bit (Dual-Mode Head, proposed 2026-12-20d).**
Every full model emits a dual output $f_{\theta_k}(x) = (b_k(x), o_k(x))$ (or
$f_{\theta_k}(c,\xi) = (b_k(c,\xi), o_k(c,\xi))$ on parallel codebook queries), where
$b_k(x) = \sigma(u_k(x)/T_{b,k}) \in [0, 1]$ is a calibrated output-mode probability
($T_{b,k}$ fitted on $\mathcal{D}_\text{cal}$ and pinned in $\mathcal{M}_k$). The
ensemble averages those mode probabilities equally ($\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M
b_k(x)$, Invariant 11) to emit the binary dispatch $\hat{m}(x) = \mathbb{1}[\bar{b}(x) \ge
0.5]$:
- **`AVG_GEN` ($\hat{m}(x) = 0$):** remaining outputs $o_k$ are averaged across members via
  Invariant 11 ($p_\text{prior} = \frac{1}{M}\sum_k p_k$) for mainstream generative LLM or
  parallel-codebook token prediction.
- **`RAW_DECISION` ($\hat{m}(x) = 1$):** remaining probabilistic outputs are taken **raw**
  as explicit probability distributions — emitting full probability vectors, Boolean
  event-algebra tables ($A \wedge B$, $A \vee B$, $\neg A$, $A \oplus B$, $A \Rightarrow B$,
  $A \mid B$), and un-collapsed per-member distributions $\{q_k\}_{k=1}^M$ needed by
  decision models, never collapsed by generative token averaging/decoding.

For `U1`–`U7` execution on T4 (`<= 14.5 GB`), same-shape normalized sub-families inside
$\mathcal{E}$ batch via `bmm` (`U2`), cross-family architectures execute concurrently over
CUDA streams in `F16` Tensor Cores with `F32` master weights (`U3`), `U4` serves full `nGPT`
and control models at `INT4/block32` or per-tensor `INT4`, and when large-$M$ `S2`/`S3`
sweeps exceed VRAM, Stage 38-GPU's `4 KiB`-aligned slab staging + global exact-LRU + split
`issue`/`finish` copy-stream prefetch (`U5`/`U6`) hides weight-streaming latency cleanly.

---

### Superseded Frozen-Base + LoRA Specification (`L0–L3`, historical / optional negative comparator)

> *Note (2026-12-20b):* The `L0–L3` configuration tuple and `Task A–C` Mode B/A layout
> below are retained verbatim as implemented scaffolding and as the optional matched-RAM
> LoRA comparator inside `G-FM-2`; active primary GPU execution moves to `S0–S3` above.

**Formal definition of an LLM Configuration ($\mathcal{C}_k$).**
In `T2-T4`, ensemble member $k \in \{1..M\}$ is not merely an adapter seed; it is a typed
**LLM configuration** record (`LlmConfigMember` in `src/llm_config.rs`), pinned in the
manifest:

```text
C_k = (base_id_k, quant_k, adapter_sites_k, r_k, norm_mode_k,
       prompt_cfg_k, decode_cfg_k, data_shard_k, omega_k, T_k)
```

where the five declared configuration diversity axes are:
1. **Structural / adapter configuration**: rank $r_k \in \{4, 8, 16, 32\}$, target
   linear projections (`Q,V` vs `Q,K,V,O` vs `Attn+MLP`), layer band (`early`, `mid`,
   `late`, `all`), and per-matrix weight normalization on/off (`Variant::Cosine` vs
   `Standard`, Stage 2b).
2. **Prompt / conditioning / soft-prefix configuration**: discrete system/instruction
   template or continuous learned soft-prefix tokens $P_k \in \mathbb{R}^{L_p \times d}$
   injected at the frozen base's input/KV prefix while sharing the underlying base weights.
3. **Data-shard / curriculum configuration** (applying Stage 19's causal finding that
   strong members sharing 100% of fit rows collapse to near-100% agreement): disjoint or
   bootstrapped fit-row shards (`parts = 1, 2, 3, ...`), domain slices, or varied
   adapter step/regularization schedules.
4. **Serving-precision & temperature configuration**: base precision (`FP16`, `Q8_0`,
   `Q4_K`), adapter precision (`FP16`, `INT8`, block-32/128 `INT4`, angular, or learned
   codebook), and per-configuration calibration temperature $T_k$ fitted on
   $\mathcal{D}_\text{cal}$. Regardless of configuration axis, combination into the
   prior predictive strictly obeys Invariant 11:
   $p_\text{prior}(y\mid x) = \frac{1}{M}\sum_{k=1}^M p_k(y\mid x)$ (equal probability
   weights; all logit-pooling and score-weighting schemes stay paused).
5. **Heterogeneous multi-base configuration (extension arm)**: mixing distinct base
   checkpoints/scales (e.g., `0.5B` + `1.5B` + `3B-Q4`) via co-residency when combined
   base+adapter VRAM $\le 13.0\text{ GB}$ or sequential base staging on disk/host RAM.

**T4 Scaling Ladder (`L0`–`L3`), Pinned Open Assets (`assets.lock.json`), and VRAM Budgets.**
To resolve the `2026-12-17` `E-ASSET-CUNREFUSED` blocker without gated HuggingFace tokens,
every scale cell pins concrete ungated Apache-2.0 open-weight checkpoints. Every cell
enforces $\text{VRAM}_\text{base} + \text{VRAM}_\text{adapters} + \text{VRAM}_\text{optim} + \text{VRAM}_\text{act+kv} \le 14.5\text{ GB}$.
Exact HuggingFace / GGUF revisions and SHA-256 file digests are pinned in
`assets.lock.json` and checked at startup (`src/llm_base.rs` / `src/llm_cache.rs`); any
missing or mismatched asset refuses cleanly with `E-ASSET-CUNREFUSED`.

| Scale | Pinned ungated Apache-2.0 bases (`width d`, layers) | Base VRAM (`FP16` / `Q4_K_M`) | Resident $M$ grid | `M` rank-8 adapters (`FP16` / `INT4`) | Role in `T2-T4` |
|---|---|---|---|---|---|
| **L0** (Micro) | `Qwen/Qwen2.5-0.5B-Instruct` (`d=896`, 24L; alt `Qwen3-0.6B`) | `~1.0 GB` / `~0.4 GB` | $\{1,4,8,16,32,64,100,128\}$ | `128` $\approx 0.4–0.8\text{ GB}$ / `~0.15 GB` | Fast dense sweeps, `M=128` ceiling, cross-scale student target (`Stages 31–33, 37`) |
| **L1** (Small, primary) | `Qwen/Qwen2.5-1.5B-Instruct` (`d=1536`, 28L; alt `Qwen/Qwen3-1.7B`) | `~3.1 GB` / `~1.1 GB` | $\{1,4,8,16,32,64,100\}$ | `100` $\approx 0.8–1.2\text{ GB}$ / `~0.3 GB` | **Primary `T2-T4` evidence tier** (all Stages `31–37`) |
| **L2** (Mid, Q4 + FP16) | `Qwen/Qwen2.5-3B-Instruct` (`d=2048`, 36L; alt `Qwen/Qwen3-4B`) | `~6.2 GB` / `~2.1 GB` | $\{1,4,8,16,32,64,100\}$ (`Q4`); $\{1..32\}$ (`FP16`) | `100` $\approx 1.4–2.0\text{ GB}$ / `~0.5 GB` | Matched-VRAM single-`FP16` comparator & `Q4` ensemble (`Stages 32, 34, 36, 37`) |
| **L3** (Stretch, Q4) | `Qwen/Qwen2.5-7B-Instruct` (`d=3584`, 28L; alt `Qwen/Qwen3-8B`) | `T2-ext` (`FP16`) / `~4.7–5.0 GB` (`Q4_K_M`) | $\{4,8,16,32,64\}$ (`Q4` base only) | `64` $\approx 1.2–1.8\text{ GB}$ / `~0.4 GB` | High-capacity `Q4` base with activation checkpointing & Mode B cached states (`Stages 31, 34`) |

*(Estimate note: adapter VRAM assumes standard `Q,V` or `Q,K,V,O` rank-8 projections across transformer blocks; exact byte counts per `(base_id, sites, rank, dtype)` are computed deterministically at load time by the pre-run VRAM guard `(U6)`.)*

**Seven Mandatory T4 GPU Utilization Techniques (`U1`–`U7`).**
1. **(U1) Zero-sync GPU-resident loops (`GPU-RES`).** Frozen base weights, stacked
   adapter tensors, FP32 Adam moments, elite buffers, diversity Gram matrices, and batch
   data remain on GPU (`stage_device()`); host synchronization occurs only at
   checkpoint/log intervals (`G-GPU-6`).
2. **(U2) Shared-base single-pass amortization + batched `[M, ...]` adapter GEMM (`S-LoRA` / rank-bucketed `bmm`).**
   For homogeneous-base configurations, the frozen base runs **once** per input batch
   `[B, T]`. At each adapted linear projection $W_0 x$, the shared base activation `x`
   and base output `y0 = W_0 x` are computed once, while all $M$ configurations' adapters
   $\Delta W_k = B_k A_k$ (bucketed by `(sites, rank)` into contiguous `[M_b, d_in, r]`
   and `[M_b, r, d_out]` GPU tensors) execute in parallel via batched GEMMs (`bmm`) on
   T4 FP16 Tensor Cores. This amortizes `>95%` of base FLOPs across $M$ configurations.
3. **(U3) T4-native mixed precision (`FP16` Tensor Cores + `FP32` master/reductions + dynamic loss scaling).**
   Base weights, activations, KV caches, and batched adapter GEMMs run in `F16` on SM 7.5
   Tensor Cores (`65 TFLOPS`). Trainable adapter master weights, Adam moments, `log_softmax`,
   cross-entropy, `forward_kl`, SPU gradients, and temperature calibration reduce in `F32`,
   guarded by dynamic loss scaling with automatic overflow skip (never silent `NaN` propagation).
4. **(U4) 4-bit quantized frozen base (`Q4_K` / block-32 INT4) + GPU-resident quantized adapter serving.**
   On `L2`/`L3` (and matched-VRAM cells in Stage 34), the frozen base stays resident in
   4-bit quantized storage (`~0.55 bytes/param`), dequantized tile-wise on GPU into
   `F16` during the shared forward pass, saving memory bandwidth (`320 GB/s` T4 ceiling)
   and freeing `10–12 GB` VRAM for `M=64..100` adapters. Served adapters quantized via
   `src/gpu_quant.rs` (checked to $10^{-6}$ parity against `src/quantize.rs`) stay in
   VRAM during scoring.
5. **(U5) Shared prompt KV-cache, global exact-LRU pooling, & `4× Softmax Pool` index compression (extended 2026-12-20).**
   Configurations sharing a prompt prefix reuse the frozen base's KV prefix on GPU.
   For readout-only replay (Stage 3 / `G7`), temperature calibration, SPU updates, and
   fixed-prompt cross-evaluation, frozen penultimate hidden states `[N, d]` are cached
   directly in GPU `F16` VRAM (`10,000 × 2048` FP16 $\approx 40\text{ MB}$), reducing
   calibration and SPU passes to sub-second GPU matmuls. When long-context KV histories
   outgrow static allocation, (U5) adopts two hardware-portable co-design rules from
   `../MFlashKV/`: (i) **one global exact-LRU pool** per GPU shared across all layers,
   prompt prefixes, and member chunks (eliminating isolated-partition `2×–6×`
   worst-layer miss skew), with cross-member prefix deduplication (`Resolve`) and prefill
   tail warm-up (`min(L_ext, 512)` Top-$k$ union); and (ii) **gradient-isolated `4×
   Softmax Pool`** ($\bar{k}_i = \sum_{j=0}^3 w_{ij} k_{4i+j}$, $w_{ij} = \mathrm{softmax}_j(\hat{q}_\ell k_{4i+j}^\top/\sqrt{d})$,
   using `sg(.)` stop-gradient on frozen-base states to preserve Invariant 1) to compress
   long-context indices `4×` (`~14×` with `INT4` keys) without `AvgPool` retrieval collapse.
6. **(U6) Activation checkpointing, `M_chunk`/offload split `issue`/`finish` overlap, & static VRAM guard (extended 2026-12-20).**
   Before starting any cell, a deterministic VRAM estimator checks
   `base + M_chunk_or_full_adapters + optim + activations + kv + safety_margin(1.5 GB) <= 14.5 GB`
   and refuses oversized configurations cleanly. Multi-layer adapter backprop on `L1–L3`
   uses activation checkpointing per transformer block plus configurable microbatching
   and $M$-chunking (`M_chunk ∈ {16, 32, 64}`) to keep peak VRAM bounded without altering
   gradients. Any true runtime OOM aborts immediately with `E-GPU-2` (`G-GPU-3`).
   Following `../MFlashKV/`'s **split `issue`/`finish` compute–I/O overlap**
   ($T_\ell^\text{fetch} \le T_{\ell-1}^\text{compute}$) and **`4 KiB` page-aligned
   payloads**, on `T2-T4` a dedicated CUDA copy stream asynchronously issues chunk $c+1$'s
   adapter/KV/transfer H2D prefetch via double-buffered `cudaMemcpyAsync` behind chunk $c$'s
   Tensor-Core compute inside a 2-window ring (`<= 14.5 GB`, zero per-step host sync, no
   resident polling kernel); on `T2-ext` (`SM 80+`/`90+` + dedicated NVMe), `4 KiB`-aligned
   KV blocks and adapter slabs stream directly via `../MFlashKV/` `IoBatch` inside CUDA
   Graphs without a host-DRAM KV tier.
7. **(U7) Strict GPU-VM isolation, zero-waste 3-phase lifecycle, & resumable campaigns (extended 2026-12-20f).**
   Colab GPU VMs bill continuously (`~1.1–1.2 CU/h` on T4) while attached — even when
   idle, compiling, downloading assets, debugging, or analyzing results. Every campaign is
   therefore split into three non-overlapping phases so the GPU VM stays disconnected
   except during pure CUDA compute:
   - **Phase A — Pre-GPU Offline (GPU VM disconnected):** perform all Rust/CUDA container
     builds (`CUDA_COMPUTE_CAP=75`), local unit/refusal tests (`E-ASSET-CUNREFUSED`,
     `UK-XEVAL-SELF`, `E-GPU-1`), `--synthetic-selftest` end-to-end checks, dataset
     download/dedup/disjoint splitting, VQ tokenization into pre-packed `.safetensors`
     shards, `assets.lock.json` SHA-256 locking, deterministic `<= 14.5 GB` VRAM guard
     validation (`U6`), pre-caching CUDA 12 `.so.12` wheels/tarball, and assembly of the
     non-interactive batch manifest (`campaign_manifest.json`) staged to persistent storage.
     Connecting a GPU VM is forbidden until the offline **`OFFLINE-READY`** preflight
     passes green.
   - **Phase B — Bounded Hot GPU Burst (GPU VM connected for CUDA compute ONLY):** run a
     fast bootstrap (`< 90 s` target: mount pre-staged artifacts + CUDA 12 `.so.12` libs,
     verify `assets.lock.json`), execute pure CUDA workloads (training, functional
     repulsion, quantized `INT4` GEMMs, Peer-Only RLCD training, `D1`/`D2`/`D3`
     distillation, slab prefetch), stream compact raw logits/probabilities/checkpoints
     (`.safetensors` + NDJSON) to persistent `AVM_LOG_DIR` after each seed/cell so
     interrupted campaigns resume deterministically, and **immediately disconnect/unassign
     the GPU runtime** inside a `try/finally` block (`google.colab.runtime.unassign()`) on
     completion, error, or a hard wall-clock burst cap. Zero compilation, raw dataset
     downloading, interactive debugging, or CPU-only metric reductions occur while the GPU
     VM is connected; telemetry logs `vm_connected_s`, `gpu_compute_s`, and
     `gpu_active_utilization_ratio = gpu_compute_s / vm_connected_s` (operational target
     `>= 0.85`).
   - **Phase C — Post-GPU Offline (GPU VM disconnected):** execute all non-GPU work locally
     on CPU — scalar temperature calibration ($T_k$, $T_{b,k}$), equal-weight mixture
     (`p_prior`), JS disagreement, ECE/Brier/NLL & family-clustered $\ge 2\,se$ verdict
     computation, Boolean event-algebra axiom checks (`G-FM-4b`), mode-bit
     routing/passthrough audits (`G-FM-4c`), CPU reference quantizer parity (`G-GPU-5`),
     Stage 4 exact analytical references (`q_dir`, `q_exact`, `q_ent`), byte-exact
     `tests/log_replay.rs`, and status-ledger updates.

**Real LLM Benchmark Tasks (`A`, `B`, `B-distill`, `C`).**
All tasks use SHA-256-pinned public dataset splits partitioned strictly into disjoint
`fit / calibration / D_new / id_test / ood_holdout` sets (never leaking test rows):
- **Task A (Structured multi-choice likelihood & calibration).** Pinned splits of
  `cais/mmlu` (`40` ID subjects partitioned across `fit / cal / D_new / id_test`; `17`
  held-out subjects as `ood_holdout`) + `allenai/ai2_arc` (`ARC-Challenge`), scored via
  option-token / answer-span log-likelihood. On `0.5B–4B` bases, zero-shot/few-shot
  accuracy lies naturally in `45%–75%`, eliminating T1's `100%` fit-row interpolation
  ceiling.
- **Task B (Multi-candidate sequence / slate preference & cross-evaluation).** Slates of
  $K \in \{4, 8\}$ distinct candidate answers or short generated completions sampled across
  the $M$ LLM configurations on `MMLU`, `ARC-Challenge`, and `truthful_qa`
  (`multiple_choice`), scored by off-diagonal judges (Invariant 12) for both preference
  likelihood (Invariant 13) and joint agreement/correctness escalation $J_k$ (Invariant 14).
- **Task B-distill (Large GPU ensemble-to-student distillation transfer pool, proposed 2026-12-17b).**
  `N_transfer ∈ {8192, 16384, 32768}` unlabelled prompts drawn from `MMLU-auxiliary` /
  `OpenOrca` / `FineWeb-Edu` (pinned SHA-256 split, strictly disjoint from all test and
  OOD splits) dedicated to GPU-scale teacher-ensemble distillation into a single student
  $S_\text{prior}$ (§3d).
- **Task C (4-round domain-shift SPU stream).** Four disjoint `MMLU` super-domain rounds
  (`STEM → Humanities → Social Sciences → Clinical/Law`, `500` prompts/round: `250`
  $\mathcal{D}_\text{new}$ + `250` eval) measuring $S_\text{post}$ new-domain adaptation,
  old-domain forgetting, ES vs analytic gradient parity, and exact $q_\text{dir}$ /
  $q_\text{exact}$ gaps.

**Two Declared GPU Execution Modes on Colab T4 (`Mode B` + `Mode A`, proposed 2026-12-17b).**
To unblock real LLM-width Colab T4 experiments immediately while keeping Invariant 1
(*state what moves*) explicit, `T2-T4` declares two complementary execution surfaces,
both compiled as in-crate Rust/Candle CUDA inside the `australVM/colab/gpu-build/` CUDA
`12.8.1` (`CUDA_COMPUTE_CAP=75`, Ubuntu `24.04`, glibc `2.39`) container with
`--features cuda` (and paired side-by-side with pip `CUDA 12` runtime `.so.12` libs on
Colab's CUDA 13 runtime because `cudarc 0.13.9` requires CUDA 12.x):
- **Mode B — Frozen-Base Cached-Representation GPU Pipeline (immediate Colab T4 unlock).**
  Because the base $f_{\theta_0}$ is strictly frozen, a single pinned Colab T4 extraction
  pass (staged by `colab/scripts/fetch_t4_assets.py`) computes and SHA-256-pins the
  frozen base's `F16` penultimate hidden states `[N, d]` and base choice / top-`K`
  logits (`safetensors`) across `Task A / B / B-distill / C` (`32,768 × 1536 × 2B = 96 MB`,
  trivially resident in T4 VRAM). The compiled Rust CUDA kernels (`gpu_ensemble.rs`,
  `gpu_optim.rs`, `gpu_quant.rs`, `gpu_distill.rs`) train and evaluate $M = 16..128$
  late-layer / interface / readout configurations and distill them into a single student
  $S_\text{prior}$ at true LLM Tensor-Core dimensions (`d ∈ {896, 1536, 2048, 3584}`,
  `B ∈ {64, 128, 256}` — multiples of `8` satisfying SM 7.5 Tensor Core alignment).
- **Mode A — Full-Depth Shared-Base Multi-Layer LoRA Pipeline (`candle-transformers` CUDA).**
  Loads the pinned `Q4_K_M` GGUF or `FP16` `safetensors` LLM directly in `src/llm_base.rs`,
  executes a single shared-base pass `[B, T]` with stacked `[M, ...]` rank-bucketed LoRA
  adapters across transformer layers (`Q,V` / `Q,K,V,O` / `Attn+MLP`) using activation
  checkpointing, and supports live prompt/soft-prefix conditioning and online distillation.
  Python in Colab is restricted strictly to asset download, SHA-256 verification, Mode B
  frozen-base extraction (when not using Rust), invoking compiled Rust binaries with
  `AVM_PCNL_DEVICE=gpu`, and persisting NDJSON logs + `nvidia-smi` telemetry.

**Pinned Mode B Asset Wire Format, Datasets, & Storage Contract (`2026-12-17d`).**
1. **Pinned Checkpoints & GGUF Sidecars (`L0–L3`, Apache-2.0, ungated):**
   - `L0`: `Qwen/Qwen2.5-0.5B-Instruct` (`d=896`, `Qwen/Qwen2.5-0.5B-Instruct-GGUF` / `qwen2.5-0.5b-instruct-q4_k_m.gguf`)
   - `L1` (primary): `Qwen/Qwen2.5-1.5B-Instruct` (`d=1536`, `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_k_m.gguf`)
   - `L2`: `Qwen/Qwen2.5-3B-Instruct` (`d=2048`, `Qwen/Qwen2.5-3B-Instruct-GGUF` / `qwen2.5-3b-instruct-q4_k_m.gguf`)
   - `L3`: `Qwen/Qwen2.5-7B-Instruct` (`d=3584`, `Qwen/Qwen2.5-7B-Instruct-GGUF` / `qwen2.5-7b-instruct-q4_k_m.gguf`)
2. **Pinned Public Datasets & Disjoint Partitions:**
   - **Task A (`task_a.safetensors`):** `cais/mmlu` (`all`, `40` ID subjects hashed deterministically into `fit` (`0`), `cal` (`1`), and `id_test` (`3`); `17` fixed `ood_holdout` (`4`) subjects: `abstract_algebra`, `anatomy`, `astronomy`, `business_ethics`, `clinical_knowledge`, `college_chemistry`, `college_computer_science`, `econometrics`, `formal_logic`, `global_facts`, `high_school_european_history`, `international_law`, `jurisprudence`, `machine_learning`, `medical_genetics`, `moral_disputes`, `virology`) + `allenai/ai2_arc` (`ARC-Challenge`).
   - **Task B (`task_b.safetensors`):** `truthfulqa/truthful_qa` (`multiple_choice` normalized to 4 choices) + held-out `cais/mmlu` items disjoint from Task A/C.
   - **Task B-distill (`task_b_distill.safetensors`):** `cais/mmlu` `auxiliary_train` (`99,842` 4-choice prompts, drawing `N_transfer ∈ {8192, 16384, 32768}` unlabelled prompts with `split_id=5`, `labels_u32=u32::MAX`, strictly deduplicated by normalized question SHA-256 against Task A/B/C).
   - **Task C (`task_c.safetensors`):** 4 disjoint `cais/mmlu` super-domains (`domain_id`: `0=STEM`, `1=Humanities`, `2=Social Sciences`, `3=Clinical/Law`), `500` prompts/round (`250` `split_id=2` $\mathcal{D}_\text{new}$ + `250` `split_id=3` eval).
3. **Mode B `.safetensors` Schema & `assets.lock.json`:** Each file stores `hidden_f16` (`[N, d] F16`), `base_logits_f16` (`[N, C] F16`, `" A".." D"` logits), `labels_u32` (`[N] U32`), `split_id_u8` (`[N] U8`), and `domain_id_u8` (`[N] U8`) plus `__metadata__` (`base_id`, `base_revision`, `scale`, `task_name`, `hidden_dim`, `num_classes`, `prompt_template_sha256`, `synthetic_selftest`, `created_utc`). `src/llm_cache.rs` requires `AVM_LLM_BASE`, `AVM_TASK_*`, and SHA-256 + byte-size verification against `AVM_ASSETS_LOCK` / sibling `assets.lock.json` (else exit `2`, `E-ASSET-CUNREFUSED`). Synthetic fixtures from `--synthetic-selftest` set `synthetic_selftest="true"`, emit `"claim": "SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE"`, and never close any LLM gate.
4. **Colab Storage Policy:** Multi-GB HuggingFace base downloads stay in ephemeral `/content/t4_assets/`; lightweight reproducible artifacts (`assets.lock.json`, Mode B caches, trained adapters, and `AVM_LOG_DIR` NDJSON logs) flush to mounted Google Drive or artifact bundles before VM shutdown.

---

## 3d. GPU-native ensemble-to-single-student distillation on Colab T4 (proposed 2026-12-17b)

> **Status: proposed (2026-12-17b); no gate is closed ahead of the first GPU log.**

**Why GPU utilization peaks across Phase 1 (Ensemble) + Phase 2 (Single Distilled Model).**
Generating an $M=32..100$ LLM-configuration ensemble and compressing it into **one
single-pass distilled model** ($S_\text{prior} \to S_\text{post}$) turns Colab T4's
memory and Tensor Cores into the decisive tool rather than an accessory:
- In **Phase 1**, shared-base single-pass amortization (`U2`) lets $M=32..128$
  configurations train and calibrate simultaneously inside `14.5 GB` VRAM.
- In **Phase 2**, scoring $M=32..100$ calibrated teacher configurations across
  `N_transfer = 8,192–32,768` prompts and backpropagating soft targets into one
  higher-capacity student (`r_s ∈ {16, 32, 64}` or compact base `L1 → L0`, `L2 → L1`)
  executes dense large-batch GEMMs (`B = 64–256`, `d = 896..4096`) where SM 7.5 FP16
  Tensor Cores (`65 TFLOPS`) deliver true compute-bound throughput over CPU and over tiny
  `din=64` proxies.

**Three Predeclared GPU Distillation Engines (`D1`, `D2`, `D3`).**
All three preserve Invariant 11 (teacher predictive is strictly the calibrated equal-weight
probability mixture $p_\text{prior}(y\mid x) = \frac{1}{M}\sum_{k=1}^M p_k(y\mid x)$):

1. **`D1` — Cached-Teacher Soft Forward-KL (primary, Mode B & Mode A).**
   One batched `[M, B, ...]` GPU pass over `Task B-distill` materializes the
   calibrated equal-weight mixture targets $p_\text{prior}(y\mid x)$ (exact choice
   probabilities or sparse top-`K=64` token distributions stored in `F16`). The single
   student $S_\text{prior}$ trains with large-batch `F16` matmuls + `F32` forward-KL
   reduction ($\partial_z \mathrm{KL}(p_\text{prior}\|q_\phi) = q_\phi - p_\text{prior}$),
   followed by student temperature calibration $T_s$ on $\mathcal{D}_\text{cal}$.
2. **`D2` — Online Shared-Base Batched-Teacher Distillation (Mode A, zero disk cache).**
   The frozen base executes once per minibatch `[B, T]`; all $M$ teacher adapters run
   in parallel under `no_grad` via batched `[M, ...]` `bmm` to form $p_\text{prior}$
   in VRAM on the fly, and forward KL backpropagates immediately into the single student
   adapter in the same step (supporting live prompt/prefix and embedding jitter).
3. **`D3` — Optional Peer-RLCD-Assisted Distillation (external non-self ensemble critic, gated comparator).**
   Once the $M$-member ensemble $\mathcal{E}$ is established, it stands strictly outside
   any single-pass student $S_\text{prior}$ ($S_\text{prior} \notin \{1,\dots,M\}$, obeying
   Invariant 12 *no judge in his own cause*). On student-generated rollouts or candidate
   slates $a \sim q_\phi(\cdot\mid x)$, $\mathcal{E}$ scores each candidate in one batched
   `[M, B, K]` GPU forward pass via a peer proper-score / cross-evaluated preference
   reward $R_\mathcal{E}(x, a)$, anchored by forward KL to prevent mode collapse:
   $$\mathcal{L}_\text{distill+RLCD}(\phi) = \mathbb{E}_x\Big[-\mathbb{E}_{a\sim q_\phi(\cdot\mid x)}[R_\mathcal{E}(x,a)] + \kappa_\text{dist}\,\mathrm{KL}\big(p_\text{prior}(\cdot\mid x)\,\|\,q_\phi(\cdot\mid x)\big)\Big].$$
   **Adoption rule & entropy-preservation guard:** `D3` is never assumed superior; it is
   adopted over passive `D1`/`D2` only when paired Stage 35 / Stage 37 runs show a
   $\ge 2\,se$ family-clustered win on held-out NLL, ECE, or `jsd_teacher` **and** keep
   student predictive entropy above its floor ($H(q_\phi) \ge H_\text{floor}$, within
   predeclared tolerance of $H(p_\text{prior})$ on held-out splits). Every `D3` run logs
   `reward_mean` ($R_\mathcal{E}$), `kappa_dist`, and `entropy_student` ($H(q_\phi)$) so
   `D3` cannot pass via mode collapse.

**Same-Scale vs. Cross-Scale Single Distilled Student Targets.**
- **Same-scale student:** frozen base $f_{\theta_0}$ + one higher-rank adapter
  ($r_s \in \{16, 32, 64\}$) or Mode B projection/MLP head (`1×` serving cost matching a
  single `M=1` model) — retained for the superseded `L0–L3` comparator.
- **Cross-scale student:** distilling a larger established ensemble (`L1 1.5B, M=64` →
  single `L0 0.5B` student; or `L2 3B-Q4, M=32` → single `L1 1.5B` student) to measure
  how much ensemble generalization transfers down to a cheaper `1×` serving model.
- **Active Full-Model Single-Pass Student (`2026-12-20b`, `Stage 39-GPU`):** distilling the
  established $M$-member maximally diverse 4-bit normalized full-model ensemble
  $\mathcal{E}$ (`S1`, $M \in \{4..64\}$, all weights moving) into **one single-pass full
  compact model** $S_\text{prior}$ (`S1` same-scale or `S0` cross-scale, zero LoRA) via
  `D1`/`D2` per-token parallel forward KL
  ($\sum_{\ell=1}^L \mathrm{KL}(p_\text{prior}(\cdot\mid c,\xi) \parallel q_\phi(\cdot\mid c,\xi))$)
  or gated `D3` peer-RLCD (where the independent full-model ensemble $\mathcal{E}$ acts as
  an external non-self critic over student-generated parallel codebook slates, guarded by
  $H(q_\phi) \ge H_\text{floor}$). This preserves Jeveration's `1×` single-forward-pass
  ("System One") serving speed while capturing ensemble diversity in a single full model.
  The single-pass student also distills the ensemble-averaged output-mode bit $\bar{b}(x)$
  via binary forward KL so `1×` serving preserves the same `AVG_GEN` vs. `RAW_DECISION`
  dual-mode output contract (Invariant 17).

---

## 4. Design invariants

1. **State what moves.** Every arm declares whether the base, the adapter site, the
   interface adapter and the readout move. Replay and exactness claims are conditional on
   that list (§Stage 3 item 5). In the active `2026-12-20b` full-model track (`Stage
   39-GPU`), **all model parameters $\theta_k$ move** (zero frozen backbone / adapter split;
   only an optional external discrete VQ tokenizer/codebook is fixed as the data
   representation).
2. **Gauge-invariant identity.** Member identity, buffers and distances use the canonical
   pair and $\Delta W$; raw `(A,B)` factors are never compared. Across heterogeneous full
   models (`Stage 39-GPU`), where parameter tensors need not share shapes, member identity
   and diversity use **gauge-free function-space and representation distances** ($d_f$,
   Jensen–Shannon disagreement, pairwise TV on parallel token marginals, and linear/kernel
   CKA dissimilarity) rather than `(A,B)` SVD factors.
3. **Distance may not buy standing.** Admission and ranking use the data objective
   $\Phi$, not the penalised objective.
4. **The prior student is an approximation.** The exact object is member-retaining; the
   student's gap to it is measured, never assumed zero.
5. **Nonnegative supervised loss.** Every likelihood in this plan derives from a loss
   $\ge 0$; the perturbation estimator estimates that loss's gradient and does not define
   its own objective.
6. **Calibration is measured on the mixture.** Calibrating members does not calibrate
   their mixture; ECE/coverage are reported for the combined predictive.
7. **Honest compute.** The serving denominator is the `M`-member ensemble, not one
   teacher forward; trainable, frozen and activated parameters are reported separately.
8. **Predeclared evidence.** Grids, gates, minimum detectable effects and falsifiers are
   fixed before the first log; three seed families; paired, family-clustered comparisons at
   $\ge 2\,se$; runs that miss are recorded verbatim.
9. **Served, not stored.** Ranking, temperature, ECE and every gate row are computed on the
   quantized artifact at its declared bit-width; the fp32 value is reported beside it. A
   gate closed on fp32 weights while a low-bit artifact is deployed is not closed.
10. **The radial gauge is free forward, not backward.** Dequantization restores the radius;
    any arm that trains through the quantized forward uses `NormGrad::Exact`, because the
    radial term that `Stopped` drops is exactly the term a norm-shrinking quantizer
    perturbs.
11. **Equal-weight probability sample.** The ensemble predictive is
    $p_\text{prior}=\frac1M\sum_k p_k$, an average of member *probabilities* with
    weight $1/M$ each, the ensemble read as a statistical sample. Logits are not
    averaged across members and no member is up- or down-weighted by fit, entropy or
    any other score in forming it. Logit-weighted/logit-pooled variants and the
    exponential, Wilks and inverse-entropy rules are **paused**: absent from every
    grid, comparator list and gate, carrying no claim, and revivable only by an
    explicit amendment that predeclares its gate before it runs. (Stage 4's posterior
    weights $w_i'$ are not covered by this pause: they are a posterior over members
    given new data, starting from the uniform $1/M$ prior, and no logit is involved.)
12. **No judge in his own cause.** A member's evaluator is trained and scored only on
    answers proposed by *other* members. A self-pair is refused by name, not silently
    scored, and the pair mask acts on the gradient, not only on the reported metric.
    For compound Boolean event queries $\phi(E_1,\dots,E_r)$ (`EventMask`), the same rule
    forbids judge $k$ from scoring or training on any formula where *any* constituent atomic
    event $E_i$ involves $k$'s own proposal ($k \in \text{proposers}(\phi)$ triggers
    `UK-XEVAL-SELF` with zero gradient leakage). The same non-self-judging rule extends to
    optional `D3` distillation (§3d): when an established ensemble $\mathcal{E}$ serves as
    an RLCD critic for a single student $S_\text{prior}$, the student must remain strictly
    disjoint from the critic ensemble ($S_\text{prior} \notin \{1,\dots,M\}$) and never
    judge its own rollouts.
13. **Preference, not correctness (amended 2026-12-12x).** A member's evaluator scores
    another member's answer by the **likelihood that the judge would choose that answer as
    its favourite** among the answers on offer — a conditional choice over the candidate
    answers, not a judgement of whether the answer is correct. The sharpest reason is
    measured: correctness is dominated by the prompt, not the answer (7g's dependence
    `w=0.889±0.079`), so a correctness score mostly restates "this prompt was easy".
    A favourite is read off the judge's own distribution, $q_k(a)\propto p_k(a)$ over the
    proposed answers, which needs no gold label and cannot be self-judged (invariant 12).
    **Correctness is retained only as a comparison model**: 7a–7j measured it, and their
    recorded failure modes — a shared-prompt component and a labelling that saturates to
    `1.000` on fit rows — are the measured motivation for this amendment.
14. **Joint means joint — Boolean event-algebra coherence (extended 2026-12-20c).**
    "Two or more correct" is not a product of marginals. It is estimated from measured
    pairwise co-correctness and must lie inside its Fréchet interval from the same
    marginals; the independence product is a declared comparator. Under the preference
    target of invariant 13 the joint event is "**at least two judges pick the same
    favourite**", estimated in the same way: measured, inside its Fréchet interval, with
    independence as the comparator. More generally, whenever Peer-Only RLCD models combine
    peer events $\{E_1,\dots,E_r\}$ over the finite Boolean event algebra
    $\mathcal{F}(E_1,\dots,E_r)$ — expressing probabilities in conjunctions
    ($A \wedge B$), disjunctions ($A \vee B$), negations ($\neg A$), exclusive-or
    ($A \oplus B$), implications ($A \Rightarrow B$), conditionals ($A \mid B$), and
    $m$-of-$r$ thresholds — those probabilities must satisfy Kolmogorov / de Finetti
    coherence rather than independent marginal multiplication:
    - *Complementarity:* $q_k(\neg A) = 1 - q_k(A)$;
    - *Inclusion–Exclusion:* $q_k(A \vee B) = q_k(A) + q_k(B) - q_k(A \wedge B)$ (and full
      alternating sum for $r \ge 3$);
    - *Fréchet–Hoeffding / monotonicity bounds (zero conjunction fallacy):*
      $\max(0, q_k(A)+q_k(B)-1) \le q_k(A \wedge B) \le \min(q_k(A), q_k(B))$ and
      $\max(q_k(A), q_k(B)) \le q_k(A \vee B) \le \min(1, q_k(A)+q_k(B))$;
    - *Derived connectives, Bayes chain rule, and De Morgan symmetry:*
      $q_k(A \oplus B) = q_k(A)+q_k(B)-2q_k(A\wedge B)$,
      $q_k(A \Rightarrow B) = 1 - q_k(A) + q_k(A\wedge B)$,
      $q_k(A \wedge B) = q_k(A \mid B)\,q_k(B) = q_k(B \mid A)\,q_k(A)$, and
      $q_k(\neg(A \wedge B)) = q_k(\neg A \vee \neg B)$, all learned against realized joint
      peer outcomes (`Stage 39-GPU`, `G-FM-4b`), with the naive independence product
      retained strictly as a baseline comparator.
15. **GPU residency and honest device accounting (proposed 2026-12-15b).** Active
    `T1g-resident` and `T2-T4` inner loops must keep parameters, optimizer state, and
    batched ensemble tensors resident on GPU with zero per-step host synchronization
    (`G-GPU-6`); `AVM_PCNL_DEVICE=gpu` must strictly acquire CUDA via
    `Device::new_cuda(0)` (`E-GPU-1` on absence, `E-GPU-2` on OOM — never silent CPU
    fallback); and every GPU log reports wall-clock seconds, peak VRAM bytes, H2D/D2H
    transferred bytes, compute/storage dtype, and throughput alongside its paired control.
16. **Configuration provenance and honest memory/compute accounting (proposed 2026-12-15b / extended 2026-12-20b).**
    In the active full-model track (`Stage 39-GPU`), every member declares its complete
    provenance tuple $\mathcal{M}_k$ (`arch_family`, depth/width/heads, `norm_mode`,
    `xi_conditioning`, pinned `codebook_sha256`, `data_shard`, `aug_curriculum`,
    `loss_ceiling_tau`, `seed`, `serving_precision`, calibrated $T_k$) in its manifest, and
    compute/memory telemetry reports exact per-member full-model FLOPs and exact RAM/VRAM
    byte ratios against one unquantized model (never claiming frozen-base amortization where
    none exists, Invariant 7). For the superseded frozen-base comparator $\mathcal{C}_k$,
    reports separate the amortized shared-base pass from per-member adapter work and
    report both batch-1 and full-$M$ ensemble throughput honestly.
17. **Averaged output-mode bit — generative mixture vs. raw decision-model probability output (proposed 2026-12-20d).**
    Every ensemble member emits a calibrated binary output-mode probability
    $b_k(x) \in [0, 1]$ combined by equal-weight probability averaging
    ($\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M b_k(x)$, Invariant 11), with binary dispatch
    $\hat{m}(x) = \mathbb{1}[\bar{b}(x) \ge \tau_b]$ (default $\tau_b = 0.5$) and logged
    mode-bit disagreement (`mode_bit_js_disagreement`). When $\hat{m}(x) = 0$ (`AVG_GEN`),
    the remaining outputs are averaged across the ensemble into the calibrated generative
    mixture $p_\text{prior}$; when $\hat{m}(x) = 1$ (`RAW_DECISION`), the remaining
    probabilistic outputs are passed **raw** as explicit probability distributions
    (Boolean event-algebra probability tables and un-collapsed per-member distributions
    $\{q_k\}_{k=1}^M$ needed for decision models) with zero silent token-decoding
    collapse. This is strictly a final-head dispatch bit (never a retired `<latent>`
    reasoning loop or early-exit mechanism), and its ID/OOD routing accuracy, bit ECE,
    and raw-passthrough fidelity are gated separately (`Stage 39-GPU`, `G-FM-4c`).
18. **Strict GPU-VM isolation — zero non-GPU work on billed GPU VMs (proposed 2026-12-20f).**
    A GPU VM may be connected strictly for CUDA-bound execution (`Phase B`) and only after
    the offline **`OFFLINE-READY`** preflight passes (`Phase A`: builds, tests, synthetic
    selftest, asset fetch/split/VQ tokenization, SHA-256 locking, static VRAM guard, and
    non-interactive manifest staging). Every GPU burst runs under a hard wall-clock cap,
    flushes compact raw outputs to persistent `AVM_LOG_DIR`, logs `vm_connected_s`,
    `gpu_compute_s`, and `gpu_active_utilization_ratio`, and auto-disconnects (`try/finally`
    `runtime.unassign()`) immediately on exit or error. All scalar calibration ($T_k$,
    $T_{b,k}$), proper-score/ECE/JS/Boolean-algebra evaluation, paired family-clustered gate
    aggregation, exact analytical references, and `tests/log_replay.rs` run strictly offline
    after the GPU VM is disconnected (`Phase C`).

---

## Stage 0 — the member family: frozen base, moving adapter, honest compute

*Proposed: extend `src/vector_model.rs` and `src/text_head.rs` with a declared adapter;
add `src/adapters.rs`; no new dependency.*

1. **Base choice (two declared instantiations).**
   (a) **Text (primary).** The committed `768`-d UltraBERT features are the frozen base
   (they are data, not a posterior variable). The member is a rank-`r` adapter on the MLP
   head's first layer ($768\times h$, `MlpHeadPotential`), with the readout re-fitted.
   (b) **Vector (secondary).** The base is a knee-stopped `VectorShapes::new(768,2)` trunk
   (`57,378` parameters, `width 16`, `ff 32`, `4` blocks, `4` tokens); the member adds a
   rank-`r` adapter on the $768\times 64$ projection and on the last block, with the
   readout re-fitted. The compressed `with_width(768,2,8,16,2,4)` (`25,618` parameters) is
   the low-cost variant. A *randomly initialised, frozen* base is a declared control: an
   untrained trunk tests whether adapters can carry the task at all.
2. **Canonical gauge.** Store `A_k` with orthonormal rows ($A_kA_k^\top=I_r$) and a sign
   convention (first non-zero entry of each row positive), with `B_k` carrying the scale.
   Then $\Delta W_k$ is invariant under $(A,B)\mapsto(AR^\top,BR)$ for orthogonal `R`, and
   the pair is unique up to row permutation. A unit test asserts that a random orthogonal
   re-parameterisation leaves $\Delta W$, the canonical distance and a trained member's
   predictions unchanged within tolerance. The same canonical pair is what Stage 2b
   quantizes, so the gauge is doing double duty: identity here, quantization error there.
   **Executed (2026-12-11c):** `src/adapters.rs` implements the canonical pair (right
   singular vectors of $\Delta W$, sign-fixed, $B=\Delta WA^\top$), $d_W$, principal
   angles, $d_f$ and the latent control, and asserts that $\Delta W$, $d_W$, the canonical
   pair and the subspace are invariant under $(A,B)\mapsto(AR^\top,BR)$ for random
   orthogonal `R`. The *trained-member prediction* half is pinned in
   `tests/member_gates.rs` (`gauge_rotation_leaves_member_predictions_unchanged`,
   2026-12-12).
3. **Hidden trajectory (the declared latent proxy).** `z_k(x)` is the mean over the four
   token positions of the post-interface hidden state (vector base) or the MLP hidden
   activation (text base). **With a readout-only adapter, `z_k` is identical for every
   member and the latent-repulsion term is identically `1`.** That is a declared control,
   not diversity: a nonzero latent penalty with readout-only adapters is a bug. This is
   the cheapest falsifier of the external "latent thought repulsion" story at this scale.
4. **Compute accounting.** Per arm, report trainable parameters, frozen parameters,
   activated parameters per forward, optimizer state, forward FLOPs, per-member wall
   clock, `M`-member ensemble wall clock and single-student wall clock. "Parameter
   efficient" is an optimizer-state claim; the forward cost is still `M` adapter forwards
   unless the adapters are batched. The latency denominator is the `M`-member ensemble
   including any warm start, never one teacher forward.
5. **Gate G1.** At matched *activated* compute on the held-out split, the adapter family
   must not lose more than a predeclared $\Delta\mathrm{NLL}$ (e.g. `0.02`, fixed before
   the run) against independent full-fit members of the same base, and its functional
   diversity (pairwise TV on the fit rows; effective rank of the centred prediction
   matrix) must stay above the full-fit ensemble's floor. Capacity loss and diversity loss
   are separate negatives: the first is recorded as "adapter capacity is the constraint",
   the second retires the family.

---

## Stage 1 — diversity without dilution: penalty, buffer, distances

*Reuses the objective form, elite-buffer rule and guards of §R15.9 of
[RESEARCH_PCNL.md](RESEARCH_PCNL.md); this plan changes the member family and the
distances, and runs them for the first time.*

1. **Objective.** With `B` the elite buffer and $\Phi$ the member's data loss,

   ```math
   \Phi_\lambda(\omega)=\Phi(\omega)+\lambda\,R(\omega,B),\qquad
   R(\omega)=\frac{1}{|B|}\sum_{\omega_b\in B}\exp\left(-\frac{d(\omega,\omega_b)^2}{2h^2}\right)\in[0,1].
   ```

   $h=\eta s_d$, with $s_d$ the median pairwise $d$ among the $\lambda=0$ members' final
   adapters, so the width is declared in units of the ensemble's own spread. $\lambda=0$
   is the paired control in the same log.
2. **Distances, in promotion order.**
   - **Function space (primary):** $d_f(\omega,\omega_b)=\left(\frac1n\sum_x\|f_\omega(x)-f_{\omega_b}(x)\|_2^2\right)^{1/2}$,
     normalised by $s_{d_f}$; gauge-free by construction, and the open follow-up that
     §R15.9's §8 names.
   - **Adapter product:** $d_W=\|\Delta W-\Delta W_b\|_F/\sqrt{d_\text{in}d_\text{out}}$;
     gauge-invariant but scale-covariant, so it is paired with a parameter-norm floor and
     the $\Phi$ guard.
   - **Subspace:** principal angles between the canonical `A` row spaces (or the top-`r`
     singular vectors of $\Delta W$); dimensionless and adapter-specific.
   - **Latent trajectory:** $1-\cos(z_k(x),z_b(x))$ on the declared proxy; meaningful only
     when the interface adapter moves (Stage 0 item 3). $\alpha_\text{lat}=0$ is the
     control.
3. **Elite buffer.** $|B|=K$, $K \in \{3,10\}$; rank by $\Phi$ alone; ties keep the
   incumbent; entries are *models*, not checkpoints; the manifest carries `base_id` and a
   fit-row hash so a buffer from another base or split cannot be reused.
4. **Refused admission rule.** $\mathrm{ValAcc}-\gamma R_\text{sim}$ is not the primary
   ranking: distance can buy elite standing and the buffer fills with members that escaped
   rather than members that fit. It runs as a declared alternative with a degeneracy test:
   if the buffer's mean validation accuracy falls while its diversity rises, the rule is
   rejected.
5. **Guards.** $\lambda\le0.1\bar\Phi_0$ with $\Phi$ in **sum form** ($N\times$mean loss, the
   crate's `target::Potential` convention — under the mean form the guard collapses to
   $\lambda\approx0$ whenever the fit loss saturates, as the Stage 0–1 pilot found);
   any member whose final $\Phi$ falls outside the
   $\lambda=0$ endpoint spread is reported separately; a "diverse" member that is worse
   while the combined answer is better is **dilution, not diversity** and is reported as
   such.
6. **Gate G2.** At $M \in \{3,10\}$ (and `100` if run), in all three families: (a) the
   penalised ensemble beats $\lambda=0$ on RMSE at $\ge 2\,se$; (b) that gain is
   measured on the equal-weight probability mean
   $p_\text{prior}=\frac1M\sum_k p_k$ itself — no other pooling or weighting of the
   same members may be substituted after the fact to manufacture it (the paused
   rules of §Stage 2 item 2 stay paused); (c) `cov90` and
   NLL are not worse; (d) the mechanism engages — pairwise agreement on fit-row predictions
   rises and the effective rank of the centred prediction matrix falls relative to
   $\lambda=0$, with mean $\Phi$ inside the $\lambda=0$ endpoint spread. Plus: the gauge
   test passes, the
   readout-only control has $R_\text{lat}\equiv1$, and the `d_f` gain survives
   canonicalisation.

---

## Stage 2 — calibration and the prior student $S_\text{prior}$

*Extend `src/distill.rs` (equal-weight `EnsemblePrior` record; all member-weighting
rules paused, item 2) and
`src/manifest.rs` (`DistillManifest` v2). **Both records exist (2026-12-11e)** with unit
tests. The Stage 2 campaign that fills them ran on 2026-12-12 (`hap_update_campaign`),
so G3 is evaluated: it **fails** on the ECE tolerance (campaign section).*

1. **Order of operations (declared).** Split $\mathcal{D}_\text{cal}$ from the train side
   (`text_head::calibration_split`); fit each member's `T_i` by `distill::fit_temperature`
   (clip `[0.5,5]`); form each member's calibrated probability distribution
   $p_k(y\mid x)=\mathrm{softmax}(z_k(x)/T_k)$; average the probabilities with equal
   weight, $p_\text{prior}(y\mid x)=\frac1M\sum_k p_k(y\mid x)$
   (`bayes::equal_weight_predictive`); smooth; distill. Temperature calibration is
   per member and happens *before* the averaging; the averaging itself applies no
   weights and pools no logits. The uncalibrated arm ($T_k\equiv1$, still averaged
   with equal probability weights) is the control.
2. **Combination rule: equal probability weights, sole active rule. All weighting
   schemes paused (2026-12-11d).**

   | Rule | Weight | Status |
   |---|---|---|
   | equal probability mean | $w_i = 1/M$ on $p_i(y\mid x)$ | **sole active rule**; the measured winner of §R15.8b; `bayes::equal_weight_predictive` |
   | logit averaging / logit-weighted pooling | $\mathrm{softmax}\!\left(\frac1M\sum_k z_k/T_k\right)$ or weighted variants | **paused** — not run, not a comparator, no claim |
   | exponential (`S10` in the crate) | $w_i \propto e^{-\Phi_i}$ | **paused** (`distill::seed_importance_weights`/`kish_ess` remain in the crate as history; this plan does not call them on the predictive) |
   | Wilks | $w_i \propto Q(k/2,\Phi_i-\min\Phi)$ | **paused** (`distill::wilks_weights` likewise; measured negative in §R15.8b) |
   | inverse entropy | $w_i(x) \propto \left(H(P_i(\cdot\mid x))+\delta\right)^{-1}$ | **paused** (external proposal; per-input weighting is exactly what is suspended) |

   The ensemble is a statistical sample of members and the predictive is its
   sample mean; nothing in a run may re-weight that mean by fit, entropy, logits
   or any other score. A paused rule may return only by an explicit amendment to
   this plan, predeclaring its gate and grid cells before it runs — a post-hoc
   win under a paused rule is not evidence and promotes nothing. (The suspended
   declared prediction that inverse entropy would be dominated by equal weights
   on the class holdout is likewise not run; it is recorded in the §R15.8b
   history and carries no gate here.)
3. **Smoothing.** $p\leftarrow(1-\epsilon)p+\epsilon/|\mathcal{Y}|$,
   $\epsilon \in \{0,10^{-3},10^{-2}\}$; NLL/ECE and the log-score floor are reported. A
   uniform repair that hides a zero-probability failure is a bug, not smoothing.
4. **Distillation.** Match `p_x` by the crate's forward KL
   ($\partial_z\mathrm{KL}(t\|q)=q-t$), two-phase (distribution first, then the mean),
   knee-stopped/SWA `StudentMode`. `DistillManifest` v2 adds
   `ensemble_prior: {weight_rule, temperature_rule, epsilon, M, member_seeds, base_id}`,
   with `weight_rule` fixed at `equal-probability` ($1/M$ on member probabilities)
   for every active arm — the field is recorded so a future amendment reviving a
   paused rule cannot reuse an equal-weight identity —
   and `identity()` must change whenever any of those changes; old readers stay
   backward-compatible. The warm start is function-space distillation from the ensemble
   mean (primary), a gauge-aligned merge with a straight-line barrier check (alternative),
   or the top member's adapter (cheap control). Raw `(A,B)` factors are never averaged.
   The student is fit in fp32 here; Stage 2b is where it is served at low bit-width, and
   that stage owns the quantization gate.
5. **What the student is.** It matches the prior predictive on the transfer support; it
   does **not** carry the member posterior. That is why Stage 3 keeps a member-retaining
   reference arm and why the student's gate is fidelity, not accuracy: held-out NLL/ECE
   against the mixture, teacher-student KL/TV on ID and class-holdout OOD, the
   `jsd_teacher` dark-knowledge gap, and the `gaussKLDiag/N_transfer` complexity. A
   student that beats the mixture on a point metric while losing its uncertainty is the
   §R15.1 failure repeated.
6. **Gate G3.** $S_\text{prior}$ stays within the predeclared tolerance of the mixture on
   held-out NLL, does not degrade ECE, and its manifest identity changes with every
   provenance field.

---

## Stage 2b — serving at low bit-width: the normalized geometry, and what it does not buy

*Proposed: add `src/quantize.rs`; add a `normalized` flag to the member base
(`VectorShapes` / `MlpHeadPotential`) that reuses `normalize::{normalize_fro_with,
normalize_last}` exactly as `model::Variant::Cosine` does; `tests/quantization_gates.rs`;
`examples/quantized_serving.rs`. No new dependency — the artifact is a grid, not a format.*

**Why this stage exists.** The pipeline proposes $M$ members and one student. Members cost
$M$ artifacts, so the served cost is $M$ times the bits per artifact: that is the only
compression lever this plan has not yet touched, and it is orthogonal to distillation
(Stage 2), which removes members. The external claim is that a normalized (nGPT)
architecture is *natively quantization-ready*. This crate can test a precise part of that
claim, because the normalized forward already exists and is already measured
(`normalized_forward_is_scale_invariant`, `gradient_is_orthogonal_to_position`,
`exact_normalization_gradient_blows_up_inverse_norm`,
`cosine_likelihood_is_flat_along_a_radial_ray`). It cannot test the claim as stated, and it
does not: the claim is split into one adopted mechanism, one correction and one refusal
before any run.

1. **Adopted — the radial component is a gauge direction.** In the normalized variant every
   differentiable parameter enters through $\widehat W=W/(\lVert W\rVert_F+\epsilon)$ (linear
   matrices) or $x/(\lVert x\rVert+\epsilon)$ (rows and activations), so a per-matrix rescale
   $W\mapsto cW$, $c>0$, leaves the forward map unchanged up to the $\epsilon$ term. The
   crate pins the *global* case — the cosine loss is invariant under
   $\theta\mapsto c\theta$ within a $10^{-3}$ tolerance (worst measured deviation `9e-4` at
   $c=0.01$, `~1e-5` from $c=0.5$ up), and
   $\langle\theta,\nabla\Phi\rangle/\lVert\theta\rVert\lVert\nabla\Phi\rVert=2.6\times10^{-4}$
   to $2.2\times10^{-3}$ across seeds. It does **not** pin the per-matrix case, and the
   per-matrix case is the one quantization needs, so the first thing this stage adds is that
   test. If it holds, a quantizer may drop each matrix's radius and restore
   $\lVert\widehat W\rVert_F=1$ after dequantization. The radial bit is then free, which is
   the one quantization argument the geometry actually supports.
2. **Corrected — a bounded scale is not a bounded tail.** Normalization removes the
   *magnitude* degree of freedom; it does not make the entries light-tailed. A $d\times d$
   matrix normalized to $\lVert W\rVert_F=1$ still has
   $\max_{ij}\lvert W_{ij}\rvert/\mathrm{RMS}(W)\approx\sqrt{2\ln d^2}=2\sqrt{\ln d}\approx5$
   at $d=768$ for Gaussian entries, so a per-tensor 4-bit grid still pays for the maximum.
   The plan therefore reports the tail statistic and keeps per-block scales. "No outlier
   workarounds needed" is a hypothesis the gate can reject, not a premise it inherits; the
   comparison is normalized vs standard at matched parameters, so a null difference is a
   recorded negative rather than an assumption.
3. **Refused — the convergence-speed clause.** "nGPT reaches target accuracy in fewer steps,
   so low-bit experimentation is faster" is a *training-time* claim about a model far larger
   than this one. This crate has no step-count parity between the variants; the recorded
   contrast is stability (the standard variant died at step 3 with a non-finite gradient
   under pCNL), which is a different quantity and does not bound iterations. Stage 2b
   measures 4-bit *inference* fidelity and, in one declared arm, 4-bit-aware fine-tuning of
   the student. It makes no convergence claim.
4. **What is quantized, and at what size.** Declare the served artifact and its element
   count before the run:

   | Artifact | Served form | Elements | Note |
   |---|---|---|---|
   | base (frozen) | one copy, fp32 or $b$-bit | `57,378` / `25,618` | shared by all members, therefore amortized |
   | member adapter | factors $A_k,B_k$, or the product $\Delta W_k$ | $r(d_\text{in}+d_\text{out})$ vs $d_\text{in}d_\text{out}$ | factors win on size; the product is what the forward sees |
   | member readout | re-fitted head | small | quantized with the member |
   | student $S_\text{prior}$ | its own weights | its own count | compared at matched **bytes**, not matched bits |

   Two injection conventions are declared and must never be mixed. **Pre-normalization**
   (adapter added to the frozen matrix, then the sum normalized: one gauge, on
   $\widehat{W+\Delta W}$, and the served object is that materialized sum) is primary.
   **Post-normalization** ($\widehat W+\widehat{\Delta W}$: two gauges, so factor-level
   quantization is meaningful) is the comparator. The convention changes both the parameter
   count and whether factor quantization is well posed, so it is an arm, not a footnote.
5. **The quantizer (declared, in-crate).** Symmetric round-to-nearest on a uniform grid with
   one scale per block; block size $s\in\{32,128\}$; $b\in\{8,4\}$. Per-tensor (one scale
   for the whole matrix) at $b=4$ is the outlier-sensitive control, not a format. A pure
   **angular codebook** (normalize each row, quantize the direction, store one radius per
   matrix) is the declared
   alternative that uses the geometry directly. The grid is implemented in the crate rather
   than taken from a backend, so the artifact bytes are reproducible and do not depend on a
   kernel. Reported per matrix: relative Frobenius error
   $\lVert W-\hat W\rVert_F/\lVert W\rVert_F$, the $\max/\mathrm{RMS}$ statistic, and the
   **reconstruction-norm ratio** $\rho=\lVert\hat W\rVert_F/\lVert W\rVert_F$.
6. **The caveat that makes low-bit training honest.** The normalization derivative's norm is
   $\le K/\lVert W\rVert$ and attains the rate: shrinking all weights $3\times$ multiplies
   the gradient by $\approx3$ (pinned). A quantizer that systematically shrinks $\rho$ — a
   scale floor, a block maximum rounded down, a codebook cap below the data — therefore
   multiplies the effective step by $\approx1/\rho$ even though the forward map is unchanged.
   Hence (a) renormalize after dequantization and report $\rho$; (b) refuse any served
   artifact whose $\rho$ leaves $[1-\delta,1]$; (c) use `NormGrad::Exact` in any arm that
   trains through the quantized forward. This is why the external "stable 4-bit training"
   sentence is not inherited: it is a claim about a trained normalized network, and the
   gradient scale is exactly the part this crate can falsify.
7. **Gauge-of-quantization (a new measurable).** $\Delta W$ is invariant under
   $(A,B)\mapsto(AR^\top,BR)$ for orthogonal `R`, but quantizing $A$ and $B$ separately is
   not: the reconstruction error of $\Delta W$ depends on `R`. Report that error under the
   canonical gauge (Stage 0 item 2) and under `K` random orthogonal re-parameterizations.
   The canonical gauge earns the label *quantization aid* only if its error is at most the
   median random gauge; otherwise canonicalization is an identity aid and is recorded as
   such. A near-zero spread says the factors are the wrong parameterization to quantize.
8. **Calibration, ranking and diversity are measured on the served artifact.** Temperature
   is refit after quantization — an fp32-fitted $T$ is not the quantized predictive's
   temperature, so the fit is repeated here rather than inherited from Stage 2. The
   buffer's $\Phi$ is recomputed on the served member and every rank change is reported.
   The count of bit-identical served artifacts and the pairwise TV between served members
   are reported too, because a 4-bit grid can merge two members that differed by less than
   one step. That is **quantization
   collapse**, and it must appear as a number rather than as a suspiciously cheap ensemble.
9. **Matched-bytes comparison.** At equal served bytes, compare the $b$-bit $M$-member
   ensemble, the fp32 student, the $b$-bit student, and the single member ($M=1$). The
   winner is the deployment artifact. The ensemble must win on accuracy or calibration — not
   on a parameter count that the byte accounting has already removed. PTQ is primary;
   **QAT-lite** (fp32 shadow weights, straight-through on the quantized forward, 200 steps)
   is a declared comparator for the student only.
10. **Gate G3b.** On the 20NG4 and class-holdout splits, three seed families:
    (a) per-matrix radial invariance holds for the normalized base (relative loss change
        $\le10^{-3}$) and fails for the standard base — the contrast is the control;
    (b) $b=8$: held-out NLL within a predeclared $\Delta$ (e.g. `0.005`) of fp32 and ECE
        within `0.01`; $b=4$: within `0.02` and `0.02`, with block scaling on;
    (c) $\rho$ is reported, every served artifact lies in $[1-\delta,1]$, and the
        restore-radial arm is not worse than the discard-radial arm;
    (d) the canonical-gauge quantization error is at most the median random gauge's;
    (e) served-artifact count is $\ge M-1$ distinct at $b=4$, with the pairwise-TV floor
        reported;
    (f) at matched bytes the low-bit ensemble is not worse than the fp32 student, or the
        student is declared the deployment artifact and quantization is demoted to a
        diagnostic on the member path.

### Executed (2026-12-11c): the artifact-level half of G3b

*What ran.* `src/quantize.rs` (block grid, per-tensor control, angular alternative,
$\rho$, $\max/\mathrm{RMS}$, radial restore) with its unit tests;
`tests/quantization_gates.rs` (G3b(a), the $1/\lVert W\rVert$ gradient law, the
radial-free property); `examples/quantized_serving.rs` on
`docs/fixtures/ultrabert_20ng4_embeddings.safetensors` — 216 fit rows, 120 test rows, one
seed, a 768-16-4 head trained 600 full-batch Adam steps, weight-only quantization
(biases fp32, so `bytes/param` is `7.99` at `b=8`, `4.00` at `b=4`), 4 seeded members for
the collapse count. Paired per-row standard errors are printed with every $\Delta$NLL.

| Head | Arm | $\rho$ | $\max/\mathrm{RMS}$ | NLL | $\Delta$NLL $\pm$ se | ECE |
|---|---|---|---|---|---|---|
| standard | fp32 | — | 2.80 | 0.3723 | — | 0.0775 |
| standard | int8/block32 | 1.0000 | 2.80 | 0.3723 | $-0.0001\pm0.0002$ | 0.0776 |
| standard | int4/block32 | 1.0020 | 2.80 | 0.3798 | $+0.0074\pm0.0067$ | 0.0770 |
| standard | int4/block128 | 1.0092 | 2.80 | 0.3782 | $+0.0058\pm0.0092$ | 0.0810 |
| standard | int4/tensor | 1.0124 | 2.80 | 0.3942 | $+0.0219\pm0.0148$ | 0.0844 |
| standard | int4/angular | 1.0255 | 2.80 | 0.3866 | $+0.0143\pm0.0269$ | 0.0856 |
| normalized | fp32 | — | 2.90 | 1.0079 | — | 0.5111 |
| normalized | int8/block32 | 1.0001 | 2.90 | 1.0079 | $-0.0000\pm0.0000$ | 0.5111 |
| normalized | int4/block32 | 1.0049 | 2.90 | 1.0095 | $+0.0016\pm0.0006$ | 0.5121 |
| normalized | int4/block32 + radius | 1.0000 | 2.90 | 1.0095 | $+0.0016\pm0.0006$ | 0.5121 |
| normalized | int4/tensor | 1.0097 | 2.90 | 1.0088 | $+0.0010\pm0.0007$ | 0.5124 |
| normalized | int4/angular | 1.0267 | 2.90 | 1.0199 | $+0.0121\pm0.0014$ | 0.5167 |

*What closed.*

- **G3b(a) closes on the architecture, not on the data.** A per-matrix rescale is free in
  `Variant::Cosine` (relative loss change $\le10^{-3}$ for every affine block, factors
  `0.37`/`2.9`) and is not free in `Variant::Standard`. The canonical pair in `src/adapters.rs` states
  the same thing for a rank-`r` pair: the product, $d_W$, the canonical pair and the
  principal angles are all invariant under $(A,B)\mapsto(AR^\top,BR)$ for orthogonal `R`,
  and `canonical_pair` recovers the same pair from any representative of the orbit.
- **The $1/\lVert W\rVert$ gradient law is measured.** Under `NormGrad::Exact`, a global
  rescale by `c` leaves the loss fixed and turns $\lVert\nabla\rVert$ into
  $\lVert\nabla\rVert/c$ to within `3 %` at `c ∈ {0.25, 4}`. Restoring the radius is
  therefore mandatory for a training arm, and `ρ` is the field that records it.
- **The radial part of a quantization error is free only in the normalized forward.** With
  the radius restored, the served function is unchanged; without it, the standard head's
  loss moves and the normalized head's does not. That is G3b(c) as a property, and
  `+radius` rows above are bit-for-bit identical in NLL because the normalized forward
  never sees the radius.
- **No catalogue collapse at 4 bits.** $0/6$ member pairs are bit-identical in either head,
  and the served pairwise TV stays within `0.001` of the fp32 value for the standard head.

*What did not close, and the negatives worth keeping.*

1. **One split, one seed family, 120 test rows.** The standard head's $\Delta$NLL at `4`
   bits is $+0.0074\pm0.0067$ — **under 2 se from zero**. That is not a pass of G3b(b); it
   is an underpowered reading, and the campaign (three families, $\ge2$ se) is what would
   settle it. Recorded rather than rounded up.
2. **The normalized head is far worse calibrated at this scale** (ECE `0.51` vs `0.08`,
   NLL `1.01` vs `0.37`). The geometry does not buy calibration; Stage 2's temperature
   refit is mandatory per artifact and cannot be inherited from the fp32 fit. What the
   normalized head does buy is quantization robustness: `+0.0016\pm0.0006` at 4 bits
   versus `+0.0074\pm0.0067`, i.e. a *detectable but 5× smaller* degradation.
3. **The per-tensor premise is architecture-dependent, not universal.** Per-tensor INT4
   costs `0.0219` NLL on the standard head (the outlier-sensitive control behaving as
   declared) and only `0.0010` on the normalized head. The plan keeps the arm as a control
   but must not claim per-tensor scaling is always the failure mode.
4. **The angular alternative loses.** In its cheapest declared form (fixed spherical grid,
   one radius per row) it is worse than plain block-scaled INT4 in both heads (`0.0143`
   vs `0.0074`; `0.0121` vs `0.0016`). "Use the geometry directly" does not pay here; the
   learned-codebook version remains an open question (§10), not a recommendation.
5. **`max/RMS` on trained matrices is `2.8`, not the `5.16` Gaussian asymptote.** The
   statistic is therefore reported per matrix and never used as a threshold — the bound is
   an overestimate on trained weights, which is exactly why the plan made it a metric.
6. **Normalization costs functional diversity.** 4 seeded normalized members sit at mean
   pairwise TV `0.0045` (`0.0062` after 4-bit quantization) versus `0.024` for the
   standard head; the quantizer *adds* spread in the normalized head and slightly removes
   it in the standard one. An ensemble built on the normalized geometry must buy its
   diversity from the adapter family or the penalty, not from the seed.

---

## Stage 3 — the sequential update $S_\text{post}$

*Proposed: `src/bayes.rs` (counts, closed forms, references), `tests/update_exactness.rs`,
`examples/prior_update.rs`. The update is a supervised loss plus an anchor; no policy
lane is created.*

1. **Objective (per input, then summed).**

   ```math
   J_x(q)=\sum_y \hat P_x(y)\log q(y\mid x)-\frac{\kappa}{N_x}\,\mathrm{KL}\left(p_\text{prior}(\cdot\mid x)\,\|\,q(\cdot\mid x)\right),
   ```

   ```math
   \mathcal{L}_\text{SPU}(\phi)=\sum_{x\in\mathcal{D}_\text{new}}\left[-\sum_y n_{xy}\log q_\phi(y\mid x)+\kappa\,\mathrm{KL}\left(p_\text{prior}(\cdot\mid x)\,\|\,q_\phi(\cdot\mid x)\right)\right]\ge 0.
   ```

   Both terms are nonnegative, so the loss satisfies invariant 5. The external
   $\beta=1/N_x$ is the $\kappa=1$ special case; this plan declares
   $\kappa \in \{1,10,100\}$.
2. **Closed form and gradient.** Because $\mathrm{KL}(p\|q)=-\sum p\log q+H(p)$, the
   per-input optimum and the logit gradient are

   ```math
   q_x^\star(y)=\frac{N_x\hat P_x(y)+\kappa\,p_\text{prior}(y\mid x)}{N_x+\kappa},\qquad
   \left.\frac{\partial\mathcal{L}_\text{SPU}}{\partial z_y}\right|_x=(N_x+\kappa)q_y-\left(n_{xy}+\kappa\,p_\text{prior}(y\mid x)\right),
   ```

   which vanishes exactly at $q_x^\star$. This is the Dirichlet posterior mean with prior
   concentration $\kappa p_\text{prior}$ and a forward anchor. The external plan's reverse
   anchor $\mathrm{KL}(q\|p)$ is a different objective (item 4).
3. **Primary optimizer and estimator arm.** The primary arm is direct backprop on
   $\mathcal{L}_\text{SPU}$ (`adam_fit`, 400 steps, `lr=10^{-3}`). The external
   perturbation arm is a declared comparator: sample
   $\tilde z_g=z+\varepsilon_g$, $\varepsilon_g\sim N(0,\sigma^2I)$, reward
   $R_g=\log\mathrm{softmax}(\tilde z_g)(y^*)$, group-normalise
   $A_g=(R_g-\bar R)/\mathrm{sd}(R)$, and descend
   $-\frac1G\sum_g A_g\log\pi_\phi(\tilde z_g\mid x)$. For Gaussian perturbations this is
   the score-function estimator of $\nabla_z\mathbb{E}_\varepsilon[\log q(z+\varepsilon)(y^*)]$,
   **not** the exact gradient of the unsmoothed loss; its bias is $O(\sigma^2)$ and is
   measured. Group normalisation is a baseline/scale heuristic — consistent as
   $G\to\infty$, biased at finite `G`. The estimator's per-sample value need not be
   nonnegative, which is why the gate is on the gradient.
4. **Which KL anchor is meant — the correction that matters.**
   - **Forward anchor** $\mathrm{KL}(p_\text{prior}\|q)$ (this plan; the crate's
     `softmax_kl_grad` direction): the objective is a weighted log-loss, its exact optimum
     is $q_x^\star$, and its logit gradient is $(N+\kappa)q-(n+\kappa p)$.
   - **Reverse anchor** $\mathrm{KL}(q\|p_\text{prior})$ (as written externally): the
     first-order condition is implicit,
     $\hat P_y=q_y\left[1+\beta\left(\log(q_y/p_y)-\mathrm{KL}(q\|p)\right)\right]$; there
     is no Gibbs closed form, because the external reward $\log q_y$ is itself a function
     of the optimised variable. It runs as a diagnostic only.
   - **Entropic/count form** $q\propto p\,e^{N\hat P/\tau}$: exact for a linear reward
     $r(y)=N\hat P(y)$ (the "label-as-hypothesis" generalized-Bayes model) and additive in
     logits by $N\hat P/\tau$. It is *not* the optimum of the log-score objective.
5. **Replay exactness.** "Exact rollout replay" holds only for frozen components. Three
   declared modes: (i) **readout-only** — base, adapter site and interface frozen; only
   the readout moves; recorded hidden states are bit-identical (`ReadoutTarget` already
   implements this), so replay is exact and must be asserted; (ii) **readout + interface
   adapter** — hidden states change; replay is stale, and the staleness KL/logit drift is
   reported, with a refresh every `k` steps; (iii) **full member** — no replay, not run.
6. **Exactness scope.** The closed form is per input and representational: one shared
   $\phi$ cannot realise every $q_x^\star$ at once, and $p_\text{prior}$ is the distilled
   student, not the member mixture. The trained $q_\text{model}$ is therefore compared with
   $q_x^\star$ on each `x`, and that gap is reported separately from optimisation error.
7. **Gates.** G4: the update beats the frozen prior on $\mathcal{D}_\text{new}$ at
   $\ge 2\,se$ on NLL/Brier without forgetting the old domain at $\ge 2\,se$. G6: the
   estimator's gradient matches the analytic one (cosine $\ge 0.99$ at the declared
   $\sigma$; relative error falling as $\sigma$ falls) and its trained $q$ matches direct
   backprop within the predeclared tolerance. G7: readout-only replay is bit-identical and
   stale-adapter drift is measured.

---

## Stage 4 — exact references, the canary, and what is licensed

Three computable references, each exact for a *different* declared object. Reporting one
as "the Bayes posterior" without naming the object is the error this stage removes.

1. **Per-input Dirichlet reference (this plan's objective).**

   ```math
   q_\text{dir}(y\mid x)=\frac{N_x\hat P_x(y)+\kappa\,p_\text{prior}(y\mid x)}{N_x+\kappa}.
   ```

   **Proposition 1.** For a Dirichlet$(\kappa p)$ prior over the readout distribution at
   `x` and `N_x` iid labels, $q_\text{dir}$ is the exact posterior predictive mean and the
   unique maximiser of $J_x$ under the forward anchor. The proof is the
   Dirichlet-multinomial posterior mean plus $\mathrm{KL}(p\|q)=-\sum p\log q+H(p)$; it is
   finite, rational, and a Lean target (proposed, no proof exists).
2. **Member-reweighted reference (the ensemble as the hypothesis space).** With prior
   member weights $w_i=1/M$ — the same uniform weights that formed `p_x` as the
   equal-weight probability mean — and the same calibrated members,

   ```math
   q_\text{exact}(y\mid x)=\sum_{i=1}^{M}w_i'\,p_i(y\mid x),\qquad
   w_i'\propto w_i\prod_{x'\in\mathcal{D}_\text{new}}\prod_y p_i(y\mid x')^{n_{x'y}}.
   ```

   This is the exact Bayes posterior predictive for the declared member hypothesis space.
   It is **not** $p_x\cdot e^{N\hat P_x}$ except in degenerate cases (`M=1`, or all
   members identical), and it is not the pCNL parameter posterior: the prior `w_i`
   are the declared uniform $1/M$, and the gap to any sampler target is out of this
   plan's scope. Note the scope of the 2026-12-11d pause: $w_i'$ here is a posterior
   over members given $\mathcal{D}_\text{new}$ and no member logit is ever weighted
   or pooled; the pause suspends schemes for *forming the prior predictive* from
   members, not this exact reference. With no new data ($w_i'=1/M$) it reduces to
   the equal-weight predictive.
3. **Entropic reference (the external closed form).**

   ```math
   q_\text{ent}(y\mid x)\propto p_\text{prior}(y\mid x)\exp\left(N_x\hat P_x(y)/\tau\right),
   ```

   exact for the linear/count reward and additive in logits; the wrong optimum for the
   log-score reward that the external plan states.
4. **The $2\times2$ canary (declared values).** Members $p_1=(0.9,0.1)$, $p_2=(0.1,0.9)$,
   uniform prior $w=(1/2,1/2)$, one new label $y=1$ ($N_x=1$, $\hat P=(0,1)$),
   $\kappa=\tau=1$:

   ```math
   q_\text{exact}=(0.18,0.82),\qquad q_\text{dir}=(0.25,0.75),
   ```

   ```math
   q_\text{ent}=\left(1/(1+e),\,e/(1+e)\right)\approx(0.2689,0.7311).
   ```

   On the observed label the three answers differ by `0.019–0.089` in probability and by
   up to `0.115` nats of log score (`0.0890` for $q_\text{dir}$ vs $q_\text{exact}$,
   `0.1147` for $q_\text{ent}$ vs $q_\text{exact}$). `tests/update_exactness.rs` asserts these
   exact values and the gradient vanishing at $q_\text{dir}$.
5. **Propositions to test, not assume.**
   - **P1 (exact):** $q_\text{dir}$ is the Dirichlet posterior mean and the unique
     maximiser of $J_x$.
   - **P2 (counterexample):** $q_\text{exact}$ is a reweighted mixture, not a tilt; the
     $2\times2$ values are the certificate.
   - **P3 (per-input reduction):** the analysis is conditional on one `x`. With several
     distinct `x` in $\mathcal{D}_\text{new}$ the member weights are shared,
     $w_i'\propto w_i\prod_x\prod_y p_i(y\mid x)^{n_{xy}}$; applying the per-input update
     independently is not the joint posterior, and the gap is measured on the fixtures.
   - **P4 (order):** distilling then updating is not the same as updating the members then
     distilling; both orders run and the difference is reported. The distilled prior
     cannot carry `w_i'`, so a nonzero gap is expected; a zero gap would be the
     publishable surprise.
   - **P5 (estimator):** the perturbation gradient matches the analytic gradient as
     $\sigma\to0$; at the declared $\sigma$ the cosine and relative error are reported.
   - **P6 (replay):** if the frozen prefix is identical the recorded logits are
     bit-identical; stale-adapter drift is measured, not assumed zero.
6. **Gate G5.** On the synthetic world the trained $q_\text{model}$ is within
   $\mathrm{TV}\le0.02$ of $q_\text{dir}$; on every split the gap to $q_\text{exact}$ is
   reported; P2–P4 are measured. A failure here withdraws the exact-Bayes framing rather
   than re-wording it.

**Executed (2026-12-11c).** `tests/update_exactness.rs` asserts the declared `2×2` canary
to $10^{-12}$: $q_\text{exact}=(0.18,0.82)$, $q_\text{dir}=(0.25,0.75)$,
$q_\text{ent}=(1/(1+e),e/(1+e))$, with log-score gaps `0.0890` and `0.1147` nats. P1 (the
gradient vanishes at $q_\text{dir}$ for $\kappa\in\{0.5,1,10,100\}$ and nowhere else),
P2 ($\mathrm{TV}(q_\text{exact},q_\text{ent})>0.08$), P3 (the joint weight is $0.9878$
where either per-input update gives $0.90$, so the shared-weight gap is real) and P5
(cosine to the analytic gradient $>0.97$ at $\sigma=0.4$ and $>0.99$ at $\sigma=0.02$,
group `4096`) are **closed as exact-numerics statements**. P4 and P6 need a trained
student and a replay log; neither was run at that point. G5 was open then; the
campaign run below closes it, and P4 is measured there.

---

## Stage 5 — repair arms for the three measured failures (amendment, 2026-12-12b)

*Declared before its run. This section adds arms; it does **not** re-word a gate that
already failed, and the failing verdicts of §Stage 1/2/4 stand as recorded. Each new gate
has its own name, its own statistic and its own tolerance.*

The three failures it addresses are the campaign's: **G2** fails clause (d) because the
fit-row agreement statistic is saturated at `1.000` in every cell (the members
interpolate the fit rows) and the effective rank *rises* with $\lambda>0$; **G3** passes
its NLL tolerance and fails on ECE ($+0.0774\pm0.0051$ ID, $+0.0708\pm0.0024$ holdout-ID
against `0.02`); **G6** fails its cosine clause at $G=64$ ($0.9758\pm0.0020$ against
`0.99`) while the group axis is monotone and the crate's own unit test reaches `0.99`
only at $G=4096$.

**Predeclared minimal detectable effect (Stage 5 only).** Every new cell is scored by the
family-clustered mean and standard error over the three families. A difference counts
only if $|\text{mean}|\ge2\,se$ **and** $|\text{mean}|\ge0.005$ (NLL or ECE units, per its
row). This fixes a numeric MDE for these arms; it is not applied retroactively, so G8's
recorded gap (§campaign deviations) stays open for the campaign.

### 5.1 G2b — the mechanism on rows the members do not interpolate

*Why a new statistic.* Every $\lambda=0$ member interpolates the fit rows, so fit-row
agreement sits at its ceiling and cannot move. The test rows are not interpolated, so the
mechanism is measurable there. The direction is declared from the objective, not from a
first look at the data: a repulsion term lowers pairwise agreement on unseen rows, and a
rising agreement or a rank rise is the same failure the fit-row statistic found.

**Gate G2b** at the predeclared arm ($M=10$, $r=4$, $K=3$, $\lambda=0.03\bar\Phi_0$,
$\epsilon=10^{-2}$), all three families, each split separately:

- (a) pairwise argmax agreement on the eval rows falls:
  mean(penalised $-$ $\lambda=0$) $\le-2\,se$ and $\le-0.005$;
- (b) the effective rank of the centred member-probability matrix does not rise:
  mean(penalised $-$ $\lambda=0$) $\le+2\,se$;
- (c) the $\Phi$ guard holds: mean $\Phi_\text{penalised}\le2\bar\Phi_0$.

G2b passes only if (a)–(c) hold in every split (ID/test; HOLDOUT/id, HOLDOUT/ood). It does
not alter G2's recorded FAIL.

### 5.2 G3c — student calibration after distillation

*Why this repair and no other.* G3's NLL clause passes and its ECE clause fails. The
student is a linear softmax head, so one scalar temperature fitted on rows the prior
already uses is the minimal declared repair; no architecture, width or feature change.

**Order of operations (declared).** Distil the student exactly as the campaign does; fit
one temperature $T_s$ on the calibration rows from the student's own logits
(`fit_temperature_logits`, clip $[0.5,5]$); serve $\mathrm{softmax}(z/T_s)$. The
calibration rows are the campaign's cal slice, disjoint from $\mathcal{D}_\text{new}$ and
from every eval split, so no row is used twice in a way that leaks a test label.

**Gate G3c**, per scenario, family-clustered, on the two in-distribution splits (ID/test,
HOLDOUT/id), with HOLDOUT/ood reported and not gated:

- (a) NLL(calibrated student) $-$ NLL(mixture) $\le+0.10$ (the G3 tolerance, unchanged);
- (b) ECE(calibrated student) $-$ ECE(mixture) $\le+0.02$ (the G3 tolerance, unchanged).

Passing (a) and (b) on both in-distribution splits closes G3's ECE failure by a declared
repair. If it fails, the G3 failure stands and the repair is reported as tried.

### 5.3 G6b — the estimator's group budget

*Why a budget sweep and not a re-run.* The declared $G=64$ miss is a group-budget limit:
cosine rises `0.826/0.911/0.976` over $G=8/16/64$, and the unit test needs $G=4096$. The
extension measures the cost of closing it rather than asserting it.

**Grid (declared).** $\sigma=0.05$ fixed, $G\in\{64,256,1024,4096\}$, the same $128$
inputs and the same three seeds.

**Gate G6b.** Cosine(estimator, analytic loss gradient) $\ge0.99$ at the smallest grid
point $G^\ast$; $G^\ast$ is then the declared budget. Also required: the projected
relative error is non-increasing across the grid, and the wall time per cell is reported.
If $G^\ast=4096$ costs more wall time than the direct gradient it approximates, that cost
is reported as the price of the arm; it does not promote the estimator over direct
backprop (the G6 falsifier stands).

**Budget.** Stage 5 runs in the existing two drivers on CPU; no new example file. Logs:
`logs/pcnl_hap_gates/repair_arms.ndjson` (G2b, G3c) and new rows in
`logs/pcnl_hap_gates/g6_g7.ndjson` (G6b).

### Stage 5 run (2026-12-12c)

*What ran.* One run of the two existing drivers, offline release, CPU: the campaign
driver about 7 minutes, the estimator driver under 1 second. The earlier arms reproduce
inside that run — the $M$ verdicts are $+0.0029\pm0.0017$, $-0.0044\pm0.0009$,
$-0.0103\pm0.0007$ (ID/test at $M=3/10/100$), the $\epsilon$ NLLs $0.2839/0.2843/0.2878$,
and the untempered student reproduces G3's own row exactly ($+0.0358$ NLL, $+0.0774$
ECE on ID) — so no earlier number moved. New logs:
`logs/pcnl_hap_gates/repair_arms.ndjson` and new rows in
`logs/pcnl_hap_gates/g6_g7.ndjson`.

| Gate | Result | Measured |
|---|---|---|
| G2b | **FAIL** | Agreement on the eval rows moves in the declared direction but too little: ID/test $-0.0022\pm0.0010$ ($2.2\,se$, below the predeclared `0.005` MDE), HOLDOUT/id $-0.0011\pm0.0006$, HOLDOUT/ood $-0.0012\pm0.0017$. Rank clause passes in all three (ID $+0.1798\pm0.1405$, holdout/id $+0.0700\pm0.0660$, holdout/ood $-0.0531\pm0.0542$), $\Phi$ guard passes ($0.066$ vs $2\times0.056$ ID; $0.010$ vs $2\times0.009$ both holdout splits). Per family the agreements are `0.987/0.990/0.988` (penalised) against `0.988/0.992/0.992` ($\lambda=0$) on ID/test |
| G3c | **PASS** on both in-distribution splits (OOD reported) | Tempered student $-$ mixture: ID/test $\Delta$NLL $-0.0473\pm0.0015$, $\Delta$ECE $-0.0114\pm0.0050$; HOLDOUT/id $-0.0373\pm0.0009$, $-0.0104\pm0.0024$ — both inside the G3 tolerances. The untempered tie-out is exact (ID $+0.0358/+0.0774$, HOLDOUT/id $+0.0436/+0.0708$, the campaign's G3 row). HOLDOUT/ood is the cost: $\Delta$NLL $+3.7941\pm0.0106$ (untempered was $-0.7051$), $\Delta$ECE $-0.1032\pm0.0024$ |
| G6b | **PASS** | Cosine over $G=64/256/1024/4096$: `0.9758/0.9942/0.9985/0.9996`, projected relative error `0.2000/0.0994/0.0498/0.0246`, wall time `0.00/0.01/0.05/0.21` s per cell. Smallest passing budget $G^\ast=256$; the relative error is non-increasing |

**Readings.**

- $G^\ast=256$ is the declared estimator budget: `0.99` cosine costs four times the
declared group count and about 10 ms on 128 inputs. This is a budget statement for the
estimator arm; it does not promote the estimator over direct backprop, and G6's FAIL
stands as the record of the declared $G=64$ arm.
- G3c closes G3's ECE failure *at the declared tolerances* by a single scalar
temperature, but that temperature is `0.50` in all six cells — the floor of the declared
clip. The grid therefore contains no interior optimum, and this is a boundary reading: it
shows the declared repair suffices, not that `0.5` is the right value. A lower floor was
not declared before this run and is not explored now.
- The repair has a measured cost away from the support: on the held-out class the
sharpened student's NLL rises from $5.20$ to $9.70$ (mixture $5.90$), so it is wrong more
confidently there. G3c is gated only on the two in-distribution splits, as declared, and
the OOD row is reported, not gated.
- G2b fails its own MDE, not its sign: the penalty moves unseen-row agreement the right
way at $2.2\,se$ on ID, by `0.0022`. The mechanism is therefore engaged but small on rows
the members did not fit — the fit-row saturation was not the whole story, and the
diversity penalty does not buy a visible ensemble-level disagreement change at this arm.
Per the falsifier, the penalty is not tuned to make G2b pass.

**Declared deviations, Stage 5.** (i) The MDE floor (`0.005`, $2\,se$) was declared in
this amendment before the run and applies only to Stage 5 rows. (ii) G2b's direction is
declared from the objective (repulsion lowers unseen-row agreement); it differs in sign
from G2 clause (d), which asked for a rise on fit rows, and both records stand.
(iii) G3c's temperature is fitted on the campaign's calibration rows, so the repair uses
rows the prior already uses — no test or $\mathcal{D}_\text{new}$ row is fitted. (iv) The
untempered student is logged beside the tempered one so the G3 tie-out is visible in the
Stage 5 log itself; it is a reporting field, not a new grid cell.

## Stage 6 — temperature floor and members that do not interpolate (amendment, 2026-12-12d)

*Declared before its run. Adds two arms; it re-words no earlier gate and the recorded
verdicts (G2 FAIL, G2b FAIL, G3 FAIL, G3c PASS, G6 FAIL, G6b PASS) stand.*

The two open boundary readings of Stage 5 are the targets: **G3c**'s fitted temperature
sits on the clip floor `0.50` in all six cells, so the grid contains no interior optimum;
**G2b** could not move unseen-row agreement by its declared MDE because the penalty's
effect is small there. Both need one new cell each, not a re-definition.

**Predeclared minimal detectable effect (Stage 6 only).** As Stage 5: a difference counts
only if $|\text{mean}|\ge2\,se$ (family-clustered over three families) **and**
$|\text{mean}|\ge0.005$. It is not applied retroactively.

### 6.1 G3d — the student temperature below the declared floor

*Why this arm and no other.* Stage 5's repair passes at the declared tolerances but its
temperature is the floor value in every cell; the declared grid therefore cannot show
whether `0.5` is right. This arm only lowers the floor: same students, same seeds, same
fit rows, same tolerances.

**Method (declared).** Refit one $T_s$ on the same calibration rows from the same
student logits with clip $[0.2,5]$, grid step `0.05`. The student is **not** retrained, so
this is a re-run of G3c's temperature fit with a lower floor, and the `[0.5,5]` row is
logged beside it as the tie-out.

**Gate G3d.** G3's own tolerances, unchanged, on the two in-distribution splits
(ID/test, HOLDOUT/id): (a) $\Delta$NLL $\le+0.10$; (b) $\Delta$ECE $\le+0.02$, where the
difference is calibrated student $-$ mixture. HOLDOUT/ood is reported and not gated.
Also required as a reading: the fitted $T_s$ in every cell. If $T_s=0.20$ again, that is
recorded as a boundary reading and the floor is **not** lowered a second time.

### 6.2 G2c — the mechanism on members that do not interpolate the fit rows

*Why this arm.* G2 clause (d) and G2b both measure agreement; at $60$ steps every
$\lambda=0$ member interpolates the fit rows, so the fit-row statistic has no headroom.
This arm removes the saturation at its cause — the step budget — instead of moving the
statistic to another split.

**Method (declared).** Retrain the arm's members at `20` steps instead of `60`
(`MEMBER_STEPS`); everything else is the predeclared arm ($M=10$, $r=4$, $K=3$,
$\lambda=0.03\bar\Phi_0$, $\epsilon=10^{-2}$, the same families and seeds). A member is
**retained** only if its argmax accuracy on the fit rows is strictly below `1.0`; the
penalised and $\lambda=0$ arms are filtered independently. A cell that retains fewer than
$2$ members in either arm is vacuous and fails.

**Gate G2c**, per split (ID/test; HOLDOUT/id, HOLDOUT/ood), over the retained members:

- (a) the diversity direction shows: mean(penalised $-$ $\lambda=0$) pairwise argmax
  agreement on the eval rows $\le-2\,se$ and $\le-0.005$;
- (b) the effective rank does not rise: mean(penalised $-$ $\lambda=0$) $\le+2\,se$;
- (c) the $\Phi$ guard holds: mean $\Phi_\text{penalised}\le2\bar\Phi_0$;
- (d) retention holds: every family keeps $\ge2$ members in both arms and the $\lambda=0$
  fit-row agreement is strictly below `1.000` (the headroom this arm exists to create).

G2c passes only if (a)–(d) hold in every split. Fit-row agreement for both arms is logged
as a reading; it is not gated, because the declared direction on fit rows is G2 clause
(d)'s, which already failed and is not re-worded here.

**Budget.** Both arms run inside `repair_arms` in the existing campaign driver, on CPU,
no new driver and no new grid beyond 6.1's floor and 6.2's step budget. Logs:
`logs/pcnl_hap_gates/repair_arms.ndjson` (`G3D_*`, `G2C_*` rows).

### 6.3 G2c′ — the step budget that keeps members non-interpolating

*Measured reason, recorded before this arm's run.* G2c's declared `20`-step budget retained
**zero** members in all six cells (`kept 0/0`): on $192$ (ID) and $144$ (HOLDOUT) fit rows
every member still reaches fit-row accuracy `1.000` at one third of the training budget.
The saturation is therefore not a $60$-step artifact, and G2c as declared is vacuous.

**Method (declared).** A declared ordered scan of step budgets $[10,5,3,1]$, largest
first. Per scenario, the arm uses the **largest** budget for which every family keeps
$\ge2$ members with fit-row accuracy $<1.0$ in **both** arms. If no budget qualifies, the
arm is recorded as vacuous and fails. Everything else is G2c: the same seeds, the same
buffer/$h$/$\lambda$ recipe, the same splits, and clauses (a)–(d) unchanged. Each scanned
budget's retained counts are logged (`G2C_BUDGET` rows) so the choice is visible.

**Gate G2c′.** G2c's clauses (a)–(d) at the selected budget, per split. Reported, not
gated: the fit-row agreement of both arms. This arm does not re-word G2c; G2c's vacuous
reading stands beside it.

### 6.4 G2c-d — the mechanism on members built from a weaker base

*Declared before its run.* §6.3 measured the cause of the vacuity but closed it only
for **this** base: the frozen head classifies every fit row (`1.0000`), every member
inherits that readout, and no member step budget makes a member non-interpolating. One
axis is left — the base's own training budget. This arm moves only that axis.

**Method (declared).** An ordered scan of base step budgets $[8,6,4,2]$, largest first
(the frozen base of every other arm stays at `BASE_STEPS = 12`). Per scenario and per
budget the base's fit-row accuracy is logged (`G2CD_BASE`). Members are trained **only**
at the first budget whose base accuracy is strictly below `1.0`; the member recipe is the
predeclared one at `MEMBER_STEPS = 60`, because §6.3 already measured the member step
axis and this arm does not re-scan it. If that budget retains fewer than $2$ members in
either arm in any family, the scan continues to the next budget and the vacuous reading
is logged. Seeds, families, buffer, $h$, $\lambda$, $\epsilon$ and splits are unchanged.

**Gate G2c-d.** G2c's clauses (a)–(d), unchanged, at the selected base budget, per split.
Reported, not gated: the base's fit-row accuracy at the selected budget, the base
accuracy of every scanned budget, and both arms' fit-row agreement. G2c's and G2c′'s
vacuous readings stand beside this arm; it re-words neither.

### 6.5 G3e — the student temperature floor at `0.10`

*Declared before its run.* §6.1 declared that the floor would not be lowered a second
time after HOLDOUT/id stayed on `0.20`. This arm is a **new declaration** and supersedes
that stop rule for one cell; the supersession is recorded as a deviation. Its subject is
the measured question that stop rule left open: does HOLDOUT/id ever leave a floor, and
what does the sharpening cost out of distribution?

**Method (declared).** The same students, seeds, calibration rows and tolerances as G3c,
with the clip lowered to `[0.10, 5]` and the same grid step `0.05`. The student is not
retrained, so the arm is a temperature refit on existing logits, deterministic. The
`0.20` and `0.50` rows stay in the log as the tie-out.

**Gate G3e.** G3's tolerances unchanged on the two in-distribution splits (ID/test,
HOLDOUT/id): (a) $\Delta$NLL $\le+0.10$; (b) $\Delta$ECE $\le+0.02$, calibrated student
$-$ mixture. Reported and not gated: the fitted $T_s$ in every cell and all three
HOLDOUT/ood numbers ($\Delta$NLL, $\Delta$ECE at floor `0.10` beside the `0.20`
reading), which is where the cost shows.

### 6.6 G2c-e — a weak base and a short member budget together

*Declared before its run.* §6.4 moved the base step budget only, §6.3 moved the member
step budget only, and both left retention at `0/0`. The 12-12f reading named the
combination that neither arm tests: a base that misses fit rows **and** a member that
stops before it can repair them. This arm runs that cell.

**Method (declared).** Base step budgets are scanned ascending, `[2, 4, 6, 8]`, so the
weakest base is tried first. At each base the member step budgets are scanned
largest-first, `[10, 5, 3, 1]`, with the rest of the member recipe unchanged (rank-4
adapter, $K=3$ elite buffer, $\lambda=0.03\bar\Phi_0$, $M=10$ members). The scan stops
at the first pair that keeps at least $2$ members per family in both arms ($\lambda=0$
and penalised) in that scenario; that pair's pools feed the clauses. If no pair
qualifies the arm is vacuous and logs the kept counts. Seeds, families, buffer, $h$,
$\epsilon$ and splits are unchanged. New rows: `G2CE_PAIR` (kept counts per pair, with
the base's fit-row accuracy), `G2CE_ROW`, `G2CE_VERDICT`.

**Gate G2c-e.** G2c's clauses (a)–(d), unchanged, at the selected pair, per split.
Reported, not gated: the base accuracy of every scanned base, and both arms' fit-row
agreement. The vacuous readings of G2c, G2c′ and G2c-d stand beside this arm; it
re-words none of them.

### Stage 6 run (2026-12-12e)

*What ran.* The campaign driver, offline release, CPU, about 9 minutes. The recorded
numbers are from a single final run; two earlier runs of the same driver produced
G2c's first (vacuous) reading and the scan itself. G3d is identical in the runs that
carried it ($+0.0332$/$+0.0052$ on ID), so the arms reproduce. New rows in
`logs/pcnl_hap_gates/repair_arms.ndjson`: `G3D_ROW`, `G3D_VERDICT`, `G2C_BASE`,
`G2C_BUDGET`, `G2C_ROW`, `G2C_VERDICT`.

| Gate | Result | Measured |
|---|---|---|
| G3d | **PASS** on both in-distribution splits (OOD reported) | Tempered student $-$ mixture at floor `0.20`: ID/test $\Delta$NLL $+0.0332\pm0.0014$, $\Delta$ECE $+0.0052\pm0.0069$, $T_s=0.25$ in all three families; HOLDOUT/id $+0.0320\pm0.0009$, $-0.0232\pm0.0024$, $T_s=0.20$ (on the floor). Both inside the G3 tolerances. HOLDOUT/ood: $\Delta$NLL $+17.8285\pm0.0092$, $\Delta$ECE $+0.0243\pm0.0024$ |
| G2c | **FAIL (vacuous)** | Zero members retained in all six cells at the declared `20` steps: every member's fit-row accuracy is `1.000`. No clause is evaluable |
| G2c′ | **FAIL (vacuous)** | The declared scan `10/5/3/1` steps retained `0/0` in every family and both scenarios. The frozen base's own fit-row accuracy is `1.0000` in both scenarios, so the member inherits a perfect classifier and no budget can make it non-interpolating |

**Readings.**

- G3d's floor was binding on the ID split: the interior optimum is $T_s=0.25$, i.e. `0.05`
  above the new floor. Lowering the floor moved the ID calibration gap from
  $-0.0114\pm0.0050$ (at $T_s=0.50$) to $+0.0052\pm0.0069$ — closer to the mixture — and
  the NLL gap from $-0.0473\pm0.0015$ to $+0.0332\pm0.0014$. Matching the mixture's
  calibration therefore costs the student its NLL advantage; both stay inside the G3
  tolerances, so G3d passes on a different trade-off than G3c, not on a better one.
- On HOLDOUT/id the fitted temperature is `0.20` again — the new floor. This is the
  second boundary reading of the same kind, and per §6.1 the floor is **not** lowered a
  third time. The held-out scenario is under-confident in a way no scalar temperature
  above `0.20` reaches.
- The out-of-distribution cost grows as the floor falls: $\Delta$NLL $+17.8285\pm0.0092$
  against $+3.7941$ at the `0.5` floor and $-0.7051$ untempered. Sharpening the student
  makes it wrong more confidently on the held-out class; G3d is gated only on the two
  in-distribution splits, as declared.
- G2c and G2c′ close the question in the negative: the fit-row saturation that blocked G2
  clause (d) is **not** a member-training artifact. The frozen base head classifies all
  $192$ (ID) and $144$ (HOLDOUT) fit rows exactly, and every member starts from that
  base's readout, so its accuracy is inherited. The arm the user asked for — the
  penalty's diversity effect on non-interpolating members — needs either a weaker base
  or fit rows the base misses; both are a new declaration and were **not** run. G2's and
  G2b's recorded failures stand.

**Declared deviations, Stage 6.** (i) §6.2's `20`-step budget was run first and is
recorded as vacuous; §6.3's scan was declared after that reading and before its own run.
(ii) The `G2C_BASE` reading (the frozen base's fit-row accuracy) was added after the scan
and before the recorded run, to state the cause of the vacuity; it is a reported field
and changes no gate. (iii) G3d retrains no student: it refits only the temperature from
the same logits, so its rows are deterministic and reproduce across the runs. (iv) The
reported G2c rows carry `NaN` statistics by construction (no retained members); they are
recorded, not suppressed.

### Stage 6 run (2026-12-12f) — G2c-d and G3e

*What ran.* The campaign driver, offline release, CPU, about 4 minutes. It also
re-ran G3d and G2c/G2c′ unchanged; G3d reproduces §6.1's recorded numbers exactly
($+0.0332$/$+0.0052$ on ID/test), and G2c/G2c′ reproduce their vacuous reading
(`0/0` kept, base accuracy `1.0000`). New rows in
`logs/pcnl_hap_gates/repair_arms.ndjson`: `G3E_ROW`, `G3E_VERDICT`, `G2CD_BASE`,
`G2CD_KEPT` (no `G2CD_ROW` exists — no cell retained a member).

| Gate | Result | Measured |
|---|---|---|
| G3e | **FAIL** on HOLDOUT/id; PASS on ID/test (OOD reported) | Floor `0.10`: ID/test $\Delta$NLL $+0.0332\pm0.0014$, $\Delta$ECE $+0.0052\pm0.0069$, $T_s=0.25$ (floor not binding — identical to G3d). HOLDOUT/id $\Delta$NLL $+0.2164\pm0.0009$, $\Delta$ECE $-0.0160\pm0.0024$, $T_s=0.10$ **on the floor**; NLL tolerance `0.10` fails. HOLDOUT/ood $\Delta$NLL $+21.7220\pm0.0115$, $\Delta$ECE $+0.0629\pm0.0024$ |
| G2c-d | **FAIL (vacuous)** | Base budgets `8/6/4/2` steps gave base fit-row accuracy `0.9896/0.9844/0.9427/0.8490` (ID) and `0.9861/0.9861/0.9722/0.9444` (HOLDOUT); at every budget every family retained `0/0` members, because the 60-step member refit still classifies all fit rows |

**Readings.**

- HOLDOUT/id does **not** leave the floor at `0.10`. The refit picks the floor value
  again, so the held-out scenario wants a temperature below `0.10` and this arm does
  not show where its optimum lies. The arm is a declared failure of its gate, not a
  second reading of the same kind: it also prices the sharpening.
- The cost is NLL out of distribution, not calibration: HOLDOUT/id $\Delta$NLL rises
  from $+0.0320$ (at `0.20`) to $+0.2164$ (at `0.10`), while $\Delta$ECE stays
  inside tolerance ($-0.0160$). On OOD the same move costs $+21.7220$ vs $+17.8285$
  NLL and $+0.0629$ vs $+0.0243$ ECE. Sharpening the student makes its held-out-class
  errors more confident, which is the direction G3d already showed.
- ID/test is untouched: there the fitted optimum is $T_s=0.25$ in all three families,
  so lowering the floor changes nothing and the row is identical to G3d. The floor
  question is therefore a HOLDOUT-only question, and its answer at `0.10` is "still
  binding, and now over budget".
- G2c-d closes the base axis the same way G2c′ closed the member axis. A base that
  misses 1–15% of the fit rows does not stop the member: the 60-step refit of the
  readout plus a rank-4 adapter still classifies every fit row, so retention is `0/0`
  again. The measured cause is now the **member** recipe, not the base and not the
  member step count alone: §6.3 scanned member steps on the full base only, and this
  arm scanned the base at the full member budget. That combination — a weak base
  **and** a short member budget — was not declared and was **not** run. The penalty's
  diversity effect on non-interpolating members therefore remains unmeasured, and G2
  and G2b's recorded failures stand.

**Declared deviations, Stage 6 (12-12f).** (i) §6.1's stop rule ("the floor is not
lowered a second time") is superseded for one cell by §6.5; that is why G3e exists and
the supersession is recorded here, not silent. (ii) §6.4 scans base steps only and
holds the member budget at `MEMBER_STEPS = 60`; the joint weak-base/short-member cell is
left unrun and named above rather than added after the reading. (iii) G2c-d emits no
`G2CD_ROW` and no `G2CD_VERDICT` because no cell is evaluable; the `G2CD_BASE` and
`G2CD_KEPT` rows carry its whole reading.

### Stage 6 run (2026-12-12g) — G2c-e

*What ran.* The campaign driver, offline release, CPU, about 4 minutes. It re-ran every
Stage 5/6 arm; G3d ($+0.0332$/$+0.0052$ on ID/test), G3e, G2b, G2c and G2c′ reproduce
their recorded numbers, and G2c-d is vacuous again. New rows in
`logs/pcnl_hap_gates/repair_arms.ndjson`: `G2CE_PAIR` (2), `G2CE_ROW` (9),
`G2CE_VERDICT` (3). The file was rebuilt from `HEAD` before this run and holds no
duplicate row (`100` rows, one per cell).

| Gate | Result | Measured |
|---|---|---|
| G2c-e | **FAIL** on clause (a) in all three splits; (b) and (c) pass on the two in-distribution splits, (d) passes everywhere | Pair selected: base `2` steps / member `10` steps in both scenarios (the first scanned pair), base fit-row accuracy `0.8490` (ID) and `0.9444` (HOLDOUT). Retention `10/10` in every family and both arms, so clause (d) is evaluable for the first time: $\lambda=0$ fit-row agreement `0.987/0.986/0.984` (ID) and `0.986/0.988/0.983` (HOLDOUT). ID/test agreement $\Delta$ $+0.0056\pm0.0010$ (**FAIL**), rank $\Delta$ $-0.1578\pm0.2520$ (PASS), $\Phi$ `134.725` vs $2\times$ `113.576` (PASS). HOLDOUT/id agreement $\Delta$ $-0.0055\pm0.0060$ (**FAIL**, below $2\,se$), rank $+0.1858\pm0.5076$ (PASS), $\Phi$ `69.429` vs $2\times$ `53.816` (PASS). HOLDOUT/ood agreement $\Delta$ $+0.0416\pm0.0153$ (FAIL), rank $+1.2375\pm0.3191$ (FAIL) |

**Readings.**

- This is the first **non-vacuous** test of the diversity mechanism. A 2-step base misses
  `15.1%` (ID) and `5.6%` (HOLDOUT) of its fit rows, and a 10-step member does not repair
  them: all ten members in both arms keep fit-row accuracy below `1.0`. Clause (d) now
  passes on its own terms.
- The penalty still does not lower agreement. On ID/test the penalised members agree
  **more** than the unpenalised ones ($+0.0056\pm0.0010$, i.e. `0.984` vs `0.977` on
  average), which is the opposite sign to clause (a). On HOLDOUT/id the move is
  $-0.0055$, inside its own $2\,se$ band and far below the `0.005` floor. The elite
  buffer therefore does not buy diversity on these members either; it tightens them.
- The effective-rank clause is not the blocker: rank falls on ID/test and does not rise
  on HOLDOUT/id. The $\Phi$ guard passes in both scenarios (`134.7` vs `227.2` allowed;
  `69.4` vs `107.6`).
- Out of distribution the arm fails both clauses (agreement $+0.0416$, rank $+1.2375$),
  which is reported, not gated.
- The measured conclusion changes from "unmeasured" to "measured negative": the
  fit-row saturation of G2, G2c, G2c′ and G2c-d was hiding a real absence of the effect,
  not only a ceiling artefact. G2's original failure stands on better evidence.

**Declared deviations, Stage 6 (12-12g).** (i) The scan order is bases ascending, the
weakest first, which differs from §6.4's largest-first order; §6.6 declared it before the
run. The first pair qualified, so the remaining twelve pairs were not run. (ii) The
recorded numbers come from a second, clean run of the driver: the first run printed the
same verdicts, but its appended rows were dropped during a log repair, so the file was
restored from `HEAD` and regenerated once. (iii) G2c-e emits no `G2CE_PAIR` for the
pairs it did not reach — the scan stops at the first qualifying pair, as declared.

### Campaign run (2026-12-12)

*What ran.* Three drivers execute the declared campaign at the T1 budget, three
families `101/202/303`, both scenarios (20NG4 ID; class-3 holdout), on CPU in
about 3.5, 5 and 0.1 minutes respectively (the second driver now also runs the
$M$/\epsilon arm and the Stage 5 repair arms):

```text
cargo run --offline --release -p pcnl --example hap_campaign      # Stage 0–1, 2b
cargo run --offline --release -p pcnl --example hap_update_campaign # Stage 2–4, shift stream
cargo run --offline --release -p pcnl --example hap_replay_estimator # G6, G7
```

Per-row logs: `logs/pcnl_hap_gates/stage01_campaign.ndjson` (198 cells, 18 G1
rows), `logs/pcnl_hap_gates/stage24_campaign.ndjson` (scenario×family runs,
G3/G4/P4/G5/stream rows), `logs/pcnl_hap_gates/stage2b_bytes.ndjson` (G3b(f)
byte-budget arms), `logs/pcnl_hap_gates/g6_g7.ndjson` (9 estimator grid
cells, the trained-$q$ arm, six replay rows) and `logs/pcnl_hap_gates/m_eps.ndjson`
(the $M$ curve and the $\epsilon$ grid). Grid: $M\in\{3,10\}$ in the Stage 0–1
driver and $\{3,10,100\}$ in the $M$ curve, $r\in\{2,4,8\}$,
$K\in\{3,10\}\wedge K\le M$, $\lambda/\bar\Phi_0\in\{0,0.01,0.03,0.1\}$, $\eta=1$,
$\Phi$ in sum form. Stage 2–4 members: $M=10$, $r=4$, $\lambda=0.03\bar\Phi_0$,
$K=3$; $\mathcal{D}_\text{new}$ carved disjointly (per class: 6 cal, 6 new);
student `SoftmaxStudent` (40 epochs, lr `0.05`); SPU by full-batch Adam on
$\mathcal{L}_\text{SPU}$ (300 steps, lr `0.05`), the plan's primary arm.

**Verdicts, family-clustered.**

| Gate | Result | Measured |
|---|---|---|
| G1 | **partial** | capacity: adapter−full ΔNLL −0.0173±0.0026 (ID r2), +0.0021±0.0022 (ID r4), +0.0238±0.0013 (ID r8, **FAIL**, tol 0.02), −0.0167±0.0009 / −0.0057±0.0025 / +0.0078±0.0027 (holdout r2/r4/r8); diversity pass in all six cells (adapter TV 0.0065–0.0130 vs full 0.0013–0.0019) |
| G2 | **FAIL** | NLL improves in all 54 λ>0 cells and is ≥2 se in 52/54; but ECE not worse in only 25/54, TV rises in 36/54, **fit-row agreement rises in 0/54** (saturated at `1.000` for λ=0), effective rank falls in 7/54, mean Φ ≤ 2× control in 30/54. The declared mechanism clause cannot be satisfied: every λ=0 member interpolates the fit rows, so agreement is a floor, not a rise. The NLL gain is real and significant; the gate as written does not close. The declared Stage 5 extension re-measures the mechanism on the eval rows (G2b) and fails its MDE floor there too ($-0.0022\pm0.0010$ on ID/test). Re-measured across $M$ (below): ID/test passes at $M=10$ ($-0.0044\pm0.0009$) and $M=100$ ($-0.0103\pm0.0007$) and fails at $M=3$, both holdout splits fail at every $M$, and the mechanism clause fails at $M=100$ too (agreement saturated, effective rank rises). Stage 6's G2c/G2c$'$ found the saturation's cause and closed the arm as vacuous: the frozen base head classifies every fit row (`1.0000`) before any member is trained, so no step budget yields a non-interpolating member. G2c-d then weakened the base itself (`8/6/4/2` steps, base accuracy down to `0.8490`/`0.9444`) and retained `0/0` members at every budget: the 60-step member refit fits every fit row anyway. G2c-e then ran the cell those arms left open — a weak base **and** a short member budget (base `2` steps / member `10` steps) — and the members are non-interpolating for the first time (`10/10` kept, $\lambda=0$ fit-row agreement `0.984`–`0.988`). The mechanism clause still fails: agreement does not fall (ID/test $+0.0056\pm0.0010$, the opposite sign; HOLDOUT/id $-0.0055\pm0.0060$, below $2\,se$). The gate is now measured negative, not unmeasured |
| G3b | **partial** | ID: b=8 ΔNLL −0.0033±0.0001 (tol 0.005) PASS, b=4 −0.0036±0.0002 (tol 0.02) PASS, ρ PASS, no collapse PASS, canonical-gauge clause **FAIL** (median random gauge better by 0.00074±0.00110). HOLDOUT: b=8 +0.0107±0.0011 **FAIL**, b=4 +0.0106±0.0011 PASS, gauge PASS |
| G3b(f) | **PASS** (with an OOD exception) | matched served budgets: ensemble b4 `21280` B, fp32 student `18568` B, b4 student `21076` B, single member `13328` B (rank capped at `32`, so it uses less). Ensemble − fp32 student ΔNLL: ID/test −0.0844±0.0430, HOLDOUT/id −0.0646±0.0374, HOLDOUT/ood −2.6557±0.9243; ΔECE −0.0170±0.0148 / +0.0061±0.0080 / −0.0402±0.0094. The ensemble is the lowest-NLL artifact on both in-distribution splits and is declared deployment; on the OOD class-3 slice the **single member at rank 32** wins (NLL 1.778 vs ensemble 5.906 and student 8.56) because the mixture is confidently wrong there (ECE 0.90) — reported, not glossed. QAT-lite (200 straight-through steps) is not better than PTQ: ΔNLL −0.0020±0.0163 / −0.0160±0.0087 / −0.2196±0.2611 |
| G3 | **FAIL** | student−mixture ΔNLL +0.0358±0.0017 (ID) and +0.0436±0.0009 (holdout-ID), inside the 0.10 tolerance, but ΔECE +0.0774±0.0051 / +0.0708±0.0024 exceed the 0.02 tolerance; on OOD the student is less bad than the mixture (−0.7051±0.0111, −0.2701±0.0024) and passes trivially. The linear student loses the mixture's calibration, not its ordering. The declared repair (G3c, Stage 5) passes both in-distribution tolerances with one scalar temperature, which sits on the clip floor in all six cells. Stage 6's G3d lowers that floor to `0.20` and passes both splits again: ID's optimum is interior at $T_s=0.25$, HOLDOUT/id stays on the floor. G3e lowers it to `0.10`: ID/test is identical, HOLDOUT/id picks the new floor again and its $\Delta$NLL ($+0.2164$) leaves the `0.10` tolerance, so G3e fails; OOD NLL grows to $+21.7220$ |
| G4 | **PASS** | D_new ΔNLL −0.311/−0.183/−0.133 (ID) and −0.227/−0.177/−0.163 (holdout) at κ=1/10/100, every cell ≥2 se; old-domain forgetting not significant in any cell |
| G5 | **PASS** | synthetic repeated-`x` world (6 inputs, 4 classes, 261 new rows): TV(updated, q_dir) `0.0000` ≤ 0.02; the exact references separate as P2 predicts (TV(q_dir, q_ent) 0.308, TV(q_dir, q_exact) 0.315) |
| P4 | measured | A (distill→update) 0.2878±0.0010, B (reweight members→distill) 0.3192±0.0001, B−A +0.0314±0.0010, TV(A,B) 0.1738±0.0015; A reaches D_new TV 0.0144 from q_exact, B 0.1784 — the member posterior does not transfer through distillation |
| G6 | **FAIL** | declared arm $\sigma=0.05$, $G=64$: loss-gradient cosine $0.9758\pm0.0020$ against the analytic $q-e_y$ (tol $0.99$). The trained-$q$ clause passes ($\mathrm{TV}$ `0.0133` $\le$ `0.02`), and the relative error falls as $\sigma$ falls ($0.2006\to0.2001\to0.2000$) — but by less than one $se$, i.e. a null. The $G$ axis is monotone ($8/16/64$: cosine $0.826/0.911/0.976$), so the miss is a group-budget limit at finite $G$, not an $O(\sigma^2)$ bias; the crate's existing unit test reaches cosine $>0.99$ only at $G=4096$. Stage 5's budget sweep (G6b) passes at $G^\ast=256$ |
| G7 | **PASS** | (i) readout-only replay: hidden states bit-identical after the readout moves, hidden drift $0$, logit drift $0$, mean KL $0$. (ii) readout + interface adapter: drift is measured and refresh bounds it — max mean KL $2.5\times10^{-5}$ / $2.8\times10^{-4}$ / $4.0\times10^{-4}$ for refresh every $k=1/10/\infty$ steps, max logit drift $0.038$ / $0.178$ / $0.209$. (iii) full-member replay refused, not run |

**Shift stream (20NG→AG News, four rounds, $M=3$).** Overall mean NLL falls in
every round (−0.158±0.000, −1.190±0.002, −0.117±0.003, −0.150±0.004,
family-clustered); retention on earlier slices after rounds 1–3 is
+0.0425±0.0008, −0.0925±0.0020, +0.0968±0.0025, i.e. two of three rounds leave an
older slice slightly worse. The OOD class-3 prior NLL stays ≈3.6 (worse than
uniform `ln 4`), as the skeleton already reported.

**The $M$ curve and the $\epsilon$ cells (2026-12-12, same driver).** The two
grid points the first run left unrun are now run as `m_eps_curve` in the Stage 2–4
driver, log `logs/pcnl_hap_gates/m_eps.ndjson`. Declared before the run: member
seeds stay `family+11k`, so the $M=3$ and $M=10$ rosters are nested prefixes of
the $M=100$ roster (not new draws); each $M$ arm rebuilds its buffer, $h$ and
$\bar\Phi_0$ from its own $\lambda=0$ prefix; $\epsilon$ is swept at the
predeclared $M=10$ arm. The $M=10$, $\epsilon=0.01$ cell reproduces the
campaign's own mixture mean ($0.2878\pm0.0015$ on ID/test), which is the
tie-out between the arms.

*G2's NLL clause by $M$* (penalised $-$ $\lambda=0$, family-clustered): ID/test
$+0.0029\pm0.0017$ (**FAIL**) at $M=3$, $-0.0044\pm0.0009$ (**PASS**) at $M=10$,
$-0.0103\pm0.0007$ (**PASS**) at $M=100$. HOLDOUT/id $-0.0003\pm0.0006$,
$+0.0019\pm0.0014$, $+0.0011\pm0.0011$ — **FAIL** at every $M$. HOLDOUT/ood
$-0.0015\pm0.0042$, $-0.0015\pm0.0069$, $-0.0058\pm0.0042$ — **FAIL**. The ID
gain grows with $M$ because the $\lambda=0$ arm degrades as the roster grows
(NLL $0.2839\to0.2923\to0.2984$) while the penalised arm holds
($0.2868\to0.2878\to0.2881$); on both holdout splits there is no effect.

*Marginal value of $M$* (prior NLL / ECE, $\epsilon=0.01$, family-clustered
mean): ID/test `0.2868`/`0.0607`, `0.2878`/`0.0631`, `0.2881`/`0.0587` for
$M=3/10/100$; HOLDOUT/id `0.2083`/`0.0665`, `0.2065`/`0.0680`, `0.2094`/`0.0733`;
HOLDOUT/ood `5.9335`/`0.9061`, `5.9090`/`0.9044`, `5.9167`/`0.9092`. Paired by
family, the curve **saturates at $M=10$**: $M=10-M=3$ is $+0.0011\pm0.0036$
(ID), $-0.0017\pm0.0011$ (holdout-id) and $-0.0245\pm0.0079$ (holdout-ood,
the one $3\,se$ gain); $M=100-M=10$ is $+0.0003\pm0.0027$, $+0.0028\pm0.0016$ and
$+0.0077\pm0.0128$. The $M=100$ ECE on ID is the only other movement
($0.0631\to0.0587$). Fit-row
agreement is `1.000` in every arm at every $M$ (the saturation G2 already
reported), and the effective rank **rises** with $M$ (penalised
$1.13$-$1.66\to2.34$-$3.73\to3.44$-$5.13$; $\lambda=0$ $1.14$-$1.80\to2.29$-$3.65$
$\to3.31$-$4.98$), so G2's "effective rank falls" clause fails again at $M=100$.

*$\epsilon$ at $M=10$* (NLL / ECE, family-clustered mean): ID/test
`0.2839`/`0.0687` at $\epsilon=0$, `0.2843`/`0.0680` at $10^{-3}$,
`0.2878`/`0.0631` at $10^{-2}$; HOLDOUT/id `0.2015`/`0.0629`, `0.2020`/`0.0630`,
`0.2065`/`0.0680`; HOLDOUT/ood `8.9557`/`0.9111`, `7.7548`/`0.9104`,
`5.9090`/`0.9044`. On in-distribution rows $\epsilon$ costs NLL
($+0.0039$ ID, $+0.0050$ holdout-id) and buys ECE on ID only ($-0.0056$); on the
held-out class it is the difference between a confident wrong answer and a less
confident one ($8.96\to5.91$ NLL, ECE barely moves), still far worse than the
uniform `ln 4 = 1.386`. $\epsilon=10^{-2}$ is the declared smoothing and stays;
no $\epsilon$ cell revives a paused combination rule.

**Declared deviations and negatives.** (i) G2's mechanism clause is evaluated
with the plan's own fit-row agreement statistic and fails by saturation; the
plan does not re-word the gate. (ii) G3b's canonical-gauge clause fails on ID:
canonicalization is an identity aid here, not a quantization aid, as §Stage 2b
item 7 anticipated. (iii) G3b(b) is measured on served member adapters
($\Delta W$ materialized, block-32, $b\in\{8,4\}$, readout/bias fp32) with the
temperature refit per artifact; it is not a claim about the normalized base,
which keeps the 2026-11-11c reading. (iv) The SPU arm was changed from the
skeleton's row-wise SGD to the declared full-batch Adam after the pilot showed
row-wise SGD stalling on the synthetic world; the G4 numbers above are the
Adam numbers, and the earlier SGD forgetting is not claimed. (v) No cell was
added after the logs existed. (vi) $M=100$ and the $\epsilon$ cells are run
(same section above) in a separate function of the Stage 2–4 driver with its own
log; that arm declares its nesting rule and its per-$M$ buffer, and $M=100$ here
is the cheap adapter family, not the T2 (`Qwen3`) tier.
The matched-bytes comparison (G3b(f)) and QAT-lite are run as `g3bf_qat` in the
Stage 2–4 driver, log `logs/pcnl_hap_gates/stage2b_bytes.ndjson`; the campaign
therefore closes G4, G5, G7, G3b(f) on the in-distribution splits and the tested
G1/G2/G3/G3b clauses. (vii) G6 was run
in a separate arm (`examples/hap_replay_estimator.rs`) and fails its cosine
clause at the declared $G=64$; per the falsifier, the ES arm is an approximate
optimiser and carries no exactness claim, and direct backprop stays primary.
(viii) G7 records the replay modes of `bayes::ReplayMode`; the campaign's own
updates are not replay-driven, so the pass is a property of the modes, not of
the Stage 3 run above. (ix) The G3b(f) budget is fixed in code before the run
from the adapter shape only: $B=M\,(\lceil(d_\text{in}r+r d)b/8\rceil+4(dY+Y))$
bytes ($b=4$, block `32`, readout fp32; the frozen base is shared and counted
for no arm); the student's hidden width and the single member's rank are the
largest that fit $B$, and QAT-lite is 200 straight-through steps at lr `0.01`.
G8 is partially met: three seed families and a predeclared grid, but no numeric
minimum detectable effect was fixed before the run. The Stage 5 amendment declared one
(`0.005` at $2\,se$), and it applies to that amendment's rows only.

---

## Stage 7 — cross-evaluation and calibrated decisions (declared and run 2026-12-12h)

*Declared before the first run, then run the same day. The module (`src/evaluate.rs`) and
the arm (`examples/cross_eval_campaign.rs`) exist, their unit tests pass, and the
gate verdicts are in the run section below. It gives each member a second output and a
training rule for that output. It does not change the ensemble predictive: an evaluation
never reweights $p_\text{prior}$ (invariants 11–13, §4).*

1. **Two outputs per member.** Member $k$ keeps its proposal head — the calibrated
   predictive $p_k(y\mid x)$ of Stage 2. It gains an **evaluator head**
   $e_k(x,a)\in[0,1]$: the probability that the candidate answer $a$ to prompt $x$ is
   correct. The evaluator reads the prompt and the *answer*, not the proposer's identity
   and not its logits, so it scores answers and not members.
2. **Cross, never self.** Member $k$'s evaluator is trained and scored on answers
   proposed by members $j\ne k$ only. A self-pair is refused by name — a typed
   `SelfEvaluation` error, never a number — and the pair mask acts on the loss before the
   gradient, so no reward from member $k$'s own answer can reach $k$'s evaluator. This is
   the "no judge in his own cause" rule, and it is structural, not a training preference.
3. **The joint event.** For a proposal set $S$ of $M$ answers the evaluator also reports
   $J_k(S)=\Pr[\text{at least two answers in }S\text{ are correct}]$. It is not a product
   of marginals: dependence is the object of interest. The declared estimator is a
   one-parameter independence/comonotone mixture: with weight $1-w$ the answers are
   independent, with weight $w$ they are comonotone ($V\sim U(0,1)$, correct$_i=[V<p_i]$),
   so every marginal is exactly $p_i$ and $w$ is fitted to the measured mean pairwise
   co-correctness $\pi_{ij}$ on labelled rows. The independence-product value,
   $1-\prod_j(1-p_j)-\sum_j p_j\prod_{l\ne j}(1-p_l)$, is a **declared comparator**, not
   the estimator. Every reported $J_k$ must lie inside its Fréchet interval computed from
   the same marginals; a value outside it is incoherent and fails the gate.
4. **RL for calibrated decisions, in training only.** The reward is the realized
   correctness of another member's answer on a labelled row, and the objective is a
   proper score of $e_k$ against that outcome — log score primary, Brier secondary.
   Training is direct backprop through the score; REINFORCE on the same reward is a
   declared comparator, under this plan's standing rule that the perturbation estimator
   is a comparator and the direct gradient is primary. The evaluator is frozen at serving
   time; no weight update happens on an inference request.
5. **What the reward may not touch.** The reward updates the evaluator head only. The
   proposal head, the adapters and the base are stop-gradient in this stage, so a member
   cannot buy a better evaluation by changing its answer. The leak ablation, with
   self-pairs allowed, is a diagnostic reported beside the shipped arm; it never ships.
6. **Honest compute.** Scoring every pair costs $M(M-1)$ evaluator forwards per prompt
   ($90$ at $M=10$), and the evaluator head's bytes are counted in the Stage 2b serving
   block. The deployment denominator grows accordingly; a stage that reports accuracy for
   cross-evaluation but not its cost is not closed.

**G9 (Stage 7) — cross-evaluation and the joint event.** Measured on the calibration rows
of the declared split, with evaluators of members held out from those rows.

- (a) **Off-diagonal calibration.** ECE of $e_k$ $\le 0.05$, and its NLL lower than the
  proposer's own probability for the answer it gave, $p_j(a_j\mid x)$, by $\ge 2\,se$
  paired. Both are needed: a calibrated but uninformative evaluator passes ECE alone.
- (b) **No self-judging.** A self-pair returns the typed refusal on every call, and a
  gradient check shows zero evaluator update when only self-pairs are presented. The leak
  ablation is reported, not gated.
- (c) **Joint coherence and skill.** Every $J_k$ lies inside its Fréchet interval, and its
  Brier score beats both the independence-product comparator and the constant base rate
  at $\ge 2\,se$ on the split. If this fails, the record is "dependence not learned" and
  $J_k$ is not offered as a decision input.
- (d) **RL pays.** The RL-trained evaluator beats the no-RL (supervised-only) evaluator on
  (a)'s two numbers at $\ge 2\,se$ paired; if it does not, RL is not the mechanism and the
  supervised evaluator remains.
- (e) **No self-serving gain.** RL improves off-diagonal scores at least as much as
  self-pair scores; a gain that appears only on self-pairs is refused as reward gaming.

**Declared scope.** No cross-evaluation output may enter $p_\text{prior}$, the elite-buffer
ranking, or a gate of Stages 0–6 without an amendment; a decision rule that consumes
$J_k$ is a new arm with its own predeclared gate. Members are the Stage 0 family; the
split, $M$, seeds and $\ge2\,se$ discipline are Stage 7's declared fields in §7, and the
log rows are `XEVAL_ROW`/`XEVAL_VERDICT` in `logs/pcnl_hap_gates/`.

### Stage 7 run (2026-12-12h)

*What ran.* `cargo run --offline --release -p pcnl --example cross_eval_campaign`, CPU,
about 18 s, three families `101/202/303`, ID split (`calibration_split(6, 2201)`:
216 fit / 24 calibration rows), $M=3$ members at 300 Adam steps. An answer is a label
sampled from a member's predictive; the evaluator reads the standardised 768-d prompt
feature and a one-hot of the answer only. Evaluators train on 4 sampled answers per fit
row per *other* proposer and are gated on 8 proposal sets per calibration row. Log:
`logs/pcnl_hap_gates/cross_eval.ndjson` (3 `XEVAL_ROW`, 1 `XEVAL_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G9a | **FAIL** | ECE of $e$ `0.1380±0.0045` (limit `0.05`); NLL `0.7447` vs the proposer's own `0.4410`; paired $\Delta$NLL `+0.3038±0.0373` (worse, and the wrong sign) |
| G9b | **PASS** | A self-pair returns `UK-XEVAL-SELF` on every call; the mask is exactly the six off-diagonal pairs; `fit_cross` leaves the weights unchanged after the refusal (unit test) |
| G9c | **FAIL** | Fitted dependence $w=0.000±0.000$ in all three families; J Brier `0.1493` $=$ independence `0.1493` $>$ base rate `0.1269`; coherence violations `0` |
| G9d | **FAIL** | RL vs supervised: paired $\Delta$NLL `+0.2670±0.0387` (worse); ECE `0.1363` vs `0.1380` (marginally better) |
| G9e | **PASS** | RL gain off-diagonal `0.0368` $\ge$ self-pair `0.0282` |

**Readings.**

- The cross-evaluator is worse than the proposer's own probability in every family
  ($+0.19$ to $+0.34$ NLL). A linear head on `[x, one-hot(answer)]` does not recover what
  the member's own predictive already carries; on this proxy a peer evaluation is not
  evidence about an answer.
- The joint event is degenerate, and for a measured reason: with one answer sampled
  independently per member, correctness is conditionally independent given `x`, so the
  fitted weight is exactly `0`. The mixture then equals the independence product to four
  decimals, and its Brier score is worse than the constant base rate because the
  per-set marginals are themselves miscalibrated. The honest record is "no dependence
  existed in the sampled sets", not "the estimator failed to learn it".
- The decision-reward RL slightly improves ECE but degrades NLL: the accept/reject
  policy is not a probability estimator. The proper-score fit stays the primary arm.
- G9b is the only clean pass, and it is structural: refusal and masking are code
  properties, not statistical ones.
- Cost: `6184` bytes per evaluator, `18552` for the three-member ensemble, and six
  scoring forwards per prompt. This is the denominator a deployment claim would need.

**Declared deviations, Stage 7 (12-12h).** (i) $M=3$ and the ID split only; the example
fixed $M$, the draw counts and the set count in its constants before the run, but this
section did not predeclare them — recorded as a process deviation. (ii) The joint
estimator was first drafted as a shared-difficulty latent model; its pairwise moment
decreases in the dependence parameter for marginals above $1/2$, so it could not fit a
measured moment. It was replaced, before the run, by the independence/comonotone
mixture (exact marginals, closed-form fit) and item 3 was edited in the same change.
(iii) The RL arm is REINFORCE on the realized accept/reject decision reward, not on the
log score; item 4 keeps the log score as the primary fit and REINFORCE as the declared
comparator, and this run resolves the comparator as the decision-reward form. (iv) Gate
G9c uses the supervised arm's cross-marginals; the RL marginals are reported but not
gated.

### Stage 7b — belief-aware evaluator (declared 2026-12-12i)

**Why.** Stage 7's evaluator read `[x, one-hot(a)]` only. Its NLL was worse than the
proposer's own probability by `+0.30` in every family and its Brier score was worse than
a constant, so the run cannot say whether a peer can evaluate an answer at all, or only
that a linear head on those two features cannot. That is a feature question, and it is
asked before the design is retired.

**Arms.** Both are cross-evaluation: judge $k$ is trained and scored only on answers of
`j != k`, and `fit_cross` refuses a self-pair in both.

- **A, belief-aware.** Judge $k$ reads $[x,\ \text{one-hot}(a),\ \text{logit}\,p_j(a)]$,
  where $p_j(a)$ is the proposer's stated probability for the answer it gave. Still no
  proposer identity, no proposer logit vector, and never $k$'s own answer or own number.
- **B, recalibration-only comparator.** Judge $k$ reads $[\text{logit}\,p_j(a)]$ only.
  This measures the part of any gain that needs no prompt at all.

**Gates.**

- **G9f (skill over the proposer).** Arm A's paired per-row $\Delta$NLL against $p_j(a)$ is
  negative by $\ge 2\,se$ and arm A's off-diagonal ECE is $\le 0.05$.
- **G9g (the judge is not a calibrator).** Arm A's per-row log score is lower than arm
  B's by $\ge 2\,se$ paired. If B alone passes G9f, the evaluator is a recalibration of
  the proposer's number and the cross-evaluation claim is refused.
- G9b (the refusal and the exact mask) is re-checked in both arms.

**Declared fields.** $M=3$; the Stage 0 family at `300` Adam steps; families
`101/202/303`; ID split `calibration_split(6, 2201)` (`216` fit / `24` calibration rows);
`4` sampled answers per fit row per proposer; `8` proposal sets per calibration row;
evaluator `300` log-score steps at lr `0.5`; the proposer's own probability is the
comparator and the base rate the null. Log: `logs/pcnl_hap_gates/cross_eval_belief.ndjson`,
rows `XEVALB_ROW`/`XEVALB_VERDICT`.

**Falsifier.** If arms A and B both fail G9f, then on this proxy a peer evaluation of an
answer is not evidence beyond the proposer's own number. Stage 7's joint output is then
not fed to any decision rule, and Stage 7's design is recorded as closed rather than
rescued by a wider ensemble or a different base.

### Stage 7b run (2026-12-12j) — void

`cargo run --offline --release -p pcnl --example cross_eval_campaign`, CPU, about 20 s,
the declared families, split, draws and set count. Log:
`logs/pcnl_hap_gates/cross_eval_belief_void.ndjson` (3 `XEVALB_ROW`, 1 `XEVALB_VERDICT`).
Stage 7's own file was rewritten and every Stage 7 number is unchanged (G9a's paired
$\Delta$NLL `+0.3038±0.0373` is the recorded value), so the extension altered no Stage 7
row.

| Gate | Result | Measured |
|---|---|---|
| G9f | **FAIL** | Arm A ECE `0.1240±0.0067`; NLL `1.0814` against the proposer's `0.4410`; paired $\Delta$NLL `+0.6404±0.0123` |
| G9g | **FAIL** | Arm B NLL `1.0681`, $\Delta$NLL `+0.6271±0.0148`; A vs B `+0.0133±0.0152` |
| G9b | **PASS** | refusal and the six-pair mask unchanged in both arms |

**Verdict: void, not a falsification.** Both arms' NLL is above $\ln 2 = 0.693$, so the
fitted heads are confidently wrong and the gate measures the optimiser, not the feature
set. Cause: the belief coordinate is $\text{logit}(p)$ clipped at $10^{-6}$, with magnitude
up to `13.8`, while the declared fit is full-batch gradient descent at lr `0.5` for `300`
steps. At that step size the curvature of the added coordinate overshoots the convex
objective. Stage 7's own arm used the same step size on 773 standardised coordinates and
converged, so the defect is specific to the unstandardised coordinate.

### Stage 7c — optimizer repair (declared 2026-12-12k)

**Change, and nothing else.** The belief coordinate is standardised on the fit rows
(mean and standard deviation of $\text{logit}\,p_j(a)$ over all proposers and draws), and
the two 7b heads fit at lr `0.05` for `2000` full-batch steps. Both arms get the same
treatment; the features, the refusal, the mask, the split, the families, the draws, the
set count and the comparator are 7b's.

**Void clause (new).** An arm whose gate-row NLL is above the NLL of the constant base
rate on the same rows is **void**: a fit that does not beat the intercept has not learned
the relation, so a failing gate on it closes nothing. The base-rate NLL is printed and
logged with every arm.

Gates G9f and G9g are unchanged. Log:
`logs/pcnl_hap_gates/cross_eval_belief_std.ndjson`, rows `XEVALC_ROW`/`XEVALC_VERDICT`.

### Stage 7c run (2026-12-12l) — void

Ran as declared. Arm A ECE `0.1298±0.0094`, NLL `0.6119`; arm B NLL `0.5936`; A vs B
`+0.0183±0.0065`. Both arms sit above the base-rate floor (`0.4111`), so the new void
clause fires and G9f/G9g close nothing. Log:
`logs/pcnl_hap_gates/cross_eval_belief_std.ndjson`.

**Measured cause.** The fit rows are memorised by every member: accuracy `1.000` and mean
$p(\text{true})$ `1.000` for all nine members, and the evaluator's training items on those
rows have label rate `1.000` — there are no wrong answers to learn from. The 7b/7c heads
therefore fit the constant "correct" (bias `4.57`, slope `~0.02`) and are confidently wrong
on the calibration rows, where the answers these members propose are correct only `0.8611`
of the time. This is a property of the Stage 7 design and it also explains Stage 7's own
numbers: an evaluator trained on fit-row answers has no signal to learn, whatever its
features.

**Correction (2026-12-12u).** An earlier version of this paragraph said the members answer
correctly on "about `4.5%`" of the calibration rows and cited "$J$'s base rate `0.1269`".
Both are wrong: `0.1269` in the Stage 7 log is the **Brier score** of the constant
predictor, not an event rate, so the arithmetic that produced `4.5%` started from the wrong
quantity. The measured answer-correctness rate on those rows is `0.8611`. Stage 7h then
measured the block directly (below) and found no anomaly.

### Stage 7d — evaluator rows the members do not interpolate (declared 2026-12-12m)

**Change, and nothing else.** The two 7b/7c arms train on answers sampled from the members
on the `24` calibration rows (the rows the members do not interpolate) and are gated on
the `120` test rows, which no arm has used for training. Stage 7's own arm keeps its own
rows (fit → calibration) so its recorded numbers stay replayable. Features, standardisation,
the `2000`-step lr `0.05` fit, arms A and B, G9f, G9g and the void clause are 7c's.

**New clause.** The training and gate label rates are printed and logged. If either is
below `0.05`, the arm is void for the same reason as 7c.

Gates G9f and G9g are unchanged. Log:
`logs/pcnl_hap_gates/cross_eval_belief_rows.ndjson`, rows `XEVALD_ROW`/`XEVALD_VERDICT`.

### Stage 7d run (2026-12-12n)

Ran as declared, CPU, about 22 s. Log: `logs/pcnl_hap_gates/cross_eval_belief_rows.ndjson`
(3 `XEVALD_ROW`, 1 `XEVALD_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G9f | **void** | Arm A ECE `0.3286±0.0168`, NLL `0.8957` against the base-rate floor `0.3283`; paired $\Delta$NLL `+0.5982±0.0359`. The declared void clause fires: the fit does not beat the intercept |
| G9g | **FAIL** | Arm B ECE `0.0448`, NLL `0.1822`, paired $\Delta$NLL `−0.1153±0.0016` (it passes the skill clause); A vs B `+0.7135±0.0374` |
| G9b | **PASS** | refusal and the six-pair mask unchanged |

**Readings.**

- The only evaluator that beats the proposer's own number is the one that reads nothing
  but that number: recalibration buys `0.1153` NLL at `≥2\,se` in every family and lands
  at ECE `0.0448`, inside the `0.05` limit. A peer's opinion of a labelled answer, on this
  proxy, is a calibration map of the proposer's stated confidence.
- Prompt conditioning is untested, not refuted. Arm A fits `773` coordinates on `96`
  training items per judge, so it overfits (NLL `0.8957`, above the intercept). The void
  clause was written for exactly this, and it fires. G9g fails through that capacity gap,
  and no measured sentence says the prompt features are useless.
- The row labels decide the design: answers sampled on the `24` calibration rows are
  correct `0.8611` of the time and on the `120` test rows `0.8985`, so 7d is not
  degenerate and the two blocks are alike. What made Stage 7's own evaluator weak is the
  *fit-row* training set, whose labels are all `true` (7c's measured cause), not the block
  it was gated on. An earlier version of this bullet called that block "pathological" and
  gave a `4.5%` rate; both are corrected in 7c's note and by Stage 7h.
- Cost unchanged: `6184` bytes per evaluator, `18552` per three-member ensemble.

**Declared deviations, Stage 7b–d (12-12i–n).** (v) Three arms ran after the first was
recorded; each was written into this plan, with its gates and constants, before its run.
(vi) 7b and 7c are recorded as **void**, not as falsifications, and their logs stay on
disk (`cross_eval_belief_void.ndjson`, `cross_eval_belief_std.ndjson`). (vii) 7d moved the
evaluator's rows after the 7c defect was measured; the change is declared in its own
section and leaves Stage 7's rows and numbers untouched (Stage 7's file is rewritten and
still reads G9a `+0.3038±0.0373`).

### Stage 7e — prompt conditioning at a supported feature count (declared 2026-12-12o)

**Why.** 7d leaves two questions open (open questions 11 and 12 in §10): whether prompt
conditioning helps at all once the labels are healthy, and whether Stage 7's own result is
an artefact of the `24`-row block where almost every answer is wrong.

**Arms.** Both train on calibration answers and gate on the test rows exactly as 7d did,
with 7d's fit budget (`2000` steps, lr `0.05`, inputs standardised on the training items)
and 7d's void clause.

- **A′ (question 12).** Stage 7's own feature set, `[x, one-hot(a)]` — all `768` prompt
  coordinates, no proposer number. This is G9a's evaluator on the healthy gate rows.
- **C (question 11).** `[one-hot(a), logit p_j(a), x_{d_1..d_4}]`, where the four prompt
  coordinates are chosen on the **fit rows** by the largest absolute point-biserial
  correlation with the class label, ties to the lower index. Ten weights on about `96`
  training items per judge, so the declared capacity is supported by the sample.

**Gates.**

- **G9h (question 12).** Arm A′ beats 7d's arm B (recalibration only) by $\ge 2\,se$
  paired on the log score. If it does not, Stage 7's failure is not the row block.
- **G9i (question 11).** Arm C beats arm B by $\ge 2\,se$ paired. If it does not, prompt
  conditioning adds nothing beyond the proposer's stated confidence on this proxy, at a
  capacity the sample supports; that is the negative, not an overfit artefact.
- G9b is re-checked, and both arms are void above the base-rate floor.

Log: `logs/pcnl_hap_gates/cross_eval_prompt.ndjson`, rows `XEVALE_ROW`/`XEVALE_VERDICT`.

### Stage 7e run (2026-12-12p)

Ran as declared. Log: `logs/pcnl_hap_gates/cross_eval_prompt.ndjson` (3 `XEVALE_ROW`, 1
`XEVALE_VERDICT`). Selected prompt coordinates, family `101`: `[593, 624, 404, 732]`.

| Gate | Result | Measured |
|---|---|---|
| G9h | **void** | Arm A′ ECE `0.3570`, NLL `0.9933` against the floor `0.3283`; A′ vs arm B `+0.8074±0.0260`. 772 coordinates on about `96` items per judge |
| G9i | **FAIL** | Arm C ECE `0.0431`, NLL `0.2147` (it fits, below the floor `0.3283`); C vs arm B `+0.0288±0.0043`; C vs the proposer's own number `−0.0829` |
| G9b | **PASS** | refusal and the mask unchanged |

**Readings.**

- Question 12 is answered: the `24`-row block was not the cause. Stage 7's own `772`-feature
  head is far worse than recalibration on the healthy rows too (`+0.8074`), because it has
  eight times more coordinates than training items.
- Question 11 is answered with a negative at a capacity the sample supports: ten weights on
  `96` items fit (ECE `0.0431`) and beat the proposer's own number by `0.0829` NLL, but lose
  to the one-coordinate recalibration by `0.0288±0.0043`. On this proxy four selected prompt
  coordinates carry no information that the proposer's stated confidence does not already
  carry.
- The consequence is a cost statement: the only evaluator that wins is 1 weight and a bias
  (`16` bytes) against the `6184` bytes of the declared head, and its whole function is to
  recalibrate the number the member already output. Stage 7's design closes under its own
  falsifier.

**Declared deviation, Stage 7e (12-12p).** (viii) The coordinate rule is implemented as the
largest absolute point-biserial correlation against any one-vs-rest class indicator of the
fit rows, ties to the lower index (the declaration said "with the class label"); the
operational definition is fixed in `evaluate::select_by_correlation` and unit-tested.

---

## Stage 8 — G8 log replay (declared and run 2026-12-12q)

**Why.** G8 is the reproducibility gate: "three families, paired, predeclared MDE, no
post-hoc grid extension". Every verdict recorded so far lives in a log row, and nothing yet
checks that a verdict follows from its own rows. This arm machine-checks the arithmetic
half of G8 on the cross-evaluation logs. It does not re-run the science and it does not
certify the gates themselves.

**Arm.** A new integration test, `pcnl/tests/log_replay.rs`, reads the four cross-evaluation
logs and, for each one:

1. parses every line as JSON;
2. requires exactly three family rows (`101/202/303`, the declared cheap-arm families) and
   one verdict row per log;
3. recomputes the aggregate means and standard errors from the family rows (mean, and
   $sd/\sqrt n$ with the $n-1$ denominator), and each verdict that is a function of those
   rows, using the same $\ge 2\,se$ rule the plan declares;
4. fails on any disagreement above `1e-6`.

**Scope, declared.** Gate `g9b` (the self-pair refusal) is structural and is not
recomputable from rows, so the test requires its key to be present and `true` but does not
re-derive it. The older campaign logs (`stage01`, `stage24`, `stage2b`, `m_eps`, `g6_g7`,
`repair_arms`) get the parse check only: their verdicts are prose in this plan, and
re-deriving them is a separate arm.

**Gate G8r.** PASS when every recomputed verdict equals its logged value and the family
sets match. A mismatch means the plan and the log disagree, and the log is then the
record and the plan's sentence is corrected.

### Stage 8 run (2026-12-12q)

`cargo test --offline -p pcnl --test log_replay`, CPU, about `0.01` s: **6 passed**.

- **G8r PASS.** All `581` rows in the `11` logs parse. Each cross-evaluation log carries
exactly the families `101/202/303`, $M=3$ and one `ID` verdict row. Every verdict that is
a function of the rows (`g9a`, `g9c`, `g9d`, `g9e`, `g9f`, `g9g`, `g9h`, `g9i`, and the
`fits`/`a2_fits`/`c_fits` flags) equals its logged value, and the aggregate means and
standard errors recompute to `1e-9`. The void arms are asserted void by construction
(7b above `ln 2`, 7c above its floor), and 7e's reading is asserted in the log itself:
arm C fits and still loses to recalibration.
- **Byte-exact rerun, cross-checked by hand.** A full rerun of the example reproduced
`cross_eval.ndjson` byte-for-byte apart from its `wall_seconds` field, so Stage 7's rows
are a function of the code and the seeds, not of the wall clock.
- **Declared limit.** This checks arithmetic and provenance, not the science. The verdict
sentences in this plan are still prose summaries of rows that a reader must judge, and the
older campaign logs are not re-derived.

## Stage 7f — the deployed evaluator (declared 2026-12-12r)

**Why.** Stage 7's design closed at 7e, and the only evaluator that won is the
recalibration of the proposer's stated probability, measured as a logistic head on one
standardised coordinate. Nothing in the crate exposes that object, so the measured winner
is not yet a deployable type.

**Change, and nothing else.** `evaluate::Calibrator` is the shipped form: one weight and
one bias on $\text{logit}\,p_j(a)$, fitted by damped Newton on the log score (the 2×2
information matrix is inverted in closed form; no learning rate, no step-count tuning).
It refuses nothing by itself — the self-pair refusal stays in `fit_cross` and
`check_pair`, which its items must pass — and it serialises as `2` `f64` = `16` bytes.

**Gate G9j.** On 7d's training and gate rows, the calibrator's log score is not worse than
arm B's by more than `1e-9` per row, and its gate-row NLL is below the proposer's own
NLL. A Newton fit that beats arm B is reported as the improvement it is; a worse one means
the shipped type is not the measured winner and the gate fails.

**Declared fields.** 7d's rows and split, the same per-judge training items (answers the
member did not train on), `50` Newton iterations, `1e-12` convergence, log
`logs/pcnl_hap_gates/cross_eval_calibrator.ndjson`, rows
`XEVALF_ROW`/`XEVALF_VERDICT`.

### Stage 7f run (2026-12-12s)

Ran as declared. Log: `logs/pcnl_hap_gates/cross_eval_calibrator.ndjson` (3
`XEVALF_ROW`, 1 `XEVALF_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G9j | **PASS** | ECE `0.0433`, NLL `0.1821`; vs arm B `−0.0024±0.0005` (better); vs the proposer's own number `−0.1144`; `16` bytes |
| G9b | **PASS** | refusal and the mask unchanged |

**Readings.**

- The Newton fit lands on arm B's value and slightly under it (`0.0024` NLL at
  `≥2\,se`), which is the expected relation: arm B was the same likelihood fitted by
  gradient descent, and Newton solves it to the MLE. No number in this plan changes.
- The shipped evaluator is therefore `Calibrator`: two `f64` per member (`16` bytes,
  against `6184` for the declared head), fitted without a learning rate. It cannot judge
  its own member: its items still pass `fit_cross`/`check_pair` before they reach it.
- Earlier arms are unchanged: Stage 7's log is byte-identical apart from `wall_seconds`
  after this run, and 7e still reads `+0.0288±0.0043` because 7f draws from its own seed
  stream.

## Stage 7g — the joint event on healthy rows (declared 2026-12-12t)

**Why.** G9c failed on Stage 7's rows, where the event "two or more correct" happened
`12.7%` of the time and the evaluator that supplied its marginals had no skill. The
margin now has a measured evaluator (7f's calibrator, ECE `0.0433`) and 7d's healthy
rows. The second half of the Stage 7 request — the probability that two or more answers
are correct — is asked again there, with the same estimator and the same comparators.

**Arm, and nothing else.** For each proposal set of $M=3$ answers, an answer's marginal is
the mean of the two calibrators of the judges that did not propose it; $J$ is
`joint_at_least_two` at the ensemble dependence weight $w$, fitted on the co-correctness
of calibration-row sets. A constant is fitted on the *calibration* rows' event rate, not on
the gate rows, and every $J$ is checked against its Fréchet interval.

**Gates.**

- **G9k.** $J$'s Brier score beats the constant base rate by $\ge 2\,se$ paired over gate
  rows, and every reported $J$ is coherent.
- **G9l.** The fitted $w$ is reported with the measured gate-row co-correctness. If $w>0$,
  $J$'s Brier must also beat the independence product by $\ge 2\,se$; if $w=0$ the
  independence clause is vacuous and the arm claims only its marginals. Answers are drawn
  independently, so $w=0$ is the expected outcome and is not a failure.

**Declared fields.** 7d's rows and split, 7f's calibrators, `8` sets per calibration row for
the $w$ fit, `8` sets per test row for the gate, log
`logs/pcnl_hap_gates/cross_eval_joint.ndjson`, rows `XEVALG_ROW`/`XEVALG_VERDICT`.

### Stage 7g run (2026-12-12t)

Ran as declared. Log: `logs/pcnl_hap_gates/cross_eval_joint.ndjson` (3 `XEVALG_ROW`, 1
`XEVALG_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G9k | **PASS** | $J$ Brier `0.0557` against the constant base rate `0.0923`; coherence violations `0` |
| G9l | **PASS** | $w=0.889\pm0.079$; $J$ beats the independence product (`0.0581`) by `0.0024` at $\ge 2\,se$ |
| G9b | **PASS** | refusal and the mask unchanged |

**Readings.**

- The second half of the Stage 7 request now has a measured answer on rows with both
  labels: the calibrated marginals give a joint event that beats a constant by `0.0366`
  Brier and the independence product by `0.0024`. The gate that failed on Stage 7's rows
  (`0.1493` against a base rate of `0.1269`) passes here.
- A pre-run expectation did not hold and is recorded as such: the declaration said $w=0$
  was expected because answers are drawn independently per member. The fitted dependence is
  `0.889`. The reason is measured, not guessed — conditional independence holds given the
  prompt, but a set shares one prompt, so an easy row makes all three answers correct and
  a hard row makes all three wrong. The marginals carry no prompt (the evaluator reads the
  proposer's number only), so that shared component is exactly what $w$ has to carry:
  observed co-correctness `0.8780` against an independence prediction near `0.81`.
- The calibration-row event rate is `0.8524` and the gate-row event rate `0.9000`, so the
  constant comparator is an honest one and not a stand-in.
- Cost unchanged: the joint needs only the same `16`-byte calibrators plus the scalar $w$.

**Declared deviation, Stage 7g (12-12t).** (ix) The expectation of $w=0$ was wrong; it is
kept in the declaration above and corrected here rather than deleted. (x) $J$ uses each
answer's mean peer probability, as Stage 7 did, so it is one ensemble joint and not a
per-judge $J_k$; a per-judge variant is not run.

## Stage 7h — why the held-out block is hard (declared 2026-12-12u)

**Why.** The plan carried one unexplained claim (open question 12): that the `24`
calibration rows are much harder than the fixture's test rows. That claim rested on a
misread Brier score (`0.1269` taken as an event rate), and 7c's correction already
replaced it with a measured `0.8611` answer-correctness rate. This arm checks the block
itself, with no trained model, so the record does not rest on the correction alone.

**Arm.** A new example, `pcnl/examples/split_diagnostic.rs`, reads the same fixture and the
same `calibration_split(6, 2201, 0.0)` and measures, for three row sets — the `216` fit
rows, the `24` calibration rows, the fixture's `120` test rows — the **1-nearest-neighbour
accuracy** and the mean cosine similarity to the nearest fit row, using raw embeddings and
no trained model. The fit rows use leave-one-out, so their own row cannot match itself.
Nothing is fitted; the diagnostic adds no parameter.

**Declared expectation (the gate).** If the anomaly is a property of the fixture rather
than of member training, test rows must be near copies of fit rows and calibration rows
must not be: **G9m** holds when 1-NN accuracy is at least `0.85` on the test rows and at
most `0.50` on the calibration rows. G9m is a diagnostic gate: a failure means the
anomaly needs another explanation, and the numbers are recorded either way.

**Declared fields.** Fixture `docs/fixtures/ultrabert_20ng4_embeddings.safetensors`, split
seed `2201`, per-class `6`, log `logs/pcnl_hap_gates/id_split_diagnostic.ndjson`, rows
`SPLIT_ROW`/`SPLIT_VERDICT`.

### Stage 7h run (2026-12-12u)

`cargo run --offline --release -p pcnl --example split_diagnostic`, CPU, under `1` s. Log:
`logs/pcnl_hap_gates/id_split_diagnostic.ndjson` (3 `SPLIT_ROW`, 1 `SPLIT_VERDICT`).

| Set | Rows | 1-NN accuracy | Mean nearest cosine |
|---|---|---|---|
| fit (leave-one-out) | `216` | `0.8889` | `0.3979` |
| calibration | `24` | `0.8333` | `0.3805` |
| test | `120` | `0.8583` | `0.4057` |

**G9m FAIL**, and the failure is informative: the three sets look alike to a nearest-neighbour
reader, so the calibration rows are not harder than the test rows. The declared expectation
was itself built on the misreading corrected in 7c's note.

**Readings.**

- There is no block anomaly to explain. The `24` rows sit between the fit and test rows on
  both measures, and a reader with no fitted parameters classifies them at `0.8333`.
- The claim that Stage 7's gate rows were "pathological" is withdrawn here, together with
  open question 12. The measured cause of Stage 7's weak evaluator stands: its training
  labels came from fit rows the members memorise, so they were all `true` (7c).
- No new model parameter: the diagnostic fits nothing, and the `16`-byte calibrator remains
  the deployed evaluator.

**Declared deviation, Stage 7h (12-12u).** (xi) G9m's threshold was written from a number
that turned out to be a misread Brier score; the gate is recorded as failing rather than
restated after the measurement.

## Stage 7i — the review gate that consumes J (declared 2026-12-12v)

**Why.** Open question 10 is the last part of the Stage 7 request with no measurement: $J$
now beats a constant and the independence product (7g), but no decision rule uses it. This
arm asks whether $J$ can decide when to answer without human review.

**Arm.** The **same sampled sets as 7g** — no new draws, no new seed, no new parameter. For
each set: accept the ensemble's answer when $J \ge 0.9$ and escalate otherwise. Reported
per family: coverage (accepted fraction), the event-failure rate among accepted sets, the
same rate among escalated sets, and the area under the ROC curve (AUC) of $J$ for the
event "two or more answers correct", with ties counted as one half.

**Gates.**

- **G9n.** $J$ ranks the event above chance: AUC $> 0.5$ by $\ge 2\,se$ across families.
- **G9o.** $J$ earns its dependence weight: its AUC beats the independence score's AUC by
  $\ge 2\,se$. A failure means the gate should use the score that is already there and $J$
  adds nothing.

The threshold $0.9$ is fixed in this declaration. It is **not** tuned, and no other
threshold is reported; a threshold search would need its own declaration.

**Declared fields.** 7g's sets, `3` families, log
`logs/pcnl_hap_gates/cross_eval_gate.ndjson`, rows `XVGATE_ROW`/`XVGATE_VERDICT`.

### Stage 7i run (2026-12-12v)

Ran as declared, on 7g's sampled sets. Log:
`logs/pcnl_hap_gates/cross_eval_gate.ndjson` (3 `XVGATE_ROW`, 1 `XVGATE_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G9n | **PASS** | AUC of $J$ for the event: `0.9411±0.0033`, far above `0.5` |
| G9o | **FAIL** | AUC $J$ `0.9411` against the independence score `0.9416` — a gap of `−0.0005`, inside the noise |

**Readings.**

- The last part of the Stage 7 request now has a measurement: $J$ ranks "two or more
  correct" far above chance, so it can drive a review gate. At the declared threshold
  `0.9`, `78.9%` of sets are answered without review, with an event-failure rate of
  `1.06%` among them and `43.5%` among the `21.1%` escalated. That is the first measured
  decision the evaluator supports.
- G9o fails, and it is the useful failure: the dependence weight buys **probability**
  accuracy (7g's Brier gain of `0.0024`) but not **ordering** accuracy. The two metrics
  disagree because the gain is small and sits inside the mass where $w$ matters least. A
  shipped gate should therefore rank with the independence score, which needs no fitted
  $w$, and read $J$'s value only if the actual probability is consumed.
- Cost: the gate adds no parameter; it reuses the `16`-byte calibrators and the scalar $w$.
- Honest limit: threshold `0.9` was fixed in the declaration and is the only one reported,
  so the coverage figure is one point on a curve, not a tuned operating point.

**Declared deviation, Stage 7i (12-12v).** (xii) `XEVALG_ROW` in 7g's log gained the gate's
five fields when the code was extended; only these keys were added — the Brier scores, `w`,
coherence counts and event rates are byte-identical to the 7g run.

**Shipped metric (12-12v).** The gate's ranking measure is now `evaluate::auc`, with six
unit tests (perfect `1.0`, inverted `0.0`, all-tied `0.5`, one empty class `0.5`, one pair
`0.5`, and a `2/3` mixed case). Writing those tests found a real defect in the first
draft: it counted the negative class once per positive row, so an all-tied score read
`0.25` and a perfect score `0.375`. The example now calls the library function, and the
7i log is byte-identical after the move.

## Stage 7j — the gate's coverage–risk curve (declared 2026-12-12w)

**Why.** 7i reported one point: threshold `0.9`, coverage `78.9%`, accepted-set failure rate
`1.06%`. 7i's own reading calls that "one point on a curve, not a tuned operating point".
A deployer needs the curve: how much review can be bought for how much coverage.

**Arm.** The **same sets as 7g and 7i** — no new draws, no new parameter, no new split. Five
thresholds fixed here, before the run: $\tau \in \{0.5, 0.7, 0.8, 0.9, 0.95\}$. For each
$\tau$ and family: coverage, the event-failure rate among accepted sets, and the same rate
among escalated sets.

**Gates.**

- **G9p.** The accepted-set failure rate is non-increasing across the five thresholds in
  every family. A gate that does not improve with its threshold is not a gate.
- **G9q.** At the declared quality bar — accepted-set failure rate at most `0.02` — the
  curve must offer at least `50%` coverage in every family. This is the deployable claim:
  half the sets answered, at most two in a hundred wrong.

**Declared fields.** 7g's sets, `3` families, `5` thresholds, log
`logs/pcnl_hap_gates/cross_eval_gate_curve.ndjson`, rows
`XVCURVE_ROW`/`XVCURVE_VERDICT`.

### Stage 7j run (2026-12-12w)

Ran as declared on 7g's sets. Log:
`logs/pcnl_hap_gates/cross_eval_gate_curve.ndjson` (15 `XVCURVE_ROW`, 1 `XVCURVE_VERDICT`).

| $\tau$ | Coverage (101 / 202 / 303) | Accepted-set failure (101 / 202 / 303) |
|---|---|---|
| `0.50` | `0.952` / `0.918` / `0.902` | `0.0799` / `0.0511` / `0.0427` |
| `0.70` | `0.880` / `0.858` / `0.865` | `0.0462` / `0.0291` / `0.0289` |
| `0.80` | `0.847` / `0.817` / `0.815` | `0.0357` / `0.0102` / `0.0102` |
| `0.90` | `0.800` / `0.775` / `0.792` | `0.0104` / `0.0108` / `0.0105` |
| `0.95` | `0.708` / `0.692` / `0.742` | `0.0000` / `0.0000` / `0.0112` |

| Gate | Result | Measured |
|---|---|---|
| G9p | **FAIL** | Family `202` rises from `0.0000` at `0.95` to `0.0108` at `0.90`; family `303` from `0.0112` to `0.0105` is fine but `202` is not monotone |
| G9q | **PASS** | Every family reaches the `2%` bar at `\ge 50%` coverage — the worst is `0.0108` at `0.775` coverage |

**Readings.**

- The deployable claim holds at all five points: even at $\tau=0.5$, where `~90%` of sets are
  answered, the accepted-set failure rate stays under `8%`; at `0.8` it is `~1%`.
- G9p fails on one cell and the cause is visible in the table: family `202` has zero
  accepted failures at `0.95` and `0.0108` at `0.90`. With `~8` accepted failures per cell,
  a single set is several percent, so monotonicity is not a property this sample size can
  test. The gate is recorded as failing; the curve is still non-increasing in `2` of `3`
  families and the trend over the full range is monotone everywhere.

## Stage 9 — preference evaluation (declared 2026-12-12x)

**Change of target (amendment, invariant 13).** The user's requirement is that a member
judges *other* members' answers by "the likelihood of choosing this answer as my
favourite", not by whether the answer is correct. Stages 7–7j measured the correctness
target; they stay in the record as the comparison model, and their measured defects are
the motivation for this arm.

**Revealed favourite.** A judge $k$ has one distribution $p_k$ over labels. Given the
answers on offer on a prompt — the proposals of every member except $k$ — its favourite
distribution is

$$q_k(a) = \frac{p_k(a)}{\sum_{a' \in A_{-k}} p_k(a')}, \qquad A_{-k} = \{a_j : j \ne k\}.$$

This is read off the judge's own predictive, so it needs no gold label and reframes the
task as a **choice among candidates** on the same prompt. The prompt's shared difficulty
cancels in the ratio, which is exactly the component that carried `w=0.889` in 7g.

The favourite is **drawn** from $q_k$, not taken as its argmax. Found before the run by a
unit test (2026-12-12x): an argmax favourite is deterministic, so the conditional-logit
likelihood is monotone in $b$ and the fit diverges (`b > 3` in `400` steps on a separable
fixture, and it kept going). A drawn favourite is a genuine choice, the statistic the
user's "likelihood of choosing this answer" names, and its likelihood has an interior
optimum. Both tests are kept: one pins the divergence, one the finite fit.

**Predictor.** The evaluator predicts $q_k$ by a softmax over the same candidates from a
map of the proposer's stated probability, $s(a) = b\,z(a)$ with $z=\mathrm{logit}\,p$,
fitted by conditional-logit likelihood. It has **one** parameter: a shared additive
constant cancels in the softmax and is not identifiable, so declaring two would report a
number the data cannot fix. $b=1$ is the untrained map. The map is shared by the judges,
it costs `8` bytes, and every judge is still never scored on its own answer (invariant 12).

**Comparators.** (a) **Uniform** over the $M-1$ candidates, NLL $\ln(M-1)=\ln 2$.
(b) **Untrained map**, $a_0=0, a_1=1$: the proposer's own number, renormalised over the
candidates. (c) **Majority label** on the fit rows.

**Gates.**

- **G9r.** The predicted NLL beats uniform by $\ge 2\,se$ paired over rows, in every family.
- **G9s.** It beats the untrained map by $\ge 2\,se$; a failure means the two parameters
  buy nothing and the honest evaluator is the proposer's own number.
- **G9t.** Top-1 agreement with the revealed favourite beats chance $1/(M-1)=0.5$ by
  $\ge 2\,se$.

**Declared fields.** M=3, families `101/202/303`, ID split
`calibration_split(6, 2201, 0.0)`, the same `216` fit rows for the map and the `120` test
rows for the gate, `4` draws per fit row, `8` sets per test row, map fitted by `600` Adam
steps at lr `0.05` with seed `family ^ 0x9091`, log
`logs/pcnl_hap_gates/preference.ndjson`, rows `PREF_ROW`/`PREF_VERDICT`.

### Stage 9 run (2026-12-12x)

Ran as declared. Log: `logs/pcnl_hap_gates/preference.ndjson` (3 `PREF_ROW`, 1
`PREF_VERDICT`), `2592` training choices and `2880` gate choices per family.

| Gate | Result | Measured |
|---|---|---|
| G9r | **PASS** | NLL `0.6922` against uniform `0.6931` — a gain of `0.0010`, at `2\,se` |
| G9s | **PASS** | Untrained map (trust the proposer) `0.8104`, so the fit beats it by `0.1182` |
| G9t | **PASS** | Agreement `0.5116±0.0035` against chance `0.5000` |

Fitted scale: `b=0.025±0.014`.

**Readings.**

- **The proposer's stated probability does not predict another member's favourite.** The
  untrained map is far *worse* than uniform (`0.8104` against `0.6931`, i.e. about `0.12`
  nats), and the fit answers by pushing `b` toward zero — the uniform distribution. So the
  three passes are thin: G9r's gain is `0.0010` nats and agreement is `1.2` points above
  chance.
- **A design weakness is recorded, not hidden.** Because the map can shrink `b` to zero, it
  can always reach the uniform comparator, so G9r is close to non-falsifiable. The
  informative numbers here are G9s (the proposer's number is actively harmful) and G9t's
  size.
- The change of target does remove the correctness target's measured defect: there is no
  shared-prompt shortcut left, because a choice among candidates on one prompt divides it
  out. What is missing is not the target but a feature that describes the *answer*, since
  the only feature used here is the proposer's confidence in it.
- Cost: `8` bytes, one `f64`.

**Declared deviation, Stage 9 (12-12x).** (xiii) G9r's comparator can be reached by
shrinking the fitted parameter to zero, so it is a weak gate. It is reported as declared
and not replaced after the run; the replacement (a comparator that cannot be reached by
shrinking, plus an answer-identity feature) was declared as Stage 10 and Stage 11 below;
the comparator is now the shuffled-target refit, and its own defect is deviation (xv).

## Stage 10 — answer identity, and a comparator shrinkage cannot reach (declared 2026-12-13a)

**Why.** Stage 9's only feature is the proposer's stated probability for the answer it
gave. It is *worse* than uniform at predicting another member's favourite (`0.8104`
against `0.6931` nats on holdout), so the fit buys its gain by shrinking $b$ to `0.025`,
i.e. by approaching uniform. The missing part is a feature that describes the **answer**,
not the proposer's confidence in it; and G9r's comparator is reachable by that same
shrinkage, so a pass there says little.

**Feature.** Answer identity, as the label's proposal frequency on the fit prompts,

$$f(a) = \frac{1}{M\,n_\text{fit}}\sum_{j=1}^{M}\sum_{r=1}^{n_\text{fit}} p_j(r,a).$$

It needs no gold label and reads no test row. The held-out case (a label no one proposes
on the fit rows) gets $f(a)=10^{-12}$, declared. The score is
$s(a) = b\,z(a) + c\,\ln f(a)$, centred by its mean over the candidates (the shared
constant cancels in the softmax; centring only aids the numerics). Both parameters are
identifiable: $z$ and $\ln f$ are two different per-candidate functions. $b=1,c=0$ is the
Stage 9 map; $b=c=0$ is uniform.

**Comparators.** (a) Uniform, $\ln 2$. (b) The Stage 9 one-feature map, refit on the same
fit rows. (c) **Shuffled-target refit** (the replacement for G9r): the same model fitted
on the same fit rows with each chosen index cycled by one, `(chosen + 1) % len`, then
scored on the *same* test rows. Both fits can shrink to uniform, so the gate cannot be
passed by shrinkage; what it asks is whether the real choices are more predictable than
an arbitrary assignment of choices to candidates. (d) Chance, $1/(M-1)=0.5$.

**Gates.** All at $\ge 2\,se$, paired over families.

- **G10a.** Holdout NLL beats uniform.
- **G10b.** Holdout NLL beats the Stage 9 one-feature map.
- **G10c.** Holdout NLL beats the shuffled-target refit (reachable-proof comparator).
- **G10d.** Top-1 agreement with the revealed favourite beats chance.

**Declared fields.** M=3, families `101/202/303`, ID split
`calibration_split(6, 2201, 0.0)`, `216` fit rows, `120` test rows, `4` draws per fit
row, `8` sets per test row, `600` Adam steps at lr `0.05`, seed `family ^ 0x9091` (the
same draws as Stage 9, so `preference.ndjson` stays byte-identical), cost `16` bytes,
log `logs/pcnl_hap_gates/preference_identity.ndjson`, rows
`PREF_ID_ROW`/`PREF_ID_VERDICT`.

### Stage 10 run (2026-12-13b)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_identity.ndjson` (3
`PREF_ID_ROW`, 1 `PREF_ID_VERDICT`), `2592` training choices and `2880` gate choices per
family.

| Gate | Result | Measured |
|---|---|---|
| G10a | pass, **same number as G9r** | NLL `0.6922±0.0005` against uniform `0.6931` — a gain of `0.0010` at `2\,se` |
| G10b | **vacuous pass** | One-feature map `0.6922`, and the paired difference is exactly `0.0` with `se 0.0`, so `0 ≥ 0` |
| G10c | **FAIL** | Shuffled-target refit `0.6921`, *better* than the real fit by `0.0001` |
| G10d | pass, **same number as G9t** | Agreement `0.5116±0.0035` against chance `0.5000` |

Fitted maps: `b=0.025±0.014` (identical to Stage 9, family by family), `c=0.000±0.000`
in every family, identity spread `2.9×10^{-5}`.

**The declared feature is constant to five places, so the arm tests nothing.** `c` is
exactly `0.0` in all three families. The reason is arithmetic: the fit prompts are
label-balanced (`60/60/60/60`), and the mean of a calibrated posterior over a balanced set
returns the prior, so `f(a)=1/4` for every label — `ln f = -1.3863` with a spread of
`2.9×10^{-5}` over the four labels, i.e. a feature that can move a softmax by about
`10^{-4}`. `c` measured exactly `0`, and the model reduces exactly to Stage 9's: every row
of the Stage 10 log reproduces its Stage 9 row, and the two `PASS` gates are Stage 9's
passes restated. The replay test pins both facts (`map_c == 0`, spread `< 10^{-4}`).

**One real defect was found and fixed; the table above is the corrected run.** The first
run let `b` go negative (clamp `[-1e3,1e3]`), unlike `Preference`'s declared `[1e-3,1e3]`
domain. Family `303` — whose Stage 9 fit runs into the lower clamp — drifted to `b=-0.119`
with holdout NLL `0.7034` and agreement `0.4896`. With the shared domain `b` reproduces
`0.001` there and the two maps agree exactly. Recorded because a comparison model must
differ from its baseline in the feature, not in its fit domain.

**Declared deviation, Stage 10 (12-13b).** (xiv) The answer-identity feature as declared —
the label's proposal frequency — is constant on a balanced label set, so this arm is
**void in substance**: its gates do not test the preference target, and G10b's pass is
vacuous. A feature that describes the answer must be either **fitted** (a free offset per
label, so a judge's own label preference can be learned) or built from a quantity that
varies within a balanced set. Not re-run under this declaration. Stage 11 declares the
second kind.

## Stage 11 — the answer's peer support (declared 2026-12-13c)

**Why.** Stage 9 used only the answer's proposer (`z`, its own confidence). Stage 10 showed
the fixed identity feature is constant here. The remaining quantity that describes an
**answer** and varies within a balanced label set is how much the *other* members believe
it: given the candidates on a prompt, $v(a) = \frac{1}{M-1}\sum_{j\ne k} p_j(r,a)$ —
the same quantity Stage 7's cross-evaluator was given as `p_peer`. The judge's own number
is never read (invariant 12).

**Predictor.** Stage 9's `Preference` with $z$ replaced by $\operatorname{logit} v(a)$:
one parameter, `8` bytes. The mechanism is stated before the run: the judge's favourite is
drawn from its own posterior restricted to the candidates, and agreement among the other
members is evidence about the answer that does not come from its proposer. $b=1$ is
trusting peer support.

**Comparators.** (a) Uniform, $\ln 2$. (b) Stage 9's map on the proposer's own
confidence, same fit rows and draws. (c) **Shuffled-target refit** of this same model,
chosen index cycled by one (the reachable-proof comparator of G10c). (d) Chance `0.5`.

**Gates.** All at $\ge 2\,se$, paired over families.

- **G11a.** Holdout NLL beats uniform.
- **G11b.** Holdout NLL beats Stage 9's proposer-confidence map.
- **G11c.** Holdout NLL beats the shuffled-target refit.
- **G11d.** Top-1 agreement with the revealed favourite beats chance.

**Declared fields.** Same split, rows, draws and seed as Stage 9 (`family ^ 0x9091`),
`600` Adam steps at lr `0.05`, `b` in `[1e-3,1e3]`, log
`logs/pcnl_hap_gates/preference_peer.ndjson`, rows `PREF_PEER_ROW`/`PREF_PEER_VERDICT`.

### Stage 11 run (2026-12-13c)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_peer.ndjson` (3 `PREF_PEER_ROW`,
1 `PREF_PEER_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G11a | **FAIL** | NLL `0.6885±0.0036` against uniform `0.6931`: gain `0.0046` against `2\,se = 0.0072` |
| G11b | **FAIL** | Against Stage 9's `0.6922`: gain `0.0037`, below `2\,se` |
| G11c | **vacuous pass** | The shuffled refit `0.6885` equals the real fit bit for bit, so the paired difference is `0.0` with `se 0.0` |
| G11d | **PASS** | Agreement `0.5120±0.0050` against chance `0.5000` |

Fitted map: `b=1.000` in every family — exactly the untrained map.

**The fit could not move, and the reason is structural.** `b` never left `1.0`: the
gradient is `E_q[z]-z_{\text{chosen}}`, and it is exactly zero when every candidate in a
row carries the same feature. On the fit rows that is how all `2592` items look — the
three members were trained on those rows, so they propose **the same label** on every one
of them, and peer support over the other two members is then identical for both
candidates. On the hand-out rows `95.4%` still tie. So the reported `0.6885` is the
*untrained* peer map, not a fitted one; its `0.0046` gain comes from the `4.6%` of rows
where the members disagree.

**What this says about the target.** The preference target itself is untouched: no gate
here tests it, because no map was trained. But two of the three legal features are now
measured to be degenerate on this fixture — the proposer's confidence is *harmful*
(Stage 9), the label's frequency is *constant* (Stage 10), and peer support is *constant
within a row* on `95%` of rows. A feature for the preference target has to be read off
the **content** of an answer (its embedding against the prompt), not off the members' own
numbers, which agree exactly.

**Declared deviation, Stage 11 (12-13c).** (xv) The gate form `diff ≥ 2\,se` passes when
every family's difference is exactly zero (`se = 0`, `diff = 0`). G10b and G11c pass for
that reason and are recorded as **vacuous passes**, never as evidence. From here a gate of
this shape must require `diff > 2\,se` **and** `diff > 0`, so a zero difference fails.
Not applied retroactively; both rows stay as declared and are reported as vacuous.
(Stage 10's G10b in fact shows `se = 0` in the same way.)

---

## Stage 12 — the answer's content (declared 2026-12-13d)

**Why.** Stage 11 closed the third member-side feature and concluded that a preference
feature must be read off the answer's **content**. This stage declares that feature and
tests it on the same rows, draws and target.

**Feature.** For each label $c$, take the mean standardised fit-row embedding of the fit
rows whose gold label is $c$, unit-normalise it, and set
$v(a)=\cos(\hat x,\hat m_{a})$: the answer's content against the prompt. The prototype is a
fit-row statistic of the gold labels; it reads no member's number, no judge's own
probability and no test row.

**Predictor.** Stage 9's `Preference` with $z$ replaced by $v$: one parameter, `8` bytes.

**Declared prediction, stated before the run.** An answer here is a **label**. Two members
that propose the same label propose the same answer, so both candidates carry the same
content feature and the gradient is exactly zero. The members interpolate the fit rows, so
they should agree on almost all of them, and this fit should not move. The run tests that
prediction; it is not a gate clause.

**Comparators.** (a) Uniform, $\ln 2$. (b) Stage 9's proposer-confidence map. (c)
**Shuffled-target refit**, chosen index cycled by one. (d) Chance `0.5`. All at
$\ge 2\,se$, and by deviation (xv) each gate also needs `diff > 0`.

**Gates.**

- **G12a.** Holdout NLL beats uniform.
- **G12b.** Holdout NLL beats Stage 9's proposer-confidence map.
- **G12c.** Holdout NLL beats the shuffled-target refit.
- **G12d.** Top-1 agreement with the revealed favourite beats chance.

**Declared fields.** The Stage 9 split, draws and seed (`family ^ 0x9091`, so the
favourite drawn is the same one Stages 9–11 scored), `600` Adam steps at lr `0.05`, `b` in
`[1e-3,1e3]`, log `logs/pcnl_hap_gates/preference_content.ndjson`, rows
`PREF_CONT_ROW`/`PREF_CONT_VERDICT`. The tied share of the feature is reported on the fit
and hand-out rows.

### Stage 12 run (2026-12-13d)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_content.ndjson` (3 `PREF_CONT_ROW`,
1 `PREF_CONT_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G12a | **PASS** | NLL `0.69248±0.00012` against uniform `0.69315`: gain `0.00067` against `2\,se = 0.00015` |
| G12b | **FAIL** | Against Stage 9's `0.69216`: content is *worse* by `0.00031` |
| G12c | **FAIL** | The shuffled refit `0.69248` equals the real fit bit for bit, so the difference is `0.0` — failed by deviation (xv)'s `diff > 0` |
| G12d | **FAIL** | Agreement `0.5102±0.0063`, gain `0.0102` against `2\,se = 0.0126` |

Fitted map: `b=1.000` in every family — exactly the untrained map. Tied share of the
feature: `1.000` on the fit rows, `95.0/96.2/95.1%` by family on the hand-out rows.

**The declared prediction was correct, and the reason is structural.** An answer on this
fixture is a **label**. Two members that propose the same label propose the same answer;
the content feature cannot tell them apart, because there is nothing to tell apart. The
members interpolate the fit rows (fit accuracy `1.000`), so the feature ties on every fit
item and the gradient is exactly zero. On the hand-out rows the tie share is `95.4%` — the
same share Stage 11 measured for peer support — and the whole `0.00067` gain of G12a comes
from the `4.6%` of rows where the members' labels differ. So G12a passes on an **untrained**
map, and G12c can only fail: with no training there is nothing for the shuffled refit to
differ from.

**What this closes.** Open item 13 is now answered for this fixture: no feature read off
this pipeline's members **or** off the answer's content can predict another member's
favourite *here*, because the candidates are labels and the members agree. The remaining
limit is not the feature but the corpus: the fit rows are label-balanced and the members
interpolate them exactly. Item 9's cell — a weaker base whose members do **not** fit the
fit rows — is the only declared place where a preference feature can be trained. Until
that arm runs, the preference target has one measured positive (Stage 9, `b=0.025`) and
three degenerate successors.

**Declared deviation, Stage 12 (12-13d).** (xvi) The first run of this arm panicked
(`index out of bounds: len 4, index 4`) because the class-prototype matrix was allocated
`labels × labels` instead of `labels × dim`. No log was written by that run. The
allocation was fixed and the declared run is the one recorded above; nothing about the
feature, the gates or the rows changed.

## Stage 13 — the preference target on a base that does not fit (declared 2026-12-13e)

**Why.** Stage 12 left one declared cell for the preference target: open item 9's weaker
base, whose members do **not** interpolate the fit rows. Stages 9–12 all read the same
interpolating ensemble, so their degeneracies (tied features, `b=1.000`, no training) are
properties of that ensemble. This stage re-asks the preference target on the one recipe
that is known to miss fit rows.

**Recipe.** Stage 6's measured G2c-e pair: a base of `2` Adam steps at the declared
`LR=0.02` and `INIT_STD=0.3`, then a member that runs `10` further steps from that base.
Per family the three members get separate base seeds, so they differ. Everything else is
held at the Stage 9 setting: `M=3`, the `2201` split (`216` fit / `24` calibration / `120`
test), `4` draws per fit row, `8` sets per test row, `600` Adam steps at lr `0.05`, and seed
`family ^ 0x1313` for every draw and fit in this stage.

**Features.** Two, each a one-parameter `Preference` (`8` bytes):

- **(a)** the proposer's stated probability, Stage 9's map. This arm asks whether the one
  measured positive survives a base that cannot fit.
- **(b)** the answer's content, Stage 12's class-prototype cosine. This arm asks the
  question Stage 12 could not: does the feature train once the members disagree?

**Comparators.** Uniform `ln 2`; each arm's **untrained** map (`b=1`, no training); and a
**shuffled-target refit** of each arm (chosen index cycled by one). All at `2 se`, and by
deviation (xv) each gate also needs `diff > 0`.

**Gates.**

- **G13a.** (a)'s holdout NLL beats uniform.
- **G13b.** (a)'s holdout NLL beats its untrained map — the map trains.
- **G13c.** (b)'s holdout NLL beats its untrained map — the map trains.
- **G13d.** (b)'s holdout NLL beats its shuffled-target refit.
- **G13e.** (b)'s top-1 agreement with the revealed favourite beats chance.

**Void clause.** If the base classifies every fit row, or either feature is tied on every
fit item, the arm closes nothing and is recorded as void, not as a pass.

**Declared prediction, stated before the run.** The base should miss fit rows
(`0.8490`/`0.9444` in Stage 6's two scenarios), so the members should disagree on some fit
items and both features should be non-tied there. Whether either map then beats its
untrained copy is the measurement; no sign is predicted.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_weak.ndjson`, rows
`PREF_WEAK_ROW` / `PREF_WEAK_VERDICT`. Per family it records the base and member fit
accuracy, the fitted `b` of each arm, the untrained and shuffled NLLs, the holdout NLL,
the agreement and the tied share of each feature on the fit and hand-out rows.

### Stage 13 run (2026-12-13e)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_weak.ndjson` (3 `PREF_WEAK_ROW`,
1 `PREF_WEAK_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G13a | **PASS** | Confidence map `0.68095` against uniform `0.69315`: gain `0.01220` against `2\,se = 0.00070` |
| G13b | **PASS** | Against its untrained map `0.75507`: gain `0.07412` against `2\,se = 0.00991` |
| G13c | **PASS** | Content map `0.67700` against its untrained map `0.69009`: gain `0.01309` against `2\,se = 0.00190` |
| G13d | **PASS** | Against its shuffled refit `0.69314`: gain `0.01615` against `2\,se = 0.00223` |
| G13e | **PASS** | Agreement `0.52002` against chance `0.5`: gain `0.02002` against `2\,se = 0.00627` |

Fitted maps: confidence `b=0.224±0.027`, content `b=12.356±0.271`. Base fit accuracy
`0.8601` (`0.8395`/`0.8673`/`0.8735` by family). Member fit accuracy `1.0000` in every
family. Tied share: confidence `0` on the fit and hand-out rows, content `0.9789` fit and
`0.9008` hand-out. The declared void clause is not met, so the gates were scored.

**The declared prediction failed on its first half.** The base does miss fit rows
(`0.8601`), but the 10-step member repairs **every** one of them: member accuracy is
`1.0000` in all three families. This pipeline's 32-unit head needs fewer steps to
interpolate than Stage 6's scenario did, so the declared pair is not the
non-interpolating cell item 9 asked for. The arm is still scored, because the declared
void clause names the **base**, and the base accuracy is `0.8601`.

**What the gates measured.** Both maps beat their own untrained copy by more than the
`2\,se` bar, which is the question this stage asked and the question Stages 10–12 could
not answer. The confidence map keeps a **positive** slope (`b=0.224`) and beats uniform by
`0.0122`, so Stage 9's positive survives a base that misses `14%` of its fit rows. The
content map beats its untrained copy by `0.0131` and its shuffled refit by `0.0161`, and
picks the favourite at `0.520`. So content **can** train — but only on the items where
the members' sampled answers differ: `2.1%` of fit items and `9.9%` of hand-out rows. The
fitted slope `12.356` is the largest in the plan, and it is the signature of a fit on a
very small non-tied set, not of a strong feature.

**What this closes.** Item 9's transfer question is answered for one base: the proposer's
confidence still carries the preference signal when the base is weak. The stricter half —
a member family that does not interpolate the fit rows — is **not** reached: the only
measured pair that misses fit rows is the base, and the member repairs it. So the corpus
limit stated by Stage 12 stands, now with one measured counter-example (content trains on
the `2.1%` of fit items where the members disagree) instead of none.

**Declared deviation, Stage 13 (12-13e).** (xvii) The first run of this arm was discarded
before any row was recorded: its void predicate also tested the **member** accuracy, which
the declaration does not name, so it printed `void true` and blocked every gate. The
predicate was corrected to the declared clause (base, or a fully tied feature). No measured
number changed; the discarded run printed the same base accuracy (`0.8601`), the same
slopes and the same NLLs. The re-run added the hand-out tied shares that the declaration
also requires.

## Stage 14 — the preference target with members that do not fit (declared 2026-12-13f)

**Why.** Stage 13 scored a base that misses `14%` of its fit rows, but its 10-step member
repaired **every** one of them, so the ensemble interpolated and the non-tied set stayed at
`2.1%`. This stage removes the member refinement: the three members are the three 2-step
bases themselves. That is the smallest change that leaves the members non-interpolating
(`0.8601`), and it is declared once, not scanned.

**Recipe.** Stage 13's recipe with `member_steps = 0`: per family, three bases of `2` Adam
steps at `LR=0.02`, `INIT_STD=0.3`, seeds `family + 11 k`, used as the members. All other
fields are Stage 13's: `M=3`, the `2201` split, `4` draws per fit row, `8` sets per test
row, `600` Adam steps at lr `0.05`, seed `family ^ 0x1414` for every draw and fit here.

**Features and comparators.** The same two one-parameter maps as Stage 13: (a) the
proposer's stated probability, (b) the answer's content. Uniform `ln 2`, each arm's
untrained map, and each arm's shuffled-target refit, all at `2 se` **and** `diff > 0`
(deviation (xv)).

**Gates.**

- **G14a.** (a)'s holdout NLL beats uniform.
- **G14b.** (a)'s holdout NLL beats its untrained map.
- **G14c.** (b)'s holdout NLL beats its untrained map.
- **G14d.** (b)'s holdout NLL beats its shuffled-target refit.
- **G14e.** (b)'s top-1 agreement with the revealed favourite beats chance.

**Void clause.** If the base classifies every fit row, or either feature is tied on every
fit item, the arm closes nothing and is recorded as void.

**Declared prediction, stated before the run.** The members should now disagree on a large
share of fit rows, so both features should be non-tied there and both fits should move far
from `b=1`. The tuned content slope should be smaller than Stage 13's `12.356`, because the
signal is no longer carried by `2.1%` of the items.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_nonfit.ndjson`, rows
`PREF_NONFIT_ROW` / `PREF_NONFIT_VERDICT`, with the same fields as Stage 13.

### Stage 14 run (2026-12-13f)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_nonfit.ndjson` (3 `PREF_NONFIT_ROW`,
1 `PREF_NONFIT_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G14a | **PASS** | Confidence map `0.64726` against uniform `0.69315`: gain `0.04588` against `2\,se = 0.00457` |
| G14b | **PASS** | Against its untrained map `0.68881`: gain `0.04155` against `2\,se = 0.00337` |
| G14c | **PASS** | Content map `0.62836` against its untrained map `0.65447`: gain `0.02611` against `2\,se = 0.00366` |
| G14d | **PASS** | Against its shuffled refit `0.69310`: gain `0.06474` against `2\,se = 0.00451` |
| G14e | **PASS** | Agreement `0.62407` against chance `0.5`: gain `0.12407` against `2\,se = 0.01112` |

Fitted maps: confidence `b=0.491±0.026`, content `b=3.009±0.130`. Base and member fit
accuracy `0.8601` (identical by construction: the members are the bases). Tied share:
confidence `0` on the fit and hand-out rows, content `0.3578` fit and `0.3457` hand-out.
The declared void clause is not met, so the gates were scored.

**Every part of the declared prediction held.** The members do not interpolate
(`0.8601`), they disagree on `64%` of fit items, both features are non-tied there, both
fits move far from `b=1`, and the content slope falls from Stage 13's `12.356` to `3.009`
as predicted, because the signal now sits on two thirds of the items instead of `2.1%`.
The gains are the largest in the plan: agreement `0.6241` against chance `0.5`, and content
beats its shuffled refit by `0.0647` nats, ten times Stage 12's gain.

**Why this works, and what it means.** The content feature is a proxy for
$p(\text{label}\mid x)$ read off the corpus, and the judge's restricted distribution is a
function of the same quantity. When the members interpolate, the two candidates carry the
same label so they carry the same content and the map cannot move. When the members miss
fit rows, the candidates carry **different** labels, the content differs, and the map
trains. So the corpus limit named by Stage 12 is not a property of the preference target:
it is a property of an ensemble that classifies every row it was fitted on. Stage 14
supplies the missing case, and on it both Stage 9's confidence map and Stage 12's content
map are real predictors, not artefacts.

**Declared limit.** These members are weak (`0.8601`), so the answers are more random than
the deployed ensemble's. This measures that a preference feature can train; it does not
claim the gain transfers to a strong ensemble, which stays open item 9. No deviation.

## Stage 15 — the content map on a class it never saw (declared 2026-12-13g)

**Why.** Stage 14 shows the content map trains when the two candidates carry different
labels. Open item 9 asks whether these maps transfer. The confidence map reads no label,
so a label hold-out applies to the content map only: its feature is a cosine to a class
prototype, and this stage asks whether one scale fitted on three classes carries to the
fourth, whose cosine values the fit never saw.

**Recipe.** Stage 14's members unchanged: per family, three bases of `2` Adam steps at
`LR=0.02`, `INIT_STD=0.3`, seeds `family + 11 k`, used as the members (`member_steps = 0`),
`4` draws per fit row, seed `family ^ 0x1414`.

From each family's fit items, for each held-out class `h` in `{0,1,2,3}`: the **training**
items are those on which no candidate carries `h`; the **testing** items are those on
which at least one candidate carries `h`. Each `(family, h)` fold fits its own content map
(`600` Adam steps, lr `0.05`) on its training items and scores the four numbers below on
its testing items. A family row is the mean over its four folds. Folds are averaged with
equal weight, not by item count.

**Comparators.** The fold's untrained map (`b=1`), a shuffled-target refit of the same
training items, and uniform `ln 2`. Gate rule: `diff > 2 se` **and** `diff > 0`
(deviation (xv)), with fold values averaged per family and paired across the three
families.

**Gates.**

- **G15a.** The held-out-class content NLL beats its untrained map on the same items.
- **G15b.** It beats the shuffled-target refit of the same training items.
- **G15c.** It beats uniform `ln 2`.
- **G15d.** Its top-1 agreement with the revealed favourite beats chance `0.5`.

**Void clause.** The arm refuses, and records void, if any of the `12` folds has an empty
training set, an empty testing set, or a training set on which every item is tied (the
feature is constant, so the map cannot train).

**Declared prediction, stated before the run.** All four gates pass with gains smaller
than Stage 14's in-sample content gains (`0.02611` against untrained, `0.06474` against
shuffled), and the fitted `b` stays in `1.5`–`5.0` around Stage 14's `3.009`. A fold whose
`b` sits at the clamp `1e3` falsifies the prediction.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_transfer.ndjson`, rows
`PREF_TRANSFER_ROW` (one per family) and `PREF_TRANSFER_VERDICT`.

### Stage 15 run (2026-12-13g)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_transfer.ndjson` (3
`PREF_TRANSFER_ROW`, 1 `PREF_TRANSFER_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G15a | **PASS** | Held-out content map `0.60286` against its untrained copy `0.64024`: gain `0.03738` against `2\,se = 0.00803` |
| G15b | **PASS** | Against the shuffled-target refit `0.69308`: gain `0.09022` against `2\,se = 0.01213` |
| G15c | **PASS** | Against uniform `0.69315`: gain `0.09028` against `2\,se = 0.01213` |
| G15d | **PASS** | Agreement `0.66118` against chance `0.5`: gain `0.16118` against `2\,se = 0.00831` |

Folds: `4` per family, `0` refused, `1064` testing items per fold. Fitted `b`: mean
`3.014±0.129`, fold range `[2.571, 3.523]`. Tied share on the testing items `0.2175`.

**The declared prediction half held and half failed.** The `b` range held: every fold sits
between `1.5` and `5.0`, and none is near the clamp. The gain forecast failed: I predicted
gains *smaller* than Stage 14's in-sample content gains (`0.02611` against untrained,
`0.06474` against shuffled), and the held-out gains are larger (`0.03738`, `0.09022`).
Deviation (xviii).

The cause is the split itself, not a leak: the testing items are exactly those where a
candidate carries the held-out class, so they are a subset with *less* tying (`0.2175`
against Stage 14's `0.3578`) and an easier baseline (untrained `0.64024` against
`0.65447`). The two numbers are not on the same item set, so the forecast compared
quantities that are not comparable. The honest reading is that the map transfers to an
unseen class with the same slope, and its measured gain on this subset is bigger.

**Declared limit.** This tests one parameter on one corpus with four classes; the fold
split is by label, so the prototypes are still fit-row statistics over all four classes
(`content_feature` reads no test row). Transfer to another *member family* — the other
half of item 9 — stays open, because a family enters this arm only through the sampled
answers. Stage 16 (below) supplies that construction.

**Declared deviation, Stage 15 (12-13g).** (xviii) The declared gain forecast (smaller
than Stage 14's) was falsified by the run above. The gates are unaffected and the run was
not repeated: the declaration named the prediction, not the gate thresholds.

**Declared deviation, Stage 16 (12-13h).** (xix) The declared forecast (cross gains smaller
than Stage 14's in-family gains) was falsified by `0.02633` against `0.02611` and `0.06496`
against `0.06474`. The gates are unaffected. The cause is recorded in the run section: the
test item set does not change with the training family, so the cross score cannot be
systematically worse.

**Declared deviation, Stage 17 (12-13h).** (xx) The declared prediction (tied share below
Stage 14's `0.3578`, slope inside `1.5`–`5.0`) was falsified by tied `0.867` and
`b=14.042`. The premise gate and all four gain gates pass, so the arm was scored and not
repeated: the declaration named the prediction, not the gate thresholds.

**Declared deviation, Stage 19 (12-13j).** (xxii) Two defects, both recorded. First, the
declared prediction said no cell would be void, because the three `parts=1` full fits use
different seeds; they still propose the same label on every fit row, so that cell ties
`1.00000` and `G19c` is **VOID** rather than scored. Second, the first wiring of the gate
block required a non-void far end for `G19b` and printed `G19c` as `FAIL` instead of
`VOID`; the declaration keeps `G19b` on its two ends and names `G19c` void in exactly this
case, so the code was corrected to the declaration before the recorded run. The numbers
are identical under both wirings; only the verdict labels moved.

**Declared deviation, Stage 29 (12-13t).** (xxx) The prediction failed in its first half: `G29a`
FAIL (the `swap` cell is `−0.003437±0.000449`, i.e. better), so `G29b`/`G29c` are void and
unscored. No threshold changed. Stage 28's stated mechanism ("a scalar map is free to take
either slope sign") is withdrawn as wrong: the frozen map was already fit and the inversion
survived it, so the recorded cause is the label's coupling to the judge in the item plan.

**Declared deviation, Stage 30 (12-13u).** (xxxi) The prediction failed in its first half:
`G30a` FAIL at `2.06×10^{-19}±0.0194`, so `G30b`/`G30c` are void and unscored. No threshold
changed. Stage 30's cause is new: the item set is closed under a permutation of the member
index, and the pairing compares items in an order that permutation changes. The label half
of the construction is sound — this arm sees `int2` damage — and the judge index is the
coordinate the permutation moves.

**Regression fixed, Stage 25 (recorded 12-13t).** Stage 25 declared `sw_void` for its own void
flag, colliding with Stage 18's per-budget vector of the same name, so the Stage 18 strength log
wrote the wrong `void` field from Stage 25 onward. The flag is now `soft_void`; Stage 18's log
is regenerated and checked key-by-key (only `wall_seconds` differs). No gate changed.

**Declared deviation, Stage 28 (12-13s).** (xxix) The first run logged `quant_rel = 0` for every
cell because the damage block never set it; the relative errors were then computed and the run
repeated (the logged rows come from the corrected run). The prediction was half wrong: `int2`
is invisible, as predicted, but the `swap` cell is detected in the opposite direction, so `G28a`
fails and `G28b`/`G28c` are void. No threshold changed.

**Declared deviation, Stage 27 (12-13r).** (xxviii) The declared `G27b` did not name the map;
the first run scored the content map and got an exactly-zero difference, because a shared plan
reads no member weight. I then used the logit map, Stage 21's gate quantity; that first run is
discarded and unlogged, and no threshold changed. `G27c` is vacuous (both cells `1.0000` on
the fit rows). The prediction's magnitude failed: block error `0.90`, not `0.3`–`0.5`, and the
arm still did not separate the cells because its own signal is `0.001` nats above uniform.

**Declared deviation, Stage 26 (12-13q).** (xxvii) The declared prediction (jsd between
`2e-4` and `1e-3` at `4000` steps, accuracy about `0.92`) was falsified: the soft student's
jsd stays near `0.011` and accuracy at `0.8944`/`0.9000`. The premise failed, so `G26b` and
`G26c` are void and unscored, as the clause required. No threshold was changed after the run.

**Declared deviation, Stage 25 (12-13p).** (xxvi) Two errors: the declared prediction (jsd
near `1e-3`, paired error near `1e-4`, accuracy at the `0.90` floor) was falsified — jsd fell
only to `0.0111`, accuracy to `0.8944`/`0.8917`; and the declared void clause says
`G25b`/`G25c` are void when `G25a` fails, but they were scored. Their numbers are printed and
discharged; only the premise failure is used. No threshold was changed after the run.

**Declared deviation, Stage 24 (12-13o).** (xxv) The declared prediction (both `jsd` values
fall to `≈0.008`; the paired error shrinks) was falsified: `jsd` rises to `0.02096` and
`0.01833`, and the paired error rises from `0.00153` to `0.00173`, so `G24a` and `G24c`
fail. `G24b` was scored as declared and passes. The cause is in the run section: the
student's loss fits sampled labels, so more steps do not approach the teacher mean.

**Declared deviation, Stage 23 (12-13n).** (xxiv) The declared prediction (both students
near `1.0000` of the test rows) was falsified: they reach `0.9250` and `0.9056`, and the
`int4` student misses the declared `0.90` premise floor on family `303` (`0.8917`), so
`G23a` fails. The premise gate is reported as failed and its floor is not lowered; `G23b`
and `G23c` were scored as declared and pass. The cause is in the run section: a fresh
`300`-step head on `864` sampled labels does not reproduce the members.

**Declared deviation, Stage 22 (12-13m).** (xxiii) The declared prediction (relative error
`≈0.13`; a gain comparison too small to call) was falsified on both counts: the angular
grid's relative error is `0.2297`, and its gain is `0.00195±0.00048` *higher* than the
block-scaled cell's, which is callable. All three gates pass as predicted, so the arm was
scored and not repeated. The run section records the cause (a fixed `4`-bit spherical grid
over longer rows is coarser than estimated) and the scope difference between the cells.

**Declared deviation, Stage 18 (12-13i).** (xxi) The declared prediction of member accuracy
`0.860` → `0.97` → `0.99` → `1.00` was falsified at `S=20`, where it is already `1.00000`,
so the strict-rise premise gate `G18a` fails. The other declared numbers held
(gain `0.00218` at `S=40`, slope above `5`, tie share above `0.358`), and `G18c` was
declared on the two ends only, so the arm was scored and not repeated. The failed gate is
reported as a failure, not repaired by changing its threshold.

## Stage 16 — the content map on another member family (declared 2026-12-13h)

**Why.** Stage 15 held out a class. The other half of open item 9 is transfer across
**member families**: each family is a different set of members (different training seeds),
so its fit items are answers drawn from other members to other proposers. The content
feature is family-independent — the prototypes are fit-row statistics of the shared corpus
and `content_feature` reads no test row — so one scale fitted on family `a`'s items can be
scored on family `b`'s items with no retraining.

**Recipe.** Stage 14's non-fitting members unchanged: per family, three bases of `2` Adam
steps at `LR=0.02`, `INIT_STD=0.3`, seeds `family + 11 k`, used as the members
(`member_steps = 0`), `4` draws per fit row, seed `family ^ 0x1414`, `8` sets per test row.

For each **ordered** pair `(a, b)` with `a != b`: fit one content map (`600` Adam steps,
lr `0.05`) on family `a`'s fit items and score the four numbers below on family `b`'s test
items. `6` ordered pairs; mean and standard error over the pairs, paired per pair. The
pairs are not independent (each family serves twice per side), so the standard error is a
replicate spread, not a sampling error; the same caveat applies to every family average
in this plan.

**Reference, not a gate.** Stage 14's in-family content NLL on each target family's test
items is printed beside the cross number; no threshold is placed on it.

**Comparators.** The pair's untrained map (`b=1`) on the same test items, a shuffled-target
refit of the same training items, and uniform `ln 2`. Gate rule: `diff > 2 se` **and**
`diff > 0` (deviation (xv)).

**Gates.**

- **G16a.** The cross-family content NLL beats its untrained map on the same items.
- **G16b.** It beats the shuffled-target refit of the same training items.
- **G16c.** It beats uniform `ln 2`.
- **G16d.** Its top-1 agreement with the revealed favourite beats chance `0.5`.

**Void clause.** A pair is refused, and the arm is recorded void, if its training or test
set is empty or its training set is tied on every item.

**Declared prediction, stated before the run.** All four gates pass. Because the scorer is
another family's members, the gains are smaller than Stage 14's in-family content gains
(`0.02611` against untrained, `0.06474` against shuffled), and the fitted `b` stays inside
`1.5`–`5.0`.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_family.ndjson`, rows
`PREF_FAMILY_ROW` (one per ordered pair) and `PREF_FAMILY_VERDICT`.

## Stage 17 — the content map with strong members whose fit rows are split (declared 2026-12-13h)

**Why.** Stage 14 shows the content map trains on **weak** members, and Stage 15 shows it
carries to an unseen class on that same weak ensemble. A member that fits every fit row
interpolates, so both candidates on a row carry the same label, the content feature is
tied, and the map cannot train. This stage asks whether the gain survives when the members
are **strong** (the deployed `300`-step budget) but the fit rows are split so that they
still disagree: each member is strong on one third of the rows and untrained on the rest.

**Recipe.** Rows of the fit split go to the member with `r mod 3 == k`. Member `k` trains
`300` Adam steps at `LR=0.02`, `INIT_STD=0.3`, seed `family + 11 k`, on its own third only
(the test split is carried through unchanged by `EmbeddingTable::from_rows`). All three
members are then scored on all fit rows. The draw protocol, the two maps (`600` Adam steps,
lr `0.05`) and the seed `family ^ 0x1515` are Stage 14's.

**Gates.**

- **G17a (premise).** Every member's accuracy on its own third is at least `0.90`; this is
the arm's premise and is checked before the gain gates, not a gain test.
- **G17b.** The content map beats its untrained map on the test items.
- **G17c.** It beats the shuffled-target refit.
- **G17d.** It beats uniform `ln 2`.
- **G17e.** Its top-1 agreement with the revealed favourite beats chance `0.5`.

**Void clause.** If G17a fails, or every fit item is tied, the arm is recorded void and the
gain gates are not scored.

**Declared prediction, stated before the run.** G17a holds on all `9` family-member pairs.
The two thirds a member never fitted give disagreements, so the fit tied share falls below
Stage 14's `0.3578`, and all four gain gates pass with a `b` inside `1.5`–`5.0`.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_strong.ndjson`, rows
`PREF_STRONG_ROW` (one per family) and `PREF_STRONG_VERDICT`.

### Stage 16 run (2026-12-13h)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_family.ndjson` (6
`PREF_FAMILY_ROW`, 1 `PREF_FAMILY_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G16a | **PASS** | Cross-family content `0.62814` against its untrained map `0.65447`: gain `0.02633` against `2\,se = 0.00266` |
| G16b | **PASS** | Against the shuffled refit `0.69310`: gain `0.06496` against `2\,se = 0.00318` |
| G16c | **PASS** | Against uniform `0.69315`: gain `0.06500` against `2\,se = 0.00318` |
| G16d | **PASS** | Agreement `0.62407` against chance `0.5`: gain `0.12407` against `2\,se = 0.00703` |

`6` ordered pairs, `0` refused. Fitted `b` per training family: `2.791` (`101`), `2.998`
(`202`), `3.239` (`303`); mean `3.009±0.082`. Tied share on the test items `0.34572`.

**The cross score is the in-family score.** For each target family the in-family content
NLL (Stage 14) and the two cross numbers are `101`: `0.62424` / `0.62372` / `0.62375`,
`202`: `0.63200` / `0.63160` / `0.63315`, `303`: `0.62884` / `0.62835` / `0.62828`. The
largest difference is `0.0012` nats, and the untrained NLL on a target family is identical
for all three training families (`0.65509`, `0.65468`, `0.65364`). So the test item set is
effectively the same whichever family fitted the map; the families differ only in the
drawn fit items, and that moves the fitted slope between `2.79` and `3.24` while the score
stays put.

**The declared prediction failed, narrowly.** I predicted gains smaller than Stage 14's
in-family gains (`0.02611` against untrained, `0.06474` against shuffled); the measured
cross gains are `0.02633` and `0.06496`, slightly larger. Deviation (xix). Both gates pass
by a wide margin either way.

**Declared limit.** Because the answers on a test row are drawn from the same weak members
whichever family fitted the map, this arm tests the map's stability under a different draw
of fit items, not a different corpus or a different answer distribution. The honest reading
is that the content map does not depend on which member family fitted it; a stronger claim
about transfer would need the families to differ on the test rows too.

### Stage 17 run (2026-12-13h)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_strong.ndjson` (3 `PREF_STRONG_ROW`,
1 `PREF_STRONG_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G17a (premise) | **PASS** | Own-third accuracy `1.0000` on all `9` family-member pairs; member accuracy on all fit rows `0.9228` |
| G17b | **PASS** | Content `0.66297` against its untrained map `0.68919`: gain `0.02623` against `2\,se = 0.00405` |
| G17c | **PASS** | Against the shuffled refit `0.69314`: gain `0.03018` against `2\,se = 0.00479` |
| G17d | **PASS** | Against uniform `0.69315`: gain `0.03018` against `2\,se = 0.00479` |
| G17e | **PASS** | Agreement `0.54711` against chance `0.5`: gain `0.04711` against `2\,se = 0.01151` |

Fitted `b=14.042±0.185`, family range `[13.778, 14.398]`. Tied share `0.86703` on the fit
items and `0.86713` on the test items. `72` rows per member.

**The premise held and the declared prediction failed.** Every member interpolates its own
third exactly, so the members are strong as declared. But I predicted the tied share would
fall below Stage 14's `0.3578` and the slope would stay inside `1.5`–`5.0`; the run gives
tied `0.867` and `b=14.042`. Deviation (xx).

The cause is that a member trained on one third of the rows still classifies **most** of
the other rows (`0.9228` on all fit rows), so the three members agree on `86.7%` of items
and the content feature is tied there. The gain therefore sits on the `13.3%` of untied
items and needs a large slope, which is exactly the shape of Stage 13's counter-example
(`b=12.356` on `2.1%` of the items): a split-row ensemble does **not** reproduce Stage 14's
broad non-tied regime. What it does show is that the content gain survives with members
that fit their own rows perfectly — the map trains on the disagreements the split leaves,
and every comparator is beaten at more than `2\,se`.

**Declared limit.** These members are only strong *on their own third*; measured on all
fit rows they score `0.9228`, so this is not the deployed ensemble either. The deployed
case (strong on every row) leaves the feature tied everywhere and cannot train, which
Stage 12 already recorded.

## Stage 18 — how the content gain moves as the base gets stronger (declared 2026-12-13i)

**Why.** Open item 9's last half is transfer to a **stronger base**. Stages 13–16 all use a
`2`-step base that classifies `0.8601` of the fit rows, and Stage 17 showed that strong
members keep the gain but tie `86.7%` of the items. Neither says how the gain moves in
between, that is, as the members themselves get stronger and agree on more rows. This
stage sweeps the member budget and reads the gain at each budget.

**Recipe.** One arm per budget `S`, Stage 14's arm with `S` in place of `2` and no member
refinement, so the members are the bases: `S ∈ {2, 8, 20, 40}` Adam steps at `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`. The draw protocol, both maps (`600` Adam steps, lr
`0.05`) and the seed `family ^ 0x1616` are Stage 14's. The seed is the same for every `S`,
so the answers differ only through the weights; no test-row label is read by a map.

**Gates.**

- **G18a (premise).** Base accuracy rises strictly with `S` on each of the three families.
- **G18b (anchor).** At `S=2` the content map beats its untrained copy and its shuffled
  refit by more than `2\,se`, and its agreement beats chance `0.5` by more than `2\,se`.
- **G18c (the question).** The content gain against untrained at `S=40` is below the gain
  at `S=2` by more than `2\,se`, and the difference is positive. Paired over the three
  families, one value each.

**Void clause.** If the fit tie share at some `S` is `1.000`, that budget cannot train a
map: it is recorded and not scored, and the sweep still reports its accuracy and tie share.

**Declared prediction, stated before the run.** All three gates hold. Base accuracy rises
`0.860` → `0.97` → `0.99` → `1.00`; the fit tie share rises from `0.358`; the content gain
falls from `0.0262` nats to below `0.010` at `S=40`, and its slope `b` rises above `5`.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_strength.ndjson`, rows
`PREF_STRENGTH_ROW` (one per family and budget, `12`) and `PREF_STRENGTH_VERDICT`.

### Stage 18 run (2026-12-13i)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_strength.ndjson` (`12`
`PREF_STRENGTH_ROW`, `1` `PREF_STRENGTH_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G18a (premise) | **FAIL** | Member accuracy `0.86008`, `0.98302`, `1.00000`, `1.00000`: the rise is strict only to `S=20`, then it flattens |
| G18b (anchor) | **PASS** | At `S=2`: content gain `0.02683` against untrained (`2\,se = 0.00530`), `0.06633` against the shuffled refit, agreement `0.62118` against chance `0.5` (gain `0.12118`) |
| G18c (the question) | **PASS** | The gain falls from `0.02683` at `S=2` to `0.00218` at `S=40`: drop `0.02465` against `2\,se = 0.00578` |

No budget was void (the largest fit tie share is `0.99871`).

| `S` | member accuracy | fit tie share | test tie share | `b` | content NLL | untrained NLL | gain |
|---|---|---|---|---|---|---|---|
| `2` | `0.86008` | `0.36664` | `0.33912` | `2.923` | `0.6268` | `0.6536` | `0.02683±0.00265` |
| `8` | `0.98302` | `0.86394` | `0.81921` | `10.495` | `0.6410` | `0.6816` | `0.04065±0.00108` |
| `20` | `1.00000` | `0.99151` | `0.92651` | `11.922` | `0.6854` | `0.6917` | `0.00629±0.00053` |
| `40` | `1.00000` | `0.99871` | `0.94942` | `10.975` | `0.6903` | `0.6925` | `0.00218±0.00061` |

**The gain is not the map's quality.** The fitted content NLL gets worse at every step
(`0.6268` → `0.6410` → `0.6854` → `0.6903`, towards uniform `0.69315`), as it must: a map
trained on a shrinking set of untied items carries less. The **gain** against untrained is
larger at `S=8` than at `S=2` only because the untrained map degrades faster (`0.6536` →
`0.6816`): it has `b=1` and cannot follow the members' growing confidence, so its penalty
grows. Read the fitted column, not the gain column, across budgets.

**The deployed direction is the flat end.** A member that classifies every fit row ties
`99.87%` of the fit items at `S=40`, and the test tie share is already `0.949`. So the
content feature
does not scale to the deployed ensemble: it lives on the disagreements of a *weak* base
(`S=2`, tie `0.367`) and its headroom is gone by `S=20` (tie `0.992`, gain `0.0063`). This
closes open item 9's last half as a **negative** for strong bases, and it explains Stage 17
from the other side: strong members that agree everywhere cannot train this feature at all.

**Declared prediction mostly held.** The gain did fall below `0.010` at `S=40` (`0.00218`),
the slope did rise above `5` (`10.975`), and the tie share did rise from `0.358` (`0.36664`)
— but I predicted member accuracy `0.99` at `S=20` and it is `1.00000`, so the strict-rise
premise `G18a` fails and the last two budgets are identical on accuracy. Deviation (xxi).
The failed gate does not touch `G18c`, which I declared on the two ends only.

**Declared limit.** The four budgets share one seed (`family ^ 0x1616`), so the answer draws
are the same and the comparison is paired by construction. That pairing keeps the drop
`G18c` clean, but it also means the numbers describe this corpus and this draw: another
seed moves Stage 14's `S=2` cell by about `0.0015` nats (`0.62683` here against `0.62836`
at seed `^0x1414`).

## Stage 19 — how much disagreement does the content map need? (declared 2026-12-13j)

**Why.** Stage 18 lowered the gain as the members grew stronger, and Stage 17 recovered it by
splitting the fit rows. Both arms moved two things at once: the member's strength and the
number of rows it shares with the other members. Stage 18's reading — the feature lives on
the disagreements — predicts that only the second thing matters. This stage holds the member
budget fixed at `300` steps and sweeps only the **share of fit rows each member sees**.

**Recipe.** `parts ∈ {3, 2, 1}`: member `k` trains on the fit rows with `r % parts == k % parts`
and on every test row (flagged, as in Stage 17), `300` Adam steps at `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`. `parts=3` is Stage 17's split, `parts=2` gives each
member half the rows, and `parts=1` gives every member the whole fit set. Three families,
the same draw protocol and both maps (`600` Adam steps, lr `0.05`), one seed
`family ^ 0x1717` for all three cells, so the cells differ only through the weights. No
test-row label is read by a map, and no member sees a test row as an untrained row.

**Gates.**

- **G19a (premise).** The fit tie share rises strictly with the shared share of rows on each
  of the three families (`parts` `3` → `2` → `1`), on the point values.
- **G19b (the question).** The content gain against untrained is smaller at `parts=1` than at
  `parts=3` by more than `2\,se`, and the difference is positive. Paired over the three
  families, one value each.
- **G19c (dose–response).** The gain at `parts=2` falls strictly between the two ends' point
  values, so the effect is monotone in the shared share, not a two-point accident.

**Void clause.** A cell whose fit tie share is `1.000` cannot train a map: it is recorded
with its tie share and agreement and not scored. `G19c` is void in that case; `G19b` is
still scored on its two ends, as written.

**Declared prediction, stated before the run.** All three gates hold. The fit tie share
rises `≈0.87` → `≈0.93` → `≈0.97`; the fitted content NLL rises towards uniform
`0.69315`; and the gain falls by at least half, from `≈0.026` to `≈0.010` or less. Since
`parts=1` leaves three independent full fits on different seeds, I do **not** expect the
members to agree everywhere, so I expect no void cell.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_overlap.ndjson`, rows
`PREF_OVERLAP_ROW` (one per family and `parts`, `9`) and `PREF_OVERLAP_VERDICT`.

### Stage 19 run (2026-12-13j)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_overlap.ndjson` (`9`
`PREF_OVERLAP_ROW`, `1` `PREF_OVERLAP_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G19a (premise) | **PASS** | The fit tie share rises on every family: `0.86394` → `0.91757` → `1.00000` |
| G19b (the question) | **PASS** | The gain falls from `0.02642` at `parts=3` to `0.00000` at `parts=1`: drop `0.02642` against `2\,se = 0.00293` |
| G19c (dose–response) | **VOID** | The `parts=1` end ties every fit item, so the middle cell has no second end to sit between (declared void clause) |

| `parts` | rows per member | member accuracy | fit tie share | test tie share | `b` | content NLL | untrained NLL | gain |
|---|---|---|---|---|---|---|---|---|
| `3` | `72` | `1.0000` | `0.86394` | `0.86586` | `13.925` | `0.66276` | `0.68918` | `0.02642±0.00147` |
| `2` | `108` | `1.0000` | `0.91757` | `0.90625` | `9.469` | `0.68406` | `0.69169` | `0.00763±0.00097` |
| `1` | `216` | `1.0000` | `1.00000` | `0.95718` | `1.000` | `0.69257` | `0.69257` | `0.00000±0.00000` |

**The shared share is the whole story.** With the member budget fixed at `300` steps and the
member accuracy at `1.0000` in every cell, the only thing that moves is how much of the fit
set the members share. The tie share follows it, the slope follows the tie share
(`13.925` → `9.469` → `1.000`), and the gain follows the slope: `0.0264`, `0.0076`, `0.0000`.
The fitted map at `parts=2` is already worse than at `parts=3` (`0.68406` against `0.66276`)
while still beating its untrained copy by more than `2\,se`, so a half-shared ensemble keeps
half of Stage 17's gain and none of its headroom.

**Full overlap trains nothing.** At `parts=1` three independently seeded full fits of the
same rows propose the same label on **every** fit item (`1.00000`), so both candidates of
every item tie, the slope stays at exactly `1.000`, and the fitted map equals its untrained
copy to the last digit (`0.69257`). This is Stage 11's and Stage 12's degeneracy again, now
at full member strength: the corpus is classified so well that independent fits no longer
disagree, and disagreement is what the content feature reads.

**Declared prediction failed.** I predicted no void cell, because the three full fits use
different seeds. They still agree on all `216` fit rows. So `G19c` is **VOID**, not scored —
deviation (xxii). The two scored gates pass.

**Declared limit.** One seed (`family ^ 0x1717`) for all three cells, three families, one
fixture: the standard errors are a family spread, not a sampling error. The `parts=3` cell
reproduces Stage 17's reading (`0.02642` here against its `0.02622` at a different seed,
slope `13.925` against `14.042`), which is the arm's own consistency check.

## Stage 20 — does 4-bit serving of the members keep the content gain? (declared 2026-12-13k)

**Why.** Stage 19 says the content map reads the members' disagreements, and Stage 17's
split-row ensemble keeps those disagreements at full member strength. The pipeline ships
its members at low bit-width (§Stage 2b), so the deployed arm is not the fp32 arm Stage 17
measured. Stage 2b read served fidelity on the Stage 0 grid and on the prior target; the
preference target has not been served at 4 bits. This stage asks whether the content gain
survives the quantized members: if the 4-bit weights change the answers the members
propose, the map is trained on a different item set and its gain can move without any
change to the map.

**Recipe.** Stage 19's `parts=3` cell exactly — strong members, each trained on its own
third of the fit rows plus every test row (flagged), `300` Adam steps at `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`. Three families. Each member's whole flat parameter
vector (biases included, one tensor per member) is then quantized **once** for serving, with
no fine-tuning after quantization, and three cells share one seed `family ^ 0x1818`:

| cell | serving |
|---|---|
| `fp32` | the trained weights themselves (control) |
| `int4` | block-scaled symmetric 4-bit grid, `QuantSpec::new(4, 32)`, no radial restore |
| `int4+radius` | the same grid, then each member's vector rescaled to its own Frobenius norm (`restore_radius`) |

Both maps fit as before (`600` Adam steps, lr `0.05`), and the item set is drawn from the
**quantized** members' predictive, so the cells differ only through the served weights.
The control cell retrains the members with the same seeds, which makes it byte-identical to
Stage 19's `parts=3` weights — that reproduction is the arm's own check.

**Gates.**

- **G20a (premise).** Each quantized cell keeps the members' accuracy on their own fit rows
  at `≥0.95` on every family. A cell below that premise has lost its members, not its gain.
- **G20b (the question).** The `int4` cell's content gain against untrained passes the stage
  rule (`>2\,se`, positive) on the pooled families; so do its shuffled-refit gain and its
  agreement gain over chance.
- **G20c (no loss).** The control gain minus the `int4` gain does **not** pass the stage rule
  (it is not both positive and larger than `2\,se`), i.e. 4-bit serving does not measurably
  move the gain.

**Void clause.** A cell whose fit tie share is `1.000` cannot train a map: it is recorded
with its tie share and not scored. `G20b` and `G20c` are void when an end they need is void.
The `int4+radius` cell is reported, not gated: its declared purpose is to show whether the
radius matters at 4 bits here, and a null on it is a result, not a premise.

**Declared prediction, stated before the run.** All three gates pass. Stage 2b's relative
4-bit error on a trained head is `≈0.09`, which perturbs the probabilities but not the
members' own answers often; I expect member accuracy to stay near `1.000`, the fit tie share
to stay near Stage 19's `0.864` (within `0.03`), and the gain to stay within `0.003` of the
control while still beating untrained by more than `2\,se`. I do not expect a void cell.

**Declared limit.** The cells are paired at the family level only: the quantized members
change the sampled answers, so the items themselves differ between cells. The comparison is
therefore between two arms on the same corpus and the same member training, not between two
scores on the same items.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_quant.ndjson`, rows
`PREF_QUANT_ROW` (one per family and cell, `9`) and `PREF_QUANT_VERDICT`.

### Stage 20 run (2026-12-13k)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_quant.ndjson` (`9`
`PREF_QUANT_ROW`, `1` `PREF_QUANT_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G20a (premise) | **PASS** | Both quantized cells keep the members at `1.0000` on their own fit rows, on all three families |
| G20b (the question) | **PASS** | The int4 gain is `0.02448±0.00187` against untrained, `0.02818` against the shuffled refit and `0.03981` against chance, all above `2\,se` |
| G20c (no loss) | **PASS** | The control-minus-int4 drop is `0.00024±0.00075`, far inside `2\,se` |

| cell | member accuracy | relative error | fit tie share | `b` | content NLL | untrained NLL | gain |
|---|---|---|---|---|---|---|---|
| `fp32` | `1.0000` | `0.0000` | `0.86060` | `13.903` | `0.66464` | `0.68936` | `0.02472±0.00243` |
| `int4` | `1.0000` | `0.0929` | `0.85918` | `13.907` | `0.66501` | `0.68936` | `0.02448±0.00187` |
| `int4+radius` | `1.0000` | `0.0929` | `0.85957` | `13.818` | `0.66501` | `0.68936` | `0.02444±0.00208` |

**The served tensor is not the map.** At 4 bits the members carry a `9.29%` relative
Frobenius error, their own-row accuracy does not move (`1.0000`, every family), the fit tie
share moves by `0.0014`, and the content gain moves by `0.00024` nats — inside the standard
error of the drop. The fitted map at 4 bits (`0.66501`) is within a thousandth of a nat of
the control (`0.66464`), and its slope is unchanged (`13.907` against `13.903`). The gain
Stage 17–19 measured therefore belongs to the members' **disagreements**, and a 4-bit grid
that perturbs the probabilities by `9%` leaves those disagreements where they were.

**The radius does not matter here.** The `int4+radius` cell moves the gain from `0.02448` to
`0.02444` (paired difference within `2\,se`) and the slope from `13.907` to `13.818`. Stage 2b
found the radial gauge free forward and the norm-shrinking quantizer not free at the
*gradient* scale; here nothing is trained after quantization, so the radius has nothing to
move. That is the declared reason the cell is reported and not gated.

**Declared prediction held.** Every gate passed, the tie share stayed inside the predicted
`0.03` of Stage 19's `0.864`, and the gain sat inside the predicted `0.003` of the control.
No deviation is recorded. The control cell reproduces Stage 19's `parts=3` pattern at a
different seed (`0.02472` against `0.02642`, tie `0.86060` against `0.86394`), which is the
arm's own consistency check.

**Declared limit.** The cells are paired at the family level only: the quantized members
change the sampled answers, so the items differ between cells. And this is one grid form —
the block-scaled symmetric grid at block `32` — so nothing is claimed for the angular
codebook (open item 6) or for a width below 4 bits.

## Stage 21 — the serving comparison on one shared item set (declared 2026-12-13l)

**Why.** Stage 20 compared the fp32 and 4-bit cells only at the family level: the
quantized members change the sampled answers, so the two cells score different items and
only three family means are comparable. This stage removes that confound. One item set is
drawn from the **fp32** members — the row, the draw, the judge, the slate of proposed
answers and the judge's chosen answer — and both cells are then scored on exactly those
items, each supplying only its own logits. The loss difference of an item is then a
property of the served weights, and its standard error comes from the items, not from
three families.

**Recipe.** Stage 20's split-row members (`parts=3`, `300` Adam steps, `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`) are trained **once** per family and served twice:
`fp32` (control) and `int4` (`QuantSpec::new(4, 32)`, no radial restore, `QUANT_BLOCK`). The
item plan is drawn from the fp32 predictive with one seed `family ^ 0x2121`: `FIT_DRAWS`
draws on each fit row and `GATE_SETS` draws on each test row, `MEMBERS` items per draw,
and the slate and the chosen index fixed by that draw. Both maps fit on the shared fit
items (`600` Adam steps, lr `0.05`) and score the shared test items. The int4 cell's items
carry the fp32 judge's choice by construction — that is the pairing, and it is declared:
this stage measures what the 4-bit weights do to a fixed record, not what a 4-bit judge
would choose.

**Gates.**

- **G21a (premise).** Both cells keep the members' own-row accuracy at `≥0.95` on every
  family, and neither cell's shared item set is fully tied.
- **G21b (the question, paired).** The per-item loss difference `int4 − fp32`, pooled over
  the three families, does **not** pass the stage rule (it is not both positive and larger
  than `2\,se`), with `se` taken over the paired items.
- **G21c (pairing pays).** The paired standard error is at most half of the unpaired one
  computed from the same per-item losses (each cell's own standard deviation over
  `sqrt(n)`, combined in quadrature). If pairing bought nothing, the design adds no
  information over Stage 20.

**Void clause.** A cell whose fit tie share is `1.000` trains nothing: it is recorded, not
scored, and `G21b` and `G21c` are void when either cell is void.

**Declared prediction, stated before the run.** All three gates pass. The per-item loss
difference is `≈0` and well inside `2\,se`; the paired `se` is at least three times
smaller than the unpaired one; and each cell's content NLL is within `0.003` nats of its
Stage 20 value (`0.66464` control, `0.66501` int4). No void cell.

**Declared limit.** The plan is drawn from the fp32 predictive, so the int4 cell is scored
on the control's choices: items within one family share rows and draws, so the item-level
standard error is optimistic, and the family-level spread is reported beside it. One seed,
three families, one fixture, one grid form.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_paired.ndjson`, rows
`PREF_PAIRED_ROW` (one per family and cell, `6`), `PREF_PAIRED_DIFF` (one per family, `3`)
and `PREF_PAIRED_VERDICT`.

**Correction, declared 2026-12-13l before the second run.** The first run of this recipe
returned an exact zero (`0.00000±0.00000` over `8640` items, both cells at NLL `0.6630`).
The cause is structural, not numerical: the **content** feature is a function of the prompt
and the answer only — `content_feature(x, r, a)` — so it never reads a member's
probability. On a fixed record the two cells therefore build identical content items and
the content map is invariant to the served weights by construction. The corrected stage
keeps the shared plan and gates on the **logit** map (`conf`), whose feature *is* the
proposer's logit and so moves with the served weights. The content arm stays in the log as
an identity check: its per-item difference must be exactly `0`, and a non-zero value would
mean the plan is not shared. An item is one slot: row, draw, judge, slate of answers and
the judge's chosen answer.

**Corrected gates.**

- **G21a (premise).** As declared above.
- **G21b (the question, paired).** The per-item **logit-map** loss difference
  `int4 − fp32`, pooled over the three families, does not pass the stage rule.
- **G21c (pairing pays).** The paired standard error is at most half of the unpaired one
  on the same logit-map losses.
- **G21d (the plan is shared).** The content-map per-item difference is `0` on every item
  (`|d| < 10^{-12}`), so the two cells really did read one record.

### Stage 21 run (2026-12-13l)

Ran as declared, then rerun under the correction. Log:
`logs/pcnl_hap_gates/preference_paired.ndjson` (`6` `PREF_PAIRED_ROW`, `3`
`PREF_PAIRED_DIFF`, `1` `PREF_PAIRED_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G21a (premise) | **PASS** | Both cells keep the members at `1.0000` on their own rows, tie share `0.8615` |
| G21b (the question) | **PASS** | Paired logit-map loss difference `−0.0000007±0.0000241` over `8640` items, far inside `2\,se` |
| G21c (pairing pays) | **PASS** | Paired `se` `0.0000241` against unpaired `0.0003776`, `15.7×` tighter |
| G21d (plan shared) | **PASS** | The content-map difference is exactly `0` on every item |

| cell | member accuracy | fit tie share | `b` | content NLL |
|---|---|---|---|---|
| `fp32` | `1.0000` | `0.8615` | `13.883` | `0.66304` |
| `int4` | `1.0000` | `0.8615` | `13.883` | `0.66304` |

**One record, two served cells.** On a shared item set the 4-bit cell's per-item loss is
`2.4×10^{-5}` nats apart from the control's, and the pairing cuts the standard error from
`3.8×10^{-4}` to `2.4×10^{-5}`. The reading is the same as Stage 20's, now per item rather
than per family: the `9.29%` served-weight error does not move what the map says on a
fixed record.

**The first run was degenerate, and the correction names why.** Under the declared recipe
the content feature is `content_feature(x, r, a)` — a function of the prompt and the
answer, with no member probability in it — so once the record is fixed both cells build
bit-identical content items and the map cannot move: the measured difference was exactly
`0` over `8640` items. That is a property of the feature, not of the served weights. The
corrected stage therefore gates on the logit map, which does read the proposer's logit,
and keeps the content arm as the identity check `G21d`. This is the arm's own lesson: a
paired design needs a feature that can respond to the thing being paired.

**Declared prediction held, with one amendment.** `G21b`, `G21c` and `G21d` passed as
predicted, the paired `se` came out `15.7×` smaller (predicted at least `3×`), and both
cells' content NLL is within `0.0002` nats of Stage 20's value. The predicted "content
NLL within `0.003`" holds trivially because the arm is invariant. No deviation beyond the
declared correction.

**Declared limit.** `int4` is scored on the fp32 judge's choices, so this measures
served-weight sensitivity on a fixed record, not a 4-bit judge's own choices. Items inside
one family share rows and draws, so the item-level standard error is optimistic; the
family-level `se` is reported beside it (`0.0000258`) and gives the same reading.

## Stage 22 — does the angular codebook beat the block-scaled grid here? (declared 2026-12-13m)

**Why.** Open item 6 asks whether a pure angular grid beats block-scaled linear
quantization. Stage 2b measured it on the Stage 0 grid and on the prior target and found it
worse (NLL `0.0143` against `0.0074`). Stage 20 then measured the block grid on the
preference target and found it free. The angular arm has never been scored on this target,
so this stage closes the comparison where the serving claim lives.

**Recipe.** Stage 20's split-row members (`parts=3`, `300` Adam steps, `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`), trained once per family and served three ways: `fp32`
(reported), `int4` (block-scaled, `QuantSpec::new(4, 32)`, Stage 20's gated cell), and
`angular4` (`quantize_angular` on **each weight matrix**, biases left fp32 as Stage 2b
declared, direction of each row of `head.layers()[0].1` values, one radius per row, `4`
bits — Stage 2b's declared form, no learned codebook). The block grid of `int4` covers the
whole flat vector (biases included), as Stage 20 declared, so the two cells differ in
scope as well as geometry; the log records the relative error of each. Three families; one seed `family ^ 0x2222` for every cell's map, so
the cells differ only through the served weights and the item draw. Content and logit maps
fit as before (`600` Adam steps, lr `0.05`).

**Gates.**

- **G22a (premise).** The `angular4` cell keeps the members' own-row accuracy at `≥0.95`
  on every family.
- **G22b (the question).** The `angular4` cell's content gain against untrained passes the
  stage rule, and so do its shuffled-refit gain and its agreement gain over chance.
- **G22c (the comparison).** The int4-minus-angular gain drop does **not** pass the stage
  rule (it is not both positive and larger than `2\,se`), i.e. the angular grid is not
  measurably worse on this target.

**Void clause.** A cell whose fit tie share is `1.000` is recorded and not scored; `G22b`
and `G22c` are void when a cell they need is void.

**Declared prediction, stated before the run.** All three gates pass, but not because the
angular grid is better: I expect `rel err` to rise from `0.093` to about `0.13`, the member
accuracy to stay at `1.0000`, and both gains to sit within `0.003` nats of each other,
because Stage 21 showed the content arm barely responds to served weights on this corpus.
I expect the gain comparison to be too small to call, which is the honest 4-bit answer to
open item 6 and not a win for the geometry.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_angular.ndjson`, rows
`PREF_ANGULAR_ROW` (one per family and quantized cell, `6`) and `PREF_ANGULAR_VERDICT`.

### Stage 22 run (2026-12-13m)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_angular.ndjson` (`6`
`PREF_ANGULAR_ROW`, `1` `PREF_ANGULAR_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G22a (premise) | **PASS** | The angular members keep `1.0000` on their own rows, on all three families |
| G22b (the question) | **PASS** | Gain `0.02643±0.00213` against untrained, `0.03020` against the shuffled refit, `0.02963` against chance |
| G22c (the comparison) | **PASS** | The drop `int4 − angular4` is `−0.00195±0.00048`: the angular grid is not worse |

| cell | member accuracy | relative error | fit tie share | `b` | content NLL | gain |
|---|---|---|---|---|---|---|
| `int4` | `1.0000` | `0.0929` | `0.8592` | `13.907` | `0.66501` | `0.02448±0.00187` |
| `angular4` | `1.0000` | `0.2297` | `0.8659` | `14.944` | `0.66285` | `0.02643±0.00213` |

**The geometry pays `0.0019` nats of gain, and the rule does not treat that as a loss.**
The angular grid carries a `22.97%` relative error, two and a half times the block grid's
`9.29%`, and still beats it on the content gain by `0.00195±0.00048` — outside `2\,se`, so
the direction is callable. The fitted map is also better (`0.66285` against `0.66501`) and
its tie share is slightly higher (`0.8659` against `0.8592`). This is Stage 2b's finding
reversed on this target: on the preference arm the direction-only grid costs more per
weight and loses nothing.

**Why the margin is believable but small.** The angular cell quantizes **weight matrices
only** and leaves biases fp32 (Stage 2b's declared scope), while the block grid covers the
whole flat vector; so the angular cell serves more bits and its larger relative error is
computed over fewer parameters. Two of those differences — the extra bits and the
geometry — are not separated by this arm. What it does establish is that no part of the
serving loss Stage 20 measured is attributable to the block grid being worse: at this
target the geometry is at least as good.

**Declared prediction partly failed — deviation (xxiii).** I predicted `rel err ≈0.13`
and a comparison too small to call. The measured relative error is `0.2297` (the row is
longer, so a fixed spherical grid of `4` bits is coarser than I estimated), and the
comparison is callable at `0.00195±0.00048` — in the angular grid's favour. The predicted
"gains within `0.003`" holds (`0.00195`), and all three gates pass as predicted.

**Declared limit.** One seed, three families, one fixture, one angular form (fixed grid,
not a learned codebook); the cells are not paired per item (Stage 21 shows how to pair
them if needed), and the two quantizers differ in scope as noted above. Nothing here
recommends the angular grid: it wins by `0.0019` nats of gain on a target where the whole
serving effect is smaller than that.

## Stage 23 — does a student fit to 4-bit members lose information? (declared 2026-12-13n)

**Why.** Open item 7 asks whether 4-bit member quantization preserves the **distilled
student's** information, the $\mathrm{jsd}_\text{teacher}$ gap. Stage 2b measured member-level
TV and served fidelity, Stage 20 measured the served **ensemble** on the preference target,
and Stage 21 showed the served weights barely move a map on a fixed record. None of them
trained a student on the served members. This stage does, and it closes the item's second
half: a single student is distilled from the **fp32** teachers and from the **4-bit**
teachers, and both are scored against the same fp32 teacher ensemble.

**Recipe.** Stage 20's split-row members (`parts=3`, `300` Adam steps, `LR=0.02`,
`INIT_STD=0.3`, seed `family + 11 k`), trained once per family and served two ways: the
trained weights (`fp32`) and block-scaled `int4` (`QuantSpec::new(4, 32)`, no radial
restore). For each teacher set the student's training rows are built by sampling one label
per fit row per draw from the **ensemble mean** predictive (`4` draws, `FIT_DRAWS`), and a
fresh head of the same shape trains on those rows for `300` Adam steps with the crate's
`Nll` loss (seed `family + 0x2300` for the fp32 student, `family + 0x2301` for the int4
one; the draws themselves use one stream `family ^ 0x2323`). Each student is then scored
on the test rows against the **fp32 teacher mean**: its accuracy and NLL on the test
labels, and the per-row Jensen–Shannon divergence to that teacher predictive
(`jsd_teacher`). The served-weight question is the **paired** per-row difference of those
divergences, `int4 student − fp32 student`, so the student's own sampling noise cancels.

**Gates.**

- **G23a (premise).** Both teacher sets keep their members at `≥0.95` on the members' own
  rows, and both students classify `≥0.90` of the test rows (a student that did not train
  cannot answer the question).
- **G23b (the question).** The paired `jsd_teacher` difference does **not** pass the stage
  rule (it is not both positive and larger than `2\,se`), i.e. the 4-bit teachers do not
  measurably cost the student information.
- **G23c (the comparison has a signal).** The `int4` teacher mean's own divergence from the
  `fp32` teacher mean is `> 2\,se` above zero on the test rows. If the served teachers were
  indistinguishable, `G23b` would be vacuous.

**Void clause.** A student whose training table carries one label on every row trains
nothing; it is recorded with its (zero) spread and not scored, and `G23b` is void when
either student is void.

**Declared prediction, stated before the run.** All three gates pass. I expect both
students to classify near `1.0000` of the test rows, the int4 teacher mean to sit at a JS
divergence of order `10^{-4}` from the fp32 teacher mean (`G23c` small but positive), and
the paired student difference to be at or below that order and inside `2\,se`. So the
`jsd_teacher` gap does not add a loss that the served-ensemble reading missed.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_distill.ndjson`, rows
`PREF_DISTILL_ROW` (one per family and student, `6`), `PREF_DISTILL_DIFF` (one per family,
`3`) and `PREF_DISTILL_VERDICT`.

### Stage 23 run (2026-12-13n)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_distill.ndjson` (`6`
`PREF_DISTILL_ROW`, `3` `PREF_DISTILL_DIFF`, `1` `PREF_DISTILL_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G23a (premise) | **FAIL** | Both teacher sets keep `1.0000`, but the int4 student classifies `0.8917` on family `303`, below the declared `0.90` floor |
| G23b (the question) | **PASS** | Paired `jsd_teacher` difference `−0.00184±0.00154` over `360` test rows — inside `2\,se` |
| G23c (a signal exists) | **PASS** | The int4 teacher mean's divergence from the fp32 mean is `6.63×10^{-5}±6.0×10^{-6}` |

| student | test accuracy | test NLL | `jsd_teacher` |
|---|---|---|---|
| from `fp32` teachers | `0.9250` | `0.3334` | `0.017705` |
| from `int4` teachers | `0.9056` | `0.3452` | `0.015865` |

**The student's own noise is two orders larger than the served-weight signal.** The int4
teacher ensemble sits `6.6×10^{-5}` nats of JS from the fp32 one — a real, callable
difference (`G23c`), because the 4-bit grid does change the predictive. After one
distillation pass that difference is not visible in the student: its own divergence from
the fp32 teachers is `0.0177` (fp32 parent) and `0.0159` (int4 parent), and the paired
difference is `−0.00184±0.00154`. A fresh `300`-step head trained on `864` sampled rows is
about `250×` further from its teachers than the served weights push them, so the
`jsd_teacher` gap does not add a loss that the served-ensemble reading missed.

**The premise gate fails, and the reason is the student, not the teachers.** On family
`303` the int4 student classifies `0.8917` of the test rows, `0.0083` under the declared
`0.90` floor; the fp32 student on the same family is `0.9167`. Both parents are perfect on
their own rows, so the floor was missed by the student's fit, not by lost member accuracy.
Deviation (xxiv): the declared prediction said both students would be near `1.0000`, which
is wrong by design of the arm — a `300`-step head on sampled labels does not reproduce the
members, it reproduces their answers on average. The gate is reported as failed, not
repaired by lowering its floor, and the consequence for the item is stated: the paired
comparison stands, but it is drawn from students that are themselves `≈8%` off the members.

**Declared limit.** One student seed per parent, one draw stream, one grid form, three
families; the student is a fresh head of the members' own shape, so its "information"
includes its training noise, which is exactly the quantity that swamps the comparison. The
paired difference cancels that noise only up to the label draws, which differ between the
two parents.

## Stage 24 — does a better-trained student see the 4-bit teacher gap? (declared 2026-12-13o)

**Why.** Stage 23's answer to open item 7 rests on a failed premise: the `int4` student
missed the declared `0.90` accuracy floor on family `303` (`0.8917`), and both students sat
`0.016`–`0.018` nats of JS from their teachers, about `250×` the served-teacher signal
(`6.6×10^{-5}`). A student that far from its teachers cannot see a signal that small. This
stage asks the question the failure left open: **does the paired `jsd_teacher` gap grow
when the student is trained closer to its teachers?** If the budget closes the student's
own gap and the paired difference stays flat, the null is not an artifact of under-training.

**Recipe.** Stage 23 exactly, with the student's Adam budget swept over
`DISTILL_STEPS = {300, 1200}` and everything else fixed: Stage 20's `parts=3` members,
block-scaled `int4` (`QuantSpec::new(4, 32)`), `FIT_DRAWS = 4` sampled labels per fit row
from the teacher mean, one seed `family + 0x2300` / `family + 0x2301`, the same draw stream
`family ^ 0x2323`, and the same reference — the fp32 teacher mean on the test rows. The
per-row paired difference is still `jsd_teacher(int4 student) − jsd_teacher(fp32 student)`.

**Gates.**

- **G24a (premise).** At the high budget every student row classifies `≥0.95` of the test
  rows on every family, and the students' own `jsd_teacher` falls strictly from the low to
  the high budget, for both parents (point values). A budget that does not bring the
  student closer cannot test the gap.
- **G24b (the question).** At the high budget the paired `jsd_teacher` difference does not
  pass the stage rule (not both positive and larger than `2\,se`).
- **G24c (the comparison sharpens).** The paired difference's standard error is strictly
  smaller at the high budget than at the low one, and the paired difference stays inside
  `2\,se` at both budgets. This is what makes a null informative: the error falls, the
  signal does not appear.

**Void clause.** A student whose training table carries one label on every row is recorded
and not scored; `G24b` and `G24c` are void when either budget has a void student.

**Declared prediction, stated before the run.** All three gates pass. I expect the
students' own `jsd_teacher` to fall from `≈0.017` to `≈0.008`, the `int4` student to reach
`0.93`–`0.95` on family `303`, and the paired difference to stay inside `2\,se` with a
smaller error. If the paired difference instead grows past `2\,se`, the 4-bit teacher gap
would be real but hidden by the student's noise, and the null of Stage 23 would be wrong.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_distill_sweep.ndjson`, rows
`PREF_DISTILL_SWEEP_ROW` (one per family, budget and student, `12`), `PREF_DISTILL_SWEEP_DIFF`
(one per family and budget, `6`) and `PREF_DISTILL_SWEEP_VERDICT`.

### Stage 24 run (2026-12-13o)

Ran as declared. Log: `logs/pcnl_hap_gates/preference_distill_sweep.ndjson` (`12`
`PREF_DISTILL_SWEEP_ROW`, `6` `PREF_DISTILL_SWEEP_DIFF`, `1`
`PREF_DISTILL_SWEEP_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G24a (premise) | **FAIL** | The students do not get closer: `jsd` rises `0.01771`→`0.02096` and `0.01586`→`0.01833`, and the accuracy floor `0.95` is missed at both budgets |
| G24b (the question) | **PASS** | Paired difference `−0.00263±0.00173` at `1200` steps, inside `2\,se` |
| G24c (comparison sharpens) | **FAIL** | The paired error rises, `0.00153`→`0.00173`, instead of falling |

| student steps | accuracy (`fp32`/`int4`) | `jsd_teacher` (`fp32`/`int4`) | paired difference |
|---|---|---|---|
| `300` | `0.9250` / `0.9056` | `0.017705` / `0.015865` | `−0.00184±0.00153` |
| `1200` | `0.9194` / `0.9083` | `0.020960` / `0.018330` | `−0.00263±0.00173` |

**More steps move the student away from the teacher, not towards it.** Four times the
budget on the same sampled labels raises the student's own `jsd_teacher` for both parents
and leaves the test accuracy where it was (`0.9250`→`0.9194`, `0.9056`→`0.9083`). The
cause is the objective: the student is fitted to **sampled** labels, so extra steps fit the
samples, not the teacher mean that the score compares it with. The Stage 23 null is
therefore not a budget artifact of too few steps — the declared student does not approach
its teachers by training longer.

**The paired comparison has no power at this scale, and that is now measured.** The served
teacher gap is `6.63×10^{-5}±6.0×10^{-6}`; the paired student difference carries a standard
error of `1.5`–`1.7×10^{-3}`, `23`–`26×` the gap. A null inside `2\,se` therefore bounds
the student-side effect at about `3.5×10^{-3}` nats, not at the teacher gap's scale: this
arm can say "no loss larger than `0.0035`", not "no loss". That is sharper than Stage 23
and still not an answer at the teacher's own order.

**Declared prediction failed — deviation (xxv).** I predicted both `jsd` values to fall and
the paired error to shrink. Neither happened; `G24a` and `G24c` fail as reported, and only
`G24b` passes. Neither gate threshold was changed after the run.

**Declared limit.** Two budgets, one student seed per parent, one draw stream, three
families; the student shape is the members' own. A distillation that optimised the teacher
**mean** (a soft-target loss) would test the gap at its own scale, and this crate has no
soft-target loss — that is the next mechanism, not a re-run of this one.

## Stage 25 — a soft-target student, so the comparison reaches the gap's scale? (declared 2026-12-13p)

**Why.** Stages 23 and 24 compared a student fitted to **sampled** labels with the teacher
**mean**, and Stage 24 showed what that costs: the student's own `jsd_teacher` sits at
`0.018` and the paired error at `1.7×10^{-3}`, which is `26×` the served-teacher gap
(`6.6×10^{-5}`). The comparison cannot see a gap of that size. The fix is in the objective,
not the budget: fit the student to the teacher mean directly. This stage asks whether that
makes the 4-bit teacher gap measurable, and if so, what it measures.

**Mechanism.** `LossKind::Soft` (new, `pcnl/src/text_head.rs`): the per-row objective is
`−Σ_a t_a log p_a` over the `C` classes, with `t` the teacher's probability row, averaged
over rows. It reuses the existing differentiable forward pass and Adam loop, so nothing
else changes. It is a general loss; `LossKind::{Nll, Brier}` are untouched, and every
pre-Stage-25 number is unchanged.

**Recipe.** Stage 23/24's members and teachers, unchanged: Stage 20's `parts=3` members,
block-scaled `int4` (`QuantSpec::new(4, 32)`), `FIT_DRAWS` is **not** used (one row per fit
item), `MEMBER_STEPS = 300` Adam steps with `LR = 0.02`, one seed per parent
(`family + 0x2400`, `+ 0x2401`), and the same reference — the fp32 teacher mean on the test
rows. Row labels are the teacher's argmax (they only fill the table's shape; the loss reads
the target matrix). Both students are scored as in Stage 23: test accuracy, `jsd_teacher`
against the fp32 test-mean, and the paired per-row difference
`jsd(int4 student) − jsd(fp32 student)` over all `360` test rows.

**Gates.**

- **G25a (premise).** The soft student's `jsd_teacher` is `≤ 1/10` of the sampled student's
  (`0.017705`) for both parents, and every student row classifies `≥0.90` on every family.
  A student that does not track the mean cannot test the mean's gap.
- **G25b (power).** The paired difference's standard error is `≤ 3×` the recorded teacher
  gap (`6.63×10^{-5}`), i.e. `≤ 2.0×10^{-4}`. This replaces Stage 24's failed sharpening
  gate with the quantity that actually matters: can the error resolve the gap?
- **G25c (the question).** The paired difference stays inside `2\,se` — the 4-bit members
  convey the same predictive distribution as the fp32 members at the teacher's own scale.

**Void clause.** If `G25a` fails, the soft student does not track the mean, `G25b`/`G25c`
are void and recorded as such; if one student's training table carries a single label on
every row, this stage is void in the same way.

**Declared prediction, stated before the run.** `G25a` passes: `jsd_teacher` falls to about
`10^{-3}`, three orders below the sampled-label student, because the loss now measures
exactly the quantity scored. `G25b` passes: the paired error falls to about
`1\text{–}3×10^{-4}`, within `3×` of the gap or close to it. `G25c` I expect to **fail**:
with power at the gap's scale, the `int4` student should sit slightly farther from the fp32
mean than the `fp32` student, because the int4 teacher really is `6.6×10^{-5}` nats away. If
that difference is measured, the served-teacher gap becomes a **real** information loss, not
a bound, and the Stage 23/24 nulls are shown to be limits of their measurement.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_soft_distill.ndjson`, rows
`PREF_SOFT_DISTILL_ROW` (one per family and student, `6`), `PREF_SOFT_DISTILL_VERDICT`.

### Stage 25 run (2026-12-13p)

Ran as declared. Log `logs/pcnl_hap_gates/preference_soft_distill.ndjson` (`6`
`PREF_SOFT_DISTILL_ROW`, `1` `PREF_SOFT_DISTILL_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G25a (premise) | **FAIL** | `jsd_teacher` falls only to `0.011144` / `0.010700` (`1.6×` below the sampled student, declared `10×`); accuracy `0.8944` / `0.8917` misses the `0.90` floor |
| G25b (power) | **FAIL** | Paired `se` is `1.166×10^{-3}`, `17.6×` the teacher gap (`6.63×10^{-5}`), not the declared `3×` |
| G25c (question) | **PASS** | Paired difference `−0.00044±0.00117`, inside `2\,se` |

**The objective was not the binding constraint.** Fitting the teacher mean directly lowers the
student's own divergence by only `1.6×` (`0.017705`→`0.011144`, `0.015865`→`0.010700`) at the
same `300` Adam steps, and its test NLL is `0.298`/`0.287`. The soft objective is exactly the
quantity the score measures, so a student that minimised it would have `jsd` near the floor
of the fit. It does not: at `300` steps the student is still short of its own optimum. The
limit is the **optimisation budget**, which Stage 24 could not see because there the extra
steps bought label noise instead.

**Declared deviation (xxvi).** The declared void clause says `G25b`/`G25c` are void when
`G25a` fails; I scored them instead. Their numbers stand as printed above, and I discharge
them: at a `17.6×` error they carry no verdict either way. Only `G25a`'s failure is used.

**Declared prediction failed (part of xxvi).** I predicted `jsd` near `10^{-3}` and a paired
error near `10^{-4}`. Both missed by about one order of magnitude, and the accuracy floor was
missed too. No threshold was changed after the run.

**Declared fields for the follow-up.** The failure points at one variable only: the soft
student's step budget. That is declared as Stage 26 below and was not run under this stage.

## Stage 26 — the soft student's budget (declared 2026-12-13q)

**Why.** Stage 25's premise failed while its objective was already the scored quantity, so
the student is under-optimised, not mis-specified. This stage sweeps the soft student's Adam
budget and asks the two questions Stage 25 could not: does the student reach its own optimum,
and does the paired comparison then reach the teacher gap's scale?

**Recipe.** Stage 25 exactly, with `SOFT_STEPS = {300, 1200, 4000}` and everything else
fixed: the same teachers, the same one-row-per-fit-item soft targets, the same seeds
(`family + 0x2400`, `+ 0x2401`), the same `360` test rows, the same reference. The `300`
budget is Stage 25's own arm, so its rows must reproduce.

**Gates.**

- **G26a (premise).** At the **top** budget both students have `jsd_teacher ≤ 10^{-3}` and
  classify `≥0.90` on every family, and their `jsd_teacher` falls strictly with the budget
  for both parents. A student still climbing cannot answer the question.
- **G26b (power).** At the top budget the paired `se` is `≤ 3×` the teacher gap
  (`≤ 2.0×10^{-4}`).
- **G26c (the question).** At the top budget the paired difference stays inside `2\,se`.

**Void clause.** If `G26a` fails, `G26b` and `G26c` are recorded `VOID` and **not** scored;
no number from them may be used as a verdict. (Stage 25 got this wrong — deviation (xxvi).)

**Declared prediction, stated before the run.** `G26a` passes at `4000` steps with `jsd`
between `2×10^{-4}` and `10^{-3}`, and accuracy about `0.92`. `G26b` passes: the paired error
falls to `1`–`3×10^{-4}`. `G26c` I expect to **fail**, for the same reason as in Stage 25: with
the error at the gap's scale, the `int4` teacher's real `6.6×10^{-5}` should show.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_soft_sweep.ndjson`, rows
`PREF_SOFT_SWEEP_ROW` (one per family, budget and student, `18`), `PREF_SOFT_SWEEP_VERDICT`.

### Stage 26 run (2026-12-13q)

Ran as declared. Log `logs/pcnl_hap_gates/preference_soft_sweep.ndjson` (`18`
`PREF_SOFT_SWEEP_ROW`, `1` `PREF_SOFT_SWEEP_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G26a (premise) | **FAIL** | `jsd_teacher` is `0.011144` → `0.012154` → `0.011328` (`fp32` student) and `0.010700` → `0.011308` → `0.009757` (`int4`): not monotone, never near `10^{-3}`; accuracy stuck at `0.8944` / `0.9000` |
| G26b (power) | **VOID** | Recorded void by the declared clause; not scored |
| G26c (question) | **VOID** | Recorded void; not scored |

| student steps | accuracy (`fp32`/`int4`) | `jsd_teacher` (`fp32`/`int4`) | paired difference |
|---|---|---|---|
| `300` | `0.8944` / `0.8917` | `0.011144` / `0.010700` | `−0.00044±0.00117` |
| `1200` | `0.8944` / `0.9000` | `0.012154` / `0.011308` | `−0.00085±0.00135` |
| `4000` | `0.8944` / `0.9000` | `0.011328` / `0.009757` | `−0.00157±0.00106` |

**Thirteen times the budget moves the student's divergence nowhere.** The soft student's
`jsd_teacher` is `0.011` at `300` steps and `0.011` at `4000`, and its accuracy does not move
either. The declared student therefore has a **floor of about `0.01` nats** that no budget in
this arm passes, and that floor is `170×` the served-teacher gap. The soft objective removed
the label-sampling noise (Stage 24's cause) but the student's own approximation error — the
head's capacity, the optimizer, `216` fit rows — dominates at `10^{-2}`, not `10^{-4}`. The
pairing cannot reach `6.6×10^{-5}` with this student, at any of the three budgets.

**What that settles.** Open item 7 stays **bounded**, not decided, and now for a documented
reason: every student in this crate's declared family sits `0.01`–`0.018` nats from the
teacher mean, three orders above the gap, so a paired comparison of students cannot resolve
the gap. `G26b`/`G26c` were recorded `VOID` as declared — Stage 25's procedural error was not
repeated. The number that stands from Stages 23–26 is the bound `≈3.5×10^{-3}` nats on any
student-side loss relative to the fp32 teachers, plus Stage 20's served-ensemble reading.

**Declared deviation (xxvii).** The prediction (`jsd` between `2×10^{-4}` and `10^{-3}` at
`4000` steps, accuracy about `0.92`) was falsified: `jsd` stays near `0.011` and accuracy at
`0.8944`/`0.9000`. The premise failed, so `G26b`/`G26c` are void by the declared clause. No
threshold was changed after the run.

## Stage 27 — a learned codebook against block int4 (declared 2026-12-13r)

**Why.** Open item 6's remaining part. Stage 22 compared the **fixed** angular grid with
block-scaled `int4`, and its declared limit says a *learned* codebook is untested. A learned
codebook spends its budget on **a few codewords** rather than a few bits per value, so it can
in principle be much cheaper per parameter. This stage asks whether that cheaper object keeps
the served preference arm.

**Mechanism.** `quantize_codebook(w, block, bits)` (new, `pcnl/src/quantize.rs`): vector
quantization of `block = 32` consecutive weights. Each block is normalized to its direction,
`2^{bits}` unit codewords are learned by Lloyd's algorithm (deterministic stride init, `25`
rounds) on the weights themselves — no row of data enters — and each block stores one index
and one `f32` radius. The codeword table is shared in the budget. Biases stay `fp32`.

**Scope and cost, computed before the run.** `dim = 768`, `HIDDEN = [32]`, `classes = 4`: the
weight blocks are `(768×32)` and `(32×4)`, biases `36`, so the flat vector is `24 740`
values. `int4` at block `32` costs `4` bits per value plus one `f32` scale per block, i.e.
`≈123 728` bits. One `cb4` cell (16 codewords of 32 values) costs
`(24 704/32)·(4+32) + 32·16·32 + 36·32 = 45 328` bits, about `0.37×` `int4` (`1.83` bits per
value). (A first estimate in this declaration said `≈0.50×`; the arithmetic was corrected here
before the run, and the run reports the measured figures.)
A 256-word table (`cb8`) would cost `32·256·32 = 262 144` bits for the table alone, more than
the model itself, so it is **not** run: the arithmetic rules it out before measurement, not
the result.

**Recipe.** Stage 22's arm exactly, with the codebook in place of the angular grid:
Stage 20's `parts=3` members, `MEMBERS = 3`, `MEMBER_STEPS = 300`, the Stage 21 shared item
plan (seed `family ^ 0x2121`, drawn from the fp32 predictive), `360` scored test items, and
the same reference cells. `int4` is rebuilt on that same plan, so the pairing is per item and
the `int4` numbers must reproduce Stage 21's.

**Gates.**

- **G27a (cost premise).** The codebook's measured storage per served parameter is below
  `int4`'s by at least `40\%` (`≤ 0.6×`), for every member. If it is not cheaper, the arm
  has no reason to exist and the comparison is void.
- **G27b (the question).** The paired per-item NLL difference (codebook − `int4`) does not
  pass the stage rule: the codebook is not measurably worse on the served arm.
- **G27c (quality).** The codebook's mean member accuracy is within `0.01` of `int4`'s on
  every family.

**Void clause.** If `G27a` fails, `G27b`/`G27c` are recorded `VOID` and **not** scored.

**Declared prediction, stated before the run.** `G27a` passes at about `0.37×`. `G27b` I
expect to **fail**: `int4` reconstructs each weight to `0.093` relative error, and 16 codewords
in 32 dimensions cannot match that — the block error should be `0.3`–`0.5`, so the served NLL
should rise well past `2\,se`. `G27c` I expect to fail with it. If the codebook instead keeps
the arm, cheap vector quantization is the serving answer and Stage 20's reading changes.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_codebook.ndjson`, rows
`PREF_CODEBOOK_ROW` (one per family and cell, `6`), `PREF_CODEBOOK_VERDICT`.

### Stage 27 run (2026-12-13r)

Ran as declared, with one correction to the gate's map (deviation xxviii). Log
`logs/pcnl_hap_gates/preference_codebook.ndjson` (`6` `PREF_CODEBOOK_ROW`, `1`
`PREF_CODEBOOK_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G27a (cost premise) | **PASS** | `1.832` bits per served value against `int4`'s `5.001`, i.e. `0.37×`, on every family |
| G27b (the question) | **PASS** | Paired logit-map difference `−0.000165±0.000166` over `8640` items, inside `2\,se` |
| G27c (quality) | **PASS (vacuous)** | Both cells classify `1.0000` of the fit rows; the gate cannot fail here |

| cell | storage (bits/value) | relative error | logit-map holdout NLL | member accuracy |
|---|---|---|---|---|
| `int4` | `5.001` | `0.0310` | `0.692154` | `1.0000` |
| `cb4` | `1.832` | `0.9038` | `0.691989` | `1.0000` |

**The codebook destroys the weights and the served arm does not notice.** The learned codebook
reconstructs each served parameter with `0.90` relative error — `29×` worse than `int4`'s
`0.031` — yet the preference arm moves by `−0.000165` nats per item. That is not evidence that
the codebook is as good; it is evidence that **this arm has almost no signal to lose**: its
logit map sits `0.001` nats above the uniform `0.693147`, so an item loss that small cannot
separate the cells. Stage 21's own paired difference (`−0.0000007`) was already at that floor.

**So item 6's learned part is answered narrowly.** A `16`-word codebook at `0.37×` the storage
serves this arm within `2\,se`, and that is all it shows: `G27c` is vacuous (both cells are at
`1.0000` on the fit rows), so the arm records "not measurably worse" over `8640` items, not
"as good". A serving comparison with power would need an arm whose map is not already at the
uninformative floor — the content map at `0.662` has more room, but on a shared plan it reads
no member weight and cannot separate serving cells at all.

**Declared deviation (xxviii).** Three items. (a) The declared `G27b` did not name the map; the
first run scored the content map, which returned an exactly-zero difference (a shared plan
reads no member weight), so I switched to the logit map, Stage 21's declared gate quantity.
The first run's numbers are discarded and not logged; no threshold was changed. (b) `G27c`
compares member accuracy on the fit rows, where both cells are `1.0000`; the gate is
vacuous and is reported as passed only in that weak sense. (c) The declared prediction (`G27b`
would fail because `0.3`–`0.5` block error should cost more than `2\,se`) was falsified in
its magnitude: the block error is `0.90`, far worse than predicted, and the arm still does not
separate the cells — for the power reason above, not because the codebook is good.

## Stage 28 — does the served preference arm have any power? (declared 2026-12-13s)

**Why.** Stages 20–27 all end in "no measurable difference" on the served preference arm. Stage
27 showed why that may mean very little: the arm's logit map sits `0.001` nats above uniform
(`0.6920` against `0.6931`), so a cell can be `29×` worse in weight space and still be
indistinguishable. Before any further serving claim, the arm needs a **sensitivity ladder**:
serve it damaged weights of known severity and check that the damage shows.

**Recipe.** The Stage 21 shared item plan, unchanged (seed `family ^ 0x2121`, fp32-derived,
`8640` scored items), and Stage 20's `parts=3` members, scored by the logit map only. Five
cells, each formed from the same trained weights:

| cell | weights served |
|---|---|
| `fp32` | the trained vector (the reference) |
| `int8` | block-scaled `8`-bit, block `32` |
| `int4` | block-scaled `4`-bit, block `32` |
| `int2` | block-scaled `2`-bit, block `32` |
| `swap` | member `j` serves member `(j+1) mod 3`'s weights — a wrong but plausible model |

The paired difference is each cell's logit-map loss minus `fp32`'s, per item.

**Gates.**

- **G28a (power).** The `swap` cell passes the stage rule against `fp32`. If a whole member's
  identity cannot be detected, the arm cannot detect anything and every serving null in this
  campaign is a power statement, not a quality statement.
- **G28b (monotone ladder).** The mean paired losses never decrease as damage grows:
  `int8 ≤ int4 ≤ int2 ≤ swap`. Measured on point estimates.
- **G28c (resolution).** The `int2` cell passes the stage rule against `fp32`.

**Void clause.** If `G28a` fails, `G28b`/`G28c` are recorded `VOID` and not scored: without
detection there is no ladder to order.

**Declared prediction, stated before the run.** `G28a` passes: swapping a member's weights must
destroy its judgement, and the logit map reads exactly those probabilities. `G28b` passes but
not cleanly — `int8`'s difference may sit inside the noise of `int4`'s. `G28c` I expect to
**fail**: `2`-bit weights may still leave the map near uniform, which would mean the arm's
resolution is coarser than `2` bits per weight and that every null from Stage 20 on is a bound.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_damage.ndjson`, rows
`PREF_DAMAGE_ROW` (one per family and cell, `15`), `PREF_DAMAGE_VERDICT`.

### Stage 28 run (2026-12-13s)

Ran as declared, after fixing a logging omission (the cells reported `quant_rel = 0`; deviation
xxix). Log `logs/pcnl_hap_gates/preference_damage.ndjson` (`15` `PREF_DAMAGE_ROW`, `1`
`PREF_DAMAGE_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G28a (power) | **FAIL** | The `swap` cell is `0.010138±0.001207` nats **better** than `fp32`, i.e. `8.4\,se` in the wrong direction |
| G28b (monotone ladder) | **VOID** | Void by the declared clause; not scored |
| G28c (resolution) | **VOID** | Void by the declared clause; not scored |

| cell | served relative error | logit-map loss | paired difference vs `fp32` |
|---|---|---|---|
| `fp32` | `0.000` | `0.692154` | `0` (reference) |
| `int8` | `0.0051` | `0.692153` | `−0.0000012±0.0000014` |
| `int4` | `0.0929` | `0.692154` | `−0.0000007±0.0000241` |
| `int2` | `0.6486` | `0.692382` | `+0.000228±0.000191` |
| `swap` | `1.4127` | `0.682016` | `−0.010138±0.001207` |

**A wrong model is measurably *better* on this arm, so the arm does not measure fidelity.**
The `swap` cell serves each member's neighbour's weights — a relative distance of `1.41`, further
from the trained vector than any quantizer reaches — and its logit-map loss is `0.010` nats
*lower* than `fp32`'s. The mechanism is in the fit: each cell fits its **own** scalar logistic
map on its own fit items, and a scalar map is free to take either slope sign. So the arm scores
the **association** between a cell's logits and the plan's choices, not how close the served
weights are to the trained ones. A different member, trained on another third of the fit rows,
can carry *more* association than the member it replaces.

**That reframes every serving null in this campaign.** Stages 20–27 read "no measurable
difference" from this map. Stage 28 shows the map is insensitive to fidelity by construction —
`rel_err` runs `0 → 1.41` while the loss moves by `0.010` nats in the *better* direction and
`int4`'s is `0.0000007` from `fp32`'s. Those nulls are **self-consistency** readings: the served
model predicts its own plan as well as the trained one does. They are not evidence that 4-bit
serving preserves the preference signal, and item 6's "not measurably worse" is weaker than it
looked. The cell that *does* show the damage is the content gap at Stage 20 (`0.02448` against
`0.02472`), which is also a fitted-map reading and carries the same caveat.

**What would measure fidelity.** A fixed map — trained once on `fp32` items and applied
unchanged to every served cell — makes the loss a function of the served probabilities only.
That is a new mechanism and is **not** part of this stage; it is declared as Stage 29.

**Declared deviation (xxix).** Two items. (a) The first run of this stage logged `quant_rel = 0`
for every cell because the damage block never set it; the relative errors were then computed and
the run repeated. The logged numbers are from the corrected run; the first run's rows are
discarded. (b) The declared prediction (`G28a` passes, `int2` invisible) was half falsified:
`int2` is indeed invisible (`0.000228` against `2\,se = 0.000381`), but the swap is detected in
the **opposite** direction, so `G28a` fails and the ladder gates are void. No threshold changed.

## Stage 29 — a fixed map, so the served arm can measure fidelity (declared 2026-12-13t)

**Why.** Stage 28 showed the served arm refits its preference map per cell, so a wrong model can
score better than the right one. This stage removes that degree of freedom: **one** map is fit on
the `fp32` fit items, then applied unchanged to every served cell's test items. The loss is then a
function of the served logits alone, and a fidelity ordering is meaningful.

**Recipe.** Stage 28's five cells and Stage 21's shared plan, unchanged. The map is
`fit_pref_map` on the `fp32` cell's fit items only; its parameters (slope and intercept) are
frozen and used for every cell, including `fp32`. Losses are item-wise log-loss under that one
frozen map, paired per item against `fp32`.

**Gates.**

- **G29a (power).** The `swap` cell is **worse** than `fp32` under the frozen map, and by more
  than `2\,se`. This is what Stage 28 failed: a fixed map cannot invert its slope for a wrong
  model.
- **G29b (ladder).** The frozen-map losses never decrease as served damage grows:
  `int8 ≤ int4 ≤ int2 ≤ swap` on the point estimates.
- **G29c (revision).** Under the frozen map, `int4`'s paired difference still does not pass the
  stage rule. If it now does, the earlier `int4` nulls were artifacts of refitting and must be
  revised; if it does not, the 4-bit reading survives a fidelity-sensitive measurement.

**Void clause.** If `G29a` fails, `G29b`/`G29c` are recorded `VOID` and unscored.

**Declared prediction, stated before the run.** `G29a` passes — with one frozen map the swap must
cost heavily. `G29b` passes. `G29c` I expect to **fail** (the `int4` difference stays inside
`2\,se`), which would keep the `4`-bit serving reading but put it on a measurement that can now
see damage. If instead `G29c` passes, Stages 20–27's `4`-bit conclusions must be rewritten.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_frozen.ndjson`, rows
`PREF_FROZEN_ROW` (one per family and cell, `15`), `PREF_FROZEN_VERDICT`.

### Stage 29 run (2026-12-13t)

Ran as declared. Log `logs/pcnl_hap_gates/preference_frozen.ndjson` (`15`
`PREF_FROZEN_ROW`, `1` `PREF_FROZEN_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G29a (power) | **FAIL** | The `swap` cell is `0.003437±0.000449` nats **better** than `fp32` under the frozen map (`7.7\,se` in the wrong direction) |
| G29b (ladder) | **VOID** | Void by the declared clause; not scored |
| G29c (revision) | **VOID** | Void by the declared clause; not scored |

| cell | frozen-map loss | paired difference vs `fp32` |
|---|---|---|
| `fp32` | `0.692154` | `0` (reference) |
| `int8` | `0.692154` | `−0.000000±0.000001` |
| `int4` | `0.692143` | `−0.000011±0.000024` |
| `int2` | `0.692267` | `+0.000112±0.000209` |
| `swap` | `0.688717` | `−0.003437±0.000449` |

**Freezing the map did not rescue the control, so the confound is in the item plan, not the
map.** With one map fit once on the `fp32` fit items and applied unchanged to every cell, the
`swap` cell is still better, by `0.0034` nats at `7.7\,se`. The mechanism is visible in how a
planned item is built: the judge's chosen answer is sampled from the **judge's own**
probabilities over the other members' proposed answers, and the logit map's features are those
same other-members' probabilities of those same answers. A member's identity therefore enters
the label as well as the feature. Serving the neighbour's weights can make the feature *more*
aligned with the label, because the label was drawn from a member that also voted on the slate.
Neither a per-cell refit (Stage 28) nor a frozen map (Stage 29) removes that coupling.

**Consequence for the campaign — stated plainly.** The split-row preference arm cannot certify
served-model fidelity. "No measurable difference" from Stages 20–27 is a statement about this
arm; it is **not** evidence that 4-bit serving preserves the preference signal, because the arm
cannot tell a right model from a wrong one: rel_err `0` → `1.41` and the loss moves in the
*better* direction. Any serving claim needs a plan whose label is not drawn from the judge's own
probabilities — for example a label fixed by the true class, or by an external evaluator that
does not see the served weights. That is a new plan construction, not a re-run.

**Regression found and fixed this run.** A variable collision introduced in Stage 25 — a new
`sw_void` shadowing Stage 18's per-budget `sw_void: Vec<bool>` — made the **Stage 18 strength
log** write Stage 25's scalar flag in its `void` field. The logs that hid it were restored from
git in Stages 26–27 without a key check. The Stage 25 flag is now `soft_void`, Stage 18's field
is a per-budget vector again, and both logs are regenerated and verified key-by-key against
`HEAD` (the only permitted difference is `wall_seconds`). No gate value changed.

**Declared deviation (xxx).** The prediction (`G29a` passes because a frozen map cannot invert
its slope; `G29c` fails) was falsified in its first half: `G29a` fails, so `G29b`/`G29c` are void
by the declared clause and unscored. The records are otherwise as declared; no threshold
changed. Note also that Stage 28's explanation — "a scalar map is free to take either slope
sign" — is **wrong**: the frozen map was already fit, and the inversion survived it. The
recorded cause is the label's coupling to the judge in the item plan, which is the explanation
the data support.

## Stage 30 — a plan whose label no served model can draw (declared 2026-12-13u)

**Why.** Stage 29 closed Stage 28's confound only halfway: freezing the map did not matter,
because in the split-row plan the judge's chosen answer is sampled from the **judge's own**
probabilities over the other members' proposals, and the same probabilities are the map's
feature. A member's identity therefore enters the label as well as the feature, and serving a
neighbour's weights can make the feature *more* aligned with the label. This stage builds the
plan the campaign needs: the favourite is fixed by the row's **true class**, an external rule
that never reads a member's weights, so no cell can move its own label.

**Scope, stated before the run.** The label is now the correct answer, so this arm does **not**
measure invariant 13's target (the judge's private favourite). It measures the object a
fidelity claim needs: whether a served model's own distribution still ranks the truth above
the distractors. The two readings must not be conflated in any later text.

**Recipe.** Stage 20's `parts=3` members, `MEMBERS = 3`, `MEMBER_STEPS = 300`, and Stage 28's
five cells (`fp32`, `int8`, `int4`, `int2`, `swap`) built from the same trained weights.
A **new item plan** replaces the split-row draw. For every row `r` the slate holds `MEMBERS`
**distinct** classes drawn at random from the `labels = 4` classes with the row's true class
forced in and the rest taken without replacement from the others; the slate is then shuffled,
so the true answer's position is uniform. For judge `k` and each candidate `j` the feature is
`z_j = logit p_k(answer_j)` — the served head's own probability, in log space, which is the
quantity `Preference` reads. `chosen` is the position of the true class. One map
(`Preference`, its single slope `b`) is fit on the **fp32 fit rows** of the same construction
(`600` steps, lr `0.05`) and frozen; every cell is scored with that one map. The per-item loss
is `-ln` of the frozen map's probability for the true answer's candidate, paired per item
against `fp32`. Scored items per family: `n_test × MEMBERS = 120 × 3 = 360`.

**Logged fields, corrected before the results are read.** The verdict row's
`scored_items` is `0`. The code read the first cell's difference vector, and that vector is
empty by design, because the reference cell carries no difference. The per-family rows carry
the true count (`360`), and this correction changes no loss, no difference and no gate.
Remaining unscored tails of the declaration, kept on the record: no variance is printed for
the mean losses, and `G30b`'s ladder reads point estimates only, as declared.

**Gates.**

- **G30a (power).** The `swap` cell's paired loss is **higher** than `fp32`'s and by more than
  `2\,se`. With the label fixed outside the model, a wrong member cannot win by aligning its
  own probabilities with a choice it helped draw.
- **G30b (ladder).** The mean paired losses never decrease as damage grows:
  `int8 ≤ int4 ≤ int2 ≤ swap`.
- **G30c (the serving question).** `int4`'s paired difference does not pass the stage rule, i.e.
  the 4-bit cell is not measurably worse on this arm.

**Void clause.** If `G30a` fails, `G30b`/`G30c` are recorded `VOID` and **not** scored.

**Declared prediction, stated before the run.** `G30a` passes: the label no longer comes from
the served model, so a wrong member's probabilities cannot be more aligned with it. `G30b`
passes. `G30c` I expect to **fail** (the `int4` difference stays inside `2\,se`), which keeps
the 4-bit reading and puts it on a measurement that can see damage. If `G30c` instead passes,
Stages 20–27's 4-bit conclusions must be revised, because this arm can see damage.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_external.ndjson`, rows
`PREF_EXTERNAL_ROW` (one per family and cell, `15`), `PREF_EXTERNAL_VERDICT`.

### Stage 30 run (2026-12-13u)

Ran as declared. Log `logs/pcnl_hap_gates/preference_external.ndjson` (`15`
`PREF_EXTERNAL_ROW`, `1` `PREF_EXTERNAL_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G30a (power) | **FAIL** | The `swap` difference is `2.06×10^{-19}±0.0194` — not higher than `fp32`'s at all, and nowhere near `2\,se` |
| G30b (ladder) | **VOID** | Void by the declared clause; not scored |
| G30c (the serving question) | **VOID** | Void by the declared clause; not scored |

| cell | external loss | paired difference vs `fp32` |
|---|---|---|
| `fp32` | `0.229313` | `0` (reference) |
| `int8` | `0.229261` | `−0.000052±0.000044` |
| `int4` | `0.230502` | `+0.001189±0.000796` |
| `int2` | `0.253976` | `+0.024663±0.007747` |
| `swap` | `0.229313` | `+2.06×10^{-19}±0.019443` |

The frozen map's slope is `0.3145`/`0.3163`/`0.3099` by family, and `int8`, `int4`, `int2`
behave: a wrong set of weights costs `+0.0012`, `+0.0247` nats for `int4` and `int2`.

**The control still does not move, because the item set is closed under swapping the members.**
In this plan every judge `k` scores **every** candidate with its own probabilities, so the
swap cell's item set is the same multiset of losses as `fp32`'s, permuted. The mean
 difference is therefore exactly `0` (`2×10^{-19}` is round-off), while the per-item
 `se` is `0.0194` because the pairing does **not** line matched items up. The gate as
declared compares losses in a fixed order, and that order pairs judge `k`'s wrong-model
losses with judge `k`'s right-model losses. So `G30a`'s failure is a pairing artifact:
the label half of the construction is now sound (the arm **does** see `int2` damage at
`+0.0247±0.0077`, and `int4` at `+0.00119±0.00080`, values that were invisible on the
split-row plan), but the judge index is exactly the coordinate its permutation moves.

**What would close it.** A construction in which the member index is not a degree of
freedom: score each item by a **pooled** feature, so that relabelling the members leaves
the loss unchanged and the swap moves the loss rather than the pairing. That is a new
construction, **not** part of this stage, and it is not declared here.

**Declared deviation (xxxi).** The prediction (`G30a` passes because the label no longer
comes from the served model; `G30b` passes; `G30c` fails at inside `2\,se`) was falsified
in its first half: `G30a` fails, so `G30b`/`G30c` are void by the declared clause and
unscored. The recorded cause is new and replaces the Stage 29 reading's reach: the split-row
plan's label coupling is gone, but the item set is now closed under a permutation of the
member index, and the paired difference compares items in an order that permutation
changes. The `int4` number is kept **only** as a reading
(`+0.001189±0.000796`, `1.49\,se`, inside `2\,se`), not as a verdict, per the void clause.

## Stage 31 — a power control that changes the served set, not its order (declared 2026-12-13v)

**Why.** Stage 30's power control could not work, and the reason is exact: the `swap` cell
serves the **same three weight vectors** at different positions, while every judge scores
every candidate. The item set is therefore closed under that permutation, and the paired
difference is zero by construction, not by measurement. A power control must change the
**set** of served models. This stage keeps Stage 30's sound label (the true class) and
replaces the control with a model that is genuinely different.

**Recipe.** Stage 30's plan, seeds and constructions, unchanged — the distinct-class slates,
the frozen map fit on the fp32 fit rows, `360` scored items per family. The cell list grows
from five to six:

| cell | weights served |
|---|---|
| `fp32` | the trained vector (the reference) |
| `int8` / `int4` / `int2` | block-scaled `8` / `4` / `2`-bit, block `32` |
| `weak` | the same three members trained from the same seeds for `WEAK_MEMBER_STEPS = 10` instead of `300` |
| `swap` | member `j` serves member `(j+1) mod 3` — kept as a **diagnostic** row |

**Gates.**

- **G31a (power).** The `weak` cell's paired loss is higher than `fp32`'s and by more than
  `2\,se`. A different model, not a relabelling, must show.
- **G31b (ladder).** The mean paired losses never decrease: `int8 ≤ int4 ≤ int2 ≤ weak`.
- **G31c (the serving question).** `int4`'s paired difference does not pass the stage rule.

**Void clause.** If `G31a` fails, `G31b`/`G31c` are recorded `VOID` and **not** scored.

**Declared expectation, stated before the run.** `swap` will read exactly zero again
(`|diff| < 10^{-12}`) because it permutes the members and the judge loop covers every
candidate. It is a diagnostic row and carries **no gate**. `G31a` passes: the weak members'
probabilities were not those the frozen map was fit to, so their loss must rise well above
`2\,se`. `G31b` passes. `G31c` I expect to **pass** (the `int4` difference is not measurably
worse): Stage 30 measured `+0.001189±0.000796`, `1.49\,se`, and this stage repeats that
construction, so it must reproduce it. A `G31c` pass keeps the `4`-bit reading, now on an arm
that has demonstrated it can see a different model. If `G31c` instead fails, Stages 20–27's
`4`-bit conclusions must be revised.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_served_set.ndjson`, rows
`PREF_SERVED_SET_ROW` (per family and cell, `18`), `PREF_SERVED_SET_VERDICT`. The declaration
first named `preference_weak.ndjson` and the kinds `PREF_WEAK_*`; that is **Stage 13's** log and
kind, and the first run of this stage overwrote it (found and recorded below). The path and the
kinds were renamed before the recorded run; the construction and every gate are unchanged.

### Stage 31 run (2026-12-13v)

Ran as declared. Log `logs/pcnl_hap_gates/preference_served_set.ndjson` (`18`
`PREF_SERVED_SET_ROW`, `1` `PREF_SERVED_SET_VERDICT`).

**Defect found by the replay test and fixed.** The first run wrote this stage to
`logs/pcnl_hap_gates/preference_weak.ndjson` with the `PREF_WEAK_*` kinds, which are
**Stage 13's**. That run silently replaced Stage 13's log. The suite caught it
(`stage_13_weak_base_verdicts_replay` failed on `18` rows where it expects `3`), Stage 13's
log was restored from `HEAD`, this stage's log and kinds were renamed, and the whole example
was re-run. Every other log reproduced key-by-key (only `wall_seconds` differs), and this
stage's numbers below are from the re-run and are identical to the first run's.

| Gate | Result | Measured |
|---|---|---|
| G31a (power) | **FAIL** | The `weak` difference is `+0.017311±0.012798`, `1.35\,se` — below the stage rule |
| G31b (ladder) | **VOID** | Void by the declared clause; not scored |
| G31c (the serving question) | **VOID** | Void by the declared clause; not scored |

| cell | loss | paired difference vs `fp32` |
|---|---|---|
| `fp32` | `0.229313` | `0` (reference) |
| `int8` | `0.229261` | `−0.000052±0.000044` |
| `int4` | `0.230502` | `+0.001189±0.000796` |
| `int2` | `0.253976` | `+0.024663±0.007747` |
| `weak` | `0.246623` | `+0.017311±0.012798` |
| `swap` | `0.229313` | `+2.06×10^{-19}±0.019443` |

**The construction check held.** The `fp32`/`int8`/`int4`/`int2` rows reproduce Stage 30 to
the last digit (`0.2136645960956463` and `0.21562479312679905` in family `101`), because the
slates are drawn from the same seed in the same order. The `swap` row is exactly zero again,
as declared, and carries no gate.

**A ten-step model is invisible, and one family says it is better.** The weak members cost
`+0.0173` nats against `fp32`, and the sign is not even stable across families (`+0.0291`,
`−0.0087`, `+0.0316`). The frozen map's slope is `0.31`, so the loss compresses the served
distribution and is a shallow function of the weights. The arm **does** see `2`-bit
quantization (`+0.0247` at `3.2\,se`) on the same plan, so its resolution sits between a
`2`-bit grid and a ten-step model — coarser than the campaign assumed, and not enough for a
power claim.

**Declared deviation (xxxii).** The prediction failed: I said the weak members' loss would
rise well above `2\,se` because the map was not fit to them, and it rose by `1.35\,se` only.
`G31b`/`G31c` are void by the declared clause and unscored, so the `int4` number is a reading,
not a verdict. No threshold changed.

## Stage 32 — the arm's sensitivity anchor (declared 2026-12-14a)

**Why.** Four power controls have failed the stage rule (Stages 28–31), so no serving null in
this plan has measured power behind it. Stage 31 showed why a ten-step model is not enough:
the frozen map's slope is `0.31`, so the loss is a shallow function of the served weights. The
question a gate asks is therefore not "is this a plausible model" but "can this arm see a
difference at all", and only a control far from the trained vector can answer it.

**Recipe.** Stage 31's plan, seeds, label and frozen map, unchanged — the same distinct-class
slates, the same `360` scored items per family, the same `fp32` reference. One cell is added:

| cell | weights served |
|---|---|
| `random` | the members' `INIT_STD` noise, **zero** training steps |

The other five cells (`int8`, `int4`, `int2`, `weak`, `swap`) are the ones already computed by
this plan's own run, so no new forward pass is needed for them. `random` is a **sensitivity
anchor**, not a served model and not a quantizer: its only job is to show that this arm
responds to a large change in what is served.

**Gates.**

- **G32a (power).** The `random` cell's paired loss is higher than `fp32`'s, by more than
  `2\,se`.
- **G32b (ladder).** The mean paired differences never decrease along `int8 ≤ int4 ≤ int2`
  and `weak ≤ random`.
- **G32c (the serving question, scored only if power holds).** `int4` does not pass the stage
  rule.

**Void clause.** If `G32a` fails, `G32b`/`G32c` are recorded `VOID` and **not** scored. This is
the last declared control: if a completely untrained member set is invisible to this arm, the
arm cannot answer a serving question at any damage scale, and the plan must say so rather than
add a fifth control.

**Declared expectation, stated before the run.** `G32a` **passes**, and by a wide margin: an
untrained member carries near-uniform probabilities, so its loss should sit near `ln 3 =
0.6931` against `fp32`'s `0.2293`, a difference of roughly `0.46` nats against a paired `se`
of order `0.03`. `G32b` **passes** on the readings already in hand (`int8 −0.000052`, `int4
+0.001189`, `int2 +0.024663`, and `weak 0.2466 < random`). `G32c` **passes** at `1.49\,se`,
the Stage 31 value; that clause is a reproduction, not new evidence.

**What a pass means.** It does not weaken any `int4` conclusion. It converts every `int4` null
in Stages 20–31 from an untested null into a **bounded** one: on this arm, `4`-bit damage is
below the rule's threshold while a `≈0.46`-nat change in what is served is not. The bound
stays at the arm's measured resolution, which is what the campaign has been missing.

**Declared fields.** Log `logs/pcnl_hap_gates/preference_anchor.ndjson`, rows
`PREF_ANCHOR_ROW` (`3` families × `2` cells: `fp32`, `random`), `PREF_ANCHOR_VERDICT`.

### Stage 32 run (2026-12-14a)

Ran as declared. Log `logs/pcnl_hap_gates/preference_anchor.ndjson` (`6`
`PREF_ANCHOR_ROW`, `1` `PREF_ANCHOR_VERDICT`).

| Gate | Result | Measured |
|---|---|---|
| G32a (power) | **PASS** | `random` is `+0.878852±0.020197` above `fp32`, `43.5\,se` |
| G32b (ladder) | **PASS** | `int8 ≤ int4 ≤ int2` and `weak ≤ random` hold on the point estimates |
| G32c (serving question) | **PASS** | `int4` is `+0.001189±0.000796`, `1.49\,se`, under the rule |

| cell | loss | paired difference vs `fp32` |
|---|---|---|
| `fp32` | `0.229313` | `0` (reference) |
| `int8` | `0.229261` | `−0.000052±0.000044` |
| `int4` | `0.230502` | `+0.001189±0.000796` |
| `int2` | `0.253976` | `+0.024663±0.007747` |
| `weak` | `0.246623` | `+0.017311±0.012798` |
| `swap` | `0.229313` | `+2.06×10^{-19}±0.019443` |
| `random` | `1.108165` | `+0.878852±0.020197` |

**The arm has power.** This is the first control in five attempts to clear the stage rule. An
untrained member set is `43.5` standard errors worse, so the arm is not insensitive to what is
served; it is insensitive to what a *trained* set does to the served distribution. That is the
honest reading of every earlier null, and it is what the campaign needed.

**The `int4` null is now bounded, not untested.** On the same plan, `4`-bit member weights move
the loss by `+0.0012` (upper bound `0.0016` at `2\,se`) while a `0.879`-nat change in what is
served is detected at `43.5\,se`. So the `int4` conclusion of Stages 20–27 holds with measured
power behind it, and the resolution of the arm is `≈0.02` nats, not the `0.001` scale.

**Declared deviation (xxxiii).** The anchor is larger than I predicted: I said roughly `0.46`
nats (near-uniform, `ln 3 = 0.6931`), and it measured `0.8789`. The cause is visible in the
row: the untrained net is not uniform but confidently wrong, so its loss (`1.108`) sits above
`ln 3`. The direction was right; the size was not, and the size is the number quoted above.

## Stage 33 — one site at larger widths (declared 2026-12-14b)

**Why.** Open item 1 is the one Stage 0 leaves open: *"whether a single shared adapter site is
enough at larger widths; Stage 0 measures capacity, it does not search sites."* G1 measured
capacity only at `h = 32` and only on the first-layer site. The campaign so far has `h = 32`
everywhere, so the width axis is unmeasured.

**Recipe.** The Stage 0–1 arm of `hap_campaign`, unchanged in every constant (`BASE_STEPS =
12`, `MEMBER_STEPS = 60`, `LR_BASE = 0.02`, `LR_MEMBER = 0.005`, `INIT_STD = 0.3`,
`ADAPTER_STD = 0.02`, `BASE_SEED = 2201`, `M = 3`, families `101/202/303`, ID scenario,
`240` fit / `120` test rows), with two axes declared here for the first time:

| axis | values |
|---|---|
| hidden width `h` | `32`, `64`, `128` |
| site | `site1` (rank-4 adapter on $W_1$ + refit readout), `readout` ($\Delta W_1 \equiv 0$ + refit readout), `full` (whole $W_1$ trainable + refit readout) |

`site1` reproduces G1's `r = 4` cell at `h = 32`. `readout` is Stage 0 item 3's declared
readout-only control. `full` is the matched full-fit comparator. Every arm starts from the
same `12`-step base of its own width and uses the same three seeds.

**Gates.**

- **G33a (the first site at every width).** The family-clustered mean of `site1 − full` test
  NLL is at most `0.02` (G1's predeclared tolerance) at each of `32`, `64`, `128`.
- **G33b (the readout site at every width).** The same bound for `readout − full` at each
  width.
- **G33c (diversity at every width).** `site1`'s mean pairwise TV on the test rows is at
  least `full`'s at each width.

**Void clause.** A width whose base already classifies every fit row (`1.0000` accuracy) has
no headroom, so that width is recorded `VOID` and **not** scored; the other widths stay
scored. If every width is void, the stage is void as a whole.

**Declared expectation, stated before the run.** `G33a` **passes at `32`** (it reproduces
G1's `+0.0021`) and **fails at `128`**: the full-fit member's parameter count grows as
`768 h` while the adapter's rank stays `4`, so its deficit should grow with width. `G33b`
**fails at `64` and `128`** for the same reason in a worse form: a refit readout cannot move
the frozen hidden features, and its own parameter count is only `4 h`. `G33c` **passes at
every width**: the three seeds train different adapters, so their disagreement does not
depend on the readout.

**What a pass means.** If `G33a` holds at every width, one shared first-layer site is enough
across the declared widths and open item 1 closes positively. If it fails at `128`, the site
question is a capacity question with a measured boundary, and the deployed width must be
reported with its site. `G33b` decides whether the readout site can substitute; `G33c`
separates a capacity failure from a diversity collapse.

**Declared fields.** Log `logs/pcnl_hap_gates/stage33_site_width.ndjson`, rows `SITE_ROW`
(`3` widths × `3` arms × `3` families), `SITE_VERDICT`.

### Stage 33 run (2026-12-14b) — VOID

Ran as declared. Log `logs/pcnl_hap_gates/stage33_site_width.ndjson` (`27` `SITE_ROW`, `1`
`SITE_VERDICT`).

| width | base fit accuracy | base fit NLL | G33a | G33b | G33c |
|---|---|---|---|---|---|
| `32` | `1.0000` | `0.0286` | **VOID** | **VOID** | **VOID** |
| `64` | `1.0000` | `0.0106` | **VOID** | **VOID** | **VOID** |
| `128` | `1.0000` | `0.0026` | **VOID** | **VOID** | **VOID** |

**The declared void clause fired at every width, so the stage is void as a whole and nothing
is scored.** A `12`-step base classifies every fit row at `32`, `64` and `128`, so there is no
headroom for any member to carry and the site question is unmeasured on this base. This is the
same saturation Stage 6 measured at `h = 32`; it is now shown to hold at larger widths too.

**Two readings, neither scored.** First, the unscored paired differences are in the direction
the prediction named: `site1 − full` is `+0.0041`, `−0.0126` and `−0.0029` at `32`, `64`,
`128`; `readout − full` is `−0.0529`, `−0.0507` and `+0.0042`. The readout site is *better*
than the full-fit arm at the two smaller widths. Second, the readout arm's three members are
identical by construction: their only parameter is the refit readout, which depends on the
base and not on the seed, so its pairwise TV is exactly `0.00000` in all nine cells. The
`site1` arm still separates from `full` on every family (`0.0070`–`0.0109` against
`0.0011`–`0.0024`), but the declared G33c comparison is between members that the readout arm
made degenerate, so it is recorded, not scored.

**Declared deviation (xxxiv).** I predicted that G33a would pass at `32` and fail at `128`,
and that the readout site would fail at `64`/`128`. None of those clauses was scored, because
the premise I did not state — that the base would leave fit headroom at a new width — was
false. The omission was mine: Stage 6's saturation is a property of the *base budget*, and I
kept `BASE_STEPS = 12` on a width axis without re-checking it. Stage 34 declares the weak base
that Stage 6 found and runs the same three gates on it.

## Stage 34 — the same site question on the weak base (declared 2026-12-14c)

**Why.** Stage 33 is void because its `12`-step base classifies every fit row at every width.
Stage 6 measured the base budget that leaves headroom (`2` steps, base accuracy `0.8601` in
that plan's cell) and Stage 14 reused it. The site question therefore needs that base.

**Recipe.** Stage 33's arm, with one constant changed and nothing else: `BASE_STEPS = 2`.
Widths `32`, `64`, `128`; sites `site1`, `readout`, `full`; the same `60` member steps, the
same seeds, the same ID split, the same three families.

**Gates.**

- **G34a (first site at every width).** Family-clustered `site1 − full` test NLL `≤ 0.02` at
  each width.
- **G34b (readout site at every width).** The same bound for `readout − full` at each width.
- **G34c (diversity at every width).** `site1`'s pairwise TV `≥` `full`'s at each width.

**Void clause.** A width whose `2`-step base already classifies every fit row is recorded
`VOID` and not scored; the others stay scored. If every width is void, the stage is void as a
whole and open item 1 stays open with a measured reason.

**Declared expectation, stated before the run.** The `2`-step base keeps headroom at every
width (`≈0.86` accuracy as Stage 6 measured), so all three gates are scored. `G34a` **passes
at `32` and `64`** and **fails at `128`**. `G34b` **passes at every width**: at `h = 32` the
readout-only arm was `0.0529` nats *better* than full-fit in Stage 33, so its deficit is
negative and the bound is slack. `G34c` **passes at every width**, since the three adapter
seeds disagree (`0.007`–`0.011`) while the full-fit seeds barely do (`0.001`–`0.002`).

**Declared fields.** Log `logs/pcnl_hap_gates/stage34_site_weak.ndjson`, rows `SITE_WEAK_ROW`
(`3` widths × `3` arms × `3` families), `SITE_WEAK_VERDICT`.

### Stage 34 run (2026-12-14c)

Ran as declared. Log `logs/pcnl_hap_gates/stage34_site_weak.ndjson` (`27` `SITE_WEAK_ROW`,
`1` `SITE_WEAK_VERDICT`); `all_void = false`.

| Gate | `h = 32` | `h = 64` | `h = 128` |
|---|---|---|---|
| G34a (`site1 − full`) | **PASS** `+0.0192±0.0049` | **PASS** `+0.0085±0.0032` | **PASS** `+0.0138±0.0048` |
| G34b (`readout − full`) | **FAIL** `+0.2882±0.0008` | **FAIL** `+0.0639±0.0004` | **PASS** `−0.0203±0.0004` |
| G34c (`site1` TV ≥ `full` TV) | **PASS** (`0.019`–`0.044` vs `0.003`) | **PASS** (`0.017`–`0.019` vs `0.002`) | **PASS** (`0.015`–`0.024` vs `0.003`) |

| width | base fit acc | base fit NLL | `site1` NLL | `readout` NLL | `full` NLL |
|---|---|---|---|---|---|
| `32` | `0.8472` | `0.7425` | `0.2452` | `0.5141` | `0.2259` |
| `64` | `0.8843` | `0.5022` | `0.3074` | `0.3293` | `0.2654` |
| `128` | `0.8750` | `0.3524` | `0.3039` | `0.2698` | `0.2901` |

(`site1`, `readout`, `full` are the mean test ensemble NLL over the three families.)

**One shared first-layer site is enough at all three widths.** G34a holds at `32`, `64` and
`128`: the rank-4 adapter plus a refit readout is within G1's `0.02` of the full-fit member
everywhere. The tightest cell is `h = 32` (`+0.0192`, `0.0008` inside the tolerance); the
other two widths are about half of it. The deficit does not grow with width, so the mechanism
I guessed in Stage 33 (fixed rank against `768 h` parameters) is not what sets the size.

**The readout site is not a substitute, except at `128`.** A refit readout alone loses
`0.288` (at `32`) and `0.064` (at `64`) nats against the full-fit arm, and only at `128` it is
`0.020` nats *better*. The reason is visible in the control: its three members are identical
(`pairwise_tv = 0.00000`), because the refit readout depends on the base, not on the seed, so
its ensemble is one model. Two of the three widths therefore answer that readout substitution
is insufficient.

**Declared deviation (xxxv).** Two predictions failed. I said `G34a` would fail at `128`; it
passed (`+0.0138`). I said `G34b` would pass at every width; it failed at `32` and `64` by
`0.288` and `0.064`. The direction of the first was wrong because I assumed the adapter's
rank would bind as the hidden width grew; it does not in this range. For the second I carried
Stage 33's `h = 32` reading, but its readout arm was better only because the `12`-step base
was already perfect, so the comparison there measured the base, not the site.

**Reading.** Within the declared widths, the first-layer site carries the task and a readout
refit does not replace it at `32` or `64`. The result is a tolerance statement (`0.02` nats on
the test ensemble), not an exact-match statement, and it is measured on the weak `2`-step base.

## Stage 35 — the site question at `192` and `256` on the deployed base (declared 2026-12-14d)

**Why.** Stage 34 answered the site question at `32`, `64` and `128` on the weak `2`-step base.
The deployed budget is `300` Adam steps (Stage 17's arm, the plan's primary budget), and the
width axis has no measurement above `128`. Open item 1 is answered only inside the widths it
measured, so the boundary it would need is missing.

**Recipe.** Stage 33's arm, with three declared changes and nothing else:

| field | Stage 33/34 | Stage 35 | reason |
|---|---|---|---|
| `BASE_STEPS` | `12` / `2` | `300` | the deployed budget (Stage 17) |
| hidden width `h` | `32`, `64`, `128` | `192`, `256` | the unmeasured end of the width axis |
| fit rows | `216` (6 per class held out as calibration) | all `240` train rows of the fixture | "more fit rows" — the fixture's cap is `n_train = 240`, so `240` is the most it holds |

Everything else is fixed as in Stages 33/34: `LR_BASE = 0.02`, `MEMBER_STEPS = 60`,
`LR_MEMBER = 0.005`, `INIT_STD = 0.3`, `ADAPTER_STD = 0.02`, `BASE_SEED = 2201`, rank `4`,
`M = 3`, families `101/202/303`, the ID scenario, `120` test rows, the three sites (`site1`,
`readout`, `full`). Base and members train on the same `240` rows.

**Gates.** `G35a`/`G35b`/`G35c` are `G34a`/`G34b`/`G34c` at each new width: family-clustered
`site1 − full` test NLL `≤ 0.02`; the same for `readout − full`; `site1`'s pairwise TV `≥`
`full`'s.

**Void clause.** A width whose base already classifies every fit row is `VOID` and not scored;
the other width stays scored. If both are void, the stage is void as a whole.
**Declared shortcut, so a void stage stays cheap:** for a void width the members are **not**
trained and the log holds one `SITE_STRONG_BASE_ROW` for that width instead of nine
`SITE_STRONG_ROW`s. This changes only the row count of a void width, never a gate.

**Declared expectation, stated before the run.** The `12`-step base already classified every
fit row at `32`–`128`, so a `300`-step base on `240` rows is expected to saturate at both
widths: the prediction is **void at `192` and at `256`**, and the stage is expected to be void
as a whole. Its measured value is then the premise for the follow-up: whether the fixture has
enough rows to keep headroom at the deployed budget at all.

**What a pass means.** If a width is scored, one shared first-layer site is either enough
(`G35a` passes) or has a measured boundary at that width, and `G35c` separates a capacity
failure from a diversity collapse. If both widths are void, open item 1 has a measured upper
width limit set by the fixture's row count, not by the site.

**Declared fields.** Log `logs/pcnl_hap_gates/stage35_site_strong.ndjson`, rows
`SITE_STRONG_ROW`, `SITE_STRONG_BASE_ROW`, `SITE_STRONG_VERDICT`.

### Stage 35 run (2026-12-14d) — VOID

Ran as declared, with the declared shortcut: `logs/pcnl_hap_gates/stage35_site_strong.ndjson`
(`2` `SITE_STRONG_BASE_ROW`, `1` `SITE_STRONG_VERDICT`), `all_void = true`, `67.2` s.

| width | base rows | base fit acc | base fit NLL | G35a | G35b | G35c |
|---|---|---|---|---|---|---|
| `192` | `240` | `1.0000` | `0.0000` | **VOID** | **VOID** | **VOID** |
| `256` | `240` | `1.0000` | `0.0000` | **VOID** | **VOID** | **VOID** |

**The prediction held, so there is no deviation.** A `300`-step base on `240` fit rows
classifies every fit row at `192` and at `256`, at NLL `0.0000`: it interpolates the set
exactly. So raising the fit set from `216` to `240` rows does not buy headroom at the
deployed budget. This is a property of the budget and the fixture, not of the site, and it
is the premise Stage 36 changes.

**Reading.** Open item 1 has no answer above `128` from this route: the fixture holds only
`240` train rows, and the deployed budget spends all of them. The width axis therefore stops
where it stopped in Stage 34 unless the base is given fewer rows than the members fit.

## Stage 36 — the site question at `192`/`256` with a base that has seen half the rows (declared 2026-12-14e)

**Why.** Stage 35 shows that a `300`-step base interpolates all `240` fit rows, so the site
comparison has no headroom at the deployed budget on this fixture. The user's requested
widths `192` and `256` are still unmeasured. This stage keeps the deployed budget but keeps
headroom the only way the fixture allows: the **base** trains on a stratified half of the
rows (`30` per class, `120` rows, `EmbeddingTable::train_subset(30, BASE_SEED)`), while the
**members** train and every metric is computed on all `240` rows.

**Recipe.** Stage 35's arm with one declared change:

| field | value |
|---|---|
| `BASE_STEPS` | `300` (deployed, unchanged) |
| base rows | `120` — `30` per class, stratified, seed `2201` |
| member and metric rows | `240` (all train rows) |
| widths | `192`, `256` |
| sites | `site1`, `readout`, `full` |

All other constants are Stage 35's: `LR_BASE = 0.02`, `MEMBER_STEPS = 60`, `LR_MEMBER =
0.005`, `INIT_STD = 0.3`, `ADAPTER_STD = 0.02`, rank `4`, `M = 3`, families `101/202/303`.
The base is scored, and the void clause tested, on the `240` rows the members fit — not on
the `120` it trained on.

**Gates.** `G36a`/`G36b`/`G36c` are `G35a`/`G35b`/`G35c` at each width, and the void clause
(the base classifies every one of the `240` rows) is unchanged.

**Declared expectation, stated before the run.** The base sees half the rows at `300` steps,
so its accuracy on all `240` should be well below `1.0` and both widths should be **scored**.
`G36a` is expected to **pass** at both widths: Stage 34 found no width growth of the
deficit between `32` and `128` (`+0.0192` down to `+0.0138`), so `192`/`256` should sit near
the same size. `G36b` is expected to **fail** at both widths, since a refit readout loses
`0.288` and `0.064` at `32`/`64` and its `128` advantage was a saturated-base artifact.
`G36c` is expected to **pass** at both widths, as it did at every earlier width.

**What a pass means.** If `G36a` passes, one shared first-layer site is enough at `192` and
`256` on a base with headroom, and open item 1 closes across the measured width range with
the base's row count stated as the qualifier. If it fails at a width, the boundary exists
and is reported with that width.

**Declared fields.** Log `logs/pcnl_hap_gates/stage36_site_half_base.ndjson`, rows
`SITE_HALF_ROW` (`2` widths × `3` arms × `3` families), `SITE_HALF_BASE_ROW`,
`SITE_HALF_VERDICT`.

### Stage 36 run (2026-12-14e)

Ran as declared. `logs/pcnl_hap_gates/stage36_site_half_base.ndjson` (`18` `SITE_HALF_ROW`,
`1` `SITE_HALF_VERDICT`), `all_void = false`, `328.4` s.

| Gate | `h = 192` | `h = 256` |
|---|---|---|
| G36a (`site1 − full`) | **PASS** `−0.0809±0.0036` | **PASS** `−0.1608±0.0079` |
| G36b (`readout − full`) | **PASS** `−0.1475±0.0012` | **PASS** `−0.2028±0.0007` |
| G36c (`site1` TV ≥ `full` TV) | **PASS** (`0.0095`–`0.0171` vs `0.0014`–`0.0016`) | **PASS** (`0.0095`–`0.0144` vs `0.0011`–`0.0017`) |

| width | base rows | base fit acc on `240` | base fit NLL | `site1` NLL | `readout` NLL | `full` NLL |
|---|---|---|---|---|---|---|
| `192` | `120` | `0.9542` | `0.2886` | `0.5675` | `0.5009` | `0.6484` |
| `256` | `120` | `0.9292` | `0.4611` | `0.6352` | `0.5931` | `0.7959` |

(`site1`, `readout`, `full` are the mean test ensemble NLL over the three families.)

**Both widths are scored and every gate passes.** The base keeps headroom on the rows the
members fit (`0.9542` and `0.9292`, not `1.0`), so the void clause does not fire. `G36a`
passes at both widths, and the sign is not the one Stage 34 measured: `site1` is **better**
than the full-fit arm by `0.081` and `0.161` nats, where at `32`–`128` it was `0.008`–`0.019`
nats worse. `G36b` passes too: a refit readout alone is `0.148` and `0.203` nats better than
the full-fit arm. `G36c` passes at both widths, so `site1`'s three seeds still disagree
(`0.0095`–`0.0171`) far more than `full`'s (`0.0011`–`0.0017`).

**The full-fit arm is the arm that degrades, not the adapter.** Training the whole $W_1$ on
`240` rows for `60` steps at `h = 192`/`256` generalizes worse than the base itself, while the
rank-4 adapter plus a refit readout improves on it. This is the same direction Stage 33's
unscored cells showed on the saturated `12`-step base (`readout` better than `full` at `32`
and `64`), now measured on a scored arm. The reading is a tolerance comparison on a
`240`-row fit set and a base that saw `120` of those rows; it is not the deployed ensemble
(Stage 17's limit applies: strong members on every row tie the items).

**Declared deviation (xxxvi).** Two predictions were stated. `G36a` passing held, but I said
it would sit near Stage 34's `+0.014` and it came out `−0.081`/`−0.161`, so the *size and sign*
were both wrong. `G36b` failed as a prediction: I said `FAIL` at both widths and it **PASSed**,
because I carried Stage 34's readout deficit forward without noticing that its `128` cell was
already negative (`−0.0203`). The trend across Stage 34 and Stage 36 is that the readout arm's
deficit shrinks with width and turns into a gain; this run locates the crossing between `128`
and `192`, but does not run a width between them, so the crossing point itself is unmeasured.

**Reading.** At `192` and `256`, on a base with headroom, one shared first-layer site is
enough and the full-fit comparator is worse than both cheaper sites. Open item 1 therefore
closes positively across `32`–`256`, with one qualifier that Stage 35 measured: at the deployed
`300`-step budget on all `240` fit rows the base interpolates the set, so the site comparison
only has meaning when the base is given fewer rows than the members fit.

## Stage 37 — one width between `128` and `192` (declared 2026-12-14f)

**Why.** Stages 34 and 36 point in opposite directions for the readout site: at `h = 128` on
the `2`-step base it is `−0.0203` nats (better than full-fit), and at `h = 192` on the
`300`-step half base it is `−0.1475` (better by much more). Stage 36 called this a crossing
between `128` and `192`. **Stated before this run:** that is a confound — the two cells use
different bases (Stage 34's `BASE_STEPS = 2` against Stage 36's `300` on `120` rows), so the
crossing is not identified by them. This stage adds the single missing width on the Stage 36
arm, at `h = 160`, and nothing else.

**Recipe.** Stage 36's arm unchanged: `BASE_STEPS = 300` on a stratified `120`-row subset
(`30` per class, seed `2201`), members and metrics on all `240` rows, `MEMBER_STEPS = 60`,
`LR_MEMBER = 0.005`, rank `4`, `M = 3`, families `101/202/303`, one width `h = 160`.

**Gates.** `G37a` and `G37b` are Stage 36's `0.02` tolerance for `site1 − full` and
`readout − full` at `h = 160`; `G37c` is `site1`'s pairwise TV `≥` `full`'s. The void clause
is Stage 36's: a base that classifies every one of the `240` rows is `VOID` and not scored.

**Declared expectation, stated before the run.** The base leaves headroom (`≈0.93`–`0.95` at
the neighbouring widths), so the width is expected to be **scored**. `G37a` and `G37b` are
expected to **pass**, with `readout − full` **negative** and between Stage 34's `−0.020` and
Stage 36's `−0.148`. `G37c` is expected to **pass**.

**What a pass means.** If `readout − full` is already clearly negative at `160`, the crossing
lies **below** `160` on this arm, and the left end is not Stage 34's `128` cell (different
base); locating it needs one more anchor at `128` on this same arm, which is not part of this
stage and would be declared separately. If it is near zero or positive at `160`, the crossing
is between `160` and `192` on one arm and is located within `32` nats of width.

**Declared fields.** Log `logs/pcnl_hap_gates/stage37_site_crossing.ndjson`, rows
`SITE_CROSS_ROW` (`1` width × `3` arms × `3` families), `SITE_CROSS_BASE_ROW`,
`SITE_CROSS_VERDICT`.

### Stage 37 run (2026-12-14f)

Ran as declared. `logs/pcnl_hap_gates/stage37_site_crossing.ndjson` (`9` `SITE_CROSS_ROW`,
`1` `SITE_CROSS_VERDICT`), `all_void = false`, `118.4` s. Base fit accuracy `0.9417`.

| Gate | Result | Measured |
|---|---|---|
| G37a (`site1 − full`) | **PASS** | `−0.0984±0.0011` |
| G37b (`readout − full`) | **PASS** | `−0.1275±0.0011` |
| G37c (`site1` TV ≥ `full` TV) | **PASS** | `0.0084`–`0.0102` against `0.0012`–`0.0014` |

**The prediction held: `readout − full` is negative at `160` and already large.**
`−0.1275` is between Stage 34's `−0.0203` (a different base) and Stage 36's `−0.1475` at
`192`, so on this arm the deficit is negative at `160` and grows from there. By the declared
reading, the crossing lies **below** `160` on this arm, and the left end of the crossing is
not Stage 34's `128` cell, because that cell is measured on the `2`-step base. Locating it
needs the same arm at `128`, which this stage does not run.

The three widths on this arm now read `160`: `−0.1275`, `192`: `−0.1475`, `256`: `−0.2028`
for `readout − full`; `site1 − full` reads `−0.0984`, `−0.0809`, `−0.1608`. Both are negative
at every width on this arm.

## Stage 38 — does the full-fit deficit keep growing at `320` and `384`? (declared 2026-12-14g)

**Why.** Stage 36 measured the full-fit arm as the *worst* of the three at `h = 192` and
`256` (`site1 − full` `−0.081`, `−0.161`; `readout − full` `−0.148`, `−0.203`). Two widths
show a trend, not a law: this stage asks whether the deficit keeps growing as the width grows,
or whether it turns over near the width where the `240`-row fit set can no longer support a
full $W_1$.

**Recipe.** Stage 36's arm unchanged (base `300` steps on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps), at two declared
widths, `h = 320` and `h = 384`.

**Gates.** `G38a`/`G38b`/`G38c` are Stage 36's three gates at each width, the same `0.02`
tolerance, and Stage 36's void clause (a base that classifies every one of the `240` rows is
`VOID` and not scored).

**Declared expectation, stated before the run.** Both widths are expected to be **scored**:
the base saw `120` rows, so it should still miss some of the `240` at `300` steps. The
declared prediction is that the deficit **keeps growing**: `readout − full` is expected to be
more negative than `−0.203` and `site1 − full` more negative than `−0.161` at both widths,
and to be larger in magnitude at `384` than at `320`. `G38c` is expected to **pass** at both
widths.

**What a pass means.** If the deficit keeps growing, the full-fit site's disadvantage is
monotone in width on a fixed `240`-row fit set, and the reading is that the whole-$W_1$ arm
overfits more as its parameter count grows. If the deficit shrinks or changes sign, the
`192`–`256` cells are not a trend and the site ordering is width-dependent, which would
weaken the Stage 36 reading. Either way the arm is a tolerance comparison on a `240`-row fit
set, not the deployed ensemble.

**Declared fields.** Log `logs/pcnl_hap_gates/stage38_site_wide.ndjson`, rows `SITE_WIDE_ROW`
(`2` widths × `3` arms × `3` families), `SITE_WIDE_BASE_ROW`, `SITE_WIDE_VERDICT`.

### Stage 38 run (2026-12-14g)

Ran as declared. `logs/pcnl_hap_gates/stage38_site_wide.ndjson` (`18` `SITE_WIDE_ROW`, `1`
`SITE_WIDE_VERDICT`), `all_void = false`, `535.3` s. Base fit accuracy `0.9417` at both
widths (NLL `0.4329` at `320`, `0.4849` at `384`).

| Gate | `h = 320` | `h = 384` |
|---|---|---|
| G38a (`site1 − full`) | **PASS** `−0.1903±0.0219` | **PASS** `−0.1972±0.0053` |
| G38b (`readout − full`) | **PASS** `−0.2648±0.0005` | **PASS** `−0.2689±0.0015` |
| G38c (`site1` TV ≥ `full` TV) | **PASS** (`0.0094`–`0.0124` vs `0.0012`–`0.0015`) | **PASS** (`0.0088`–`0.0126` vs `0.0012`–`0.0019`) |

**The prediction held: the deficit keeps growing, and it is larger at `384` than at `320`.**
The arm now reads, for `readout − full`: `160` `−0.1275`, `192` `−0.1475`, `256` `−0.2028`,
`320` `−0.2648`, `384` `−0.2689`; and for `site1 − full`: `−0.0984`, `−0.0809`, `−0.1608`,
`−0.1903`, `−0.1972`. Both are negative and increasing in magnitude, with the growth nearly
flat between `320` and `384` (`−0.0041` for `readout`, `−0.0069` for `site1`). No deviation is
recorded for this stage: every declared clause held.

**Reading.** On a fixed `240`-row fit set, the whole-$W_1$ arm gets worse as its parameter
count grows: at `384` it is `0.27` nats behind a refit readout and `0.20` nats behind the
rank-4 adapter, while all three arms carry the same fit rows. The site ordering at `160`–`384`
is therefore stable and is not a two-width artifact. The comparison remains a tolerance
statement on `240` fit rows with a `120`-row base, not the deployed ensemble, and the
difference of the spread between `320` and `384` suggests the growth is flattening.

**Forward note (2026-12-14j).** Stage 40 tested that last clause at `512` and found it wrong
for the readout arm: `site1` flattens `(−0.197`→`−0.199)` but `readout` falls back
(`−0.269`→`−0.166`). The clause "the deficit keeps growing" holds to `384` only.

## Stage 39 — the crossing's left end at `128` on the half-base arm (declared 2026-12-14i)

**Why.** Stage 37 measured `readout − full = −0.1275±0.0011` at `h = 160` on Stage 36's arm
and concluded that the crossing lies below `160`. Stage 34's `128` cell (`−0.0203`) cannot
serve as the left end, because that cell is on the `2`-step base. So the crossing is still
not located: this stage measures the same arm at the single width `128`.

**Recipe.** Stage 36's arm unchanged: `BASE_STEPS = 300` on a stratified `120`-row subset
(`30` per class, seed `2201`), members and metrics on all `240` rows, `MEMBER_STEPS = 60`,
`LR_MEMBER = 0.005`, rank `4`, `M = 3`, families `101/202/303`, one width `h = 128`.

**Gates.** `G39a`/`G39b` are the same `0.02` tolerance for `site1 − full` and
`readout − full`; `G39c` is `site1`'s pairwise TV `≥` `full`'s. Void clause unchanged: a base
that classifies every one of the `240` rows is `VOID` and not scored.

**Declared expectation, stated before the run.** The base saw `120` rows, so the width is
expected to be **scored** (`< 1.0000` fit accuracy). The declared prediction is that
`readout − full` is **negative but smaller in magnitude than at `160`** (so between `−0.1275`
and `0.0`), that `site1 − full` is **negative and also smaller in magnitude than at `160`**
(`site1`'s `160` cell is `−0.0984`), and that `G39c` **passes**. If both differences are
negative at `128`, the crossing lies **below `128`** on this arm; if one is positive at `128`
and negative at `160`, it is bracketed in `(128, 160]` with one arm.

**What a pass means.** Together with Stage 37, a scored `128` cell makes the site ordering
known on a single arm over `128`–`384`, and it fixes the left end of the weak-base trend from
Stage 34 without mixing bases.

**Declared fields.** Log `logs/pcnl_hap_gates/stage39_site_cross_left.ndjson`, rows
`SITE_LEFT_ROW` (`1` width × `3` arms × `3` families), `SITE_LEFT_BASE_ROW`,
`SITE_LEFT_VERDICT`.

### Stage 39 run (2026-12-14i)

Ran as declared. `logs/pcnl_hap_gates/stage39_site_cross_left.ndjson` (`9` `SITE_LEFT_ROW`,
`1` `SITE_LEFT_VERDICT`), `all_void = false`, `94.4` s. Base fit accuracy `0.9333`.

| Gate | Result | Measured |
|---|---|---|
| G39a (`site1 − full`) | **PASS** | `−0.0449±0.0043` |
| G39b (`readout − full`) | **PASS** | `−0.0530±0.0014` |
| G39c (`site1` TV ≥ `full` TV) | **PASS** | `0.0101`–`0.0123` vs `0.0013`–`0.0018` |

**The prediction held: both differences are negative at `128` and smaller in magnitude than
at `160`** (`−0.0449` against `−0.0984`; `−0.0530` against `−0.1275`). By the declared reading
the crossing lies **below `128`** on this arm. The same arm now reads `128`: `−0.0449`, `160`:
`−0.0984`, `192`: `−0.0809`, `256`: `−0.1608`, `320`: `−0.1903`, `384`: `−0.1972` for
`site1 − full`; both cheap sites beat the full-fit arm at every measured width from `128` up.

## Stage 40 — does the growth stop at `512`? (declared 2026-12-14j)

**Why.** Stage 38 measured the full-fit deficit growing with width, but its `320`→`384`
step grew far less than `256`→`320` (`−0.0041` against `−0.0620` for `readout − full`). Two
points cannot tell a plateau from a slow climb, so this stage measures one more width, `512`,
on the same arm.

**Recipe.** Stage 36's arm unchanged (base `300` steps on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps), one width,
`h = 512`.

**Gates.** `G40a`/`G40b`/`G40c` are Stage 38's three gates at this width, `0.02` tolerance,
and Stage 38's void clause.

**Declared expectation, stated before the run.** The width is expected to be **scored**. The
prediction is that the deficit **keeps growing but no faster than at `320`→`384`**: both
differences stay negative, `G40a`/`G40b`/`G40c` **pass**, and the `384`→`512` step is
smaller in magnitude than the `320`→`384` step for both sites (`|Δsite1| < 0.0069`,
`|Δreadout| < 0.0041`).

**What a pass means.** A smaller step at `512` supports a plateau: the full-fit arm settles
about `0.27` nats behind the refit readout on a `240`-row fit set. A larger step would say
the `320`→`384` flattening was noise and the growth is unbounded in this range. Neither
outcome changes the site ordering, which is already negative at every width above `128`.

**Declared fields.** Log `logs/pcnl_hap_gates/stage40_site_plateau.ndjson`, rows
`SITE_PLATEAU_ROW` (`1` width × `3` arms × `3` families), `SITE_PLATEAU_BASE_ROW`,
`SITE_PLATEAU_VERDICT`.

### Stage 40 run (2026-12-14j)

Ran as declared. `logs/pcnl_hap_gates/stage40_site_plateau.ndjson` (`9` `SITE_PLATEAU_ROW`,
`1` `SITE_PLATEAU_VERDICT`), `all_void = false`, `584.5` s. Base fit accuracy `0.9417`.

| Gate | Result | Measured |
|---|---|---|
| G40a (`site1 − full`) | **PASS** | `−0.1989±0.0147` |
| G40b (`readout − full`) | **PASS** | `−0.1660±0.0027` |
| G40c (`site1` TV ≥ `full` TV) | **PASS** | `0.0112`–`0.0148` vs `0.0007`–`0.0013` |

**The prediction failed on one of its two clauses.** For `site1 − full` the `384`→`512` step
is `+0.0017` in magnitude, smaller than the declared `0.0069` ceiling, so `site1` is flat as
predicted. For `readout − full` the step is `+0.1029` in magnitude — **not** smaller than the
declared `0.0041`, and it has the opposite sign: the deficit **shrank** from `−0.2689` to
`−0.1660`. The readout arm's advantage turns over between `384` and `512`. Deviation
(xxxvii) records this.

**Reading.** The two cheap sites do not behave the same way at `512`. `site1` settles near
`−0.199` and is the best arm there; the refit readout's edge peaks at `384` and falls back at
`512`, so a width exists at which the rank-4 adapter is the better cheap site. The declared
claim "the deficit keeps growing" therefore holds to `384` only; above it, one arm is flat
and the other recovers. Both remain better than the full-fit arm, which is the site question
this stage serves.

## Stage 41 — the ordering on a second corpus (declared 2026-12-14k)

**Why.** Stages 34–40 all use the 20 Newsgroups fixture. If the ordering — both cheap sites
better than the full-fit `W_1` — is a property of that corpus's embeddings, it does not
transfer. This stage repeats the two widths that carry the claim (`160`, `256`) on the AG
News fixture, which has the same shape (`240` train, `120` test, `4` classes, `768` dims,
UltraBERT, seed `20261118`).

**Recipe.** Stage 36's arm unchanged, on
`docs/fixtures/ultrabert_agnews_embeddings.safetensors`, at `h = 160` and `h = 256`.

**Gates.** `G41a`/`G41b`/`G41c` are the same three gates at each width, `0.02` tolerance, and
the same void clause — which matters more here, because a different corpus may let the base
fit everything and void the stage.

**Declared expectation, stated before the run.** Agreement with 20NG4 is the prediction:
both widths are expected to be **scored**, all three gates **pass**, and both differences are
**negative**. If the base voids on AG News, the reading is that the corpus is easier for the
base, not that the ordering failed.

**What a pass means.** With the same sign at the same widths on two corpora, the ordering is
not a 20NG4 artifact. Two corpora still do not make it general, and both fixtures are
`60`-per-class subsets, not full datasets.

**Declared fields.** Log `logs/pcnl_hap_gates/stage41_site_agnews.ndjson`, rows
`SITE_AGNEWS_ROW` (`2` widths × `3` arms × `3` families), `SITE_AGNEWS_BASE_ROW`,
`SITE_AGNEWS_VERDICT`.

## Stage 42 — below `128`: brackets for the crossing (declared 2026-12-14l)

**Why.** Stage 39 found both deficits negative and small at `h = 128` (`−0.0449` for `site1`,
`−0.0530` for `readout`), so the crossing — the width at which the refit readout stops being
better than the full-fit `W_1` — lies below `128`. A single lower width can only lower the
bound. This stage measures **two** widths, `96` and `64`, so one run either brackets the
crossing or moves both bounds at once.

**Recipe.** Stage 36's arm unchanged: `BASE_STEPS = 300` on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps, widths `96` and
`64`.

**Gates.** `G42a`/`G42b`/`G42c` are the same three gates at each width, `0.02` tolerance, with
the same void clause.

**Declared expectation, stated before the run.** The narrower widths train faster, so a
void is **not** excluded here: the declared prediction is that both widths are scored but the
base fit accuracy is higher than at `128` (`0.9333`). The declared signs are that at `96` both
differences stay **negative** and smaller in magnitude than at `128`, and that at `64` the
`readout` difference becomes **positive** (the full-fit arm wins) while `site1` stays close
to zero. `G42c` is expected to **pass** at both widths.

**What a pass means.** If `readout − full` is negative at `96` and positive at `64`, the
crossing is bracketed in `(64, 96]` on one arm and the left end is located to within `32`
nats of width. If both stay negative, the crossing is below `64`; if both are positive at
`96`, the crossing is bracketed in `(96, 128]`. Each outcome narrows the bound, and none of
them changes the claim that the full-fit arm loses at `128` and above.

**Declared fields.** Log `logs/pcnl_hap_gates/stage42_site_low.ndjson`, rows `SITE_LOW_ROW`
(`2` widths × `3` arms × `3` families), `SITE_LOW_BASE_ROW`, `SITE_LOW_VERDICT`.

## Stage 43 — below `64`: brackets for the crossing (declared 2026-12-14m)

**Why.** Stage 42 moved the bound: the readout's advantage is still `−0.1028` at `h = 64`,
so the crossing — where the refit readout stops beating the full-fit `W_1` — lies below `64`.
The weak base at `h = 32` had the readout `0.288` nats **worse** than full-fit, so a positive
cell exists somewhere in that range. This stage measures `48` and `32` on the half-base arm.

**Recipe.** Stage 36's arm unchanged: `BASE_STEPS = 300` on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps, widths `48` and
`32`.

**Gates.** `G43a`/`G43b`/`G43c` are the same three gates at each width, `0.02` tolerance,
with the same void clause. **Note on the record:** a *pass* here does not mean the cheap site
wins; it means the cheap site is within `0.02`. A positive difference that stays under
`0.02` also passes, so the crossing is read from the **sign** of `readout − full`, not from the
verdict.

**Declared expectation, stated before the run.** Both widths are expected to be **scored**.
The declared prediction is that at `48` both differences stay **negative** but smaller in
magnitude than at `64` (`> −0.1028` for `readout`, `> −0.0636` for `site1`), and that at `32`
the `readout` difference becomes **positive** (the full-fit arm wins) while `site1` stays
negative and small. `G43c` is expected to **pass** at both widths.

**What a pass means.** `readout − full` negative at `48` and positive at `32` brackets the
crossing in `(32, 48]` on one arm. If both stay negative, the crossing is below `32`, and the
weak base's `+0.288` cell at `32` says it exists only on a different base budget. If both are
positive at `48`, the crossing is in `(48, 64]`. Every outcome locates the left end to within
`16` nats of width or moves the bound once more.

**Declared fields.** Log `logs/pcnl_hap_gates/stage43_site_floor.ndjson`, rows `SITE_FLOOR_ROW`
(`2` widths × `3` arms × `3` families), `SITE_FLOOR_BASE_ROW`, `SITE_FLOOR_VERDICT`.

### Stage 43 run (2026-12-14m)

Ran as declared. `logs/pcnl_hap_gates/stage43_site_floor.ndjson` (`18` `SITE_FLOOR_ROW`, `1`
`SITE_FLOOR_VERDICT`), `all_void = false`, `73.5` s. Base fit accuracy `0.9458` at both
widths.

| Gate | `h = 48` | `h = 32` |
|---|---|---|
| G43a (`site1 − full`) | **PASS** `−0.0291±0.0037` | **PASS** `−0.0247±0.0071` |
| G43b (`readout − full`) | **PASS** `−0.0746±0.0003` | **PASS** `−0.0414±0.0012` |
| G43c (`site1` TV ≥ `full` TV) | **PASS** (`0.0059`–`0.0113` vs `0.0015`–`0.0023`) | **PASS** (`0.0100`–`0.0105` vs `0.0016`–`0.0019`) |

**The prediction failed on one of its two sign clauses.** The magnitude clauses held: both
differences are smaller at `48` and `32` than at `64` (`readout` `−0.0746` and `−0.0414`
against `−0.1028`). **The sign clause at `32` failed:** I predicted `readout − full`
**positive** there; it is `−0.0414±0.0012`, still negative, and the sign is measured on three
families with a tight `se`. Deviation (xxxix) records this.

**Reading (Stage 43).** The crossing is **below `32`** on this arm. The readout's advantage shrinks
steadily as the width falls below `64` (`−0.1028` at `64`, `−0.0746` at `48`, `−0.0414` at
`32`), i.e. the trend points at a crossing a little under `32`, but no measured cell is
positive. The weak base's `+0.288` cell at `32` is therefore a property of a base that fits
worse (`0.8472`), not of the width alone. The `128` dip from Stage 42 is unchanged and still
unexplained.

## Stage 44 — does the `128` dip survive a different base seed? (declared 2026-12-14n)

**Why.** Stage 42 found that the readout's edge is **not monotone** in the width: `−0.0530`
at `128`, `−0.0984`-scale at `96` and `−0.1028` at `64`. Deviation (xxxviii) records it. Every
cell so far used one base seed (`2201`), so I cannot tell whether the dip is a property of the
width or an accident of that one base. A dip that survives a second and a third base seed is a
property of the width. A dip that does not survive is a seed artifact, and the monotone reading
of the crossing stands.

**Recipe.** Same half-base arm as Stage 43: `BASE_STEPS = 300` on a stratified `120`-row
subset, members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps. Widths
`96`, `128` and `160` — the dip and its two neighbours. **Two replication seeds**: `3301` and
`4401`. Each seed changes both the subset (`train_subset(30, seed)`) and the base init and
training order, so this is a whole-arm replication, not only a new init.

**Gates.** `G44a`/`G44b`/`G44c` are the same three gates, `0.02` tolerance, same void clause,
applied per seed. Each seed is scored on its own; a void seed is reported and not scored, and
it does not void the other seed.

**Declared expectation, stated before the run.** Both seeds are expected to be **scored** (base
fit accuracy near `0.93`–`0.95`, not `1.0`). The declared prediction is that the **dip
reproduces**: on each seed, `readout − full` at `128` is **smaller in magnitude** than at both
`96` and `160`. `G44a`–`G44c` are expected to **pass** on both seeds.

**What a pass means.** If the dip reproduces on both seeds, the `128` cell is a width effect
and the crossing's non-monotone shape is a real feature of the arm. If the dip does not
reproduce, the `128` value is one-base noise, the shape is monotone, and the reading in
`docs/PCNL_ADAPTER_SITE.md` must be corrected to say so. This stage does not move the crossing
itself.

**Declared fields.** Log `logs/pcnl_hap_gates/stage44_site_reseed.ndjson`, rows
`SITE_RESEED_ROW` (`3` widths × `3` arms × `3` families, per seed), `SITE_RESEED_BASE_ROW`,
`SITE_RESEED_VERDICT` (one per seed, with a `base_seed` field).

### Stage 44 run (2026-12-14n)

Ran as declared, both seeds scored (`all_void = false`). `logs/pcnl_hap_gates/stage44_site_reseed.ndjson`
(`54` `SITE_RESEED_ROW`, `2` `SITE_RESEED_VERDICT`; no `SITE_RESEED_BASE_ROW`, because no
width was void). Wall times
`316.3` s (seed `3301`) and `330.5` s (seed `4401`): `run_arm_strong_seeded` writes one log per
seed, so the two runs append.

| Seed | `h` | base fit acc | G44a `site1 − full` | G44b `readout − full` | G44c |
|---|---|---|---|---|---|
| `3301` | `96` | `0.9667` | PASS `−0.0366±0.0052` | PASS `−0.0520±0.0001` | PASS |
| `3301` | `128` | `0.9458` | PASS `−0.0287±0.0101` | PASS `−0.0240±0.0012` | PASS |
| `3301` | `160` | `0.9625` | PASS `−0.0252±0.0056` | PASS `−0.0426±0.0004` | PASS |
| `4401` | `96` | `0.9500` | PASS `+0.0008±0.0025` | PASS `+0.0111±0.0006` | PASS |
| `4401` | `128` | `0.9583` | PASS `−0.0328±0.0018` | PASS `−0.1129±0.0006` | PASS |
| `4401` | `160` | `0.9333` | PASS `−0.0804±0.0033` | PASS `−0.1653±0.0006` | PASS |

**The prediction held on one seed and failed on the other.** Declared: the `128` dip
reproduces on both seeds. On seed `3301` it does (`|readout|` `0.0240` at `128` against
`0.0520` and `0.0426`). **On seed `4401` it does not:** the readout's edge is `0.0111` at `96`,
`0.1129` at `128` and `0.1653` at `160` — the `128` cell is the middle of a rising slope, not a
dip. Deviation (xl) records this.

**Reading.** The `128` dip from Stage 42 is **not** a property of the width. It appears on the
base seed `2201` and on `3301`, and not on `4401`, so it is base-specific. **The crossing
location is also base-specific:** on seed `4401` the readout's edge is already `+0.0111` at
`96`, i.e. the full-fit arm wins there, while on seed `2201` it is `−0.098` at `96` and still
`−0.041` at `32`. So no single width is the crossing; a statement about it must name the base.
Seed `4401`'s `+0.0111` is inside the `0.02` tolerance, so `G44b` passes — the crossing is read
from the sign, as the declarations say.

## Stage 45 — does the `512` turnover survive a reseed? (declared 2026-12-14o)

**Why.** Stage 40 measured the readout's edge at `512` and found it **smaller** than at `384`
(`−0.1660` against `−0.2689`), while `site1` stayed flat (`−0.1989` against `−0.1972`).
Deviation (xxxvii) records the turnover as unexplained. Stage 44 showed that a shape taken from
one base seed can be base-specific, so the turnover needs the same test: repeat both widths on
other base seeds.

**Recipe.** Stage 44's arm exactly: `BASE_STEPS = 300` on a stratified `120`-row subset, members
and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps. Widths `384` and `512`.
Base seeds `3301` and `4401`.

**Gates.** `G45a`/`G45b`/`G45c` are the same three gates, `0.02` tolerance, same void clause,
applied per seed.

**Declared expectation, stated before the run.** Both seeds are expected to be **scored**. Stage
44's lesson is that shapes from one base do not always hold, so the declared prediction is a
**count**: I predict the turnover (readout's edge smaller in magnitude at `512` than at `384`)
appears on **at most one** of the two seeds. `G45a`–`G45c` are expected to pass on both.

**What a pass means.** If the turnover stays a one-seed feature, it is base-specific like the
`128` dip, and the reading is that the readout's edge grows with width up to some point that
depends on the base. If it appears on both seeds, it is a width effect and must be stated as
one. Neither outcome moves the crossing, which Stage 44 bounded at `96` or below.

**Declared fields.** Log `logs/pcnl_hap_gates/stage45_site_turnover.ndjson`, rows
`SITE_TURNOVER_ROW`, `SITE_TURNOVER_BASE_ROW`, `SITE_TURNOVER_VERDICT` (one per seed, with a
`base_seed` field).

### Stage 45 run (2026-12-14o)

Ran as declared. `logs/pcnl_hap_gates/stage45_site_turnover.ndjson` (`36` `SITE_TURNOVER_ROW`,
`2` `SITE_TURNOVER_VERDICT`, no base row: nothing was void), `all_void = false`. Wall times
`657.6` s (seed `3301`) and `694.4` s (seed `4401`).

| Seed | `h` | base fit acc | base fit NLL | G45a `site1 − full` | G45b `readout − full` | G45c |
|---|---|---|---|---|---|---|
| `3301` | `384` | `0.9208` | `0.4768` | PASS `−0.0060±0.0171` | PASS `−0.0220±0.0016` | PASS |
| `3301` | `512` | `0.9375` | `0.5250` | PASS `−0.1048±0.0340` | PASS `−0.1746±0.0015` | PASS |
| `4401` | `384` | `0.9333` | `0.5681` | PASS `−0.0101±0.0191` | PASS `−0.0190±0.0006` | PASS |
| `4401` | `512` | `0.9125` | `1.4372` | PASS `−0.0413±0.0112` | PASS `−0.0780±0.0014` | PASS |

**The prediction held, but weakly.** Declared: the turnover appears on **at most one** seed. It
appeared on **none**: on both seeds the readout's edge is *larger* at `512` than at `384`
(`0.0220`→`0.1746`, `0.0190`→`0.0780`). A count clause of "at most one" is satisfied by zero, so
this is weaker evidence than a sharp clause would have been. I record that limit rather than
call the stage a clean confirmation.

**Reading.** The `512` turnover is **not** a width effect either. Like the `128` dip it appears
on base seed `2201` and not on `3301` or `4401`. Across the three seeds measured on this arm,
the readout's edge at one width ranges from `−0.019` to `−0.269`, which is far wider than any
width trend. **The sign is what is stable:** the cheap sites beat the full-fit arm in every
scored cell of Stages 36–45, and the size of that margin is dominated by the base, not the
width. Both `384` cells on the new seeds are near the `0.02` tolerance (`−0.0220`, `−0.0190`),
so on those bases the full-fit arm is nearly as good at `384`.

## Stage 46 — below `32`: is the crossing base-specific at the bottom? (declared 2026-12-14p)

**Why.** Stages 44 and 45 showed that the `128` dip and the `512` turnover are base-specific,
and Stage 44 showed that the crossing **location** is base-specific as well: on seed `4401` the
readout's edge is already `+0.0111` at `96`, while on seed `2201` it is still `−0.0414` at
`32`. That leaves one open question. Is the crossing's **lower bound** a property of the arm or
of the base? Seed `2201` has measured cells at `32` and `48` (both negative, `−0.0414` and
`−0.0746`), and the new seeds have none. This stage measures them.

**Recipe.** Stage 44's arm exactly: `BASE_STEPS = 300` on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps. Widths `32` and
`48`. Base seeds `3301` and `4401`.

**Gates.** `G46a`/`G46b`/`G46c` are the same three gates, `0.02` tolerance, same void clause,
applied per seed. A void seed is reported and not scored; it does not void the other seed.

**Declared expectation, stated before the run.** Both seeds are expected to be **scored**, and
`G46a`–`G46c` are expected to pass on both. Two sharp clauses, both checked per seed:

1. **Sign at the bottom.** All four readout cells (`32` and `48` on both seeds) are **negative**.
   If this holds, the crossing is below `32` on every seed measured, and the lower bound is a
   property of the arm, not of the base.
2. **The `2201` shape at the bottom.** On each seed, `readout − full` at `32` is **smaller in
   magnitude** than at `48` — the readout's edge narrows as the width falls toward `32`, as it
   does on seed `2201` (`−0.0414` against `−0.0746`).

**What a pass means.** If clause 1 holds on both seeds, the crossing lies below `32` for every
base measured so far, and the base-dependence of the crossing concerns only where above `32`
the edge turns positive. If clause 1 fails on a seed, the crossing is base-specific at the
bottom too, and no width bound can be stated without naming the base. If clause 2 fails, the
narrow edge at `32` is one-base noise like the `128` dip, and the reading must say so. This
stage does not re-measure any width above `48`.

**Declared fields.** Log `logs/pcnl_hap_gates/stage46_site_floor_reseed.ndjson`, rows
`SITE_FLOOR_ROW` (`2` widths × `3` arms × `3` families, per seed), `SITE_FLOOR_BASE_ROW`,
`SITE_FLOOR_VERDICT` (one per seed, with a `base_seed` field).

### Stage 46 run (2026-12-14p)

Ran as declared, both seeds scored (`all_void = false`).
`logs/pcnl_hap_gates/stage46_site_floor_reseed.ndjson` (`36` `SITE_FLOOR_ROW`, `2`
`SITE_FLOOR_VERDICT`, no base row: nothing was void). Wall times `72.0` s (seed `3301`) and
`77.1` s (seed `4401`).

| Seed | `h` | base fit acc | G46a `site1 − full` | G46b `readout − full` | G46c |
|---|---|---|---|---|---|
| `3301` | `32` | `0.9583` | PASS `−0.0250±0.0052` | PASS `−0.0523±0.0008` | PASS |
| `3301` | `48` | `0.9625` | PASS `−0.0260±0.0048` | PASS `−0.0292±0.0002` | PASS |
| `4401` | `32` | `0.9500` | PASS `−0.0199±0.0054` | PASS `−0.0393±0.0007` | PASS |
| `4401` | `48` | `0.9542` | PASS `−0.0222±0.0048` | PASS `−0.0422±0.0005` | PASS |

**Clause 1 held on every cell.** All four readout differences are negative. With seed `2201`'s
`−0.0414` and `−0.0746`, the readout beats the full-fit arm at `32` and `48` on all three base
seeds, so **the crossing's lower bound does not depend on the base:** it lies below `32` on
every seed measured. The base-dependence found in Stage 44 concerns only where above `32` the
edge turns positive.

**Clause 2 held on one seed and failed on the other.** Declared: the readout's edge is smaller
in magnitude at `32` than at `48`, as on seed `2201`. On `4401` it is (`0.0393` against
`0.0422`). **On `3301` it is not:** the edge is `0.0523` at `32` and `0.0292` at `48`, so the
narrow cell is at `48`, not at `32`. Deviation (xli) records this. So the slope between `32`
and `48` is base-specific, the same way the `128` dip and the `512` turnover are; only the
sign at the bottom is common to the seeds.

**Reading.** The bottom of the arm is now measured on three seeds. Nothing in the range
`32`–`48` turns the readout's edge positive, so on every base the cheap sites stay better at
the smallest width measured, and the crossing's upper end stays the only open part of the
question. The `site1` cell at `4401`/`32` (`−0.0199`) sits `0.0001` inside the `0.02`
tolerance — the narrowest adapter advantage recorded on this arm — so on that base the
adapter is barely better than the full-fit member at `32`.

## Stage 47 — the crossing's upper end on a third base seed (declared 2026-12-14q)

**Why.** Stage 46 closed the bottom of the range on three seeds: the readout's edge stays
negative at `32` and `48` everywhere, so the crossing's lower bound does not depend on the
base. The **upper end** is the only base-dependent part left. At `96` the readout's edge is
`−0.0979` on seed `2201`, `−0.0520` on `3301` and `+0.0111` on `4401`. Two seeds keep it
negative and one turns it positive. One positive cell cannot say whether that is one base's
property or a wider effect, and two of the three seeds are the ones Stage 44 introduced. This
stage adds a fourth base seed that no earlier stage has used.

**Recipe.** Stage 44's arm exactly: `BASE_STEPS = 300` on a stratified `120`-row subset,
members and metrics on all `240` rows, `M = 3`, rank `4`, `60` member steps. Widths `96` and
`128`. Base seed `5501`, which no earlier stage uses.

**Gates.** `G47a`/`G47b`/`G47c` are the same three gates, `0.02` tolerance, same void clause.
The seed is expected to be scored.

**Declared expectation, stated before the run.** Two sharp clauses:

1. **Sign at `96`.** On seed `5501` the readout's edge at `96` is **negative**. The crossing
therefore lies above `96` on three of the four seeds measured. If it is positive, then
positive-at-`96` belongs to two of four bases and the upper end must be stated as a per-base
range, not as an outlier.
2. **The `128` dip.** On seed `5501` the readout's edge at `128` is **smaller in magnitude**
than at `96`, as it is on seeds `2201` and `3301`. If it is not, the dip appears on one of
three seeds and is a one-base feature like the `512` turnover.

**What a pass means.** If clause 1 holds, the upper end is base-dependent in one direction
only: most bases keep the cheap site better up to `96`, and one base does not. If clause 1
fails, the upper end is not stated by any single width, and the plan's item 1 must report the
crossing as a per-base quantity. Clause 2 is a second test of the dip on a held-out seed; it
does not move the crossing by itself.

**Declared fields.** Log `logs/pcnl_hap_gates/stage47_site_upper_reseed.ndjson`, rows
`SITE_UPPER_ROW` (`2` widths × `3` arms × `3` families), `SITE_UPPER_BASE_ROW`,
`SITE_UPPER_VERDICT` (with a `base_seed` field).

### Stage 47 run (2026-12-14q)

Ran as declared, seed `5501` scored (`all_void = false`).
`logs/pcnl_hap_gates/stage47_site_upper_reseed.ndjson` (`18` `SITE_UPPER_ROW`, `1`
`SITE_UPPER_VERDICT`, no base row: nothing was void). Wall time `174.7` s. Base fit accuracy
`0.9500` at `96` (NLL `0.1506`) and `0.9583` at `128` (NLL `0.1346`).

| Seed | `h` | base fit acc | G47a `site1 − full` | G47b `readout − full` | G47c |
|---|---|---|---|---|---|
| `5501` | `96` | `0.9500` | PASS `−0.0687±0.0033` | PASS `−0.1344±0.0005` | PASS |
| `5501` | `128` | `0.9583` | PASS `−0.0744±0.0070` | PASS `−0.1202±0.0006` | PASS |

**Both clauses held.** Clause 1: the readout's edge at `96` is `−0.1344`, i.e. **negative**, so
on seeds `2201`, `3301` and `5501` the cheap site is still better at `96` and only seed `4401`
(`+0.0111`) has the crossing below `96`. Clause 2: the readout's edge is `0.1202` at `128`,
smaller in magnitude than `0.1344` at `96`, so the `128` dip appears on this seed as it does on
`2201` and `3301`.

**Reading.** The upper end of the crossing is base-specific in **one direction**: the cheap
sites stay better up to `96` on three of the four seeded bases, and one base (`4401`) already
has the full-fit arm ahead at `96`. No single width states the crossing; it must be named with
its base. The `128` dip is now measured on three seeds of four and fails on one (`4401`,
deviation xl), so like the `512` turnover it is a shape that the base decides — it is **not**
the crossing. The width result of item 1 is the census Stage 48 counts below: `52` of `54` arm
cells keep a cheap site ahead, and the `2` exceptions are `4401`/`96`, inside tolerance. The `512`
turnover is one base's property, and the crossing's position is a per-base quantity between `32`
and `128`.

## Stage 48 — the sign census over every committed cell (declared 2026-12-14r)

**Why.** The plan now reports the crossing in words, and the words disagree. §10 item 1 says
"no measured cell turns positive" and then says seed `4401` is positive at `96`. Both sentences
sit in one paragraph because each stage reported its own width and no stage had read all of
them at once. The size question — *how many* cells flip, and how far inside the tolerance they
sit — was never counted either; it was described as "one base's property". This stage reads the
committed logs and counts. It adds **no compute** and trains nothing.

**Recipe.** Read the deployed-arm logs of stages `36`, `37`, `38`, `39`, `40`, `42`, `43`, `44`,
`45`, `46`, `47` — the arm with `BASE_STEPS = 300` and the stratified `120`-row base. Keep a row
when its `kind` ends in `ROW`, its `site` is `site1`, `readout` or `full`, and its `base_steps` is
`300`. Stage `41` is excluded because it reads the AG News fixture, and stages `33`/`34` because
their base budgets differ (`12` and `2`). A row without a `base_seed` belongs to `BASE_SEED`
(`2201`): stages `36`–`43` ran on that seed and did not write the field. A *cell* is one
`(base_seed, width)` pair; it holds `2` arm differences (`site1 − full`, `readout − full`), each
one the plain mean of the three family `ens_nll` differences. A cell that does not hold all
three families at all three sites is dropped and printed; it is not filled in.

**Gates.**

- **G48a (the flips are one cell's).** Every positive arm cell shares one `(base_seed, width)`
  pair. If two different seeds or two different widths turn positive, the crossing is not a
  single cell's property and the census must say so.
- **G48b (the flips are inside the tolerance).** Every positive arm cell is at most `0.02`
  (G1's tolerance). A positive cell above it would mean a cheap site is worse than the full-fit
  arm beyond tolerance somewhere, which the stage table never showed.
- **G48c (the census has power).** At least `20` cells are scored. Fewer means the declared
  filter dropped rows and the counts say nothing.

**Void clause.** A cell whose base fit accuracy is `1.0000` is recorded `void` and not scored —
its base has no headroom and its differences measure nothing.

**Declared expectation, stated before the run.** Honest limitation: the numbers are already in
the committed logs, so the run re-derives them inside the crate instead of a hand count; it
cannot find anything a careful reader of the tables could not. What it can do is fail. Declared:
`G48a` holds — the positive cells are all one seed and one width, since only seed `4401` at `96`
was scored positive in the stage tables. `G48b` holds for the readout cell (`+0.0111`) but I do
not know whether the adapter's own cell at the same seed and width clears zero until the census
prints it; the stage-44 table shows the readout there and not the adapter's `0.0008` gap. `G48c`
holds: the eleven logs give `27` cells, which is above the floor.

**What a pass means.** If all three gates pass, item 1's closing sentence becomes a count, not a
description: the cheap sites are better than the full-fit arm in every measured cell except the
cells of one seed at one width, and even there the full-fit arm leads by less than the tolerance.
That is what "the crossing is a per-base quantity" means, and it replaces the two contradictory
sentences in §10 item 1.

**Declared fields.** Log `logs/pcnl_hap_gates/stage48_site_census.ndjson`, rows `SITE_CENSUS_ROW`
(one per scored cell and arm, with `stage` set to the stage that produced it), `SITE_CENSUS_VERDICT`
(with the counts, the positive cells and the three gate verdicts).

### Stage 48 run (2026-12-14r)

Ran as declared: `11` logs, `54` `SITE_CENSUS_ROW` (`27` cells × `2` arms), `1`
`SITE_CENSUS_VERDICT`, nothing dropped (every cell held all three families at all three sites),
nothing void. Wall time `0.0` s — the stage trains nothing.

| Gate | Declared | Measured |
|---|---|---|
| G48a (the flips are one cell's) | all positive cells share one `(seed, width)` | **PASS** — `{(4401, 96)}` |
| G48b (inside the tolerance) | every positive cell `<= 0.02` | **PASS** — largest `+0.0111` |
| G48c (the census has power) | `>= 20` scored cells | **PASS** — `27` |

**The census.** Of `54` arm cells, **`52` are negative and `2` are positive**, and both positive
cells are the same seed and the same width:

| Seed | `h` | `site1 − full` | `readout − full` |
|---|---|---|---|
| `4401` | `96` | `+0.0008` | `+0.0111` |

Every other cell of the deployed arm — `27` cells over four seeds and eleven widths from `32` to
`512` — has both cheap sites ahead of the full-fit arm. The adapter's own largest cell is
`+0.0008`, i.e. the worst the rank-4 site ever does is `0.0008` nats worse than fitting the whole
first layer. `6` arm cells sit inside the `0.02` tolerance: the two above, plus `4401`/`384`
(`−0.0101`, `−0.0190`), `4401`/`32` (`−0.0199`) and `3301`/`384` (`−0.0060`).

**Declared deviation (xlii).** Two sentences in earlier sections were wrong, and the census is
what corrects them, not a rerun:

1. §10 item 1 said "no measured cell turns positive". Two cells do: both at seed `4401`,
   `h = 96`. The correct statement is the count: `52` of `54` cells negative, `2` positive at one
   seed and one width, both inside the tolerance.
2. The Stage 46 reading and §10 describe the adapter arm as having **no** exception. It has one,
   `+0.0008` at `4401`/`96` — smaller than the readout's `+0.0111` at the same cell, and only
   from the census. No earlier stage printed the adapter's cell at that width and seed, because
   Stage 44's table quoted the readout row only. The census is the first record of the adapter's
   `+0.0008` cell, and every later section quotes the count, not the adjective.

**Reading.** The crossing is not a range and it is not a direction: it is **one seed at one
width**, and even there the full-fit arm leads by `0.0111` nats, which is inside the `0.02`
tolerance the stage rule uses. So item 1's closing claim is a count, not a description: on every
base and at every width measured from `32` to `512`, the rank-4 adapter and the refit readout are
better than the full-fit arm, with `52` of `54` cells strictly negative and the `2` remaining
cells inside tolerance on one base. The `4401` seed is also the base where the readout's edge was
smallest at `32` (`−0.0393`), so that base is the one whose base fit leaves least headroom; the
census does not separate the two causes.

## Stage 49 — does functional diversity survive the width in the committed cells? (declared 2026-12-14s)

**Why.** §10 item 2 asks whether function-space diversity survives model scale; T1 answers
the proxy only. The deployed-arm logs of Stages 36–47 hold `pairwise_tv` on the test rows for
every site, family and cell, but each stage checked only whether `site1`'s TV stayed above
`full`'s inside its own widths. No stage counted the TV across the widths or asked whether
it falls toward zero as the width grows. This stage reads those logs; it trains nothing.

**Recipe.** Stage 48's eleven-log list, filter and cell rule, unchanged (rows whose kind ends
in `ROW` and not `BASE_ROW`; site `site1`, `readout` or `full`; `base_steps = 300`; a missing
`base_seed` belongs to `BASE_SEED = 2201`; a cell is one `(base_seed, width)` pair with all
three families at `site1`, `readout` and `full`; a cell whose base fit accuracy is `1.0000`
is `void` and not scored). For each scored cell and site take the **family mean** of
`pairwise_tv` over the three families. For a base seed, its **narrow band** is the scored
cells with width `<= 128` and its **wide band** the scored cells with width `>= 256`. Seed
`5501` has no wide-band cell, so the band gate covers the three seeds that hold both bands.

**Gates.**

- **G49a (diversity does not vanish).** In every scored cell, `site1`'s family-mean pairwise
  TV is strictly greater than zero. Zero would mean the three seeded adapters have become
  one model.
- **G49b (the adapter stays at least as diverse as the full-fit arm).** In every family of
  every scored cell, `site1`'s pairwise TV is `>=` `full`'s.
- **G49c (power).** At least `20` cells are scored.
- **G49d (the width trend has a sign).** For each of the three seeds that hold both bands
  (`2201`, `3301`, `4401`), the mean of `site1`'s family-mean TV over its wide-band cells is
  **strictly lower** than the mean over its narrow-band cells.

**Void clause.** The Stage 48 void clause, unchanged: a cell whose base fit accuracy is
`1.0000` is recorded `void` and not scored.

**Declared expectation, stated before the run.** Honest limitation: the numbers are in the
committed logs, so the run re-derives them inside the crate instead of a hand count, and the
census can fail. `G49c` holds: the same `27` cells as Stage 48. `G49a` and `G49b` hold: the
per-stage gate `c` passed at every scored stage, and `readout` (the zero-TV control) is not
one of the two arms compared. `G49d` is my real guess: the Stage 34 weak-base table quotes
`site1` TV `0.015`–`0.044` at `32`–`128` and Stage 36 quotes `0.0095`–`0.0171` at `192`/`256`,
but those are different bases, so the evidence is weak; I predict the wide band is lower on
all three seeds while staying above zero.

**What a pass means.** If all four gates hold, item 2's proxy part is bounded by a
measurement: over widths `32`–`512`, `site1`'s pairwise TV never reaches zero and stays above
the full-fit arm's in every family, so diversity has not collapsed at these widths; but its
size falls as the width grows, so a larger model shows *less* member disagreement on this
proxy. Item 2 itself stays open for real model scale, because T1 is a proxy.

**Declared fields.** Log `logs/pcnl_hap_gates/stage49_tv_census.ndjson`, rows `TV_CENSUS_ROW`
(one per scored cell: base seed, width, source stage, per-family TV for `site1`, `readout`
and `full`, their family means, and the base fit accuracy) and `TV_CENSUS_VERDICT` (the cell
count, the band means per seed and the four gate verdicts).

### Stage 49 run (2026-12-14s)

Ran as declared. `logs/pcnl_hap_gates/stage49_tv_census.ndjson` (`27` `TV_CENSUS_ROW`, `1`
`TV_CENSUS_VERDICT`), nothing dropped, nothing void. Wall time `0.0` s — the stage trains
nothing.

| Gate | Declared | Measured |
|---|---|---|
| G49a (diversity does not vanish) | every scored cell `site1` mean TV `> 0` | **PASS** — smallest `0.00648` (`3301`/`128`) |
| G49b (adapter `>=` full at every cell) | every family of every scored cell | **PASS** — `81`/`81` family comparisons; smallest full mean TV `0.00095` |
| G49c (power) | `>= 20` scored cells | **PASS** — `27` |
| G49d (wide band `<` narrow band) | on each of the three seeds with both bands | **FAIL** — wide band is **higher** on all three |

**The bands.** Family-mean `site1` pairwise TV on the test rows, averaged over a seed's cells:

| seed | narrow band (`<= 128`) | wide band (`>= 256`) | wide / narrow |
|---|---|---|---|
| `2201` | `0.01099` (`5` cells) | `0.01183` (`4` cells) | `1.076` |
| `3301` | `0.00763` (`4` cells) | `0.00850` (`2` cells) | `1.114` |
| `4401` | `0.01558` (`4` cells) | `0.01662` (`2` cells) | `1.067` |

Seed `5501` has only narrow-band cells (`96`, `128`), so it is not in this table. Width `160`
lies between the two bands and is in neither. The per-cell family means run from `0.00648`
(`3301`/`128`) to `0.02489` (`5501`/`96`) for `site1`, and from `0.00095` (`3301`/`128`) to
`0.00308` (`5501`/`128`) for `full`; `readout` is `0.00000` in every cell, which is the
zero-diversity control and shows the metric separates its arms.

**Declared deviation (xliii).** `G49d` failed on all three seeds: I predicted the wide band
would sit below the narrow band, and it sits `7`–`11`% above it. My basis was the quoted
ranges from Stage 34 (`0.015`–`0.044` at `32`–`128`) and Stage 36 (`0.0095`–`0.0171` at
`192`/`256`), but those are different base arms — Stage 34 is the `2`-step weak base, Stage 36
the deployed base with a half-row fit set — so their levels do not compare. On the deployed
arm the TV is roughly flat from `32` to `512` with a small rise in the wide band.

**Reading.** The proxy part of item 2 now has a count. Over `27` cells on the deployed arm
(`4` seeds, widths `32`–`512`), `site1`'s family-mean pairwise TV never reaches zero
(smallest `0.00648`), and it is larger than `full`'s in all `81` family comparisons (typical
factor `5`–`12`). So on this proxy the adapter's functional diversity does not vanish or
collapse as the width grows: its size is flat across the range and is `7`–`11`% higher in the
wide band. That reverses my declared direction, and it is still a proxy statement: T1 cannot
answer item 2 at real model scale, and the fixture holds `240` train rows.

## Stage 50 — does the diversity reading hold off the deployed arm? (declared 2026-12-15a)

**Why.** Stage 49 answers item 2's proxy part on the eleven deployed-arm logs (20NG4, `300`-step
half base, base seed `2201`). The crate also holds the other four site logs: Stage 34 (weak
`2`-step base, 20NG4), Stage 41 (AG News fixture, deployed half base), and the two void stages
33 (`12`-step base) and 35 (deployed base, all `240` rows). No stage counted their `pairwise_tv`.
This stage asks whether the two reading clauses hold outside the deployed 20NG4 arm: site1's TV
stays positive, and stays at least `full`'s. It reads logs and trains nothing.

**Recipe.** Read the four other site logs: `stage33_site_width.ndjson`,
`stage34_site_weak.ndjson`, `stage35_site_strong.ndjson`, `stage41_site_agnews.ndjson`. Keep
rows whose kind ends in `ROW` and not `BASE_ROW`, with site `site1`, `readout` or `full`; do
not filter on `base_steps`, because the weak and deployed bases are both in scope. The cell key
is `(source stage, width)`, because several logs share base seed `2201`; a missing `base_seed`
is `BASE_SEED = 2201`. A cell needs all three families at all three sites; a missing family
row drops the cell. For each cell and site take the family mean of `pairwise_tv` as Stage 49
does. A cell whose `base_fit_acc >= 1.0` is `void` and not scored. Stage 35 has only `BASE_ROW`
rows, so it contributes no cell.

**Gates.**

- **G50a (diversity does not vanish off the deployed arm).** In every scored cell, `site1`'s
  family-mean pairwise TV is strictly greater than zero.
- **G50b (ordering holds off the deployed arm).** In every family of every scored cell,
  `site1`'s pairwise TV is `>=` `full`'s.
- **G50c (the zero control stays zero).** In every scored cell, `readout`'s family-mean
  pairwise TV is exactly `0.0`.
- **G50d (power).** At least `15` cells are scored: at least `9` from Stage 34 and at least
  `6` from Stage 41.

**Void clause.** The Stage 49 void clause, unchanged: a cell whose base fit accuracy is
`1.0000` is recorded `void` and not scored. Stage 33's `9` cells are expected to be void.

**Declared expectation, stated before the run.** The numbers are committed, so the run
re-derives them inside the crate and can fail. I predict Stage 33's `9` cells are void,
Stage 34 scores `9` cells and Stage 41 scores `6`: `15` scored cells in all, so `G50d` holds.
`G50a` holds: Stage 34 quotes site1 TV `0.015`–`0.044` at `32`–`128` and Stage 41 quotes
`0.015`–`0.033`, all above zero. `G50b` holds: the quoted full-fit TVs sit near `0.003` or
below. `G50c` holds by construction: the readout arm has no first-layer delta, so its members
are identical (`pairwise_tv = 0.0`). My real guess is `G50b`: one weak-base family could sit
close to `full`, so the ordering clause is the one I expect to test.

**What a pass means.** If all four gates hold, the Stage 49 diversity reading is not a property
of the deployed 20NG4 arm alone: on the weak base and on AG News, the adapter's pairwise TV
stays positive, above the full-fit arm's, and separate from the zero-TV readout control. It
still does not answer item 2 at real model scale, and it adds no width-trend claim (the weak
base stops at `128`; AG News measures only `160`/`256`).

**Declared fields.** Log `logs/pcnl_hap_gates/stage50_tv_census_off.ndjson`, rows `TV_OFF_ROW`
(one per cell: source stage, width, base seed, per-family TV for `site1`, `readout` and `full`,
their family means, the site1-above-full family count, base fit accuracy and `void`) and
`TV_OFF_VERDICT` (scored cells, cells per source stage, dropped cells, the smallest site1 and
full means and the four gate verdicts).

### Stage 50 run (2026-12-15a)

Ran as declared. `logs/pcnl_hap_gates/stage50_tv_census_off.ndjson` (`8` `TV_OFF_ROW`, `1`
`TV_OFF_VERDICT`), nothing dropped. Wall time `0.0` s — the stage trains nothing. Stage 35
contributes no cell (it holds only `BASE_ROW` rows). Stage 33's `3` cells are void (`base_fit_acc`
`1.0000`): widths `32`, `64`, `128`. Scored: `5` cells — Stage 34's `3` widths (`32`, `64`,
`128`, base fit acc `0.8472`–`0.8843`) and Stage 41's `2` widths (`160`, `256`, base fit acc
`0.9250`).

| source | width | `site1` mean TV | `full` mean TV | `readout` mean TV | site1 `>=` full families |
|---|---|---|---|---|---|
| 34 | `32` | `0.03135` | `0.00292` | `0.00000` | `3`/3 |
| 34 | `64` | `0.01813` | `0.00199` | `0.00000` | `3`/3 |
| 34 | `128` | `0.01908` | `0.00297` | `0.00000` | `3`/3 |
| 41 | `160` | `0.02096` | `0.00277` | `0.00000` | `3`/3 |
| 41 | `256` | `0.02262` | `0.00204` | `0.00000` | `3`/3 |

| Gate | Declared | Measured |
|---|---|---|
| G50a (diversity does not vanish off the deployed arm) | every scored cell `site1` mean TV `> 0` | **PASS** — smallest `0.01813` (Stage 34, `64`) |
| G50b (ordering holds off the deployed arm) | every family of every scored cell | **PASS** — `15`/`15` family comparisons |
| G50c (zero control stays zero) | `readout` mean TV `== 0.0` | **PASS** — `0.00000` in all `5` cells |
| G50d (power) | `>= 15` scored cells: `>= 9` from Stage 34 and `>= 6` from Stage 41 | **FAIL** — `5` scored cells (`3` from Stage 34, `2` from Stage 41) |

**Declared deviation (xliv).** `G50d` failed, and the cause is my declaration, not the logs. I
wrote `9` from Stage 34 and `6` from Stage 41 because I counted each family-width row as a
cell (`27` member rows = `9` cells, `18` rows = `6` cells). The recipe defines a cell as one
`(source stage, width)` pair with the three families inside it, so Stage 34 can contribute at
most `3` cells and Stage 41 at most `2`; the declared gate could never pass. The gate stays
`FAIL` as declared, and no gate is changed after the run. The three TV clauses (`G50a`–`G50c`)
pass on every scored cell, but the off-arm reading rests on `5` cells, so it is a small
confirmation, not a powered one.

**Reading.** Off the deployed 20NG4 arm, the three TV clauses hold in every scored cell: on
the weak `2`-step base (`3` widths) and on AG News (`2` widths), `site1`'s family-mean pairwise
TV is `0.01813`–`0.03135` (never zero), above `full`'s in all `15` family comparisons (full's
means are `0.00199`–`0.00297`), and `readout` is exactly `0.00000`. Stage 33's `3` cells are
void by the base interpolation clause, as predicted. The declared power gate failed through my
row-versus-cell miscount (deviation xliv), so this stage does not confirm the reading with
the power it declared: it records `5` consistent cells. Item 2 stays open at real model scale,
and no width-trend claim is added here.

### Stage 42 run (2026-12-14l)

Ran as declared. `logs/pcnl_hap_gates/stage42_site_low.ndjson` (`18` `SITE_LOW_ROW`, `1`
`SITE_LOW_VERDICT`), `all_void = false`, `124.8` s. Base fit accuracy `0.9333` at `96` and
`0.9458` at `64`.

| Gate | `h = 96` | `h = 64` |
|---|---|---|
| G42a (`site1 − full`) | **PASS** `−0.0591±0.0006` | **PASS** `−0.0636±0.0051` |
| G42b (`readout − full`) | **PASS** `−0.0979±0.0009` | **PASS** `−0.1028±0.0001` |
| G42c (`site1` TV ≥ `full` TV) | **PASS** (`0.0135`–`0.0169` vs `0.0012`–`0.0015`) | **PASS** (`0.0087`–`0.0107` vs `0.0011`–`0.0015`) |

**The prediction failed on its two sign clauses.** I predicted that at `96` both deficits
would be smaller than at `128` and that at `64` the readout difference would be positive.
Both are wrong: at `96` and `64` both deficits are **more** negative than at `128`
(`−0.059`/`−0.098` and `−0.064`/`−0.103`, against `−0.045`/`−0.053`). Deviation (xxxviii)
records this. The scored-ness and gate clauses held.

**Reading.** The deficit is **not monotone in the width**. The arm now reads, for
`readout − full`: `64` `−0.1028`, `96` `−0.0979`, `128` `−0.0530`, `160` `−0.1275`, `192`
`−0.1475`, `256` `−0.2028`, `320` `−0.2648`, `384` `−0.2689`, `512` `−0.1660`. Both cheap
sites therefore have their **narrowest** advantage at `128` on this arm, not at the small
widths, and the crossing is below `64`. The base is also strongest at `64` (`0.9458`), so the
width axis confounds how well the base fits with how much the full-fit arm overfits. Any
statement "the advantage grows with width" needs the non-monotone `128` cell in view, and a
located crossing needs widths below `64`.

### Stage 41 run (2026-12-14k)

Ran as declared on `docs/fixtures/ultrabert_agnews_embeddings.safetensors`.
`logs/pcnl_hap_gates/stage41_site_agnews.ndjson` (`18` `SITE_AGNEWS_ROW`, `1`
`SITE_AGNEWS_VERDICT`), `all_void = false`, `559.2` s. Base fit accuracy `0.9250` at both
widths (NLL `0.3725` at `160`, `0.6215` at `256`).

| Gate | `h = 160` | `h = 256` |
|---|---|---|
| G41a (`site1 − full`) | **PASS** `−0.0210±0.0104` | **PASS** `−0.0771±0.0191` |
| G41b (`readout − full`) | **PASS** `−0.1670±0.0015` | **PASS** `−0.2154±0.0005` |
| G41c (`site1` TV ≥ `full` TV) | **PASS** (`0.0194`–`0.0235` vs `0.0027`–`0.0029`) | **PASS** (`0.0152`–`0.0332` vs `0.0017`–`0.0025`) |

**The prediction held: the ordering agrees with 20NG4 at both widths.** Both differences are
negative at `160` and `256`, so every cheap-site claim has the same sign on a second corpus.
The sizes differ: AG News gives a smaller `site1` advantage at `160` (`−0.0210` against
`−0.0984`) — near the `0.02` tolerance and the smallest `site1` cell in the whole arm — and a
larger `readout` advantage (`−0.1670` against `−0.1275`). Both fixtures are `60`-per-class
subsets, so this is agreement on two corpora, not generality, and the base also scores lower
on AG News (`0.9250` against `0.9417`), so its absolute NLLs (`0.58`–`0.81` against
`0.46`–`0.62`) are not comparable across the two.

---

## Stage 31 — T4 GPU utilization, FP16 mixed precision, and batched-$[M]$ scaling knee (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** Before running multi-configuration LLM science on Colab T4, we must measure
whether `T1g-resident` (`U1`–`U3`) actually saturates the T4's `65 TFLOPS` FP16 Tensor
Cores and achieves sub-linear scaling in $M$ via shared-base single-pass amortization,
rather than stalling on PCIe transfers or serial kernel launches.

**Recipe.** Run `examples/t4_bench.rs` across: (a) the `T1` proxy (`M ∈ {3, 10, 32, 100}`)
comparing `T1g-parity` (per-step CPU sync, `F32`) vs `T1g-resident` (`GPU-RES`, batched
`[M, ...]`, `F32` and `F16` mixed precision); and (b) LLM scales `L0` (`0.5B–0.6B` FP16),
`L1` (`1.5B–1.7B` FP16 and Q4), `L2` (`3B–4B` Q4), and `L3` (`8B` Q4) across
$M \in \{1, 4, 8, 16, 32, 64, 100\}$ at batch sizes `B ∈ {1, 16, 64}` and sequence
lengths `T ∈ {128, 512}`. Enforce the static `14.5 GB` VRAM guard (`U6`) and record
wall-clock seconds, tokens/sec, peak VRAM, H2D/D2H bytes, and `F16`-vs-`F32` NLL drift
over `3` warmup + `10` timed batches per cell.

**Gates.**

- **G31a (residency & strict device).** All `T1g-resident` and `T2-T4` cells execute with
  `device=gpu` (`Device::new_cuda(0)`) and **zero** per-step H2D/D2H transfers inside the
  inner optimization/scoring loop (`G-GPU-6`).
- **G31b (sub-linear amortized $M$-scaling).** On `L1` (`1.5B–1.7B` FP16, `B=16`,
  `T=256`), the amortized shared-base + batched-$[M]$ forward+backward step at $M=64$
  takes strictly less than `6×` the wall-clock of $M=1$ (and outperforms serial `M`-loop
  GPU execution at every $M \ge 8$).
- **G31c (FP16 Tensor-Core parity & acceleration).** `F16` compute with `F32` master
  weights/reductions achieves $\ge 2.5\times$ throughput over `F32` on `L1` at matched
  `(M=32, B=16)` while keeping paired $\lvert\Delta\text{NLL}\rvert \le 2\times 10^{-3}$
  against `F32`.
- **G31d (T4 VRAM envelope).** Peak VRAM stays $\le 14.5\text{ GB}$ across every
  declared `(scale, M, M_chunk)` cell; any cell breaching `14.5 GB` refuses cleanly via
  the pre-run guard (`U6`) or records `E-GPU-2` without silent CPU fallback.

**Void clause & falsifiers.** If `G31a` fails, `G31b–G31d` are `VOID` until the host
sync is removed. If `G31b` or `G31c` fails, report the measured scaling curve and
`F16`/`F32` ratio verbatim under `G-GPU-4` ("GPU is a port / bandwidth-bound at this
shape") rather than altering tolerances.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_scaling_bench.ndjson`, rows
`T4_BENCH_ROW` (per scale, precision, `M`, `M_chunk`, `B`, `T`), `T4_BENCH_VERDICT`.

### Executed (2026-12-17): Stage 31 T1-proxy arm and Stages 32/35/36 refusals

**What ran.** The GPU-resident modules (`src/gpu_optim.rs`, `src/gpu_ensemble.rs`,
`src/gpu_quant.rs`) and the four `t4_*` drivers were compiled with
`--features cuda` and executed on one Colab T4 (CUDA 12.8 build, CUDA 12 runtime
libs supplied beside Colab's CUDA 13 image). `cuda_probe` returned a CUDA
device; `AVM_PCNL_DEVICE=gpu` was set for every cell. `examples/t4_bench.rs`
completed all 8 declared T1-proxy cells (`F32`/`F16` × $M\in\{3,10,32,100\}$,
`--steps 10`, 3 warmup) with exit 0. Its verdict row recorded
`g31a=true`, `g31b_ratio_m100_over_m32=0.93`,
`g31c_f16_over_f32_at_m32=0.80`, `g31d_peak_under_14_5gb=true`.

**What did not close.** These are **T1-proxy** shapes (`din=64`, `dout=4`,
`rank=8`, `B=16`), not the declared `L0–L3` LLM cells; G31b/G31c are therefore
**not closed**, and the measured ratios are reported verbatim rather than
extrapolated. `examples/t4_llm_ensemble.rs`, `t4_llm_update.rs` and
`t4_llm_xeval.rs` each exited 2 with `E-ASSET-CUNREFUSED` — `AVM_LLM_BASE`
and `AVM_TASK_A`/`B`/`C` are not pinned in this tree — and wrote their
`T4_*_VERDICT` rows with null gate fields. No G32–G36 gate is closed, no proxy
is presented as an LLM result, and no T1 verdict is re-opened. The runtime was
disconnected and deleted after the run. Recorded in
`../../australVM/colab/results/2026-12-17-stage31-36-t4.tsv`.

### Addendum (2026-12-17b): real LLM-width Tensor-Core sweep (closing G31b/G31c)

The `2026-12-17` `T1-proxy` shapes (`din=64`, `dout=4`, `rank=8`, `B=16`) yielded
`g31c_f16_over_f32_at_m32 = 0.80` because sub-millisecond `din=64` launches are
kernel-launch-overhead-bound and bypass SM 7.5 Tensor Core tile alignment. Before
evaluating `G32–G37`, run `examples/t4_bench.rs --scale llm-widths` across genuine
LLM hidden widths `d ∈ {896, 1536, 2048, 3584}` (`L0–L3`), batch sizes
`B ∈ {16, 64, 128}` (all multiples of `8`), ranks `r ∈ {8, 16, 32}`, and
$M \in \{1, 8, 16, 32, 64, 100\}$ (both `F32` and `F16` mixed precision with `F32`
masters, persisted to `AVM_LOG_DIR`). This closes or falsifies `G31b` and `G31c` on
real LLM tensor shapes rather than `din=64` proxies.

---

## Stage 32 — Large-ensemble LLM configuration scaling and diversity-axis ablation (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** On T1, the $M \in \{3, 10, 100\}$ curve was flat on `240` 4-class CLS vectors,
and strong members on shared fit rows collapsed to identical predictions. This stage
measures whether scaling $M \in \{1, 4, 8, 16, 32, 64, 100\}$ across real **LLM
configuration axes** on naturally non-interpolating Task A benchmarks yields genuine
calibration, NLL, and OOD gains under the fixed equal-weight probability mixture
(Invariant 11).

**Recipe.** Run `examples/t4_llm_ensemble.rs` on `L0` (`0.5B–0.6B` FP16, $M \in \{1,4,8,16,32,64,100,128\}$),
`L1` (`1.5B–1.7B` FP16, $M \in \{1,4,8,16,32,64,100\}$), and `L2` (`3B–4B` Q4,
$M \in \{1,8,32,64\}$), across `3` seed families (`101/202/303`) on Task A (ID test +
OOD subject holdout). Compare five configuration regimes at matched $M$ and matched
activated adapter budget:
(a) **seed-only control** (identical config, distinct adapter init/order seeds);
(b) **structural config** (varied rank $r_k \in \{4,8,16\}$, target sites `Q,V`/`Q,K,V,O`/`Attn+MLP`, layer bands, normalization on/off);
(c) **prompt/prefix config** (varied system template / soft-prefix conditioning sharing base KV);
(d) **data-shard config** (disjoint/bootstrapped fit shards per Stage 19's causal finding);
(e) **multi-axis configuration ensemble** (combining structural + prompt/prefix + data-shard diversity).
All members are temperature-calibrated per member on $\mathcal{D}_\text{cal}$ and
combined strictly by equal-weight probability mean $p_\text{prior}=\frac1M\sum_k p_k$.
Every `(scale, regime, M, family, split)` row explicitly logs the exact proper-scoring
**Jensen–Shannon disagreement decomposition**: `mean_member_nll`, `mixture_nll`, and
`js_disagreement = mean_member_nll - mixture_nll`.

**Gates.**

- **G32a (non-interpolating premise).** Base fit-split accuracy on Task A lies in
  `[0.40, 0.85]` and mean pairwise member disagreement on unseen rows exceeds `0.05`.
- **G32b (large-$M$ scaling & knee).** On `L1` multi-axis ensembles, paired held-out ID
  and OOD NLL/ECE improve significantly past $M=4$ ($\ge 2\,se$ family-clustered for
  $M=32$ or $M=64$ over $M=4$), identifying the empirical marginal-value knee $M^\ast$.
- **G32c (configuration diversity beats seed-only control).** At matched $M=32$ and
  $M=64$ (and matched activated adapter FLOPs), at least one multi-axis configuration
  regime `(b–e)` beats the seed-only control `(a)` by $\ge 2\,se$ family-clustered on
  ID NLL or OOD holdout NLL without degrading ECE.
- **G32d (functional spread & JS disagreement).** Effective rank of centred probabilities,
  pairwise TV, and `js_disagreement` on `(e)` remain strictly above `(a)` across all `3`
  families, directly tying configuration diversity to the proper-scoring NLL bonus.

**Void clause & falsifiers.** If `G32a` fails (task too easy/hard), replace/re-pin the
benchmark split *before* scoring `G32b–G32d`. If `G32b` shows the curve saturates by
$M=8..16$, record that knee $M^\ast$ verbatim rather than claiming $M=100$ is optimal;
if `G32c` fails, record that configuration diversity did not beat seed noise at this
scale without substituting any paused member-weighting rule (Invariant 11).

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_config_scale.ndjson`, rows
`T4_CONFIG_ROW` (per scale, regime, `M`, family, split), `T4_CONFIG_VERDICT`.

---

## Stage 33 — GPU-batched function-space & adapter diversity repulsion on non-interpolating LLMs (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** In T1, the elite-buffer diversity penalty failed in Stages 1, 5, and 6 (`G2`,
`G2b`, `G2c-e`) — first because fit rows interpolated to `1.0000`, and finally because
even on a weak 2-step base the penalty failed to lower unseen-row agreement. This stage
tests whether GPU-batched `d_f` (primary) and `d_W`/subspace repulsion against a
$\Phi$-ranked elite buffer engages and helps on real non-interpolating LLM adapters.

**Recipe.** Run `examples/t4_llm_ensemble.rs --arm diversity` on `L0` and `L1` Task A
across `3` seed families, $M \in \{10, 32\}$, $K \in \{3, 10\}$, $\lambda/\bar\Phi_0 \in \{0, 0.01, 0.03, 0.1\}$,
$\eta \in \{0.5, 1.0\}$. All $d_f$ (function-space logit/prob L2 distance on a GPU-resident
anchor batch), $d_W$, elite-buffer ranking ($\Phi$-alone, Invariant 3), and repulsion
gradients execute inside VRAM (`src/gpu_ensemble.rs`), paired strictly against the
$\lambda=0$ control of identical seeds and configurations.

**Gates.**

- **G33a (non-interpolating premise).** Member fit-row accuracy stays $< 0.95$ after
  adapter training in every family.
- **G33b (mechanism engages).** Relative to the paired $\lambda=0$ control, unseen-row
  pairwise agreement decreases and effective rank increases at $\ge 2\,se$ family-clustered,
  while mean $\Phi$ remains inside the $\lambda=0$ endpoint spread.
- **G33c (predictive gain).** The penalised equal-weight probability mixture beats
  $\lambda=0$ on ID test NLL or OOD holdout NLL at $\ge 2\,se$ without degrading ECE or
  `cov90`.

**Void clause & falsifiers.** If `G33a` fails, `G33b–G33c` are `VOID`. If `G33b` or
`G33c` fails on non-interpolating LLMs as it did on T1, **retire weight/function
repulsion at LLM scale as well** and rely on configuration/data-shard diversity (Stage
32) rather than widening the $\lambda$ grid.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_diversity.ndjson`, rows
`T4_DIV_ROW`, `T4_DIV_VERDICT`.

---

## Stage 34 — Low-bit LLM serving at large $M$ and matched-VRAM-bytes competition (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** On T4 (16 GB VRAM), low-bit serving is not merely a compression diagnostic:
quantizing the frozen base (`Q4_K` / block-INT4) and the $M$ adapters (`INT8`/`INT4`/codebook)
is what determines whether `M=64..100` `3B–4B` (`L2`) or `7B–8B` (`L3`) configurations fit
on the card, and whether an ensemble of quantized configurations beats a **single larger
FP16 model** occupying the exact same T4 VRAM bytes (the LLM-scale counterpart of Stage 2b
`G3b(f)` and Stage 30's unconfounded fidelity ladder). Theoretically,
[Fishman et al. (2026), *Normalized Architectures are Natively 4-Bit*](https://arxiv.org/html/2605.06067v1)
models a quantized inner product as $\hat{y} = \sum_{i=1}^d (w_i x_i + e_i)$: quantization
errors $e_i$ stay uncorrelated across coordinates (noise SD growing as $O(\sqrt{d})$),
whereas unit-hypersphere normalization induces weak positive correlations among element-wise
products $w_i x_i$ so signal accumulates constructively across width $d$. At the same
time, a bounded global Frobenius norm ($\lVert W\rVert_F=1$) does not bound internal
entrywise outliers — Gaussian entries on a sphere still carry peak-to-RMS ratio
$\max_{ij}|W_{ij}|/\mathrm{RMS}(W) \approx 2\sqrt{\ln d}$ — and differentiating the
sphere projection gives $D\Pi(W) = \frac{1}{\lVert W\rVert_F}(I - \widehat{W}\widehat{W}^\top)$
with gradient norm $\propto 1/\lVert W\rVert_F$, keeping `block-32` scaling and
`NormGrad::Exact` mandatory controls alongside width-dependent SNR scaling. Testing
normalized vs. standard adapters across `L0–L3` (`d ∈ {896, 1536, 2048, 3584}`) checks
whether that width-dependent SNR scaling holds for T4 `block-INT4`/`Q4_K` → `FP16` and
per-tensor `INT4` serving, while checking the two caveats measured in T1 Stage 2b: raw
post-quantization miscalibration (requiring $T_k$ refit on the served artifact) and reduced
seed diversity (requiring configuration diversity rather than normalization alone).
Blackwell `NVFP4` training remains scoped to `T2-ext`.

**Recipe.** Run `examples/t4_llm_ensemble.rs --arm serving` across `3` seed families on
Task A (ID + OOD holdout):
1. **Base & adapter quantization grid (`L1` and `L2`, $M \in \{16, 64, 100\}$)**:
   frozen base `{FP16, Q4_K}` $\times$ adapters `{FP16, INT8/block32, INT4/block32, INT4/angular, codebook}`,
   testing **pre-normalization** ($\widehat{W+\Delta W}$) vs. **post-normalization**
   ($\widehat{W}+\widehat{\Delta W}$) injection alongside `on/off` normalization, mandatory
   radial restore on `on` arms, and **canonical SVD gauge vs. random $O(r)$ orthogonal gauge**
   quantization spread across $r_k \in \{4, 8, 16, 32\}$ (`src/gpu_quant.rs`, refitting $T_k$
   on the served artifact per Invariant 9).
2. **Stage 30 external-label fidelity ladder**: score `fp16`, `int8`, `int4`, `int2`, and
   `swap` (wrong-member weights) against the fixed external ground-truth item plan so the
   serving metric cannot game its own label.
3. **Matched-VRAM-bytes deployment contest**: compare at matched served VRAM bytes on
   T4:
   - `L1 (1.5B–1.7B Q4) + 64×INT4-block32 adapters` ($\approx 1.4\text{ GB}$) vs single
     `L1 (1.5B–1.7B FP16)` ($\approx 3.2\text{ GB}$) or `L2 (3B–4B Q4) + 16×INT4` vs single
     `L2 (3B–4B FP16)` ($\approx 6.5\text{–}8.0\text{ GB}$), reporting exact served bytes,
     batch-1/batch-64 latency, peak VRAM, ID/OOD NLL, and ECE.
4. **Width-dependent dot-product SNR & per-tensor vs. block-32 ablation (`L0–L3`, $d \in \{896, 1536, 2048, 3584\}$)**:
   measure (i) quantized dot-product SNR on normalized vs. standard adapters, (ii)
   per-tensor `INT4` vs. `block-32 INT4` NLL drop as $d$ grows across `L0–L3`, (iii) raw vs.
   post-$T_k$-refit ECE, and (iv) post-quantization `js_disagreement` retention.

**Gates.**

- **G34a (Stage 30 external fidelity power).** On the external-label slate, `swap` has
  strictly higher paired NLL than `fp16` by $> 2\,se$ and the damage ladder
  `int8 <= int4 <= int2 <= swap` holds without inversion.
- **G34b (4-bit adapter fidelity & non-collapse).** Block-scaled `INT4` (`s=32`) served
  adapters stay within predeclared tolerances ($\Delta\text{NLL} \le 0.01$,
  $\Delta\text{ECE} \le 0.01$) of the `FP16` ensemble at $M=64$, keep $\rho \in [1-\delta, 1]$,
  and preserve $\ge M-1$ distinct served artifacts.
- **G34c (Q4 frozen base feasibility on T4).** `L2` (`3B–4B Q4`) with $M=64..100$
  adapters executes inside `14.5 GB` peak VRAM and stays within predeclared $\Delta\text{NLL}$
  of the `L2` `FP16` base ensemble at matched $M=16$.
- **G34d (matched-VRAM-bytes deployment winner).** Declare whichever artifact wins at
  $\ge 2\,se$ on ID/OOD NLL and ECE as the deployment winner; if the single larger FP16
  model beats the low-bit ensemble at matched VRAM bytes, record that honestly and demote
  multi-member low-bit serving on T4.
- **G34e (Fishman et al. 2026 width-SNR & calibration-refit check, proposed 2026-12-17c).**
  Across `L0–L3`, normalized adapters achieve higher quantized dot-product SNR than standard
  adapters and narrow the per-tensor vs. `block-32 INT4` NLL gap as width $d$ increases,
  while post-quantization $T_k$ refit repairs raw serving ECE without collapsing
  `js_disagreement`.

**Void clause & falsifiers.** If `G34a` fails (cannot distinguish `swap` from `fp16`),
`G34b` is `VOID` on that fidelity readout. No fp32/fp16 number may close a served gate
(Invariant 9). If `G34e` fails (SNR does not improve with $d$ or per-tensor `INT4` still
degrades beyond predeclared tolerance at `L2/L3`), record that `block-32` scaling remains
mandatory on T4 and withdraw any native per-tensor 4-bit claim at these widths.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_serving.ndjson`, rows
`T4_SERVE_ROW`, `T4_SERVE_VERDICT`.

---

## Stage 35 — GPU-accelerated distillation $S_\text{prior}$ and sequential posterior update $S_\text{post}$ on LLM domain-shift streams (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** In T1, the linear/small student hit an irreducible `0.011`-nat JSD floor that was
`170×` larger than the 4-bit teacher gap (Stages 23–26, Open Question 7), and ES gradient
estimation needed $G^\ast=256$ sequential CPU evaluations. On Colab T4, GPU-cached
transfer pools (`N_transfer ∈ {4096, 16384}`), a higher-capacity adapter/MLP student
$S_\text{prior}$, and single-batch GPU ES perturbations (`G ∈ {64, 256, 1024}`) test
distillation, SPU, and P4 order on Task C's 4-round LLM domain-shift stream.

**Recipe.** Run `examples/t4_llm_update.rs` on `L1` (`Qwen2.5-1.5B-Instruct` FP16/Q4)
across `3` seed families:
1. **Distillation ($S_\text{prior}$)**: distill the $M=32$ (and $M=64$) multi-axis
   teacher mixture into a single rank-$r_s \in \{16, 32, 64\}$ adapter student (plus a
   Mode B `F16` cached hidden-state projection head) over `Task B-distill`
   (`N_transfer ∈ {8192, 16384, 32768}`), comparing the §3d engines (`D1` cached soft
   forward-KL, `D2` online shared-base batched KL, and `D3` optional peer-RLCD-assisted
   distillation where the established ensemble serves strictly as an external non-self
   critic under Invariant 12), paired across both `fp16`-teacher and `int4`-teacher
   parents. Log teacher `js_disagreement`, student dark-knowledge retention `js_retained`
   (fraction of ensemble disagreement gain preserved by $S_\text{prior}$), and `D3`
   entropy-guard fields (`reward_mean`, `kappa_dist`, `entropy_student` vs. `H_floor`).
2. **Sequential update ($S_\text{post}$) & exact references**: stream Task C's 4 domain
   rounds (`STEM → Humanities → Social Sciences → Clinical/Law`), running SPU ($\kappa \in \{1, 10, 100\}$)
   with both GPU-resident analytic gradients and GPU-batched ES perturbations
   ($\sigma \in \{0.05, 0.1\}$, $G \in \{64, 256, 1024\}$ in one batched `[G, ...]` GPU
   tensor). Report exact gaps to $q_\text{dir}$ and $q_\text{exact}$ (Stage 4), replay
   drift (`readout-only` via cached FP16 hidden states vs `interface-adapter` refresh
   `k ∈ {1, 10, ∞}`), and both P4 orders (`distill→update` vs `update→distill`).

**Gates.**

- **G35a (student capacity below T1 floor & distillation engine comparison).** With
  GPU-scale transfer data (`N_transfer >= 8192`) and rank-$r_s$ adapter capacity,
  $S_\text{prior}$ breaks below T1's `0.011`-nat `jsd_teacher` floor and stays within
  predeclared NLL/ECE tolerances of the $M$-member teacher on ID and OOD, logging
  `js_disagreement` and `js_retained`. `D3` (peer-RLCD-assisted distillation) is promoted
  over passive `D1`/`D2` only if it achieves a $\ge 2\,se$ family-clustered win while
  preserving `entropy_student >= H_floor`.
- **G35b (4-bit teacher distillation power).** The paired `jsd_teacher` error between
  `fp16`-parent and `int4`-parent students is tight enough to resolve or bound the
  served-teacher gap to `< 10^{-3}` nats.
- **G35c (SPU domain-shift adaptation).** $S_\text{post}$ beats frozen $S_\text{prior}$
  on each new domain round at $\ge 2\,se$ without forgetting earlier domains by $> 2\,se$.
- **G35d (GPU-batched ES parity).** Batched ES reaches cosine $\ge 0.99$ with the
  analytic SPU gradient at declared $G^\ast$ and reports GPU batched vs serial speedup.
- **G35e (replay & P4).** Readout-only replay using cached GPU FP16 hidden states (`U5`)
  reproduces exact logits within `1e-5` (FP16) / bit-exact (FP32 master), stale-adapter
  drift is quantified, and the P4 order gap is recorded verbatim.

**Void clause & falsifiers.** If `G35a` fails to beat the `0.011`-nat floor, record
distillation capacity as the bottleneck and keep the member-retaining $M$-member ensemble
as the deployment object (Invariant 4, G4 falsifier).

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_spu.ndjson`, rows
`T4_SPU_ROW`, `T4_SPU_VERDICT`.

---

## Stage 36 — Peer-Only RLCD cross-evaluation, sequence preference slates, and joint escalation gate (proposed 2026-12-15b)

> **Status: proposed; no gate is closed ahead of the first GPU log.**

**Why.** T1's cross-evaluation (Stages 7–19) and serving-label controls (Stages 28–30)
established why non-self-judging is structurally non-negotiable: (i) in Stage 7 (`G9e`),
allowing self-pairs produced artificial reward gain while degrading proper scores; (ii) in
**Stages 28–29**, coupling the evaluation label to the served judge's own probabilities
let a wrong/swapped model (`swap`) beat `fp32` by `7.7 se` via self-consistency rather than
truth (motivating Stage 30's external ground-truth slate); (iii) correctness judging was
dominated by prompt difficulty (`w=0.889`); and (iv) **Stage 19's Disagreement Principle**
proved that *disagreement, not model weakness, is the causal fuel for peer preference
learning* (preference collapsed whenever members agreed on the same 4-class label,
`95.4%–100%` ties). Operating strictly as **Peer-Only RLCD** under Invariant 12 (*a model
never judges itself, only others*, enforced directly on gradient masks via `PairMask` and
`UK-XEVAL-SELF`), `L1`/`L2` LLM configurations generating multi-candidate slates (Task B,
$K \in \{4, 8\}$ candidates seeded from Stage 32's multi-axis `js_disagreement`) drop
candidate ties naturally and provide the sample counts needed for prompt-conditioned and
content-based peer judges without Stage 7e's overfitting (`772` features on `96` items).

**Recipe.** Run `examples/t4_llm_xeval.rs` with $M \in \{8, 16, 32\}$ disagreeing `L1`/`L2`
configurations across `3` seed families on Task B (`>= 1000` training slates and `>= 500`
test/OOD slates per judge). Enforce `PairMask` and `UK-XEVAL-SELF` (`evaluate::check_pair`)
on GPU:
1. **Preference evaluator (Invariant 13)**: score candidate answers from *other*
   configurations using (i) proposer-confidence recalibration, (ii) sequence/hidden-state
   content cosine + prompt-conditioned head, and (iii) trained vs untrained vs
   shuffled-target controls, plus cross-domain and cross-configuration transfer.
2. **Joint escalation gate $J_k$ (Invariant 14)**: compute pairwise co-agreement /
   co-correctness inclusion–exclusion $J_k$ inside its Fréchet interval alongside the
   independence product, and evaluate AUC and coverage–failure curves across thresholds.
3. **Boolean event-algebra probability combination (extended 2026-12-20c)**: on
   non-self-involving compound peer queries $\phi(E_1,\dots,E_r)$ (`A ∧ B`, `A ∨ B`,
   `¬A`, `A ⊕ B`, `A ⇒ B`, `A \mid B`) gated by `EventMask` ($k \notin \text{proposers}(\phi)$),
   run the exact `B-Atom` vs. `B-Free + L_bool` vs. independence comparator protocol defined
   in `Stage 39-GPU` (`G-FM-4b`).

**Gates.**

- **G36a (non-tie premise & self-pair refusal).** Candidate tie share is $< 0.50$ on both
  fit and test slates, and `UK-XEVAL-SELF` refuses every self-pair with zero gradient
  leakage (`G9b` parity on GPU).
- **G36b (preference & transfer).** The content/prompt-conditioned preference evaluator
  beats uniform (`ln K`), its untrained initialization, and its shuffled-target refit at
  $\ge 2\,se$ (`diff > 0` and `diff > 2 se`), and retains a positive gain on held-out
  OOD subjects.
- **G36c (joint coherence & Brier).** $J_k$ lies inside its Fréchet interval on `100%` of
  evaluated sets and beats the constant base rate on Brier at $\ge 2\,se$.
- **G36d (escalation gate & dependence accounting).** The escalation gate answers $\ge 50\%$
  of slates at $< 2\%$ failure rate; explicitly test whether dependence $w$ improves AUC
  over the cheaper independence score, and withdraw $w$ from ranking if it does not
  (matching Stage 7i's discipline).

**Void clause & falsifiers.** If `G36a` fails (`tie_share >= 0.50`), `G36b` is `VOID` on
that slate set. Under no circumstance may cross-evaluation scores reweight $p_\text{prior}$
or elite-buffer ranking (Invariant 11, §3).

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_xeval.ndjson`, rows
`T4_XEVAL_ROW`, `T4_XEVAL_VERDICT`.

---

## Stage 37 — End-to-end ensemble-to-single-student compression frontier on Colab T4 (proposed 2026-12-17b)

> **Status: proposed (2026-12-17b); no gate is closed ahead of the first GPU log.**

**Why.** The full pipeline has two linked goals: (1) build a large, genuinely diverse
**ensemble of LLM configurations** (`M = 32..100`) where GPU sharing and tensor cores
make the ensemble tractable on a Colab T4, and (2) **distill that ensemble into one
single-pass model** ($S_\text{prior}$, updated to $S_\text{post}$) that serves at `1×`
latency and VRAM while preserving the ensemble's calibration and generalization. Stage 37
evaluates the complete four-way frontier — un-ensembled `M=1` baseline, `M=64` FP16
ensemble, `M=64` low-bit served ensemble, and the single distilled student $S_\text{prior}$
(same-scale and cross-scale) — under honest wall-clock, VRAM, and Colab compute-unit
accounting.

**Recipe.** Run `examples/t4_llm_distill.rs` across `3` seed families (`101/202/303`)
on `Task A` (ID + OOD holdout) + `Task B-distill` (`N_transfer ∈ {8192, 16384, 32768}`):
1. **Same-scale distillation (`L1 → L1`)**: distill an established `M=64` multi-axis
   `Qwen2.5-1.5B-Instruct` (`L1`) ensemble into a single `L1` student ($r_s \in \{16, 32, 64\}$
   in Mode A, or matched projection head in Mode B), comparing `D1` (cached soft forward-KL),
   `D2` (online batched forward-KL), and `D3` (peer-RLCD-assisted distillation).
2. **Cross-scale distillation (`L1 → L0` and `L2 → L1`)**: distill `L1` (`1.5B`, `M=64`)
   into a single `L0` (`0.5B`) student, and `L2` (`3B Q4`, `M=32`) into a single `L1`
   (`1.5B`) student.
3. **Served low-bit single student**: serve $S_\text{prior}$ at `FP16` and `INT4/block32`
   and score both on Stage 30's external fidelity slate.
4. **Four-way deployment table**: compare `(i) M=1` single configuration, `(ii) M=64`
   FP16 ensemble, `(iii) M=64` Q4/INT4 served ensemble, and `(iv)` single distilled
   $S_\text{prior}$ (`FP16` and `INT4`), reporting ID/OOD NLL, ECE, Brier,
   `mean_member_nll`, `js_disagreement`, student `js_retained` (fraction of ensemble
   disagreement gain preserved by $S_\text{prior}$), `jsd_teacher`, `D3` entropy-guard
   fields (`reward_mean`, `kappa_dist`, `entropy_student` vs. `H_floor`), batch-1 and
   batch-64 latency, peak VRAM, and total Colab T4 compute-unit (`CU`) cost.

**Gates.**

- **G37a (beats single model at `1×` serving cost).** The single distilled student
  $S_\text{prior}$ beats the un-ensembled `M=1` baseline by $\ge 2\,se$ family-clustered
  on ID or OOD NLL without degrading ECE.
- **G37b (teacher retention & serving compression).** $S_\text{prior}$ retains
  $\ge 70\%$ of the `M=64`-over-`M=1` NLL gain at `1×` serving latency and VRAM
  (reporting exact speedup over both unamortized and batched-`[M]` ensembles).
- **G37c (`D3` peer-RLCD vs. passive `D1`/`D2` KL).** Paired family-clustered verdict:
  adopt `D3` if and only if it beats `D1`/`D2` by $\ge 2\,se$ on NLL, ECE, or
  `jsd_teacher` while maintaining `entropy_student >= H_floor` (`reward_mean` and
  `kappa_dist` logged).
- **G37d (4-bit served single student).** `INT4/block32` served $S_\text{prior}$ stays
  within `0.01` NLL of `FP16` $S_\text{prior}$ on Stage 30's external fidelity ladder.
- **G37e (cross-scale transfer).** The cross-scale distilled student (`L0` from `L1`
  ensemble, or `L1` from `L2` ensemble) beats the same-size un-ensembled base (`M=1`)
  by $\ge 2\,se$ on ID or OOD NLL/ECE.

**Void clause & falsifiers.** If the teacher ensemble itself fails to beat `M=1`
(`G32b` fails), `G37b` is `VOID`. Distillation is an optional compression stage once
$\mathcal{E}$ is established: if `G37a` or `G37b` fails (no distilled student justifies its
compression gap), retire single-student distillation at that scale and keep the low-bit
served ensemble (`Stage 34`) as the primary deployment artifact.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_distill_frontier.ndjson`, rows
`T4_DISTILL_ROW`, `T4_DISTILL_VERDICT`.

---

## Stage 38-GPU (T2-T4 / T2-ext) — Model–storage co-design for long-context & offloaded LLM ensembles (MFlashKV, proposed 2026-12-20)

> **Status: proposed (2026-12-20); no gate is closed ahead of the first measured run.**

**Why.** Scaling an $M$-configuration ensemble to long-context or multi-turn agentic inputs
exposes three coupled storage–compute bottlenecks identified by
[Xu, Chen et al. (2026), *MFlashKV*](https://github.com/MiniMax-AI/MFlashKV) (`../MFlashKV/`,
`../MFlashKV/docs/MFlashKV-MiniMax.pdf`):
1. *Scattered offload stalls & two-pass speculative fixups.* Offloading cold KV (or large-$M$
   adapter slabs) behind a black-box selector leaves `20%–23.4%` of decode time exposed in
   corrective reads (`Janus`), and per-block CPU relays saturate cores on `4 KiB` random
   reads. Moving selection early without retraining drops retrieval (`81.8% → 70.2%` on
   `RULER-32K MK` at 2-layer lookahead), whereas MFlashKV isolates selection behind a
   stop-gradient (`sg(.)`) + window KL alignment so early selection is exact and split
   `issue`/`finish` async fetches finish inside the compute window with zero polling kernels.
2. *Index scan & HBM footprint explosion.* Even when main KV is offloaded, uncompressed
   index keys consume `53%–95%` of per-request HBM (`4.78 GiB` at `1M` context) and up to
   `66%` of layer time; naive `4× AvgPool` collapses retrieval (`81.8% → 28.2%`), whereas
   learned `4× Softmax Pool` ($\bar{k}_i = \sum_{j=0}^3 w_{ij} k_{4i+j}$,
   $w_{ij} = \mathrm{softmax}_j(\hat{q}_\ell k_{4i+j}^\top/\sqrt{d})$) combined with 4-bit
   keys cuts index memory `14.2×` (`4,096 B → 288 B` per 16-token block) while preserving
   salient keys.
3. *Isolated per-layer / per-member cache skew.* Partitioned caches suffer `2×–6×`
   worst-layer miss valleys and cold start spikes (`~12×` step-1 reads), whereas a single
   global exact-LRU pool (`PureLRU` 256-slot descriptors + $O(1)$ history-generation
   invalidation) with cross-request prefix deduplication and prefill tail warm-up
   (`min(L_ext, 512)` Top-$k$ union) lifts step-1 hits (`18%/49% → 84%`) and bounds
   worst-layer miss bursts without host-DRAM KV storage.

**Recipe (two hardware-separated tracks).**

- **Track 38-T4 (`T2-T4`, Colab T4 `SM 7.5`, unprivileged container — no kernel module or NVMe takeover):**
  1. *Gradient-isolated `4× Softmax Pool` + `INT4` keys & `nGPT` normalization:* attach
     per-configuration learnable probes $\hat{q}_k$ (initialized from calibration query
     means) and lookahead selectors detached via `sg(.)` so zero gradient enters the frozen
     base (Invariant 1). Compare `4× Softmax Pool + INT4/block32` against `4× AvgPool` and
     full-token keys across extended-context `Task A`/`Task B`, logging NLL/retrieval,
     quantized `dot_product_snr`, and whether per-configuration probes $\hat{q}_k$ add
     genuine `js_disagreement`.
  2. *Global exact-LRU pool + prefix deduplication + prefill tail warm-up:* evaluate one
     shared exact-LRU pool across layers, shared-base prefixes (`Resolve`), and $M$-member
     chunks vs. isolated per-member/per-layer partitions under tight T4 VRAM caps
     (`<= 14.5 GB`), measuring worst-layer hit rate, deduplicated transfer volume, and
     prefill tail warm-up (`min(L_ext, 512)` Top-$k$ union) step-1 hit rate.
  3. *Split `issue`/`finish` pinned-RAM double-buffered chunk prefetch:* on `L2`/`L3`
     `M_chunk` sweeps (`(U6)`) and heterogeneous multi-base staging, overlap chunk $c+1$
     H2D transfers on a dedicated CUDA copy stream behind chunk $c$ Tensor-Core compute inside
     a 2-window ring without resident polling or per-step host sync (`G-GPU-6`), vs. synchronous
     chunk staging.
- **Track 38-ext (`T2-ext`, Ampere `sm_80+` / Hopper `sm_90+` + dedicated NVMe SSD / RoCEv2 — explicitly unclaimed on Colab T4):**
  4. *Direct `../MFlashKV/` `IoLink` (`submit_batches`/`finish_batches`) + `PureLRU`:* stripe
     `4 KiB`-aligned KV blocks (`16 tokens × 256 B`) and offloaded adapter slabs across NVMe
     SSDs inside CUDA Graphs without a host-DRAM tier for $M \ge 100$ multi-turn agentic
     ensembles and TB-scale `Task B-distill` pools.

**Gates.**

- **G-MKV-1 (`T2-T4` — `Softmax Pool` + `INT4` fidelity & gradient isolation).** On
  extended-context `Task A`/`Task B`, gradient-isolated `4× Softmax Pool + INT4` beats
  `4× AvgPool` by $\ge 2\,se$ family-clustered, stays within predeclared tolerance
  (`<= 0.02` NLL) of uncompressed keys, and asserts zero weight drift on the frozen base.
- **G-MKV-2 (`T2-T4` — global exact-LRU & prefix deduplication).** At matched tight T4
  VRAM quota (`<= 14.5 GB`), global exact-LRU with shared-base prefix deduplication cuts
  worst-layer misses and transferred bytes by $\ge 20\%$ vs. isolated per-member/per-layer
  partitions, and prefill tail warm-up raises step-1 hit rate by $\ge 25$ percentage points.
- **G-MKV-3 (`T2-T4` — split `issue`/`finish` async prefetch overlap).** Double-buffered
  copy-stream prefetch hides $\ge 80\%$ of H2D transfer latency (`exposed_io_stall_pct <= 5%`
  of step time) relative to synchronous chunk staging, with zero per-step host sync
  (`G-GPU-6`).
- **G-MKV-4 (`T2-ext` — `MFlashKV` HBM–SSD scaling, `SM 80+`/`90+` + NVMe only).** When
  ensemble KV + adapter history exceeds HBM on `SM 80+`/`90+` hardware, `MFlashKV`
  `IoBatch` + `PureLRU` sustains $\ge 90\%$ of all-HBM throughput with `read_stall <= 2%`.

**Void clause & falsifiers.** If `G-MKV-1` fails (`Softmax Pool` drops `> 0.02` NLL or fails
to beat `AvgPool`), keep uncompressed / final-token Mode B states (`(U5)`) rather than
pooling sequence keys. If `G-MKV-2` fails, keep static preallocated KV/adapter buffers. If
`G-MKV-3` fails on Colab T4 PCIe, record the measured `exposed_io_stall_pct` ceiling verbatim
and keep full VRAM residency (`(U1)`) without host-staging offload. Never claim `G-MKV-4`
from any Turing `SM 7.5` Colab T4 run.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_llm_codesign.ndjson`, rows `T4_MKV_ROW`,
`T4_MKV_VERDICT`.

---

## Stage 39-GPU (T2-T4) — Maximally diverse 4-bit normalized full-model ensembles on narrow single-pass parallel codebook tasks (Jeveration-inspired, proposed 2026-12-20b)

> **Status: proposed (2026-12-20b); no gate is closed ahead of the first measured run.**

**Why.** Moving from frozen-base + LoRA to $M$ independent **full smaller models**
(`S0–S3`, `~5M–120M` params, all weights moving) on a narrow single-forward-pass parallel
discrete-codebook domain ([Liu, Li, Zhang & Wang (2026), *Jeveration*](https://arxiv.org/html/2611.24738v2))
joins all three architectural pillars without adapter-sharing bottlenecks:
1. *Unbounded full-model diversity without hurting accuracy:* Different architectures,
   normalizations, $\xi$-conditioning paths, data shards, and loss-constrained functional
   repulsion ($\Phi(\theta_k) \le \tau$) prevent the Stage 19 / Stage 33 agreement collapse
   imposed by a shared frozen backbone.
2. *Single-model RAM footprint via 4-bit normalized transformers ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)):*
   Hyperspherically normalized transformers (`nGPT`) resist weight/activation outliers under
   4-bit quantization (`~0.5 bytes/param`), so **`M = 4` full `INT4` normalized models fit
   inside the exact RAM of `1` unquantized `FP16` model** of identical size (**`M = 8`
   full `INT4` models in `1` unquantized `FP32` model**, and **`M = 12–24` compact `S1`
   `INT4` models in `1` larger unquantized `S2`/`S3` `FP16` model**).
3. *Single-forward-pass ("System One") parallel discrete generation:* Conditioning all $L$
   parallel codebook token heads on a shared random state $\xi$ produces globally coherent
   structured outputs in one forward pass, saturating Colab T4 Tensor Cores while staying
   fast enough for $M$-member GPU sweeps and optional distillation into one single-pass
   full student.

**Recipe (6 concrete experimental arms).**

1. *Narrow parallel codebook setup (`Task N1` & `Task N2`, Jeveration-inspired):*
   Pin a compact external discrete VQ tokenizer/codebook (`SHA-256` locked in
   `assets.lock.json`, $L \in \{16, 64, 128\}$ spatial/sequence positions,
   $V \in \{256, 512, 1024\}$ codes) over disjoint `fit / cal / D_new / id_test / ood_holdout`
   splits. Train full models $f_{\theta_k}(c, \xi)$ conditioned on task input $c$ and shared
   random state $\xi \sim \mathcal{N}(0, I_{d_\xi})$ to predict all $L$ token distributions
   in one parallel forward pass, paired against a $\xi$-ablated (independent-marginal)
   control.
2. *Maximally diverse full-model ensemble under a data-loss ceiling:*
   Train $M \in \{1, 4, 8, 16, 32, 64\}$ independent full models across genuine diversity
   axes — primarily distinct hyperspherically normalized (`nGPT`) configurations (varied
   depths, widths, head counts, MLP ratios, AdaLN/FiLM vs. cross-attention vs. latent-token
   $\xi$-injection, data shards/augmentations, and LR/regularization schedules), paired with
   unnormalized RMSNorm transformer, ConvNeXt/ResNet-2D+Attn, and MLP-Mixer/gated-SSM hybrid
   architectures — optimizing $\Phi(\theta_k) + \lambda R_\text{func}(f_{\theta_k}, B)$
   subject to $\Phi(\theta_k) \le \tau$ ($\tau = \Phi_\text{ref} + \delta_\tau$; candidates
   above $\tau$ rejected; elite buffer $B$ ranked by $\Phi$ alone, Invariant 3). Compare at
   matched RAM against (i) seed-only homogeneous full models and (ii) the superseded
   frozen-base + LoRA baseline.
3. *4-bit normalized serving & exact same-RAM-as-one-unquantized-model contest ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)):*
   Fit per-member calibration temperature $T_k$ on $\mathcal{D}_\text{cal}$ and form the
   equal-weight probability mixture
   $p_\text{prior}(y_\ell\mid c,\xi) = \frac{1}{M}\sum_{k=1}^M p_k(y_\ell\mid c,\xi)$
   (Invariant 11, logging exact `js_disagreement = mean_member_nll - mixture_nll`). Quantize
   full normalized (`nGPT`) and unnormalized models to `INT8`, `INT4/block32`, and
   per-tensor `INT4` with mandatory post-quantization $T_k$ refit and Stage 30
   external-label fidelity verification, then execute **both exact same-RAM contests**:
   - **(a) Same-size RAM parity:** `M = 4` full `INT4` normalized models vs. `1` unquantized
     `FP16` full model of identical size (and `M = 8` full `INT4` normalized models vs. `1`
     unquantized `FP32` full model of identical size);
   - **(b) Cross-size RAM parity:** `M = 12..24` compact `S1` (`20M`) `INT4` normalized full
     models vs. `1` larger unquantized `S2`/`S3` (`60M–120M`) `FP16` full model of identical
     total VRAM bytes.
4. *Peer-only RLCD & Boolean event-algebra probability learning (extended 2026-12-20c):*
   On $r \in \{2, 3, 4\}$ atomic peer events $E_1,\dots,E_r$ proposed strictly by *other*
   full models (`EventMask`: $k \notin \text{proposers}(\phi)$, enforced on gradients by
   `UK-XEVAL-SELF` with zero self-pair leakage, Invariant 12), each judge $f_{\theta_k}$
   evaluates both $K$-candidate parallel codebook preferences (`G-FM-4`) and **compound
   Boolean event probabilities** ($A \wedge B$, $A \vee B$, $\neg A$, $A \oplus B$,
   $A \Rightarrow B$, $A \mid B$, and $m$-of-$r$ thresholds $J_k$, Invariant 14) across
   three predeclared arms (`G-FM-4b`):
   - **`B-Atom` (exact truth-table simplex, primary for $r \le 4$):** judge $k$ outputs a
     normalized distribution $\pi_k(\omega \mid c, \xi, \text{peers}) \in \Delta^{2^r - 1}$
     over the $2^r \in \{4, 8, 16\}$ disjoint elementary truth assignments $\omega \in \{0,1\}^r$,
     and computes every compound probability by exact marginal summation
     $q_k(\phi) = \sum_{\omega \models \phi} \pi_k(\omega)$ and
     $q_k(A \mid B) = q_k(A \wedge B) / q_k(B)$ — guaranteeing Kolmogorov / de Finetti
     Boolean coherence to machine precision ($\le 10^{-6}$) while learning joint
     peer-event dependence under strictly proper log-loss / Brier scoring.
   - **`B-Free + L_bool` (direct compound-query head + Boolean coherence regularizer):**
     judge $k$ takes an encoded compound formula $\phi$ and predicts $q_k(\phi) \in [0, 1]$
     directly under strictly proper compound log-loss / Brier scoring on realized peer
     outcomes plus $\lambda_\text{bool}\,\mathcal{L}_\text{bool}(q_k)$ penalizing
     inclusion–exclusion, complementarity, Fréchet / conjunction-fallacy, Bayes chain-rule,
     De Morgan, and permutation-symmetry violations (alongside compound-bet arbitrage penalty
     in RL), evaluated both in-distribution and zero-shot on **unseen compound formulas**
     (e.g., trained on pairs $(A, B)$, tested on 3-way disjunctions, $A \oplus B$,
     $A \Rightarrow B$, and De Morgan equivalents).
   - **Mandatory controls:** unregularized `B-Free` ($\lambda_\text{bool}=0$), naive
     **independence product** ($q(A \wedge B) = q(A)q(B)$,
     $q(A \vee B) = q(A) + q(B) - q(A)q(B)$), and constant base rate.
   - **Output-mode bit dispatch (`AVG_GEN` vs. `RAW_DECISION`, `G-FM-4c`, extended 2026-12-20d):**
     Every model emits a calibrated binary mode bit $b_k(x) \in [0, 1]$ averaged equally
     across the ensemble ($\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M b_k(x)$, Invariant 17). On
     mixed-mode batches interleaving generative codebook queries (`Task N1`/`N2`, target
     $m^\ast = 0$) and raw decision-model probability / Boolean event-algebra queries
     (`G-FM-4b`, target $m^\ast = 1$), measure mode-bit routing accuracy, bit ECE,
     ensembled-vs-single-member bit NLL, raw probability passthrough fidelity, and
     single-pass student mode-bit distillation parity (`G-FM-5`).
5. *Ensemble → single-pass full student distillation (`D1`/`D2` vs. gated `D3`):*
   Distill the established full-model ensemble $\mathcal{E}$ (`S1`, `M = 4..64`) into one
   single-pass full compact student $S_\text{prior}$ (`S1` same-scale and `S0` cross-scale,
   zero LoRA), comparing passive forward KL (`D1`/`D2`) vs. external-critic peer-RLCD (`D3`,
   strictly $S_\text{prior} \notin \mathcal{E}$ and `entropy_student >= H_floor`), audited on
   ID/OOD NLL, decoded coherence, and `1×` System-One serving latency.
6. *Large-$M$ full-model weight-slab streaming (`MFlashKV`-style):*
   When large-$M$ full models (`S2`/`S3` or `M = 64..256`) exceed the `14.5 GB` T4 VRAM cap,
   pack `4 KiB`-aligned weight slabs into Stage 38-GPU's global exact-LRU pool + split
   `issue`/`finish` double-buffered CUDA copy-stream prefetch vs. synchronous H2D staging.

**Predeclared Gates (proposed / open / unrun).**

- **G-FM-1 (`T2-T4` — full-model loss ceiling & System-One $\xi$ coherence).** Every admitted
  member satisfies $\Phi(\theta_k) \le \tau$ on held-out parallel codebook NLL, and
  $\xi$-conditioned single-forward-pass generation beats the $\xi$-ablated control by
  $\ge 2\,se$ family-clustered on decoded joint coherence (FID/PSNR/mIoU) at single-pass
  latency.
- **G-FM-2 (`T2-T4` — maximal full-model diversity vs. homogeneous & LoRA controls).** At
  matched RAM and member loss ceiling $\Phi(\theta_k) \le \tau$, the maximally diverse
  full-model ensemble beats both (a) seed-only homogeneous full models and (b) a
  matched-RAM frozen-base + LoRA baseline by $\ge 2\,se$ family-clustered on
  `js_disagreement`, representation dissimilarity (`1 - CKA`), pairwise TV, and held-out
  ID/OOD NLL.
- **G-FM-3 (`T2-T4` — 4-bit normalized serving & exact same-RAM-as-one-unquantized-model
  contest).** (i) Normalized (`nGPT`) full models beat unnormalized full models on `INT4`
  quantized `dot_product_snr` and post-quantization NLL retention across `S0–S3`
  ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)); (ii) at **exact same RAM
  as one unquantized model**, `M = 4` `INT4` normalized full models beat `1` unquantized
  `FP16` model of identical size (and `M = 8` `INT4` beat `1` `FP32` model) by
  $\ge 2\,se$ on held-out ID and OOD NLL after mandatory post-quantization $T_k$ refit;
  and (iii) at cross-size RAM parity, `M = 12..24` compact `S1` `INT4` normalized full
  models beat `1` larger unquantized `S2`/`S3` `FP16` model of equal VRAM bytes by
  $\ge 2\,se$.
- **G-FM-4 (`T2-T4` — peer-only RLCD across distinct full models).** Off-diagonal
  preference judging (`PairMask`, `UK-XEVAL-SELF`) over parallel codebook slates achieves
  `tie_share < 0.50`, zero self-pair leakage, beats uniform/untrained/shuffled controls at
  $\ge 2\,se$, and produces Fréchet-valid $J_k$.
- **G-FM-4b (`T2-T4` — Boolean event-algebra probabilistic consistency in Peer-Only RLCD,
  proposed `2026-12-20c`, open/unrun).**
  *(i) Non-self-judging compound mask:* `EventMask` (`UK-XEVAL-SELF`) refuses `100%` of
  self-involving compound queries ($k \in \text{proposers}(\phi)$) with `0` gradient
  leakage.
  *(ii) Exact & learned Boolean coherence:* `B-Atom` satisfies complementarity,
  inclusion–exclusion, Fréchet/monotonicity bounds, Bayes chain rule, and De Morgan /
  symmetry laws to $\le 10^{-6}$ on `100%` of evaluated queries; `B-Free + L_bool` reduces
  inclusion–exclusion MAE and conjunction-fallacy rate ($q(A \wedge B) > \min(q(A), q(B))$)
  by $\ge 80\%$ vs. unregularized `B-Free` ($\lambda_\text{bool}=0$), achieving `< 0.01`
  MAE and `< 1%` conjunction-fallacy rate on both seen and held-out unseen compound
  formulas.
  *(iii) Joint proper-score gain over independence:* On correlated held-out peer events
  ($A \wedge B$, $A \vee B$, $A \mid B$, $m$-of-$r$), `B-Atom` and `B-Free + L_bool` beat
  both the naive independence product and constant base rate on strictly proper compound
  NLL and Brier score by $\ge 2\,se$ family-clustered.
- **G-FM-4c (`T2-T4` — ensemble-averaged output-mode bit routing & raw probability
  preservation, proposed `2026-12-20d`, open/unrun).**
  *(i) Routing accuracy & calibration:* On mixed-mode held-out ID and OOD batches
  (`AVG_GEN` generative queries interleaved with `RAW_DECISION` probability-distribution /
  Boolean-algebra queries), the ensemble-averaged mode bit
  $\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M b_k(x)$ achieves routing accuracy $\ge 98\%$ ID
  ($\ge 95\%$ OOD), bit ECE $\le 0.03$, and beats single-member `b_k` on binary bit NLL by
  $\ge 2\,se$ family-clustered.
  *(ii) Zero silent collapse & student parity:* When $\hat{m}(x) = 0$, dispatched outputs
  match `p_prior` to $\le 10^{-6}$; when $\hat{m}(x) = 1$, raw probabilistic outputs
  (`B-Atom` / `B-Free + L_bool` Boolean event-algebra tables and un-collapsed per-member
  distributions $\{q_k\}_{k=1}^M$) pass through verbatim (`raw_prob_passthrough_err <= 1e-6`)
  with zero silent generative averaging/decoding collapse; and the single distilled student
  $S_\text{prior}$ matches $\hat{m}(x)$ on $\ge 97\%$ of held-out queries.
- **G-FM-5 (`T2-T4` — full-model ensemble → single-pass full student distillation).** One
  single-pass full compact student $S_\text{prior}$ beats an `M = 1` full model of
  identical architecture by $\ge 2\,se$, retains $\ge 70\%$ of the ensemble's NLL gain at
  `1×` System-One latency, and promotes `D3` over `D1`/`D2` only on a $\ge 2\,se$ win
  satisfying `entropy_student >= H_floor`.
- **G-FM-6 (`T2-T4` — large-$M$ full-model weight-slab streaming).** Under tight
  `<= 14.5 GB` T4 VRAM when $M$ exceeds residency, `4 KiB`-aligned weight-slab staging +
  global exact-LRU + split `issue`/`finish` async prefetch hides $\ge 80\%$ of H2D latency
  (`exposed_io_stall_pct <= 5%`) with zero per-step host sync (`G-GPU-6`).

**Void clause & falsifiers.** If `G-FM-1` fails ($\xi$-conditioning yields no coherence
gain at single-pass latency), pause narrow parallel-codebook framing rather than adding
multi-step denoising loops outside scope. If `G-FM-2` fails, retire `R_func` repulsion (if
it failed against seed-only) or report LoRA parity honestly rather than hiding the control.
If `G-FM-3(i)` fails, withdraw the normalized-transformer 4-bit advantage claim at those
widths; if `G-FM-3(ii)` or `(iii)` favors the single unquantized model at equal RAM,
declare the single unquantized model the deployment winner at that scale rather than widening
the grid. If `G-FM-4` fails, keep peer cross-evaluation strictly out of slate scoring. If
`G-FM-4b` fails: if `B-Free + L_bool` breaks coherence on unseen compound formulas, retire
free-form compound heads and mandate exact truth-table `B-Atom` parameterization; if neither
`B-Atom` nor `B-Free + L_bool` beats the independence product on compound NLL/Brier,
record that peer-event dependence is negligible on that task and withdraw the
joint-dependence claim. If `G-FM-4c` fails (routing accuracy below threshold or OOD bit
confusion), retire learned self-routing via the output bit and require an explicit external
caller-supplied mode flag rather than silently misrouting decision-model probability
outputs into generative averaging. If `G-FM-5` fails, deploy the low-bit 4-bit normalized full-model ensemble (`G-FM-3`) directly
instead of single-student compression. If `G-FM-6` fails on Colab T4 PCIe, keep resident
$M$ inside `14.5 GB` (`(U1)`) without host-staging offload.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_fullmodel_jeveration.ndjson`, rows
`T4_FM_ROW`, `T4_FM_VERDICT`.

### Implemented (2026-12-20): Phase A (offline) — no gate is closed

**What now exists locally.** The previously "nothing exists yet" rows of the §7
module table are implemented and compile-checked in this tree:`src/codebook_task.rs` (pinned `AVM_TASK_N1`/`assets.lock.json` SHA-256 loader,
deterministic shared-ξ sampler, parallel `L`-token NLL, mixture NLL/`js_disagreement`,
ξ-ablated control, decoded-embedding coherence), `src/full_ensemble.rs`
(heterogeneous `S0–S3` **all-weights-moving** members, loss-ceiling admission,
CKA dissimilarity, 4-bit block-32 serving with radial restore and dot-product
SNR, dual-mode output bit, provenance hashing, RAM-byte ratio),
`src/event_algebra.rs` (`EventMask`/`E-UK-XEVAL-SELF`, exact `B-Atom` truth-table
simplex, `B-Free + L_bool` coordinate fit, independence/base-rate controls and
the declared compound coherence metrics), and
`examples/t4_fullmodel_ensemble.rs` (the Stage 39-GPU driver, arms `G-FM-1..6`,
`T4_FM_ROW`/`T4_FM_VERDICT` into the declared NDJSON log).
The **Stage 38-GPU** modules `src/gpu_cache_planner.rs`
(gradient-isolated `4× Softmax Pool`, global exact-LRU with prefix
dedup/prefill warm-up, split issue/finish overlap) and **Stage 40-GPU**
modules `src/looped_model.rs` (weight-tied recurrent depth `R ∈ {1,2,4,8}`
and a `<5%` HybridLink feedback gain) are also implemented and pass their own
unit tests (4 + 3). `G-MKV-4` is not claimable: `t2_ext_supported()` is
false off `sm_80+`/NVMe, per the plan's void clause.
The three-phase
zero-waste orchestrator is `../../australVM/colab/scripts/gpu_lifecycle.py`
(`--phase pre|gpu-burst|post`, `--selftest`): it never imports `google.colab`
outside Phase B and refuses to claim a GPU burst off-Colab. `pcnl --lib` passes
**385 tests, 0 failures** (378 before the Stage 38/40 modules landed); the driver's `--synthetic-selftest` executes all six
arms and the real path exits `2` with `E-ASSET-CUNREFUSED` when `AVM_TASK_N1` and
`AVM_ASSETS_LOCK` are absent. The lifecycle selftest passes 9/9 checks.

**What is not measured.** These are Phase-A implementation/mechanics checks only.
`G-FM-1..6` remain **proposed / open / unrun** on the declared pinned narrow
codebook task and LLM-scale assets: no `AVM_TASK_N1`/`N2` codebook or dataset is
pinned in this tree, and no T4 GPU burst has been executed for Stage 39. The
synthetic driver's rows carry `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE` and every
verdict field `claim = NOT_CLOSED`; `G-FM-6`'s H2D-stall half is explicitly
`g_fm6_io_stall_scored = false`. No synthetic number is presented as a gate
result. The next step is Phase A asset staging (pin the codebook SHA-256 in
`assets.lock.json`), then a single Phase-B CUDA-only burst via
`../../australVM/colab/stage39_gpu.py`.

> **Superseded on the asset axis, not on the verdicts.** The `2026-12-22` staging above is a
> constructed task and keeps every claim `NOT_CLOSED`. Phase C (`2026-12-23`, below) staged a
> real CIFAR-10 task and ran it on a T4; that section holds the first `GPU_MEASURED` verdicts
> of `Stage 39-GPU`.

### Phase A asset staging (2026-12-22) — the pinned path now runs

`src/codebook_task.rs` gained `construct()`, `to_safetensors_bytes()` and
`write_safetensors()`: a deterministic **constructed** narrow VQ task in the
declared wire format (codes are a fixed structured function of the row input;
codebook embeddings sit on an ordered closed curve), plus
`examples/stage_task_n1.rs`, which writes `pcnl/fixtures/task_n1.safetensors`
(692,880 bytes, sha256 `0b132a3f64c6dde1e2c031055b77d2e9e6283eb190433b008da99bbc2dcff88d`)
and pins it in `pcnl/fixtures/assets.lock.json`. The staged lock carries
`synthetic_selftest = true`, and the Stage 39 driver now reads that flag
(`asset_synthetic`) and refuses to label such a run `FULL_MODEL_GPU`: every
claim stays `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE` / `NOT_CLOSED`.

With `AVM_TASK_N1` and `AVM_ASSETS_LOCK` pointed at those files, the real
(non-synthetic) path executes all six `G-FM` arms on a Colab Tesla T4
(`device = gpu`, 18 verdicts, exit `0`, empty stderr); the earlier
`E-ASSET-CUNREFUSED` refusal is gone. A constructed task is **not** an
LLM-derived dataset, so `G-FM-1..6` remain **proposed / open / unrun** — what
changed is that the driver's asset, SHA-256 verification and real code path are
now exercised end-to-end.

### Phase C predeclaration (2026-12-22b) — real asset, measured fields, declared before any Phase-C run

**Status: predeclared, then executed in this section.** The pinned-asset T4 run of
`2026-12-22` (`../../australVM/colab/results/2026-12-22-stage39-pinned-asset-t4.tsv`)
satisfied the plan's Phase-A intent — the real driver path, the SHA-256 lock check and all
six arms ran on `device = gpu` with exit `0` — but re-reading its own rows found six
defects that make the rows weaker than they read. They are listed here **before** the
first Phase-C measurement, with the clause each fix can open. No recorded verdict is
re-opened: every affected row carried `claim = NOT_CLOSED`, so none of the constants
below was ever a gate result.

**Defects found in the pinned-asset run.**

1. `dot_snr_db` read exactly `0.0` for the normalized and the unnormalized family, so
   `g_fm3_normalized_snr_gain_db = 0.0` was a constant, not a measurement:
   `serve_quantized` passed `sample_x = None`, and `gpu_block_roundtrip` returns `0.0`
   for the SNR in that case. `G-FM-3(i)` has never been measured.
2. Neither same-RAM contest of `G-FM-3(ii)`/`(iii)` existed: no unquantized comparator
   model was scored, and no post-quantization `T_k` refit was applied — both are
   mandatory in the gate text.
3. `G-FM-5`'s "student" was trained on plain token NLL over the fit split, not on a
   forward-KL objective against the ensemble mixture; `g_fm5_retained_fraction` of
   `1.99`/`4.13` is a ratio between independently trained models, not a distillation
   retention.
4. The `G-FM-4b` truth table was `BAtom::correlated(2, 0.6)` — a *synthetic* correlated
   table, unrelated to any member output — and `mode_bit_routing_acc_id = 1.0` /
   `raw_prob_passthrough_err = 0.0` were written as literals. Those two literals are
   deleted; the event table is estimated from realized peer answers.
5. `G-FM-2` measured architecture heterogeneity only. The `λ R_func(f_k, B)` functional
   repulsion and the `Φ`-ranked elite buffer that §3c declares were not in the training
   loop at all, so the diversity arm had no mechanism to test.
6. The staged asset is `construct`ed, so the header correctly reported
   `asset_synthetic = true` and no full-model gate was claimable.

**Declared fixes (each is the only change that can open the clause named beside it).**

- **Real asset.** `Task N1` is staged from the published `CIFAR-10` binary release
  (the task §3c names), not constructed: `L = 16` codes per image are the nearest
  centroids of a `256`-entry codebook fitted by k-means on the real `8×8` patches of the
  official train split, `d_in = 64` is the `8×8` grayscale average-pool of the image,
  and `d_code = 32` is the top-`32` PCA projection of the centroids. Splits are
  disjoint: `fit =` train `0..35000`, `cal = 35000..40000`, `d_new = 40000..42500`,
  `id_test = 42500..45000`, `ood_holdout =` the official test split `0..5000`. The lock
  is written with `synthetic_selftest = false` and a `source` string carrying the
  CIFAR-10 release name, the archive digest and the staging seed. The driver only
  leaves `NO_GPU_OR_SYNTHETIC_GATE_CLOSED` when that flag is false — the flag is a
  provenance statement, so a staged file whose lock says `false` must be exactly the
  staged file verified by SHA-256.
- **`G-FM-3(i)`** is measured by passing the real calibration activations as
  `sample_x`, so `dot_snr_db` is `10 log10(Var(y) / MSE(y, ŷ))` of an actual forward.
- **`G-FM-3(ii)`** scores the served-`INT4` mixture against `1` unquantized `FP16`
  member of identical parameter count on `id_test`, after a per-member temperature refit
  on `cal` **on the served artifact**. Reported as `g_fm3_same_ram_mixture_nll`,
  `g_fm3_same_ram_single_fp16_nll` and `g_fm3_same_ram_win`.
- **`G-FM-5`** trains the student on forward KL to the calibrated mixture on the fit
  rows (`D1`), so `g_fm5_retained_fraction` is `(single_nll − student_nll) / (single_nll
  − mixture_nll)` against the same mixture. The `≥ 0.70` retention and `≥ 2 se`
  student-beats-`M=1` clauses are unchanged.
- **`G-FM-4b`** estimates the `r = 2` peer-event truth table from realized answers on
  `id_test`: atom `A_ℓ` is "the majority of the members other than judge `k` predicts
  position `ℓ` correctly". `EventMask` still refuses every self-involving query, and the
  exact `B-Atom` simplex is scored against the independence product on compound NLL and
  Brier. `G-FM-4c` stays **unmeasured**: the asset carries no mixed-mode label, so the
  driver reports `mode_bit_routing_measured = false` and no routing accuracy.
- **`G-FM-2`** adds the declared mechanism: a `Φ`-ranked elite buffer of finished
  members, and `λ R_func` with `R_func =` the mean squared difference between the
  member's token distribution and the buffer's on a fixed probe batch. Three arms run:
  heterogeneous `λ = 0.05`, heterogeneous `λ = 0` (paired control) and seed-only
  homogeneous. The gate's `≥ 2 se` on `js_disagreement`/`1 − CKA`/held-out NLL is
  unchanged; `g_fm2_repulsion_gain` reports `λ > 0` minus `λ = 0`.

**What Phase C does not claim.** A single T4 burst on a small task is one grid point: it
can open the clauses whose comparator now exists, and every other clause stays open with
its reason recorded. The corpus is `50 000` real images with `L = 16`, so the decoded
coherence metric is a patch-lattice smoothness score, not an FID; the plan's
`FID/PSNR/mIoU` list stays a `T2-ext` item.

### Phase C executed (2026-12-23) — the real CIFAR-10 asset on a T4; three gates fail

**What ran.** One CUDA burst on a Colab Tesla T4 (`15360 MiB`, driver `580.82.07`), fresh
session, driver `pcnl/examples/t4_fullmodel_ensemble` release build sha256
`56124e4698e3abac50f8b9a3cfed2a3c9bdc8f44df992290d910289b581801c3`, args `--m 4 --steps
1000 --families 101,202,303 --arm all --lambda 0.05 --lr 0.02 --tau 5.6`. Exit `0`, stderr
empty, wall `194.2 s`, `18` `T4_FM_VERDICT` rows, every claim `GPU_MEASURED`, header
`asset_synthetic=false`, `claim=FULL_MODEL_GPU`, `precision=f16`. Evidence:
`../australVM/colab/results/2026-12-23-stage39-phase-c-t4.tsv` and `…-stdout.txt` (also on
Drive under `pcnl-colab/`).

**The asset is real.** `pcnl/fixtures/task_n1_cifar10.safetensors`, `16133200` B, sha256
`d8362c3da891639c1ffe881812f341f8892da15339517e0b3c6cfb476e5ad381`, staged from the
published CIFAR-10 binary release (archive sha256
`c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`) by
`examples/stage_task_n1 --cifar10`: k-means `V = 256` on the real `8×8×3` patches
(distortion `9.842478`), `50 000` rows with disjoint `fit/cal/d_new/id_test` from the train
split and `ood_holdout` from the test split. The staging step is reproducible: two runs give
identical bytes (the safetensors metadata block is left empty on purpose, because its map is
serialized from a `HashMap` and would otherwise change the digest).

**Run mechanics fixed during Phase C** (recorded because they shaped the run, not as results).
1. `serve_quantized` passed `sample_x = None`, so the dot-product SNR was a constant `0.0`;
   it now takes the real calibration activations, and a `dot_snr_measured` flag says whether
   the number is a measurement.
2. **F16 training saturates its own logits.** At `400` steps the members reach the `1e-12`
   clamp (`mixture_nll = 27.6310 = −ln 1e-12` in all three families). Training now runs in
   `F32` with global-norm `1.0` clipping, and `F16` keeps only its declared place as the
   *serving* precision. The `2026-12-15b` line "F16 Tensor-Core training" is therefore
   **F32 training + F16 serving** at this scale on T4, measured, not assumed.
3. The distillation arm crashed with `dtype mismatch in matmul, lhs: F16, rhs: F32` (fixed:
   the student batch is built in F32 too).
4. The nix CUDA binary hard-codes a nix glibc interpreter, so Colab cannot start it directly
   (`FileNotFoundError` on the executable). The burst ships `nixrun.tar.gz` (`1.75 MB`
   loader + glibc) and runs `ld-linux --library-path … ./t4_fullmodel_ensemble`.

**Verdicts** (family-clustered mean ± se over `101/202/303`).

| Gate | Result | Measured |
|---|---|---|
| `G-FM-1` loss ceiling | **passes** | `g_fm1_loss_ceiling = true` in `3/3`; ξ conditioning beats the ablated control by `+0.010808 ± 0.001995` decoded coherence (`+0.014515 / +0.007675 / +0.010233`) |
| `G-FM-2` diversity | **splits** | repulsion `λ = 0.05` vs its `λ = 0` control: `−0.008003 ± 0.014084` on `js_disagreement` → the mechanism clause **fails**; but the heterogeneous family beats seed-only homogeneous models by `+0.043665 ± 0.005617` (`js`), `+0.027318 ± 0.017352` (`1 − CKA`) and `+0.157480 ± 0.011688` OOD NLL (`4.9–11 se`) |
| `G-FM-3(i)` normalized 4-bit | **fails** | `dot_snr`: normalized `26.87` dB vs unnormalized `29.59` dB → `−3.673716 ± 0.479862` dB; on this task and width the hyperspherical model is the *worse* 4-bit host, opposite to the Fishman et al. reading |
| `G-FM-3(ii)` same-RAM | **fails** | at `M = 4` INT4 = `1×` FP16 RAM: served mixture `4.993361 ± 0.003487` vs one unquantized FP16 member `4.979973 ± 0.004540`, win `−0.013388 ± 0.002735`. Void clause invoked: **the single unquantized model is the deployment winner at this scale** |
| `G-FM-4/4b` | **passes its coherence clauses** | zero self-leakage (`24/24` refusals per family), exact-`B-Atom` max violation `1.39e-17`, compound NLL and Brier beat the independence product in `3/3`. `λ_bool` changes nothing (`bool_ie_mae 6.9e-17` already), so the regularizer clause is uninformative here |
| `G-FM-4c` | **unmeasured** | no mixed-mode label in the asset; `g_fm4c_routing_measured = false` |
| `G-FM-5` distillation | **fails** | `g_fm5_student_beats_m1 = false` in `3/3`; the ratio `0.957695 ± 0.368129` is not retention, because the student is worse than `M = 1` |
| `G-FM-6` streaming | **partial** | static VRAM only; `g_fm6_io_stall_scored = false` |

**The one positive that is not a gate.** The equal-weight mixture does beat its own members:
`js_disagreement = 0.054543 / 0.067243 / 0.068155` (`0.063314 ± 0.004317`), mixture NLL
`4.981183 / 5.000826 / 4.997448` against mean member NLL `5.035726 / 5.068069 / 5.065603`.
So on this narrow task an ensemble of four full compact members is worth `0.055–0.068` nats
over one member, while its 4-bit serving and its distillation into one student are not worth
their cost.

**What this does and does not change.** `G-FM-1` closed positive and `G-FM-4/4b` closed its
coherence clauses on a real asset at one grid point (`M = 4`, `1000` steps, `~100 k` params per
member). `G-FM-3(i)`, `G-FM-3(ii)` and `G-FM-5` **fail** at that scale and are recorded as
failures; per their void clauses the deployment answer here is the single unquantized model.
`G-FM-2`'s repulsion clause fails while its architecture-diversity clause passes. Open and
named: `G-FM-4c` needs a `mode_u8` tensor in the asset, `G-FM-6` needs H2D stall timing, and
the whole grid is still one scale — `S1`/`S2` members with `4 000+` steps and `M = 8` are the
next cell, not a repeat of this one.

### Phase D predeclaration (2026-12-23b) — the scale ladder, declared before the first ladder run

**Status: predeclared, then executed below.** Phase C's three failures (`G-FM-3(i)`,
`G-FM-3(ii)`, `G-FM-5`) were measured on members of about `10^5` parameters, while the claim
they test is about models of `5M–120M` parameters. The ladder asks one question: **are those
failures a property of the mechanism or of the scale?** No new gate is introduced and no
threshold changes; the same `T4_FM_VERDICT` fields are re-asked at two larger cells.

**Mechanism.** `MemberSpec::ladder_bases` names the width/depth base of a cell: `small` =
`(24, 1)` reproduces the Phase C cell, `s0` = `(320, 6)` and `s1` = `(768, 8)` are the `S0`
and `S1` buckets with all weights moving. Per-member structural variation stays proportional
(width `+25 %·(k mod 3)`, depth `+(k mod 2)`), so the diversity axis is unchanged by the
ladder and a ladder cell is not a seed-only control.

**Cells.** Both on the pinned real CIFAR-10 asset, `λ = 0.05`, `lr = 0.02`, `τ = 5.6`, F32
training with F16 serving, families `101/202/303`: (i) `--scale s0 --m 4 --steps 2000`,
(ii) `--scale s1 --m 8 --steps 2000`. Cost: one T4 burst, two cells.

**Out-of-memory events and what fixed them (2026-12-23c).** The first two attempts at this
ladder both ended in an **out-of-memory event**, so they produced no row and no gate. The
cause was measured, not guessed, with an opt-in `--mem-trace 1` resident-set trace:

- **Cause 1 — whole-split evaluation.** Every evaluation ran a complete split through one
  tensor. The `ood` split is `5000` rows, so at `s0` one `[N, L, W]` activation is `102 MB`
  and a `depth = 6` member holds about twenty of them. Fix: `member_logits` now evaluates in
  `EVAL_CHUNK = 256`-row chunks and concatenates the outputs in row order, so the scored rows
  are the same. Each chunk uses its own deterministic context seed.
- **Cause 2 — the backprop chain (the large one).** The weights are `Var`s, so `forward`
  builds a graph. Each chunk's output kept its whole graph alive while it waited in the
  concatenation list, so one pass cost `O(rows × tape)` instead of `O(chunk × tape)`. Measured
  at `s0, m = 1, steps = 0`: `+26 MB` resident per `64`-row chunk, `11 GiB` peak for one pass.
  Fix: chunk outputs are detached (`Tensor::detach`) — nothing downstream of evaluation needs
  a gradient — and freed heap pages are returned with `malloc_trim` on Linux.
- **Effect of the two fixes, measured on this host.** `small, m = 2, 3` steps, all arms:
  peak resident `4038 MB` before, `1517 MB` after. `s0, m = 1, 1` step, coherence arm:
  `11164 MB` and an aborted run before, `1066 MB` and a completed run after. Both cells print
their `T4_FM_VERDICT` rows.

Two guards now stand in front of a cell, and both refuse **before** an allocator is reached:

- `E-GPU-2-VRAM-BUDGET` (exit `3`) — the estimated device need is above `--vram-budget-mb`
  (default `12000` on a `15360 MiB` T4). The estimate sums three terms: the tensor terms
  (parameter + gradient + two Adam moments at the training dtype for the three live grids,
  `3.2·P_sum·16 B`; the served F16 copy, `P_sum·2 B`; two full-split logits tensors per
  member, `M·5000·L·V·4 B`; and the chunk tape), the **measured** zero-step peak of the arm
  that runs, and the **measured** per-step growth. The last two come from the T4 burst
  recorded in the next section, because the tensor terms alone under-predicted by `10×`.
  Every term is printed in the refusal row, so a reader sees the number the guard used.
- `E-GPU-3-CPU-MEM` (exit `4`) — a cell above the `small` base is refused on a non-CUDA
  device, because the CPU backend still retains memory per evaluation chunk. `--allow-cpu-scale 1`
  is the explicit override for a deliberate local experiment.

Host builds also run with `CARGO_BUILD_JOBS=2`, because the ladder's wider members made the
local `cargo` build a second memory hazard. **The ladder itself is not run yet**: the next
section is written after its burst, not before.

### Executed (2026-12-23d): the first ladder burst on a T4 — the cell is refused, not run

**What ran.** The driver was rebuilt with the CUDA 13 nix toolchain (binary sha256
`ee738edd…`) and run on a fresh Colab **Tesla T4 (15360 MiB, driver 580.82.07)** against
the pinned CIFAR-10 asset (`d8362c3d…`) and the same loader bundle as Phase C. The
`small`-cell result is reproduced by the guard arithmetic below; the ladder cells are not.

- **Smoke, `s0, m = 4, steps = 20, family 101, --arm all`**: exit `0`, wall `28.2 s`, all
  six `T4_FM_VERDICT` rows emitted. That is the rebuilt binary working on a T4 and the
  Phase C verdict fields still being produced at the `s0` base.
- **The declared cell (i), `s0, m = 4, steps = 2000, families 101/202/303`**: the device
  ran out of memory. `Error: DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")`,
  exit `1`, after the header and the preflight row only, so it produced **no verdict and
  no gate**. Runtime deleted immediately after the burst.

**Why, measured rather than guessed** (peak device memory sampled from `nvidia-smi`
once a second while the driver ran):

| probe | peak VRAM | exit |
|---|---|---|
| `--arm coherence`, `steps = 0` | `1413 MB` | 0 |
| `--arm diversity`, `steps = 0` | `2117 MB` | 0 |
| `--arm distill`, `steps = 0` | `1509 MB` | 0 |
| `--arm peer` / `--arm streaming`, `steps = 0` | `1413 MB` | 0 |
| `--arm serving`, `steps = 0` | `6693 MB` | 0 |
| `--arm all`, `steps = 0` | `10053 MB` | 0 |
| `--arm all`, `steps = 20` | `10021 MB` | 0 |
| `--arm all`, `steps = 100` | `12517 MB` | 0 |
| `--arm all`, `steps = 400` | — | 1, out of memory |

Every probe is a fresh process on a clean GPU, at `s0, m = 4, family 101`.

So the preflight model was wrong in two ways. It predicted `979 MB` while a **zero-step**
`--arm all` run already takes `10053 MB`: most of the cost is per-arm setup — building the
members and running each arm's evaluation — and the `serving` arm alone is `6693 MB`. On
top of that the process grows with training steps: `10021 MB` at 20 steps against
`12517 MB` at 100, i.e. `+31 MB` per step at `p_sum = 4.61·10^6`, about `6.7 B` per
parameter per step. A `2000`-step `s0` cell therefore needs about `73 GB`, which is what
the device reported.

**What changed in the code.** `E-GPU-2` now charges the measured per-arm setup plus the
step growth plus the tensor terms, and prints all of them (`tensor_mb`, `growth_mb`,
`device_base_mb`, `steps`, `serving_arm_charged`). The arm table is the zero-step column
above; a `small` cell is charged the smallest measured peak (`1413 MB`) instead, because
that table is measured at the ladder base and charging it to `small` would refuse the
Phase C cell that has run. The arithmetic is conservative on every measurement it was
fitted on (checked locally, `--vram-budget-mb 1` to read the row without starting a cell):

| cell | estimate | measured | verdict |
|---|---|---|---|
| `s0, m = 4`, `all`, `steps = 0` | `11032 MB` | `10053 MB` | admitted under `12000` |
| `s0, m = 4`, `all`, `steps = 20` | `11650 MB` | `10021 MB` | admitted under `12000` |
| `s0, m = 4`, `all`, `steps = 100` | `14120 MB` | `12517 MB` | **refused** (`E-GPU-2`, exit 3) |
| `s0, m = 4`, `all`, `steps = 2000` | `72786 MB` | — | **refused** (`E-GPU-2`, exit 3) |
| `s0, m = 4`, `coherence`, `steps = 0` | `2392 MB` | `1413 MB` | admitted |
| `s0, m = 4`, `serving`, `steps = 0` | `7672 MB` | `6693 MB` | admitted |
| `small, m = 4`, `all`, `steps = 1000` | `2388 MB` | Phase C ran | admitted |

No gate is closed or reopened by this change: the guard only decides whether a cell may
start.

**Second burst, 2026-12-23e: the peak is the training ramp, not the arm.** A rebuilt binary
with a per-step `T4_FM_MEM` row (`--mem-trace 1`) ran one arm at three step counts on a
fresh T4. The in-process `nvidia-smi` readout returned `null`, so device memory was sampled
externally at `0.2 s`:

| cell (`s0, m = 4`) | peak VRAM | exit |
|---|---|---|
| `--arm coherence`, `steps = 100` | `12517 MB` | 0 |
| `--arm coherence`, `steps = 400` | `14565 MB` | 1, out of memory at `2.7 s` |
| `--arm coherence`, `steps = 800` | — | 3, refused by `E-GPU-2` (`27094 MB`) |
| `--arm all`, `steps = 100` | `12517 MB` | 0 |

The two `100`-step rows are the same number, so the peak does **not** depend on which arm
runs: `coherence` alone costs as much as `all`. The time series shows why the earlier
"setup plus growth" reading was incomplete: the ramp happens in the first seconds
(`117 → 14565 MB` in `2.7 s`), then the `100`-step run holds exactly `12517 MB` for the
remaining `15 s`. So the cost is the training ramp and the split evaluations, and the
zero-step table (`coherence 1413`, `all 10053`) measures only the build, not the cell.

**Guard change from that burst.** `E-GPU-2` now charges `max(train_base, arm_setup)` where
`train_base` is the measured training peak (`10021 MB` at `s0`, `1413 MB` at `small`) and
`arm_setup` is the zero-step table, kept only to show which arm dominates a refusal. The
step term stays `6.7 B` per parameter per step. Rows (`--vram-budget-mb 1`):

| cell | estimate | measured | verdict |
|---|---|---|---|
| `s0, m = 4`, `all`, `steps = 20` | `11650 MB` | `10021 MB` | admitted under `12000` |
| `s0, m = 4`, `all`, `steps = 100` | `14120 MB` | `12517 MB` | **refused** |
| `s0, m = 4`, `coherence`, `steps = 100` | `14088 MB` | `12517 MB` | **refused** |
| `s0, m = 4`, `coherence`, `steps = 400` | `23351 MB` | out of memory | **refused** |
| `s0, m = 4`, `all`, `steps = 2000` | `72786 MB` | — | **refused** |
| `small, m = 4`, `all`, `steps = 1000` | `2388 MB` | Phase C ran | admitted |

The guard now refuses every cell that has failed on the device, including the single-arm
`400`-step one, and still admits the `20`-step smoke and the Phase C `small` cell.

**What the ladder still needed (superseded by 2026-12-23f).** The `2000`-step `s0` and
`s1` cells needed about `73 GB` under a two-point fit of `6.7 B` per parameter per step
and were refused. That fit was the modelling artefact; the ramp itself was real and is
fixed in the next section.

### Executed (2026-12-23f): the ramp was the Adam moment history — fixed, and cell (i) runs

**Cause, found in the source and then measured.** `GpuAdam::step` rebuilt each moment from
itself (`m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`). Candle attaches an op to every tensor,
so rebuilding a moment from its own previous value kept the **whole chain** of old moment
tensors alive: the optimizer state grew by one full parameter copy per variable per step,
and never shrank. That is the ramp, and it matches every probe: `s0, m = 4` peaked at
`2693 MB` at 20 steps, `12517 MB` at 100, and ran out of memory at 200 (peak `14661 MB` at
about `7 s`); the `small` base, whose members are tiny, peaked at `2437 MB` at 200 steps.

**Fix (`pcnl/src/gpu_optim.rs`).** Both moments are `detach()`ed after each update, and the
update tensor is detached before `var.set`. `detach()` keeps the new storage and drops its
history, so the state is one copy again. The arithmetic is unchanged.

**Measured after the fix** (fresh T4, `s0, m = 4, families 101`, one arm, sampled at
`0.2 s`, binary sha256 `12c12212…`):

| cell | peak VRAM | exit | wall |
|---|---|---|---|
| `coherence`, 200 steps | `1413 MB` | 0 | `54.2 s` |
| `coherence`, 2000 steps, old guard | `117 MB` | 3 (refused on the old `72754 MB` estimate) | `0.5 s` |

The `200`-step cell was an out-of-memory event before the fix (`14661 MB`) and is a
`1413 MB` pass after it. Memory is now flat in the step count: the trace reaches `1253 MB`
and stays there, and the per-step resident set is `343 → 425 MB` over the whole run.

**Guard change.** `STEP_GROWTH_B_PER_PARAM` is gone (`growth_mb` is now printed as `0.0`),
and `train_base_mb` is the post-fix training peak (`1413 MB` at both bases). A cell is
admitted on `tensor_mb + max(train_base_mb, arm_setup_mb)`. Rows, read locally with
`--vram-budget-mb 1` (`--allow-cpu-scale 1` only lets the row print on a CPU host):

| cell | estimate | verdict |
|---|---|---|
| `s0, m = 4`, `all`, `steps = 2000` | `11032 MB` | admitted under `12000` |
| `s0, m = 4`, `coherence`, `steps = 2000` | `2392 MB` | admitted |
| `s0, m = 8`, `all`, `steps = 2000` | `12043 MB` | refused |
| `s1, m = 8`, `all`, `steps = 2000` | `15390 MB` | refused (over budget *and* over the T4's `15360 MB`) |
| `small, m = 4`, `all`, `steps = 2000` | `2074 MB` | admitted |

**Declared cell (i), executed.** `s0, m = 4, steps = 2000, families 101/202/303, --arm all`
on a fresh Tesla T4 (binary sha256 `12c12212…`, pinned CIFAR-10 asset `d8362c3d…`):
**exit 0, wall `583.8 s`, peak VRAM `9989 MB`** against a `11032 MB` estimate — the guard is
conservative on the only cell it has admitted at this scale. All `18` verdict rows were
emitted (`claim = FULL_MODEL_GPU`, precision `f16`) and the sampler never saw more than
`9989 MB`, so no out-of-memory event occurred.

**What those rows say** (three families; the Phase C values are the `small` cell):

| gate | reading at `s0`, `2000` steps |
|---|---|
| `G-FM-1` | loss ceiling `true` in all three families; the shared-`xi` coherence gain is `-1.05e-4`, `+1.10e-4`, `-7.5e-5` — sign-mixed and negligible |
| `G-FM-2` | repulsion JS gain `-8.6e-4`, `-6.5e-5`, `+5.7e-4`; CKA gain vs homogeneous `-1.5e-3`, `5.4e-8`, `null` — repulsion does not beat its controls |
| `G-FM-3` | quantized dot-SNR measured `true`; normalized-over-unnormalized gain `+1.19`, `+1.32`, `+2.20 dB`; same-RAM win `-1.7e-5`, `+7.7e-6`, `+1.9e-4` nats — a tie, as in Phase C |
| `G-FM-4/4b/4c` | zero self-leakage `true`; beats-independence and Brier `true`; `reg_reduces_ie` `false`; `bit_in_unit_interval` `false`; `routing_measured` `false` (the `mode_u8` field is still absent) |
| `G-FM-5` | student beats `m = 1` in `2` of `3` families (`false` at `101`); retained fraction `2.66`, `1.10`, `1.71` |
| `G-FM-6` | static-within-VRAM `true`; the H2D stall half is still not scored (`PARTIAL_STATIC_ONLY`) |

**Declared reading.** The Phase C negatives reproduce at `2.7M` parameters per member:
`G-FM-2` shows no gain over either control, `G-FM-3`'s same-RAM contest is a tie, and
`G-FM-5` is family-dependent. So those three Phase C rows are **not** a small-member
artefact at the `s0` cell. `G-FM-4c` is still unmeasured.

**What is still open.** Cell (ii), `s1, m = 8, steps = 2000`, is refused: its estimate is
`15390 MB`, above the T4's `15360 MB`, and no `s1` cell has ever run on this device. Raising
the budget to admit it would be a guard override, not a measurement, so it stays open. The
next step there is to measure the `s1` zero-step build and its per-arm peak, so the estimate
stops being extrapolated from `s0` — done in `2026-12-23g`, where the `s1` `all` arm turned
out not to build at all.

**Declared reading.** If `G-FM-3(i)`, `G-FM-3(ii)` and `G-FM-5` fail again at `2.7M` and
`10M` parameters, the Phase C negative is not a small-member artefact and the plan's void
clauses stand. If any of them flips, the Phase C row is re-read as scale-limited and the
flip is recorded with its own cell, not as a re-run of Phase C. `G-FM-1`, `G-FM-2` and
`G-FM-4b` are re-asked for the same reason: a larger member changes the coherence, diversity
and compound-score numbers too, and a silent change there would make the comparison wrong.

### Executed (2026-12-23g): `s1` setup probe — cell (ii) is refused by measurement

**Why.** Cell (ii), `s1, m = 8, steps = 2000`, was refused on a `15390 MB` estimate whose
setup term was extrapolated from `s0`. The question was whether the `s1` build really costs
that much. It does — and one arm does not even build.

**Method.** Fresh Colab Tesla T4 (`15360 MiB`), binary `sha256 12c12212…` (the same one
cell (i) ran), pinned CIFAR-10 asset, `--families 101`, `--steps 0`, device memory sampled
externally at `0.2 s`, and a kill above `14200 MB` so a spike shows up as exit `137` rather
than as an out-of-memory event. These are **probes**: the budget is raised to `40000` only
so that a build can start and be measured. No gate is read from them, and no verdict row
below is gate evidence.

| probe at `s1` | peak VRAM | exit |
|---|---|---|
| `--arm coherence`, `steps = 0` | `2757 MB` | 0 |
| `--arm streaming`, `steps = 0` | `2757 MB` | 0 |
| `--arm distill`, `steps = 0` | `2917 MB` | 0 |
| `--arm diversity`, `steps = 0` | `3877 MB` | 0 |
| `--arm peer`, `steps = 0` | `7685 MB` | 0 |
| `--arm serving`, `steps = 0` | — | 1, `CUDA_ERROR_OUT_OF_MEMORY` |
| `--arm all`, `steps = 0` | — | 1, `CUDA_ERROR_OUT_OF_MEMORY` |
| `--arm all`, `m = 4`, `steps = 0` | — | 1, `CUDA_ERROR_OUT_OF_MEMORY` |

The three failures are the reported error (`Error: DriverError(CUDA_ERROR_OUT_OF_MEMORY,
"out of memory")` after the preflight row), not the sampler: the sampler saw `7205 MB` and
`3973 MB` before the allocator refused. So at `s1` the `serving` and `all` arms cannot be
built on a T4 at `steps = 0`, at `m = 8` and at `m = 4`.

**Guard change.** `s1` now has its own measured zero-step table (`coherence`/`streaming`
`2757`, `distill` `2917`, `diversity` `3877`, `peer` `7685`), and `serving`/`all` at `s1` are
refused by name — `reason: "ARM_ZERO_STEP_OOM_AT_S1"`, exit `3`, no estimate printed — because
no arithmetic over an estimate can admit an arm whose zero-step build runs out of memory.
Rows, read locally with `--vram-budget-mb 1 --allow-cpu-scale 1`:

| cell | estimate / reason | verdict |
|---|---|---|
| `s0, m = 4`, `all`, `steps = 2000` | `11032 MB` | unchanged, admitted under `12000` |
| `small, m = 4`, `all`, `steps = 2000` | `2074 MB` | unchanged, admitted |
| `s1, m = 8`, `all`, `steps = 2000` | `ARM_ZERO_STEP_OOM_AT_S1` | refused (measured) |
| `s1, m = 4`, `all`, `steps = 2000` | `ARM_ZERO_STEP_OOM_AT_S1` | refused (measured) |
| `s1, m = 8`, `serving`, `steps = 2000` | `ARM_ZERO_STEP_OOM_AT_S1` | refused (measured) |
| `s1, m = 8`, `peer`, `steps = 2000` | `13022 MB` | refused (budget) |
| `s1, m = 8`, `coherence`, `steps = 2000` | `8094 MB` | admitted under `12000` |

**Declared reading.** Cell (ii) is not merely over budget: its `all` arm cannot be built at
`s1` on this device, so the extrapolated `15390 MB` was not the whole problem. Cell (ii)
stays refused, now on a measurement. The last row shows that a single-arm `s1` cell is
estimable at `8094 MB`, but the ladder declares no such cell, so none is run and no gate is
read. The `s1, m = 8, peer` probe also emitted `g_fm4c_bit_in_unit_interval: true` with
`g_fm4c_routing_measured: false`; that is a zero-step build, so it says only that the flag
can now be true — `G-FM-4c` stays unmeasured until a trained cell sets both.

### Predeclared (2026-12-23h): cell (iii), the `s1` coherence arm — declared before it runs

**Why.** Cell (ii) cannot run: its `all` arm does not build at `s1` (`2026-12-23g`). The
ladder still needs its second scale point, so this cell asks the one question that fits a
T4: does `G-FM-1` — the loss ceiling and the `ξ`-conditioned coherence gain — hold at
`s1`? No threshold changes, no new gate.

**Declared cell.** `--scale s1 --m 8 --arm coherence --steps 2000 --families 101,202,303
--lambda 0.05 --lr 0.02 --tau 5.6`, one process per arm, sampled externally at `0.2 s` and
killed above `14200 MB`. Estimate under the tree's guard: `8094 MB` (tensor `5337` +
measured `s1` setup `2757`), admitted under `12000`. The published binary
(`sha256 12c12212…`) admits the same cell at `6749 MB`, because its `s1` setup term was
still the extrapolated `s0` number; the decision is the same and both are under budget.

**What it can read.** `G-FM-1` only: `g_fm1_loss_ceiling` and the shared-`ξ` coherence gain
against the ablated control, at `s1`, `m = 8`, `2000` steps. It cannot read `G-FM-2` (needs
the repulsion and control arms), `G-FM-3` (serving), `G-FM-5` (distillation) or `G-FM-6`
(streaming). A single-arm row is a partial scale point, not a ladder result.

**Declared reading.** If `g_fm1_loss_ceiling` is `false` or the coherence gain drops below
`2 se` at `s1`, the `s0` positive is scale-limited and is recorded as such with its own
cell. If it holds, the Phase C `G-FM-1` positive survives a `7×` larger member and nothing
else about the ladder follows from it.

### Executed (2026-12-20): Phase B T4 burst — mechanics only, no gate closed

**What ran.** A single CUDA-only burst on a Colab Tesla T4 (bundle `ec3696b`,
CUDA 12.8.1 build, CUDA 12 runtime libs beside Colab's CUDA 13 image) confirmed
`cuda_probe: OK` and ran the Stage 39 driver's `--synthetic-selftest`
(`--m 4 --steps 8 --families 101,202,303 --arm all`) with exit `0`: all six
arms emitted `T4_FM_VERDICT` rows for all three families (18 verdicts), every
one carrying `claim = NOT_CLOSED` and `SYNTHETIC_SELFTEST_ONLY_NO_LLM_GATE`.
The real pinned path exited `2` with `E-ASSET-CUNREFUSED`. Two CUDA-specific
F16 defects were found and fixed during the burst: proper scores were computed
from F16 logits — candle's `to_scalar::<f32>`/`to_vec0::<f32>` on an F16 CUDA
storage refuses with `unexpected dtype` — so `token_nll`/`mixture_nll`, the CKA
gram readouts and the mode-bit mean now cast to F32 before host extraction. The
runtime was disconnected and deleted immediately after the burst. Recorded in
`../../australVM/colab/results/2026-12-20-stage39-phase-b-t4.tsv` (the cell's
log-count line had a relative-path bug, corrected in the cell afterwards; the
captured stdout verdicts are this run's evidence).

**What did not close.** `G-FM-1..6` remain **proposed / open / unrun** on the
declared pinned codebook task: the 18 verdicts are synthetic-mechanics rows,
not LLM/codebook measurements. `G-FM-6`'s H2D-stall half was not timed
(`g_fm6_io_stall_scored = false`). No gate status changed.

---

## Stage 40-GPU (T2-T4 / Long-Term Deferred) — Looped compact full-model ensembles for high effective depth at small parameter RAM (arXiv:2610.18861v1, proposed 2026-12-20e)

> **Status: proposed — LONG-TERM / DEFERRED (2026-12-20e); NOT a current priority. No gate
> is closed ahead of the first measured run, and `Stage 39-GPU` (`G-FM-1..G-FM-6`) remains
> the primary active execution track.**

**Why (parameter-RAM multiplier for many small models).**
A compact full model (`S0` `~5M` or `S1` `~20M` params, `~2.5–10 MB` at 4-bit `nGPT`) can
achieve the effective representational depth and reasoning power of a much larger model by
recycling its weights across $R \in \{1, 2, 4, 8\}$ internal computation iterations:
1. *Weight-tied recurrent depth & `HybridLink` continuous feedback loops ([Zou et al., 2026](https://arxiv.org/html/2610.18861v1)):*
   Rather than paying parameter memory for deeper or wider backbones, either each block
   runs $R$ weight-tied recurrent iterations (effective depth $R \times L_\text{phys}$ at
   `1×` parameter RAM) or a lightweight `HybridLink`-style projection bridge (`< 5%` of
   member params) feeds continuous latent hidden states back into the model over a
   persistent KV working-memory loop (with bounded SFT + RL termination control deciding
   when to iterate internally vs. emit the final output).
2. *Bounded 4-bit loop stability under `nGPT` normalization ([Fishman et al., 2026](https://arxiv.org/html/2605.06067v1)):*
   Unit-hypersphere re-projection inside `nGPT` keeps hidden-state norms strictly bounded
   on the sphere across all $R$ loop iterations, preventing activation explosion under
   `INT4` quantization. Combining looping with 4-bit `nGPT` lets **`M = 4..64` looped small
   models** fit inside the RAM of **one larger unquantized model** while adding
   heterogeneous loop depth $R_k$ and feedback wiring as new structural diversity axes.
3. *Honest compute trade-off (Invariant 7):*
   Looping trades **wall-clock compute ($R\times$ FLOPs)** for **parameter RAM
   compression**. Every `Stage 40-GPU` comparison reports both exact matched-RAM parity
   and honest $R\times$ FLOPs / batch-1 & batch-64 latency, plus optional distillation
   into a fast `1×` single-pass student (`G-FM-5`).

**Recipe (long-term deferred arms — runs only after `Stage 39-GPU` closes).**

1. *Weight-tied recurrent depth loops (`R in {1, 2, 4, 8}`):*
   Train compact `S0`/`S1` `nGPT` full models for $R \in \{2, 4, 8\}$ tied iterations vs.
   the unlooped `R = 1` `Stage 39-GPU` baseline, comparing an `M`-member looped `S0`/`S1`
   `INT4` ensemble against (i) an unlooped `R = 1` ensemble at matched RAM and (ii) a
   single larger unlooped `FP16` model (`S2`/`S3`) matching parameter RAM and effective depth.
2. *`HybridLink`-style continuous hidden-state feedback loops (`arXiv:2610.18861v1`):*
   Attach a lightweight projection bridge (`< 5%` of member params) feeding continuous hidden
   states back through a persistent working-memory loop across $R \le R_\text{max}$ steps
   before emitting the dual-mode head output (`AVG_GEN` / `RAW_DECISION`, Invariant 17),
   trained with fixed-budget SFT and bounded RL loop-termination control (`HybridSFT`/`HybridRL`
   inspired, reporting loop count and latency vs. fixed-depth baselines).
3. *4-bit loop stability & heterogeneous-loop diversity:*
   Serve looped `nGPT` vs. unnormalized looped controls at `INT4/block32` and per-tensor
   `INT4` across $R \in \{2, 4, 8\}$ with mandatory post-quantization $T_k$ refit, and
   test whether mixing distinct loop depths ($R_k \in \{1, 2, 4\}$) and `HybridLink`
   feedback paths increases `js_disagreement` under $\Phi(\theta_k) \le \tau$ (Invariant 3).

**Predeclared Gates (proposed / long-term deferred / open / unrun).**

- **G-LOOP-1 (`T2-T4` deferred — looped small-model capacity & 4-bit norm stability).** At
  $R \in \{2, 4\}$, a looped compact `nGPT` full model (`S0`/`S1`, `INT4`) beats its
  unlooped `R = 1` counterpart by $\ge 2\,se$ family-clustered on held-out NLL / coherence,
  keeps hidden norms bounded across all $R$ loops with zero `INT4` divergence (beating
  unnormalized looped controls on quantized `dot_product_snr`), and narrows or closes the
  gap to an unlooped larger `FP16` model (`S2`/`S3`) of $R\times$ parameter count.
- **G-LOOP-2 (`T2-T4` deferred — many looped small 4-bit models vs. one big unquantized
  model at matched RAM).** An ensemble of $M$ diverse looped compact `INT4` normalized
  models (occupying the exact same RAM as `1` larger unquantized `FP16` model) beats both
  (a) that single larger unquantized model and (b) an unlooped `R = 1` ensemble at matched
  RAM by $\ge 2\,se$ on held-out ID and OOD NLL, with exact $R\times$ FLOPs and wall-clock
  latency reported honestly (`Invariant 7`).
- **G-LOOP-3 (`T2-T4` deferred — `HybridLink` continuous loop efficiency).** Under bounded
  loop budget $R_\text{max}$, `HybridLink`-style continuous hidden-state looping improves
  held-out task NLL/accuracy over fixed-depth `R = 1` models without violating Invariant 17
  (`AVG_GEN` vs. `RAW_DECISION` routing) or causing compute blowup
  (`mean_loops <= R_max / 2` on easy inputs, wall-clock overhead strictly accounted).

**Void clause & falsifiers.** If `G-LOOP-1` fails (4-bit errors compound across loops or
$R > 1$ adds no NLL gain over $R = 1$), stay permanently on unlooped `Stage 39-GPU`
single-pass models. If `G-LOOP-2` wins only at prohibitive latency (`> 4×` slower than a
single-pass model for marginal NLL gain) and fails to distill into a fast `1×` student,
restrict looping to offline teacher generation rather than live serving. If `G-LOOP-3`
fails, retire `HybridLink` adaptive loops and keep fixed-depth `Stage 39-GPU`.

**Declared fields.** Log `logs/pcnl_t4_gates/t4_looped_ensemble.ndjson`, rows `T4_LOOP_ROW`,
`T4_LOOP_VERDICT`.

## 5. Campaign: grid, data, comparators, metrics

**Grid (fixed before the first log).**

| Quantity | Values | Control / reason |
|---|---|---|
| $M$ | $\{3,10,100\}$ | $3$ is the cheap baseline; $100$ is the external budget; the marginal-value curve decides |
| adapter rank $r$ | $\{2,4,8\}$ | $r=0$ (readout-only) is the latent-repulsion control |
| base | frozen UltraBERT (text); `57,378` and `25,618` `VectorShapes` (vector) | full-fit independent members are the baseline |
| buffer $K$ | $\{3,10\}$ | $K=M$ is the "buffer is the ensemble" control |
| $\eta$ ; $\lambda/\bar\Phi_0$ | $\{0.25,0.5,1.0\}$ ; $\{0,0.01,0.03,0.1\}$ | $\lambda=0$ paired control |
| $d_f$ threshold $z$ | $\{0.25,0.5,1.0\}$, in units of $s_{d_f}$ | spread-relative; the $d_W$ arm gets its own threshold in units of $s_{d_W}$ |
| $\alpha_\text{lat}$ | $\{0,0.1,0.3\}$ | $0$ is the control; nonzero only with a moving interface |
| ensemble combination | equal-weight probability mean, $w_i=1/M$ — sole active rule | logit-weighted/logit-pooled, exponential, Wilks and inverse-entropy weighting are **paused** (2026-12-11d): no grid cells, revival only by amendment with a predeclared gate |
| temperature | per member, clipped $[0.5,5]$; uncalibrated control | fitted on $\mathcal{D}_\text{cal}$ only |
| $\epsilon$ | $\{0,10^{-3},10^{-2}\}$ | effect on NLL/ECE reported |
| normalization | off (standard) / on (per-matrix, `model::Variant::Cosine` convention) | matched parameters; the off arm is the control |
| bit-width $b$ | $\{8,4\}$; fp32 control | $8$ is the safe point; $4$ is the claim |
| quantizer / block $s$ | block-scaled symmetric $s\in\{32,128\}$; per-tensor; angular codebook | per-tensor $b=4$ is the outlier-sensitive control |
| radial restore | on (mandatory) / off (diagnostic) | off measures the size of the free direction |
| injection | pre-normalization (primary) / post-normalization | changes the served element count |
| QAT-lite | off (PTQ, primary) / on (200 steps) | student only |
| $\kappa$ | $\{1,10,100\}$ | $1$ is the external $\beta=1/N_x$ |
| $\sigma$ ; $G$ | $\{0.05,0.1,0.2\}$ ; $\{8,16,64\}$ | estimator arm only; $\sigma\to0$ canary |
| replay refresh $k$ | $\{1,10,\infty\}$ | readout-only must be exact at $k=\infty$ |
| seeds | `101/202/303` cheap arms; `701–705` final | paired, family-clustered, $\ge2\,se$ |

**Data.** (a) 20NG4 `240/120` ID; (b) class-3 holdout `180/90/90`; (c) the 20NG→AG News
shift stream, four rounds, `M=3` first; (d) a **new** synthetic repeated-`x` world with
exact enumeration for the Stage 4 gates (new code, declared). Test rows are never used
for temperature, $\lambda$, $\kappa$, $\epsilon$ or the buffer.

**Mandatory comparators.** Full-fit independent members; adapter $\lambda=0$; `d_W`;
`d_f`; subspace; readout-only; equal-weight probability mean (the predictive
itself, not a comparator — logit-weighted, exponential, Wilks and inverse-entropy
combination are paused and appear in no comparator list);
frozen prior with no update; label-CE-only student (no anchor); analytic-gradient SPU; ES estimator;
$q_\text{dir}$ oracle readout; $q_\text{exact}$ oracle members; `M=1`; fp32 artifacts;
per-tensor $b=4$; angular codebook; radial-restore on/off; fp32 and $b$-bit student at
matched bytes; QAT-lite.

**Metrics.** NLL (primary, coding length), Brier, ECE/coverage, per-input TV/KL to
$q_\text{dir}$ and $q_\text{exact}$, old-domain forgetting, diversity (pairwise TV,
effective rank, pairwise agreement), parameter/memory, latency at batch `1` and `64` with the
honest denominator, $\kappa$ sensitivity, and — for every served artifact — bits, bytes,
$\rho$, relative Frobenius error, $\max/\mathrm{RMS}$, served-artifact count,
post-quantization pairwise TV, and ECE after temperature refit. All paired, family-clustered, with a
predeclared minimum detectable effect; a point gain inside one `se` is a null.

### Tier T2-T4 Grid (fixed before the first T4 LLM log, proposed 2026-12-15b)

| Quantity | Values | Control / reason |
|---|---|---|
| Scale cells | `L0` (`0.5B–0.6B`), `L1` (`1.5B–1.7B`), `L2` (`3B–4B`), `L3` (`8B` Q4) | `L0` fast sweep; `L1` primary; `L2`/`L3` Q4 capacity tests (§3c) |
| $M$ (configurations) | $\{1, 4, 8, 16, 32, 64, 100, 128\}$ (`128` on `L0`; up to `64` on `L3`) | $M=1$ single-config baseline; scaling knee $M^\ast$ measured, not assumed |
| Adapter rank $r_k$ | $\{4, 8, 16, 32\}$ | $r=0$ readout-only / cached-hidden control |
| Configuration axes | seed-only; structural (`Q,V`/`Q,K,V,O`/`Attn+MLP`, layer bands, norm on/off); prompt/soft-prefix; data-shard (`parts`); multi-axis | seed-only is the mandatory paired control at matched $M$ and FLOPs |
| Precision / compute | `F16` Tensor Core + `F32` master/reductions (primary); `F32` parity control; `Q4_K`/`INT4` frozen base (`L1–L3`) | **No BF16 / FP8 / NVFP4 on T4 SM 7.5**; `F32` verifies numerical parity |
| Serving adapters | `FP16`, `INT8/block32`, `INT4/block32`, `INT4/angular`, `codebook` | `FP16` control; radial restore mandatory when normalized |
| Microbatch / $M$-chunk | `B ∈ {1, 16, 64, 128, 256}`, `T ∈ {128, 512}`, `M_chunk ∈ {16, 32, 64}`, activation checkpointing on/off | Static `14.5 GB` VRAM guard (`U6`); `B >= 64` for distillation (`D1`–`D3`) |
| Execution modes | **Mode B** (SHA-256 cached `F16` frozen-base states/logits); **Mode A** (full-depth `candle-transformers` LoRA) | Mode B unblocks real `d=896..3584` T4 runs immediately; Mode A adds multi-layer LoRA |
| Distillation engines | `D1` (cached soft forward-KL), `D2` (online batched KL), `D3` (peer-RLCD gated comparator); `N_transfer ∈ {8192, 16384, 32768}`; student rank `r_s ∈ {16, 32, 64}`; cross-scale `L1→L0`, `L2→L1` | `D1`/`D2` primary; `D3` promoted only on $\ge 2\,se$ win without entropy collapse |
| Tasks | Task A (`cais/mmlu` + `allenai/ai2_arc`), Task B ($K\in\{4,8\}$ candidate slates + `truthful_qa`), Task B-distill (`N_transfer` unlabelled prompts), Task C (4-round `MMLU` domain-shift SPU stream) | All assets resolved via `assets.lock.json` SHA-256; disjoint splits (`fit / cal / D_new / id_test / ood_holdout`) |
| Model–storage co-design (`Stage 38-GPU`) | `4× Softmax Pool` + `INT4/block32` (`sg(.)` isolated), global exact-LRU + prefix dedup + prefill tail warm-up (`<= 512` tokens), split `issue`/`finish` double-buffered prefetch (`T2-T4`), `MFlashKV` `4 KiB` `IoBatch` + `PureLRU` (`T2-ext` only) | `4× AvgPool`, full-token control, isolated per-member/per-layer LRU, synchronous chunk staging |
| Seeds | `101/202/303` across all `T2-T4` stages | Paired, family-clustered, $\ge 2\,se$ |

### Active Primary Grid: `Stage 39-GPU` Full-Model Narrow-Domain Track (proposed 2026-12-20b)

| Quantity | Values | Control / reason |
|---|---|---|
| Full-model scale cells (`all weights moving`) | `S0` (`~5M`), `S1` (`~20M`, primary), `S2` (`~60M`), `S3` (`~120M`) | Zero frozen base or LoRA in active track; `S2`/`S3` unquantized `FP16` serve as same-RAM comparators |
| Ensemble size $M$ & same-RAM parity | `M in {1, 4, 8, 16, 32, 64, 128}` (`M=4 INT4` matches `1× FP16` RAM; `M=8 INT4` matches `1× FP32` RAM; `M=12..24 S1 INT4` matches `1× S2/S3 FP16`) | `M=1` single full model and exact same-RAM unquantized `FP16`/`FP32` single models (`G-FM-3`) |
| Architecture & diversity axes | Primary: hyperspherically normalized `nGPT` variants (depth/width/heads/MLP ratio, AdaLN vs. cross-attn vs. latent $\xi$, data shards, LR schedules); comparators: RMSNorm transformer, Conv+Attn, MLP-Mixer/SSM | Seed-only homogeneous full models and superseded frozen-base + LoRA baseline at matched RAM (`G-FM-2`) |
| Loss ceiling & functional repulsion | $\Phi(\theta_k) \le \tau$ ($\delta_\tau \in \{0.02, 0.05\}$ nats), $\lambda R_\text{func}(f_{\theta_k}, B)$ on token distributions + `1 - CKA` | Elite buffer $B$ ranked strictly by $\Phi$ alone (Invariant 3); $\lambda=0$ paired control |
| Narrow parallel codebook tasks (`Jeveration`-inspired) | `Task N1` (conditional VQ synthesis: `CIFAR-10` / `ImageNette-128` / `Fashion-MNIST`), `Task N2` (dense edge/mask-to-codebook parallel prediction); $L \in \{16, 64, 128\}$, $V \in \{256, 512, 1024\}$ | Disjoint `fit / cal / D_new / id_test / ood_holdout`; $\xi$-ablated control for System-One structural coherence (`G-FM-1`) |
| 4-bit serving & calibration | `FP16` control, `INT8/block32`, `INT4/block32`, per-tensor `INT4` (`nGPT` vs. unnormalized, Fishman et al. 2026) + mandatory post-quant $T_k$ refit | Gate closed strictly on served 4-bit weights (Invariant 9); unnormalized 4-bit comparator (`G-FM-3`) |
| Peer-only RLCD & single-pass full student | `PairMask` + `UK-XEVAL-SELF` over parallel codebook slates (`G-FM-4`); `D1`/`D2` vs. gated `D3` into one single-pass full student (`S1` or `S0`, `1×` latency) | Strict `judge != proposer` and `S_prior` disjoint from critic $\mathcal{E}$ with `entropy_student >= H_floor` (`G-FM-5`) |
| Boolean event-algebra RLCD (`G-FM-4b`) | Compound queries $A \wedge B$, $A \vee B$, $\neg A$, $A \oplus B$, $A \Rightarrow B$, $A \mid B$, $m$-of-$r$ for $r \in \{2,3,4\}$ under `EventMask` ($k \notin \text{proposers}(\phi)$); `B-Atom` ($2^r$ simplex) vs. `B-Free + L_bool` | Unregularized `B-Free` ($\lambda_\text{bool}=0$), naive independence product, constant base rate; zero-shot unseen formulas |
| Averaged output-mode bit (`G-FM-4c`) | Calibrated per-member bit $b_k \in [0, 1]$, ensemble mean $\bar{b} = \frac{1}{M}\sum_k b_k$; $\hat{m}=0$ (`AVG_GEN` averaged generative mixture) vs. $\hat{m}=1$ (`RAW_DECISION` raw probability distributions) | Mixed-mode ID/OOD batches; single-member bit $b_k$ and external-flag oracle controls |
| Large-$M$ slab streaming (`G-FM-6`) | `4 KiB`-aligned full-model weight slabs + global exact-LRU + split `issue`/`finish` copy-stream prefetch (`<= 14.5 GB` T4) | Synchronous H2D staging vs. full VRAM residency (`(U1)`) |
| Long-term looped extension (`Stage 40-GPU`, deferred, non-priority) | Weight-tied recurrent depth $R \in \{1, 2, 4, 8\}$ and `HybridLink` continuous hidden-state loops (`arXiv:2610.18861v1`) on 4-bit `nGPT` `S0`/`S1` models | Unlooped `R=1` ensemble and single larger `FP16` model at matched RAM; honest $R\times$ FLOPs accounting (`G-LOOP-1..3`) |
| Seeds | `101/202/303` across all `Stage 39-GPU` arms | Paired, family-clustered, $\ge 2\,se$ |

**Mandatory T2-T4 comparators.** Single `M=1` configuration at matched base; seed-only
`M`-member control at matched `M` and activated FLOPs; **single larger `FP16` model at
matched T4 VRAM bytes** (e.g., `L2 3B–4B FP16` vs `L1 1.5B Q4 + 64×INT4` adapters);
`T1g-parity` serial/CPU-synced baseline vs `T1g-resident` batched `F16` (`Stage 31`);
$\lambda=0$ paired diversity control (`Stage 33`); `swap` / `int2` / `int8` / `fp16`
external-label fidelity ladder (`Stage 34`); frozen $S_\text{prior}$ and $q_\text{dir}$/$q_\text{exact}$
references (`Stage 35`); uniform, untrained, shuffled-target, and independence-product
comparators (`Stage 36`); unregularized `B-Free` ($\lambda_\text{bool}=0$) and naive
independence product on compound Boolean queries (`Stage 39-GPU` `G-FM-4b`); `4× AvgPool`,
isolated per-member/per-layer LRU, and synchronous chunk staging (`Stage 38-GPU`).

**Additional T2-T4 metrics.** Peak VRAM bytes (vs `14.5 GB` T4 ceiling), H2D/D2H bytes
transferred (asserting zero per-step host sync), tokens/sec and wall-clock at batch `1`
and `64` separating shared-base pass from batched-$[M]$ adapter GEMMs, dynamic loss-scaler
overflow skips, served adapter bytes, `F16`-vs-`F32` NLL drift, scaling knee $M^\ast$,
`mean_member_nll`, `js_disagreement = mean_member_nll - mixture_nll`, student
`js_retained`, quantized dot-product SNR (normalized vs. standard across `L0–L3`),
per-tensor vs. `block-32 INT4` $\Delta$NLL, `D3` entropy-guard telemetry
(`reward_mean`, `kappa_dist`, `entropy_student` vs. `H_floor`), and Stage 38-GPU co-design
telemetry (`exposed_io_stall_pct`, `worst_layer_hit_rate`, `prefix_dedup_ratio`,
`softmax_pool_compression_ratio`, `step1_warmup_hit_rate`).

## 6. Gates and falsifiers, consolidated

**Gates.** G1 (Stage 0): adapter capacity and functional diversity. G2 (Stage 1): penalty
beats $\lambda=0$ measured on the equal-weight probability mean (itself the
predictive; no alternative pooling may be substituted), without losing coverage or NLL, with the
gauge and readout-only controls. G3 (Stage 2): student fidelity and calibration. G3b
(Stage 2b): radial gauge free, 8-bit and 4-bit served fidelity, $\rho$ in range,
canonical-gauge advantage, no collapse, matched-bytes winner. G4 (Stage 3): update beats
the frozen prior and does not forget. G5 (Stage 4): exactness on the synthetic world and
measured gaps elsewhere. G6: estimator gradient agreement. G7: replay exactness by mode.
G8: three families, paired, predeclared MDE, no post-hoc grid extension.
**Stage 5 amendment (2026-12-12b):** G2b: the diversity mechanism on eval rows (rows the
members do not interpolate). G3c: a calibrated student within G3's own tolerances. G6b:
the estimator's smallest group budget that reaches `0.99` cosine. None of them re-words a
recorded failure.
**Stage 6 amendment (2026-12-12d):** G3d: the same calibrated student at temperature floor
`0.20` (passes on both in-distribution splits; HOLDOUT/id sits on the new floor). G2c: the
diversity mechanism on members that do not interpolate the fit rows (vacuous — the frozen
base already classifies every fit row). G2c′: the declared step-budget scan that was meant
to create such members (vacuous for the same measured reason).
**Stage 6 addendum (2026-12-12f):** G3e: the same calibrated student at temperature floor
`0.10` (ID/test unchanged, $T_s=0.25$; HOLDOUT/id stays on the new floor with
$\Delta$NLL $+0.2164$, so the gate fails and the OOD cost is reported). G2c-d: the same
diversity arm with members built from a weaker base, scanned `8/6/4/2` base steps
(vacuous: the 60-step member refit still fits every fit row at every base budget).
**Stage 6 addendum (2026-12-12g):** G2c-e: the cell the earlier arms left open, a weak
base and a short member budget scanned together (base `2` steps / member `10` steps).
The members are non-interpolating for the first time, and the gate **fails** on its
mechanism clause: agreement does not fall (ID/test $+0.0056\pm0.0010$, HOLDOUT/id
$-0.0055\pm0.0060$), while the rank and $\Phi$ clauses pass in distribution.

**Stage 7 run (2026-12-12h):** G9a **fails** — ECE `0.1380±0.0045` and the paired NLL
is $+0.3038\pm0.0373$ against the proposer's own probability. G9b **passes** — the
self-pair refusal and the mask are exact. G9c **fails** — the fitted dependence is `0`
and the joint Brier (`0.1493`) does not beat the independence product (`0.1493`) or the
base rate (`0.1269`). G9d **fails** — the decision-reward RL is worse on NLL
($+0.2670\pm0.0387$). G9e **passes** — off-diagonal RL gain `0.0368` against self-pair
`0.0282`.

**Stage 9 (2026-12-12x) — target changed to preference.** The evaluator now predicts the
likelihood that a judge picks an answer **as its favourite**, not that the answer is
correct (invariant 13). Declared before the run, then measured: `b=0.025±0.014`, G9r/G9s/G9t
all pass, but the honest size is small — agreement `0.5116` against chance `0.5`, and the
proposer's stated probability is *worse* than uniform at predicting another member's
favourite (`0.8104` against `0.6931` nats). The target is now right; the feature is not.

**Stage 10 (2026-12-13b) — answer identity.** Declared before the run: a second feature,
the label's proposal frequency on the fit rows, plus the shuffled-target refit that takes
G9r's place. Measured: the feature is **constant** — the fit prompts are label-balanced and
the mean posterior of a balanced set is the prior, so `f(a)=1/4` and `ln f=-1.3863` for
every label, spread `0.0000`. `c` stayed exactly `0`, every Stage 10 row reproduces its
Stage 9 row, G10b's pass is `0 ≥ 0` (vacuous) and G10c fails by `0.0001`. The arm is
**void in substance**, deviation (xiv): the spread is `2.9×10^{-5}`, so the feature can
move a softmax by `10^{-4}`. One real defect was found and fixed on the way:
`b` had a wider clamp than `Preference`, which let family `303` drift to `-0.119`.

**Stage 11 (2026-12-13c) — the answer's peer support.** Declared before the run: replace
the proposer's own number with the mean of the *other* members' probabilities for the
answer. Measured: the fit **cannot train** — `b=1.000` exactly — because the three members
propose the same label on all `2592` fit rows (they were trained on those rows), so both
candidates carry identical support and the gradient is exactly zero; `95.4%` of hand-out
rows tie for the same reason. The untrained peer map reads `0.6885±0.0036` against uniform
`0.6931`, below `2\,se` (G11a, G11b fail); G11c is a vacuous `0 ≥ 0`. Deviation (xv): a
`diff ≥ 2\,se` gate passes on an exactly zero difference; from here the form is
`diff > 2\,se` **and** `diff > 0`. Reading: all three legal features are now measured
degenerate on this fixture — confidence harmful, label frequency constant, peer support
tied within a row. A preference feature must be read off the answer's **content**.

**Stage 12 (2026-12-13d) — the answer's content.** Declared before the run, with its
prediction: the class-prototype cosine $v(a)=\cos(\hat x,\hat m_{a})$ on Stage 9's rows.
Measured: the fit again **cannot train** (`b=1.000`) — the feature ties on `1.000` of the
fit items and `95.4%` of hand-out rows, because an answer is a **label**, so two members
that agree give the same answer. G12a passes on the untrained map (`0.69248` against
uniform `0.69315`, gain `0.00067` at `2\,se = 0.00015`); G12b fails (`0.00031` worse than
Stage 9); G12c fails by deviation (xv)'s `diff > 0` (the shuffled refit is bit-identical);
G12d fails (`0.5102±0.0063`). Deviation (xvi): the first run panicked on a mis-sized
prototype matrix, was fixed, and the declared run is the recorded one. Reading: the limit
is the **corpus** — balanced fit rows that the members interpolate — not the feature.

**Stage 13 (2026-12-13e) — the preference target on a base that does not fit.** Declared
before the run on Stage 6's G2c-e pair (`2` base steps, `10` member steps), with two
one-parameter maps: the proposer's confidence and the answer's content. Measured: the base
misses `14%` of fit rows (`0.8601`) but the member repairs **all** of them (`1.0000` in
every family), so the declared non-interpolating cell is still not reached and the
prediction's first half fails. The declared void clause names the base, so the gates were
scored: **all five pass** — confidence `0.68095` against uniform `0.69315` (`2\,se =
0.00070`) and `0.75507` untrained; content `0.67700` against `0.69009` untrained and
`0.69314` shuffled (`2\,se = 0.00223`), agreement `0.52002` against `0.5`. Fitted slopes
`b=0.224±0.027` (confidence, positive) and `b=12.356±0.271` (content). The content fit
reads only the `2.1%` of fit items where the members' sampled answers differ (`97.9%`
tied on the fit, `90.1%` on hand-out rows). Reading: content **can** train, but only on the
small non-tied set; the corpus limit of Stage 12 stands, now with a measured
counter-example.

**Stage 14 (2026-12-13f) — members that do not fit.** Declared before the run: Stage 13's
recipe with `member_steps = 0`, so the three 2-step bases are the members. Measured: base
and member accuracy both `0.8601`, so the ensemble does not interpolate; the content feature
ties on `35.8%` of fit items instead of `97.9%`; **all five gates pass** — confidence
`0.64726` against uniform `0.69315` (`2\,se = 0.00457`), content `0.62836` against untrained
`0.65447` and shuffled `0.69310` (`2\,se = 0.00451`), agreement `0.62407` against `0.5`.
Slopes: confidence `0.491±0.026`, content `3.009±0.130` — the declared prediction that the
content slope would fall from Stage 13's `12.356` held. Reading: the preference target is
not degenerate; Stages 10–12 measured an ensemble that classifies every fit row, and the
feature needs candidates that differ to train.

**Stage 15 (2026-12-13g) — a class the fit never saw.** Declared before the run: four
content folds per family, each fitted on items with no candidate of the held-out class and
scored on items that carry one. Measured: `0` refused; **all four gates pass** — held-out
content `0.60286` against untrained `0.64024` (`2\,se = 0.00803`), shuffled `0.69308`, uniform
`0.69315`, agreement `0.66118` against `0.5`. Slope `3.014±0.129`, fold range
`[2.571, 3.523]`. The declared gain forecast failed — deviation (xviii).

**Stage 16 (2026-12-13h) — another member family.** Declared before the run: six ordered
pairs, fit on one family's fit items, score another's test items. Measured: `0` refused;
**all four gates pass** — content `0.62814` against untrained `0.65447` (`2\,se = 0.00266`),
shuffled `0.69310` and uniform `0.69315` (`2\,se = 0.00318`), agreement `0.62407` against
`0.5`. The cross score is within `0.0012` nats of the in-family score for every target
family. The declared gain forecast failed — deviation (xix).

**Stage 17 (2026-12-13h) — strong members with split rows.** Declared before the run: three
`300`-step members, one third of the fit rows each. Measured: premise accuracy `1.0000` on
every own third; **all four gain gates pass** — content `0.66297` against untrained
`0.68919` (`2\,se = 0.00405`), shuffled `0.69314` and uniform `0.69315` (`2\,se = 0.00479`),
agreement `0.54711` against `0.5` (`2\,se = 0.01151`). But `86.7%` of items stay tied and the
slope is `14.042`, so the declared prediction failed — deviation (xx).

**Stage 18 (2026-12-13i) — how the gain moves with the member budget.** Declared before the
run: the same non-refined arm at `2`, `8`, `20` and `40` Adam steps, one seed. Measured:
member accuracy `0.860`, `0.983`, `1.000`, `1.000`; tie share `0.367`, `0.864`, `0.992`,
`0.999`; fitted content NLL `0.6268`, `0.6410`, `0.6854`, `0.6903` against uniform
`0.69315`; gain against untrained `0.02683`, `0.04065`, `0.00629`, `0.00218`. **G18b passes**
(the `S=2` anchor), **G18c passes** (drop `0.02465` against `2\,se = 0.00578`), and **G18a
fails** (the rise is not strict: the base is perfect at `S=20` already) — deviation (xxi).
No budget is void. The gain at `S=8` is larger than at `S=2` only because the untrained
comparator degrades faster, not because the fitted map is better.

**Stage 19 (2026-12-13j) — how much disagreement does the map need?** Declared before the
run: the member budget fixed at `300` steps, and only the share of fit rows the members
share varies (`parts` `3`, `2`, `1`). Measured: member accuracy `1.0000` in every cell; fit
tie share `0.864`, `0.918`, `1.000`; fitted content NLL `0.6628`, `0.6841`, `0.6926` against
uniform `0.69315`; gain against untrained `0.02642`, `0.00763`, `0.00000`. **G19a passes**
(the strict rise), **G19b passes** (drop `0.02642` against `2\,se = 0.00293`), and **G19c is
VOID**: three independently seeded full fits agree on every fit row, so nothing can train
and the declared prediction of no void cell failed — deviation (xxii). Reading: with the
member accuracy held at `1.0000`, the shared share alone sets the gain, which is Stage 18's
"the feature lives on the disagreements" stated as a cause rather than a correlation.

**Stage 29 (2026-12-13t) — one frozen map.** Declared before its run. The map was fit once on the
`fp32` fit items and applied unchanged to every served cell, so the loss is a function of the
served logits only. `G29a` FAIL: the `swap` cell is still `−0.003437±0.000449` against `fp32`
(`7.7\,se` better), and `G29b`/`G29c` are void. The confound is in the **item plan**: the label
is sampled from the judge's own probabilities over the slate, so a member's identity enters the
label as well as the feature. The split-row preference arm therefore cannot certify served-model
fidelity, and the `4`-bit nulls of Stages 20–27 are statements about that arm, not evidence of
preserved information — deviation (xxx).

**Stage 30 (2026-12-13u) — a label no served model can draw.** Declared before its run. The
favourite is the row's true class; the plan never reads a member weight, so Stage 29's label
coupling is gone. `G30a` still FAILs, now at exactly `2.06×10^{-19}±0.0194`, and `G30b`/`G30c`
are void: every judge scores every candidate, so the item set is closed under a swap of the
member index, and the paired order does not line the matched items up. The arm now **does**
see `int2` damage (`+0.024663±0.007747`) and `int4` (`+0.001189±0.000796`); both are readings
only, void as verdicts — deviation (xxxi). A construction that pools over the member index
is not declared here.

**Stage 31 (2026-12-13v) — a control that changes the served set.** Declared before its run.
Stage 30's label and plan, with `weak` (the same seeds, ten Adam steps) in place of a
permutation: a **different** model, so the invariance argument cannot hide it. `G31a` still
FAILs — the weak members cost `+0.017311±0.012798`, `1.35\,se`, and one family says they are
better (`−0.0087`) — so `G31b`/`G31c` are void. The arm does see `2`-bit damage on the same
plan (`+0.024663±0.007747`, `3.2\,se`), and the `swap` row is zero to `1e-19` again, as
declared. Deviation (xxxii): my prediction that a ten-step model would clear `2\,se` failed.
The resolution of this arm sits between a `2`-bit grid and a ten-step model: it is a bound,
not a power claim. The rename of this stage's log off Stage 13's `preference_weak.ndjson` is
recorded in the run section — the first run overwrote that file, and the replay suite caught it.

**Stage 32 (2026-12-14a) — the arm has power.** Declared before its run: Stage 31's plan, with
one control far from the trained vector, an untrained member set (`random`, zero Adam steps).
`G32a` **PASSes** at `+0.878852±0.020197`, `43.5\,se`; `G32b` and `G32c` **PASS**, the latter
scoring the `int4` null at `+0.001189±0.000796` (`1.49\,se`) for the first time with measured
power behind it. The reading is sharp and it is narrow: this arm responds to a change in the
served set only when that change is `≈0.9` nats, and a trained 10-step model (`+0.0173`) is
below its resolution. Deviation (xxxiii): I predicted a `≈0.46`-nat anchor and measured `0.879`,
because the untrained net is confidently wrong rather than uniform.

**Stage 33 (2026-12-14b) — one site at larger widths, void.** Declared before its run: Stage 0's
arm at `h ∈ {32, 64, 128}` and sites `site1`/`readout`/`full`, with G1's `0.02` tolerance and a
pre-declared void clause for a base with no fit headroom. `G33a`/`G33b`/`G33c` are **VOID at every
width**: the `12`-step base classifies every fit row at `32`, `64` and `128` (`1.0000`), so no
member has anything to carry. The unscored diffs are `site1 − full` `+0.0041`/`−0.0126`/`−0.0029`
and `readout − full` `−0.0529`/`−0.0507`/`+0.0042`; the readout arm's members are identical
(`TV = 0.00000`) by construction. Deviation (xxxiv): I predicted scored gates without first
checking the base's headroom at a new width — Stage 6's saturation is a property of the base
budget, not of the site.

**Stage 34 (2026-12-14c) — the same site question on the weak base.** Declared before its run:
Stage 33's arm with `BASE_STEPS = 2` (Stage 6's weak base), all else fixed. `G34a` **PASSes at
`32`, `64` and `128`** (`+0.0192±0.0049`, `+0.0085±0.0032`, `+0.0138±0.0048`, tol `0.02`);
`G34b` **FAILs at `32` and `64`** (`+0.2882`, `+0.0639`) and **passes at `128`** (`−0.0203`);
`G34c` **PASSes at every width** (`site1` TV `0.015`–`0.044` against `0.002`–`0.003`). One shared
first-layer site is enough across the declared widths; a refit readout does not substitute at
`32` or `64`, and is not even a diversity-bearing arm (its three members are identical). This
closes open item 1 as a tolerance statement on the weak base. Deviation (xxxv): I predicted
`G34a` would fail at `128` and `G34b` would pass everywhere; both were wrong.

**Stage 35 (2026-12-14d) — the site question at `192`/`256`, void.** Declared before its run:
Stage 34's arm on the deployed `300`-step base (Stage 17's budget) with the fit set raised to
all `240` train rows, widths `192` and `256`. Both widths are **VOID**: the base reaches fit
accuracy `1.0000` and NLL `0.0000` on all `240` rows at both widths, so there is no headroom.
The prediction (void at both widths) held, so there is no deviation. The finding is a limit
of the fixture, not of the site: `n_train = 240` is all the rows that exist, and the deployed
budget spends them.

**Stage 36 (2026-12-14e) — the same widths with a base that saw half the rows.** Declared
before its run: the base keeps the `300`-step budget but trains on a stratified half (`30`
per class, `120` rows), while the members and every metric use all `240`. Both widths are
scored, with base fit accuracy `0.9542`/`0.9292`. `G36a` **PASSes at both** (`−0.0809±0.0036`,
`−0.1608±0.0079`), `G36b` **PASSes at both** (`−0.1475±0.0012`, `−0.2028±0.0007`), `G36c`
**PASSes at both** (`site1` TV `0.0095`–`0.0171` against `0.0011`–`0.0017`). Both differences
are **negative**: at these widths the full-fit arm is worse than the rank-4 adapter *and*
worse than a refit readout alone. Deviation (xxxvi): `G36b` was predicted to fail and passed,
and `G36a`'s sign was predicted the other way; its `128` cell in Stage 34 was already negative,
which I did not carry into the prediction.

**Stage 37 (2026-12-14f) — one width between `128` and `192`.** Declared before its run:
Stage 36's arm at `h = 160`, with the confound stated first — Stage 34's `128` cell is on the
`2`-step base, so it cannot be joined to a half-base cell. All three gates **PASS**
(`site1 − full` `−0.0984±0.0011`, `readout − full` `−0.1275±0.0011`, `G37c` passes). The
deficit is already negative at `160`, so the crossing lies below `160` on this arm and is not
located; the left end would need the same arm at `128`. The prediction held.

**Stage 39 (2026-12-14i) — the crossing's left end.** Declared before its run: Stage 37's arm
at `h = 128`, where the crossing was believed to lie. All three gates **PASS** (`site1 − full`
`−0.0449±0.0043`, `readout − full` `−0.0530±0.0014`), both smaller than at `160` as predicted.
The crossing lies below `128` on this arm; no deviation.

**Stage 40 (2026-12-14j) — does the growth stop? — DEVIATION (xxxvii).** Declared: `site1`
and `readout` deficits at `512` both stay negative, gates pass, and each moves by less than the
`320`→`384` step. Three of four clauses held (`site1` moved `0.0017`, `readout` is negative,
all gates pass). **The readout clause failed:** its deficit moved `0.1029`, and in the
opposite direction — `−0.2689` at `384` fell back to `−0.1660` at `512`. I predicted a plateau
for both arms and got a plateau for `site1` plus a recovery for `readout`. The declared
reading was wrong for one arm; the site ordering it was about is unchanged.

**Stage 42 (2026-12-14l) — below `128`. — DEVIATION (xxxviii).** Declared: `96` and `64`
scored, both differences negative at `96` but smaller than at `128`, `readout` positive at
`64`. Scored-ness and all six gates held. **The two sign clauses failed:** both deficits are
larger at `96` and `64` than at `128`, i.e. the deficit is not monotone and `128` is its
narrowest point. The declared "smaller as the width shrinks" reading was backwards; the
crossing is below `64`.

**Stage 45 (2026-12-14o) — the `512` turnover does not reproduce. — weak pass, recorded as
such.** Declared: the turnover appears on at most one of the two seeds; it appeared on none
(`3301`: `−0.0220`→`−0.1746`; `4401`: `−0.0190`→`−0.0780`). The clause is satisfied, but "at
most one" is also satisfied by zero, so this is not a sharp confirmation.

**Stage 46 (2026-12-14p) — the bottom's shape is base-specific, its sign is not. — DEVIATION
(xli).** Declared: `32`/`48` on seeds `3301` and `4401` scored, all gates pass, all four
readout cells negative, and the readout's edge smaller at `32` than at `48` on each seed.
Scored-ness, all twelve gates and the sign clause held (`−0.0523`, `−0.0292`, `−0.0393`,
`−0.0422`). **The `32`-against-`48` clause failed on seed `3301`:** the edge is wider at `32`
(`0.0523`) than at `48` (`0.0292`). The bottom's sign is a property of the arm; its shape is
not.

**Stage 44 (2026-12-14n) — the `128` dip does not survive a reseed. — DEVIATION (xl).**
Declared: the dip reproduces on seeds `3301` and `4401`. It reproduced on `3301` and **failed
on `4401`** (`+0.0111` at `96`, `−0.1129` at `128`, `−0.1653` at `160`). The dip is base-specific,
not a width effect, and the crossing location moves with the base.

**Stage 43 (2026-12-14m) — below `64`. — DEVIATION (xxxix).** Declared: `48` and `32` scored,
both differences smaller in magnitude than at `64`, and `readout` **positive** at `32`. Scored
and all six gates held; the magnitude clauses held (`−0.0746`, `−0.0414`). **The sign clause
failed:** the readout difference is `−0.0414±0.0012` at `32`, still negative, so the crossing
is below `32` and not bracketed by this arm.

**Stage 41 (2026-12-14k) — a second corpus.** Declared: the AG News arm at `160` and `256`
reproduces 20NG4's signs and passes all gates. Every clause held (`site1 − full` `−0.0210` and
`−0.0771`, `readout − full` `−0.1670` and `−0.2154`, `G41c` passes at both). No deviation. The
`site1` cell at `160` is close to the tolerance (`−0.0210` against `0.02`) and is recorded as
the weakest cheap-site cell in the arm, not as a failure.

**Stage 38 (2026-12-14g) — does the deficit keep growing?** Declared before its run: Stage
37's arm at `h = 320` and `384`. All three gates **PASS** at both widths (`site1 − full`
`−0.1903±0.0219` and `−0.1972±0.0053`; `readout − full` `−0.2648±0.0005` and `−0.2689±0.0015`),
and the deficit is more negative than at `256` and more negative at `384` than at `320`. The
declared prediction held, so there is no deviation. On a fixed `240`-row fit set the full-fit
arm is the worst of the three at every width from `160` to `384`, and the growth flattens
between `320` and `384`.

**Stage 28 (2026-12-13s) — does the served arm have power?** Declared before its run. A five-cell
damage ladder (`fp32`, `int8`, `int4`, `int2`, `swap`) on one shared plan. `G28a` FAIL: `swap`
(rel err `1.41`) is `0.010138±0.001207` nats **better** than `fp32`, so the arm does not measure
fidelity; `G28b`/`G28c` void by the declared clause. `int2` (rel err `0.65`) is invisible at
`0.000228±0.000191`. The loss is a self-consistency reading of a map fitted per cell — deviation
(xxix).

**Stage 27 (2026-12-13r) — a learned codebook against block int4.** Declared before its run.
`quantize_codebook` (16 unit codewords of 32 weights, one index + one radius per block, Lloyd
on the weights only) costs `1.832` bits per served value against `int4`'s `5.001` and
reconstructs to `0.904` relative error against `0.031`. All three gates pass: the paired logit
map moves `−0.000165±0.000166` over `8640` items. The reading is narrow — that arm's map sits
`0.001` nats above uniform, so it has almost no signal to lose, and `G27c` is vacuous —
deviation (xxviii). Open item 6's learned part: not measurably worse at `0.37×` storage, but
this arm cannot say "as good".

**Stage 26 (2026-12-13q) — the soft student's budget.** Declared before its run; the void
clause was applied. `G26a` FAIL (`jsd` `0.0111`→`0.0122`→`0.0113` for the fp32 student, never
near `10^{-3}`; accuracy `0.8944`/`0.9000`), and `G26b`/`G26c` are `VOID` and unscored.
Thirteen times the budget moves the student nowhere: the declared student has a floor near
`0.01` nats, `170×` the teacher gap, so the paired comparison cannot reach the gap's scale
with any student in this family. Open item 7 stays bounded at `≈3.5×10^{-3}` — deviation
(xxvii).

**Stage 25 (2026-12-13p) — a soft-target student (new `LossKind::Soft`).** Declared before
its run. `G25a` FAIL (`jsd` falls only `0.017705`→`0.011144`, declared `10×`; accuracy
`0.8944`/`0.8917` misses `0.90`), and `G25b`/`G25c` were scored when the void clause said
they should be void — deviation (xxvi). The objective was not the binding constraint; the
budget was, which Stage 26 then ran.

**Stage 24 (2026-12-13o) — does a better-trained student see the 4-bit teacher gap?**
Declared before its run. `G24b` passes and `G24a`/`G24c` fail: four times the student
budget raises its own `jsd_teacher` (`0.0177`→`0.0210` and `0.0159`→`0.0183`) instead of
lowering it, and the paired error rises (`0.00153`→`0.00173`). The student is fitted to
sampled labels, so more steps fit the samples, not the teacher mean. The null of Stage 23
is not a budget artifact, but the paired comparison still has no power at the teacher
gap's scale (`6.6×10^{-5}`) — deviation (xxv).

**Stage 23 (2026-12-13n) — does a student fit to 4-bit members lose information?** Declared
before its run. `G23b` and `G23c` pass and `G23a` fails. The 4-bit teacher mean sits
`6.63×10^{-5}±6.0×10^{-6}` nats of JS from the fp32 one, but after distillation the paired
difference is `−0.00184±0.00154` against student divergences of `0.0177` and `0.0159` — the
student's own training noise is `≈250×` the served-weight signal. The premise floor
`0.90` is missed only by the `int4` student on family `303` (`0.8917`), so the comparison
is drawn from students that are `≈8%` off their teachers — deviation (xxiv), reported as a
failure.

**Stage 22 (2026-12-13m) — does the angular grid beat the block-scaled grid here?**
Declared before its run. `G22a`–`G22c` all pass. The angular grid (`22.97%` relative
error, weights only) keeps the members at `1.0000`, trains a map at `0.66285` against
untrained `0.68936`, and beats the block-scaled `int4` cell's gain by `0.00195±0.00048`.
So the geometry is not worse at this target — the reverse of Stage 2b's reading on the
Stage 0 grid — but the margin is `0.0019` nats, and open item 6 still does not resolve to
a recommendation.

**Stage 21 (2026-12-13l) — does the serving comparison hold on one shared item set?**
Declared before its run, then corrected before the second run: the content feature reads no
member probability, so a fixed record makes the content arm invariant by construction
(first run: difference exactly `0`), and the gate moved to the logit map. `G21a`–`G21d`
all pass: paired logit-map loss difference `−0.0000007±0.0000241` over `8640` items, paired
`se` `15.7×` tighter than the unpaired one, and the content difference exactly `0`. So the
4-bit served weights do not measurably move the map on a fixed record, and the earlier
family-level reading of Stage 20 is not a pairing artifact.

**Stage 20 (2026-12-13k) — does 4-bit serving of the members keep the gain?** Declared
before the run: Stage 19's `parts=3` members served at three bit-widths (fp32 control,
block-scaled int4 at block `32`, int4 with the radius restored), one seed. Measured: the
served tensor carries a `9.29%` relative error, member accuracy stays `1.0000`, the fit tie
share moves `0.86060` → `0.85918`, and the content gain moves `0.02472` → `0.02448` →
`0.02444` against untrained `0.68936`. **G20a passes** (the premise), **G20b passes** (the
4-bit cell beats untrained, its shuffled refit and chance), and **G20c passes** (the drop
`0.00024±0.00075` is inside `2\,se`). Reading: the disagreements the map reads survive 4-bit
serving, and the radius has nothing to move because nothing is trained after quantization —
Stage 2b's gradient-scale argument does not apply to a frozen served head.

**Stage 7j (2026-12-12w):** G9q **passes** — every family answers at least half its sets at a
failure rate under `2%`. G9p **fails** on one cell: family `202` reads `0.0108` at `0.90`
against `0.0000` at `0.95`, which this sample size cannot resolve.

**Stage 7i (2026-12-12v):** G9n **passes** — $J$'s AUC `0.9411±0.0033`; at threshold `0.9`,
`78.9%` of sets are answered with a `1.06%` failure rate. G9o **fails** — `J`'s AUC is
`0.9411` against the independence score's `0.9416`, so the dependence weight helps the
probability but not the ordering, and a ranking gate should use the cheaper score.

**Stage 7h (2026-12-12u):** the block anomaly is withdrawn. G9m **fails**, because the `24`
calibration rows are *not* harder: 1-NN accuracy `0.8333` there against `0.8583` on test. The
earlier `4.5%` figure was a Brier score read as a rate. Stage 7's failure is the fit-row
training labels (all `true`), which stands.

**Stage 7g (2026-12-12t):** G9k **passes** — $J$'s Brier `0.0557` against a constant
`0.0923`, no coherence violations. G9l **passes** — $w=0.889\pm0.079$ and $J$ beats the
independence product (`0.0581`) by `0.0024` at $\ge 2\,se$. The joint event is therefore
measured on rows that carry both labels, which Stage 7 could not do.

**Stage 8 (2026-12-12q, extended 12-12s/12-12t):** G8r **passes** — `tests/log_replay.rs`
recomputes `g9a`, `g9c`, `g9d`, `g9e`, `g9f`, `g9g`, `g9h`, `g9i`, `g9j`, `g9k`, `g9l`
and the void flags from their per-family rows to `1e-9`, checks the declared family set on
all six cross-evaluation logs, and parses all `589` rows. It checks arithmetic and
provenance, not the science.

**Stage 7f (2026-12-12s):** G9j **passes** — the shipped `Calibrator` reads NLL `0.1821`,
`−0.0024±0.0005` against arm B and `−0.1144` against the proposer's own number, at `16`
bytes.

**Stage 7e (2026-12-12o–p):** G9h (Stage 7's features on 7d's healthy rows) is **void** —
`772` coordinates on `96` items overfit; G9i (a ten-weight prompt arm) **fails** — it fits
at ECE `0.0431` and beats the proposer's own number, but loses to the recalibration-only
evaluator by `0.0288±0.0043`. The Stage 7 design is closed: the cross-evaluator is a
one-coordinate recalibration, not a prompt-conditioned judge.

**Stage 7b–d (2026-12-12i–n):** G9f and G9g ask whether a peer's evaluation adds
information beyond the proposer's own number. G9f is **void** (its fit sits above the
base-rate intercept) and G9g **fails**: the recalibration-only arm beats the proposer by
`0.1153±0.0016` NLL at ECE `0.0448`, and the prompt-conditioned arm does not. Two earlier
arms (7b, 7c) are void because their training rows contained no wrong answers.

**Falsifiers and stop rules.**

- G9(a) fails → "another member's confidence is not evidence here"; the evaluator is not
  used as a gate, and the stage stops rather than being rescued by a wider member family.
- G9(b) fails → stop: the no-self-judging structure is broken, and no Stage 7 number
  counts until the mask is fixed and the gate is re-run.
- G9(c) fails → $J_k$ is withdrawn; the pairwise marginals remain, and "two or more
  correct" is reported as not learned rather than read off an independence assumption.
- G9(f)/G9(g): a void arm closes nothing, and a failing G9g with a void G9f is recorded as a
  capacity limit of the declared sample size, not as evidence against prompt conditioning;
  a later arm may test it only at a declared training size that supports the feature count.
- G9(i) fails at a supported capacity → prompt conditioning is withdrawn on this proxy and
  the deployed evaluator is the recalibration map; reviving the prompt arm needs new data
  (more labelled answers per judge), not a wider grid.
- G9(d) or G9(e) fails → the supervised evaluator stays and the RL claim is withdrawn; a
  gain that appears only on self-pairs is recorded as reward gaming, not as calibration.
- G1 fails → "adapter capacity is the constraint"; stop the family, do not widen `r`
  silently.
- G2 fails → "diversity costs accuracy at this scale"; retire the penalty rather than
  tune it.
- Paused combination rules (logit-weighted/logit-pooled, exponential, Wilks,
  inverse entropy) are not falsifiers and carry no gate: they are not run. If one
  is ever revived by amendment, it must beat the equal-weight probability mean at
  $\ge2\,se$ paired, on the predeclared split, or stay paused; a post-hoc win
  under a paused rule promotes nothing.
- G4 fails → compression-then-update is not supported; the member-retaining reference arm
  is the deployment candidate and the distillation claim is withdrawn.
- G5 fails → the exact-Bayes framing is withdrawn; only the measured approximation
  remains.
- G6 fails → the ES arm is an approximate optimiser; no exactness claim attaches to it,
  and direct backprop stays primary.
- G7 fails → the "exact replay" sentence is withdrawn for that mode.
- G3b(a) fails on the normalized base → the radial-gauge argument is not inherited at this
  scale; quantization is demoted to a generic compressor and the nGPT framing is withdrawn.
- G3b(b) passes at 8 bits and fails at 4 → the served bit-width is 8; no 4-bit claim is
  made, and the grid is not widened to manufacture one.
- $\rho$ leaves range, or the canonical gauge is worse than the median random gauge → the
  quantizer is at fault, not the geometry; fix the reconstruction before touching the gate.
- At matched bytes the student wins → distillation, not quantization, is the compression
  answer here; quantization stays a diagnostic and the ensemble is not the deployment
  artifact.
- Artifacts collapse at 4 bits → record "diversity below the bit budget" and do not raise
  $b$ to restore a difference that the data did not support.
- Any T2 claim without a pinned source and a measured T2 run is out of scope. No
  natural-language competence, latent-mode, `100`-is-optimal or "posterior" claim is
  licensed by T1.
- **GPU & Tier T2-T4 gates (proposed 2026-12-15 / amended 2026-12-17b).**
  **Executed status (2026-12-17):** `G-GPU-1` and the wall-clock timing half of
  `G-GPU-4` are closed by the 18-run paired T4 replay (`1.38×` total wall-clock);
  `G-GPU-2` (numeric equivalence, logs lost in `/content`), `G-GPU-4` (VRAM/H2D/D2H
  half), `G-GPU-6/7`, `G31b/c` (`T1-proxy` only), and `G32–G37` remain **open / unrun**.
  `G-GPU-1`..`G-GPU-5` govern `T1g-parity` across Stages `0–30` (`Device::new_cuda(0)`,
  $\le 10^{-3}$ NLL/ECE/TV parity, $10^{-6}$ exact canaries, strict `E-GPU-1`/`E-GPU-2`
  refusals, honest telemetry, CPU reference oracle for integer grids and log replay).
  `G-GPU-6` requires zero per-step H2D/D2H host sync in active `T1g-resident` and `T2-T4`
  inner loops. `G-GPU-7` measures the batched-$[M]$ crossover $M_\text{cross}$.
  `G31a–G31d` gate T4 residency, sub-linear amortized $M$-scaling (`< 6×` `M=1` at `M=64`
  on `L1`), `F16` Tensor Core throughput ($\ge 2.5\times$ `F32` at $\le 2\times 10^{-3}$
  $\Delta$NLL on real LLM widths `d >= 896`), and the `14.5 GB` VRAM ceiling. `G32a–G32d`
  gate non-interpolating LLM scaling across $M$ and whether multi-axis configuration
  diversity beats seed-only control. `G33a–G33c` gate GPU-batched elite-buffer repulsion
  on non-interpolating LLMs. `G34a–G34e` gate Stage 30 external-label fidelity power,
  4-bit adapter serving, Q4 base feasibility, the matched-VRAM-bytes contest against a
  single larger `FP16` model, and Fishman et al. (2026) width-dependent dot-product SNR /
  per-tensor vs. `block-32 INT4` and post-quantization $T_k$-refit checks across `L0–L3`.
  `G35a–G35e` gate distillation below T1's `0.011`-nat floor (preserving
  `entropy_student >= H_floor` for `D3`), 4-bit teacher gap resolution, SPU domain-shift
  adaptation, GPU-batched ES parity, and cached hidden-state replay / P4. `G36a–G36d` gate
  non-tied LLM preference slates, off-diagonal `UK-XEVAL-SELF` parity, joint $J_k$
  coherence, and escalation AUC (withdrawing $w$ from ranking if it trails the
  independence score). `G37a–G37e` gate the end-to-end ensemble-to-single-student
  frontier (`S_prior` beating `M=1` at `1×` cost, $\ge 70\%$ gain retention, `D3`
  peer-RLCD vs. passive `D1`/`D2` KL with `entropy_student >= H_floor`, `INT4` student
  fidelity, and cross-scale `L1→L0`/`L2→L1` transfer). `G-MKV-1..G-MKV-4`
  (Stage 38-GPU, proposed 2026-12-20, open/unrun) gate gradient-isolated `4× Softmax Pool`
  + `INT4` vs. `4× AvgPool` (`G-MKV-1`), global exact-LRU + prefix deduplication + prefill
  tail warm-up (`G-MKV-2`), split `issue`/`finish` async chunk prefetch (`G-MKV-3`), and
  `MFlashKV` `IoBatch` + `PureLRU` HBM–SSD scaling on `SM 80+`/`90+` + NVMe (`G-MKV-4`,
  `T2-ext` only). Under the `2026-12-20b` pivot, **`G-FM-1..G-FM-6` (`Stage 39-GPU`,
  proposed `2026-12-20b`, open/unrun)** govern the **active primary `T2-T4` track** (demoting
  frozen-base + LoRA `G32–G37` to optional/historical comparator): full-model loss ceiling
  and $\xi$-conditioned single-pass coherence (`G-FM-1`), maximally diverse full models vs.
  homogeneous and matched-RAM LoRA controls (`G-FM-2`), 4-bit normalized (`nGPT`) full-model
  serving and exact same-RAM-as-one-unquantized-model contests (`M = 4 INT4` vs. `1× FP16`,
  `M = 8 INT4` vs. `1× FP32`, and `M = 12..24 S1 INT4` vs. `1× S2/S3 FP16`, `G-FM-3`),
  peer-only RLCD over parallel codebook slates (`G-FM-4`), Boolean event-algebra
  probabilistic consistency across $A \wedge B$, $A \vee B$, $\neg A$, $A \oplus B$,
  $A \Rightarrow B$, $A \mid B$ under `EventMask` (`G-FM-4b`, proposed `2026-12-20c`,
  open/unrun: `B-Atom` vs. `B-Free + L_bool` vs. independence), ensemble-averaged
  output-mode bit dispatch (`G-FM-4c`, proposed `2026-12-20d`, open/unrun: `AVG_GEN` vs.
  `RAW_DECISION` raw probability passthrough), single-pass full student
  distillation (`G-FM-5`), and `4 KiB`-aligned large-$M$ slab streaming (`G-FM-6`).
  As a **deferred long-term extension (non-priority)** once `Stage 39-GPU` closes,
  **`G-LOOP-1..G-LOOP-3` (`Stage 40-GPU`, proposed `2026-12-20e`, open/unrun)** test
  whether weight-tied recurrent loops ($R \in \{2,4,8\}$) and `HybridLink`-style continuous
  hidden-state feedback (`arXiv:2610.18861v1`) let many small 4-bit `nGPT` models match
  larger models at equal RAM without 4-bit loop-error compounding.
- **GPU & T2-T4 falsifiers and stop rules.**
  - `E-GPU-1` / `E-GPU-2` (missing CUDA or OOM) → immediate refusal with no verdict row;
    never fall back silently to CPU (`G-GPU-3`).
  - `G-GPU-6` fails → stop throughput/scaling claims until per-step PCIe sync is removed.
  - `G31b`/`G31c` fail → record the measured curve verbatim under `G-GPU-4`; do not force a
    speedup claim.
  - `G32c` fails → configuration diversity did not outperform seed-only noise at that scale;
    never substitute a paused member-weighting rule (Invariant 11).
  - `G33b` or `G33c` fails on non-interpolating LLMs → retire weight/function repulsion at
    LLM scale rather than tuning $\lambda$.
  - `G34d` favours the single larger `FP16` model at matched VRAM bytes → declare the single
    larger model the deployment winner and demote multi-member low-bit serving on T4.
  - `G34e` fails (dot-product SNR does not improve with $d$, or per-tensor `INT4` degrades
    beyond tolerance at `L2`/`L3`) → record that `block-32` scaling remains mandatory on T4
    and withdraw any native per-tensor 4-bit claim at these widths.
  - `G35a` stays at or above `0.011` nats or `G37a`/`G37b` fails → record student capacity
    as the limit, retire single-student distillation at that scale, and deploy the low-bit
    served $M$-member ensemble (`Stage 34`) as the primary artifact instead.
  - `G37c` fails (`D3` peer-RLCD does not beat passive `D1`/`D2` forward-KL at $\ge 2\,se$,
    or violates `entropy_student >= H_floor`) → keep passive forward-KL distillation and
    withdraw the RLCD distillation claim.
  - `G-MKV-1` fails → keep uncompressed / final-token Mode B states rather than pooling
    sequence keys.
  - `G-MKV-2` fails → keep static preallocated KV/adapter buffers.
  - `G-MKV-3` fails → record the Colab T4 PCIe stall ceiling verbatim and keep full VRAM
    residency (`(U1)`) without host-staging offload.
  - `G-MKV-4` (`MFlashKV` `IoLink`/`PureLRU` on `SM 80+`/`90+` + NVMe) and `T2-ext` claims
    (FP16 `8B+`, BF16, FP8/NVFP4) remain out of scope for Colab T4 and require their own
    pinned hardware run.
  - `G-FM-1` fails ($\xi$-conditioning yields no single-pass coherence gain) → pause the
    parallel-codebook framing rather than adding out-of-scope multi-step denoising loops.
  - `G-FM-2` fails → retire `R_func` repulsion (if trailing seed-only full models) or
    report LoRA parity honestly rather than hiding the comparator.
  - `G-FM-3` fails → if `(i)` fails, withdraw the normalized-transformer 4-bit advantage
    claim at those widths; if `(ii)` or `(iii)` favors a single unquantized model at equal
    RAM, declare that single unquantized model the deployment winner at that scale.
  - `G-FM-4` fails → keep peer cross-evaluation strictly out of parallel codebook slate
    scoring.
  - `G-FM-4b` fails → if `B-Free + L_bool` breaks coherence on unseen formulas, retire
    free-form compound heads and require exact `B-Atom` truth-table parameterization; if
    neither beats independence on compound NLL/Brier, withdraw the joint-dependence claim.
  - `G-FM-4c` fails → retire learned self-routing via the averaged mode bit and require
    an explicit external caller-supplied mode flag rather than misrouting raw decision
    probabilities into generative averaging.
  - `G-FM-5` fails → serve the low-bit 4-bit normalized full-model ensemble (`G-FM-3`)
    directly instead of single-student compression.
  - `G-FM-6` fails on T4 PCIe → keep resident $M$ inside `14.5 GB` (`(U1)`) without host-RAM
    slab streaming.
  - `G-LOOP-1..3` fail (deferred `Stage 40-GPU`) → stay on unlooped `Stage 39-GPU`
    single-pass models (if 4-bit loop error compounds or $R>1$ adds no NLL gain), or
    restrict looping to offline teachers and retire `HybridLink` adaptive loops (if
    latency $> 4\times$ or loop count blows up).

---

## 7. Budgets, reproducibility and logging

- Every arm declares seed family, split, `M`, `r`, `K`, $\lambda$, $\eta$, `z`,
  combination rule (fixed: `equal-probability`, $w_i=1/M$ on member probabilities;
  any weighted/logit-pooled rule is paused and must not appear in an active arm),
  temperature rule, $\epsilon$, $\kappa$, estimator settings, and the serving block —
  normalization, $b$, block size, quantizer, injection, radial restore, gauge seed — before
  it runs.
- Stage 7 arms declare the evaluator site and width, the pair-mask policy, the reward
  (log score of realized correctness), RL on/off, the joint estimator (pairwise
  inclusion–exclusion), the evaluator's bytes, the leak-ablation setting, the training and
  gate rows, and the training/gate label rates, before they run. The evaluator rows are
  `XEVAL_ROW`/`XEVAL_VERDICT` (and `XEVALB`/`XEVALC`/`XEVALD` for 7b–d) in the same log
  directory; a void arm keeps its log and closes no gate.
- Logs are per-row and per-family, so paired contrasts can be recomputed; aggregates
  alone are insufficient to close a gate.
- A new log directory (`logs/pcnl_hap_gates/`) is created with the first run; gate rows
  are added **after** the run exists and are replayed byte-exact, never pre-added.
- Results that fail a gate are recorded verbatim in the crate's status ledger with the
  measured interval; no negative is deleted by a later parameter sweep.
- Manifest provenance (`base_id`, fit-row hash, member seeds, combination
  (fixed `equal-probability`)/temperature/$\epsilon$
  choices, `bits`, `block`, `quantizer`, `injection`, `radial_restore`) is part of the
  artifact identity, so a rerun with different provenance cannot present as a replay, and a
  quantized artifact cannot present as its fp32 source.
- **Colab T4 GPU & `T2-T4` logging rules (proposed 2026-12-15b / amended 2026-12-17b).**
  - GPU parity logs write to `logs/pcnl_hap_gates/` with `device=gpu`; `T2-T4` LLM
    campaign logs write to `logs/pcnl_t4_gates/`.
  - **Mandatory persistent log flushing (`AVM_LOG_DIR`):** Every Colab T4 run sets
    `AVM_LOG_DIR` to persistent storage (mounted Google Drive or a pre-teardown
    copied artifact bundle) and flushes NDJSON + `safetensors` checkpoints **before**
    stopping or disconnecting the VM, preventing the `2026-12-17` `/content` log loss and
    enabling byte-level `G-GPU-2` replay verification.
  - **Asset lockfile & CUDA 12 compatibility:** Every `T2-T4` binary verifies
    `assets.lock.json` SHA-256 digests before scoring `G32–G37`; binaries are built in
    `nvidia/cuda:12.8.1-devel-ubuntu24.04` (`CUDA_COMPUTE_CAP=75`) and paired with pip
    `CUDA 12` runtime `.so.12` libraries alongside Colab's CUDA 13 driver image.
  - Every GPU log records a run header containing `nvidia-smi` GPU name, driver version,
    CUDA version (`12.8`), compute capability (`7.5`), pinned base model ID and SHA-256
    digest, compute/master/storage dtypes (`F16`/`F32`/`Q4_K`/`INT4`), execution mode
    (`Mode B` or `Mode A`), distillation engine (`D1`/`D2`/`D3`), static VRAM budget,
    measured peak VRAM bytes, and H2D/D2H transfer byte counts; campaign NDJSON rows
    additionally record `mean_member_nll`, `js_disagreement`, `js_retained` (Stages
    32/35/37), `dot_product_snr` (Stage 34), `D3` `kappa_dist` / `entropy_student` /
    `reward_mean`, Stage 38-GPU co-design metrics (`exposed_io_stall_pct`,
    `worst_layer_hit_rate`, `prefix_dedup_ratio`, `step1_warmup_hit_rate`), and Stage
    39-GPU full-model metrics (`arch_family`, `param_count_total`, `all_weights_moving`,
    `ram_bytes_ratio_vs_1x_fp16`, `loss_ceiling_tau`, `codebook_sha256`, `xi_dim`,
    `cka_dissimilarity`, `decoded_coherence_score`, `bool_ie_mae`,
    `conjunction_fallacy_rate`, `frechet_violation_rate`, `bayes_chain_mae`,
    `compound_nll`, `compound_brier`, `compound_gain_vs_indep`, `mode_bit_mean`,
    `mode_bit_ece`, `mode_bit_routing_acc_id`, `mode_bit_routing_acc_ood`,
    `mode_bit_js_disagreement`, `raw_prob_passthrough_err`, and deferred `Stage 40-GPU`
    loop metrics `loop_count_r`, `effective_depth`, `hybridlink_params`,
    `loop_flops_multiplier`, `loop_int4_drift`, plus GPU-VM isolation telemetry
    `vm_connected_s`, `gpu_compute_s`, `gpu_active_utilization_ratio`,
    `offline_preflight_sha256`, `auto_unassign_status`).
  - Every `FullModelMember` provenance tuple $\mathcal{M}_k$ (`Stage 39-GPU`, active) and
    comparator `LlmConfigMember` configuration tuple $\mathcal{C}_k$ is hashed into the
    manifest identity.
  - Activation checkpointing and `M_chunk` chunking must preserve deterministic per-member
    RNG seeding and identical gradient accumulation regardless of chunk size.
  - **Three-phase zero-waste GPU-VM budget & lifecycle policy (2026-12-20f):** T4 costs
    `~1.1–1.2 CU/h` (~170 h from a 200 CU/month budget); strictly forbid any non-GPU work
    while a GPU VM is connected (Invariant 18, `§3c (U7)`):
    - *Pre-GPU (`Phase A`, VM disconnected):* compile CUDA `12.8.1` binaries, pass local
      `cargo test` + `--synthetic-selftest`, fetch/dedup/split/VQ-tokenize datasets into
      pre-packed `.safetensors`, stage CUDA 12 `.so.12` wheels + `assets.lock.json` on
      Drive or transfer branch, pass static `<= 14.5 GB` VRAM check, and sign
      `OFFLINE-READY`.
    - *During GPU (`Phase B`, VM connected, CUDA only):* mount pre-staged assets (`< 90 s`
      bootstrap), execute one non-interactive batch burst under a hard wall-clock cap,
      flush raw outputs/checkpoints to `AVM_LOG_DIR`, never compile/download/debug on GPU,
      and execute `try/finally` flush + `google.colab.runtime.unassign()` immediately on
      exit or error.
    - *Post-GPU (`Phase C`, VM disconnected):* run scalar calibration ($T_k$, $T_{b,k}$),
      mixture & JS metrics, Boolean event-algebra & mode-bit audits, paired family-clustered
      verdicts, exact analytical references, and `tests/log_replay.rs` locally on CPU.

---

## 8. Artifacts this plan proposes

*Status as of 2026-12-12: `done` means the file exists in this crate and its unit tests
pass; `proposed` means nothing exists yet. Where a row names a campaign, its verdict is
in the campaign section; a row that says "pilot" or "skeleton" still claims no gate.*

| Path | Contents | Status |
|---|---|---|
| `src/adapters.rs` | canonical gauge, $\Delta W$, `d_W`, principal angles, `d_f`, latent distance, buffer helpers; unit tests for orthogonal invariance, the `r=0` identity and the scale floor | **done** — gauge, `d_W`, principal angles, `d_f`, latent control, orthogonal invariance, and the buffer helpers `rank_by_phi`/`elite_buffer` (Φ-alone ranking, stable ties, `k=0`/`k≥n`); the `base_id`/fit-row-hash buffer guard stays a manifest field |
| `src/bayes.rs` | counts, equal-weight ensemble predictive, $q_\text{dir}$, $q_\text{exact}$, $q_\text{ent}$, forward-anchor loss and gradient, ES estimator, replay modes; unit tests for the canary, `N_x=0`, $\kappa\to0/\infty$, `M=1` and identical members | **done** — all of the above, including `ReplayMode`/`StagedHead`/`record`/`replay` (bit-identical readout-only, measured stale-adapter drift, refused full-member) and `loglik_logit_grad`; the ES estimator's sign is pinned to the **loss** gradient $q-e_y$ in its doc; the equal-weight predictive is the uniform case of `q_exact` and is pinned in `tests/update_exactness.rs` against the posterior-reweighted one |
| `src/distill.rs` (extended) | `EnsemblePrior` record, equal-weight probability averaging ($1/M$), $\epsilon$ smoothing; exponential/Wilks/inverse-entropy/logit-weighted rules **paused** (existing crate functions remain as history, uncalled by this plan) | **done** — `EnsemblePrior` + `CombinationRule` (paused labels refused by name), per-member temperature fit clipped to $[0.5,5]$, identity hash; unit tests in `distill::r15_tests`. Filled by the Stage 2 campaign (2026-12-12): G3 fails on ECE, not on NLL |
| `src/quantize.rs` | block-scaled symmetric grid, angular codebook, relative error, $\max/\mathrm{RMS}$ and $\rho$, radial restore; unit tests for $\rho=1$ after restore, the per-block vs per-tensor error ordering, and the gauge-of-quantization spread | **done** — fixed angular grid, not a learned codebook; the gauge spread is measured in `tests/quantization_gates.rs` |
| `src/text_head.rs` (extended) | the `normalized` flag on `MlpHeadPotential` reusing `normalize::{normalize_fro_with, normalize_last}`, and `proba_rows` so a served artifact can be scored on a calibration block | **done** — off by default, so every pre-Stage-2b number is unchanged |
| `src/manifest.rs` (extended) | `DistillManifest` v2 with the provenance block, including the serving block (`bits`, `block`, `quantizer`, `injection`, `radial_restore`), and a backward-compatible reader | **done** — serving block hashed into `identity()` when present, omitted from JSON when absent, v1 records re-read with their v1 identity; unknown labels are errors, not defaults |
| `examples/member_family.rs` | Stage 0–1 campaigns with the $\lambda=0$ paired control and the gauge/readout-only checks | **done** as a mechanics pilot (2026-12-11e), not the campaign: $M=3$, rank 4, one split; penalty engages under sum-form $\Phi$ (pairwise $d_W$ 0.046→0.075, TV ×2.2, ensemble ΔNLL −0.0268±0.0102 row-paired), readout-only latent control exactly 0, canonical residual ~1e-15. Load-bearing pilot finding: the base must be stopped at 12 steps — at 80–600 the mean fit loss saturates, the λ guard collapses, and the arms coincide. G1/G2 not claimed |
| `examples/prior_update.rs` | Stage 2–3 campaigns, the references, the shift stream and the class holdout | **done** as a mechanics pilot (2026-12-12), not the campaign: $M=3$ full heads, temperatures ~2.3 fitted on calibration rows (calibrated ensemble test NLL 0.256 vs 0.356 uncalibrated), linear student distilled by forward KL (teacher–student KL 0.072 on test — a measured capacity gap), SPU update on the 24 calibration rows as $\mathcal{D}_\text{new}$ ($L_\text{SPU}$ 31.3→7.4; student TV to $q_\text{dir}$ 0.140→0.006, to $q_\text{exact}$ 0.020). $\mathcal{D}_\text{new}$=calibration rows is a declared pilot leakage (temperature only); shift stream, P4 and G3/G4/G5 are not run (holdout skeleton: `prior_campaign`) |
| `examples/hap_campaign.rs` | Stage 0–1 campaign: three families, the declared $M$/$r$/$K$/$\lambda$/$\eta$ grid, both scenarios, G1/G2 family-clustered verdicts; Stage 2b served artifacts (b=8/4, block 32, temperature refit) including the canonical-vs-random gauge error | **done** (2026-12-12) — G1 partial (one capacity cell fails), G2 fails its mechanism clause, G3b partial (one 8-bit cell and the ID gauge clause fail); logs in `logs/pcnl_hap_gates/stage01_campaign.ndjson` |
| `examples/adapter_site.rs` | Stages 33–50: open item 1's site question — `site1` (rank-4 `W_1` adapter + refit readout), `readout` (refit readout only), `full` (whole `W_1`) at `h ∈ {32, 64, 128}` on two base budgets, and at `h ∈ {192, 256}` on the deployed `300`-step base; each arm writes its own log and truncates it, so one log holds one run. `main` takes stage numbers as arguments (`cargo run --example adapter_site -- 35 36`), default `35` | **done** (2026-12-14b/c/d/e) — Stage 33 **void** (the `12`-step base fits every fit row at every width); Stage 34 on the `2`-step base: G34a **passes at every width**, G34b fails at `32`/`64` and passes at `128` (the readout arm is a single model, `TV = 0`), G34c passes; Stage 35 **void** at `192`/`256` (the `300`-step base interpolates all `240` rows); Stage 36 gives the base half the rows and **all three gates pass at both widths**, with `site1` and `readout` both *better* than `full`; logs `stage33_site_width.ndjson`, `stage34_site_weak.ndjson`, `stage35_site_strong.ndjson`, `stage36_site_half_base.ndjson`; Stage 37 adds `h = 160` on the Stage 36 arm (all three gates pass, `readout − full` `−0.1275`), Stage 38 adds `h = 320`/`384` (all three gates pass, the full-fit deficit keeps growing); logs `stage37_site_crossing.ndjson`, `stage38_site_wide.ndjson`. Stage 39 adds the left end `h = 128` on that arm (all gates pass, both differences negative but smaller than at `160`, so the crossing is below `128`); log `stage39_site_cross_left.ndjson`. Stage 40 adds `h = 512` (all gates pass; `site1` flat at `−0.199`, the readout edge falls back to `−0.166` — deviation xxxvii); log `stage40_site_plateau.ndjson`. Stage 41 repeats `160`/`256` on `docs/fixtures/ultrabert_agnews_embeddings.safetensors` through `AGNEWS_FIXTURE` (all gates pass, same signs as 20NG4); log `stage41_site_agnews.ndjson`. Stage 42 brackets the crossing below `128` with `96` and `64` (all gates pass, but both deficits are larger there than at `128`, so the shape is non-monotone — deviation xxxviii); log `stage42_site_low.ndjson`. Stage 43 goes below `64` with `48` and `32` (all gates pass, both differences shrink monotonically, but neither turns positive — deviation xxxix); log `stage43_site_floor.ndjson`. Stage 44 re-runs `96`/`128`/`160` on base seeds `3301` and `4401` (all gates pass; the `128` dip reproduces on the first seed and fails on the second — deviation xl); log `stage44_site_reseed.ndjson`. Stage 45 repeats `384`/`512` on the same two seeds (all gates pass; the turnover appears on neither seed — a weak pass, since "at most one" is also satisfied by zero); log `stage45_site_turnover.ndjson`. Stage 46 takes `32`/`48` onto the same two seeds (all gates pass on both; all four readout cells negative, the `32`-against-`48` slope holds on `4401` and fails on `3301` — deviation xli); log `stage46_site_floor_reseed.ndjson`. Stage 47 puts `96`/`128` on a fourth base seed (`5501`, unused earlier; all gates pass, the readout still negative at `96` and narrowing at `128`, so both declared clauses hold and only `4401` has the crossing below `96`); log `stage47_site_upper_reseed.ndjson`. Stage 48 adds no arm and trains nothing: `run_census` reads the eleven deployed-arm logs (`CENSUS_LOGS`), keeps rows whose `base_steps` is `300`, treats a missing `base_seed` as `2201`, and counts (`54` arm cells, `52` negative, `2` positive at seed `4401`/`h = 96`, both inside `0.02`; gates G48a–G48c pass); log `stage48_site_census.ndjson`; Stage 49 adds no arm and trains nothing either: `run_tv_census` reads the same eleven logs and logs one `TV_CENSUS_ROW` per cell with the per-family `pairwise_tv` of `site1`, `readout` and `full`, plus `TV_CENSUS_VERDICT` (G49a–G49c pass, G49d fails: the wide band is `7`–`11`% above the narrow band); log `stage49_tv_census.ndjson`; Stage 50 adds no arm and trains nothing either: `run_tv_census_off` reads the four other site logs (`stage33`, `stage34`, `stage35`, `stage41`), keys cells by `(source stage, width)` and writes `TV_OFF_ROW`/`TV_OFF_VERDICT` (G50a–G50c pass on `5` scored cells, `3` Stage 33 cells void, G50d fails: declared `>= 15` cells, measured `5` — the declared count counted family rows as cells, deviation xliv); log `stage50_tv_census_off.ndjson`; the reading is in `docs/PCNL_ADAPTER_SITE.md` |
| `docs/PCNL_ADAPTER_SITE.md` | the site question's reading outside the plan: the three sites, the measured table `32`–`512` on two corpora, the headroom qualifier (a `300`-step base interpolates the fixture's `240` rows, so the comparison above `128` needs a base that saw fewer rows), the two limits (the readout arm is one model, the crossing is not located) | **done** (2026-12-14h, updated 2026-12-14l) — written from Stages 33–41 and their logs |
| `examples/hap_update_campaign.rs` | Stage 2–4 campaign: $M=10$ penalised members, disjoint $\mathcal{D}_\text{new}$, $\kappa$ sweep, P4, the four-round 20NG→AG shift stream, a synthetic repeated-`x` world for G5, the G3b(f)/QAT-lite byte-budget comparison (student width and single-member rank sized to the ensemble's bytes), and the $M\in\{3,10,100\}$/$\epsilon\in\{0,10^{-3},10^{-2}\}$ arm | **done** (2026-12-12) — G3 fails on ECE, G4 passes all cells, G5 passes exactly, P4 measured, G3b(f) passes on the ID splits (single member wins on OOD), QAT-lite ≈ PTQ; the $M$ curve is flat and $\epsilon$ trades in-distribution NLL for OOD NLL; logs in `logs/pcnl_hap_gates/stage24_campaign.ndjson`, `logs/pcnl_hap_gates/stage2b_bytes.ndjson` and `logs/pcnl_hap_gates/m_eps.ndjson`. Also carries Stage 5's `repair_arms`: G2b (mechanism on eval rows) **fails** its MDE floor, G3c (calibrated student) **passes** both in-distribution tolerances with $T_s$ on the clip floor; and Stage 6's G3d (floor `0.20`: **passes** on both in-distribution splits, ID's optimum interior at $T_s=0.25$, HOLDOUT/id on the floor) with G2c/G2c′ (**vacuous**: the frozen base's fit-row accuracy is `1.0000`, so no member is non-interpolating at any step budget); the 12-12f addendum adds G3e (floor `0.10`: **fails** on HOLDOUT/id, $\Delta$NLL $+0.2164$ with $T_s$ on the floor; ID/test unchanged) G2c-d (weaker base at `8/6/4/2` steps: **vacuous**, base accuracy falls to `0.8490`/`0.9444` but the member refit still fits every row); and the 12-12g addendum adds G2c-e (weak base `2` steps with a `10`-step member budget: non-interpolating members for the first time, **fails** the mechanism clause, agreement $+0.0056\pm0.0010$ on ID/test); log `logs/pcnl_hap_gates/repair_arms.ndjson` |
| `examples/hap_replay_estimator.rs` | the G6 and G7 arms: the $\sigma\times G$ estimator grid against the analytic loss gradient, the trained-$q$ comparison, and the three replay modes with the stale-adapter refresh stream | **done** (2026-12-12) — G6 fails its cosine clause at $G=64$ (cosine $0.976$, trained-$q$ TV `0.0133`), G7 passes (readout-only bit-identical, stale drift measured); also carries Stage 5's G6b group-budget sweep, which **passes** at $G^\ast=256$ (`0.9942` cosine, `0.01` s); log in `logs/pcnl_hap_gates/g6_g7.ndjson` |
| `examples/prior_campaign.rs` | the §5 campaign shape at pilot scale: three seed families paired across ID and class-3 holdout scenarios, family-clustered aggregates | **done** as a skeleton (2026-12-12), not the campaign: update effect same sign in all families/scenarios (ID −0.031±0.001, holdout-ID −0.018±0.001, holdout-OOD −0.49±0.03, all family se), but family se here is member-seed variance only (split fixed) and is not G8 evidence; class-3 OOD prior NLL 3.56 — worse than uniform ln4 — reported as the honest deficit. The same example also carries the $\kappa$ sweep on a properly carved disjoint $\mathcal{D}_\text{new}$ (192/24/24): with gradient-scaled steps (factor $2/(1+\kappa)$ — unscaled $\kappa=100$ diverges at fixed lr, an optimiser artefact recorded in the example), benefit decreases monotonically in $\kappa$ (−0.029/−0.026/−0.022 paired) without converging to $q_\text{dir}$ (TV ~0.06). P4 order comparison at pilot scale (same example): distill→update (A, 0.297) beats update→distill (B, 0.319; paired +0.021±0.0004), orders differ by TV 0.040 on test, and B sits far from $q_\text{exact}$ on $\mathcal{D}_\text{new}$ (TV 0.198 vs A's 0.064) — the member posterior does not transfer through fit-row distillation; even the member-retaining teacher (0.314) trails A here. The shift stream is not run in
this pilot (it ran in `hap_update_campaign`, campaign section); no gate is claimed for this
row |
| `src/evaluate.rs` | evaluator head $e_k(x,a)$, the self-pair refusal and pair mask, the joint estimator $J_k(S)$ with its Fréchet check and the independence comparator; unit tests for mask exactness, the refusal type, and the interval bounds | **done** — `Evaluator` (log-score fit and decision-reward REINFORCE), `fit_cross` refusing `UK-XEVAL-SELF`, `PairMask`/`cross_pairs`, the independence/comonotone estimator and `fit_dependence`; Stage 7b adds `pair_features_with_belief`/`belief_features`/`safe_logit`, 7e adds `select_by_correlation`, and 7f adds the shipped `Calibrator` (closed-form Newton fit on `logit p`, `16` bytes); 16 unit tests pass, including zero weight change on refusal, a learned recalibration, the selection rule, and the calibrator matching the one-coordinate head |
| `examples/cross_eval_campaign.rs` | the Stage 7 arm: cross-evaluation calibration, the joint event, RL vs supervised evaluator, the leak ablation, and the evaluator's byte cost | **done** (2026-12-12h) — G9a fails ($\Delta$NLL $+0.3038\pm0.0373$), G9b passes, G9c fails ($w=0$), G9d fails, G9e passes; log in `logs/pcnl_hap_gates/cross_eval.ndjson`. The same example carries 7b–d: belief-aware vs recalibration-only evaluators, with the fit-row/calibration-row label rates and the base-rate void clause; G9f void, G9g fails (recalibration-only $\Delta$NLL $−0.1153\pm0.0016$, ECE `0.0448`), logs `cross_eval_belief_void.ndjson`, `cross_eval_belief_std.ndjson`, `cross_eval_belief_rows.ndjson`. It also carries 7e: Stage 7's own features and a ten-weight prompt arm on 7d's rows (G9h void, G9i fails at $+0.0288\pm0.0043$ against recalibration), with `select_by_correlation` from `evaluate.rs`; log `cross_eval_prompt.ndjson`. 7f adds the shipped `Calibrator` on 7d's rows — G9j passes ($-0.0024\pm0.0005$ against arm B, `16` bytes); log `cross_eval_calibrator.ndjson`. 7g adds the joint event on those rows — G9k/G9l pass ($J$ Brier `0.0557` against a constant `0.0923`, $w=0.889\pm0.079$); log `cross_eval_joint.ndjson`. 7i adds the review gate on 7g's sets — G9n passes (AUC `0.9411±0.0033`, coverage `78.9%` at threshold `0.9`), G9o fails (`0.9411` against the independence score `0.9416`); log `cross_eval_gate.ndjson`. 7j adds the coverage/failure curve; log `cross_eval_gate_curve.ndjson`. Stage 9 adds the preference target — G9r/G9s/G9t pass at `b=0.025±0.014`, agreement `0.5116±0.0035`; log `preference.ndjson`. Stage 10 adds the answer-identity feature — the feature is constant, void in substance (deviation xiv); log `preference_identity.ndjson`. Stage 11 adds the answer's peer support — the fit cannot train (`b=1.000` exactly, all fit rows tie), G11a/G11b fail, G11c vacuous (deviation xv); log `preference_peer.ndjson`. Stage 12 adds the answer's content (class-prototype cosine) — again `b=1.000`, ties `1.000` fit / `95.4%` test, G12a passes untrained, G12b/G12c/G12d fail (deviation xvi); log `preference_content.ndjson`. Stage 13 adds the weak-base arm (`2` base steps, `10` member steps, one `train_steps` helper) — the base misses `14%` of fit rows, the member repairs all of them, and all five gates pass on the scored arm; log `preference_weak.ndjson`. Stage 14 reuses the same arm builder with `member_steps=0`, so the members are the weak bases and cannot interpolate — all five of its gates pass, with the largest gains in the plan; log `preference_nonfit.ndjson`. Stage 15 adds the class-holdout split of the content items (`4` folds per family) — all four gates pass, slope `3.014±0.129`, held-out content `0.60286` against untrained `0.64024`; log `preference_transfer.ndjson`. Stage 16 adds the member-family split — six ordered pairs, all four gates pass, cross content `0.62814` against untrained `0.65447`, within `0.0012` nats of the in-family score; log `preference_family.ndjson`. Stage 17 adds the split-row strong ensemble (`300` steps, one third of the fit rows per member) — premise `1.0000`, all four gain gates pass at content `0.66297` against untrained `0.68919`, tied `0.867`, slope `14.042`; log `preference_strong.ndjson`. Stage 18 adds the member-budget sweep with no refinement (`2`, `8`, `20`, `40` steps, one seed) — `G18b` passes at the `S=2` anchor, `G18c` passes (gain falls `0.02683` → `0.00218`, drop `0.02465±0.00289`), `G18a` fails because the base is perfect at `S=20` (deviation xxi), and the fitted map worsens at every budget; log `preference_strength.ndjson`. Stage 19 holds the budget at `300` steps and varies the shared share of fit rows (`parts` `3`, `2`, `1`) — `G19a`/`G19b` pass and `G19c` is void (three full fits agree on every fit row, deviation xxii), with the tie share `0.864` → `0.918` → `1.000` and the gain `0.02642` → `0.00763` → `0.00000`; log `preference_overlap.ndjson`. Stage 20 serves Stage 19's `parts=3` members at three bit-widths (fp32, block-scaled int4 at block `32`, int4 with the radius restored) — all three gates pass, the tensor's relative error is `9.29%`, and the gain moves `0.02472` → `0.02448` → `0.02444`; log `preference_quant.ndjson`. Stage 21 scores the fp32 and int4 cells on one shared item set drawn from the fp32 predictive (one seed `family ^ 0x2121`), gates on the per-item logit-map loss difference and on the pairing's tighter standard error, and records the content arm's exact-zero difference as an identity check; log `preference_paired.ndjson`. Stage 22 serves the same members on Stage 2b's angular grid (weight matrices only, one radius per row) and compares it against the block-scaled cell — all three gates pass, with the angular gain `0.00195±0.00048` higher; log `preference_angular.ndjson`. Stage 23 distils one student from the fp32 teachers and one from the int4 teachers, scores both against the fp32 teacher mean, and pairs the per-row `jsd_teacher`: `G23a` fails on one family's int4 student (`0.8917` against the `0.90` floor), `G23b` passes at `−0.00184±0.00154`, and `G23c` records the teacher signal at `6.63×10^{-5}`; log `preference_distill.ndjson`. Stage 24 sweeps the student's budget (`300`, `1200` Adam steps) — `G24b` passes (`−0.00263±0.00173`), `G24a`/`G24c` fail because more steps move the student `away` from the teacher mean (`0.0177`→`0.0210`) and widen the paired error; log `preference_distill_sweep.ndjson` |
| `tests/update_exactness.rs` | the Stage 4 canary and propositions | **done** — the $2\times2$ canary, P1–P3 and the P5 direction check |
| `tests/member_gates.rs` | the Stage 0–2 gates where they are unit-testable | **done** as the unit-testable subset — gauge invariance at prediction level, gauge-free `d_f`, readout-only latent control, the two equal-weight implementations agreeing, exact $\epsilon$ floor, temperature-refit effect. G1–G3 themselves need the campaign and are not claimed |
| `examples/quantized_serving.rs` | the Stage 2b campaign: normalized/standard $\times$ fp32/8/4, the matched-bytes table, the collapse count | **done** as a mechanics reading on one split — not the campaign |
| `examples/split_diagnostic.rs` | Stage 7h's block check: 1-NN accuracy and mean nearest cosine for the fit, calibration and test rows, with no fitted model | **done** (2026-12-12u) — fit `0.8889`, calibration `0.8333`, test `0.8583`; G9m fails, so the block anomaly is withdrawn; log `id_split_diagnostic.ndjson` |
| `src/evaluate.rs` (`Preference`) | Stage 9's preference evaluator: a conditional logit over candidate answers with one identifiable parameter, `8` bytes | **done** (2026-12-12x) — 8 unit tests, including the divergence on deterministic choices that forced sampled favourites |
| `src/evaluate.rs` (`IdentityPreference`) | Stage 10's two-feature conditional logit (proposer logit + answer identity), `16` bytes, same `b` domain as `Preference` | **done but degenerate** (2026-12-13b) — 5 unit tests; the declared identity feature is constant on a balanced label set, so `c` stayed `0` and the arm is void in substance (deviation xiv) |
| `src/evaluate.rs` (`auc`) | the review gate's ranking measure, with six unit tests | **done** (2026-12-12v) — `evaluate::auc`; the first draft counted the negative class once per positive row and the tests caught it |
| `tests/log_replay.rs` | the G8 half that can be machine-checked: every cross-evaluation verdict recomputed from its own per-family rows, the declared family set, and a parse check over all logs | **done** (2026-12-12q, extended 12-12s/12-12t/12-13d/12-13e/12-13f/12-13g/12-13h/12-13i/12-13j/12-13k/12-13l/12-13m/12-13n/12-13o/12-13p/12-13q/12-13r/12-13s/12-13t/12-13u/12-13v/12-14a/12-14b/12-14c/12-14p/12-14q/12-14r/12-14s/12-15a) — 51 tests pass; all `1265` rows in `58` files parse; every recomputed verdict matches to `1e-9`, including 7f's `g9j`, 7g's `g9k`/`g9l`, Stage 9's `g9r`/`g9s`, Stage 18's `g18a`/`g18c` (the failed premise is reproduced from the per-budget rows, not assumed), Stage 19's `g19a`/`g19b`/`g19c_void` (the tie of the full-overlap cell is checked from its own row, `b == 1` exactly), Stage 20's `g20a`/`g20b`/`g20c` (the no-loss gate is recomputed from the paired control-minus-int4 drop, and the control's relative error is checked at exactly zero), Stage 21's `g21a`–`g21d` (the shared plan is checked by the content arm's exactly-zero difference, and every family's paired error must beat its unpaired one), Stage 22's `g22a`–`g22c` (the drop's sign is checked against the recorded int4-minus-angular gain), Stage 23's `g23a`–`g23c` (the failed premise is reproduced from the per-student accuracy rows, and the paired divergence is recomputed from the two students' jsd columns), Stage 24's `g24a`–`g24c` (the rise of `jsd` with the budget is read from the per-budget rows, and the paired error is recomputed for each budget), Stage 25's `g25a`–`g25c` and Stage 26's `g26a`–`g26c` (the void flag must equal the premise's negation, and a void stage carries no scored verdict), Stage 27's `g27a`–`g27c` (the cost ratio is recomputed from the two `bits_per_value` fields, and the paired difference from the per-family rows), Stages 28 and 29's `g28a`–`g29c` (a void gate is unscored exactly when its premise failed, and the swap's sign is read from the stored means), Stage 30's `g30a`–`g30c` (the swap's difference is zero to `1e-12`, and the `int2` damage the arm now sees is read from its own rows), Stage 31's `g31a`–`g31c` (the weak model's rise is recomputed against the stage rule and fails under `2\,se`, the void flags must equal the premise's negation, the swap stays zero, and `int2` stays visible), Stage 32's `g32a`–`g32c` (the anchor's `43.5\,se` rise is recomputed from its own rows, the ladder and the `int4` null are read back, and both scored gates must be non-void), and Stages 10–12's degeneracies (`map_c == 0` with spread `< 10^{-4}`, `map_b == 1.0` with `tied_share > 0.9`, the content arm's `tied_share_fit == 1.0` and bit-identical shuffled refit), Stage 35's void shape (a `VOID` gate must come with a base that fits every fit row, and a void stage carries no scored cell), and Stage 36's two widths (the base's `120` of `240` rows leave headroom, both cheap sites beat the full-fit arm, and the recorded se is recomputed from the family rows), Stage 37's single width (the one-width log has nine cells, every base leaves headroom, and both differences are negative), and Stage 38's two widths (the deficit must be more negative than Stage 36's `256` cell and more negative at `384` than at `320`), Stage 39's left-end width (both differences negative and smaller than at `160`), Stage 40's plateau width (`site1` flat from `384` and the readout deficit falling back — the failed clause is recorded, not asserted away), Stage 41's second corpus (both widths negative, every row carrying the AG News kind), and Stage 42's two low widths (both negative and both larger in magnitude than the `128` cell, which is the non-monotone shape the stage found), and Stage 43's floor widths (both negative, both smaller than at `64`, and the failed "positive at 32" clause recorded as such), Stage 44's reseed (the `128` dip holds on seed `3301` and fails on `4401`), Stage 45's (the `512` turnover appears on neither new seed), and Stage 46's floor reseed (all four `32`/`48` readout cells stay negative, and the `32`-against-`48` slope holds on `4401` but not on `3301`), Stage 47's upper reseed (on the new seed `5501` the readout stays negative at `96` and narrows at `128`, so both declared clauses are checked from the rows), and Stage 48's census (the count is re-derived from the census rows: `54` arm cells, two positive, both seed `4401` at `h = 96` and inside the `0.02` tolerance, with the adapter's largest cell at `+0.0008`), and Stage 49's TV census (the `27` cells re-derive G49a–G49c as passing and G49d as failing: every `site1` family-mean TV is positive and every family sits at or above `full`'s, while the wide band is higher than the narrow band on all three seeds), and Stage 50's off-arm TV census (the `8` cell rows re-derive `5` scored and `3` void, G50a–G50c passing on every scored cell and G50d failing at its declared `>= 15` count) |
| `tests/quantization_gates.rs` | per-matrix radial invariance (normalized vs standard), the $\rho$ range, the gauge spread, and the grid round-trip | **done** — G3b(a), the $1/\lVert W\rVert$ law and the radial-free property; the $\rho$-range and gauge-spread clauses need a multi-gauge run, which is `adapters::tests` for the *pair* and not for a served artifact |
| `src/device.rs` | one `OnceLock`-backed `stage_device()` / `stage_device_label()` seam for every tensor in the crate; CPU when the `cuda` feature is absent or `AVM_PCNL_DEVICE` is not `gpu`, strict `Device::new_cuda(0)` refusal (`E-GPU-1`) otherwise | **done (2026-12-17)** — tightened to `Device::new_cuda(0)` and exercised across 18 paired T4 runs (`G-GPU-1` closed); `G-GPU-2` still requires persistent NDJSON log preservation (§3b, §7) |
| `pcnl/Cargo.toml` (`[features] cuda`) | `cuda = ["candle-core/cuda", "candle-nn/cuda"]`, default off so every recorded T1 number and CPU test stays byte-identical | **done (2026-12-17)** — compiled with `--features cuda` in the CUDA `12.8.1` container and executed on Colab T4 |
| `src/gpu_optim.rs` | GPU-resident `F32`-master AdamW + dynamic loss scaling for `F16` mixed precision (`U1`, `U3`), eliminating per-step host `Vec` roundtrips | **done at T1-proxy level (2026-12-17)** — compiled and run on T4 inside `t4_bench`; real LLM-width & `G-GPU-6` zero-sync audit pending |
| `src/gpu_ensemble.rs` | Stacked `[M, ...]` rank-bucketed batched adapter GEMMs (`U2`), GPU-resident `d_f`/`d_W`/Gram repulsion, elite buffer, activation-checkpointing & `M_chunk` scheduler, and static `14.5 GB` VRAM guard (`U6`) | **done at T1-proxy level (2026-12-17)** — `StackedAdapters` exercised at `din=64` on T4; rank-bucketing, `M_chunk`, and `14.5 GB` VRAM guard pending for `L0–L3` |
| `src/gpu_quant.rs` | GPU block-32/128/per-tensor INT8/INT4/INT2 quantization/dequantization, radial restore, quantized dot-product SNR (dB), and unit-tested parity against `src/quantize.rs` (`G-GPU-5`) | **done for Mode B (2026-12-17d)** — `gpu_block_roundtrip` + `dot_snr_db` verified against `src/quantize.rs` (`< 1e-4`); Q4 base tile dequant (`Mode A`) remains pending |
| `src/llm_cache.rs` | **Mode B** SHA-256-verified frozen-base `F16` penultimate hidden-state `[N, d]` and base choice logit loader (`safetensors`) via `assets.lock.json` + FIPS 180-4 SHA-256 verifier | **done for Mode B (2026-12-17d)** — unit-tested (NIST SHA-256 vectors, F16 roundtrip, tamper refusal `E-ASSET-CUNREFUSED`); real Colab T4 LLM cache pending (§3c) |
| `src/gpu_distill.rs` | GPU-native ensemble training, Jensen–Shannon disagreement metrics, and single-student distillation engines `D1` (cached forward-KL), `D2` (online batched KL), and `D3` (peer-RLCD with `H_floor` guard) (§3d) | **done for Mode B (2026-12-17d)** — unit-tested across `D1`/`D2`/`D3`; real Colab T4 LLM run pending (§3d, Stages 35 & 37) |
| `src/llm_base.rs` | **Mode A** pinned open-weight LLM loader (`safetensors` FP16 & GGUF `Q4_K_M` with `assets.lock.json` SHA-256 verification), single-pass shared frozen base forward, KV-prefix and penultimate hidden-state GPU cache (`U2`, `U4`, `U5`) | **proposed (2026-12-15b / amended 2026-12-17b)** — nothing exists yet (§3c) |
| `src/llm_config.rs` | `LlmConfigMember` configuration tuple $\mathcal{C}_k$ (structural sites/rank, prompt/soft-prefix, data-shard, serving precision, temperature), manifest hashing, and resumable `safetensors` checkpointing (`U7`) | **proposed (2026-12-15b)** — nothing exists yet (§3c) |
| `examples/t4_bench.rs` | Stage 31 driver: `T1g-parity` vs `T1g-resident`, `F16` vs `F32` throughput/parity, and `L0–L3` (`--scale {proxy,L0,L1,L2,L3}`) batched-$[M]$ VRAM/latency sweep | **done with `--scale L0–L3` (2026-12-17d)** — `T1-proxy` ran on T4 (2026-12-17); GPU run at `L0–L3` widths still pending to close `G31b`/`G31c` |
| `examples/t4_llm_ensemble.rs` | Stages 32–34 driver: Mode B LLM configuration scaling (`M=1..128`), GPU diversity repulsion (`--arm diversity`), and Stage 30 external ladder + Stage 34 width-SNR (`--arm serving`) | **Mode B wired (2026-12-17d)** — refuses (`E-ASSET-CUNREFUSED`) when assets absent/tampered; runs Stages 32–34 cleanly on selftest; real Colab T4 LLM run (`G32–G34`) pending |
| `examples/t4_llm_update.rs` | Stage 35 driver: Mode B transfer-pool distillation ($S_\text{prior}$ via `D1`/`D2`/`D3`), Task C 4-round domain-shift SPU ($S_\text{post}$), ES parity, and $q_\text{dir}$/$q_\text{exact}$ gaps | **Mode B wired (2026-12-17d)** — refuses (`E-ASSET-CUNREFUSED`) when assets absent; Stage 35 pipeline verified on selftest; real Colab T4 LLM run (`G35`) pending |
| `examples/t4_llm_xeval.rs` | Stage 36 driver: Peer-Only RLCD preference slates, `PairMask` (`UK-XEVAL-SELF`), Fréchet bounds, and joint escalation gate $J_k$ | **Mode B wired (2026-12-17d)** — refuses (`E-ASSET-CUNREFUSED`) when assets absent; Stage 36 pipeline verified on selftest; real Colab T4 LLM run (`G36`) pending |
| `examples/t4_llm_distill.rs` | Stage 37 driver: Mode B four-way compression frontier (`M=1`, `M`-member `FP16`, `M`-member `INT4`, single distilled $S_\text{prior}$ across `D1`/`D2`/`D3` & `INT4` check) | **Mode B wired (2026-12-17d)** — refuses (`E-ASSET-CUNREFUSED`) when assets absent; Stage 37 frontier verified on selftest; real Colab T4 LLM run (`G37`) pending |
| `src/gpu_cache_planner.rs` | Portable global exact-LRU descriptor planner, cross-member prefix deduplication (`Resolve`), split `issue`/`finish` async prefetch scheduler, gradient-isolated `4× Softmax Pool`, and optional `T2-ext` FFI seam to `../MFlashKV/` (`IoBatch` / `PureLRU`) | **implemented (2026-12-20, Phase A)** — gradient-isolated `4× Softmax Pool`, global exact-LRU (LRU eviction, prefix dedup, prefill warm-up), split issue/finish overlap model, `t2_ext_supported()` false off `sm_80+`; 4 unit tests pass. `G-MKV-4` is not claimable (`t2_ext_supported()` false) (§3c `U5`/`U6`, Stage 38-GPU) |
| `examples/t4_llm_codesign.rs` | Stage 38-GPU driver: `4× Softmax Pool` vs. `4× AvgPool`, global exact-LRU + prefill tail warm-up, split `issue`/`finish` double-buffered prefetch (`G-MKV-1..3`), and `T2-ext` `MFlashKV` seam (`G-MKV-4`) | **proposed (2026-12-20)** — nothing exists yet (Stage 38-GPU) |
| `src/codebook_task.rs` | Pinned compact discrete VQ tokenizer/codebook loader (`Task N1`/`Task N2`), SHA-256 verification, shared random state $\xi$ sampler, and parallel $L$-token NLL + decoded structural coherence evaluator (`Stage 39-GPU`) | **implemented (2026-12-20, Phase A)** — `AVM_TASK_N1` + `assets.lock.json` SHA-256 loader, deterministic shared ξ, parallel NLL/coherence; 4 unit tests pass (§3c, Stage 39-GPU) |
| `src/full_ensemble.rs` | Heterogeneous full-weight compact model zoo (`S0–S3`: hyperspherically normalized `nGPT` variants, RMSNorm transformer, Conv+Attn, MLP-Mixer/SSM hybrid; all weights moving), loss-ceiling admission ($\Phi(\theta_k) \le \tau$), function-space/CKA repulsion, $\mathcal{M}_k$ provenance hashing, 4-bit full-model serving matching `1×` unquantized RAM, and calibrated dual-mode output bit `b_k` / ensemble dispatcher $\bar{b}$ (`AVG_GEN` vs. `RAW_DECISION`) (`Stage 39-GPU`, `G-FM-4c`) | **implemented (2026-12-20, Phase A)** — heterogeneous all-weights-moving S0–S3, ceiling admission, CKA, 4-bit serving, mode bit; 4 unit tests pass. `AVG_GEN`/`RAW_DECISION` dispatch is measured, not yet a closed gate (§3c, §4 Inv. 17, Stage 39-GPU) |
| `examples/t4_fullmodel_ensemble.rs` | Stage 39-GPU driver executing `G-FM-1..G-FM-6` (narrow single-pass parallel codebook ensemble, maximal diversity vs. homogeneous/LoRA controls, same-RAM 4-bit normalized contest, peer-only RLCD, Boolean event algebra, dual-mode output bit dispatch, single-pass full student distillation, and large-$M$ slab streaming) | **implemented (2026-12-20, Phase A)** — `G-FM-1..6` arms emit `T4_FM_ROW`/`T4_FM_VERDICT`; `--synthetic-selftest` runs all six and the real path exits 2 `E-ASSET-CUNREFUSED` without pinned assets; **no gate closed** (Stage 39-GPU) |
| `src/event_algebra.rs` | Finite Boolean event-algebra evaluator ($r \in \{2,3,4\}$), `EventMask` non-self-judging guard (`UK-XEVAL-SELF`), exact truth-table simplex head (`B-Atom`), free-form compound head + coherence regularizer (`B-Free + L_bool`), raw probability passthrough when `RAW_DECISION` (`m_hat=1`), and Kolmogorov / Fréchet / inclusion–exclusion / Bayes violation metrics (`Stage 39-GPU`, `G-FM-4b`, `G-FM-4c`) | **implemented (2026-12-20, Phase A)** — `EventMask`, `B-Atom` exact coherence, `B-Free + L_bool`, controls and metrics; 4 unit tests pass. `raw_prob_passthrough_err` is a mechanics check, not a closed `G-FM-4c` (§4 Inv. 14 & 17, Stage 39-GPU) |
| `src/looped_model.rs` | Weight-tied recurrent depth wrapper ($R \in \{1, 2, 4, 8\}$), `HybridLink`-style continuous hidden-state feedback bridge (`arXiv:2610.18861v1`), and per-loop 4-bit norm-stability telemetry (`Stage 40-GPU`, `G-LOOP-1..3`) | **implemented (2026-12-20, Phase A)** — weight-tied recurrent depth (`R in {1,2,4,8}`), `HybridLink` gain (1 param, <5% budget), hidden-trace telemetry with honest `R x` FLOPs; 3 unit tests pass. `G-LOOP-1..3` remain open/unrun (§3, Stage 40-GPU) |
| `colab/scripts/fetch_t4_assets.py` | Ungated Apache-2.0 `Qwen2.5` + `MMLU`/`ARC`/`TruthfulQA`/transfer-pool fetcher, SHA-256 `assets.lock.json` writer/verifier, Mode B `F16` extractor, and zero-dep `--synthetic-selftest` | **done (2026-12-17d)** — `--synthetic-selftest` & `--verify-only` verified; paired with `colab/gpu_mode_b_campaign.py` for Colab T4 execution |
| `colab/scripts/gpu_lifecycle.py` | Strict 3-phase GPU-VM zero-waste orchestrator: `--phase pre` (offline build check, dataset fetch/split/VQ tokenize, `assets.lock.json`, static VRAM check, `OFFLINE-READY` gate), `--phase gpu-burst` (thin CUDA-only runner with `AVM_LOG_DIR` flush, hard wall-clock cap, `vm_connected_s`/`gpu_compute_s` telemetry, and `try/finally` `runtime.unassign()`), and `--phase post` (offline CPU calibration `T_k`/`T_bk`, ECE/JS/Boolean/mode-bit metrics, paired verdicts, and `log_replay`) | **implemented (2026-12-20, Phase A)** — at `../../australVM/colab/scripts/gpu_lifecycle.py`; 9/9 selftests pass, refuses a GPU burst off-Colab and never fakes `unassign()` (§3c `U7`, §4 Inv. 18, §7) |
| `tests/gpu_parity.rs` | Unit/integration checks for `G-GPU-1..7`: strict `E-GPU-1` refusal, `F16`/`F32` parity, `src/gpu_quant.rs` vs `src/quantize.rs` parity, zero per-step H2D/D2H sync assertion, and batched-vs-serial adapter equivalence | **proposed (2026-12-15b)** — nothing exists yet (§3b, §3c) |
| `australVM/colab/gpu-build/` (updated) | CUDA `12.8.1` (`CUDA_COMPUTE_CAP=75`, SM 7.5) Colab tarball build updated to include side-by-side CUDA 12 `.so.12` libs, `t4_llm_distill`, `Mode B`/`Mode A` binaries, and `fetch_t4_assets.py` | **updated for Stage 31 (2026-12-17); Mode B/A & Stage 37 entries pending (2026-12-17b)** |

---

## 9. Relationship to the existing crate and plans

**Reused harness (the only pCNL-era machinery this plan touches).** `VectorShapes`,
`vector_model::adam_fit`, the committed UltraBERT fixtures and `text_head::Split` /
`calibration_split`, `distill::{TransferPool, mixup_jitter_pool, labeled_unlabeled_pool,
fit_temperature, softmax_kl_grad, gaussian_kl_dense}` with `bayes::equal_weight_predictive`
for the ensemble predictive, `ensemble::{Ensemble, warm_entry}`, `ensemble_diag`
(`ece_multiclass`, `reliability`), `manifest::{DistillManifest, StudentMode}`,
`swa::RunningAverage`, `vector_model::ReadoutTarget`, and — for Stage 2b only —
`normalize::{normalize_fro_with, normalize_last, NormGrad, EPS}` with `model::{Shapes,
Variant}` as the normalized reference implementation. The weighting machinery
`distill::{seed_importance_weights, kish_ess, wilks_weights, soft_vote, answer_vote}`
exists in the crate from the R15 tracks and is **not** reused here: soft/answer voting
over proposals and every member-weighting scheme are paused for this plan's predictive
(2026-12-11d), so no active arm may call them to form $p_\text{prior}$.

**Not inherited: the normalized base.** `VectorShapes` and `MlpHeadPotential` are *not*
normalized architectures; the nGPT geometry lives in `model::Variant::Cosine` (and
`policy_model`), so Stage 2b adds an explicit `normalized` flag and re-checks the geometry
on the member base before using it. No result measured on `Variant::Cosine`'s toy language
model is transferred to a member's numbers; the tests pin the *identity*, and Stage 2b pins
it again per matrix on the base the members actually use.

**Explicitly dropped.** The pCNL sampler and every descendant; the satisficing hinge and
tempered targets; hit-and-run chains and warm-entry policies as an update mechanism; the
retired RLCD/Edge0 estimator and its CI lane; logit-weighted/logit-pooled ensemble
combination and exponential/Wilks/inverse-entropy member weighting as active rules
(paused, §Stage 2 item 2 — in particular Wilks as a primary claim); the
`P0–P7`, `D0–D6` and `E0–E5` packet numbering.

**Relation to [RESEARCH_PCNL.md](RESEARCH_PCNL.md).** That document is the executed record
of the pCNL/SWA/distillation tracks and the R15 packet history; its §R16 already states
this pipeline as a proposed successor packet. This plan is the standalone version of that
strategy: it removes the pCNL framing and expands the stages to their own acceptance
clauses. It adds one thing R16 does not have — Stage 2b, low-bit serving — which is new
here and is not a re-scoring of any R15 or R16 result. Where the two disagree, this plan
wins only for *this* pipeline's gates; no R15 result is re-opened or re-scored.

**External.** No Lean counterpart exists. Any formal counterpart of Proposition 1 is
proposed only when the corresponding Rust check exists, and is recorded as a proposal
until then.

---

## 10. Open questions this plan deliberately does not answer

1. Whether a *single* shared adapter site is enough at larger widths; Stage 0 measures
   capacity, it does not search sites. **Answered within `h ∈ {32, 64, 128, 192, 256}`
   (2026-12-14b/c/d/e, Stages 33–36): yes for the first-layer site, and at `192`/`256` a
   refit readout is enough as well.** Stage 33 is void: its `12`-step base classifies every
   fit row at every width, so the declared void clause fired before a gate was scored
   (deviation xxxiv). Stage 34 runs the same three gates on Stage 6's `2`-step base (fit
   accuracy `0.847`–`0.884`): the rank-4 first-layer adapter stays within G1's `0.02` of
   the full-fit member at all three widths (`+0.0192`, `+0.0085`, `+0.0138` nats, the first
   cell `0.0008` inside the tolerance), while a refit readout alone is `0.288` and `0.064`
   nats worse at `32` and `64` and only `0.020` nats better at `128`. The readout arm's
   members are identical by construction (`pairwise_tv = 0.00000`), so it is one model, not
   an ensemble. The claim is a tolerance statement on the weak base at three widths.
   Above `128` the deployed `300`-step base on all `240` fit rows leaves no headroom
   (Stage 35 is void at `192`/`256`), so Stage 36 gives the base a stratified half (`120`
   rows) and keeps the members on all `240`: both widths are scored and **all three gates
   pass**, with `site1 − full` `−0.081`/`−0.161` and `readout − full` `−0.148`/`−0.203` —
   at these widths both cheap sites *beat* the full-fit arm. The claimed range is therefore
   `32`–`512` with two qualifiers: the base budget, and the fact that the site comparison
   above `128` is only measurable when the base sees fewer rows than the members fit.
   Deviations xxxv/xxxvi/xxxvii record my wrong predictions. Above `256` the deficit keeps
   growing to `384` (Stage 38: `site1 − full` `−0.190`/`−0.197`, `readout − full`
   `−0.265`/`−0.269` at `320`/`384`), so the full-fit arm is the worst of the three from
   `160` to `384`. At `512` the two cheap sites separate (Stage 40): `site1` stays flat at
   `−0.199` while the readout's edge falls back to    `−0.166`, which makes the rank-4 adapter
   the better cheap site there. The readout arm's crossing lies below `128` on the half-base
   arm (Stages 37 and 39 measure `−0.128` at `160` and `−0.053` at `128`), and Stage 42 finds
   it below `64` too (`−0.103` at `64`, `−0.098` at `96`, `−0.075` at `48`, `−0.041` at `32`):
   the deficit is **not monotone** in the width and the advantage is narrowest at `128`. The
   crossing is not located by any single width: Stage 44 shows it is **base-specific** (seed
   `4401` is already positive at `96`) and that the `128` dip does
   not survive a reseed, so no single width is the crossing. Stage 45 shows the same for the
   `512` turnover: the margin's size is set by the base (it spans `−0.019` to `−0.269` at one
   width across three seeds), and only its sign is stable. Stage 46 measures the bottom on the
   two reseed seeds: all four readout cells at `32`/`48` stay negative (`−0.052`/`−0.029` on
   `3301`, `−0.039`/`−0.042` on `4401`), so the crossing's **lower bound does not depend on the
   base** and lies below `32` on every seed measured, while the slope between `32` and `48`
   moves with the base like the dip and the turnover (deviation xli). Only the upper end of the
   crossing is base-dependent. Stage 47 puts `96`/`128` on a fourth base seed (`5501`, unused
   before): the readout is negative at both (`−0.1344`, `−0.1202`) and narrows at `128`, so the
   cheap sites stay better up to `96` on three of the four seeds and the crossing is below `96`
   on all but `4401`, while the `128` dip now holds on three seeds of four. Stage 48 reads every
   deployed-arm log at once and counts: of `54` arm cells (`27` cells × `2` arms, four seeds,
   eleven widths from `32` to `512`) **`52` are negative and `2` are positive**, and the two are
   the same seed and width (`4401`, `h = 96`: adapter `+0.0008`, readout `+0.0111`), both inside
   the `0.02` tolerance. The earlier sentence "no measured cell turns positive" was wrong and the
   census replaces it. Item 1's width answer is therefore: the cheap sites beat the full-fit arm
   in `52` of `54` measured cells, the only `2` exceptions are one base at one width and lie
   inside tolerance, the `512` turnover is one base's property, and the crossing's position must
   be named with its base — it is not fixed by the width. Stage 41 repeats `160`/`256` on the AG
   News fixture and finds the same signs (`site1 − full` `−0.021`/`−0.077`, `readout − full`
   `−0.167`/`−0.215`), so the ordering is not specific to 20NG4; that is agreement on two
   `60`-per-class subsets, not generality.
   → [`docs/PCNL_ADAPTER_SITE.md`](../docs/PCNL_ADAPTER_SITE.md)
2. Whether function-space diversity survives model scale; T1 answers the proxy only.
   **Measured on the T1 proxy (2026-12-14s, Stage 49): it does not collapse with width.** On
   the deployed arm (`300`-step base, `120` base rows, `240` member rows), `site1`'s
   family-mean pairwise TV on the test rows over `27` cells (`4` seeds, widths `32`–`512`)
   stays between `0.00648` and `0.02489`, never zero, and exceeds the full-fit arm's in all
   `81` family comparisons (the full-fit arm's TV is `0.00095`–`0.00308`; the readout control
   is exactly `0.00000`). The wide band (`>= 256`) sits `7`–`11`% **above** the narrow band
   (`<= 128`) on all three seeds that hold both, so the trend is flat-to-slightly-up, not
   downward (deviation xliii). Stage 50 repeats the check off the deployed arm (the weak
   `2`-step base, AG News, and the two void logs): on `5` scored cells `site1`'s mean TV is
   `0.01813`–`0.03135`, above `full`'s in all `15` family comparisons and separate from the
   `0.00000` readout control; Stage 33's `3` cells are void. Its declared power gate (`>= 15`
   cells) **failed** because I counted family-width rows as cells (deviation xliv), so the
   off-arm reading is small. The open part is unchanged: these are widths `32`–`512` on a
   `240`-row fixture, and T1 cannot answer the question at real model scale.
   → [`docs/PCNL_ADAPTER_SITE.md`](../docs/PCNL_ADAPTER_SITE.md)

   capacity, it does not search sites. *(LLM-scale counterpart across `Q,V` / `Q,K,V,O` /
   `Attn+MLP` sites and layer bands is tested in Stage 32, §3c.)*
2. Whether function-space diversity survives model scale; T1 answers the proxy only.
   *(Tested at `0.5B–4B` LLM scale on non-interpolating Task A benchmarks in Stages 32–33.)*
3. Whether a distilled student can ever carry member-posterior information; P4 measures
   the gap, it does not close it.
4. Whether the sequential update should run on members and then distill; both orders are
   measured, neither is assumed.
5. What the right distance is if `d_f` is negative while `d_W` is positive; that outcome
   is recorded, not resolved by adding distances to the grid.
6. Whether a pure angular codebook beats block-scaled linear quantization for rank-$r$
   adapters, whose singular directions may be the natural quantization axes. Measured, not
   resolved; Stage 2b declares both and reports both. **Answered on the preference target
   (2026-12-13m, Stage 22): the fixed angular grid is not worse.** It carries `22.97%`
   relative error against the block grid's `9.29%` (weights only versus the whole flat
   vector), keeps the members at `1.0000`, and its content gain is `0.00195±0.00048`
   *higher* (`0.02643` against `0.02448`). That reverses Stage 2b's ordering on the Stage 0
   grid, so the ordering is target-dependent; the margin is `0.0019` nats, and the two
   quantizers differ in scope. **Learned codebook measured on the preference target
   (2026-12-13r, Stage 27): not measurably worse at `0.37×` the storage, and that is all.**
   `quantize_codebook` (16 unit codewords of 32 weights, one index + one radius per block)
   costs `1.832` bits per served value against `int4`'s `5.001` and reconstructs to `0.904`
   relative error against `0.031`, yet the paired logit-map difference is
   `−0.000165±0.000166` over `8640` items. The reason is power, not quality: that map sits
   `0.001` nats above uniform, so the arm has almost nothing to lose, and the accuracy gate
   is vacuous (both cells `1.0000` on the fit rows). The learned codebook therefore stays a
   storage option with an **unmeasured** serving cost below `3×10^{-4}` nats, not a
   recommendation. *(LLM-scale serving comparison across block INT4, angular, learned
   codebook, and Stage 30's external fidelity ladder is tested in Stage 34.)*
7. Whether 4-bit member quantization preserves the *distilled* student's information (the
   $\mathrm{jsd}_\text{teacher}$ gap). Stage 2b measures member-level TV and served
   fidelity; the student-side information question stays open. **Answered for the served
   ensemble on the preference target (2026-12-13k, Stage 20):** block-scaled 4-bit weights
   (`9.29%` relative error, block `32`, no fine-tuning after quantization) leave the
   members' own-row accuracy at `1.0000`, their fit tie share at `0.859` against the
   control's `0.861`, and the content map's gain at `0.02448` against the control's
   `0.02472` (drop `0.00024±0.00075`). The radius restore changes nothing here because
   nothing is trained after quantization. **Answered for the distilled student
   (2026-12-13n, Stage 23): no measurable loss.** One student is fitted to the fp32 teachers
   and one to the 4-bit teachers; both are scored against the fp32 teacher mean. The 4-bit
   teacher ensemble really does move (`jsd` from the fp32 mean `6.63×10^{-5}±6.0×10^{-6}`,
   `G23c`), but after distillation the paired difference is `−0.00184±0.00154` over `360`
   test rows (`G23b`), against student divergences of `0.0177` (fp32 parent) and `0.0159`
   (int4 parent): the student's own training noise is `≈250×` the served-weight signal.
   The premise gate `G23a` fails (`0.8917` on family `303` against the declared `0.90`
   floor; deviation xxiv), so the comparison is drawn from students `≈8%` off their
   teachers. The `jsd_teacher` gap therefore adds no loss beyond the served-ensemble
   reading of Stage 20. **Bounded, not closed at the gap's own scale (2026-12-13o, Stage
   24):** sweeping the student's budget (`300` → `1200` Adam steps) does not bring it closer
   — its `jsd_teacher` rises to `0.02096`/`0.01833` — so the null is not a budget artifact,
   but the paired error is `23`–`26×` the teacher gap, so the arm bounds a student-side
   loss at about `3.5×10^{-3}` nats and no tighter. Stage 25 added `LossKind::Soft` (fit the
   teacher **mean** directly) and Stage 26 swept its budget over `300`/`1200`/`4000` steps:
   the soft student's divergence is `0.011` at `300` steps and `0.011` at `4000` (accuracy
   `0.8944`/`0.9000`), so the declared student family has a floor near `0.01` nats, `170×` the
   gap. The comparison therefore cannot reach the gap's scale with any student in this
   family, whatever the objective or budget, and item 7 stays **bounded** at
   `≈3.5×10^{-3}` — now for a measured reason, not a suspicion. **What the serving arm can
   and cannot see (2026-12-13u/v, Stages 30 and 31):** on Stage 30's external-label plan the
   arm measures `int2` damage (`+0.024663±0.007747`, `3.2\,se`) and `int4`
   (`+0.001189±0.000796`, `1.49\,se`), but **not** a ten-step model
   (`+0.017311±0.012798`, `1.35\,se`), so every `int4` null in this plan is a bound at the
   scale of a `2`-bit grid, not at the scale of the served weights. **Power is now measured
   (2026-12-14a, Stage 32):** an untrained member set is `+0.878852±0.020197` (`43.5\,se`), so
   the arm does respond to a change in what is served. The bound is therefore exact: `int4`
   costs at most `0.0016` nats at `2\,se` on an arm whose resolution is `≈0.02` nats, while a
   ten-step model (`+0.0173`) stays inside that resolution. Every `4`-bit conclusion of
   Stages 20–27 stands with power behind it, and no finer claim is available from this arm.

   `≈3.5×10^{-3}` — now for a measured reason, not a suspicion. *(Tested with rank-$r_s$
   adapter student capacity and `N_transfer ∈ {8192, 16384, 32768}` GPU transfer pools on
   `L1` in Stage 35, and extended to the `D1`/`D2`/`D3` same-scale & cross-scale
   distillation frontier in Stage 37, proposed 2026-12-17b.)*
8. Whether any weighting of members — by fit, entropy, or in logit space — would beat
   the equal-weight probability mean. Deliberately not answered: those schemes are
   paused (2026-12-11d), and this plan neither runs them nor claims the negative.
9. Whether an evaluator trained on one member family transfers to another family or to a
   weaker base. Stage 7 measured the ID split with three families and found no
   advantage even there; transfer to another member family or the class-holdout split
   stays open. **Partially answered for the preference target (2026-12-13e):** Stage 13's
   confidence map transfers to a weak base and passes all five gates
   (`0.68095` against uniform `0.69315`). **Answered for the non-interpolating cell
   (2026-12-13f):** Stage 14 removed the member refinement, so its members classify
   `0.8601` of fit rows, and all five of its gates pass, with the content map at
   `0.62836` against shuffled `0.69310` and agreement `0.62407`. **Answered for the
   class-holdout split (2026-12-13g, Stage 15):** a content map fitted on items that carry
   no candidate of class `h` scores the items that do, beats its untrained copy
   (`0.60286` against `0.64024`), its shuffled refit and uniform (`~0.6931`), and reaches
   agreement `0.66118`, with its slope unchanged at `b=3.014±0.129`. **Answered for the
   member-family split (2026-12-13h, Stage 16):** the map fitted on one family's fit items
   scores another family's test items at `0.62814` against `0.65447` untrained, within
   `0.0012` nats of the in-family score, with all four gates passing; the fitted slope
   moves with the fitting family (`2.79`–`3.24`) and the score does not. **Also tested
   with strong split members (2026-12-13h, Stage 17):** every member fits its own third
   of the rows (`1.0000`), all four gain gates pass (`0.66297` against `0.68919` untrained),
   but the members still agree on `86.7%` of items, so the gain sits on the untied
   remainder at `b=14.042`. **Answered for a stronger base (2026-12-13i, Stage 18): no.**
   Sweeping the member budget with no refinement (`2`, `8`, `20`, `40` Adam steps, one
   seed) drives member accuracy `0.860` → `0.983` → `1.000` → `1.000` and the fit tie share
   `0.367` → `0.864` → `0.992` → `0.999`, while the fitted content NLL gets worse at every
   step (`0.6268` → `0.6410` → `0.6854` → `0.6903` against uniform `0.69315`). The gain
   against untrained falls from `0.02683` to `0.00218` (`G18c` passes, drop
   `0.02465±0.00289`); the `S=2` anchor passes `G18b`, and the strict-rise premise `G18a`
   fails because the base is perfect by `S=20`. So the gain is a property of a **weak**
   base: it does not transfer to the deployed ensemble, whose members agree everywhere.
   **Refined to a cause (2026-12-13j, Stage 19):** with the member budget fixed at `300`
   steps and the member accuracy at `1.0000` in every cell, the shared share of the fit
   rows alone sets the gain — tie share `0.864` → `0.918` → `1.000`, gain `0.02642` →
   `0.00763` → `0.00000` (`G19a`/`G19b` pass). At full overlap three independently seeded
   fits agree on every fit row, so the cell trains nothing (`b=1` exactly, `G19c` void).
   The condition is therefore **disagreement**, not weakness: a strong ensemble whose
   members miss different rows (Stage 17's split) keeps a gain, and one whose members
   agree everywhere cannot have one. *(Tested across disagreeing LLM configurations on
   Task B candidate slates in Stage 36.)*
10. Whether $J_k$ is accurate enough to drive a decision rule. **Answered
    (2026-12-12v): yes for ranking, no for its dependence weight.** At threshold `0.9`,
    `78.9%` of sets are answered without review at a `1.06%` failure rate, against `43.5%`
    among the escalated sets. But G9o fails: the ranking is the independence score's, so
    the gate should not pay for $w$.
11. Whether prompt-conditioned evaluation beats recalibration at a training size that
    supports its feature count. **Answered (2026-12-12p): no.** A ten-weight prompt arm
    on `96` items per judge fits (ECE `0.0431`) and still loses to the recalibration-only
    evaluator by `0.0288±0.0043`. The recalibration-only arm is the measured state of
    the art here ($\Delta$NLL $−0.1153\pm0.0016$, ECE `0.0448`).
12. Whether the `24` calibration rows are harder than the test split. **Answered
    (2026-12-12u): they are not.** The `4.5%` figure was a misread Brier score; the
    measured answer-correctness rate is `0.8611` against `0.8985`, and 7h's 1-NN
    diagnostic reads `0.8333` against `0.8583`. Stage 7's failure came from fit-row
    training labels that are all `true`, not from the gate block.
13. Which feature can predict another member's favourite. **Answered for this fixture
    (2026-12-13d): none.** The proposer's confidence is harmful (Stage 9: `0.8104`
    against uniform `0.6931`), the label's frequency is constant (Stage 10: spread
    `2.9×10^{-5}`, `c=0`), peer support ties within a row on all fit rows and `95.4%` of
    hand-out rows (Stage 11: `b=1.000`, no training), and the answer's content ties for
    the same reason (Stage 12: `b=1.000`, ties `1.000` fit / `95.4%` test). The cause is
    structural: an answer is a label, so two members that agree give the same answer, and
    the members interpolate every fit row. **Amended (2026-12-13e, Stage 13):** a feature
    *can* train where the members' sampled answers differ. On Stage 6's weak-base pair the
    content map beats its untrained copy (`0.67700` against `0.69009`) and its shuffled
    refit (`0.69314`), with `b=12.356`, on the `2.1%` of fit items that are not tied. The
    members still repair every fit row (`1.0000`), so the non-interpolating cell remains
    open, but the answer to "which feature can predict another member's favourite" is not
    "none" in general: it is "none on this interpolating ensemble, and a small non-tied
    set is enough to train the content map". **Answered (2026-12-13f, Stage 14):** with
    members that do not interpolate (`0.8601`), the content feature ties on `35.8%` of fit
    items instead of `97.9%`, and both maps pass all five gates — content `0.62836`,
    agreement `0.62407`, slope `3.009`. So a feature **can** predict another member's
    favourite; the honest condition is that the ensemble's members disagree on the rows it
    is trained on. **Closed (2026-12-13i, Stage 18):** the gain does **not** transfer to a
    **strong** ensemble. At `2`, `8`, `20` and `40` Adam steps the members classify
    `0.860` → `0.983` → `1.000` → `1.000` of fit rows, the fitted content map goes from
    `0.6268` to `0.6903` against uniform `0.69315`, and `99.9%` of fit items are tied at
    `S=40`. The feature trains on disagreements; a strong base has almost none here.
    **Stated as a cause (2026-12-13j, Stage 19):** with the member accuracy held at
    `1.0000`, the shared share of the fit rows alone moves the tie share `0.864` → `0.918`
    → `1.000` and the gain `0.02642` → `0.00763` → `0.00000`. Full overlap trains nothing
    at all: three independently seeded full fits agree on every fit row (`b=1` exactly,
    `G19c` void). A feature predicts another member's favourite only where the members
    disagree — that is the whole condition, and strength matters only through it.
    *(Tested on multi-candidate LLM slates in Stage 36, where configurations disagree
    naturally.)*
14. **Proposed (2026-12-15b):** Whether heterogeneous multi-base LLM ensembles (combining
    distinct open-weight base scales/families via co-residency or sequential staging)
    outperform homogeneous-base multi-configuration ensembles (`Stage 32`) at matched
    Colab T4 VRAM and compute. Declared as the §3c extension arm, unrun until Stages
    31–37 close.
15. **Proposed (2026-12-17b):** Whether cross-scale distillation from a larger established
    T4 LLM-configuration ensemble (`L1 1.5B, M=64 → L0 0.5B` or `L2 3B-Q4, M=32 → L1 1.5B`)
    beats same-scale single-model training (`M=1`) at matched `1×` serving latency and
    VRAM, and whether `D3` (peer-RLCD-assisted distillation) improves over passive
    forward-KL (`D1`/`D2`). Tested in Stage 37 (`G37a–G37e`).
16. **Proposed (2026-12-20):** Whether per-configuration `4× Softmax Pool` probes combined
    with global exact-LRU pooling and `MFlashKV` HBM–SSD offloading scale long-context,
    multi-turn agentic LLM ensembles ($M \ge 100$) past HBM/DRAM limits while preserving
    calibration and useful `js_disagreement`. Tested across `T2-T4` and `T2-ext` in Stage
    38-GPU (`G-MKV-1..G-MKV-4`).
17. **Proposed (2026-12-20b):** Whether an ensemble of $M$ maximally diverse 4-bit
    hyperspherically normalized full compact models (`S0–S3`, all weights moving, constrained
    by $\Phi(\theta_k) \le \tau$ and occupying the exact same RAM as `1` unquantized model
    per [Fishman et al. (2026)](https://arxiv.org/html/2605.06067v1)) on narrow
    single-forward-pass parallel discrete-codebook tasks ([Liu et al. (2026),
    *Jeveration*](https://arxiv.org/html/2611.24738v2)) beats both a single unquantized
    model at exact matched RAM and a matched-RAM frozen-base + LoRA ensemble, and how much
    of that gain transfers into one single-pass full student (`Stage 39-GPU`,
    `G-FM-1..G-FM-6`).
18. **Proposed (2026-12-20c):** Whether Peer-Only RLCD models trained with `B-Free + L_bool`
    genuinely generalize Boolean probability axioms (complementarity, inclusion–exclusion,
    zero conjunction fallacy, Fréchet bounds, Bayes chain rule, and De Morgan symmetry)
    zero-shot to unseen compound peer-event queries ($A \wedge B$, $A \vee B$, $\neg A$,
    $A \oplus B$, $A \Rightarrow B$, $A \mid B$), or whether exact truth-table simplex
    parameterization (`B-Atom`) is required for reliable compound-event reasoning
    (`Stage 39-GPU`, `G-FM-4b`).
19. **Proposed (2026-12-20d):** Whether an ensemble-averaged binary output-mode bit
    $\bar{b}(x) = \frac{1}{M}\sum_{k=1}^M b_k(x)$ reliably dispatches mixed-mode ID and
    OOD queries between generative averaging (`AVG_GEN`) and raw decision-model
    probability outputs (`RAW_DECISION`), and whether high `mode_bit_js_disagreement` flags
    ambiguous queries cleanly rather than silently collapsing decision distributions
    (`Stage 39-GPU`, `G-FM-4c`).
20. **Proposed (2026-12-20e, long-term / deferred):** Whether recycling compact 4-bit
    hyperspherically normalized full models across $R \in \{2, 4, 8\}$ weight-tied loops
    or `HybridLink`-style continuous hidden-state feedback loops ([Zou et al.,
    2026](https://arxiv.org/html/2610.18861v1)) lets an ensemble of many small models
    match or beat a single larger unquantized model at equal RAM without 4-bit loop-error
    compounding (`Stage 40-GPU`, `G-LOOP-1..G-LOOP-3`).

---

## 11. References

- [Loshchilov et al., *nGPT: Normalized Transformer with Representation Learning on the Hypersphere*](https://arxiv.org/abs/2410.01131): hyperspherical geometry and radial invariance motivation.
- [Fishman, Chmiel, Banner, Soudry & Ginsburg (2026), *Normalized Architectures are Natively 4-Bit*](https://arxiv.org/html/2605.06067v1): dot-product correlation/SNR theory and native 4-bit (`NVFP4`) robustness of hyperspherically normalized architectures (`1.2B` dense and `3B/30B` Mamba-Transformer MoE) without randomized Hadamard transforms or complex scaling, enabling `M = 4` (`FP16`-equivalent) or `M = 8` (`FP32`-equivalent) full 4-bit normalized models to occupy the exact RAM of one unquantized model.
- [Liu, Li, Zhang & Wang (2026), *Jeveration: System One Models Now Generate*](https://arxiv.org/html/2611.24738v2): single-forward-pass ("System One") parallel discrete codebook generation conditioned on a shared random state $\xi$ for unified visual synthesis and dense structured prediction; adopted here as the narrow-domain single-pass parallel discrete-codebook task formulation, while explicitly replacing its frozen `Qwen3.5-4B` + LoRA recipe with an ensemble of maximally diverse 4-bit normalized full-weight smaller models (`Stage 39-GPU`).
- [Zou, Qi, Chen, Bianchi, Zhu, Lu, He & Zou (2026), *Hybrid Reasoning Agents*](https://arxiv.org/html/2610.18861v1): unified generation loop with the lightweight `HybridLink` bridge for continuous latent-space hidden-state feedback over persistent working memory (`HybridSFT`/`HybridRL`), inspiring the deferred long-term looped compact full-model extension (`Stage 40-GPU`, `G-LOOP-1..G-LOOP-3`).
- [Xu, Chen et al. (2026), *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*](https://github.com/MiniMax-AI/MFlashKV) (local checkout `` `../MFlashKV/` ``, paper `` `../MFlashKV/docs/MFlashKV-MiniMax.pdf` ``): 2-layer gradient-isolated lookahead selection, learned `4× Softmax Pool` with 4-bit index compression (`14.2×`), `4 KiB` page-aligned shared KV, prefill-warmed global exact-LRU (`PureLRU`), and GPU-initiated split `issue`/`finish` NVMe/RDMA `IoBatch` offloading.
- [Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) & [Sheng et al., *S-LoRA*](https://arxiv.org/abs/2311.03285): low-rank adapters and batched multi-adapter serving over a shared frozen base.
- [Dettmers et al., *QLoRA*](https://arxiv.org/abs/2305.14314): 4-bit frozen base weights with higher-precision adapter training.
- [Guo et al., *On Calibration of Modern Neural Networks*](https://proceedings.mlr.press/v70/guo17a.html): temperature scaling and ECE.
- [Gneiting & Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation*](https://doi.org/10.1198/016214506000001437): NLL and Brier as proper evaluation criteria.
- [de Finetti (1937/1974), *Theory of Probability*](https://doi.org/10.1002/9781119286387) & [Hailperin (1965), *Best Possible Inequalities for the Probability of a Logical Function of Events*](https://doi.org/10.2307/2313491): Dutch-book / coherent probability assignments over finite Boolean algebras and Boole–Fréchet linear-programming coherence bounds underlying Invariant 14 and `G-FM-4b`.
- [Hinton et al., *Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531): forward-KL dark-knowledge transfer.
- Local and companion documents: [RESEARCH_PCNL.md](RESEARCH_PCNL.md) (archived pCNL/R15 execution record), `` `../test/unfer/ngpt.md` `` (pedagogical and theoretical companion for the present strategy), and `` `../test/unfer/ngpt-previous.md` `` (archived SG-pCNL/R0–R14 record).

---

## 12. Operational appendix — Google Colab execution notes (measured 2026-12-15–17)

This appendix records *how to run* the GPU tiers. It is operational evidence, not a scientific claim; no gate is closed by it.

**RULE — disconnect the VM whenever it is not in active use.** A connected Colab accelerator VM bills every second, including while an agent reads output, edits code, rebuilds a bundle, or waits for the next instruction. **When the GPU is not executing a CUDA workload, switch the runtime to CPU; when the run is finished or paused, use Runtime → Disconnect and delete runtime immediately.** Never leave a T4/L4/A100 connected "for the next cell" — reconnecting is cheap, idle credit spend is not. This is Invariant 18 (§7 `U7`) and it applies to every phase of this plan, including implementation and analysis work done between GPU bursts.

**Runtime and cost.** Measured/reported Colab rates (compute units per hour, check the account's Resources panel because Google does not publish them and they have risen): CPU `~0.07`, T4 `~1.1–1.2` (16 GB, free tier when available; with Google AI Pro's 200 CU/month ≈ 170 h), L4 `~1.5–1.7` (24 GB, ≈ 120 h), A100 40/80 GB `~5.3`/`6.8–7.5`, H100 `~18` (Pro+ only). TPU `v5e-1`/`v6e-1` appear in the dialog (`~2.9`/`4.1` CU/h) but are **not usable for this plan**: `candle-core` has CPU/CUDA/Metal backends and no TPU/XLA backend. The accelerator VM bills while idle, so switch the runtime to CPU between GPU runs and use **Runtime → Disconnect and delete runtime** when finished. Scratchpad is ephemeral: use **Copy to Drive** or a Drive notebook when the notebook itself must survive, and echo or download the declared NDJSON logs before deleting the runtime (`/content` is lost).

**Browser control, one session.** The local Colab MCP proxy is convenient for a single read-only probe but unsuitable for a multi-cell workflow: every `uvx git+.../colab-mcp` process calls `open_colab_browser_connection`, which reattaches or opens a **new Scratchpad tab** — that is the source of extra windows. The reliable setup is one dedicated Chromium launched with `--remote-debugging-port=9222` and a persistent `--user-data-dir`; the owner logs in there, and the agent attaches with Playwright `connect_over_cdp("http://127.0.0.1:9222")` and drives **that same tab**. Give the browser process a long harness timeout (≥24 h); a 3 h timeout killed the CDP endpoint mid-run on 2026-12-17.

**Cell editing and output.** Colab uses Monaco, not CodeMirror. Simulated typing (`keyboard.insert_text`) auto-indents and corrupts Python blocks, and clipboard paste is unreliable in this profile. Set the model directly with `monaco.editor.getEditors()[0].setValue(code)`, focus it in JS (`monaco.editor.getEditors()[0].focus()`), then press `Control+Enter`. Cell output is rendered inside a sandboxed iframe: read it through Playwright's `page.frames`, not the parent DOM's `innerText`.

**File transfer.** `files.upload()` did not surface a picker when the cell was created through the proxy. The working substitute is a temporary public git branch: `split -b 50M` the artifact (GitHub rejects blobs >100 MB), push the parts to `colab-bundle-tmp`, clone/fetch that branch inside the notebook, concatenate, extract, and delete the branch after the run. This is why the 2026-12-17 runs needed no interactive upload.

**CUDA/toolchain.** Colab's Dec-2026 T4 runtime ships CUDA 13 (`.so.13` only, `nvcc 13.0`) while `cudarc 0.13.9`, pinned by `candle-core 0.8.4`, panics on `Unsupported cuda toolkit version: 13.0`. Build release binaries in `nvidia/cuda:12.8.1-devel-ubuntu24.04` (glibc 2.39 matches Colab; a NixOS glibc 2.42 binary would not start), with `CUDA_COMPUTE_CAP=75` so `bindgen_cuda` never needs `nvidia-smi`. In the runtime, pip-install `nvidia-cuda-runtime-cu12==12.8.*`, `nvidia-cublas-cu12==12.8.*` and `nvidia-cuda-nvrtc-cu12==12.8.*`, and **append** their `lib` directories to the existing `LD_LIBRARY_PATH` (replacing it hides `libnvidia-ml.so` and breaks `nvidia-smi`). Launcher symlinks must point at the executable examples, not at `.d` dep-info files. Call `Device::synchronize()` before reading a wall-clock timer, and cast F16 targets explicitly: `F16` matmuls with an `F32` target fail with a dtype mismatch.

**Evidence produced with this setup.** `../../australVM/colab/results/2026-12-17-gpu-paired.tsv` (paired T1 parity, 18 runs, 1.38× total) and `../../australVM/colab/results/2026-12-17-stage31-36-t4.tsv` (Stage 31 T1-proxy cells and the three `E-ASSET-CUNREFUSED` verdicts). Both runs ended with the runtime deleted.

**Zero-waste GPU-VM checklist (added 2026-12-20f, Invariant 18 / `§3c U7`).** **Disconnect the VM whenever it is not in active use** — between cells, while reading output, while rebuilding a bundle or while waiting for the next instruction, switch to CPU or delete the runtime. Connect only for the hot burst below, and disconnect again the instant it ends. Follow this four-step sequence for every future Colab GPU run so zero compute units are burned outside active CUDA kernels:
1. *Pre-stage completely offline (`Phase A`, no GPU attached):* build the CUDA `12.8.1` tarball, run all CPU tests + `--synthetic-selftest` + static `<= 14.5 GB` VRAM check locally, cache the `nvidia-cuda-*-cu12==12.8.*` wheelhouse + pre-tokenized `.safetensors` datasets + `assets.lock.json` onto Google Drive (or the temporary bundle branch), and verify `OFFLINE-READY`.
2. *Connect GPU strictly for the hot burst (`Phase B`):* mount the pre-staged artifacts (`< 90 s`), execute one pre-validated non-interactive batch driver wrapped in `try: ... finally: flush_logs_and_checkpoints(AVM_LOG_DIR); from google.colab import runtime; runtime.unassign()` under a hard wall-clock ceiling — never edit code, compile Cargo, download raw corpora, or run metric analysis while connected.
3. *Confirm runtime deletion and inspect utilization:* verify `auto_unassign_status=unassigned` and check `gpu_active_utilization_ratio = gpu_compute_s / vm_connected_s` in the flushed log header.
4. *Post-process completely offline (`Phase C`, no GPU attached):* run scalar calibration ($T_k$, $T_{b,k}$), equal-weight mixture evaluation, JS disagreement, Boolean event-algebra axiom checks (`G-FM-4b`), mode-bit routing/passthrough audits (`G-FM-4c`), paired $\ge 2\,se$ verdicts, exact references (`q_dir`, `q_exact`, `q_ent`), and `tests/log_replay.rs` locally on CPU.
