# Research plan — frozen-base adapter ensembles, calibrated priors, sequential updates, low-bit serving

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
> the frozen base already classifies every fit row (`1.0000`). No gate is closed ahead
> of its run.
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

**Deliverable.** A validated single-pass student that (1) is built from a member family
that is cheap to generate and *cheap to serve at a declared bit-width*, (2) carries a
measured, calibrated prior over the calibration support, (3) can absorb new labelled data
by an update whose
objective, estimator and exact references are separated and tested, and (4) is reported
against exact references rather than against a story about them. The result is a
pipeline, not a model: each stage has its own gate and can fail on its own, and a failure
stops that stage rather than being tuned into a pass.

---

## 1. The strategy in one page

1. **Base.** A base model $f_{\theta_0}$ is frozen. In the proxy tier it is the committed
   `768`-d text embedding table or a small trained trunk; in the external tier it is an
   LLM checkpoint. It is never part of the posterior: it is a fixed feature map.
2. **Members.** Member `k` adds a rank-`r` adapter $\omega_k=(A_k,B_k)$ at a declared
   site, with $\Delta W_k=B_kA_k$, plus a re-fitted readout. Training minimises the data
   objective $\Phi$ plus a declared diversity term $\lambda R$ against an elite buffer.
3. **Buffer.** The elite buffer holds the `K` best finished members ranked by $\Phi$
   alone. It shapes *where* the next member trains; it never buys elite standing for a
   member that fits worse.
4. **Prior.** Each member is temperature-calibrated on a held-out calibration split, so
   each member contributes its own probability distribution
   $p_k(y\mid x)=\mathrm{softmax}(z_k(x)/T_k)$. The ensemble predictive is the
   equal-weight mean of those probabilities,
   $p_\text{prior}(y\mid x)=\frac1M\sum_{k=1}^M p_k(y\mid x)$: the ensemble is treated
   as a statistical sample and every member weights the same. Logits are never
   averaged across members, and no fit-, entropy- or score-based member weighting is
   applied; those variants are paused (§Stage 2 item 2, §4 invariant 11). The mixture
   is smoothed by $\epsilon$ and distilled into one student $S_\text{prior}$ by the
   crate's forward KL.
5. **Serve.** The ensemble (or the student) is quantized at a declared bit-width
   $b\in\{8,4\}$. Because a normalized member's forward map sees only
   $\widehat W=W/(\lVert W\rVert_F+\epsilon)$, the radial component is a gauge direction:
   it is discarded by the quantizer and *restored* after dequantization, not stored.
   Ranking, temperature and every gate are computed on the **served** artifact; the fp32
   number is reported beside it, never instead of it.
6. **Update.** New labelled data enter through a nonnegative supervised objective plus a
   forward-KL anchor to $S_\text{prior}$. Its exact per-input optimum is a Dirichlet
   posterior mean, not an exponential tilt. A perturbation estimator of the same gradient
   is a declared comparator, not a new policy lane.
7. **References.** Three exact objects are reported side by side (§Stage 4): the Dirichlet
   posterior mean for the declared readout, the member-reweighted mixture for the declared
   hypothesis space, and the entropic tilt for the count-reward objective the external
   plan actually derives. The distilled-prior update is none of them; its gap is measured.

Members are indexed `k=1..M`; $\theta_0$ is the frozen base; $p_k(y\mid x)$ is member `k`'s
calibrated predictive; `p_x` is the prior predictive; `n_{xy}` are the counts of label `y`
at input `x` in $\mathcal{D}_\text{new}$ with $N_x=\sum_y n_{xy}$; $\kappa>0$ is the
anchor's pseudo-count. In the prior predictive every member weight is $1/M$ (fixed,
not a rule to choose); $w_i'$ denotes only the Stage 4 posterior member weights given
$\mathcal{D}_\text{new}$, which start from that uniform prior.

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
| nGPT is "natively quantization-ready" at 4 bits: bounded spherical vectors, no outlier workarounds, faster convergence | external, unverified, and stated at a different scale | Stage 2b replaces it with three crate-local tests (radial gauge, tail statistic, served fidelity); the convergence clause is refused |
| The external pipeline claims $2.7–3.7\times$ rollout speed and "exact Bayesian convergence" | external, unverified | External tier only; Stage 4 replaces the claim with three named references and a measured gap |

**What these premises do not license.** They do not license an LLM-scale result, a
"posterior" claim beyond the declared readout model, an accuracy claim for the composite
student, the assumption that diversity helps, or 4-bit accuracy parity. In particular, a
bounded *scale* is not a bounded *tail*: normalizing a matrix removes the magnitude degree
of freedom, not the largest entry relative to the rest. Each is a gate below, and each gate
can close negative.

---

## 3. Two tiers, and what is explicitly excluded

**Tier T1 — proxy, this crate, evidence-producing.** Frozen UltraBERT embeddings or a
shared `VectorShapes` trunk; $M \in \{3,10,100\}$; adapter rank $r \in \{2,4,8\}$; the
committed `240/120` 20NG and AG News fixtures; the class-3 holdout split; the R15.5 shift
stream; three seed families (`101/202/303`, and `701–705` for the final campaign only);
CPU with `rayon`; deterministic seeds. Stage 2b adds per-matrix normalization on/off,
$b\in\{8,4\}$ and the block sizes; the quantizer is plain CPU code, so the tier stays CPU.
Every gate in this document is a T1 gate.

**Tier T2 — external, declared, no claim.** A frozen `Qwen3-4B/8B` base with `100` LoRA +
interface adapters, trained outside this repository on its own budget. Its speed and
scale claims are hypotheses to be measured there with the same accounting as Stage 0 item
4. Low-bit *training* of that base (NVFP4/FP8, or any hardware format) is part of T2 and is
explicitly unclaimed here: it needs its own pinned format, hardware and run. T2 cannot
satisfy a T1 gate, and T1 results do not license a T2 claim.

**Excluded, by decision.** The pCNL sampler and every descendant (pCN proposal,
satisficing hinge, tempered targets, hit-and-run chains, warm entry); the retired
RLCD/Edge0 four-path estimator and any CI lane named for it; every member-weighting
scheme for forming the ensemble predictive — logit averaging/pooling, exponential,
Wilks, inverse-entropy and any score-weighted variant — **paused** (2026-12-11d: in no
grid, comparator or gate; revival requires an amendment with a predeclared gate), and
Wilks weighting in particular as a primary claim; "`100` members" as a premise rather than a grid point; the
`<latent>` switch, early exit and latent-mode learning; any natural-language competence
claim; quantization *formats* (NVFP4/FP8 hardware semantics) as opposed to the declared
in-crate grid; 4-bit training of a large base; and any speedup attributed to low bit-width.

**Update naming.** The Stage 3 update is called **SPU** (sequential posterior update). If
the external name is needed for continuity it appears as `RLCD-ext` in prose only — never
as a module, symbol, gate row or CI lane.

---

## 4. Design invariants

1. **State what moves.** Every arm declares whether the base, the adapter site, the
   interface adapter and the readout move. Replay and exactness claims are conditional on
   that list (§Stage 3 item 5).
2. **Gauge-invariant identity.** Member identity, buffers and distances use the canonical
   pair and $\Delta W$; raw `(A,B)` factors are never compared.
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
| G2 | **FAIL** | NLL improves in all 54 λ>0 cells and is ≥2 se in 52/54; but ECE not worse in only 25/54, TV rises in 36/54, **fit-row agreement rises in 0/54** (saturated at `1.000` for λ=0), effective rank falls in 7/54, mean Φ ≤ 2× control in 30/54. The declared mechanism clause cannot be satisfied: every λ=0 member interpolates the fit rows, so agreement is a floor, not a rise. The NLL gain is real and significant; the gate as written does not close. The declared Stage 5 extension re-measures the mechanism on the eval rows (G2b) and fails its MDE floor there too ($-0.0022\pm0.0010$ on ID/test). Re-measured across $M$ (below): ID/test passes at $M=10$ ($-0.0044\pm0.0009$) and $M=100$ ($-0.0103\pm0.0007$) and fails at $M=3$, both holdout splits fail at every $M$, and the mechanism clause fails at $M=100$ too (agreement saturated, effective rank rises). Stage 6's G2c/G2c$'$ found the saturation's cause and closed the arm as vacuous: the frozen base head classifies every fit row (`1.0000`) before any member is trained, so no step budget yields a non-interpolating member |
| G3b | **partial** | ID: b=8 ΔNLL −0.0033±0.0001 (tol 0.005) PASS, b=4 −0.0036±0.0002 (tol 0.02) PASS, ρ PASS, no collapse PASS, canonical-gauge clause **FAIL** (median random gauge better by 0.00074±0.00110). HOLDOUT: b=8 +0.0107±0.0011 **FAIL**, b=4 +0.0106±0.0011 PASS, gauge PASS |
| G3b(f) | **PASS** (with an OOD exception) | matched served budgets: ensemble b4 `21280` B, fp32 student `18568` B, b4 student `21076` B, single member `13328` B (rank capped at `32`, so it uses less). Ensemble − fp32 student ΔNLL: ID/test −0.0844±0.0430, HOLDOUT/id −0.0646±0.0374, HOLDOUT/ood −2.6557±0.9243; ΔECE −0.0170±0.0148 / +0.0061±0.0080 / −0.0402±0.0094. The ensemble is the lowest-NLL artifact on both in-distribution splits and is declared deployment; on the OOD class-3 slice the **single member at rank 32** wins (NLL 1.778 vs ensemble 5.906 and student 8.56) because the mixture is confidently wrong there (ECE 0.90) — reported, not glossed. QAT-lite (200 straight-through steps) is not better than PTQ: ΔNLL −0.0020±0.0163 / −0.0160±0.0087 / −0.2196±0.2611 |
| G3 | **FAIL** | student−mixture ΔNLL +0.0358±0.0017 (ID) and +0.0436±0.0009 (holdout-ID), inside the 0.10 tolerance, but ΔECE +0.0774±0.0051 / +0.0708±0.0024 exceed the 0.02 tolerance; on OOD the student is less bad than the mixture (−0.7051±0.0111, −0.2701±0.0024) and passes trivially. The linear student loses the mixture's calibration, not its ordering. The declared repair (G3c, Stage 5) passes both in-distribution tolerances with one scalar temperature, which sits on the clip floor in all six cells. Stage 6's G3d lowers that floor to `0.20` and passes both splits again: ID's optimum is interior at $T_s=0.25$, HOLDOUT/id stays on the floor |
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

---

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

**Falsifiers and stop rules.**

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

---

## 7. Budgets, reproducibility and logging

- Every arm declares seed family, split, `M`, `r`, `K`, $\lambda$, $\eta$, `z`,
  combination rule (fixed: `equal-probability`, $w_i=1/M$ on member probabilities;
  any weighted/logit-pooled rule is paused and must not appear in an active arm),
  temperature rule, $\epsilon$, $\kappa$, estimator settings, and the serving block —
  normalization, $b$, block size, quantizer, injection, radial restore, gauge seed — before
  it runs.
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
| `examples/hap_update_campaign.rs` | Stage 2–4 campaign: $M=10$ penalised members, disjoint $\mathcal{D}_\text{new}$, $\kappa$ sweep, P4, the four-round 20NG→AG shift stream, a synthetic repeated-`x` world for G5, the G3b(f)/QAT-lite byte-budget comparison (student width and single-member rank sized to the ensemble's bytes), and the $M\in\{3,10,100\}$/$\epsilon\in\{0,10^{-3},10^{-2}\}$ arm | **done** (2026-12-12) — G3 fails on ECE, G4 passes all cells, G5 passes exactly, P4 measured, G3b(f) passes on the ID splits (single member wins on OOD), QAT-lite ≈ PTQ; the $M$ curve is flat and $\epsilon$ trades in-distribution NLL for OOD NLL; logs in `logs/pcnl_hap_gates/stage24_campaign.ndjson`, `logs/pcnl_hap_gates/stage2b_bytes.ndjson` and `logs/pcnl_hap_gates/m_eps.ndjson`. Also carries Stage 5's `repair_arms`: G2b (mechanism on eval rows) **fails** its MDE floor, G3c (calibrated student) **passes** both in-distribution tolerances with $T_s$ on the clip floor; and Stage 6's G3d (floor `0.20`: **passes** on both in-distribution splits, ID's optimum interior at $T_s=0.25$, HOLDOUT/id on the floor) with G2c/G2c′ (**vacuous**: the frozen base's fit-row accuracy is `1.0000`, so no member is non-interpolating at any step budget); log `logs/pcnl_hap_gates/repair_arms.ndjson` |
| `examples/hap_replay_estimator.rs` | the G6 and G7 arms: the $\sigma\times G$ estimator grid against the analytic loss gradient, the trained-$q$ comparison, and the three replay modes with the stale-adapter refresh stream | **done** (2026-12-12) — G6 fails its cosine clause at $G=64$ (cosine $0.976$, trained-$q$ TV `0.0133`), G7 passes (readout-only bit-identical, stale drift measured); also carries Stage 5's G6b group-budget sweep, which **passes** at $G^\ast=256$ (`0.9942` cosine, `0.01` s); log in `logs/pcnl_hap_gates/g6_g7.ndjson` |
| `examples/prior_campaign.rs` | the §5 campaign shape at pilot scale: three seed families paired across ID and class-3 holdout scenarios, family-clustered aggregates | **done** as a skeleton (2026-12-12), not the campaign: update effect same sign in all families/scenarios (ID −0.031±0.001, holdout-ID −0.018±0.001, holdout-OOD −0.49±0.03, all family se), but family se here is member-seed variance only (split fixed) and is not G8 evidence; class-3 OOD prior NLL 3.56 — worse than uniform ln4 — reported as the honest deficit. The same example also carries the $\kappa$ sweep on a properly carved disjoint $\mathcal{D}_\text{new}$ (192/24/24): with gradient-scaled steps (factor $2/(1+\kappa)$ — unscaled $\kappa=100$ diverges at fixed lr, an optimiser artefact recorded in the example), benefit decreases monotonically in $\kappa$ (−0.029/−0.026/−0.022 paired) without converging to $q_\text{dir}$ (TV ~0.06). P4 order comparison at pilot scale (same example): distill→update (A, 0.297) beats update→distill (B, 0.319; paired +0.021±0.0004), orders differ by TV 0.040 on test, and B sits far from $q_\text{exact}$ on $\mathcal{D}_\text{new}$ (TV 0.198 vs A's 0.064) — the member posterior does not transfer through fit-row distillation; even the member-retaining teacher (0.314) trails A here. The shift stream is not run in
this pilot (it ran in `hap_update_campaign`, campaign section); no gate is claimed for this
row |
| `tests/update_exactness.rs` | the Stage 4 canary and propositions | **done** — the $2\times2$ canary, P1–P3 and the P5 direction check |
| `tests/member_gates.rs` | the Stage 0–2 gates where they are unit-testable | **done** as the unit-testable subset — gauge invariance at prediction level, gauge-free `d_f`, readout-only latent control, the two equal-weight implementations agreeing, exact $\epsilon$ floor, temperature-refit effect. G1–G3 themselves need the campaign and are not claimed |
| `examples/quantized_serving.rs` | the Stage 2b campaign: normalized/standard $\times$ fp32/8/4, the matched-bytes table, the collapse count | **done** as a mechanics reading on one split — not the campaign |
| `tests/quantization_gates.rs` | per-matrix radial invariance (normalized vs standard), the $\rho$ range, the gauge spread, and the grid round-trip | **done** — G3b(a), the $1/\lVert W\rVert$ law and the radial-free property; the $\rho$-range and gauge-spread clauses need a multi-gauge run, which is `adapters::tests` for the *pair* and not for a served artifact |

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
   capacity, it does not search sites.
2. Whether function-space diversity survives model scale; T1 answers the proxy only.
3. Whether a distilled student can ever carry member-posterior information; P4 measures
   the gap, it does not close it.
4. Whether the sequential update should run on members and then distill; both orders are
   measured, neither is assumed.
5. What the right distance is if `d_f` is negative while `d_W` is positive; that outcome
   is recorded, not resolved by adding distances to the grid.
6. Whether a pure angular codebook beats block-scaled linear quantization for rank-$r$
   adapters, whose singular directions may be the natural quantization axes. Measured, not
   resolved; Stage 2b declares both and reports both.
7. Whether 4-bit member quantization preserves the *distilled* student's information (the
   $\mathrm{jsd}_\text{teacher}$ gap). Stage 2b measures member-level TV and served
   fidelity; the student-side information question stays open.
8. Whether any weighting of members — by fit, entropy, or in logit space — would beat
   the equal-weight probability mean. Deliberately not answered: those schemes are
   paused (2026-12-11d), and this plan neither runs them nor claims the negative.
