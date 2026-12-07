# R15 gate logs

R15.4 extends R14's return-aware satisficing from the 15-parameter linear
softmax policy to **nonlinear transformer policies**. This directory holds the
first campaign; it is not the declared §15.4 campaign.

| log | command | verdict |
|---|---|---|
| `distill_gap.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap` | R15.1 P4(a) gap campaign (2026-12-04, ID campaign only): the mean-only R14 arm reproduces its published row exactly (`RMSE 0.387652`, transfer `0.005657`), the mixup/jitter pool alone improves it to `0.302933`, and the joint Gaussian-KL head reaches `0.247743` full / `0.228762` compressed (`25,636` params, `90 %` coverage `0.851`, `2.95×` serving speedup). The pre-declared promotion gate **fails on RMSE** (`+0.139` vs the required `+0.025` of the `0.093` teacher); the untrained S10 importance-weighted knee mixture remains the best predictor at `0.093053`. Shape-gated as the `distill-gap` row of `scripts/check-pcnl-r15-gates`; replay it by name (a full campaign, not a per-push row). Re-recorded 2026-12-04 with the class-holdout refactor: every measured value is identical to the 2026-12-04 first capture, the only differences being the `dev_knee_final` line's position (it now prints when the arm set is fitted, before the per-arm rows) and the host-timed `latency_ms`, which the comparator no longer compares. |
| `distill_gap_ood.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- ood` | R15.1 class-holdout campaign (2026-12-04): class `3` is held out of the fit set, so the teacher and all seven trained arms are refit on the `180` classes-0..2 train rows, scored on the `90` classes-0..2 test rows (ID) and on all `90` class-3 rows (OOD). The Gaussian-KL head degrades far less than the mean-only arms — OOD RMSE `0.3506` full / `0.2758` compressed against `0.50` for every mean-only student, OOD NLL `2.85` / `−1.16` against `11.1`–`12.5` — and the compressed `width-8` head is *better* off-support than on it (`0.2758` vs `0.2869`, 90 % coverage `0.848` vs `0.881`, `z² 1.34` vs `1.13`). It does not close the gap to the teacher: OOD RMSE `0.2758` vs the importance-weighted mixture's `0.1222`, the full head's OOD 90 % coverage is `0.600` with `z² 7.31` (over-confident), and its fidelity to the teacher's mean off-support is `0.324` (`0.260` compressed) against `0.203` (`0.127`) on the fit rows. All reported verbatim; the pre-declared promotion gate is not met on OOD either (see `docs/PCNL_STATUS.md` §R15.1). |
| `categorical_kl.log` | `cargo run --offline --release -p pcnl --example r15_categorical_kl` | R15.2 real-label part (recorded 2026-12-04, re-recorded 2026-12-05 with nine arms and a per-student JSD column): ten scored heads over both committed 240/120 fixtures (MLP head `32,16`, `25,204` params, 3 seed families × 3 members, 400 Adam steps), each run twice — `campaign=id` and a class-3 holdout. **Distillation reproduces the teacher but does not beat the strictly-proper label control**: `kl-distill` is `−0.018` / `−0.020` CE below the ensemble on the ID splits (paired, all families) while `label-brier` is `−0.0209 ± 0.0004` / `−0.0431 ± 0.0032` below `kl-distill` and `0.0316` / `0.0638` below the ensemble; off the held-out class the teacher is the most over-confident arm (`ECE 0.900` / `0.9425`, CE `5.24` / `5.62`) and `label-brier` the least (`0.838` / `0.892`, CE `3.95` / `4.36`, paired `−1.29 ± 0.16` / `−1.26 ± 0.09`), with `kl-distill` between (`4.82` / `5.26`). Temperature scaling gains `−0.0174 ± 0.0008` / `−0.0307 ± 0.0127` CE over its own backbone on the ID splits but *hurts* on both holdout ID splits, and `agnews` family `303` fits `T = 1.000000`, where it is row-for-row identical to `label-nll`. `cal-split` is the worst arm everywhere the calibration side is small; every `swa` row is a no-op (`barrier 0`, `weight_output_tv ≤ 1.1e-4`); all printed Pinsker ratios are `≤ 0.814`. The 2026-12-05 extension adds the MAP `point-fit` (weak unit prior, `adam_fit_energy`) and the `satisficing-hitrun` shell sampler: the MAP fit is `−0.0538 ± 0.0005` / `−0.0353 ± 0.0157` CE below `label-nll` on the ID splits and `−1.20` / `−1.77` off the held-out class, while the shell sampler is `+0.10`–`+0.13` CE *worse* on ID and only ties `label-nll` on one OOD split; its `r15_2=hitrun` rows record `in_region` (`11/12` draws on `20ng4`, `12/12` on the `agnews` holdout, `1/12` on `agnews` ID) and every arm row now carries `jsd_teacher = JS(teacher‖student)` (`≤ 0.0484 ≪ ln 2`). Full tables in `docs/PCNL_STATUS.md` §R15.2a–d. |
| `categorical_kl_cosine.log` | `cargo run --offline --release -p pcnl --example r15_categorical_kl -- cosine` | R15.2 nGPT-lite part (2026-12-04, `60 s`): one `2,208`-parameter teacher on `(a+b) mod 8` distilled into `Standard` and `Cosine` students of the identical shape, scored on the pairs they were fitted on (`45` per family) and on the held-out `30 %` of the `8 × 8` grid (`19`). On the fit pairs `Standard` is closer to the teacher (KL `0.576` vs `1.019`, CE `1.125` vs `1.561`, both paired and consistent); off-support `Cosine` is `+2.301 ± 0.262` KL and `+8.42 ± 0.57` CE *better* in every family, and every student row now also carries the bounded `jsd_teacher` (largest `0.403`) beside the KL/TV pair. The teacher itself does not generalise here (held-out `acc 0.000`, CE `15.5`), so this measures distillation stability off-support, not task accuracy. |
| `shell_geometry.log` | `cargo run --offline --release -p pcnl --example r15_shell_geometry` | R15.3 boundary-layer sweep (2026-12-05, `~4 min` on 12 cores): three student widths (`12,426` / `25,618` / `57,378` parameters) × six `κ` (`20` … `2·10⁶`) on the R14 satisficing potential at `τ = 1.05 ×` the weak-confinement knee loss. R14's local pCNL accepts **`0/60` in all 18 cells** (the `0/1800` stall is the kernel, not the cell), exact hit-and-run accepts `60/60` everywhere, and the fraction of draws inside `{L ≤ τ}` rises with `κ` — reaching `1.000` at `κ = 200` for 12k/25k parameters but only at `κ = 2·10³` for 57k, with excess loss `0.0230 → 0.0023 → 0` — i.e. a fixed `κ` confines a thinner shell as `d` grows. Above the threshold the Huberized hinge is identically zero inside the shell, so those rows are bit-identical and the sweep measures the confined regime's entry, not a smooth thickness law. Forward-only slice evaluation is measured at `5.0–6.9×` cheaper per evaluation than the gradient path. Full table in `docs/PCNL_STATUS.md` §R15.3a. |
| `shell_geometry_compare.log` | `cargo run --offline --release -p pcnl --example r15_shell_geometry -- compare` | R15.3 sampler audit (2026-12-05, `~10 min`): class-3 holdout on 20ng (`180`/`90`/`90` rows), the `57,378`-parameter student, three seed families, nine arms. The knee ensemble mean is still the best predictor (RMSE `0.1582` ID / `0.1817` OOD, `cov90 0.887` / `0.852`); every sampler trails it, best of them the S10 importance mixture (`0.2038` / `0.2299`). Among single draws the subspace-split pCN is the best: paired against plain hit-and-run `−0.0071 ± 0.0035` RMSE (ID) and `−0.0075 ± 0.0036` (OOD), with `−0.0913 ± 0.0425` / `−0.1145 ± 0.0575` NLL; the `K_ω = 0.25` refresh mixture and complement prior shrinkage (`σ_w = 0.5`) both leave the splits unchanged (`+0.0009 ± 0.0023` / `+0.0013 ± 0.0022`), so the OOD deficit is **not** prior pull along the unconstrained directions. Subspace-preconditioned *slice* hit-and-run helps ID (`−0.0037 ± 0.0015`) and hurts OOD (`+0.0059 ± 0.0032`), and weight-space SWA across members is not an ensemble (`RMSE 1.07`). Full table in `docs/PCNL_STATUS.md` §R15.3b. |
| `shell_softplus.log` | `cargo run --offline --release -p pcnl --example r15_shell_geometry -- softplus` | R15.3 smooth-hinge layer (2026-12-05, `< 12 min`): three widths × `κ ∈ {20, 200, 2·10³}` × `δ ∈ {2, 8, 20}` at `α = 0.005` (a tenth of the shared `0.05`), `200` draws per chain and **three seed families** (`101/202/303`) per cell. The `δ` values are on the **measured** u-scale (`width80 ≈ 2.10 / 4.00 / 16.71`), because `0.01 / 0.1 / 0.4` was three to two hundred times narrower than the bulk and held at most five of `200` draws. `τ = L(entry) + sd_factor(κ)·sd(reference chain)` with `sd_factor(κ) = 0.5·√(20/κ)` (§R15.3e) is derived at `tau_alpha = 0.05` and **not** at the campaign tilt, so `α = 0.005` moves the equilibrium against a boundary that does not move with it — the confound that made the first α sweep uninterpretable (`w16` `ref_sd 16.610 → 47.390` at `α = 0.005`, `τ +15.4` at the single factor). The `κ = 20` placement, reported by each `soft_reference` row as `tau_ref20=`, is `301.239528 / 594.138641 / 817.380725` (the §R15.3c values); the stiffer cells sit lower (`299.468997 / 592.543667 / 811.701874` at `κ = 200`, `298.909105 / 592.039291 / 809.906064` at `κ = 2·10³`). The measured outcome is a clean negative: **all `27` cells and all `81` chains are exactly `inside = 1.0000`, `layer = 0`, `layer_max = 0`, `outer = 0`, `cross = 0`** — the band never holds a draw, under the single factor (`1.0` and `0.5`) and under the per-`κ` rule. The mechanism is the ramp's slope: `∂Φ/∂θ = α(1 + κ·σ(u/δ))∇L` with `σ > 0` everywhere, so widening `δ` onto the bulk multiplies the data tilt by up to `1 + κ` and drives the chain *deeper* (`κ = 20`: `u_mean −4.23 → −6.41` w4, `−8.22 → −17.59` w16; at `κ ≥ 200` the entry itself descends in `13` of `18` cells and `u_mean` runs down to `−380.19` at this placement), rather than letting it cross. Where the chain does widen, the `δ` slope is resolvable but is the attractor's width, not a layer: `w4 κ = 200` `0.5714 ± 0.2394`, `w8 κ = 200` `0.7974 ± 0.1224`, `w16 κ = 200` `1.3686 ± 0.1617` (and `w4 κ = 2·10³` `−1.0996 ± 0.1765`); near the boundary it stays unresolved (`w4 κ = 20` `0.0643 ± 0.2022`). The layer law is **unidentified**, and that is a measured statement about the potential family (no `(α, τ, δ)` placement can float a positive-slope ramp), not a placement failure. Full tables in `docs/PCNL_STATUS.md` §R15.3c. |
| `shell_flat_hinge.log` | `cargo run --offline --release -p pcnl --example r15_shell_geometry -- flat` | R15.3d flat-inside hinge (2026-12-05, `< 12 min`): the `softplus` campaign re-run with `Hinge::FlatSoftplus` (`ψ = ψ′ = 0` for `u ≤ 0`, `ψ′ = (1 − e^{−u/δ})²` outside, `C²` at `u = 0`) as the only changed input — same fixture, `τ` rule, `δ ∈ {2, 8, 20}`, `κ ∈ {20, 200, 2·10³}`, three seed families, `200` draws. The three `flat_reference` rows reproduce the softplus `tau_ref20=` values (`301.239528 / 594.138641 / 817.380725`) and `ref_sd` verbatim, because the reference chain runs at `τ = 1e9` where every hinge is zero, so the boundary is fixed and the hinge is isolated; the per-cell `τ` is the `κ`-dependent placement `sd_factor(κ) = 0.5·√(20/κ)` (§R15.3e), `298.909105 / 592.039291 / 809.906064` at `κ = 2·10³`. **The layer straddles in all `27` cells**: `layer > 0` everywhere (`0.0417 ± 0.0083` at `w8`, `κ = 2·10³`, `δ = 2`, the narrowest stiff cell; `1.0000` at `w4`, `κ = 20`, `δ = 8` and `δ = 20`, where `inside = 0`), `layer ≥ 0.5` in `12` cells, `outer = 0` in all `27`, and `cross > 0` in `25` of `27` (max `0.2564 ± 0.0392`) against `0` in all softplus cells — the boundary is traversable. The mechanism is the plateau: the entry stops at `enter_steps = 0` in all `27` cells (inside the set the descent is the bare `α = 0.005` tilt) and every chain starts at `start_u = −sd_factor(κ)·ref_sd` exactly (`−2.589359/−2.332611/−8.305179`, `−0.818827/−0.737636/−2.626328`, `−0.258936/−0.233261/−0.830518`). Where it settles depends on `κ`: soft cells relax *up* onto the ramp (`w4 κ = 20 δ = 20`: `u_mean +4.19`, `u_mean` above `start_u` in `16` of `27` cells overall), while the stiff-and-narrow ones start almost at the boundary and slide down it (`w8 κ = 2·10³ δ = 2`: `start_u −0.233`, `u_mean −2.915`), which is what `√(κ_ref/κ)` was meant to reduce but only partly did (§R15.3e). The band filling is **not** a thickness law: all nine `ln width80` slopes are `< 0.4` in magnitude (largest `w4 κ = 20` `0.3995 ± 0.0927` at `r² = 0.99`), and the previous capture's one clean counter-example (`w8 κ = 2·10³` narrowing, `−0.1581 ± 0.1012` at `r² = 1.0000`) has not survived either placement change since (now `0.0900 ± 0.1362` at `r² = 0.0070`). At the single factor `sd_factor = 0.5` (`97b400a`) the same arm gave `11` cells with `layer ≥ 0.5`, `2` full cells, minimum `0.0167` and max `cross 0.2991`; at `1.0` (`62d8f29`) `9` cells, `1` full cell, minimum `0.0583` and max `cross 0.3419`. Full tables in `docs/PCNL_STATUS.md` §R15.3d (single factor) and §R15.3e (per-`κ`). |
| `vote_m3.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote` | R15.8 Wilks-weighted claim-and-vote at `M = 3` (2026-12-06, `~10 min`), **not a gate row**: declared grid `z ∈ {0.25, 0.5, 1.0} × σ_row`, `k ∈ {1, 2, 8}`, `rounds ∈ {1, 2}`, reference is the uniform mixture on the same teacher and rows. No cell clears `≥ 2 se`: best `−0.000243 ± 0.000397` (`k=2, z=0.5`), worst `+0.001034 ± 0.001018`, against `0.090030 ± 0.005660`. `claims_mean` `2.59–2.98` of `3`, so the rule is a reweighted mean of all members rather than a vote; `rounds = 1` and `= 2` are identical to every printed digit; `k` is inert (`k=1` and `k=8` agree to two digits, the `2ΔΦ ≪ k` limit). Full entry in `docs/PCNL_STATUS.md` §R15.8. |
| `vote_m5.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote 5` | R15.8 at `M = 5` (2026-12-06, `~15 min`), **not a gate row**: uniform `0.079833 ± 0.002041`, every delta non-negative and the worst at the widest radius (`+0.001895 ± 0.001310` at `k=1, z=1.0`), i.e. widening the radius monotonically hurts as claims merge (`claims_mean` `4.82 → 3.51`). `rounds = 2` starts to differ from `rounds = 1` only in the fourth decimal. `cov90 0.960–0.967` for every arm because only the mean changes. |
| `coherent_joint.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent` | R15.7c joint scale + shape head (2026-12-06, `~13 min`), **not a gate row**: `Σ_row = c²·D_s(B Bᵀ+floor·I)D_s` on the deployed `x`-conditioned variance, with `c` the closed-form KL minimiser. `KL(diag, student scale) = 1.536305 ± 0.083042`; the head fitted where it is used is `1.485631 ± 0.083900` (paired `−0.050674 ± 0.009522`, `−3.30%`, `5.3 se`, negative in all three families — the first `ξ` arm to clear `≥ 2 se`); fitted on the `240` fit rows it is `6.727331 ± 0.765565`, `4.4×` the diagonal, because the calibration is `0.37–0.41` there against `0.98–1.22` on the test halves. Against the oracle-scale ceiling `0.699443` the arm closes `6.1%` of the gap. Every `r15_1`/`r15_1c`/`r15_4`/`r15_6`/`coherence`/`shape_xfit` line reproduces `coherent_draws.log` and `coherent_xfit.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7c. |
| `coherent_xfit.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent` | R15.7b shape estimated where it is used (2026-12-06, `~13 min`), **not a gate row**. The pooled-fit negative of `coherent_draws.log` is resolved into its two halves by scoring a shape fit on the rows it is used: `KL(diag) = 0.709135 ± 0.066708` with the target's own diagonal as the scale source, split-half cross-fit `0.699443 ± 0.073461` (paired `−0.009692 ± 0.008260`, `−1.4%`), in-sample bound `0.695562 ± 0.076284`. The split-half estimate is within `0.004` nats/row of the in-sample one, so a rank-≤2 shape is estimable from `~60` rows, but the gain is `1.2 se` and family-dependent (family `303` is worse, `0.794813 → 0.801225`, half-to-half correlations `0.065`/`0.059` — no shape there). Every `r15_1`/`r15_1c`/`r15_4`/`r15_6` line reproduces `coherent_draws.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7b. |
| `coherent_m5_xfit.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent 5` | R15.7b shape estimate at `M = 5` (2026-12-06, `~20 min`), **not a gate row**. `KL(diag) = 0.250992 ± 0.015171`, split-half `0.231546 ± 0.023775` (paired `−0.019447 ± 0.032489`, `−7.8%`, `0.6 se`), in-sample `0.229026 ± 0.024295`. The halves now agree on the shape (`0.346`/`0.392`, `0.122`/`0.200`, `0.221`/`0.248`), so the coherence is stationary within a family and varies between teachers; family `303` is still worse with the shape (`0.250295 → 0.276280`). With oracle scales the ceiling for any scale head is `~0.23–0.25` nats/row. The `r15_1`/`r15_4`/`r15_6` lines reproduce `coherent_m5.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7b. |
| `coherent_m5_joint.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent 5` | R15.7c joint head at `M = 5` (2026-12-06, `~20 min`), **not a gate row**: `KL(diag, student scale) = 0.761931 ± 0.038002`, where-used joint `0.724210 ± 0.016570` (paired `−0.037721 ± 0.028194`, `−4.95%`, `1.3 se`, family `202` worse by `+0.010826`), fit-split joint `6.381397 ± 0.219429`. The `≥ 2 se` result at `M = 3` does not replicate here, and the arm closes `7.1%` of the gap to the `0.231546` oracle-scale ceiling. The `r15_1`/`r15_4`/`r15_6`/`shape_xfit` lines reproduce `coherent_m5.log` and `coherent_m5_xfit.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7c. |
| `coherent_perrow.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent` | R15.7d per-row scale head at `M = 3` (2026-12-06, `~13 min`), **not a gate row**: `log c_r² = w₀ + Σ_c w_c log v_c(x)` fitted on the deployed variances, `w_c = 0` recovering §R15.7c. Where used it is `1.499541 ± 0.107318` against the diagonal's `1.536305 ± 0.083042` (paired `−0.036764 ± 0.029491`, `1.3 se`) and `−0.013910 ± 0.024191` **against the joint head**, i.e. no gain at `M = 3`, where `3` members leave `2` degrees of freedom for a per-row level; fitted on the `240` fit rows it is `10.999413 ± 1.580118`, `7.2×` the diagonal. Closes `4.4%` of the `0.699443` ceiling gap against the joint head's `6.1%`. Every pre-existing line reproduces `coherent_joint.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7d. |
| `coherent_m5_perrow.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent 5` | R15.7d per-row head at `M = 5` (2026-12-06, `~20 min`), **not a gate row**: where used `0.663430 ± 0.003704` against the diagonal's `0.761931 ± 0.038002` (paired `−0.098501 ± 0.037498`, `2.6 se`) and the joint head's `0.724210 ± 0.016571` (paired `−0.060780 ± 0.018808`, `3.2 se`, all three families negative — the first arm to beat the joint head). Closes `18.6%` of the `0.231546` ceiling gap against `7.1%`, with a family spread six times smaller than the diagonal's. Fit split `9.038425 ± 0.299093` (`11.9×` the diagonal, intercepts `−7.2…−6.0` against the halves' `−6.3…−2.3`), so the gain is a where-used upper bound. Pre-existing lines reproduce `coherent_m5_joint.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.7d. |
| `coherent_ood_m5.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent ood 5` | R15.7d on the declared class holdout at `M = 5` (2026-12-06, `~20 min`), **not a gate row**: new campaign mode — teacher refit on the `180` classes-0..2 train rows, every head scored on the `90` class-3 rows, all lines carrying `split=ood`. Diagonal `0.984887 ± 0.034993`, joint where used `0.806686 ± 0.080063` (paired `−0.178201 ± 0.048507`, `3.7 se`), per-row where used `0.647139 ± 0.038781` (paired against the diagonal `−0.337748 ± 0.032055`, `10.5 se`; against the joint head `−0.159547 ± 0.051281`, `3.1 se`). Ceiling `0.208482` (`kl_xfit`), so the per-row arm closes `43.5%` of the gap and the joint head `23.0%`; the fit-split per-row is `11.320484 ± 1.264184`. The class holdout is where the deployed variance is most wrong, which is why every where-used arm gains most there. Full entry in `docs/PCNL_STATUS.md` §R15.7d. |
| `vote_vt_m3.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote` | R15.8c between-member variance term at `M = 3` (2026-12-06, `~12 min`), **not a gate row**: `W_c = mass_c/(damping + b_c/s²)` with `b_c` the within-claim variance about the voters' centroid and `damping ∈ {0.25, 1.0}` declared, at two rounds. All `18` cells are non-negative RMSE deltas against the mass-weighted control, largest `+0.003509` (`k=8, z=1, damping=0.25`) where claims actually merge; `z ≤ 0.5` is `≤ +0.00025` at `damping = 1.0`. `claims_mean` is identical to the control because the term re-weights claims rather than moving them. The `r15_8` control lines reproduce `vote_m3.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.8c. |
| `vote_ood_vt_m3.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote ood` | R15.8c on the class-holdout pair at `M = 3` (2026-12-06, `~14 min`), **not a gate row**: `35` of `36` cells are non-negative, the exception `−0.000007` (`id`, `k=1, z=0.5, damping=1.0`) being below the campaign's resolution; largest `+0.004260` (`ood`, `k=1, z=1, damping=0.25`). The `≥ 2 se` cells §R15.8a found at `k=8, z ∈ {0.25, 0.5}` keep their sign but shrink (`−0.000097` / `−0.000117` at `damping = 1.0`) and no cell improves. Control lines reproduce `vote_ood_m3.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.8c. |
| `vote_ood_vt_m5.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote ood 5` | R15.8c at `M = 5` on both splits (2026-12-06, `~16 min`), **not a gate row**: all `36` cells non-negative, `+0.000016…+0.007649`; the large cells are all `z = 1` (`+0.0055…+0.0076` at `damping = 0.25`, `+0.0013…+0.0019` at `damping = 1.0`) and `z ≤ 0.5` is `≤ +0.0009` (`≤ +0.00025` at `damping = 1.0`), i.e. the term acts exactly where the rule merges claims and it loses there. Control lines reproduce `vote_ood_m5.log` byte-identically. Full entry in `docs/PCNL_STATUS.md` §R15.8c. |
| `vote_ood_m3.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote ood` | R15.8a claim-and-vote on the class-holdout pair at `M = 3` (2026-12-06, `~11 min`), **not a gate row**: the teacher is refit on the `180` classes-0..2 train rows and both splits are scored against the uniform mixture (`ood 0.117228 ± 0.006510`, `id 0.102986 ± 0.006951`). On `ood` the campaign's only `≥ 2 se` cells appear — `k=8, z=0.25` `−0.000103 ± 0.000040` and `k=8, z=0.5` `−0.000173 ± 0.000043` — while `id` clears nothing (best `−0.001439 ± 0.000889`). `claims_mean` `2.63–2.96` of `3`, `k` inert, `rounds = 1` and `= 2` identical to every printed digit. Full entry in `docs/PCNL_STATUS.md` §R15.8a. |
| `vote_ood_m5.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- vote ood 5` | R15.8a at `M = 5` (2026-12-06, `~15 min`), **not a gate row**: uniform `ood 0.101055 ± 0.005552` / `id 0.086752 ± 0.002451`; the `M = 3` significant cells do not replicate (`k=8, z=0.25` `−0.000040 ± 0.000112`, `z=0.5` `+0.000121 ± 0.000153` — sign flip), best cell `0.36 se`, worst `+0.002015 ± 0.001089` at `k=1, z=1.0`, so widening the radius hurts on `ood` too (`+0.000773 → +0.000946 → +0.002015`). `claims_mean` `3.61–4.84` of `5`. The `vote` ID campaign replays byte-identically to `vote_m3.log`. Full entry in `docs/PCNL_STATUS.md` §R15.8a. |
| `coherent_m5.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent 5` | R15.7 `ξ` head at `M = 5` (2026-12-06, `~20 min`), **not a gate row**: the correction rounds are skipped because they do not depend on `M`. With four degrees of freedom instead of two the test-row member correlation is larger and better resolved (`+0.287 ± 0.073`, row `sd 0.458`), while the fit-row pooled shape stays negative (`−0.127/−0.067/−0.048`), so the shared head still *costs* KL (`13.282428 ± 1.006256` against `12.626660 ± 0.817592` diagonal, and `0.802577 ± 0.055028` against `0.761931 ± 0.038002` with the `x`-conditioned scales, worse in all three families). The oracle-scale control is `0.281460`, so about a third of the residual is scale even here. Full entry in `docs/PCNL_STATUS.md` §R15.7. |
| `coherent_draws.log` | `cargo run --offline --release -p pcnl --example r15_distill_gap -- coherent` | R15.7 `ξ` head and the R15.1 correction rounds (2026-12-06, `~13 min` on 12 cores), **not a gate row** — the two ID campaigns share §R15.1's `240/120` split and teacher. The `ξ` arm is a measured negative in the reverse direction: with row scales held fixed the shared correlation shape *costs* KL, `22.611232 ± 3.152012` against the marginal `21.744236 ± 3.210652` under the legacy `SpreadHead` and `1.571397 ± 0.074968` against `1.536305 ± 0.083042` under the `x`-conditioned `gauss-kl` scales, worse in all three families, because the pooled fit-row correlation is negative (`−0.115`/`−0.092`/`−0.043`) while the test rows average `+0.177 ± 0.062` with row `sd 0.697`. The `M = 5` variant (`coherent_m5.log`) repeats the negative with a better-resolved positive test correlation. The residual is scale, not shape: the target's own diagonal gives `0.732`, and `SpreadHead`'s scales are `0.024` against a target RMS spread of `0.089–0.119`. The four correction rounds are inside one `_se` of round 0 on `rmse_delta` (`+0.0064`, `−0.0223`, `−0.0055`, `−0.0015`) and `nll_delta`, and the re-selection never moves (`jaccard_vs_prev = 1.000` in all nine transitions). Full entry in `docs/PCNL_STATUS.md` §R15.7. |
| `policy_scaling.log` | `cargo run --offline --release -p pcnl --example r15_policy_scaling` | first transformer-policy campaign: the softened RL tier reaches `in_region = 0.500` while pCNL stalls (`0/80`, identical to its starts); the hard-constrained arm is feasible by construction (`in_region = 1.000`, `feasible_all = true`, `80/80` accepted) but buys no return (`−0.0071 ± 0.0079` / `−0.0018 ± 0.0056`) and keeps only `TV 0.0437` of the knee arm's `0.1309` diversity while `heldout_nll` rises to `2.04`; distillation onto the teacher's visited states reaches `KL 0.002756` (visitation-weighted) / `0.068018` (uniform) with Pinsker-scaled bounds `3.10` / `15.51` return units, far below R14's vacuous uniform `55.58`, but the students route worse (`−0.1650 ± 0.0771` paired); the `κ_R × H` descent curve is non-monotone — all reported verbatim as **negative** results |

Replay-gated by `scripts/check-pcnl-r15-gates` (a thin wrapper over the R14
comparator; each row carries this directory as a fourth field, and the R15.1,
R15.2 and R15.3 groups each share one example, selected by a fifth field).
Nine rows live here:

- `policy-scaling` (R15.4) — `--check-manifest` asserts the shape: four arms ×
  two families, four constrained members each carrying `jittered_start_nll=`
  and `member_rhat=`, two feasible campaigns, four distillation rows, eight
  curve cells, `runtime_ok`; the default run replays and compares exactly (`50`
  summary lines, `~3.2 min` on 12 cores).
- `distill-gap` (R15.1) — `--check-manifest` asserts the frozen protocol line
  (240/120 split, three members, three seed families, 400 Adam steps), the
  pinned manifest identity, all eight arms scored in each of the three families,
  the five aggregate metrics per arm, the three per-transfer KL rows
  (`knee=true` only for the SWA arm, `params=25636` only for the compressed
  one), the Kish ESS/weights comparator, the per-family teacher losses and
  `runtime_ok`; `--compare-only` compares its `94` summary lines. Replay it with
  `./scripts/check-pcnl-r15-gates distill-gap` — a full campaign, so it is a
  `SLOW_ROWS` entry, not a per-push row.
- `distill-ood` (R15.1 class-holdout, same example with the `ood` argument) —
  `--check-manifest` asserts the frozen class-holdout protocol line (held-out
  class `3`, `180`/`90`/`90` rows), its own manifest identity (`pool_size 360`,
  so an ID-pool log cannot satisfy it), both splits scored for all eight arms
  with the OOD row carrying `fidelity_ood=`, each aggregate metric exactly once
  per split (OOD also `transfer_rmse` and `fidelity_ood`), the two-split KL rows
  and `runtime_ok`; `--compare-only` compares its `158` summary lines. Replay
  with `./scripts/check-pcnl-r15-gates distill-ood` (`~13 min` on 12 cores).
- `categorical-kl` (R15.2, no argument) — `--check-manifest` asserts the frozen
  protocol line *and* the `r15_2=embedding_protocol` line (prior sd, `τ` rule,
  hit-and-run budget), all four `campaign=` rows (`ood_rows=0` for the ID
  campaigns, `162/90/90` for the holdouts), all nine scored arms (the seven
  fitted + `point-fit` + `satisficing-hitrun`) for all three families in each of
  the six cells, `80` aggregate cells per cell with both the per-arm (`8`, now
  including `jsd_teacher`) and per-metric (`10`) totals pinned, the
  temperature/importance/SWA rows, the `12` `point_fit` and `12` `hitrun` rows,
  the `18` teacher rows and `runtime_ok`; `--compare-only` compares its `727`
  summary lines. Replay with `./scripts/check-pcnl-r15-gates categorical-kl`.
- `categorical-kl-cos` (R15.2, fifth field `cosine`) — `--check-manifest`
  asserts the frozen protocol line, the three `train_pairs=45 ood_pairs=19`
  split rows (a relabelled-input log keeps the two splits' KL/TV identical, so
  these are pinned), the `3 × 2 × 3` arm grid and `5 × 2 × 3` aggregate grid
  (`jsd_teacher` is the fifth metric), and `runtime_ok`; `--compare-only`
  compares its `53` summary lines. Replay with
  `./scripts/check-pcnl-r15-gates categorical-kl-cos` (`~60 s`).
- `shell-geometry` (R15.3, no argument) — `--check-manifest` asserts the frozen
  protocol line (fit rows, the three declared widths, the exact `κ` ladder,
  `τ` rule, warm/hit-and-run/pCN budgets), one `reference` and one `cost` row
  per width with `warm_stop=` recorded, all `18` sweep rows at their exact `κ`
  (`pcn_accept`, `hitrun_accept`, `evals`, `excess`, `in_region`, `acf1`, `step`
  all present) and `runtime_ok`; `--compare-only` compares its `26` summary
  lines. The `r15_3=cost` row's three timings are host-timed and blanked by the
  comparator; the shape check instead pins a `speedup` floor of `2×` (measured
  `5.14` / `5.02` / `6.94×` — a replay under CPU load moved them to `~6.3×`). Replay with `./scripts/check-pcnl-r15-gates shell-geometry` (`~4 min`).
- `shell-compare` (R15.3, fifth field `compare`) — `--check-manifest` asserts the
  frozen protocol line (`180`/`90`/`90` rows, `params=57378`, `rank=2`,
  `split_steps=200`, `β_z`, the `β_w = 1/√p` rule, `ω`, `σ_w`, the relative S10
  temperature rule), three `basis` rows with `gram_error`, three rows for each
  of the three split arms, the `teacher` rows carrying the shell verdict
  (`plain_in_region`/`sub_in_region` over `40`), nine arms × two splits × three
  seeds of `arm` rows, `54` aggregate rows and `runtime_ok`; `--compare-only`
  compares its `125` summary lines. Replay with
  `./scripts/check-pcnl-r15-gates shell-compare` (`~10 min`).
- `shell-flat` (R15.3d, fifth field `flat`) — same example and protocol as
  `shell-softplus`, with `Hinge::FlatSoftplus` (`ψ = ψ′ = 0` inside the set, a
  `C²` ramp `ψ′ = (1 − e^{−u/δ})²` outside).  `--check-manifest` asserts the
  frozen `flat_protocol` line (`tau_rule=entry_plus_ref_sd_sqrt_kappa
  sd_factor0=0.5`), three `flat_reference` rows carrying the *same* pinned
  `tau_ref20=` values as the softplus log, `81` `flat_seed` rows, all `27` `flat`
  cells at their exact `(shape, κ, δ)`, nine `flatlaw` fits, the `start_u` groups
  of the per-`κ` placement (`−2.589359/−2.332611/−8.305179`,
  `−0.818827/−0.737636/−2.626328`, `−0.258936/−0.233261/−0.830518`), and the
  measured straddle: `enter_steps=0` in all `27` (the entry no longer descends),
  `layer > 0` in all `27`, `outer = 0` in all `27`, `layer ≥ 0.5` in `12`, the
  softest cell at `inside = 0`/`layer = 1` (`w4 κ = 20 δ = 20`), the narrowest
  stiff cells at `layer = 0.0417 ± 0.0083` (`w8 κ = 2·10³ δ = 2`) and
  `0.1083 ± 0.0363` (`w16 κ = 2·10³ δ = 2`), two zero-crossing cells out of `27`,
  and no `flatlaw` slope above `0.5` in magnitude (the largest is
  `w4 κ = 20` `0.3995 ± 0.0927` at `r² = 0.99`); `--compare-only` compares its `122` summary
  lines. Replay with `./scripts/check-pcnl-r15-gates shell-flat` (`< 12 min`).
  Full tables in `docs/PCNL_STATUS.md` §R15.3d and §R15.3e.
- `shell-softplus` (R15.3, fifth field `softplus`) — `--check-manifest` asserts
  the frozen protocol line (`α = 0.005`, `tau_alpha = 0.05`, `sd_factor0 = 0.5`,
  the three seed families `101/202/303`, the `τ` rule and the `κ`/`δ` ladders,
  `200` draws),
  three `soft_reference` rows carrying `entry_loss=`/`ref_sd=`/`tau_ref20=`/`alpha_ref=0.05`,
  `81` `soft_seed` rows (three chains per cell), all `27` `soft` aggregate cells
  at their exact `(shape, κ, δ)` with the `_se`/`layer_max` fields, nine
  `softlaw` fits, the three pinned `τ` values verbatim (so the pinning cannot
  silently re-couple to the campaign tilt), the measured negative (`inside =
  1.0000`, `layer = 0`, `outer = 0` in all `27` cells) and the one resolvable `δ`
  slope (`w16`, `κ = 200`, above `1`); `--compare-only` compares its `122`
  summary lines. Replay with `./scripts/check-pcnl-r15-gates shell-softplus`
  (`< 12 min`: three chains per cell).

`--compare-only` matches the row name exactly (the prefix match used elsewhere
would sweep `categorical-kl` into `categorical-kl-cos`); `--check-manifest` and
`--list` still accept prefixes.

`latency_ms` is host-timed and is blanked by the comparator (like the
`wall_clock_s` lines), as are the R15.3 `cost` row's `energy_ms`,
`energy_and_grad_ms` and `speedup`, so an exact replay is a claim about every
measured number and not about the timer.

Recorded 2026-11-30 on `x86_64` (rustc 1.99.0, 12 cores); the leading `#` lines
are provenance and are not compared by anything. Two consecutive replays of the
command produce byte-identical summary lines apart from `wall_clock_s`. The
example seeds every draw, and its `visitation` map is a `BTreeMap`, so the
visitation weighting is order-stable. Only one host was available, so the
`x86`-machine half of the reproducibility check was done by codegen instead:
rebuilding with `RUSTFLAGS=-Ctarget-cpu=x86-64-v2` (no FMA/AVX-512) reproduces
all `50` summary lines except `wall_clock_s`. The constrained arm's numbers in
this log are the *adaptive trust radius* ones — the step is persistent and is
shrunk when a move consumes more than `slack_target` of the remaining `τ − L` —
with a *per-member feasible start* (before its run each member takes a short
random walk — radius `0.25` in 680-dimensional parameter space, `24` attempts,
seed `family·7919 + 700 + k` — and commits only moves that keep `L ≤ τ`) and a
*per-member return estimate*: member `k` maximises `R̂` on fold `k` of a
seeded Fisher–Yates permutation of the 192 training transitions
(`RETURN_FOLDS = 2`, seed `family·7919 + 4000`), while `L` and `τ` stay on the
full corpus.  The four start NLLs are all distinct (`0.425048`, `0.390946`,
`0.383463`, `0.385593`), and mean member TV moved `0.0095 → 0.0245 → 0.0437`
across the start and fold steps (`701` `0.0089 → 0.0444 → 0.0374`, `702`
`0.0102 → 0.0045 → 0.0500`), with every member still feasible and still ending
at `L ≈ τ` (`0.44448`–`0.44461`) — the wall is where `R̂` is maximal, so that
part is the objective.  Four diagnostics bound the claim: a full-`n` bootstrap
draw instead of folds reached only `TV 0.0259`, ten times the move budget
(`moves: 400`, not recorded) lowered it to `0.0189`, holding the trust
radius at wall contact reached `0.0247` while failing a `constrained.rs` test,
so it was reverted, and finer folds (`RETURN_FOLDS = 4`, 48 transitions per
member fold) lowered it to `0.0415` with `nll_mean` unchanged (`0.44460`), so
that was reverted too.  The pre-adaptation run (`40/40` accepted, `TV 0.0021` /
`0.0029`), the shared-start run (`TV 0.0095`) and the bootstrap run (`0.0259`)
are in git history and in the 2026-11-30 revisions of `docs/PCNL_STATUS.md`
§R15.4.

**Declared before the run.** Corpus `24/8/8` trajectories of horizon `8`
(192 train transitions, 64 test); per-step policy (RTG bins `1`, no return
conditioning, so training and evaluation are the same conditional);
`τ = 0.444632` from the 200-step warm-started ensemble's mean NLL and
`R_floor = mean R̂ + 0.03`, both fixed before any chain ran; `κ = 200`,
`α = 0.05`, `κ_R = 15 000`, `γ = 0.95`, `H = 2`; two seed families (`701`,
`702`) × two members; hit-and-run `120` moves / pCNL `40` steps; constrained
moves `40` with start radius `0.25` and `RETURN_FOLDS = 2`; distillation `800`
Adam steps at `lr = 0.02` on the teacher's visited states.

**What is not claimed.** No Lean obligation (`timepiece/pcnl.md` S0–S6) was
compiled or checked; the constrained arm is the feasibility-preserving
optimization sampler (not a `π`-invariant kernel), and family `702`'s start had
to be repaired by supervised descent before it; "same" and "compressed"
students are width variants of one DT architecture, not two architectures; and
the curve is a 600-step SGD probe of the objective, not a sampler result.  The
shape check runs per push; the byte-exact replay runs in the self-hosted
`r14-slow-rows-exact` job, which has never executed because no `r13-reference`
runner is registered.
