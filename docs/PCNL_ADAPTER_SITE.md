# The adapter site across widths (measured)

**What this is.** A short record of one measured question from
[`pcnl/RESEARCH_PLAN.md`](../pcnl/RESEARCH_PLAN.md), open item 1: *is one shared
adapter site enough as the hidden width grows?* The plan holds the declarations and
the run sections; this page holds the reading, the numbers and the one qualifier a
reader needs before quoting them.

Run it with:

```text
cargo run --offline -p pcnl --example adapter_site -- 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
cargo run --offline -p pcnl --example adapter_site -- 48     # the sign census, no training
cargo run --offline -p pcnl --example adapter_site -- 49     # the diversity census, no training
cargo run --offline -p pcnl --example adapter_site -- 50     # the off-arm diversity census, no training
```

Each stage writes its own log under `logs/pcnl_hap_gates/`. Stages `37`–`43` truncate their
log first; Stages `44`, `45` and `46` append one log per base seed, and Stage `47` writes one
log for its single new seed. Stages `48` and `49` write one log and read the others; they
train nothing.

## The three sites

| site | trainable parameters | what it is |
|---|---|---|
| `site1` | `4(r(d+h))` with `r = 4`, plus the readout | rank-4 adapter on the first layer `W_1`, readout refitted |
| `readout` | the readout only | `ΔW_1 = 0`, readout refitted |
| `full` | the whole `W_1`, plus the readout | the matched full-fit comparator |

The gate is G1's predeclared tolerance: the family-clustered mean of `site − full` test
NLL must be at most `0.02`. A negative value means the cheap site is **better** than the
full-fit arm.

## What was measured

| stage | base | widths | result |
|---|---|---|---|
| 33 | `12` steps | `32`, `64`, `128` | **VOID** — the base classifies every fit row (`1.0000`) |
| 34 | `2` steps | `32`, `64`, `128` | `site1` within tolerance everywhere; `readout` fails at `32`/`64`, passes at `128` |
| 35 | `300` steps, all `240` fit rows | `192`, `256` | **VOID** — the base interpolates all `240` rows (acc `1.0000`, NLL `0.0000`) |
| 36 | `300` steps, `120` of the `240` rows | `192`, `256` | all three gates **PASS**; both cheap sites better than `full` |
| 37 | `300` steps, `120` of `240` | `160` | all three gates **PASS**; deficit already negative |
| 38 | `300` steps, `120` of `240` | `320`, `384` | all three gates **PASS**; the deficit keeps growing |
| 39 | `300` steps, `120` of `240` | `128` | all three gates **PASS**; both deficits small, so the crossing is below `128` |
| 40 | `300` steps, `120` of `240` | `512` | all three gates **PASS**; `site1` flat, the readout's edge falls back |
| 41 | AG News, `300` steps, `120` of `240` | `160`, `256` | all three gates **PASS** at both; the same signs as 20NG4 |
| 42 | `300` steps, `120` of `240` | `96`, `64` | all three gates **PASS**; both deficits larger than at `128`, so the shape is not monotone |
| 43 | `300` steps, `120` of `240` | `48`, `32` | all three gates **PASS**; the readout's edge shrinks but never turns positive |
| 44 | `300` steps, `120` of `240`, base seeds `3301`/`4401` | `96`, `128`, `160` | all gates **PASS** on both seeds; the `128` dip holds on `3301` and fails on `4401` |
| 45 | `300` steps, `120` of `240`, base seeds `3301`/`4401` | `384`, `512` | all gates **PASS** on both seeds; the `512` turnover appears on neither |
| 46 | `300` steps, `120` of `240`, base seeds `3301`/`4401` | `32`, `48` | all gates **PASS** on both seeds; every readout cell is negative, the bottom slope moves with the seed |
| 47 | `300` steps, `120` of `240`, base seed `5501` (new) | `96`, `128` | all gates **PASS**; the readout is still better at `96` and narrows at `128`, so both declared clauses hold |
| 48 | re-read of the eleven deployed-arm logs (no training) | every width above | all three gates **PASS**; `52` of `54` arm cells keep a cheap site ahead, the `2` exceptions are `4401`/`96` and inside tolerance |
| 49 | re-read of the same eleven logs (no training) | every width above | G49a–G49c **PASS**, G49d **FAIL**; `site1` TV stays positive and above `full` in all `81` family comparisons, and the wide band is `7`–`11`% *higher* than the narrow band |
| 50 | re-read of the four other site logs (no training) | Stage 34 `32`–`128`; Stage 41 `160`, `256`; Stage 33 void | G50a–G50c **PASS** on `5` cells; G50d **FAIL** (declared `>= 15` cells, measured `5`) |

Measured differences, nats of test ensemble NLL (negative = cheap site better):

| width | `site1 − full` | `readout − full` | base fit acc |
|---|---|---|---|
| `32` (2-step base) | `+0.0192` | `+0.2882` | `0.8472` |
| `64` (2-step base) | `+0.0085` | `+0.0639` | `0.8843` |
| `128` (2-step base) | `+0.0138` | `−0.0203` | `0.8750` |
| `32` | `−0.0247` | `−0.0414` | `0.9458` |
| `48` | `−0.0291` | `−0.0746` | `0.9458` |
| `64` | `−0.0636` | `−0.1028` | `0.9458` |
| `96` | `−0.0591` | `−0.0979` | `0.9333` |
| `128` | `−0.0449` | `−0.0530` | `0.9333` |
| `160` | `−0.0984` | `−0.1275` | `0.9417` |
| `192` | `−0.0809` | `−0.1475` | `0.9542` |
| `256` | `−0.1608` | `−0.2028` | `0.9292` |
| `320` | `−0.1903` | `−0.2648` | `0.9417` |
| `384` | `−0.1972` | `−0.2689` | `0.9417` |
| `512` | `−0.1989` | `−0.1660` | `0.9417` |

The rows below are the reseeds; they are **not** on base seed `2201`, so they do not join the
table above.

Two reseeds of the `96`/`128`/`160` cells (Stage 44, same arm, the base seed changed):

| seed | width | `site1 − full` | `readout − full` | base fit acc |
|---|---|---|---|---|
| `3301` | `96` | `−0.0366` | `−0.0520` | `0.9667` |
| `3301` | `128` | `−0.0287` | `−0.0240` | `0.9458` |
| `3301` | `160` | `−0.0252` | `−0.0426` | `0.9625` |
| `4401` | `96` | `+0.0008` | `+0.0111` | `0.9500` |
| `4401` | `128` | `−0.0328` | `−0.1129` | `0.9583` |
| `4401` | `160` | `−0.0804` | `−0.1653` | `0.9333` |

Two reseeds of the `384`/`512` cells (Stage 45, same arm, the base seed changed). The base fits
badly at these widths, so its NLL is shown too:

| seed | width | `site1 − full` | `readout − full` | base fit acc | base fit NLL |
|---|---|---|---|---|---|
| `3301` | `384` | `−0.0060` | `−0.0220` | `0.9208` | `0.4768` |
| `3301` | `512` | `−0.1048` | `−0.1746` | `0.9375` | `0.5250` |
| `4401` | `384` | `−0.0101` | `−0.0190` | `0.9333` | `0.5681` |
| `4401` | `512` | `−0.0413` | `−0.0780` | `0.9125` | `1.4372` |

Two reseeds of the `32`/`48` cells (Stage 46, same arm, the base seed changed):

| seed | width | `site1 − full` | `readout − full` | base fit acc |
|---|---|---|---|---|
| `3301` | `32` | `−0.0250` | `−0.0523` | `0.9583` |
| `3301` | `48` | `−0.0260` | `−0.0292` | `0.9625` |
| `4401` | `32` | `−0.0199` | `−0.0393` | `0.9500` |
| `4401` | `48` | `−0.0222` | `−0.0422` | `0.9542` |

One reseed of the `96`/`128` cells on a fourth seed that no earlier stage uses (Stage 47, same
arm):

| seed | width | `site1 − full` | `readout − full` | base fit acc |
|---|---|---|---|---|
| `5501` | `96` | `−0.0687` | `−0.1344` | `0.9500` |
| `5501` | `128` | `−0.0744` | `−0.1202` | `0.9583` |

AG News, same arm (base fit accuracy `0.9250` at both widths; the absolute NLLs are higher
than on 20NG4, so only the differences compare across corpora):

| width | `site1 − full` | `readout − full` |
|---|---|---|
| `160` | `−0.0210` | `−0.1670` |
| `256` | `−0.0771` | `−0.2154` |

## The headroom qualifier

The width comparison has meaning only when the base has **fit headroom**, that is, when
it does not classify every row the members train on.

* A `12`-step base already fits every fit row at `32`–`128` (Stage 33), and a `300`-step
  base fits all `240` rows at `192`/`256` (Stage 35). Both give `VOID`.
* The fixture `docs/fixtures/ultrabert_20ng4_embeddings.safetensors` holds `240` train
  and `120` test rows. That is the row cap, so "use more rows" cannot create headroom at
  the deployed budget.
* Stage 36 keeps the deployed `300`-step budget but gives the base a stratified `120` of
  the `240` rows; the members and every metric still use all `240`. That is the arm every
  width above `128` is measured on.

So the honest claim is: **one shared first-layer site is enough at `h ∈ {32, …, 512}` on base
seed `2201`, with the base's step budget and its row count stated.** At `128` and at every width from
`160` to `512` the full-fit arm is *worse* than both cheaper sites, and its deficit grows up
to `384`.

The two cheap sites do not stay together. From `128` to `384` the refit readout has the
larger advantage; at `512` `site1` is flat at `−0.199` while the readout's edge falls back to
`−0.166`, so the rank-4 adapter is the better cheap site there. Any statement of the form
"the readout is the cheaper site" must name the width.

The advantage is **not monotone in the width** on base seed `2201`. It is narrowest at `128`
(Stage 42: `−0.064`/`−0.103` at `64`, `−0.059`/`−0.098` at `96`, then `−0.045`/`−0.053` at
`128`). **The dip is base-specific:** Stage 44 repeated the three cells on base seeds `3301`
and `4401`. On `3301` the readout's edge is again smallest at `128` (`−0.024` against `−0.052`
and `−0.043`), and Stage 47 finds the same on the new seed `5501` (`−0.120` at `128` against
`−0.134` at `96`). On `4401` it is the opposite: `+0.011` at `96`, `−0.113` at `128`, `−0.165`
at `160` — a rising slope. So a "narrower width means a smaller advantage" reading is wrong,
and a "the dip sits at `128`" reading is also wrong: the dip appears on three seeds of four
and fails on the fourth, so the base decides whether it exists at all.

The `512` turnover from Stage 40 does not survive a reseed either. Stage 45 repeated `384` and
`512` on seeds `3301` and `4401`, and on both the readout's edge is **larger** at `512`
(`−0.022`→`−0.175` and `−0.019`→`−0.078`), not smaller. So the turnover is one base's
feature: it appears on neither reseed seed, while the `128` dip appears on three seeds of four.

What is left is the **sign**: the cheap sites beat the full-fit arm in `52` of `54` arm cells
(Stage 48 counts them below), and the two exceptions are one base at one width. The size of the
margin is not a function of the width. At one width, across three
seeds, the readout's edge ranges from `−0.019` to `−0.269`, which is wider than the whole width
trend on one seed. Two of the new `384` cells are near the `0.02` tolerance, so on those bases
the full-fit arm is nearly as good at that width.

The same reseed moves the **crossing**. On seed `4401` the readout's edge is already `+0.011`
at `96`, so the full-fit arm wins there, while on seed `2201` it is `−0.098` at `96` and still
`−0.041` at `32`. So a crossing statement must name the base seed, not only the width.

At the bottom of the range the **sign does not move**. Stage 46 measured `32` and `48` on both
reseed seeds: all four readout cells are negative (`−0.052`/`−0.029` on `3301`,
`−0.039`/`−0.042` on `4401`), so the cheap sites beat the full-fit arm there on every seed
measured. The *shape* does move: on `2201` and `4401` the edge narrows toward `32`, and on
`3301` it is widest at `32` — the same base-dependence as the `128` dip and the `512` turnover.
The adapter's cell at `4401`/`32` (`−0.0199`) is `0.0001` inside the `0.02` tolerance, the
narrowest adapter advantage on this arm.

At the top of the range the spread is **one-sided**. Stage 47 put `96` and `128` on seed
`5501`, which no earlier stage used, and both cells are negative and far from the tolerance
(`−0.134` and `−0.120` for the readout). So on seeds `2201`, `3301` and `5501` the cheap sites
still win at `96`, and only seed `4401` has the full-fit arm ahead there. The crossing is
therefore not a width: it is below `96` on three of the four bases measured and below `96` only
in the sense that no measured cell above `96` is positive. A reader who wants one number must
quote it with its base seed.

## Every cell, counted (Stage 48)

Stage 48 reads the eleven deployed-arm logs of Stages 36–47 at once and counts; it trains
nothing. A *cell* is one base seed at one width. Each cell holds two differences, `site1 − full`
and `readout − full`, each the plain mean over the three families, `0.02` tolerance unchanged.

| | count |
|---|---|
| cells (base seed × width) | `27` |
| arm cells (cells × two cheap arms) | `54` |
| arm cells with a cheap site ahead | `52` |
| arm cells with the full-fit arm ahead | `2` |
| seeds covered | `2201`, `3301`, `4401`, `5501` |
| widths covered | `32`, `48`, `64`, `96`, `128`, `160`, `192`, `256`, `320`, `384`, `512` |

Both exceptions are the **same seed at the same width**:

| seed | width | `site1 − full` | `readout − full` | inside `0.02`? |
|---|---|---|---|---|
| `4401` | `96` | `+0.0008` | `+0.0111` | yes, both |

The adapter's largest cell over the whole census is `+0.0008`, so the worst the rank-4 site ever
does is `0.0008` nats worse than training the whole first layer. Six arm cells sit inside the
`0.02` tolerance: the two above, plus `4401`/`384` (`−0.0101`, `−0.0190`), `4401`/`32`
(`−0.0199`) and `3301`/`384` (`−0.0060`).

The census corrects two sentences that earlier sections carried. It is **not** true that "no
measured cell turns positive" (two do, both at `4401`/`96`), and it is **not** true that the
adapter arm has no exception (it has one, `+0.0008`, at the same cell). The correct closing
statement is the count: on every base and width measured, the two cheap sites are better than
the full-fit arm except at one seed and one width, where the full-fit arm leads by less than the
tolerance.

## Diversity across the widths (Stage 49)

Stage 49 answers the proxy part of §10 item 2: does function-space diversity survive as the
width grows? It re-reads the same eleven deployed-arm logs as Stage 48 and takes the
family-mean `pairwise_tv` on the test rows for each of the `27` cells. The `readout` arm is
exactly `0.00000` in every cell (it is one model), so the metric separates its arms.

| seed | narrow band (`<= 128`) | wide band (`>= 256`) | wide / narrow |
|---|---|---|---|
| `2201` | `0.01099` (`5` cells) | `0.01183` (`4` cells) | `1.076` |
| `3301` | `0.00763` (`4` cells) | `0.00850` (`2` cells) | `1.114` |
| `4401` | `0.01558` (`4` cells) | `0.01662` (`2` cells) | `1.067` |

Seed `5501` has only narrow-band cells (`96`, `128`); width `160` is in neither band.

Four gates were declared. **G49a** (every scored cell has `site1` mean TV `> 0`) **passes**:
the smallest is `0.00648` at `3301`/`128`. **G49b** (`site1` TV `>=` `full` TV in every
family of every cell) **passes**: `81` of `81` comparisons, with `full`'s mean TV from
`0.00095` to `0.00308` (a typical factor of `5`–`12` against `site1`). **G49c** (at least
`20` scored cells) **passes** at `27`. **G49d** (wide-band mean `<` narrow-band mean on each
seed with both bands) **fails** on all three seeds: the wide band sits `7`–`11`% **above**
the narrow band, not below. That was my declared prediction and it was wrong (deviation
xliii).

So on this proxy the adapter's diversity does not vanish or collapse with width: it is flat
across `32`–`512`, with a small rise in the wide band. Item 2 stays open for real model
scale: T1 is a proxy, the widths are `32`–`512`, and the fixture holds `240` train rows.

## Diversity off the deployed arm (Stage 50)

Stage 50 repeats the Stage 49 check on the four site logs outside the deployed 20NG4 arm:
Stage 34 (weak `2`-step base, `32`–`128`), Stage 41 (AG News, `160`/`256`), and the two void
stages 33 and 35. A cell is one `(source stage, width)` with the three families inside it.
Stage 33's `3` cells are void (`base_fit_acc` `1.0000`), and Stage 35 has only base rows, so
`5` cells are scored.

| source | width | `site1` mean TV | `full` mean TV | `readout` mean TV | site1 `>=` full families |
|---|---|---|---|---|---|
| 34 | `32` | `0.03135` | `0.00292` | `0.00000` | `3`/3 |
| 34 | `64` | `0.01813` | `0.00199` | `0.00000` | `3`/3 |
| 34 | `128` | `0.01908` | `0.00297` | `0.00000` | `3`/3 |
| 41 | `160` | `0.02096` | `0.00277` | `0.00000` | `3`/3 |
| 41 | `256` | `0.02262` | `0.00204` | `0.00000` | `3`/3 |

**G50a** (every scored cell `site1` mean TV `> 0`) **passes** (smallest `0.01813`). **G50b**
(`site1` TV `>=` `full` TV in every family of every scored cell) **passes** (`15` of `15`
comparisons). **G50c** (`readout` mean TV exactly `0.0`) **passes**. **G50d** (at least `15`
scored cells: `>= 9` from Stage 34 and `>= 6` from Stage 41) **fails** at `5` scored cells
(`3` from Stage 34, `2` from Stage 41). The cause is the declaration, not the logs: I counted
family-width rows as cells, while the recipe defines a cell as one stage and width, so the
`9`/`6` counts could never be reached (deviation xliv). The gate stays `FAIL` as declared.

So off the deployed arm the three TV clauses hold in every scored cell, but on `5` cells:
this is a small confirmation, not the powered one the stage declared. It adds no width-trend
claim (the weak base stops at `128`; AG News measures only `160`/`256`).

## Two limits

* **The readout arm is one model, not an ensemble.** Its only parameters are the readout,
  which depends on the base and not on the seed, so its three members are identical
  (`pairwise_tv = 0.00000`). Diversity results about it are vacuous.
* **The crossing is not located, and it is not one number.** Stage 34's `128` cell is on the
  `2`-step base and Stage 37's `160` cell is on the half-base arm, so those two cells cannot be
  joined into a crossing. On base seed `2201` the deficit is negative at `128`, `96`, `64`,
  `48` and `32`, so the crossing lies below `32` on that seed, and no stage measures a lower
  width. On seed `4401` the readout's edge is already `+0.011` at `96`. The weak base's
  `+0.288` readout cell at `32` is a different base again. Stage 46 extends the bottom to the
  two reseed seeds and all four cells are negative, so the **lower bound is the same on every
  seed of this arm** — below `32` — and the base-dependence is in the upper end only. Stage 47
  shows that end is one-sided: the cheap sites win at `96` on three of four seeds, and only
  `4401` has the full-fit arm ahead at `96`. Stage 46 also shows that the shape between `32`
  and `48` moves with the seed (`3301` is widest at `32`, `4401` at `48`), so a slope read from
  one base is not a width result. Stage 48's census names the exceptions the limit rests on:
  `2` of `54` arm cells, both at `4401`/`96`, both inside the `0.02` tolerance.
* **Diversity is a T1 proxy.** Stage 49 measures pairwise TV on test rows of a `240`-row
  embedding fixture at widths `32`–`512`, and Stage 50 adds `5` scored off-arm cells (weak
  base and AG News). It cannot answer item 2 at real model scale, and Stage 50's declared
  power gate failed through a row-versus-cell miscount.
* **Two corpora, not two datasets.** Both fixtures are `60`-per-class subsets of `240` train
  rows. AG News agrees on the signs at `160` and `256`, which shows the ordering is not
  specific to 20NG4; it does not show it holds on the full datasets.

## Other documents

* [`pcnl/RESEARCH_PLAN.md`](../pcnl/RESEARCH_PLAN.md) — Stage 33–50 declarations, run
  sections and deviations (xxxiv–xliv).
* `pcnl/tests/log_replay.rs` — the replay tests that recompute every verdict in these
  logs from their own rows.
* [`docs/PCNL_STATUS.md`](PCNL_STATUS.md) — the pCNL sampler record; a different track,
  not the source of these numbers.
