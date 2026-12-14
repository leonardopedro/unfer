# The adapter site across widths (measured)

**What this is.** A short record of one measured question from
[`pcnl/RESEARCH_PLAN.md`](../pcnl/RESEARCH_PLAN.md), open item 1: *is one shared
adapter site enough as the hidden width grows?* The plan holds the declarations and
the run sections; this page holds the reading, the numbers and the one qualifier a
reader needs before quoting them.

Run it with:

```text
cargo run --offline -p pcnl --example adapter_site -- 33 34 35 36 37 38
```

Each stage truncates and writes its own log under `logs/pcnl_hap_gates/`.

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

So the honest claim is: **one shared first-layer site is enough at `h ∈ {32, …, 512}`,
with the base's step budget and its row count stated.** At `128` and at every width from
`160` to `512` the full-fit arm is *worse* than both cheaper sites, and its deficit grows up
to `384`.

The two cheap sites do not stay together. From `128` to `384` the refit readout has the
larger advantage; at `512` `site1` is flat at `−0.199` while the readout's edge falls back to
`−0.166`, so the rank-4 adapter is the better cheap site there. Any statement of the form
"the readout is the cheaper site" must name the width.

The advantage is also **not monotone in the width**. It is narrowest at `128` (Stage 42:
`−0.064`/`−0.103` at `64`, `−0.059`/`−0.098` at `96`, then `−0.045`/`−0.053` at `128`), so a
"narrower width means a smaller advantage" reading is wrong. The base fits best at `64`
(`0.9458`), so the width axis mixes two effects: how well the base fits, and how much the
full-fit arm overfits.

## Two limits

* **The readout arm is one model, not an ensemble.** Its only parameters are the readout,
  which depends on the base and not on the seed, so its three members are identical
  (`pairwise_tv = 0.00000`). Diversity results about it are vacuous.
* **The crossing is not located.** Stage 34's `128` cell is on the `2`-step base and
  Stage 37's `160` cell is on the half-base arm, so those two cells cannot be joined into a
  crossing. On the half-base arm the deficit is already negative at `128` (`−0.045` for
  `site1`, `−0.053` for `readout`), also at `64`, `96`, `48` and `32`, so the crossing lies
  below `32` and needs a lower width on the same arm. No stage runs one. The weak base's
  `+0.288` readout cell at `32` is a different base, not the same arm.
* **Two corpora, not two datasets.** Both fixtures are `60`-per-class subsets of `240` train
  rows. AG News agrees on the signs at `160` and `256`, which shows the ordering is not
  specific to 20NG4; it does not show it holds on the full datasets.

## Other documents

* [`pcnl/RESEARCH_PLAN.md`](../pcnl/RESEARCH_PLAN.md) — Stage 33–38 declarations, run
  sections and deviations (xxxiv–xxxvii).
* `pcnl/tests/log_replay.rs` — the replay tests that recompute every verdict in these
  logs from their own rows.
* [`docs/PCNL_STATUS.md`](PCNL_STATUS.md) — the pCNL sampler record; a different track,
  not the source of these numbers.
