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

Measured differences, nats of test ensemble NLL (negative = cheap site better):

| width | `site1 − full` | `readout − full` | base fit acc |
|---|---|---|---|
| `32` (2-step base) | `+0.0192` | `+0.2882` | `0.8472` |
| `64` (2-step base) | `+0.0085` | `+0.0639` | `0.8843` |
| `128` (2-step base) | `+0.0138` | `−0.0203` | `0.8750` |
| `160` | `−0.0984` | `−0.1275` | `0.9417` |
| `192` | `−0.0809` | `−0.1475` | `0.9542` |
| `256` | `−0.1608` | `−0.2028` | `0.9292` |
| `320` | `−0.1903` | `−0.2648` | `0.9417` |
| `384` | `−0.1972` | `−0.2689` | `0.9417` |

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

So the honest claim is: **one shared first-layer site is enough at `h ∈ {32, …, 384}`,
with the base's step budget and its row count stated.** At `160`, `192`, `256`, `320` and
`384` the full-fit arm is *worse* than both cheaper sites, and its deficit grows with
width.

## Two limits

* **The readout arm is one model, not an ensemble.** Its only parameters are the readout,
  which depends on the base and not on the seed, so its three members are identical
  (`pairwise_tv = 0.00000`). Diversity results about it are vacuous.
* **The crossing is not located.** Stage 34's `128` cell is on the `2`-step base and
  Stage 37's `160` cell is on the half-base arm, so the two cells cannot be joined into a
  crossing. On the half-base arm the deficit is already `−0.1275` at `160`; the left end
  needs the same arm at `128`, which no stage runs.

## Other documents

* [`pcnl/RESEARCH_PLAN.md`](../pcnl/RESEARCH_PLAN.md) — Stage 33–38 declarations, run
  sections and deviations (xxxiv–xxxvii).
* `pcnl/tests/log_replay.rs` — the replay tests that recompute every verdict in these
  logs from their own rows.
* [`docs/PCNL_STATUS.md`](PCNL_STATUS.md) — the pCNL sampler record; a different track,
  not the source of these numbers.
