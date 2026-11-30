# R14 gate logs (recorded 2026-11-27)

Verified output of the R14 mechanics, replayed with the commands below on the
recording host.  The measured numbers, including the negative/stalled
contrasts, are quoted in [`docs/PCNL_STATUS.md`](../../docs/PCNL_STATUS.md)
§R14.  These are **not** the declared multi-seed/full-parameter campaigns.

| log | command | verdict |
|---|---|---|
| `plateau_quadrature.log` | `cargo run --offline --release -p pcnl --example r14_plateau_quadrature` | `gate=true` — three temperatures with `R̂ < 1.01`, bulk ESS `≥ 400`, masses within 3 MCSE |
| `supervised_campaign.log` | `cargo run --offline --release -p pcnl --example r14_supervised_campaign` | reduced-budget P4 pilot; curved-boundary stall and negative distillation contrast reported |
| `rl_campaign.log` | `cargo run --offline --release -p pcnl --example r14_rl_campaign` | reduced-budget non-RLCD P5 pilot; boundary-shell in-region `0/4` reported |
| `supervised_multiseed.log` | `cargo run --offline --release -p pcnl --example r14_supervised_multiseed` | 3 seeds × declared 57 378-parameter architecture; pCNL stall `0/900`, hit-and-run `240/240` with 179/180 in-region draws, paired intervals recorded |
| `rl_multiseed.log` | `cargo run --offline --release -p pcnl --example r14_rl_multiseed` | 3 seeds × `M = 3` RL policies; pCNL in-region `0.222`, hit-and-run `1.000` (256/270 draws), paired return contrasts recorded |
| `serving_bench.log` | `cargo run --offline --release -p pcnl --example r14_serving_bench` | per-arm single-query latency, qps, model bytes and allocation: P4 single `229 512 B`/`104.4 µs`, P4 ensemble `688 536 B`/`314.8 µs`, P5 single `60 B`/`0.103 µs`, P5 ensemble `180 B`/`0.333 µs`, P5 student `160 B`/`0.109 µs`; compressed P4 student `25 618` params/`102 472 B`/`54.2 µs` vs ensemble `312.2 µs`; not replay-gated (machine-dependent timings) |
| `serving_threads.log` | `cargo run --offline --release -p pcnl --example r14_serving_bench` | rayon throughput at 1/2/4/8/12 threads with the default Candle inner pool; outer threading gains ≤`1.07×` then regresses |
| `serving_threads_inner1.log` | `RAYON_NUM_THREADS=1 cargo run ...` | same sweep with Candle's inner pool pinned to one thread: P4 ensemble `33 877→55 465` rows/s (4 threads), compressed student `258 711→335 405` (2), P5 student degrades; machine-dependent |
| `serving_batch.log` | same example | batched throughput (B=1/8/32/64, 2 048 rows): P4 ensemble `3 550→24 987` rows/s, full student `10 649→80 830`, compressed student `20 600→198 915`; P5 has only a per-row loop (`note=per-row-loop`); machine-dependent |
| `rl_edge0_multiseed.log` | `cargo run --offline --release -p pcnl --example r14_rl_edge0_multiseed` | 3 families × RLCD/Edge0 checkpoints reloaded from `target/`; ensemble − single `−0.00279 ± 0.00397` (n.s.), pCNL in-region `0.000`, hit-and-run in-region `1.000`; return-aware floor leaves test Brier unchanged (`+0.00032 ± 0.00061`) but improves calibration (`0.16932 → 0.16735`); hard-constrained sampler keeps `in_region=1.000`, raises `R̂` to `0.42261`, test Brier `0.23122` and calibration `0.14827`. Re-recorded 2026-11-30 against the current tree; selected as the `rl-edge0-multiseed` **slow** row since 2026-11-30, so `--check-manifest` shape-checks it per push (`kinds`, the `7 × 3` arm cells, the constrained pairings, all seven re-aggregated means) and the `r14-slow-rows-exact` lane replays it byte-exactly (in that lane's default `r14_rows` set since 2026-11-30); the lane stays `skipped` until an `r13-reference` runner is registered, so until such a run exists its numbers are only as current as the last manual replay |
| `return_aware.log` | `cargo run --offline --release -p pcnl --example r14_return_aware` | return-aware hit-and-run: in-region `1.000`, `+2.2412 ± 0.7961` nominal and `+3.4798 ± 0.9910` shifted vs plain hit-and-run; diversity `0.334 → 0.174` |
| `return_aware_multistep_h2.log` | `R14_RETURN_HORIZON=2 R14_RETURN_GAMMA=0.95 cargo run ...` | 2-step exact tree return floor: in-region `1.000`, nominal `−5.5425`, `+0.4774 ± 0.0786` vs knee, diversity `0.217` |
| `return_aware_multistep_h3.log` | `R14_RETURN_HORIZON=3 R14_RETURN_GAMMA=0.95 cargo run ...` | 3-step floor: in-region `0.889`, nominal `−5.5022`, `+0.5178 ± 0.3506` vs knee, diversity `0.266` |
| `heterogeneous.log` | `cargo run --offline --release -p pcnl --example r14_heterogeneous` | P6 scoped evaluation under `docs/PCNL_P6_REVIEW.md`; 12/17/19 vs 16/16/16 at matched params, negative result (in-region 0.778, rank 1.812, latency +3.5 %), promotion blocked |

Deterministic module checks: `cargo test --release -p pcnl --test r14` (18
tests).  Full crate suite: `cargo test --release -p pcnl --locked` (354 tests, all
passing on 2026-11-27).

The examples are seeded, but the committed numbers are the recording host's.
`supervised_campaign.log` was re-recorded on 2026-11-30 on `x86_64` (rustc
1.99.0); its leading `#` lines are provenance and are not compared — a
re-record on another host should replace that block, not the numbers in
place.
`scripts/check-pcnl-r14-gates` replays four rows and compares their logs
(`--check-manifest`, `--band R`, `--structure`): the fast RL multiseed row is
gated on every push, and the ~2.5 min supervised multiseed row is replayed
manually.  All rows run on the scheduled lane (`--band 0.2` in
`pcnl-gates.yml`).  The five slow rows (`declared`, `stream`, `rl-declared`,
`rl-edge0-multiseed`, `policy-scaling`) are shape-checked per push and skipped
by the plain run; `r14-slow-rows-exact` replays the set it is given — by
default `declared stream rl-edge0-multiseed` plus the R15 row — so
`rl-edge0-multiseed` (~5 min) is replayed byte-exactly there rather than by
hand.
`scripts/check-pcnl-gates` owns R13 only.
