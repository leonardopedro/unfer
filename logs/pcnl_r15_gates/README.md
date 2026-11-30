# R15 gate logs

R15.4 extends R14's return-aware satisficing from the 15-parameter linear
softmax policy to **nonlinear transformer policies**. This directory holds the
first campaign; it is not the declared §15.4 campaign.

| log | command | verdict |
|---|---|---|
| `policy_scaling.log` | `cargo run --offline --release -p pcnl --example r15_policy_scaling` | first transformer-policy campaign: the RL loss tier reaches `in_region = 0.500` under the warm-start `τ` while pCNL stalls (`0/80`, identical to its starts); distillation onto the teacher's visited states reaches `KL 0.002756` (visitation-weighted) / `0.068018` (uniform) with Pinsker-scaled bounds `3.10` / `15.51` return units, far below R14's vacuous uniform `55.58`; the distilled students route worse than their teacher (`−0.1650 ± 0.0771` paired) and the `κ_R × H` descent curve is non-monotone — all reported verbatim as **negative** results |

Recorded 2026-11-30 on `x86_64` (rustc 1.99.0, 12 cores); the leading `#` lines
are provenance and are not compared by anything. Two consecutive replays of the
command produce byte-identical summary lines apart from `wall_clock_s`. The
example seeds every draw, and its `visitation` map is a `BTreeMap`, so the
visitation weighting is order-stable.

**Declared before the run.** Corpus `24/8/8` trajectories of horizon `8`
(192 train transitions, 64 test); per-step policy (RTG bins `1`, no return
conditioning, so training and evaluation are the same conditional);
`τ = 0.444632` from the 200-step warm-started ensemble's mean NLL and
`R_floor = mean R̂ + 0.03`, both fixed before any chain ran; `κ = 200`,
`α = 0.05`, `κ_R = 15 000`, `γ = 0.95`, `H = 2`; two seed families (`701`,
`702`) × two members; hit-and-run `120` moves / pCNL `40` steps; distillation
`800` Adam steps at `lr = 0.02` on the teacher's visited states.

**What is not claimed.** No Lean obligation (`timepiece/pcnl.md` S0–S6) was
compiled or checked; the hard-constrained `src/constrained.rs` diagnostics have
not been ported to the transformer tier; "same" and "compressed" students are
width variants of one DT architecture, not two architectures; and the curve is
a 600-step SGD probe of the objective, not a sampler result.
