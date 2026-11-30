# R15 gate logs

R15.4 extends R14's return-aware satisficing from the 15-parameter linear
softmax policy to **nonlinear transformer policies**. This directory holds the
first campaign; it is not the declared §15.4 campaign.

| log | command | verdict |
|---|---|---|
| `policy_scaling.log` | `cargo run --offline --release -p pcnl --example r15_policy_scaling` | first transformer-policy campaign: the softened RL tier reaches `in_region = 0.500` while pCNL stalls (`0/80`, identical to its starts); the hard-constrained arm is feasible by construction (`in_region = 1.000`, `feasible_all = true`, `80/80` accepted) but buys no return (`−0.0061 ± 0.0078` / `−0.0016 ± 0.0058`) and keeps only `TV 0.0245` of the knee arm's `0.1309` diversity while `heldout_nll` rises to `2.05`; distillation onto the teacher's visited states reaches `KL 0.002756` (visitation-weighted) / `0.068018` (uniform) with Pinsker-scaled bounds `3.10` / `15.51` return units, far below R14's vacuous uniform `55.58`, but the students route worse (`−0.1650 ± 0.0771` paired); the `κ_R × H` descent curve is non-monotone — all reported verbatim as **negative** results |

Replay-gated by `scripts/check-pcnl-r15-gates` (a thin wrapper over the R14
comparator; the row carries this directory as a fourth field):
`--check-manifest` asserts the shape — four arms × two families, four
constrained members, two feasible campaigns, four distillation rows, eight
curve cells, `runtime_ok` — and the default run replays and compares exactly
(`50` summary lines, `~3.2 min` on 12 cores).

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
with a *per-member feasible start*: before its run each member takes a short
random walk (radius `0.25` in 680-dimensional parameter space, `24` attempts,
seed `family·7919 + 700 + k`) and commits only moves that keep `L ≤ τ`.  The
four resulting start NLLs are all distinct (`0.425048`, `0.390946`, `0.383463`,
`0.385593`), and mean member TV moved `0.0095 → 0.0245` — but only family `701`
(`0.0089 → 0.0444`); family `702` fell to `0.0045`, and both members still end
at `L ≈ τ`.  The pre-adaptation run (`40/40` accepted, `TV 0.0021` / `0.0029`)
and the shared-start run (`TV 0.0095`) are in git history and in the 2026-11-30
revisions of `docs/PCNL_STATUS.md` §R15.4.

**Declared before the run.** Corpus `24/8/8` trajectories of horizon `8`
(192 train transitions, 64 test); per-step policy (RTG bins `1`, no return
conditioning, so training and evaluation are the same conditional);
`τ = 0.444632` from the 200-step warm-started ensemble's mean NLL and
`R_floor = mean R̂ + 0.03`, both fixed before any chain ran; `κ = 200`,
`α = 0.05`, `κ_R = 15 000`, `γ = 0.95`, `H = 2`; two seed families (`701`,
`702`) × two members; hit-and-run `120` moves / pCNL `40` steps; distillation
`800` Adam steps at `lr = 0.02` on the teacher's visited states.

**What is not claimed.** No Lean obligation (`timepiece/pcnl.md` S0–S6) was
compiled or checked; the constrained arm is the feasibility-preserving
optimization sampler (not a `π`-invariant kernel), and family `702`'s start had
to be repaired by supervised descent before it; "same" and "compressed"
students are width variants of one DT architecture, not two architectures; and
the curve is a 600-step SGD probe of the objective, not a sampler result.  The
shape check runs per push; the byte-exact replay runs in the self-hosted
`r14-slow-rows-exact` job, which has never executed because no `r13-reference`
runner is registered.
