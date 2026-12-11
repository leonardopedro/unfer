# UL5 — the refinement relation between `Tast + TRL-U` and `CoreIR`/`CPS`

**Status: proposed.** This is the design decision UL5 was blocked on, written down so
the preservation proofs can be stated. It is not verified: no `.mm1` states it yet,
`scripts/check-ultrafinitist-usmk` does not check it, and by the plan's own rule
nothing here is *implemented* until it does. What *is* measured is listed in §1.

---

## 1. What already exists, and what this document adds

| UL5 clause | Arithmetic/automaton core | Where it is checked | What is missing (this document) |
|---|---|---|---|
| P2 linear consumption | `mm0/linearity_certificate.mm0` — a timeline is a run of the `memsafe.mm0` automaton from `st_idle` back to `st_idle` (`docs/memsafe.md` §4–5) | `scripts/mm0-comparator`, `verify-invariants` W9.3; the edge and its source variable are paired per row (§6.2) | — the pairing is stated by the producer: `Compiler_cps` records the source variable each release frees and `LinearityCheck` counts its uses, so `mm0/rows/Release` carries `uses` beside `edges` |
| P3 span-split non-aliasing | `mm0/liquid_split.mm0` — `split_halves_disjoint`, `split_write_left_keeps_right`, …, 10 theorems | `mm0/approved/liquid_split.stmts` | the **address lemma**: what the CPS emits for an index is `p + k·sizeof T` (`lib/Compiler_cps.ml`, `pointer_element_addr`), so the split's extents are byte ranges the target actually walks |
| P4 ghost erasure | — | `test/LiquidErasureTest.ml` (3 tests): two builds differing only in an annotation emit identical CPS bytes | the statement that *every* TRL-U sort is in the erased class, not just the measured ones |
| P5 range invariance | `prob_kernel/src/whyml.rs` (`trl_u_emit`), the `U-SMK` rational fragment | `scripts/check-ultrafinitist-usmk` step 4 | which target edges are *trusted* rather than proved for it (§6.5) |
| P6 self-bounds | `prob_kernel::buildgate` (`CompilerArena`, `E6009`/`E6010`) | `build_gate_validation.rs`; the plan JSON's `arena_bytes`/`steps`/`depth`; `mm0/rows/Tiles` (all three figures) | — the relation's reading is a row: `arena`/`arena_cap`, `pass_steps`/`step_max`, `depth`/`stack_max`, each decided by `scripts/refinement-ledger-rows` |
| E6033 registers | `RegTile` + `HardwareBoundsGate` (the `registers` claim) | `test/CpsLoopLoweringTest.ml`, incl. execution on the JIT | the abstract *array object* the relation talks about (§6.7) |

So the relation is not a new theory. It is the **link** between three things that
already exist separately: the typed source (with its linearity and refinement
annotations), the CPS IR, and the arithmetic the MM0 files already prove.

---

## 2. Why the relation is not the compiler

Compilation is a function `compile : Tast → CPS`. That function is not what the
preservation claims are about, because the two languages do not have the same values:

* the source has **linear ownership**, **regions**, and **refinements** that carry
  proof content (`Rat`, `Enclosure[lo, hi]`, `GramCert[m, R]`, index bounds, a lane);
* the target has **named 64-bit words**, a flat memory of one-word cells, temporaries
  the source never named, and no linearity at all (`lib/Compiler_cps.ml` releases what
  the source said must be released, but the CPS IR cannot express ownership).

A claim like "the source's linear discipline survives lowering" is therefore
meaningless as an equality of programs. It is meaningful as a statement about **which
source values have a word in the target state, and what those words mean**. That is
the relation.

---

## 3. The two languages

### 3.1 Source: `Stages.Tast` + TRL-U

Statements are `TLet`, `TDestructure`, `TAssign`, `TAssignVar`, `TInitialAssign`,
`TIf`, `TCase`, `TWhile`, `TFor`, `TBorrow`, `TBlock`, `TDiscarding`, `TReturn`,
`TLetTmp`, `TAssignTmp`; expressions carry their type (`TArrayIndex`, `TDeref`,
`TEmbed`, …). TRL-U adds refinement sorts to some `ty` (plan §3.1: `Rat`,
`Enclosure[lo, hi]`, `Horizon[D, M, R, B]`, `GramCert[m, R]`, `ProbVec[K]`,
`SupportTag[s]`, `BasinId`/`TargetId`/`KernelId`), plus the index refinements the
split and totality checks consume, plus the module's lane (`Liquid_Profile`).

A source configuration is `(Γ_s, Σ_s)`:

* `Γ_s : Var ⇀ ty × LinState` — the lexical environment, tagged with the linearity
  automaton state `LinState ∈ {idle, owned, read, write}` that `memsafe.mm0` names;
* `Σ_s : Addr ⇀ Value` — the heap: one cell per owned allocation, `Value` as in §4.

### 3.2 Target: `CpsGen` (`CoreIR`/`CPS`)

Statements are `Skip`, `Let`, `Assign`, `Store`, `If`, `While`, `Match`, `Block`,
`Discard`, `Return`; expressions are literals, `Var`, `App` (an edge to a named
runtime symbol), `Deref`, the comparisons, `And`/`Or`, `Add`/`Sub`/`Mul`, `Not`. A
target configuration is `(ρ, μ)`:

* `ρ : Name ⇀ Word` — the CPS variables (`Word = 64` bits, the JIT's one-word model);
* `μ : Addr ⇀ Word` — the memory the program touches.

---

## 4. Values, encoding, erasure

Source values and their words:

```
Value ::= Int of ℤ | Float of 𝔽64 | Unit
        | Ref   of Region × Addr          -- &T / &!T
        | Span  of Region × Addr × ℕ × ℕ  -- span![T]: data pointer + extent
        | Owned of Addr × ℕ               -- a live allocation (element count)
        | Ghost of TRL-U sort             -- annotation only
```

The **encoding** `⌜·⌝ : Value ⇀ Word` is total on the non-ghost constructors:

```
⌜Int n⌝            = n mod 2^64        (with |n| < 2^62 — the range invariant, P5)
⌜Float f⌝          = bits64(f)
⌜Unit⌝             = 0
⌜Ref (r, a)⌝       = ⌜a⌝
⌜Span (r, a, lo, hi)⌝ = ⌜a⌝            (the extent is ghost — §7.2)
⌜Owned (a, n)⌝     = ⌜a⌝
⌜Ghost τ⌝          = undefined          (erased — P4)
```

The **ghost class** `G` is the set of types with no word: every TRL-U sort, every
refinement on a value (index bounds, `0 <= k <= len b`), the lane, and the regions
themselves. P4 is the statement that `G` never appears in the target; §6.4 says how.

---

## 5. The relation

Two judgements, and then `≈` between configurations.

### 5.1 Well-formed source configuration

`⊢_s (Γ_s, Σ_s)` iff

1. every `x : τ` in `Γ_s` with `τ ∉ G` has a `Value` in `Σ_s` (nothing live is
   uninitialised) — the well-formedness `TypingPass` establishes;
2. every `Owned (a, n)` has `n` distinct cells at `a` in `Σ_s`, and no two `Owned`
   ranges overlap — the linearity the `LinearityCheck` establishes;
3. every `Ref`/`Span` value's address is inside a live `Owned` range (no dangling);
4. every refinement in `Γ_s` holds of the corresponding `Value` (this is what the
   Why3 leg discharges, per `WhymlOp::Prove`).

### 5.2 Well-formed target configuration

`⊢_t (ρ, μ)` iff every variable a statement reads is bound in `ρ`, and every address
`Deref`/`Store` touches is in `dom μ` — the property the CPS level does *not* check
(there is no target type system), which is why it is part of the relation rather than
an assumption.

### 5.3 `σ_s ≈ σ_t`

`(Γ_s, Σ_s) ≈ (ρ, μ)` iff for every `x : τ` live in `Γ_s`:

* `τ ∈ G`: no constraint. `x` need not have a name, and if the lowering happened to
  bind one, nothing is claimed about it;
* `τ ∉ G`: `ρ(x) = ⌜Σ_s(x)⌝`, **and** the addresses reachable from `Σ_s(x)` are
  exactly the cells of `μ` the program will touch through `x`.

The second conjunct is the aliasing half, and it is the only place a placement claim
enters: a `reg` array (§6.7) has **no** addresses, so its `x` appears on the left of
`≈` with `ρ(x_i) = ⌜Σ_s(x).(i)⌝` per element and no memory cells at all.

`≈` is a *relation*, not a function: the target may have extra temporaries (`_t135`,
the hoisted literals), and those are unconstrained.

### 5.4 One step, and the simulation statement

For a pass `p` and its step relation `s ↝_p k`, the form every clause is stated in is

```
⊢_s σ_s   ∧   σ_s ≈ σ_t   ∧   s ↝_p k   ∧   Γ_s ⊢ s ∼ k : Γ_s'
  ⟹  ∃ σ_t'.  k : σ_t →* σ_t'  ∧  ⊢_t σ_t'  ∧  σ_s' ≈ σ_t'
```

i.e. **the relation is preserved by one pass step, and the target step is defined**.
Nothing stronger: the target is allowed to take more than one step, and the source is
allowed to have erased values the target never represents.

---

## 6. The six clauses

Each clause is a different property of the same relation `≈`; none of them needs a
second relation. Where a clause is about a *property of the source* (totality,
linearity), the transfer is a lemma about `↝_p`; where it is about a *claim on the
target* (the registers entry, the enclosure), it is a lemma about `⌜·⌝` and `≈`.

### 6.1 P1 — totality

**Statement.** If `Γ_s ⊢ s total` (the `TotalityCheck` fragment: functions end in
`return`, every `TWhile`/`TFor` carries a decreasing measure, every recursion is on a
structurally smaller argument, and no unbounded `List` fold or `Int * Int` appears —
N1), then for every `σ_s` with `⊢_s`, every `σ_t` with `σ_s ≈ σ_t`, and every `k` with
`s ↝ k`: the target reaches `Return` in at most `StepMax` steps.

**What it needs.** (a) the measure on the source is preserved as a *counter* on the
target's loop — today the `for → while` lowering keeps Austral's inclusive endpoint
(`CpsLoopLoweringTest` pins `CmpLte`, and a bound of 0 runs once), which is exactly the
iteration-count lemma; (b) `TWhile` lowering keeps the condition expression as the
`While` condition (it does); (c) function calls do not diverge — the source's
termination is a whole-program property, so this clause is *relative*: it says the
lowering preserves termination, not that the program terminates.

**Missing.** No measure is exported to the CPS level, so (a) is provable only per
program from a ledger row, not as a grammar induction (§8).

### 6.2 P2 — linear consumption

**Statement.** If for every path through `s` and every `x` of owned type the source's
timeline is a run of the `memsafe.mm0` automaton from `st_idle` back to `st_idle`
(exactly one acquisition and one consumption per path, none while borrowed, none
twice — `linearity_certificate.mm0` re-checks the automaton, not the program), then the
target's corresponding release edge is taken exactly once on every corresponding path.

**What it needs.** A **release edge** in the target: today these are
`Compiler_cps`'s caller-release blocks (`caller_release_needed`,
`checked_owned_fn_params`) and the `au_free` call `Memory.deallocate` lowers to. The
relation must state that the target edge *is* the source consumption — that is the one
thing the existing certificate does not say, because it is written from the checker's
decisions and never looks at the lowered code.

**Missing.** This is the clause with the biggest gap, and it is a design decision, not
an oversight: the CPS IR has no ownership, so the link has to be carried by the
ledger. It is also the clause that can be *falsified* cheaply: a `deallocate` whose
`MBorrow` alias is dropped, or a release block placed after a `Return`, breaks it and
is visible in the emitted CPS (`CpsLoopLoweringTest`'s inspection tests are the
precedent for reading the emitted code directly).

### 6.3 P3 — span-split non-aliasing

**Statement.** If `s` splits an owned buffer `b` at `k` into `left`/`right` and the
typing gives each borrow its own region, then the addresses the target walks for
`left` and `right` are disjoint byte ranges, so a `Store` through one is invisible to
a `Deref` through the other.

**What it needs.** `liquid_split.mm0` already proves the extent half
(`split_halves_disjoint`, `split_write_left_keeps_right`, …) over an abstract `Idx`.
The missing link is the **address lemma**:

```
addr_of (p, k, T) = p + k · sizeof T          -- pointer_element_addr
0 <= i < len left  ⇒  addr_of (lo, i, T) ∈ [lo, lo + len left · sizeof T)
```

which is the arithmetic the CPS lowering performs for `p[k]` and for `MSpanIndex`.
Without it the split's `Idx` is not the target's byte range.

**Measured half.** The E6033 surface made the index lowering literal: an index is
`p + k·sizeof T` (a constant folds to a constant byte offset), and the split's extents
are the span's `start`/`final`. The arithmetic is one `Add`/`Mul` pair, which is what
`bvcert` can bit-blast (§8).

### 6.4 P4 — zero-cost ghost erasure

**Statement.** Write `⌊s⌋` for `s` with every TRL-U annotation removed; then for all
`s`, `bytes(compile s) = bytes(compile ⌊s⌋)`.

**What it needs.** That the annotations are in `G` and reach no target position: the
types are dropped by `TypeStripping`, the lane is read by the hardware gate and never
serialized (`LiquidErasureTest`: `pragma Liquid_Profile(...)` changes no CPS byte),
`Liquid_Requires` is checked on the typed AST and dropped, and the index refinements
are checked by `TotalityCheck`/`LiquidInfer` before `Monomorphize`.

**Measured half.** The three existing erasure tests. The clause is the weakest claim
of the six — it is already *checked* for the annotations that exist, and its remaining
content is a promise about future annotations: any new one must be added to `G` and to
an erasure test, or P4 is false and the tests go red.

### 6.5 P5 — `Enclosure` and `Int64` range invariance

**Statement.** (a) Every `Int64`/`Nat64` operation the source performs stays in
`[-2^62, 2^62)`, so `⌜Int⌝` is injective on the values the program can build;
(b) if the source holds an `Enclosure[lo, hi]` claim about a computed value, then the
target's evaluation of that value (through the `au_f64_*` edges) is inside `[lo, hi]`.

**What it needs.** (a) is the plan's `Int64` bound and is discharged by the Why3 leg
(`whyml.rs` closes the goals as integers). (b) is a claim **about a trusted edge**: the
`au_f64_add`/`sub`/`mul`/`div` primitives are the bridge's, not the compiler's, so the
enclosure is inherited from the edge's declared behaviour and must be named in
`trusted_edges.json` — not proved. Saying otherwise would be exactly the "prove it
about the invention" failure this document exists to avoid.

**Consequence.** P5(b) is *conditional* on the trusted edge, and the condition is
written down rather than assumed. If an edge's declaration changes, every enclosure
claim that rode on it is void.

### 6.6 P6 — compiler self-bounds

**Statement.** Every pass in `↝` allocates at most `CompilerArena` bytes, takes at
most `StepMax` steps and recurses at most `StackMax` deep, so the compiler is subject
to the same bounds as the program it admits (N10).

**What it needs.** The measurements exist: `HardwareBoundsGate` reports the walk's
`arena_bytes`, its `steps` (the node count it bumped) and its `depth` (the deepest
declaration AST it recursed into), and `buildgate` refuses a plan over the declared
`CompilerArena` (`a CompilerArena of 8 bytes refuses it`). What §8 then needs is the
relation's **reading** of them, and that is what the rows are: `refinement_rows_json`
writes `bytes`/`cap`, `steps`/`step_max` and `depth`/`stack_max`, and
`scripts/refinement-ledger-rows` decides each comparison (`bytes <= cap`,
`steps <= step_max`, `depth <= stack_max`) before it states anything. The three
ceilings are **host** figures (`AUSTRAL_COMPILER_ARENA`, `AUSTRAL_STEP_MAX`,
`AUSTRAL_STACK_MAX`), so an absent one is a `null` and the script refuses to state
that half instead of checking a budget nobody declared. `StepMax` is the same term a
P1 loop row's `measure` is checked against — N10's point is that it is *one* budget,
so `refinement_ledger.mm0` proves `p6_a_pass_fits_the_step_bound` and
`p6_the_loop_fits_the_step_bound` from the shared figure.

### 6.7 The placement claim (E6033) inside the relation

A `registers` entry is not a separate kind of statement: it is the case of `≈` in which
the source's buffer has **no addresses**. The relation must therefore name an abstract
array object

```
Array (τ, n, placement, indices)
```

with `placement ∈ {mem, reg}`. For `mem` the §5.3 address conjunct applies; for `reg`
the elements are `ρ(t_0) … ρ(t_{n-1})` and the claim is that no memory cell aliases
them. The recognizer's all-or-nothing rule (one dynamic index refuses the tile) is what
makes the `reg` case statable: the relation only has to cover constant indices, which
is why the lowering can fold `k·sizeof T` to a literal.

---

## 7. What the relation deliberately leaves out

1. **Unbounded folds and `Int * Int`.** `U-SMK` is a finite-carrier profile and MM0 has
   no induction (N1). The relation is stated only over the total fragment.
2. **Span extents at the target.** `MonoSpan` is one word (a data pointer); the extent
   is ghost. This is sound only because P3 proves the accesses stay inside the extent
   *statically* — a program that needs a runtime bounds check is outside the fragment.
3. **The backend.** `clif.mm0`/`isa.mm0` and the JIT are the next link of the chain
   (`docs/proof/COMPOSITION.md`), not this one. `≈` stops at CPS.
4. **The C backend.** It shares `Tast` and the same `TArrayIndex` typing (an index is
   an element *address*: `au_array_index` returns `T *`), but this relation is stated
   for `Compiler_cps`; a separate relation would be needed for `CodeGen`.
5. **The hardware.** The relation says the placement claim is *true of the lowering*,
   not that the hardware has the registers (§1's table, E6033 row).

---

## 8. How this reaches MM0

MM0 has no induction, so the universal statements above cannot be *the* theorems. The
route is the one `linearity_certificate.mm0` already takes, and it fixes what the
compiler must emit for UL5 to be checkable — a **refinement ledger**:

```
row = { source: name, target: name list, tag: int | f64 | unit | addr | erased,
        consumers: edge list, pass: desugar | type | mono | cps }
```

One row per (live source value, pass). Then, per program:

* **P1** — a row per loop: `(measure, iterations, StepMax)`, checked by the same
  arithmetic as `bvcert` (ground `add`/`ult`, no multiplication needed).
* **P2** — the existing `linearity_certificate` timeline, extended with the target
  edge: the automaton's `e_cons` edge is *labelled* with the CPS edge that performs the
  release, and `mm0-c` re-checks the pairing.
* **P3** — `liquid_split.mm0`'s theorems applied to the target's byte ranges, using the
  address lemma as one more ground `Add`/`Mul` fact (which `bvcert` can bit-blast).
* **P4** — a row per erased name: the erasure rows must be exactly the ghost class, and
  the byte comparison is the existing measured test, not an MM0 statement.
* **P5** — the Why3 leg's integer goals, plus the trusted-edge declaration per row.
* **P6** — the arena row, whose `total <= cap` is already the `E6009` shape.

The trust split is the same as memsafe §5: MM0 checks the *ledger*, the ledger's
production is a trusted edge named in `trusted_edges.json`, and the negative controls
(§9) are what keep that edge from being a licence.

### 8.1 Every clause now has a row

All six clauses' arithmetic cores exist as one generated MM0 pair,
`../australVM/mm0/refinement_ledger.mm0` (with its proof file
`refinement_ledger.mm1`), emitted by
`../australVM/scripts/refinement-ledger-mm0` (statements and proofs from one source,
so they cannot drift). It states the six cores over nothing but the row:

* **P1** — a loop row reports its `measure`, the `steps` it took and the declared
`StepMax`. The row says one iteration spends one unit of the measure, so the count is
inside the measure (`p1_the_iterations_are_within_measure`) and, since the measure is
declared inside `StepMax`, inside the bound too (`p1_a_loop_fits_the_step_bound`) —
the ground `ult` arithmetic `bvcert` does, per loop rather than per grammar (N1).
* **P2** — a row reports its source consumer count (`uses`) and the target edge count
the lowering emitted (`edges`); the labelling axiom says the two are the same figure,
and a settled row has exactly one, so `p2_a_settled_row_has_one_target_edge` is the
clause's arithmetic. That is the half the automaton cannot state alone: the trace says
the source consumed once, this says the lowering emitted once for it.
* **P3** — a `reg` row reports its byte range (`off`, `len`); two adjacent halves, the
first beginning at zero and the last ending at the extent, cover it
(`p3_halves_cover_the_extent`), and each half is within it. This is the exact instance
`liquid_split.mm0`'s law is applied to once the halves are the target's own spans.
* **P4** — a row naming an erased function reports the bytes its build emits for it
and the bytes the same build emits for it stripped (`ghost_bytes`). The row's claim
is that the two are one figure — the statement `LiquidErasureTest` measures — and
`p4_two_erased_passes_compose` is why it can be checked per pass: the per-row
equalities telescope across a pass sequence instead of forcing a whole-program
re-measurement.
* **P5** — a row whose value carries an enclosure reports the two bounds the trusted
edge declared (`lo`, `hi`). What is proved is their arithmetic consequence — the
range is non-empty (`p5_an_enclosed_range_is_not_empty`), and a non-negative range
holds a non-negative value — and *not* anything about `au_f64_*`: the enclosure is
inherited from the edge named in `trusted_edges.json`, which is §6.5's condition
written down rather than assumed.
* **P6** — a compiler pass's row reports the bytes its own walk allocates (`arena`)
against the declared `CompilerArena` (`arena_cap`), the steps it took (`pass_steps`)
against the declared `StepMax`, and how deep it recursed (`depth`) against the
declared `StackMax`. Each is the `E6009` shape applied to the compiler itself: a
budget that covers the passes charged together covers each pass
(`p6_a_pass_in_a_shared_arena_fits`, `p6_the_second_pass_fits_too`), a `StepMax` that
covers the walk and a loop's measure bounds both
(`p6_a_pass_fits_the_step_bound`, `p6_the_loop_fits_the_step_bound`), and a
`StackMax` that covers two nested walks bounds the outer one
(`p6_a_pass_fits_the_stack_bound`) — so the compiler does not escape any bound it
imposes on the programs it admits. This is the link `UL4b` left open, now closed:
`HardwareBoundsGate.plan_json`'s `arena_bytes`, `steps` and `depth` are the figures
the row reports.

21 residual premises, 18 proved theorems, no `sorry`; `mm0-rs` compiles the pair and
`mm0-c` re-checks it (measured: `[ok] mm0-rs compiled and mm0-c accepted the pair`),
and it is registered in `mm0-comparator`'s `EMITTERS` and in that plan's W3 table, so
the gate re-derives it.

### 8.2 The first produced rows are checked

P3 and P6 now have a producer, so the artifact is no longer arithmetic waiting for
one. `HardwareBoundsGate.refinement_rows_json` reports the rows a build's placement
plan already implies — each `reg` tile's constant index as a byte span with its
extent, and P6's three figures: the arena the plan charges, the walk's node count and
the deepest declaration's nesting — and writes them as JSON when
`AUSTRAL_REFINEMENT_ROWS` names the file (the ceilings are the host's
`AUSTRAL_COMPILER_ARENA`/`AUSTRAL_STEP_MAX`/`AUSTRAL_STACK_MAX`; an absent one is a
`null` rather than an invented budget).
`../australVM/scripts/refinement-ledger-rows` then decides the figures' arithmetic
(`off + size <= extent`, `off == index * size`, `bytes <= cap`,
`steps <= step_max`, `depth <= stack_max`, refusing loudly when they do not hold),
emits an instance of the clauses, and `mm0-rs` + `mm0-c` re-check it. The committed instance is `../australVM/mm0/rows/Tiles.{mm0,mm1}`,
generated from `mm0/rows/Tiles.json`, with the schema in `mm0/rows/README.md`.

The absent-ceiling case is pinned beside it rather than argued: `Undeclared` is a
build whose host declares `CompilerArena` and neither `StepMax` nor `StackMax`, so
its row carries `"step_max": null` and `"stack_max": null` and
`../australVM/mm0/rows/Undeclared.{mm0,mm1}` states only the arena half —
`passes_are_within_the_arena` and `arena_is_not_negative`, with no
`pass_steps_in_the_step_bound` / `pass_depth_in_the_stack_bound` at all. The test
that writes it (`test_a_host_that_declares_no_bounds_states_none`) also pins that
neither missing figure is filled in from a default, which is the failure a `null`
is there to prevent.

**P1 has a producer too, from the other end of the pipeline.** §6.1's worry was
that the measure lives in `TotalityCheck`, which reads the typed AST, while the
rows come from the plan. It does — but the count does not have to come from the
measure: the mono stage has no `MFor` left (`LiftControlPass` rewrites `for` into a
`while` whose guard is a spilled temporary), while the **CPS** lowering keeps the
comparison and aliases both endpoints to lets. `RefinementRows.loop_rows`
(`../australVM/lib/RefinementRows.ml`) resolves those aliases and reports
`B - A + 1` iterations for `for i from A to B` (`CmpLte`'s inclusive endpoint) when
both are literals; the measure is `iterations + 1`, which is the premise
`p1_the_iterations_are_within_measure` takes, and the script refuses a row whose
`measure != iterations + 1` or `measure > step_max`. A loop whose bound is a
**runtime value** states a symbolic count rather than no row: the row is
`iterations = n + k`, `measure = n + k + 1` over one symbol (`symbolic: true`),
and the script re-checks the offset relation — the same identity, written as a
form. Only nonnegative forms are stated (`n - 3` is negative for small `n`,
where the loop runs zero times — a different claim), and such a row carries no
`step_max`, because comparing a symbolic measure with a constant is exactly the
numeric check it cannot make. A loop whose *start* is also symbolic has no
single-symbol form and produces **no row**; the coverage counts it under
`uncountable`. `../australVM/mm0/rows/LoopRows.{mm0,mm1}` and
`Symbolic.{mm0,mm1}` are the two instances.

**P2's target half has a producer, from the same walk.** The gap §8.1 left was
that `Compiler_cps` decides releases per function, so nothing carried a per-value
edge count. It does not need to carry one: a release is a *statement* in the CPS
— `Discard (App ("<symbol>__free", [Var value]))`, emitted at the `match` on a
checked-adapter union and after a cross-module call — so `RefinementRows.release_rows`
(`../australVM/lib/RefinementRows.ml`) walks the lowered functions and reports one
row per (function, released value): the symbol the edge calls, the number of edges,
and `settled` when there is exactly one. That is the hypothesis
`p2_a_settled_row_has_one_target_edge` takes, and
`../australVM/mm0/rows/Release.{mm0,mm1}` is the instance; the test that produces
it (`test/CpsLoopLoweringTest.ml`) lowers an `rs_*` import whose declared result
is `Option[Int64]`, so the row comes from real lowered code rather than a
hand-built CPS.

The row carries **both halves**. `Compiler_cps` records, at each release site,
the *source* variable the edge frees — through the copies the monomorphizer
hoisted (`owned_roots`), so the pair names the source's variable rather than a
CPS temporary — and `LinearityCheck` counts that variable's uses in its function
for **every** type (`LinearityLedger.note_use`), because the released value is
usually a `Free` union the linear timeline does not cover. `release_rows
~consumed` then states `origin` and `uses` on the row, refuses an edge whose
source variable the ledger never saw (or that no timeline consumes once), and
the script requires `edges == uses`, with `settled` exactly the 1-and-1 case.
So the pairing §8 describes is now a row figure the producer refuses to invent:
`../australVM/mm0/rows/Release.{mm0,mm1}` carries `uses = 1` as an axiom, and
`coverage.releases.sources` refuses a document in which an edge is unpaired. A
value the lowering does not release still produces **no row** —
`CpsLoopLoweringTest`'s second half checks that a release paired with a variable
no timeline consumes is refused.

**P4's rows are the erasure measurement, taken per pass and per function.**
§6.4's statement is byte-indifference, `bytes(compile s) = bytes(compile ⌊s⌋)`, so
the rows need two *serializations* and nothing else. `RefinementRows.erasure_rows`
(`../australVM/lib/RefinementRows.ml`) takes the lowered functions of a build and
of the same build with the TRL-U annotations stripped, and reports one row per
function: `CpsGen.serialize_functions`' length for that function alone — the
artifact the JIT decodes, so the figure is what would run rather than source text
— in each build, with the header both builds share counted once in the totals
rather than into every row. `LiquidErasureTest` measures the same claim on whole
builds; the rows are that measurement per pass, which is exactly what lets
`p4_two_erased_passes_compose` telescope across a pass sequence. The committed
`Erasure` instance is a pass with three functions (`nudge`, `bump`, `step`), so
its group is three rows carrying three different figures: a one-function
fixture could not tell this schema from a row per pass.

Per function rather than per pass, because a pass's totals hide a dropped
subject: a function missing from the stripped build only makes `ghost_bytes`
smaller, which the script reports as an annotation reaching codegen — not what
happened. `RefinementRows.population` reads the two builds' function lists, so
the two populations must be the same names in the same order, a dropped function
is a short denominator of rows, and the rows' figures must add back up to the
builds' serialized lengths once the shared header is added. The script refuses a
row whose two figures differ, because the difference *is* an annotation reaching
codegen, and refuses an empty artifact as a vacuous comparison;
`check_coverage` refuses an erasures denominator that counts more functions than
the rows emit. `../australVM/mm0/rows/Erasure.{mm0,mm1}` is the instance,
produced by a real frontend run of `LiquidErasureTest`'s two-variant fixture.
What it does not claim: byte-indifference for the AST-only stages, which have no
serialization to compare, and which therefore produce no row.

**P5's row is the Why3 leg's declaration, read back as data.** §8.1 said the rows
are "the Why3 leg's integer goals, plus the trusted-edge declaration per row", so
the producer is the leg itself: `LiquidConstraints.declared_ranges`
(`../australVM/lib/liquid/LiquidConstraints.ml`) walks a contracted function's
calls and returns each `§6` range goal's figures — the operation, the term, and
the result type's bounds from `LiquidInfer.int_bounds_of_ty`. The goal is built
from the same function (`range_decl`), so the row and the `.mlw` cannot state
different bounds for one operation. `RefinementRows.enclosure_rows` shapes them,
carrying `origin` — `proved` for a range goal the leg discharges as an integer,
`trusted:<edge>` for an enclosure inherited from a bridge edge such as
`au_f64_add` — which is §6.5's condition written into the row instead of assumed.
The bounds are exact decimals because `Int64`'s lower bound is `-2^63`, which is
not an OCaml `int`; the script parses them and refuses an empty range. What MM0
proves is unchanged and deliberately thin: the range is non-empty, and a
non-negative range holds a non-negative value — nothing about `au_f64_*`.
`../australVM/mm0/rows/Enclosure.{mm0,mm1}` is the instance.

**The row set states its own denominator.** A row's arithmetic can hold row by
row while the build is missing subjects: a walk that skips a branch reports one
fewer loop, and every row it does report is true. So each producer returns its
rows *with* a denominator, and the two are checked against each other before
anything is stated. `RefinementRows.count_loops`/`count_discards`
(`../australVM/lib/RefinementRows.ml`) walk the statement tree knowing only its
shape — no literal environment, no release-symbol test — and the producing walks
must have visited exactly that many subjects, or `loop_rows`/`release_rows`
raise `Incomplete` rather than return a shorter set. `RefinementRows.merge`
re-checks the pairing it is handed (a caller that filtered rows after the
producer measured them is refused), and the denominator travels into the rows
document as `coverage`:

```json
"coverage": {"loops": {"visited": 2, "rows": 2, "uncountable": 0, "symbolic": 1, "mono": 2},
             "releases": {"sites": 1, "rows": 1, "sources": 1}}
```

`scripts/refinement-ledger-rows` re-derives that arithmetic (`check_coverage`):
each clause's `rows` must equal the rows actually emitted, loops must satisfy
`visited = rows + uncountable` with `symbolic <= rows`, releases must name no
more values than the release sites the lowering emitted and must pair every row
with a source consumption (`sources = rows`), erasures must account for the
pass's `functions` (so a dropped function is a short row set), and a non-empty
row group with no `coverage` entry is refused — a build that emits fewer rows
than it accounted for is caught here even when the producer did not run on this
tree. The `uncountable` figure remains the honest half of P1: a loop whose
*start* is also symbolic has no single-symbol form, and the absence of a row is
a stated number rather than a silent one.

**P1's denominator is anchored before the lowering.** `count_loops` is
independent of the producing walk, but both walk the *CPS*: a lowering that
never emitted a `for`/`while` gives the rows and the denominator the same
shortfall, so the arithmetic closes while the build is missing a loop. The
placement plan walks the monomorphic tree *before* the lowering, and
`HardwareBoundsGate.refinement_rows_json` now reports that walk's loop count as
`mono_loops`; `RefinementRows.merge` refuses a `visited` that disagrees with it
("the loop walk visited N loop(s) of the M the monomorphic tree has"), and the
figure travels as `coverage.loops.mono` so `scripts/refinement-ledger-rows`
re-checks `mono = visited` without the producer. `CpsLoopLoweringTest`'s
`test_the_mono_tree_anchors_the_loop_denominator` hands `merge` one of the
fixture's two functions — the shortfall a dropped lowering would produce, and
the one its own denominator cannot see — and requires the refusal. P2 and P4
have no equivalent pre-lowering anchor (their subjects are `Discard`s and
functions the lowering *creates*), so their denominators stay CPS-side; that is
stated rather than implied. Five suite tests pin the
producer side (`../australVM/test/CpsLoopLoweringTest.ml`: the fixture's two loops
are both accounted for, a runtime bound states a symbolic count, the same
fixture's symbolic *start* reports `uncountable: 1`, `merge` refuses a row set
shorter than its denominator, and a CPS walk shorter than the monomorphic tree is
refused), and the script's selftest (52 rows) refuses each way a document can be
short.

**The pass-emission edge is written down.** §8 says the ledger's production is a
trusted edge; `../australVM/mm0/trusted_edges.json` is where it is named, and
`scripts/check-trusted-edges` holds the file to the tree. Each edge records what
is trusted (`statement`), the producers that make the figures, the artifact, the
consumer and the checker, and — the half that keeps a declaration from becoming a
licence — what the gate does **not** check. The file must carry exactly one
`pass_emission` edge, its artifact must be `mm0/rows` (the directory the UL5
checks read), and every path it names must exist, so an edge that points at code
that has moved fails instead of trusting nothing. The same script resolves every
committed P5 row's `origin`: `proved`, or `trusted:<edge>` naming an edge of kind
`native_bridge` in that file — a row inheriting an enclosure from an edge nobody
declared is refused rather than trusted, which is how §6.5's condition stops
being prose. `verify-invariants` runs the checker and its selftest. Row *completeness* is
checked next to the figures instead of left to the falsification table: the
producers' denominators, `merge`'s re-check and `check_coverage` above make a
build that emits fewer rows than it accounted for a refusal rather than a
shorter artifact. What that cannot do is invent a subject the tree itself does
not have, so the falsification table in §9 stays mandatory in CI — and the one
subject it *can* now tell is missing (a loop the lowering never emitted) is the
one the monomorphic walk anchors.

What it is worth, said plainly: MM0's `Idx` is uninterpreted, so the *comparisons*
are decided by the script — that is the trusted edge §8 names, and the instance
ties the build's figures to the clauses and re-derives each span's containment
through `le_sum_bound` (each loop's bound through the ledger's two P1 cores, each
enclosure's non-emptiness through the two P5 axioms), so a producer that drops a
fact cannot produce the instance. What it is not: a decision procedure inside MM0.
The two gaps this section used to name are closed: P2's `uses` half is now the
producer's (the source variable and its use count travel with the edge, and the
script requires `edges == uses`), and P1's rows state a symbolic count for a
runtime bound instead of covering only the literal-endpoint case. What remains
out of reach is stated in place: a symbolic row carries no `StepMax` comparison,
and a loop whose start is symbolic has no single-symbol form.

---

## 9. Falsification

Each clause gets a program that must make it fail, in the N1/N3 spirit — a claim
without a counterexample is not a claim:

| Clause | The program that must break it |
|---|---|
| P1 | a `while` whose body does not decrease its measure — must be refused before lowering |
| P2 | a `deallocate` on a path that also returns the buffer (double consumption), and a release placed after a `Return` |
| P3 | two halves of one buffer written through the *same* borrow — must not type |
| P4 | an annotation that lowers to a word (a refinement read by `Compiler_cps`) — must be a red erasure test |
| P5 | an `Int64` sum that overflows `2^62`, and an enclosure claim that the `au_f64_*` edge does not support |
| P6 | a lowering whose arena exceeds the declared `CompilerArena` — already refused `E6009` |
| E6033 | a tile with one dynamic index — already refused (`test_a_dynamic_index_is_not_a_tile`) |

**Where each row now lives.** P1, P2 (both shapes) and P3 are executable in
`../australVM/test/RefinementCounterexamplesTest.ml`, which compiles the counterexample
and requires the *named* refusal, so weakening the check turns it red rather than
quietly widening the claim:

* P1 — a `while` loop is refused by the package totality pass ("package modules
  iterate by fold only"), so an unbounded loop cannot reach the relation at all;
* P2 — a linear record destructured twice and a release written before a `return` that
  also consumes it are both refused "has already been consumed";
* P3 — one `&![Pointer[T], R]` handed to two `spanWrite`s is refused, naming the borrow
  (`ref`): a borrow is linear, so the second half cannot be built from the same one.

P4 and P5 have no source refusal to test, and the table says so rather than implying
one: P4 is the erasure measurement (`LiquidErasureTest`), and P5's two cases are goals
the Why3 leg must fail to prove (`whyml::hw_emit`, which refuses the wrapping budget by
name). P6's refusal is already `E6009` (`build_gate_validation.rs`, whose 8-byte
`CompilerArena` refuses the plan), and E6033's is
`test_a_dynamic_index_is_not_a_tile`; both now also have their ledger rows (§8.1).

With §8.1's P2/P3/P6 cores checked and §9's refusals executable, the relation has moved
from a design decision to a partially-checked one — but only partially: every clause
now has a row core, yet no pass produces rows, so the artifact is the arithmetic a
producer must instantiate and not the relation itself. UL5 therefore stays
**proposed**.
