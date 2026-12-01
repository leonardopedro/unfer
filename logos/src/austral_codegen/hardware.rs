//! Static hardware footprint of an emitted Austral module (UL4b).
//!
//! The Austral backend has no SKU, and it cannot acquire one: `logos` does not
//! depend on `prob_kernel` — the dependency runs the other way. So this module
//! reports the footprint the emitter *will* produce in hardware-neutral terms,
//! and `prob_kernel::buildgate::HardwareBoundsGate` maps it onto the declared
//! machine profile and refuses the build. The split is deliberate: a number that
//! bounds the hardware is only ever a declared profile figure (N9), never
//! something this crate invents.
//!
//! Every reported quantity is visible in the emitted source:
//!
//!   • each `let x: Int64 = …` the emitter writes is a materialized local of
//!     [`WORD`] bytes, live from the step that defines it to the end of its
//!     body (live intervals, not a total: two sequential `let`s do not overlap);
//!   • each constructor payload of `k` arguments is staged as `k` words;
//!   • each `fold(…)` keeps its accumulator in the register file for the whole
//!     loop, so a fold nested in another fold's step overlaps it at the peak;
//!   • the walk's own working set is charged per node ([`ARENA_PER_NODE`]),
//!     which is the pass's bound under N10 — the compiler is never exempt from
//!     the hardware it targets.
//!
//! Not reported, because this walk cannot see it: stack frames (the emitter
//! inlines `let`s and emits one function per lambda), the allocator, and
//! anything about the values themselves. Those are the gate's stated
//! non-claims.

use crate::core_ir::CoreIR;

/// Bytes per emitted `Int64` word.
pub const WORD: u64 = 8;

/// Bytes of compiler working set charged per visited CoreIR node. This is the
/// pass's own bound (node, its children vector entry, and its name), used for
/// the `N10` arena check rather than as a claim about the target.
pub const ARENA_PER_NODE: u64 = 96;

/// One value the emitter materializes as a local.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalValue {
    pub name: String,
    pub words: u64,
    /// Live interval `[first, last)` in the walk's step numbering.
    pub first: u64,
    pub last: u64,
}

/// One loop accumulator the emitter keeps in the register file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accumulator {
    pub name: String,
    pub words: u64,
    pub first: u64,
    pub last: u64,
}

/// What one module's emission needs from the machine it is built for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareRequirements {
    pub module: String,
    pub locals: Vec<LocalValue>,
    pub accumulators: Vec<Accumulator>,
    pub nodes: usize,
    pub arena_bytes: u64,
}

/// Walk `term` and report the footprint `emit_austral` will have.
pub fn footprint(module: &str, term: &CoreIR) -> HardwareRequirements {
    let mut walker = Walker {
        step: 0,
        nodes: 0,
        locals: Vec::new(),
        accumulators: Vec::new(),
    };
    walker.walk(term);
    HardwareRequirements {
        module: module.to_string(),
        locals: walker.locals,
        accumulators: walker.accumulators,
        nodes: walker.nodes,
        // Saturating: a term so large that its own bound overflows cannot claim
        // a small arena.
        arena_bytes: u64::try_from(walker.nodes)
            .unwrap_or(u64::MAX)
            .saturating_mul(ARENA_PER_NODE),
    }
}

struct Walker {
    step: u64,
    nodes: usize,
    locals: Vec<LocalValue>,
    accumulators: Vec<Accumulator>,
}

impl Walker {
    /// Walk `term`, returning the step at which its evaluation ends.
    fn walk(&mut self, term: &CoreIR) -> u64 {
        self.nodes += 1;
        self.step += 1;
        let start = self.step;
        match term {
            CoreIR::Let(id, value, body) => {
                self.walk(value);
                let end = self.walk(body);
                self.locals.push(LocalValue {
                    name: id.clone(),
                    words: 1,
                    first: start,
                    last: end + 1,
                });
                end
            }
            CoreIR::Con(tag, args) => {
                let mut end = start;
                for arg in args {
                    end = self.walk(arg);
                }
                if !args.is_empty() {
                    // `TagN(a, b, …)` is staged as one payload of `k` words.
                    self.locals.push(LocalValue {
                        name: format!("Tag{tag}"),
                        words: args.len() as u64,
                        first: start,
                        last: end + 1,
                    });
                }
                end
            }
            CoreIR::Fold(step, init, list) => {
                // The accumulator exists across the whole loop, so it is live
                // while every part of the step, seed and list is evaluated.
                self.walk(step);
                self.walk(init);
                let end = self.walk(list);
                self.accumulators.push(Accumulator {
                    name: format!("fold-acc@{start}"),
                    words: 1,
                    first: start,
                    last: end + 1,
                });
                end
            }
            CoreIR::Lam(id, body) => {
                // The emitter writes a top-level function and passes its
                // argument positionally: no captured environment to place. The
                // parameter is still a local once the function is entered.
                let end = self.walk(body);
                self.locals.push(LocalValue {
                    name: id.clone(),
                    words: 1,
                    first: start,
                    last: end + 1,
                });
                end
            }
            CoreIR::App(f, a) => self.walk(f).max(self.walk(a)),
            CoreIR::Prim(_, args) => {
                let mut end = start;
                for arg in args {
                    end = self.walk(arg);
                }
                end
            }
            CoreIR::Match(s, arms) => {
                let mut end = self.walk(s);
                for (_, body) in arms {
                    // Arms are alternatives: their intervals do not overlap, but
                    // the live-set sweep only sees intervals, so they are walked
                    // in order and each is bounded by its own end.
                    end = end.max(self.walk(body));
                }
                end
            }
            CoreIR::Clone(id, id1, id2, body) => {
                let end = self.walk(body);
                // The two copies are two live words over the same interval.
                self.locals.push(LocalValue {
                    name: format!("{id}~{id1}"),
                    words: 1,
                    first: start,
                    last: end + 1,
                });
                self.locals.push(LocalValue {
                    name: format!("{id}~{id2}"),
                    words: 1,
                    first: start,
                    last: end + 1,
                });
                end
            }
            CoreIR::Drop(_, body) => self.walk(body),
            CoreIR::Var(_) | CoreIR::Lit(_) => start,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ir::{Literal, PrimOp};

    fn lit(v: i64) -> CoreIR {
        CoreIR::Lit(Literal::Int64(v))
    }

    fn add(a: CoreIR, b: CoreIR) -> CoreIR {
        CoreIR::Prim(PrimOp::Add64, vec![a, b])
    }

    fn step_fn() -> CoreIR {
        // function step(h: Int64, a: Int64): Int64 is return (h - a); end;
        CoreIR::Lam(
            "h".into(),
            Box::new(CoreIR::Lam(
                "a".into(),
                Box::new(CoreIR::Prim(
                    PrimOp::Sub64,
                    vec![CoreIR::Var("h".into()), CoreIR::Var("a".into())],
                )),
            )),
        )
    }

    #[test]
    fn a_let_is_one_live_word() {
        // let x: Int64 = 2; return (x + 3);
        let term = CoreIR::Let(
            "x".into(),
            Box::new(lit(2)),
            Box::new(add(CoreIR::Var("x".into()), lit(3))),
        );
        let reqs = footprint("LogosModule", &term);
        let x: Vec<&LocalValue> = reqs.locals.iter().filter(|l| l.name == "x").collect();
        assert_eq!(x.len(), 1, "{reqs:?}");
        assert_eq!(x[0].words, 1);
        assert!(x[0].first < x[0].last);
        assert_eq!(reqs.arena_bytes, reqs.nodes as u64 * ARENA_PER_NODE);
    }

    #[test]
    fn a_fold_keeps_one_accumulator_for_the_whole_loop() {
        // fold(step, 3, Tag101(10, Tag100))
        let list = CoreIR::Con(101, vec![lit(10), CoreIR::Con(100, vec![])]);
        let term = CoreIR::Fold(Box::new(step_fn()), Box::new(lit(3)), Box::new(list));
        let reqs = footprint("LogosModule", &term);
        assert_eq!(reqs.accumulators.len(), 1, "{reqs:?}");
        // The accumulator spans the entire loop, so it overlaps every value the
        // loop body materializes.
        let acc = &reqs.accumulators[0];
        for local in &reqs.locals {
            assert!(
                local.first < acc.last && acc.first < local.last,
                "accumulator {acc:?} does not overlap local {local:?}"
            );
        }
    }

    #[test]
    fn nested_folds_overlap_at_the_peak() {
        // An inner fold inside the outer fold's step: both accumulators are
        // live at once, which is what the gate's peak sweep must see.
        let inner = CoreIR::Fold(
            Box::new(step_fn()),
            Box::new(lit(1)),
            Box::new(CoreIR::Con(100, vec![])),
        );
        let term = CoreIR::Fold(
            Box::new(CoreIR::Lam("h".into(), Box::new(inner))),
            Box::new(lit(0)),
            Box::new(CoreIR::Con(100, vec![])),
        );
        let reqs = footprint("LogosModule", &term);
        assert_eq!(reqs.accumulators.len(), 2, "{reqs:?}");
        let [a, b] = [&reqs.accumulators[0], &reqs.accumulators[1]];
        assert!(
            a.first < b.last && b.first < a.last,
            "nested accumulators must overlap: {a:?} {b:?}"
        );
    }

    #[test]
    fn a_constructor_payload_is_staged_as_its_arity() {
        let term = CoreIR::Con(101, vec![lit(10), lit(4), lit(2)]);
        let reqs = footprint("LogosModule", &term);
        assert_eq!(reqs.locals.len(), 1);
        assert_eq!(reqs.locals[0].words, 3);
    }

    #[test]
    fn the_footprint_is_deterministic() {
        let term = CoreIR::Let(
            "x".into(),
            Box::new(lit(2)),
            Box::new(add(CoreIR::Var("x".into()), lit(3))),
        );
        assert_eq!(footprint("M", &term), footprint("M", &term));
    }
}
