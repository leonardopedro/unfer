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
//!   • a `fold` belonging to the SIRK/PCNL lanes is a **step loop**, so its seed
//!     crosses the stage seam in and its accumulator crosses back out — the
//!     [`SeamPath`] the `E6029` obligation is derived from ([`Lane`]);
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

/// The lowering lane an emitted module belongs to. A lane is what makes a
/// `fold` a *step loop*: `Standalone` computes on one machine and crosses no
/// seam, `Sirk`/`Pcnl` stage their step across the lane's declared path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    Standalone,
    Sirk,
    Pcnl,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Standalone => "standalone",
            Lane::Sirk => "sirk",
            Lane::Pcnl => "pcnl",
        }
    }

    /// Parse the name [`Lane::as_str`] writes. `None` is a lane this crate does
    /// not know, which a caller must refuse: silently dropping a lane would
    /// drop the seam claim with it.
    pub fn from_name(name: &str) -> Option<Lane> {
        match name {
            "standalone" => Some(Lane::Standalone),
            "sirk" => Some(Lane::Sirk),
            "pcnl" => Some(Lane::Pcnl),
            _ => None,
        }
    }
}

/// A memory space named the way the declared profiles name it. This crate
/// carries no capacities: a space exists here only because a seam crosses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    CpuDram,
    Hbm,
    L2,
    Smem,
    NpuSram,
}

impl Space {
    pub fn as_str(self) -> &'static str {
        match self {
            Space::CpuDram => "cpu_dram",
            Space::Hbm => "hbm",
            Space::L2 => "l2",
            Space::Smem => "smem",
            Space::NpuSram => "npu_sram",
        }
    }
}

/// The synchronization a hop of a seam requires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sync {
    DmaWait,
    Relaxed,
    ReleaseAcquire,
}

impl Sync {
    pub fn as_str(self) -> &'static str {
        match self {
            Sync::DmaWait => "dma-wait",
            Sync::Relaxed => "relaxed",
            Sync::ReleaseAcquire => "release-acquire",
        }
    }
}

/// The abstract footprint a staged value arrives with, in information order
/// (`Bot` strongest). The emitter materializes every value it stages, so a
/// step loop's arrivals are `Const`; a fancier lowering says so explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Footprint {
    Bot,
    Const,
    Top,
}

/// One hop of a seam: the two spaces and the synchronization the emitted
/// program uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeamLeg {
    pub from: Space,
    pub to: Space,
    pub sync: Sync,
    /// What the producer claims arrives on this hop.
    pub arrives: Footprint,
}

/// A value's path out of the host and back: the hops in order, and what the
/// consumer requires of the arrival. The gate turns each of these into the
/// `E6029` obligation and refuses the build when the declared profile does not
/// carry the path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeamPath {
    pub name: String,
    pub lane: Lane,
    pub hops: Vec<SeamLeg>,
    pub required: Footprint,
}

/// The seams one step loop of `lane` at walk step `start` crosses: the seed in
/// and the accumulator back out. `Standalone` crosses none, and a lane with no
/// step loop at all has no seam to report — a lane is only a claim where a
/// lowering actually loops.
///
/// This is the single place a lane's path is defined: [`footprint_for`]'s walk
/// calls it, `prob_kernel::buildgate::lane_seams` calls it for a compiler that
/// built its own plan, and neither restates the hops.
pub fn seam_paths(lane: Lane, start: u64) -> Vec<SeamPath> {
    match lane {
        Lane::Standalone => Vec::new(),
        Lane::Sirk => vec![
            sirk_path(format!("sirk step@{start} in"), true),
            sirk_path(format!("sirk step@{start} out"), false),
        ],
        Lane::Pcnl => vec![
            pcnl_path(format!("pcnl checkpoint@{start} in"), true),
            pcnl_path(format!("pcnl checkpoint@{start} out"), false),
        ],
    }
}

/// The stage path a `Sirk` step loop's seed and accumulator take: host DRAM →
/// HBM → L2 → SMEM and back, with the copy engine awaited on the PCIe hops and
/// a release/acquire at the shared-memory boundary.
fn sirk_path(name: String, inbound: bool) -> SeamPath {
    let dma = Sync::DmaWait;
    let relaxed = Sync::Relaxed;
    let fence = Sync::ReleaseAcquire;
    let hops = if inbound {
        vec![
            SeamLeg {
                from: Space::CpuDram,
                to: Space::Hbm,
                sync: dma,
                arrives: Footprint::Const,
            },
            SeamLeg {
                from: Space::Hbm,
                to: Space::L2,
                sync: relaxed,
                arrives: Footprint::Const,
            },
            SeamLeg {
                from: Space::L2,
                to: Space::Smem,
                sync: fence,
                arrives: Footprint::Const,
            },
        ]
    } else {
        vec![
            SeamLeg {
                from: Space::Smem,
                to: Space::L2,
                sync: fence,
                arrives: Footprint::Const,
            },
            SeamLeg {
                from: Space::L2,
                to: Space::Hbm,
                sync: relaxed,
                arrives: Footprint::Const,
            },
            SeamLeg {
                from: Space::Hbm,
                to: Space::CpuDram,
                sync: dma,
                arrives: Footprint::Const,
            },
        ]
    };
    SeamPath {
        name,
        lane: Lane::Sirk,
        hops,
        required: Footprint::Const,
    }
}

/// The stage path a `Pcnl` checkpoint loop takes: host DRAM ↔ NPU SRAM over the
/// USB DMA staging hop.
fn pcnl_path(name: String, inbound: bool) -> SeamPath {
    let (from, to) = if inbound {
        (Space::CpuDram, Space::NpuSram)
    } else {
        (Space::NpuSram, Space::CpuDram)
    };
    SeamPath {
        name,
        lane: Lane::Pcnl,
        hops: vec![SeamLeg {
            from,
            to,
            sync: Sync::DmaWait,
            arrives: Footprint::Const,
        }],
        required: Footprint::Const,
    }
}

/// What one module's emission needs from the machine it is built for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareRequirements {
    pub module: String,
    pub lane: Lane,
    pub locals: Vec<LocalValue>,
    pub accumulators: Vec<Accumulator>,
    /// The seams the module's step loops cross; empty for `Standalone`.
    pub seams: Vec<SeamPath>,
    pub nodes: usize,
    pub arena_bytes: u64,
}

/// Walk `term` and report the footprint `emit_austral` will have. The module
/// crosses no stage seam, so the walk reports no [`SeamPath`].
pub fn footprint(module: &str, term: &CoreIR) -> HardwareRequirements {
    footprint_for(module, term, Lane::Standalone)
}

/// Walk `term` as a module of `lane` and report the footprint `emit_austral`
/// will have, including the stage seams its step loops cross.
pub fn footprint_for(module: &str, term: &CoreIR, lane: Lane) -> HardwareRequirements {
    let mut walker = Walker {
        step: 0,
        nodes: 0,
        lane,
        locals: Vec::new(),
        accumulators: Vec::new(),
        seams: Vec::new(),
    };
    walker.walk(term);
    HardwareRequirements {
        module: module.to_string(),
        lane,
        locals: walker.locals,
        accumulators: walker.accumulators,
        seams: walker.seams,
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
    lane: Lane,
    locals: Vec<LocalValue>,
    accumulators: Vec<Accumulator>,
    seams: Vec<SeamPath>,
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
            // A branch materializes its condition and then one of its two
            // arms; both arms are walked so a footprint never under-reports.
            CoreIR::Ite(cond, yes, no) => {
                self.walk(cond);
                let yes_end = self.walk(yes);
                let no_end = self.walk(no);
                yes_end.max(no_end)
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
                // A lane's `fold` is a step loop: the seed is staged in from the
                // host and the accumulator is staged back out. `Standalone`
                // computes in place, so it crosses no seam and claims none.
                self.seams.extend(seam_paths(self.lane, start));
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
    fn a_standalone_module_crosses_no_seam() {
        let term = CoreIR::Fold(
            Box::new(step_fn()),
            Box::new(lit(0)),
            Box::new(CoreIR::Con(100, vec![])),
        );
        let reqs = footprint("LogosModule", &term);
        assert_eq!(reqs.lane, Lane::Standalone);
        assert!(reqs.seams.is_empty(), "{reqs:?}");
    }

    #[test]
    fn a_sirk_step_loop_reports_the_stage_path_in_and_out() {
        // Two folds, so the path is a property of the walk rather than of the
        // module name: each step loop crosses once in and once out.
        let term = CoreIR::Fold(
            Box::new(CoreIR::Lam(
                "h".into(),
                Box::new(CoreIR::Fold(
                    Box::new(step_fn()),
                    Box::new(lit(1)),
                    Box::new(CoreIR::Con(100, vec![])),
                )),
            )),
            Box::new(lit(0)),
            Box::new(CoreIR::Con(100, vec![])),
        );
        let reqs = footprint_for("LogosModule", &term, Lane::Sirk);
        assert_eq!(reqs.seams.len(), 4, "{reqs:?}");
        for seam in &reqs.seams {
            assert_eq!(seam.lane, Lane::Sirk);
            assert_eq!(seam.required, Footprint::Const);
            assert_eq!(seam.hops.len(), 3, "{seam:?}");
        }
        let inbound = &reqs.seams[0];
        assert_eq!(inbound.hops[0].from, Space::CpuDram);
        assert_eq!(inbound.hops[0].to, Space::Hbm);
        assert_eq!(inbound.hops[0].sync, Sync::DmaWait);
        assert_eq!(inbound.hops[2].to, Space::Smem);
        let outbound = &reqs.seams[1];
        assert_eq!(outbound.hops[0].from, Space::Smem);
        assert_eq!(outbound.hops[2].to, Space::CpuDram);
        assert_eq!(outbound.hops[2].sync, Sync::DmaWait);
    }

    #[test]
    fn a_pcnl_checkpoint_loop_reports_the_dma_pair() {
        let term = CoreIR::Fold(
            Box::new(step_fn()),
            Box::new(lit(0)),
            Box::new(CoreIR::Con(100, vec![])),
        );
        let reqs = footprint_for("LogosModule", &term, Lane::Pcnl);
        assert_eq!(reqs.seams.len(), 2, "{reqs:?}");
        let [inbound, outbound] = [&reqs.seams[0], &reqs.seams[1]];
        assert_eq!(inbound.hops[0].from, Space::CpuDram);
        assert_eq!(inbound.hops[0].to, Space::NpuSram);
        assert_eq!(outbound.hops[0].from, Space::NpuSram);
        assert_eq!(outbound.hops[0].to, Space::CpuDram);
        for seam in [inbound, outbound] {
            assert_eq!(seam.hops[0].sync, Sync::DmaWait);
        }
    }

    #[test]
    fn a_lane_with_no_step_loop_claims_no_seam() {
        // A lane only matters where a step loop exists: a constant module of the
        // SIRK lane still crosses nothing.
        let reqs = footprint_for("LogosModule", &lit(7), Lane::Sirk);
        assert!(reqs.seams.is_empty(), "{reqs:?}");
    }

    #[test]
    fn the_lane_names_round_trip() {
        for lane in [Lane::Standalone, Lane::Sirk, Lane::Pcnl] {
            assert_eq!(Lane::from_name(lane.as_str()), Some(lane));
        }
        assert_eq!(Lane::from_name("gpu"), None);
    }

    #[test]
    fn a_seam_path_is_the_lanes_own_path_in_and_out() {
        let paths = seam_paths(Lane::Sirk, 7);
        assert_eq!(paths.len(), 2, "{paths:?}");
        assert_eq!(paths[0].name, "sirk step@7 in");
        assert_eq!(paths[1].name, "sirk step@7 out");
        assert_eq!(paths[0].hops.len(), 3);
        assert!(seam_paths(Lane::Standalone, 7).is_empty());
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
