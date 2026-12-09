//! UL3b: the CRT finite-precision guards, as the goals this leg emits.
//!
//! ```sh
//! cargo run -q -p prob_kernel --example crt_goals
//! ```
//!
//! One line per goal, `id<TAB>body`, at the `crt_tent_m2_entry00_exact` frame
//! (`M = 2`, moduli `[3, 5, 7]`, `P = 105`, `S = 4`, entry `7/4`) plus the
//! rank-`2` budget and a bridge gap at its own edge.
//!
//! This is the artifact an OCaml `LiquidConstraints.crt_goals` leg compares
//! against, the same way `tent2m_goals` feeds `LiquidConstraints.tent_goals`:
//! the figures are `crtQuantInt_range_of_bound`, `real_eq_uSirk_error_of_exact_crt`,
//! `crtRoundingTerm_le`, and `crt_u4_transfer_from_uSirk` as `usmk`'s
//! `CrtFrame` states them, cross-multiplied by the renderer here. Never edit
//! the figures by hand — they are the frame's.

use prob_kernel::usmk::{CrtFrame, Rat};
use prob_kernel::whyml::{TrlUDeclaration, trl_u_emit};
use unfer_protocol::WhymlOp;

fn crt_guards() -> Vec<TrlUDeclaration> {
    let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
    let entry = Rat::new(7, 4).unwrap();
    vec![
        TrlUDeclaration::crt_wraparound("crt entry00", &frame, entry).unwrap(),
        TrlUDeclaration::crt_divisibility("crt entry00", &frame, entry).unwrap(),
        TrlUDeclaration::crt_matrix_budget("crt rank 2", &frame, 2, 1).unwrap(),
        TrlUDeclaration::crt_bridge_gap(
            "crt bridge",
            Rat::HALF,
            Rat::new(1, 3).unwrap(),
            Rat::new(1, 6).unwrap(),
        )
        .unwrap(),
    ]
}

fn main() {
    let report = trl_u_emit("CrtSirk", &crt_guards(), WhymlOp::Emit, 30_000)
        .expect("the UL3b guards are inside the A1 carrier");
    for line in report.whyml.lines() {
        let Some(rest) = line.trim().strip_prefix("goal ") else {
            continue;
        };
        let (id, body) = rest
            .split_once(": ")
            .expect("a goal line is `goal <id>: <term>`");
        println!("{id}\t{body}");
    }
}
