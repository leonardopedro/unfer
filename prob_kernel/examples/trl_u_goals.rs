//! UL2: the general `TRL-U` sort obligations, as the goals this leg emits.
//!
//! ```sh
//! ../australVM/scripts/regen-goal-golden trl_u          # write the golden
//! ../australVM/scripts/regen-goal-golden trl_u --check  # or just fail if stale
//! ```
//!
//! One line per goal, `id<TAB>body`, over the four kinds
//! `prob_kernel::whyml::TrlUKind` re-checks: a `Rat` inside the A1 carrier, an
//! ordered `Enclosure`, a `ProbVec` on the simplex, and a `decideGram`
//! certificate. australVM's Liquid leg states the same four from its own exact
//! rationals (`LiquidConstraints.trl_u_goals`) and compares its goal set against
//! this file, so the two legs cannot drift about a figure without the comparison
//! failing on one side. Regenerate it here, never by hand.
//!
//! The figures are chosen to exercise the shapes rather than to be minimal:
//! `3/4` is a kernel `Rat` (`carrier_ok 3 4`); the enclosure `[1/2, 3/4]` has
//! two distinct positive denominators (the strict order, not reflexivity); the
//! vector `1/4, 1/4, 1/2` has a common denominator of `4`, so the simplex goal
//! is one integer identity; and the Gram matrix is the rank-1 `3×3` all-ones
//! matrix, whose `decide_gram` pivots are `1, 0, 0` — two *zero* pivots, which
//! is the semidefinite case the decision has to get right, and the one whose
//! `Truth`-collapsing is easiest to get wrong (an empty pivot list would emit
//! `True`, and this one must not).

use prob_kernel::usmk::{decide_gram, Enclosure, ProbVec, Rat};
use prob_kernel::whyml::{TrlUDeclaration, trl_u_emit};
use unfer_protocol::WhymlOp;

fn three_quarters() -> Rat {
    Rat::new(3, 4).expect("3/4 is inside the A1 carrier")
}

fn half() -> Rat {
    Rat::new(1, 2).expect("1/2 is inside the A1 carrier")
}

/// The rank-1 `3×3` all-ones Gram matrix: PSD, rank 1, pivots `1, 0, 0`.
fn rank_one_gram() -> Vec<Vec<Rat>> {
    let one = Rat::ONE;
    vec![vec![one; 3]; 3]
}

fn declarations() -> Vec<TrlUDeclaration> {
    let entry = three_quarters();
    let enclosure =
        Enclosure::new(half(), entry).expect("1/2 <= 3/4, so the pair is ordered");
    let simplex = ProbVec::new(vec![
        Rat::new(1, 4).expect("1/4"),
        Rat::new(1, 4).expect("1/4"),
        half(),
    ])
    .expect("1/4 + 1/4 + 1/2 = 1");
    let gram = decide_gram(&rank_one_gram(), 3).expect("the all-ones matrix is PSD");
    vec![
        TrlUDeclaration::rat("wire", entry),
        TrlUDeclaration::enclosure("bracket", &enclosure),
        TrlUDeclaration::prob_vec("mix", &simplex),
        TrlUDeclaration::gram("gram", &gram, 3),
    ]
}

fn main() {
    let report = trl_u_emit("TrlUProbe", &declarations(), WhymlOp::Emit, 30_000)
        .expect("every witness is inside the A1 carrier");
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
