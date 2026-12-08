//! UL3: the `§8` Tent2M bounds, as the goals this leg emits.
//!
//! ```sh
//! ../australVM/scripts/regen-tent2m-golden            # write the golden
//! ../australVM/scripts/regen-tent2m-golden --check     # or just fail if stale
//! ```
//!
//! (The script runs `cargo run -p prob_kernel --example tent2m_goals` and writes
//! this example's stdout to that path; redirect it by hand only if the script is
//! unavailable, since a build that fails would blank the golden.)
//!
//! One line per goal, `id<TAB>body`, at the parameters the Why3 leg's own tests
//! use (`M = 8`, `γ = 1/2`, a mirror vector with weight on `k = M` and `M+1`,
//! `q = 1/2`, `tail = 0`, `Δ_cert = 1/10`, `n = 3`). australVM's Liquid leg
//! states the same bounds from its own exact rationals
//! (`LiquidConstraints.tent_goals`) and compares its goal set against this
//! file, so the two legs cannot drift about a figure without the comparison
//! failing on one side. Regenerate it here, never by hand: the figures are
//! `usmk`'s, cross-multiplied by the renderer.
//!
//! The bounds are the five `§8` theorems; the commutator bound is an equality
//! and emits two goals, so five bounds are six lines.

use prob_kernel::usmk::Rat;
use prob_kernel::whyml::{TrlUDeclaration, trl_u_emit};
use unfer_protocol::WhymlOp;

/// Mirror-sector weights: zero below `M`, then `1` at `k = M` and `1/2` at
/// `k = M + 1` — not the trivial zero vector, and inside the A1 carrier.
fn mirror_vector(m: u32) -> Vec<Rat> {
    (0..2 * m as usize)
        .map(|k| {
            let k = k as u32;
            if k < m {
                Rat::ZERO
            } else if k == m {
                Rat::ONE
            } else if k == m + 1 {
                Rat::new(1, 2).unwrap()
            } else {
                Rat::ZERO
            }
        })
        .collect()
}

fn tent_bounds(m: u32) -> Vec<TrlUDeclaration> {
    let half = Rat::HALF;
    let s: Vec<Rat> = (0..=3).map(|k| Rat::new(k as i64, 2).unwrap()).collect();
    let s_hat: Vec<Rat> = (0..=3).map(|k| Rat::from_i64(k as i64).unwrap()).collect();
    vec![
        TrlUDeclaration::tent_comm_bound(m).unwrap(),
        TrlUDeclaration::tent_mirror_contract(m, half, &mirror_vector(m)).unwrap(),
        TrlUDeclaration::tent_mehler_order(m).unwrap(),
        TrlUDeclaration::tent_u4_stopping(m, half, Rat::ZERO, Rat::new(1, 10).unwrap()).unwrap(),
        TrlUDeclaration::tent_c6_telescoping(3, &s, &s_hat).unwrap(),
    ]
}

fn main() {
    let report = trl_u_emit("TentSirk", &tent_bounds(8), WhymlOp::Emit, 30_000)
        .expect("the §8 bounds are inside the A1 carrier");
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
