//! Bit-blasted 64-bit word goals and their LRAT refutations.
//!
//! [`crate::whyml`] asks a solver about the UL4b hardware-bound obligations and
//! reduces its answer to a boolean — a verdict, not a proof. This module builds
//! the other half of the plan's N9 clause: the same obligations are bit-blasted
//! into a CNF, a RUP derivation of the empty clause is written out as LRAT, and
//! [`crate::lrat::verify_text`] (or any external LRAT checker) re-derives it. A build
//! that depends on one of these bounds consumes the certificate, not the
//! solver's word.
//!
//! The fragment is the one the emitters produce: ground 64-bit words,
//! `add`/`sub`, bitwise `and`, a constant `shl`, and the unsigned comparisons
//! `ule`/`ult`. Bitwise ops are here because `E6002` and `E6003` are membership
//! tests — bit `index` of a declared mask — and the solver leg cannot emit them
//! at 64 bits, so the certificate is the only leg that covers those two codes.
//! There is no multiplication, no variable shift and no memory model: anything
//! else would be a claim this encoding cannot back.

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use crate::lrat::{Cnf, LratStep};
use crate::whyml::{HwObligation, footprint_word};

/// The word width: the target's own, and the width the `QF_BV` leg emits.
pub const BV_WIDTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvError {
    /// The goal is false, so no certificate exists. Carries the goal so a
    /// refusal can say which bound failed and what it claimed.
    Refuted { goal: String },
    /// A certificate needs at least one goal to refute the negated conjunction.
    NoGoals,
    /// The emitter lost track of a literal's value, which is a bug in this
    /// module rather than a property of the goal.
    Internal { reason: String },
    /// The emitted proof did not check (the self-check every certificate runs
    /// before it is returned).
    SelfCheck { reason: String },
}

impl fmt::Display for BvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BvError::Refuted { goal } => {
                write!(f, "obligation `{goal}` is false, so it has no certificate")
            }
            BvError::NoGoals => write!(f, "a certificate over no goal proves nothing"),
            BvError::Internal { reason } => write!(f, "bit-blaster invariant broken: {reason}"),
            BvError::SelfCheck { reason } => {
                write!(f, "the emitted LRAT certificate does not check: {reason}")
            }
        }
    }
}

impl std::error::Error for BvError {}

/// A ground 64-bit word expression. Only the operations the UL4b emitters use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvExpr {
    Const(u64),
    Add(Box<BvExpr>, Box<BvExpr>),
    Sub(Box<BvExpr>, Box<BvExpr>),
    /// Bitwise `a & b` — the mask half of `E6002`/`E6003`.
    And(Box<BvExpr>, Box<BvExpr>),
    /// `a << k` for a constant `k`. A variable amount would be out of the
    /// fragment: the emitters index a mask by an enum discriminant, which is a
    /// compile-time constant.
    Shl(Box<BvExpr>, u32),
}

impl BvExpr {
    /// Evaluate it as the hardware would: 64-bit words, wrapping.
    pub fn eval(&self) -> u64 {
        match self {
            BvExpr::Const(v) => *v,
            BvExpr::Add(a, b) => a.eval().wrapping_add(b.eval()),
            BvExpr::Sub(a, b) => a.eval().wrapping_sub(b.eval()),
            BvExpr::And(a, b) => a.eval() & b.eval(),
            // A shift past the word is the zero word, not a panic.
            BvExpr::Shl(a, k) => a.eval().checked_shl(*k).unwrap_or(0),
        }
    }

    /// Bit `index` of `mask` — the shape `E6002`/`E6003` both reduce to.
    pub fn bit_of(mask: u64, index: u32) -> BvExpr {
        BvExpr::And(
            Box::new(BvExpr::Const(mask)),
            Box::new(BvExpr::Shl(Box::new(BvExpr::Const(1)), index)),
        )
    }

    fn render(&self) -> String {
        match self {
            BvExpr::Const(v) => format!("0x{v:016X}"),
            BvExpr::Add(a, b) => format!("add({}, {})", a.render(), b.render()),
            BvExpr::Sub(a, b) => format!("sub({}, {})", a.render(), b.render()),
            BvExpr::And(a, b) => format!("band({}, {})", a.render(), b.render()),
            BvExpr::Shl(a, k) => format!("shl({}, {k})", a.render()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvGoalKind {
    /// `a <= b` unsigned.
    Ule,
    /// `a < b` unsigned.
    Ult,
}

/// One ground word goal. `Ule` is what the capacity, peak and seam rules are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BvGoal {
    pub name: String,
    pub kind: BvGoalKind,
    pub a: BvExpr,
    pub b: BvExpr,
}

impl BvGoal {
    pub fn ule(name: impl Into<String>, a: BvExpr, b: BvExpr) -> BvGoal {
        BvGoal {
            name: name.into(),
            kind: BvGoalKind::Ule,
            a,
            b,
        }
    }

    pub fn ult(name: impl Into<String>, a: BvExpr, b: BvExpr) -> BvGoal {
        BvGoal {
            name: name.into(),
            kind: BvGoalKind::Ult,
            a,
            b,
        }
    }

    /// `mask & (1 << index) != 0` — the `E6002`/`E6003` membership goal.
    pub fn member(name: impl Into<String>, mask: u64, index: u32) -> BvGoal {
        BvGoal::ult(name, BvExpr::Const(0), BvExpr::bit_of(mask, index))
    }

    /// The goal's truth value, computed exactly (no solver involved).
    pub fn holds(&self) -> bool {
        let (a, b) = (self.a.eval(), self.b.eval());
        match self.kind {
            BvGoalKind::Ule => a <= b,
            BvGoalKind::Ult => a < b,
        }
    }

    /// `name: a <= b` — what a refusal quotes back.
    pub fn describe(&self) -> String {
        let op = match self.kind {
            BvGoalKind::Ule => "<=",
            BvGoalKind::Ult => "<",
        };
        format!(
            "{}: {} {} {}",
            self.name,
            self.a.render(),
            op,
            self.b.render()
        )
    }
}

/// A checked certificate: two texts, a hash of them, and what they cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BvCertificate {
    pub dimacs: String,
    pub lrat: String,
    pub sha256: String,
    pub goals: Vec<String>,
    pub vars: u32,
    pub clauses: usize,
    pub steps: usize,
    pub empty_clause_id: u32,
    pub engine_ms: u64,
}

impl BvCertificate {
    /// Re-check the certificate from its texts, the way an independent
    /// consumer would.
    pub fn verify(&self) -> Result<crate::lrat::Checked, crate::lrat::LratError> {
        crate::lrat::verify_text(&self.dimacs, &self.lrat)
    }
}

/// The word goals behind each UL4b obligation — the same formulas
/// [`crate::whyml::hw_emit`] writes in WhyML, so the solver leg and the
/// certificate leg cannot drift apart.
pub fn hw_goals(obligations: &[HwObligation]) -> Vec<BvGoal> {
    let mut goals = Vec::new();
    for (i, obligation) in obligations.iter().enumerate() {
        match obligation {
            HwObligation::Capacity {
                name,
                bytes,
                granule,
                capacity,
                ..
            } => {
                // The same rounding the WhyML emits: `bytes + (granule - 1)`
                // must not wrap, and the aligned size must fit.
                goals.push(BvGoal::ule(
                    format!("h{i}_{name}_round"),
                    BvExpr::Const(*bytes),
                    BvExpr::Add(
                        Box::new(BvExpr::Const(*bytes)),
                        Box::new(BvExpr::Sub(
                            Box::new(BvExpr::Const(*granule)),
                            Box::new(BvExpr::Const(1)),
                        )),
                    ),
                ));
                let aligned = crate::whyml::align_up_u64(*bytes, *granule);
                goals.push(BvGoal::ule(
                    format!("h{i}_{name}_fits"),
                    BvExpr::Const(aligned),
                    BvExpr::Const(*capacity),
                ));
            }
            HwObligation::Peak {
                name,
                sizes,
                capacity,
                ..
            } => {
                let mut acc = BvExpr::Const(sizes[0]);
                for (step, size) in sizes.iter().enumerate().skip(1) {
                    let next = BvExpr::Add(Box::new(acc.clone()), Box::new(BvExpr::Const(*size)));
                    goals.push(BvGoal::ule(
                        format!("h{i}_{name}_narrow{step}"),
                        acc.clone(),
                        next.clone(),
                    ));
                    acc = next;
                }
                goals.push(BvGoal::ule(
                    format!("h{i}_{name}_fits"),
                    acc,
                    BvExpr::Const(*capacity),
                ));
            }
            HwObligation::Seam {
                name,
                hops,
                claimed,
                required,
            } => {
                let claim = footprint_word(*claimed);
                for (hop, arrival) in hops.iter().enumerate() {
                    goals.push(BvGoal::ule(
                        format!("h{i}_{name}_hop{hop}"),
                        BvExpr::Const(footprint_word(*arrival)),
                        BvExpr::Const(claim),
                    ));
                }
                goals.push(BvGoal::ule(
                    format!("h{i}_{name}_demand"),
                    BvExpr::Const(claim),
                    BvExpr::Const(footprint_word(*required)),
                ));
            }
            // The bit tests. `E6002` is the same formula as `E6003` over a
            // different declared mask, so they share one goal shape.
            HwObligation::Edge { name, mask, index } => goals.push(BvGoal::member(
                format!("h{i}_{name}_declared"),
                *mask,
                *index,
            )),
            HwObligation::Visibility { name, mask, index } => goals.push(BvGoal::member(
                format!("h{i}_{name}_visible"),
                *mask,
                *index,
            )),
        }
    }
    goals
}

/// Bit-blast `goals` and derive the empty clause from their negated
/// conjunction. Fails (with [`BvError::Refuted`]) on a false goal: there is no
/// certificate for a bound the hardware does not meet, and none is invented.
pub fn certify(goals: &[BvGoal]) -> Result<BvCertificate, BvError> {
    if goals.is_empty() {
        return Err(BvError::NoGoals);
    }
    let started = Instant::now();
    for goal in goals {
        if !goal.holds() {
            return Err(BvError::Refuted {
                goal: goal.describe(),
            });
        }
    }

    let mut blaster = Blaster::new();
    let mut values = Values::default();
    let mut goal_lits = Vec::with_capacity(goals.len());
    for goal in goals {
        let a = blaster.word(&goal.a, &mut values);
        let b = blaster.word(&goal.b, &mut values);
        // `a <= b` is `not (b < a)`: the comparator is strict, so the
        // non-strict goal is its negation with the operands swapped.
        let lit = match goal.kind {
            BvGoalKind::Ult => blaster.ult(&a, &b, &mut values),
            BvGoalKind::Ule => -blaster.ult(&b, &a, &mut values),
        };
        goal_lits.push(lit);
    }
    // The refutation target: at least one goal fails.
    let refute = blaster
        .cnf
        .add(&goal_lits.iter().map(|l| -l).collect::<Vec<_>>());

    let mut proof = Vec::with_capacity(blaster.gates.len() + 1);
    let mut next_id = blaster.cnf.clauses.len() as u32 + 1;
    let mut assign: HashMap<i32, bool> = HashMap::new();
    for gate in &blaster.gates {
        let (x, y) = (gate.inputs[0], gate.inputs[1]);
        let tx = values.truth_of(x).ok_or_else(|| BvError::Internal {
            reason: format!("gate {x} input `{x}` has no value"),
        })?;
        let ty = values.truth_of(y).ok_or_else(|| BvError::Internal {
            reason: format!("gate {} input `{y}` has no value", gate.out),
        })?;
        let out = match gate.kind {
            GateKind::And => tx && ty,
            GateKind::Or => tx || ty,
        };
        let target = if out { gate.out } else { -gate.out };

        // Replay exactly what the checker will do: falsify `target` (so a
        // positive target is assumed false and a negative one true), feed the
        // inputs' unit clauses as hints, then the gate clause they falsify.
        assign.clear();
        assign.insert(target.abs(), target < 0);
        let mut hints: Vec<i32> = Vec::new();
        for lit in [x, y] {
            let unit = values.unit_of(lit).ok_or_else(|| BvError::Internal {
                reason: format!("gate {} input `{lit}` has no unit clause", gate.out),
            })?;
            if assign.contains_key(&lit.abs()) {
                // The same variable twice (or a literal already fixed): the
                // second hint would not be unit, so it is not hinted.
                continue;
            }
            let value = values.var_value(lit).ok_or_else(|| BvError::Internal {
                reason: format!("gate {} input `{lit}` has no value", gate.out),
            })?;
            assign.insert(lit.abs(), value);
            hints.push(unit as i32);
        }
        let falsified = gate
            .clauses
            .iter()
            .find(|cid| clause_falsified(&blaster.cnf.clauses[**cid as usize - 1], &assign))
            .copied()
            .ok_or_else(|| BvError::Internal {
                reason: format!("no clause of gate {} is falsified by its inputs", gate.out),
            })?;
        hints.push(falsified as i32);
        proof.push(LratStep::Add {
            id: next_id,
            clause: vec![target],
            hints,
        });
        values.set(target, next_id);
        next_id += 1;
    }

    let mut hints = Vec::with_capacity(goal_lits.len() + 1);
    for lit in &goal_lits {
        let unit = values.unit_of(*lit).ok_or_else(|| BvError::Internal {
            reason: format!("goal literal `{lit}` has no unit clause"),
        })?;
        hints.push(unit as i32);
    }
    hints.push(refute as i32);
    proof.push(LratStep::Add {
        id: next_id,
        clause: Vec::new(),
        hints,
    });

    let dimacs = blaster.cnf.to_dimacs();
    let mut lrat = String::new();
    for step in &proof {
        match step {
            LratStep::Add { id, clause, hints } => {
                lrat.push_str(&id.to_string());
                for lit in clause {
                    lrat.push_str(&format!(" {lit}"));
                }
                lrat.push_str(" 0");
                for hint in hints {
                    lrat.push_str(&format!(" {hint}"));
                }
                lrat.push_str(" 0\n");
            }
            LratStep::Delete(ids) => {
                lrat.push('d');
                for id in ids {
                    lrat.push_str(&format!(" {id}"));
                }
                lrat.push_str(" 0\n");
            }
        }
    }

    let checked = crate::lrat::verify_text(&dimacs, &lrat).map_err(|e| BvError::SelfCheck {
        reason: e.to_string(),
    })?;

    let sha256 = {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(dimacs.as_bytes());
        hasher.update(b"\n");
        hasher.update(lrat.as_bytes());
        hex::encode(hasher.finalize())
    };

    Ok(BvCertificate {
        dimacs,
        lrat,
        sha256,
        goals: goals.iter().map(|g| g.name.clone()).collect(),
        vars: blaster.cnf.num_vars,
        clauses: checked.clauses,
        steps: proof.len(),
        empty_clause_id: checked.empty_clause_id,
        engine_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// Certify the UL4b obligations: the seam (`E6029`) and capacity/peak
/// (`E6009`/`E6010`) bounds, as one refutation of their conjunction.
pub fn certify_obligations(obligations: &[HwObligation]) -> Result<BvCertificate, BvError> {
    certify(&hw_goals(obligations))
}

/// Certify only the seam obligations (`E6029`) — the fragment a seam-only
/// consumer checks.
pub fn certify_seams(obligations: &[HwObligation]) -> Result<BvCertificate, BvError> {
    let seams: Vec<HwObligation> = obligations
        .iter()
        .filter(|o| matches!(o, HwObligation::Seam { .. }))
        .cloned()
        .collect();
    certify(&hw_goals(&seams))
}

fn clause_falsified(clause: &[i32], assign: &HashMap<i32, bool>) -> bool {
    clause.iter().all(|lit| match assign.get(&lit.abs()) {
        Some(&value) => value != (*lit > 0),
        None => false,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateKind {
    And,
    Or,
}

struct Gate {
    out: i32,
    inputs: [i32; 2],
    clauses: [u32; 3],
    kind: GateKind,
}

/// Literal values discovered while emitting, with the id of the unit clause
/// that established each true literal.
#[derive(Default)]
struct Values {
    truth: HashMap<i32, bool>,
    unit: HashMap<i32, u32>,
}

impl Values {
    fn set(&mut self, true_lit: i32, clause: u32) {
        self.truth.insert(true_lit.abs(), true_lit > 0);
        self.unit.insert(true_lit, clause);
    }

    fn truth_of(&self, lit: i32) -> Option<bool> {
        self.truth
            .get(&lit.abs())
            .map(|&value| if lit > 0 { value } else { !value })
    }

    /// The variable's own value (not the literal's).
    fn var_value(&self, lit: i32) -> Option<bool> {
        self.truth.get(&lit.abs()).copied()
    }

    fn unit_of(&self, lit: i32) -> Option<u32> {
        let truth = self.truth_of(lit)?;
        let true_lit = if truth { lit } else { -lit };
        self.unit.get(&true_lit).copied()
    }
}

struct Blaster {
    cnf: Cnf,
    gates: Vec<Gate>,
    next_var: i32,
}

impl Blaster {
    fn new() -> Blaster {
        Blaster {
            cnf: Cnf::new(0),
            gates: Vec::new(),
            next_var: 1,
        }
    }

    fn var(&mut self) -> i32 {
        let v = self.next_var;
        self.next_var += 1;
        self.cnf.num_vars = v as u32;
        v
    }

    /// A variable fixed to `value` by a unit clause.
    fn fixed(&mut self, value: bool, values: &mut Values) -> i32 {
        let var = self.var();
        let true_lit = if value { var } else { -var };
        let id = self.cnf.add(&[true_lit]);
        values.set(true_lit, id);
        true_lit
    }

    /// A literal that is true iff `value`, with its own unit clause. (The
    /// constant is a fixed variable; the *bit* is the literal that reads it, so
    /// a zero bit is the negation of the asserted unit.)
    fn bit(&mut self, value: bool, values: &mut Values) -> i32 {
        let asserted = self.fixed(value, values);
        if value { asserted } else { -asserted }
    }

    /// 64 fresh variables fixed to `v`'s bits, least significant first.
    fn word(&mut self, expr: &BvExpr, values: &mut Values) -> [i32; BV_WIDTH] {
        match expr {
            BvExpr::Const(v) => {
                let mut bits = [0i32; BV_WIDTH];
                for (i, slot) in bits.iter_mut().enumerate() {
                    *slot = self.bit((v >> i) & 1 == 1, values);
                }
                bits
            }
            BvExpr::Add(a, b) => {
                let a = self.word(a, values);
                let b = self.word(b, values);
                let carry = self.bit(false, values);
                self.add_bits(&a, &b, carry)
            }
            BvExpr::Sub(a, b) => {
                let a = self.word(a, values);
                let b = self.word(b, values);
                // Two's complement: a + (~b) + 1.
                let negated: [i32; BV_WIDTH] = std::array::from_fn(|i| -b[i]);
                let one = self.bit(true, values);
                self.add_bits(&a, &negated, one)
            }
            BvExpr::And(a, b) => {
                // Pointwise: a bitwise mask is one gate per bit, with no carry
                // to keep track of.
                let a = self.word(a, values);
                let b = self.word(b, values);
                let mut bits = [0i32; BV_WIDTH];
                for i in 0..BV_WIDTH {
                    bits[i] = self.and(a[i], b[i]);
                }
                bits
            }
            BvExpr::Shl(a, k) => {
                // A constant shift is a wire renaming with a zero fill, not a
                // circuit: bit `i` of the result reads bit `i - k`.
                let a = self.word(a, values);
                let zero = self.bit(false, values);
                let k = *k as usize;
                std::array::from_fn(|i| if i >= k { a[i - k] } else { zero })
            }
        }
    }

    fn add_bits(
        &mut self,
        a: &[i32; BV_WIDTH],
        b: &[i32; BV_WIDTH],
        mut carry: i32,
    ) -> [i32; BV_WIDTH] {
        let mut sum = [0i32; BV_WIDTH];
        for i in 0..BV_WIDTH {
            let ab = self.xor(a[i], b[i]);
            sum[i] = self.xor(ab, carry);
            let both = self.and(a[i], b[i]);
            let any = self.or(a[i], b[i]);
            let carry_and = self.and(carry, any);
            carry = self.or(both, carry_and);
        }
        sum
    }

    fn and(&mut self, a: i32, b: i32) -> i32 {
        let z = self.var();
        let clauses = [
            self.cnf.add(&[-a, -b, z]),
            self.cnf.add(&[a, -z]),
            self.cnf.add(&[b, -z]),
        ];
        self.gates.push(Gate {
            out: z,
            inputs: [a, b],
            clauses,
            kind: GateKind::And,
        });
        z
    }

    fn or(&mut self, a: i32, b: i32) -> i32 {
        let z = self.var();
        let clauses = [
            self.cnf.add(&[a, b, -z]),
            self.cnf.add(&[-a, z]),
            self.cnf.add(&[-b, z]),
        ];
        self.gates.push(Gate {
            out: z,
            inputs: [a, b],
            clauses,
            kind: GateKind::Or,
        });
        z
    }

    fn xor(&mut self, a: i32, b: i32) -> i32 {
        let left = self.and(a, -b);
        let right = self.and(-a, b);
        self.or(left, right)
    }

    /// `a < b`, unsigned, most-significant bit first.
    fn ult(&mut self, a: &[i32; BV_WIDTH], b: &[i32; BV_WIDTH], values: &mut Values) -> i32 {
        // A false literal with its own unit clause, so every gate's inputs have
        // a unit to hint.
        let mut less = self.bit(false, values);
        // Least-significant bit first: a higher bit that disagrees decides the
        // comparison and everything below it only matters when they agree.
        for i in 0..BV_WIDTH {
            let below = self.and(-a[i], b[i]);
            let equal = {
                let x = self.xor(a[i], b[i]);
                -x
            };
            let rest = self.and(equal, less);
            less = self.or(below, rest);
        }
        less
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(v: u64) -> BvExpr {
        BvExpr::Const(v)
    }

    #[test]
    fn a_true_ground_goal_has_a_certificate() {
        let goals = vec![
            BvGoal::ule("fits", c(4096), c(1 << 20)),
            BvGoal::ule("seam", c(1), c(2)),
        ];
        let cert = certify(&goals).unwrap();
        assert!(cert.dimacs.starts_with("p cnf "));
        assert_eq!(cert.goals.len(), 2);
        assert_eq!(cert.sha256.len(), 64);
        // The texts alone re-check, which is what an external checker gets.
        let checked = cert.verify().unwrap();
        assert_eq!(checked.empty_clause_id, cert.empty_clause_id);
        assert!(cert.steps > 0);
    }

    #[test]
    fn a_false_goal_has_no_certificate() {
        let err = certify(&[BvGoal::ule("over", c(1 << 30), c(1024))]).unwrap_err();
        assert!(matches!(err, BvError::Refuted { .. }), "{err}");
    }

    #[test]
    fn a_tampered_proof_is_rejected() {
        let cert = certify(&[BvGoal::ule("fits", c(1), c(2))]).unwrap();
        let mut lrat = cert.lrat.clone();
        // Flip the first hint's id: the derivation must stop checking.
        let mut lines: Vec<String> = lrat.lines().map(|s| s.to_string()).collect();
        let first = &mut lines[0];
        let mut parts: Vec<String> = first.split_whitespace().map(|s| s.to_string()).collect();
        let last = parts.len() - 2;
        let value: i32 = parts[last].parse().unwrap();
        parts[last] = (value + 1).to_string();
        *first = parts.join(" ");
        lrat = lines.join("\n");
        assert!(crate::lrat::verify_text(&cert.dimacs, &lrat).is_err());
    }

    #[test]
    fn a_tampered_cnf_is_rejected() {
        let cert = certify(&[BvGoal::ule("fits", c(1), c(2))]).unwrap();
        // Drop the conjunction clause (the last one): the empty clause no
        // longer propagates to a conflict.
        let mut lines: Vec<String> = cert.dimacs.lines().map(|s| s.to_string()).collect();
        lines.pop();
        let body_lines = lines.len() - 1;
        lines[0] = format!("p cnf {} {body_lines}", cert.vars);
        let dimacs = lines.join("\n") + "\n";
        assert!(crate::lrat::verify_text(&dimacs, &cert.lrat).is_err());
    }

    #[test]
    fn sub_and_the_seam_chain_bit_blast() {
        // granule rounding: bytes + (granule - 1) must not wrap.
        let round = BvGoal::ule(
            "round",
            c(4096),
            BvExpr::Add(
                Box::new(c(4096)),
                Box::new(BvExpr::Sub(Box::new(c(256)), Box::new(c(1)))),
            ),
        );
        assert!(round.holds());
        certify(&[round]).unwrap();

        // A seam whose weakest hop is `Top` cannot meet a `Const` demand.
        let bad = BvGoal::ule("demand", c(2), c(1));
        assert!(!bad.holds());
        assert!(matches!(certify(&[bad]), Err(BvError::Refuted { .. })));
    }

    #[test]
    fn a_set_mask_bit_certifies_and_a_clear_one_does_not() {
        // `E6002`/`E6003` are bit tests: bit 3 set in the declared mask.
        assert!(BvGoal::member("edge", 0b1000, 3).holds());
        let cert = certify(&[BvGoal::member("edge", 0b1000, 3)]).unwrap();
        cert.verify().unwrap();

        // The same mask, one bit along: the declared edge does not exist.
        let missing = BvGoal::member("edge", 0b1000, 2);
        assert!(!missing.holds(), "{}", missing.describe());
        assert!(matches!(certify(&[missing]), Err(BvError::Refuted { .. })));
    }

    #[test]
    fn bit_of_agrees_with_the_mask_arithmetic() {
        for mask in [0u64, 1, 0b1010, u64::MAX] {
            for index in 0..64u32 {
                let expected = (mask >> index) & 1 == 1;
                assert_eq!(BvExpr::bit_of(mask, index).eval() != 0, expected);
            }
        }
        // A shift past the word is the zero word rather than an overflow.
        assert_eq!(BvExpr::Shl(Box::new(BvExpr::Const(1)), 64).eval(), 0);
        assert_eq!(BvExpr::Shl(Box::new(BvExpr::Const(1)), 63).eval(), 1 << 63);
    }

    #[test]
    fn the_membership_certificate_is_a_real_refutation_of_the_other_index() {
        // A certificate for `bit 3` proves nothing about `bit 2`: different
        // text, its own decision.
        let set = certify(&[BvGoal::member("edge", 0b1000, 3)]).unwrap();
        let asserted = certify(&[BvGoal::member("edge", 0b1111, 2)]).unwrap();
        assert_ne!(set.dimacs, asserted.dimacs);
        assert_ne!(set.sha256, asserted.sha256);
    }

    #[test]
    fn the_certificate_is_deterministic() {
        let goals = vec![BvGoal::ule("fits", c(7), c(9))];
        let a = certify(&goals).unwrap();
        let b = certify(&goals).unwrap();
        assert_eq!(a.dimacs, b.dimacs);
        assert_eq!(a.lrat, b.lrat);
        assert_eq!(a.sha256, b.sha256);
    }
}
