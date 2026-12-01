//! A CNF + LRAT refutation checker (the RUP fragment).
//!
//! Why this exists: `docs/ULTRAFINITIST_LIQUID_COMPILER.md` records the last
//! open clause of non-claim N9 — "never accept an `unsat`/`sat` verdict without
//! the in-compiler checker". The `TRL-U` and `QF_BV` legs run `why3`/alt-ergo as
//! a subprocess and reduce its output to a boolean, which is exactly the verdict
//! this module refuses to trust. Here the verdict is a *proof object*: a DIMACS
//! CNF plus an LRAT derivation, both text, both checked by [`check`] by
//! unit-propagation (RUP) only.
//!
//! RAT steps are deliberately unsupported: nothing here emits one, and a
//! checker that silently accepts a hint shape it does not implement is worse
//! than no checker. A negative hint is [`LratError::RatUnsupported`].
//!
//! The checker is independent of the emitter in [`crate::bvcert`]: it reads the
//! two texts and nothing else, so the same certificate can be handed to any
//! external LRAT checker (`lrat-check`, `cake_lpr`) and must also be accepted
//! there.

use std::collections::HashMap;
use std::fmt;

/// A CNF in DIMACS order. Clause ids are 1-based (`clauses[i]` is id `i + 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cnf {
    pub num_vars: u32,
    pub clauses: Vec<Vec<i32>>,
}

impl Cnf {
    pub fn new(num_vars: u32) -> Cnf {
        Cnf {
            num_vars,
            clauses: Vec::new(),
        }
    }

    /// Append a clause and return its 1-based id.
    pub fn add(&mut self, lits: &[i32]) -> u32 {
        self.clauses.push(lits.to_vec());
        self.clauses.len() as u32
    }

    /// The clause id of the `i`-th clause (1-based), for a proof that has to
    /// name it.
    pub fn id_of(&self, index: usize) -> u32 {
        (index + 1) as u32
    }

    pub fn to_dimacs(&self) -> String {
        let mut out = format!("p cnf {} {}\n", self.num_vars, self.clauses.len());
        for clause in &self.clauses {
            for lit in clause {
                out.push_str(&lit.to_string());
                out.push(' ');
            }
            out.push_str("0\n");
        }
        out
    }

    pub fn from_dimacs(text: &str) -> Result<Cnf, LratError> {
        let mut num_vars: Option<u32> = None;
        let mut declared: Option<usize> = None;
        let mut clauses: Vec<Vec<i32>> = Vec::new();
        let mut current: Vec<i32> = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('c') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("p cnf ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let (Some(v), Some(c)) = (
                    parts.first().and_then(|s| s.parse::<u32>().ok()),
                    parts.get(1).and_then(|s| s.parse::<usize>().ok()),
                ) else {
                    return Err(LratError::Parse {
                        line: i + 1,
                        what: "malformed `p cnf` header".into(),
                    });
                };
                num_vars = Some(v);
                declared = Some(c);
                continue;
            }
            for token in line.split_whitespace() {
                let lit = token.parse::<i32>().map_err(|_| LratError::Parse {
                    line: i + 1,
                    what: format!("`{token}` is not a literal"),
                })?;
                if lit == 0 {
                    clauses.push(std::mem::take(&mut current));
                } else {
                    current.push(lit);
                }
            }
        }
        if !current.is_empty() {
            return Err(LratError::Parse {
                line: 0,
                what: "unterminated clause (no trailing 0)".into(),
            });
        }
        let Some(num_vars) = num_vars else {
            return Err(LratError::Parse {
                line: 0,
                what: "no `p cnf` header".into(),
            });
        };
        if let Some(c) = declared
            && c != clauses.len()
        {
            return Err(LratError::ClauseCount {
                declared: c as u32,
                actual: clauses.len(),
            });
        }
        for (index, clause) in clauses.iter().enumerate() {
            for lit in clause {
                if lit.unsigned_abs() > num_vars {
                    return Err(LratError::OutOfRange {
                        id: (index + 1) as u32,
                        lit: *lit,
                        num_vars,
                    });
                }
            }
        }
        Ok(Cnf { num_vars, clauses })
    }
}

/// One LRAT line: an addition with its RUP hints, or a deletion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LratStep {
    Add {
        id: u32,
        clause: Vec<i32>,
        hints: Vec<i32>,
    },
    Delete(Vec<u32>),
}

/// What a successful check covered, so a caller can report it instead of
/// claiming "proved".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checked {
    pub clauses: usize,
    pub additions: usize,
    pub deletions: usize,
    pub empty_clause_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LratError {
    Parse {
        line: usize,
        what: String,
    },
    ClauseCount {
        declared: u32,
        actual: usize,
    },
    OutOfRange {
        id: u32,
        lit: i32,
        num_vars: u32,
    },
    UnknownHint {
        id: u32,
    },
    /// A hint that was neither unit nor falsified under the current assignment.
    NotUnit {
        id: u32,
    },
    DuplicateId {
        id: u32,
    },
    /// A negative hint asks for a RAT step, which this checker does not
    /// implement (see the module note).
    RatUnsupported {
        id: u32,
    },
    /// Unit propagation exhausted the hints without a conflict, so the step is
    /// not RUP.
    NoConflict {
        id: u32,
    },
    /// The proof never derived the empty clause.
    NoEmptyClause,
}

impl fmt::Display for LratError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LratError::Parse { line, what } => write!(f, "LRAT parse error at line {line}: {what}"),
            LratError::ClauseCount { declared, actual } => write!(
                f,
                "the `p cnf` header declares {declared} clauses but the file holds {actual}"
            ),
            LratError::OutOfRange { id, lit, num_vars } => write!(
                f,
                "clause {id} uses literal {lit}, but the formula declares {num_vars} variables"
            ),
            LratError::UnknownHint { id } => {
                write!(f, "hint names clause {id}, which is not in the database")
            }
            LratError::NotUnit { id } => write!(
                f,
                "hint clause {id} is neither unit nor falsified, so the step is not RUP"
            ),
            LratError::DuplicateId { id } => write!(f, "clause id {id} is added twice"),
            LratError::RatUnsupported { id } => write!(
                f,
                "hint -{id} asks for a RAT step; this checker implements RUP only"
            ),
            LratError::NoConflict { id } => write!(
                f,
                "unit propagation over clause {id}'s hints found no conflict, so it is not RUP"
            ),
            LratError::NoEmptyClause => {
                write!(f, "the proof does not end by deriving the empty clause")
            }
        }
    }
}

impl std::error::Error for LratError {}

/// Parse LRAT text: `<id> <lits> 0 <hints> 0`, `d <ids> 0`, `c …` comments.
pub fn parse_lrat(text: &str) -> Result<Vec<LratStep>, LratError> {
    let mut steps = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let parse = |s: &str, field: &str| -> Result<i32, LratError> {
            s.parse::<i32>().map_err(|_| LratError::Parse {
                line: i + 1,
                what: format!("`{s}` in the {field} field is not an integer"),
            })
        };
        if tokens[0] == "d" {
            let mut ids = Vec::new();
            for token in &tokens[1..] {
                let id = parse(token, "deletion")?;
                if id == 0 {
                    break;
                }
                if id < 0 {
                    return Err(LratError::Parse {
                        line: i + 1,
                        what: "a deletion names a negative clause id".into(),
                    });
                }
                ids.push(id as u32);
            }
            steps.push(LratStep::Delete(ids));
            continue;
        }
        let id = parse(tokens[0], "clause id")?;
        if id <= 0 {
            return Err(LratError::Parse {
                line: i + 1,
                what: "clause ids are positive".into(),
            });
        }
        let mut cursor = 1;
        let mut clause = Vec::new();
        while cursor < tokens.len() {
            let lit = parse(tokens[cursor], "clause")?;
            cursor += 1;
            if lit == 0 {
                break;
            }
            clause.push(lit);
        }
        // The literal list must be terminated, and by `0`.
        if cursor > tokens.len() {
            return Err(LratError::Parse {
                line: i + 1,
                what: "unterminated literal list".into(),
            });
        }
        let mut hints = Vec::new();
        while cursor < tokens.len() {
            let hint = parse(tokens[cursor], "hint")?;
            cursor += 1;
            if hint == 0 {
                break;
            }
            hints.push(hint);
        }
        steps.push(LratStep::Add {
            id: id as u32,
            clause,
            hints,
        });
    }
    Ok(steps)
}

/// Check an LRAT derivation against a CNF: every added clause must be RUP with
/// its hints, and the proof must end with the empty clause.
pub fn check(cnf: &Cnf, proof: &[LratStep]) -> Result<Checked, LratError> {
    let mut db: Vec<Option<Vec<i32>>> = cnf.clauses.iter().cloned().map(Some).collect();
    let mut additions = 0usize;
    let mut deletions = 0usize;
    let mut last_add_was_empty = false;
    let mut empty_clause_id = 0u32;

    for step in proof {
        match step {
            LratStep::Add { id, clause, hints } => {
                if *id == 0 || (*id as usize) <= db.len() && db[*id as usize - 1].is_some() {
                    return Err(LratError::DuplicateId { id: *id });
                }
                for lit in clause {
                    if lit.unsigned_abs() > cnf.num_vars {
                        return Err(LratError::OutOfRange {
                            id: *id,
                            lit: *lit,
                            num_vars: cnf.num_vars,
                        });
                    }
                }
                rup(&db, cnf.num_vars, clause, hints).map_err(|e| match e {
                    // Attribute the failure to the step that carried it.
                    LratError::UnknownHint { .. }
                    | LratError::NotUnit { .. }
                    | LratError::RatUnsupported { .. } => e,
                    LratError::NoConflict { .. } => LratError::NoConflict { id: *id },
                    other => other,
                })?;
                if (*id as usize) > db.len() {
                    db.resize(*id as usize, None);
                }
                db[*id as usize - 1] = Some(clause.clone());
                additions += 1;
                last_add_was_empty = clause.is_empty();
                if clause.is_empty() {
                    empty_clause_id = *id;
                }
            }
            LratStep::Delete(ids) => {
                for id in ids {
                    if *id == 0 {
                        continue;
                    }
                    match db.get_mut(*id as usize - 1) {
                        Some(slot) if slot.is_some() => {
                            *slot = None;
                            deletions += 1;
                        }
                        _ => {
                            return Err(LratError::Parse {
                                line: 0,
                                what: format!("deletion of unknown clause {id}"),
                            });
                        }
                    }
                }
                last_add_was_empty = false;
            }
        }
    }

    if !last_add_was_empty {
        return Err(LratError::NoEmptyClause);
    }
    Ok(Checked {
        clauses: cnf.clauses.len(),
        additions,
        deletions,
        empty_clause_id,
    })
}

/// Check a certificate from its two texts: this is the entry point an
/// independent consumer (or the gate) uses.
pub fn verify_text(dimacs: &str, lrat: &str) -> Result<Checked, LratError> {
    let cnf = Cnf::from_dimacs(dimacs)?;
    let proof = parse_lrat(lrat)?;
    check(&cnf, &proof)
}

/// Reverse unit propagation: negate `clause`, then walk `hints` in order, each
/// of which must be unit (propagate it) or falsified (conflict).
fn rup(
    db: &[Option<Vec<i32>>],
    num_vars: u32,
    clause: &[i32],
    hints: &[i32],
) -> Result<(), LratError> {
    let mut assign: HashMap<i32, bool> = HashMap::new();
    for &lit in clause {
        if lit == 0 {
            return Err(LratError::Parse {
                line: 0,
                what: "a clause holds an embedded 0".into(),
            });
        }
        let var = lit.abs();
        if var > num_vars as i32 {
            return Err(LratError::OutOfRange {
                id: 0,
                lit,
                num_vars,
            });
        }
        let value = lit < 0;
        match assign.get(&var) {
            Some(&prev) if prev != value => {
                // A tautology: RUP holds vacuously, and no hint is consumed.
                return Ok(());
            }
            _ => {
                assign.insert(var, value);
            }
        }
    }
    for &hint in hints {
        if hint <= 0 {
            return Err(LratError::RatUnsupported {
                id: hint.unsigned_abs(),
            });
        }
        let some = db.get(hint as usize - 1).and_then(|c| c.as_ref());
        let Some(clause) = some else {
            return Err(LratError::UnknownHint { id: hint as u32 });
        };
        let mut unassigned: Vec<i32> = Vec::new();
        let mut satisfied = false;
        for &lit in clause {
            match assign.get(&lit.abs()) {
                Some(&value) => {
                    if value == (lit > 0) {
                        satisfied = true;
                        break;
                    }
                }
                None => unassigned.push(lit),
            }
        }
        if satisfied {
            return Err(LratError::NotUnit { id: hint as u32 });
        }
        match unassigned.len() {
            0 => return Ok(()),
            1 => {
                let lit = unassigned[0];
                assign.insert(lit.abs(), lit > 0);
            }
            _ => return Err(LratError::NotUnit { id: hint as u32 }),
        }
    }
    Err(LratError::NoConflict { id: 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(x)`, `(¬x ∨ y)`, `(¬y)` is unsatisfiable; the refutation derives the
    /// empty clause by plain unit propagation.
    fn tiny() -> (Cnf, Vec<LratStep>) {
        let mut cnf = Cnf::new(2);
        cnf.add(&[1]);
        cnf.add(&[-1, 2]);
        cnf.add(&[-2]);
        let proof = vec![
            LratStep::Add {
                id: 4,
                clause: vec![2],
                hints: vec![1, 2],
            },
            LratStep::Add {
                id: 5,
                clause: vec![],
                hints: vec![1, 4, 3],
            },
        ];
        (cnf, proof)
    }

    #[test]
    fn a_rup_refutation_checks() {
        let (cnf, proof) = tiny();
        let checked = check(&cnf, &proof).unwrap();
        assert_eq!(checked.empty_clause_id, 5);
        assert_eq!(checked.additions, 2);
    }

    #[test]
    fn a_proof_that_stops_short_of_the_conflict_is_rejected() {
        let (cnf, mut proof) = tiny();
        if let LratStep::Add { hints, .. } = &mut proof[0] {
            // Propagating clause 2 alone leaves no conflict.
            *hints = vec![2];
        }
        let err = check(&cnf, &proof).unwrap_err();
        assert!(matches!(err, LratError::NoConflict { .. }), "{err}");
    }

    #[test]
    fn a_satisfied_hint_is_rejected() {
        let (cnf, mut proof) = tiny();
        if let LratStep::Add { hints, .. } = &mut proof[1] {
            // Clause 2 (`{-1, 2}`) is unit here and propagates `2`, which
            // leaves the `{2}` unit hint satisfied rather than falsified.
            hints.insert(0, 2);
        }
        let err = check(&cnf, &proof).unwrap_err();
        assert!(matches!(err, LratError::NotUnit { .. }), "{err}");
    }

    #[test]
    fn a_substituted_clause_is_rejected() {
        let (cnf, mut proof) = tiny();
        if let LratStep::Add { clause, .. } = &mut proof[0] {
            *clause = vec![-2];
        }
        assert!(check(&cnf, &proof).is_err());
    }

    #[test]
    fn rat_hints_are_refused_rather_than_ignored() {
        let (cnf, mut proof) = tiny();
        if let LratStep::Add { hints, .. } = &mut proof[1] {
            // A RAT hint first, so the checker reaches it before any conflict.
            hints.insert(0, -2);
        }
        let err = check(&cnf, &proof).unwrap_err();
        assert!(matches!(err, LratError::RatUnsupported { .. }), "{err}");
    }

    #[test]
    fn a_proof_without_the_empty_clause_is_rejected() {
        let (cnf, proof) = tiny();
        let short = &proof[..1];
        assert_eq!(check(&cnf, short).unwrap_err(), LratError::NoEmptyClause);
    }

    #[test]
    fn the_two_texts_round_trip() {
        let (cnf, proof) = tiny();
        let dimacs = cnf.to_dimacs();
        let mut lrat = String::new();
        for step in &proof {
            match step {
                LratStep::Add { id, clause, hints } => {
                    lrat.push_str(&format!("{id} "));
                    for lit in clause {
                        lrat.push_str(&format!("{lit} "));
                    }
                    lrat.push_str("0 ");
                    for h in hints {
                        lrat.push_str(&format!("{h} "));
                    }
                    lrat.push_str("0\n");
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
        assert_eq!(Cnf::from_dimacs(&dimacs).unwrap(), cnf);
        let reparsed = parse_lrat(&lrat).unwrap();
        assert_eq!(reparsed, proof);
        verify_text(&dimacs, &lrat).unwrap();
    }

    #[test]
    fn a_truncated_dimacs_header_is_rejected() {
        let err = Cnf::from_dimacs("p cnf 2 5\n1 0\n").unwrap_err();
        assert!(matches!(err, LratError::ClauseCount { .. }), "{err}");
    }
}
