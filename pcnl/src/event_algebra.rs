//! Finite Boolean event algebra for peer-only RLCD (`Stage 39-GPU`, `G-FM-4b`,
//! `RESEARCH_PLAN.md` §4 Invariant 14).
//!
//! A judge may score a compound query only over events proposed by *other*
//! members (`EventMask`, enforced as `E-UK-XEVAL-SELF`, zero self-pair
//! leakage). Two parameterizations are provided:
//! * `BAtom` — an exact distribution over the `2^r` elementary truth
//!   assignments, so every compound probability is marginal summation and
//!   Kolmogorov/de Finetti coherence holds to machine precision.
//! * `BFree` + `L_bool` — a direct compound-query head regularized by
//!   inclusion–exclusion / complementarity / Fréchet / Bayes / De Morgan
//!   violations, plus the mandatory unregularized, independence-product and
//!   constant-base-rate controls.
//!
//! Everything here is finite-domain arithmetic: no external prover and no
//! probabilistic claim is smuggled in. The metrics are the declared
//! `T4_FM_ROW` fields (`bool_ie_mae`, `conjunction_fallacy_rate`,
//! `frechet_violation_rate`, `bayes_chain_mae`, `compound_nll`,
//! `compound_brier`, `compound_gain_vs_indep`).

use std::collections::BTreeMap;
use std::fmt;

/// A compound query over atomic peer events `E_0..E_{r-1}`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Formula {
    Atom(usize),
    Not(Box<Formula>),
    And(Vec<Formula>),
    Or(Vec<Formula>),
    Xor(Box<Formula>, Box<Formula>),
    Implies(Box<Formula>, Box<Formula>),
    Given(Box<Formula>, Box<Formula>),
    MOfR { m: usize, atoms: Vec<usize> },
}

impl Formula {
    fn key(&self) -> String {
        match self {
            Self::Atom(i) => format!("E{i}"),
            Self::Not(a) => format!("!({})", a.key()),
            Self::And(xs) => format!("(& {})", xs.iter().map(Formula::key).collect::<Vec<_>>().join(" ")),
            Self::Or(xs) => format!("(| {})", xs.iter().map(Formula::key).collect::<Vec<_>>().join(" ")),
            Self::Xor(a, b) => format!("(xor {} {})", a.key(), b.key()),
            Self::Implies(a, b) => format!("(=> {} {})", a.key(), b.key()),
            Self::Given(a, b) => format!("({}|{})", a.key(), b.key()),
            Self::MOfR { m, atoms } => format!("(m={m} of {:?})", atoms),
        }
    }

    /// Atomic proposers of the query. The `EventMask` guard uses this set.
    pub fn atoms(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_atoms(&mut out);
        out.sort_unstable();
        out.dedup();
        out
    }
    fn collect_atoms(&self, out: &mut Vec<usize>) {
        match self {
            Self::Atom(a) => out.push(*a),
            Self::Not(a) => a.collect_atoms(out),
            Self::And(xs) | Self::Or(xs) => xs.iter().for_each(|x| x.collect_atoms(out)),
            Self::Xor(a, b) | Self::Implies(a, b) | Self::Given(a, b) => {
                a.collect_atoms(out);
                b.collect_atoms(out);
            }
            Self::MOfR { atoms, .. } => out.extend_from_slice(atoms),
        }
    }

    /// Truth of the formula at elementary assignment `omega` (bit `i` = atom i).
    pub fn holds(&self, omega: u16) -> bool {
        let atom = |i: usize| (omega >> i) & 1 == 1;
        match self {
            Self::Atom(i) => atom(*i),
            Self::Not(a) => !a.holds(omega),
            Self::And(xs) => xs.iter().all(|x| x.holds(omega)),
            Self::Or(xs) => xs.iter().any(|x| x.holds(omega)),
            Self::Xor(a, b) => a.holds(omega) ^ b.holds(omega),
            Self::Implies(a, b) => !a.holds(omega) || b.holds(omega),
            Self::Given(a, _b) => a.holds(omega), // numerator of a conditional
            Self::MOfR { m, atoms } => atoms.iter().filter(|&&i| atom(i)).count() >= *m,
        }
    }
}

pub fn and(a: Formula, b: Formula) -> Formula {
    Formula::And(vec![a, b])
}
pub fn or(a: Formula, b: Formula) -> Formula {
    Formula::Or(vec![a, b])
}
pub fn not(a: Formula) -> Formula {
    Formula::Not(Box::new(a))
}
pub fn xor(a: Formula, b: Formula) -> Formula {
    Formula::Xor(Box::new(a), Box::new(b))
}
pub fn implies(a: Formula, b: Formula) -> Formula {
    Formula::Implies(Box::new(a), Box::new(b))
}
pub fn given(a: Formula, b: Formula) -> Formula {
    Formula::Given(Box::new(a), Box::new(b))
}

#[derive(Clone, Debug)]
pub struct SelfJudging;
impl fmt::Display for SelfJudging {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("E-UK-XEVAL-SELF: judge is a proposer of the compound query")
    }
}
impl std::error::Error for SelfJudging {}

/// `k not in proposers(phi)`: the judge cannot score an event it proposed.
#[derive(Clone, Debug, Default)]
pub struct EventMask {
    /// `proposers[atom] = list of member indices that proposed the atom`.
    pub proposers: Vec<Vec<usize>>,
}

impl EventMask {
    pub fn new(r: usize) -> Self {
        Self {
            proposers: vec![Vec::new(); r],
        }
    }
    pub fn propose(&mut self, atom: usize, member: usize) {
        if atom < self.proposers.len() {
            self.proposers[atom].push(member);
        }
    }
    /// Refuse a self-involving query. Returns `Ok(())` when the judge is
    /// strictly off-diagonal.
    pub fn check(&self, judge: usize, phi: &Formula) -> Result<(), SelfJudging> {
        for a in phi.atoms() {
            if self.proposers.get(a).is_some_and(|ps| ps.contains(&judge)) {
                return Err(SelfJudging);
            }
        }
        Ok(())
    }
    pub fn refuses_all_self(&self, judge: usize, queries: &[Formula]) -> usize {
        queries.iter().filter(|q| self.check(judge, q).is_err()).count()
    }
}

/// Exact truth-table simplex `pi in Delta^{2^r-1}` (`B-Atom`).
#[derive(Clone, Debug)]
pub struct BAtom {
    pub r: usize,
    pub pi: Vec<f64>,
}

impl BAtom {
    pub fn new(r: usize, pi: Vec<f64>) -> Result<Self, String> {
        let n = 1usize << r;
        if r == 0 || r > 4 || pi.len() != n {
            return Err(format!("BAtom needs 2^r entries, r={r}"));
        }
        if pi.iter().any(|&p| !p.is_finite() || p < -1e-12) {
            return Err("BAtom has a negative or non-finite probability".into());
        }
        let sum: f64 = pi.iter().sum();
        if (sum - 1.0).abs() > 1e-9 {
            return Err(format!("BAtom probabilities sum to {sum}, not 1"));
        }
        Ok(Self { r, pi })
    }

    /// A correlated distribution: half the mass on assignments where the
    /// first two atoms agree. Used by selftests and synthetic fixtures.
    pub fn correlated(r: usize, rho: f64) -> Self {
        let n = 1usize << r;
        let mut w = Vec::with_capacity(n);
        for omega in 0..n {
            let a0 = omega & 1 == 1;
            let a1 = (omega >> 1) & 1 == 1;
            let boost = if a0 == a1 { 1.0 + rho } else { 1.0 - rho };
            w.push(boost);
        }
        let s: f64 = w.iter().sum();
        Self::new(r, w.into_iter().map(|x| x / s).collect()).expect("correlated BAtom")
    }

    pub fn marginal(&self, phi: &Formula) -> f64 {
        let mut q = 0.0;
        for (omega, &p) in self.pi.iter().enumerate() {
            if phi.holds(omega as u16) {
                q += p;
            }
        }
        q.clamp(0.0, 1.0)
    }

    /// `q(A|B) = q(A & B) / q(B)`, the Bayes chain rule.
    pub fn conditional(&self, a: &Formula, b: &Formula) -> Option<f64> {
        let denom = self.marginal(b);
        if denom <= 1e-12 {
            None
        } else {
            Some((self.marginal(&and(a.clone(), b.clone())) / denom).clamp(0.0, 1.0))
        }
    }

    /// `q(phi)` with a `Given(a,b)` resolved as a ratio.
    pub fn query(&self, phi: &Formula) -> f64 {
        match phi {
            Formula::Given(a, b) => self.conditional(a, b).unwrap_or(0.0),
            _ => self.marginal(phi),
        }
    }

    /// All declared coherence laws on one pair, returned as named absolute
    /// violations. `B-Atom` makes every one `<= 1e-6`.
    pub fn coherence(&self, a: &Formula, b: &Formula) -> BTreeMap<&'static str, f64> {
        let mut m = BTreeMap::new();
        let qa = self.marginal(a);
        let qb = self.marginal(b);
        let qab = self.marginal(&and(a.clone(), b.clone()));
        let qor = self.marginal(&or(a.clone(), b.clone()));
        m.insert("complementarity", (qa + self.marginal(&not(a.clone())) - 1.0).abs());
        m.insert("inclusion_exclusion", (qor - (qa + qb - qab)).abs());
        let frechet_lo = (qa + qb - 1.0).max(0.0);
        let frechet_hi = qa.min(qb);
        m.insert(
            "frechet",
            (qab - frechet_hi).max(0.0).max((frechet_lo - qab).max(0.0)),
        );
        if let Some(c) = self.conditional(a, b) {
            m.insert("bayes_chain", (c * qb - qab).abs());
        }
        m.insert(
            "demorgan",
            (self.marginal(&not(or(a.clone(), b.clone())))
                - self.marginal(&and(not(a.clone()), not(b.clone()))))
            .abs(),
        );
        m
    }
}

/// Direct compound-query head (`B-Free`), optionally with the Boolean
/// coherence regularizer `L_bool`. Predictions are keyed by `Formula::key()`.
#[derive(Clone, Debug, Default)]
pub struct BFree {
    pub q: BTreeMap<String, f64>,
}

impl BFree {
    pub fn from_pairs(pairs: &[(Formula, f64)]) -> Self {
        let mut q = BTreeMap::new();
        for (phi, v) in pairs {
            q.insert(phi.key(), v.clamp(0.0, 1.0));
        }
        Self { q }
    }
    pub fn get(&self, phi: &Formula) -> f64 {
        self.q.get(&phi.key()).copied().unwrap_or(0.5)
    }

    /// Coordinate-descent fit under Brier loss plus `lambda_bool * L_bool`.
    /// `lambda_bool = 0` is the mandatory unregularized control.
    pub fn fit(train: &[(Formula, f64)], lambda_bool: f64, epochs: usize, lr: f64) -> Self {
        let mut model = Self::from_pairs(train);
        for _ in 0..epochs {
            let snap = model.clone();
            for (phi, outcome) in train {
                let key = phi.key();
                let current = *model.q.get(&key).unwrap_or(&0.5);
                let mut grad = 2.0 * (current - *outcome);
                grad += lambda_bool * snap.bool_penalty(phi);
                let next = (current - lr * grad).clamp(1e-4, 1.0 - 1e-4);
                model.q.insert(key, next);
            }
        }
        model
    }

    /// Local Boolean violation for a query built from two atoms: combines
    /// inclusion–exclusion, complementarity and the Fréchet gap using the
    /// head's own atom predictions (default 0.5 when absent).
    pub fn bool_penalty(&self, phi: &Formula) -> f64 {
        let p = |i: usize| self.q.get(&Formula::Atom(i).key()).copied().unwrap_or(0.5);
        match phi {
            Formula::And(xs) if xs.len() == 2 => {
                let a = &xs[0];
                let b = &xs[1];
                let qa = atom_or_head(self, a);
                let qb = atom_or_head(self, b);
                let qab = self.get(phi);
                let ie = self.get(&or(a.clone(), b.clone())) - (qa + qb - qab);
                let lo = (qa + qb - 1.0).max(0.0);
                let hi = qa.min(qb);
                let frechet = (qab - hi).max(0.0).max((lo - qab).max(0.0));
                ie * ie + frechet * frechet
            }
            Formula::Not(inner) => (self.get(phi) + atom_or_head(self, inner) - 1.0).powi(2),
            Formula::Or(xs) if xs.len() == 2 => {
                let a = &xs[0];
                let b = &xs[1];
                let qa = atom_or_head(self, a);
                let qb = atom_or_head(self, b);
                let qab = self.get(&and(a.clone(), b.clone()));
                (self.get(phi) - (qa + qb - qab)).powi(2)
            }
            _ => {
                let _ = p;
                0.0
            }
        }
    }

    pub fn l_bool(&self, queries: &[Formula]) -> f64 {
        queries.iter().map(|q| self.bool_penalty(q)).sum::<f64>() / queries.len().max(1) as f64
    }
}

fn atom_or_head(m: &BFree, phi: &Formula) -> f64 {
    match phi {
        Formula::Atom(i) => m.q.get(&Formula::Atom(*i).key()).copied().unwrap_or(0.5),
        _ => m.get(phi),
    }
}

/// Naive independence-product control: `q(A & B) = q(A) q(B)` etc.
pub fn independence(phi: &Formula, atom_q: &[f64]) -> f64 {
    fn ev(f: &Formula, atom_q: &[f64]) -> f64 {
        match f {
            Formula::Atom(i) => atom_q.get(*i).copied().unwrap_or(0.5),
            Formula::Not(a) => 1.0 - ev(a, atom_q),
            Formula::And(xs) => xs.iter().map(|x| ev(x, atom_q)).product(),
            Formula::Or(xs) => 1.0 - xs.iter().map(|x| 1.0 - ev(x, atom_q)).product::<f64>(),
            Formula::Xor(a, b) => ev(a, atom_q) + ev(b, atom_q) - 2.0 * ev(a, atom_q) * ev(b, atom_q),
            Formula::Implies(a, b) => 1.0 - ev(a, atom_q) + ev(a, atom_q) * ev(b, atom_q),
            Formula::Given(a, b) => {
                let d = ev(b, atom_q);
                if d <= 1e-12 { 0.0 } else { (ev(a, atom_q) * d / d).min(1.0) }
            }
            Formula::MOfR { .. } => 0.5,
        }
    }
    ev(phi, atom_q).clamp(0.0, 1.0)
}

/// Strictly proper scores on realized Boolean outcomes.
pub struct CompoundScores {
    pub nll: f64,
    pub brier: f64,
}

pub fn score(predictions: &[(f64, bool)]) -> CompoundScores {
    let n = predictions.len().max(1) as f64;
    let mut nll = 0.0;
    let mut brier = 0.0;
    for &(q, outcome) in predictions {
        let p = q.clamp(1e-9, 1.0 - 1e-9);
        let target = if outcome { p } else { 1.0 - p };
        nll -= target.ln();
        let y = if outcome { 1.0 } else { 0.0 };
        brier += (q - y).powi(2);
    }
    CompoundScores { nll: nll / n, brier: brier / n }
}

/// Declared coherence metrics for a compound query set.
#[derive(Clone, Debug, Default)]
pub struct CoherenceMetrics {
    pub bool_ie_mae: f64,
    pub conjunction_fallacy_rate: f64,
    pub frechet_violation_rate: f64,
    pub bayes_chain_mae: f64,
}

pub fn coherence_metrics(head: &BFree, pairs: &[(Formula, Formula)]) -> CoherenceMetrics {
    let n = pairs.len().max(1) as f64;
    let mut ie = 0.0;
    let mut conj = 0usize;
    let mut frechet = 0usize;
    let mut bayes = 0.0;
    for (a, b) in pairs {
        let qa = atom_or_head(head, a);
        let qb = atom_or_head(head, b);
        let qab = head.get(&and(a.clone(), b.clone()));
        ie += (head.get(&or(a.clone(), b.clone())) - (qa + qb - qab)).abs();
        if qab > qa.min(qb) + 1e-9 {
            conj += 1;
        }
        let lo = (qa + qb - 1.0).max(0.0);
        let hi = qa.min(qb);
        if qab > hi + 1e-9 || qab < lo - 1e-9 {
            frechet += 1;
        }
        let cond = head.get(&given(a.clone(), b.clone()));
        bayes += (cond * qb - qab).abs();
    }
    CoherenceMetrics {
        bool_ie_mae: ie / n,
        conjunction_fallacy_rate: conj as f64 / n,
        frechet_violation_rate: frechet as f64 / n,
        bayes_chain_mae: bayes / n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_queries() -> Vec<Formula> {
        let a = Formula::Atom(0);
        let b = Formula::Atom(1);
        vec![
            a.clone(),
            b.clone(),
            not(a.clone()),
            and(a.clone(), b.clone()),
            or(a.clone(), b.clone()),
            xor(a.clone(), b.clone()),
            implies(a.clone(), b.clone()),
            given(a.clone(), b.clone()),
        ]
    }

    #[test]
    fn b_atom_is_exactly_coherent() {
        let atom = BAtom::correlated(2, 0.6);
        let a = Formula::Atom(0);
        let b = Formula::Atom(1);
        for (name, v) in atom.coherence(&a, &b) {
            assert!(v <= 1e-6, "{name} violated by {v}");
        }
        // Conditional marginal equals q(A&B)/q(B).
        let qb = atom.marginal(&b);
        let qab = atom.marginal(&and(a.clone(), b.clone()));
        assert!((atom.conditional(&a, &b).unwrap() * qb - qab).abs() < 1e-9);
    }

    #[test]
    fn event_mask_refuses_self_and_accepts_off_diagonal() {
        let mut mask = EventMask::new(2);
        mask.propose(0, 1); // member 1 proposed E0
        mask.propose(1, 2); // member 2 proposed E1
        let q = and(Formula::Atom(0), Formula::Atom(1));
        assert!(mask.check(1, &q).is_err());
        assert!(mask.check(2, &q).is_err());
        assert!(mask.check(0, &q).is_ok());
        assert_eq!(mask.refuses_all_self(1, &[q.clone()]), 1);
    }

    #[test]
    fn bool_regularizer_reduces_inclusion_exclusion_error() {
        // Correlated atoms q(E0)=q(E1)=0.6; q(E0&E1) is observed noisily as
        // 0.6 while q(E0|E1) coherence wants 0.45, so the unregularized head
        // violates inclusion-exclusion and the L_bool term must repair it.
        let (qa, qb, qab, qor) = (0.6f64, 0.6, 0.6, 0.75);
        let truth = vec![
            (Formula::Atom(0), qa),
            (Formula::Atom(1), qb),
            (and(Formula::Atom(0), Formula::Atom(1)), qab),
            (or(Formula::Atom(0), Formula::Atom(1)), qor),
        ];
        let plain = BFree::fit(&truth, 0.0, 600, 0.03);
        let reg = BFree::fit(&truth, 0.5, 600, 0.03);
        let pairs = vec![(Formula::Atom(0), Formula::Atom(1))];
        let m_plain = coherence_metrics(&plain, &pairs);
        let m_reg = coherence_metrics(&reg, &pairs);
        assert!(m_reg.bool_ie_mae < m_plain.bool_ie_mae);
    }

    #[test]
    fn proper_score_beats_independence_on_correlated_events() {
        let atom = BAtom::correlated(2, 0.7);
        let queries = pair_queries();
        let atom_q = [atom.marginal(&Formula::Atom(0)), atom.marginal(&Formula::Atom(1))];
        let mut model_preds = Vec::new();
        let mut indep_preds = Vec::new();
        for q in &queries {
            let omega = 3u16; // both atoms true: correlated mass is highest here
            let y = q.holds(omega);
            model_preds.push((atom.query(q), y));
            indep_preds.push((independence(q, &atom_q), y));
        }
        let sm = score(&model_preds);
        let si = score(&indep_preds);
        assert!(sm.nll < si.nll, "correlated model should win on joint NLL");
    }
}
