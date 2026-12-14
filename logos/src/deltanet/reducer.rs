use super::types::*;
use crate::core_ir::{CONS_TAG, Literal, NIL_TAG, PrimOp};

/// Iteration cap. A hostile corpus must not be able to hang ingest, so the
/// reducer refuses to keep going — see [`reduce`] for why refusing is the only
/// honest answer.
pub const MAX_REDUCE_ITERS: u64 = 1_000_000;

pub fn reduce(net: &mut Net) -> Result<(), String> {
    net.collect_active_pairs();
    let mut iterations = 0;

    loop {
        // Evaluate any Prim whose two auxiliary ports both feed Lits. A
        // top-level Prim (principal wired to the root, not to another node)
        // never forms a principal-to-principal active pair, so we detect it
        // directly. This is the "numerical operations" path of the reducer.
        eval_ready_prims(net);
        // A branch whose condition has collapsed to a `Bool` literal picks its
        // arm and erases the other one. Like the `Prim` pass above this cannot
        // be an `interact` rule: the condition is an *auxiliary* wire of the
        // `Ite` agent, so the pair never forms principal-to-principal.
        eval_ready_ites(net);
        // The same is true of a `match`: its scrutinee sits on aux 1, so
        // `Con >< Match` is never a principal-to-principal pair either.
        eval_ready_matches(net)?;

        // A pass above can *create* a redex rather than find one: the branch's
        // discarded arm is handed to a fresh `Era`, whose partner only becomes
        // a pair once the wiring exists. Collecting here before deciding the
        // net is finished is what keeps that from leaving a live `Era`.
        if net.active_pairs.is_empty() {
            net.collect_active_pairs();
        }

        if let Some((a, b)) = net.active_pairs.pop() {
            if net.is_freed(a) || net.is_freed(b) {
                continue;
            }
            interact(net, a, b)?;
            net.collect_new_active_pairs();
            iterations += 1;
            if iterations >= MAX_REDUCE_ITERS {
                // An error, not a warning followed by `break`.
                //
                // Callers publish the UNF hash as the term's *identity*, and a
                // half-reduced net is not a normal form: it hashes to something
                // unrelated to the term's meaning while every downstream gate
                // (`verified`, `LemmaStore::insert`, the pipeline's exit code)
                // treats it as one. Returning `Ok` here published a wrong
                // identity silently, which is strictly worse than refusing.
                //
                // ENGRAM.md §4 wants a hostile corpus to *skip* rather than fail;
                // that is a decision for the layer above, and it has one —
                // `engram::key_of_coreir` maps this to `KeyError::Reduce` and the
                // L1 path falls back to a tagged key. The reducer's job is to
                // say it did not finish.
                return Err(format!(
                    "reduction exceeded {MAX_REDUCE_ITERS} iterations; \
                     the net has no normal form to identify"
                ));
            }
        } else {
            break;
        }
    }
    Ok(())
}

/// Find unfreed `Prim` nodes whose two auxiliary slots both connect directly
/// to `Lit` nodes and evaluate them in place, rewiring the Prim's principal
/// to the result literal. Mirrors the `Prim >< Lit` interaction rule, but
/// does not require a principal-to-principal active pair.
fn eval_ready_prims(net: &mut Net) {
    loop {
        let mut fired = false;
        let node_count = net.nodes.len();
        for i in 0..node_count {
            if net.is_freed(i as NodeId) {
                continue;
            }
            let is_prim = matches!(
                net.nodes[i].as_ref().map(|n| &n.kind),
                Some(AgentKind::Prim(_))
            );
            if !is_prim {
                continue;
            }
            let op = match &net.nodes[i].as_ref().unwrap().kind {
                AgentKind::Prim(op) => *op,
                _ => unreachable!(),
            };
            let (lit1, lit2) = match (
                net.get_connected_lit(i as NodeId, 1),
                net.get_connected_lit(i as NodeId, 2),
            ) {
                (Some(a), Some(b)) => (a, b),
                _ => continue,
            };
            if let Some(result) = eval_prim(op, &lit1, &lit2) {
                let result_node = net.alloc_node(AgentKind::Lit(result));
                // Rewire whatever the Prim's principal fed to the result.
                if let Some(out) = net.nodes[i].as_ref().and_then(|n| n.ports[0].clone()) {
                    net.wire(out, Port::principal(result_node));
                } else {
                    net.root = Port::principal(result_node);
                }
                net.free_node(i as NodeId);
                fired = true;
            }
        }
        if !fired {
            break;
        }
    }
}

/// Fire every `Ite` whose condition has become a `Bool` literal.
///
/// The agent is `Ite` with the result on its principal port and
/// `(condition, then, else)` on aux 1–3 — the same polarities as `Fold`, whose
/// list is an aux wire too. So, like the `Prim` pass, the redex is found by
/// looking at the aux connections: the taken arm's value is handed to whatever
/// the principal port fed, and the other arm is wired to a fresh `Era` so it is
/// erased rather than left dangling. A condition that is not a literal yet (an
/// open application, say) leaves the node alone.
fn eval_ready_ites(net: &mut Net) {
    loop {
        let mut fired = false;
        for i in 0..net.nodes.len() {
            if net.is_freed(i as NodeId) {
                continue;
            }
            if !matches!(
                net.nodes[i].as_ref().map(|n| &n.kind),
                Some(AgentKind::Ite)
            ) {
                continue;
            }
            let condition = match net.get_connected_lit(i as NodeId, 1) {
                Some(Literal::Bool(value)) => value,
                _ => continue,
            };
            let (taken, dropped) = if condition { (2u8, 3u8) } else { (3u8, 2u8) };
            let (branch, dead) = match (
                net.get_aux(i as NodeId, taken),
                net.get_aux(i as NodeId, dropped),
            ) {
                // Resolve first: the arm on the far side may already have been
                // rewritten by the `Prim` pass, and wiring an `Era` to a stale
                // hole left the era live with no partner.
                (Ok(branch), Ok(dead)) => {
                    (net.resolve_port(&branch), net.resolve_port(&dead))
                }
                _ => continue,
            };
            let era = net.alloc_node(AgentKind::Era);
            net.wire(dead, Port::principal(era));
            if let Some(out) = net.nodes[i].as_ref().and_then(|n| n.ports[0].clone()) {
                net.wire(out, branch);
            } else {
                net.root = branch;
            }
            net.free_node(i as NodeId);
            fired = true;
        }
        if !fired {
            break;
        }
    }
}

/// Fire every `Match` whose scrutinee has become a constructor.
///
/// The agent is `Match[(tag, arity)…]` with the result on its principal port,
/// the scrutinee on aux 1, the arm bodies on aux 2..=m+1 and the binders
/// after them — the same polarity as `Ite` and `Fold`, whose inputs are aux
/// wires too. Firing picks the arm whose tag *and* arity match the
/// constructor the scrutinee reduced to, splices the constructor's fields
/// onto that arm's binder sites (so a field the arm does not use reaches its
/// `Era`), and hands the arm's body to whatever the principal port fed.
///
/// A scrutinee that is not a constructor yet — an open application, an
/// `Entity` — leaves the node alone. A constructor no arm covers is an
/// error: the fronts check exhaustiveness, so reaching it means the two sides
/// of the seam disagreed about the type's tag numbering.
fn eval_ready_matches(net: &mut Net) -> Result<(), String> {
    loop {
        let mut fired = false;
        for i in 0..net.nodes.len() {
            if net.is_freed(i as NodeId) {
                continue;
            }
            let arms = match net.nodes[i].as_ref().map(|n| &n.kind) {
                Some(AgentKind::Match(arms)) => arms.clone(),
                _ => continue,
            };
            let scrutinee = match net.get_aux(i as NodeId, 1) {
                Ok(port) => net.resolve_port(&port),
                Err(_) => continue,
            };
            let Some(other) = net
                .nodes
                .get(scrutinee.node as usize)
                .and_then(|n| n.as_ref())
                .filter(|n| !n.freed)
            else {
                continue;
            };
            let (tag, arity) = match other.kind {
                AgentKind::Con(tag, arity) => (tag, arity),
                _ => continue,
            };
            // The constructor must point back at this node's scrutinee slot.
            // Without the check the pass could steal a constructor that is
            // already committed to another consumer.
            let points_back = other
                .ports
                .first()
                .and_then(|p| p.as_ref())
                .is_some_and(|p| net.resolve_port(p).node == i as NodeId);
            if !points_back {
                continue;
            }
            let Some(arm) = arms
                .iter()
                .position(|(arm_tag, arm_arity)| *arm_tag == tag && *arm_arity == arity)
            else {
                return Err(format!(
                    "the net matches a constructor Tag {tag} of arity {arity}, but its `Match` \
                     agent has no such arm ({} arm(s)) — the two sides of the comparison disagree \
                     about the type's tag numbering",
                    arms.len()
                ));
            };
            let mut base = arms.len() as u8 + 2;
            for (_, binders) in &arms[..arm] {
                base += *binders;
            }
            for j in 0..arity {
                let field = net.get_aux(scrutinee.node, j + 1)?;
                let site = net.get_aux(i as NodeId, base + j)?;
                net.wire(net.resolve_port(&field), net.resolve_port(&site));
            }
            let body = net.resolve_port(&net.get_aux(i as NodeId, (arm + 2) as u8)?);
            match net.nodes[i].as_ref().and_then(|n| n.ports[0].clone()) {
                Some(out) => net.wire(net.resolve_port(&out), body),
                None => net.root = body,
            }
            net.free_node(scrutinee.node);
            net.free_node(i as NodeId);
            fired = true;
        }
        if !fired {
            break;
        }
    }
    Ok(())
}

fn interact(net: &mut Net, a: NodeId, b: NodeId) -> Result<(), String> {
    let kind_a = net.nodes[a as usize].as_ref().map(|n| n.kind.clone());
    let kind_b = net.nodes[b as usize].as_ref().map(|n| n.kind.clone());

    let (kind_a, kind_b) = match (kind_a, kind_b) {
        (Some(a), Some(b)) => (a, b),
        _ => return Ok(()),
    };

    match (&kind_a, &kind_b) {
        // Beta reduction: App >< Abs
        (AgentKind::App, AgentKind::Abs) => {
            let app_arg = net.get_aux(a, 1)?;
            let abs_var = net.get_aux(b, 1)?;
            net.wire(app_arg, abs_var);
            let abs_body = net.get_aux(b, 2)?;
            let app_result = net.nodes[a as usize]
                .as_ref()
                .and_then(|n| n.ports[2].clone());
            if let Some(outer) = app_result {
                net.wire(outer, abs_body);
            } else {
                if let Some(node) = net.nodes[a as usize].as_mut() {
                    node.ports[2] = Some(abs_body.clone());
                }
                if let Some(node) = net.nodes[abs_body.node as usize].as_mut() {
                    node.ports[abs_body.slot as usize] = Some(Port::new(a, 2));
                }
            }
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Abs >< App (commutative)
        (AgentKind::Abs, AgentKind::App) => {
            let abs_var = net.get_aux(a, 1)?;
            let app_arg = net.get_aux(b, 1)?;
            net.wire(abs_var, app_arg);
            let abs_body = net.get_aux(a, 2)?;
            let app_result = net.nodes[b as usize]
                .as_ref()
                .and_then(|n| n.ports[2].clone());
            if let Some(outer) = app_result {
                net.wire(outer, abs_body);
            } else {
                if let Some(node) = net.nodes[b as usize].as_mut() {
                    node.ports[2] = Some(abs_body.clone());
                }
                if let Some(node) = net.nodes[abs_body.node as usize].as_mut() {
                    node.ports[abs_body.slot as usize] = Some(Port::new(b, 2));
                }
            }
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Dup >< Dup (same level): annihilate
        (AgentKind::Dup(l1), AgentKind::Dup(l2)) if l1 == l2 => {
            let a1 = net.get_aux(a, 1)?;
            let a2 = net.get_aux(a, 2)?;
            let b1 = net.get_aux(b, 1)?;
            let b2 = net.get_aux(b, 2)?;
            net.wire(a1, b1);
            net.wire(a2, b2);
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Dup >< Dup (different level): commute
        (AgentKind::Dup(l1), AgentKind::Dup(l2)) if l1 != l2 => {
            let dup_a = net.get_aux(a, 1)?;
            let dup_a2 = net.get_aux(a, 2)?;
            let _dup_b = net.get_aux(b, 1)?;
            let _dup_b2 = net.get_aux(b, 2)?;

            let new_a1 = net.alloc_node(AgentKind::Dup(*l1));
            let new_a2 = net.alloc_node(AgentKind::Dup(*l1));
            let new_b1 = net.alloc_node(AgentKind::Dup(*l2));
            let new_b2 = net.alloc_node(AgentKind::Dup(*l2));

            net.wire(Port::principal(new_a1), dup_a);
            net.wire(Port::new(new_a1, 1), Port::principal(new_b1));
            net.wire(Port::new(new_a1, 2), Port::principal(new_b2));

            net.wire(Port::principal(new_a2), dup_a2);
            net.wire(Port::new(new_a2, 1), Port::principal(new_b1));
            net.wire(Port::new(new_a2, 2), Port::principal(new_b2));

            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Dup >< Con/Abs/App/Fold/Prim: commute
        (AgentKind::Dup(_), _) => {
            let dup_level = match &kind_a {
                AgentKind::Dup(l) => *l,
                _ => unreachable!(),
            };
            commute_dup_through(net, a, b, dup_level)
        }
        (_, AgentKind::Dup(_)) => {
            let dup_level = match &kind_b {
                AgentKind::Dup(l) => *l,
                _ => unreachable!(),
            };
            commute_dup_through(net, b, a, dup_level)
        }

        // Era >< anything: erase
        (AgentKind::Era, _) => {
            erase_agent(net, b)?;
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }
        (_, AgentKind::Era) => {
            erase_agent(net, a)?;
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Fold >< Con(Nil, 0): reduce to init
        (AgentKind::Fold, AgentKind::Con(tag, 0)) if *tag == NIL_TAG => {
            let init_port = net.get_aux(a, 2)?;
            let result_port = Port::principal(a);
            net.wire(result_port, init_port);
            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Fold >< Con(Cons, 2): reduce to f(head, Fold(f, init, tail))
        (AgentKind::Fold, AgentKind::Con(tag, 2)) if *tag == CONS_TAG => {
            let f_port = net.get_aux(a, 1)?;
            let init_port = net.get_aux(a, 2)?;
            let head_port = net.get_aux(b, 1)?;
            let tail_port = net.get_aux(b, 2)?;

            let inner_fold = net.alloc_node(AgentKind::Fold);
            let inner_app = net.alloc_node(AgentKind::App);
            let outer_app = net.alloc_node(AgentKind::App);

            let dup_f = net.alloc_node(AgentKind::Dup(0));
            let dup_init = net.alloc_node(AgentKind::Dup(0));

            net.wire(Port::principal(dup_f), f_port);
            let f1 = Port::new(dup_f, 1);
            let f2 = Port::new(dup_f, 2);

            net.wire(Port::principal(dup_init), init_port);
            let _init1 = Port::new(dup_init, 1);
            let init2 = Port::new(dup_init, 2);

            net.wire(Port::new(inner_fold, 1), f2);
            net.wire(Port::new(inner_fold, 2), init2);
            net.wire(Port::new(inner_fold, 3), tail_port);

            net.wire(Port::principal(inner_app), f1);
            net.wire(Port::new(inner_app, 1), Port::principal(inner_fold));

            net.wire(Port::principal(outer_app), Port::new(inner_app, 2));
            net.wire(Port::new(outer_app, 1), head_port);

            net.wire(Port::principal(a), Port::new(outer_app, 2));

            net.free_node(a);
            net.free_node(b);
            Ok(())
        }

        // Prim >< Lit, Lit: native evaluation
        (AgentKind::Prim(op), AgentKind::Lit(_)) => {
            if let (Some(lit1), Some(lit2)) =
                (net.get_connected_lit(a, 1), net.get_connected_lit(a, 2))
                && let Some(result) = eval_prim(*op, &lit1, &lit2)
            {
                let result_node = net.alloc_node(AgentKind::Lit(result));
                net.wire(Port::principal(a), Port::principal(result_node));
                net.free_node(a);
            }
            Ok(())
        }

        // Con >< Con: STUCK TERM
        (AgentKind::Con(_, _), AgentKind::Con(_, _)) => {
            // Two constructors meeting principal-to-principal indicates a type error
            // For v1, we just leave them stuck
            Ok(())
        }

        // No rule fired. `Ok(())` here is what previously turned a missing
        // rule into a silent spin, so it is worth being explicit that this is a
        // deliberate last resort rather than an oversight.
        //
        // No `debug_assert!`: `Lit >< Lit` genuinely reaches this arm when a
        // beta redex binds a parameter whose slot is already wired, and
        // asserting that never happens would abort debug builds on input that
        // runs fine in release. Closing that wiring properly is a separate
        // change; asserting it away would only hide it.
        _ => Ok(()),
    }
}

fn commute_dup_through(
    net: &mut Net,
    dup_id: NodeId,
    other_id: NodeId,
    level: u16,
) -> Result<(), String> {
    // The Dup's two aux wires are the duplication result: one copy feeds each.
    let dup_out1 = net.get_aux(dup_id, 1)?.clone();
    let dup_out2 = net.get_aux(dup_id, 2)?.clone();

    let other_kind = net.nodes[other_id as usize].as_ref().unwrap().kind.clone();
    let other_aux_count = other_kind.aux_count();

    let new_other1 = net.alloc_node(other_kind.clone());
    let new_other2 = net.alloc_node(other_kind);

    // Each aux wire of the interacting agent is itself read by both copies,
    // so it fans out through a *single* fresh duplicator: one Dup, principal
    // on the original wire, aux 1 feeding copy 1 and aux 2 feeding copy 2.
    // (Creating two Dups per aux here double-wired the original port.)
    for slot in 1..=other_aux_count {
        let orig = net.get_aux(other_id, slot)?;
        let new1_port = Port::new(new_other1, slot);
        let new2_port = Port::new(new_other2, slot);
        let dup = net.alloc_node(AgentKind::Dup(level));

        net.wire(Port::principal(dup), orig);
        net.wire(Port::new(dup, 1), new1_port);
        net.wire(Port::new(dup, 2), new2_port);
    }

    // The interacting agent's principal is what the Dup was feeding. Each
    // copy now takes one of the Dup's two aux wires, so both copies — and no
    // dangling wire — replace the original agent.
    net.wire(dup_out1, Port::principal(new_other1));
    net.wire(dup_out2, Port::principal(new_other2));

    net.free_node(other_id);
    Ok(())
}

fn erase_agent(net: &mut Net, agent_id: NodeId) -> Result<(), String> {
    let kind = net.nodes[agent_id as usize].as_ref().unwrap().kind.clone();
    let aux_count = kind.aux_count();
    for slot in 1..=aux_count {
        let port = net.get_aux(agent_id, slot)?;
        let era = net.alloc_node(AgentKind::Era);
        net.wire(port, Port::principal(era));
    }
    Ok(())
}

fn eval_prim(op: PrimOp, a: &Literal, b: &Literal) -> Option<Literal> {
    match (op, a, b) {
        (PrimOp::Add64, Literal::Int64(x), Literal::Int64(y)) => {
            Some(Literal::Int64(x.wrapping_add(*y)))
        }
        (PrimOp::Sub64, Literal::Int64(x), Literal::Int64(y)) => {
            Some(Literal::Int64(x.wrapping_sub(*y)))
        }
        (PrimOp::Mul64, Literal::Int64(x), Literal::Int64(y)) => {
            Some(Literal::Int64(x.wrapping_mul(*y)))
        }
        (PrimOp::Eq64, Literal::Int64(x), Literal::Int64(y)) => Some(Literal::Bool(x == y)),
        (PrimOp::Gt64, Literal::Int64(x), Literal::Int64(y)) => Some(Literal::Bool(x > y)),
        (PrimOp::Le64, Literal::Int64(x), Literal::Int64(y)) => Some(Literal::Bool(x <= y)),
        (PrimOp::Ge64, Literal::Int64(x), Literal::Int64(y)) => Some(Literal::Bool(x >= y)),
        (PrimOp::Lt64, Literal::Int64(x), Literal::Int64(y)) => Some(Literal::Bool(x < y)),
        (PrimOp::And, Literal::Bool(x), Literal::Bool(y)) => Some(Literal::Bool(*x && *y)),
        (PrimOp::Or, Literal::Bool(x), Literal::Bool(y)) => Some(Literal::Bool(*x || *y)),
        (PrimOp::Not, Literal::Bool(x), _) => Some(Literal::Bool(!x)),
        (PrimOp::AddF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::F64(x + y)),
        (PrimOp::SubF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::F64(x - y)),
        (PrimOp::MulF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::F64(x * y)),
        (PrimOp::DivF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::F64(x / y)),
        (PrimOp::EqF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::Bool(x == y)),
        (PrimOp::GtF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::Bool(x > y)),
        (PrimOp::LeF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::Bool(x <= y)),
        (PrimOp::GeF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::Bool(x >= y)),
        (PrimOp::LtF64, Literal::F64(x), Literal::F64(y)) => Some(Literal::Bool(x < y)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ir::CoreIR;

    /// The `Ite` agent: a literal condition picks an arm and drives the other
    /// one into an `Era`, so nothing is left dangling and the result is the
    /// chosen value — not merely a `(ite …)` readback.
    #[test]
    fn a_literal_condition_collapses_a_branch() {
        for (condition, expected) in [(true, 7i64), (false, 2)] {
            let term = CoreIR::Ite(
                Box::new(CoreIR::Lit(Literal::Bool(condition))),
                Box::new(CoreIR::Lit(Literal::Int64(7))),
                Box::new(CoreIR::Prim(
                    PrimOp::Add64,
                    vec![
                        CoreIR::Lit(Literal::Int64(1)),
                        CoreIR::Lit(Literal::Int64(1)),
                    ],
                )),
            );
            let mut net = crate::deltanet::compiler::compile_to_net(&term).unwrap();
            reduce(&mut net).unwrap();
            let printed = crate::deltanet::readback::readback(&net).unwrap();
            assert_eq!(printed, expected.to_string(), "condition {condition}");
            // The discarded arm is gone, not merely unreachable: the net keeps
            // no live `Ite` and no live `Era` waiting for a partner.
            let live: Vec<String> = net
                .nodes
                .iter()
                .flatten()
                .filter(|n| !n.freed)
                .filter(|n| matches!(n.kind, AgentKind::Ite | AgentKind::Era))
                .map(|n| n.kind.to_string())
                .collect();
            assert!(live.is_empty(), "a discarded arm left {live:?} live");
        }
    }

    /// The `Match` agent: a scrutinee that is already a constructor picks its
    /// arm, splices the payload onto that arm's binders, and hands the body to
    /// whatever the principal port fed.
    #[test]
    fn a_constructor_scrutinee_picks_its_arm() {
        use crate::core_ir::Pattern;
        let term = CoreIR::Match(
            Box::new(CoreIR::Con(1, vec![CoreIR::Lit(Literal::Int64(9))])),
            vec![
                (Pattern::Tag(0, vec![]), CoreIR::Lit(Literal::Int64(1))),
                (Pattern::Tag(1, vec!["n".into()]), CoreIR::Var("n".into())),
            ],
        );
        let mut net = crate::deltanet::compiler::compile_to_net(&term).unwrap();
        reduce(&mut net).unwrap();
        assert_eq!(crate::deltanet::readback::readback(&net).unwrap(), "9");
        let live: Vec<String> = net
            .nodes
            .iter()
            .flatten()
            .filter(|n| !n.freed)
            .filter(|n| matches!(n.kind, AgentKind::Match(_) | AgentKind::Era))
            .map(|n| n.kind.to_string())
            .collect();
        assert!(live.is_empty(), "the fired match left {live:?} live");
    }

    /// A field the chosen arm does not use still has to reach an `Era`: that is
    /// exactly the record-projection shape, where the record is destructured
    /// and one field is kept.
    #[test]
    fn an_unused_binder_is_erased_rather_than_left_dangling() {
        use crate::core_ir::Pattern;
        let term = CoreIR::Match(
            Box::new(CoreIR::Con(
                0,
                vec![
                    CoreIR::Lit(Literal::Int64(1)),
                    CoreIR::Lit(Literal::Int64(2)),
                ],
            )),
            vec![(
                Pattern::Tag(0, vec!["unused".into(), "kept".into()]),
                CoreIR::Var("kept".into()),
            )],
        );
        let mut net = crate::deltanet::compiler::compile_to_net(&term).unwrap();
        reduce(&mut net).unwrap();
        assert_eq!(crate::deltanet::readback::readback(&net).unwrap(), "2");
    }

    #[test]
    fn a_tag_with_no_arm_is_refused() {
        use crate::core_ir::Pattern;
        let term = CoreIR::Match(
            Box::new(CoreIR::Con(2, vec![])),
            vec![(Pattern::Tag(0, vec![]), CoreIR::Lit(Literal::Int64(0)))],
        );
        let mut net = crate::deltanet::compiler::compile_to_net(&term).unwrap();
        let err = reduce(&mut net).unwrap_err();
        assert!(err.contains("no such arm"), "{err}");
    }

    #[test]
    fn test_reduce_identity() {
        // (\x. x) 42 → 42
        let mut net = Net::new();
        let abs = net.alloc_node(AgentKind::Abs);
        let lit = net.alloc_node(AgentKind::Lit(Literal::Int64(42)));
        let app = net.alloc_node(AgentKind::App);

        net.wire(Port::new(abs, 1), Port::new(lit, 0));
        net.wire(Port::new(abs, 2), Port::new(lit, 0));
        net.wire(Port::principal(app), Port::principal(abs));
        net.wire(Port::new(app, 1), Port::principal(lit));

        net.root = Port::new(app, 2);
        net.collect_active_pairs();
        reduce(&mut net).unwrap();
    }

    fn eval_net(op: PrimOp, left: Literal, right: Literal) -> Option<Literal> {
        eval_prim(op, &left, &right)
    }

    #[test]
    fn test_eval_prim_f64_add() {
        assert_eq!(
            eval_net(PrimOp::AddF64, Literal::F64(1.5), Literal::F64(2.25)),
            Some(Literal::F64(3.75))
        );
    }

    #[test]
    fn test_eval_prim_f64_div() {
        assert_eq!(
            eval_net(PrimOp::DivF64, Literal::F64(7.0), Literal::F64(2.0)),
            Some(Literal::F64(3.5))
        );
    }

    #[test]
    fn test_eval_prim_f64_cmp() {
        assert_eq!(
            eval_net(PrimOp::GtF64, Literal::F64(3.5), Literal::F64(2.0)),
            Some(Literal::Bool(true))
        );
        assert_eq!(
            eval_net(PrimOp::LtF64, Literal::F64(3.5), Literal::F64(2.0)),
            Some(Literal::Bool(false))
        );
    }

    #[test]
    fn test_eval_prim_f64_type_mismatch_is_none() {
        // An Int64 folded in against an F64 must not silently coerce.
        assert_eq!(
            eval_net(PrimOp::AddF64, Literal::F64(1.0), Literal::Int64(2)),
            None
        );
    }

    #[test]
    fn test_reduce_f64_prim_chain() {
        // ((3.5 + 1.25) * 2.0) → 9.5 via a small net: Prim >< Lit wires.
        let mut net = Net::new();
        let add = net.alloc_node(AgentKind::Prim(PrimOp::AddF64));
        let l = net.alloc_node(AgentKind::Lit(Literal::F64(3.5)));
        let r = net.alloc_node(AgentKind::Lit(Literal::F64(1.25)));
        net.wire(Port::new(add, 1), Port::principal(l));
        net.wire(Port::new(add, 2), Port::principal(r));
        net.root = Port::principal(add);
        net.collect_active_pairs();
        reduce(&mut net).unwrap();
        // After reduction the add node is freed; the result literal is wired to root.
        let result = crate::deltanet::readback(&net).unwrap();
        assert_eq!(result, "4.75");
    }
    /// An application of an *unbound* name must terminate.
    ///
    /// `App >< Entity` matches no interaction rule — an `Entity` is a name
    /// waiting to be bound, not an agent — but `collect_active_pairs` still
    /// formed the pair, and `interact`'s catch-all returned `Ok(())` without
    /// touching the net. The pair was therefore rediscovered on every pass, and
    /// `add(41)` spun until the iteration cap with the node count unchanged.
    ///
    /// It reported success while doing so, which is how a half-reduced net came
    /// to be published as a unique normal form with `verified: true`.
    #[test]
    fn an_application_of_an_unbound_name_terminates() {
        let t = crate::translate::translate_austral_expr("add(41)").expect("must reduce");
        assert_eq!(t.infix, "(add 41)", "the call stays symbolic");
        assert!(
            t.value.is_none(),
            "an unbound function cannot produce a value, and must not pretend to"
        );
    }

    /// Every open term the emitter dialect can produce has to come back, not
    /// just this one shape.
    #[test]
    fn open_terms_reduce_rather_than_spin() {
        for src in [
            "(x + 1)",
            "add(41)",
            "f(1)",
            "g(2)",
            "(f 1) + (g 2)",
            "probably(x)",
        ] {
            let t = crate::translate::translate_austral_expr(src)
                .unwrap_or_else(|e| panic!("{src} should reduce: {e}"));
            assert!(!t.unf_hash.is_empty(), "{src} produced no identity");
        }
    }

    /// Two different arguments to the same free name are different terms, and
    /// now that `App` is serialized they must have different identities too.
    #[test]
    fn distinct_open_terms_have_distinct_identities() {
        let a = crate::translate::translate_austral_expr("add(41)").expect("a");
        let b = crate::translate::translate_austral_expr("add(1)").expect("b");
        assert_eq!(a.infix, "(add 41)");
        assert_eq!(b.infix, "(add 1)");
        assert_ne!(
            a.unf_hash, b.unf_hash,
            "different arguments, different terms"
        );
    }

    /// The cap is one shared constant, not a private copy in the reducer beside
    /// a documented one in `engram` with no readers.
    #[test]
    fn the_iteration_cap_is_a_single_shared_constant() {
        assert_eq!(
            MAX_REDUCE_ITERS,
            crate::engram::MAX_REDUCE_ITERS,
            "the reducer and the documented ENGRAM.md §4 cap must not drift"
        );
        const { assert!(MAX_REDUCE_ITERS > 0) };
    }
}
