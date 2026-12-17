use super::types::*;
use crate::core_ir::{CONS_TAG, CoreIR, NIL_TAG, Pattern, PrimOp, TagId};

pub fn compile_to_net(term: &CoreIR) -> Result<Net, String> {
    let mut net = Net::new();
    let root_port = emit(term, &mut net)?;
    net.root = root_port;
    Ok(net)
}

/// The port for a variable name: its binder's port when the name is in scope,
/// else a fresh `Entity` node. A parameter stripped off by [`strip_lams`] is a
/// free `Entity` (the same node `CoreIR::Var` gives it), so a duplicator or
/// eraser on a parameter needs that node too, not an "unbound variable" error.
fn free_or_bound_port(id: &str, net: &mut Net) -> Port {
    match net.var_bindings.get(id) {
        Some(port) => port.clone(),
        None => {
            let node = net.alloc_node(AgentKind::Entity(id.to_string()));
            Port::principal(node)
        }
    }
}

fn emit(term: &CoreIR, net: &mut Net) -> Result<Port, String> {
    match term {
        CoreIR::Var(id) => {
            if let Some(port) = net.var_bindings.get(id) {
                Ok(port.clone())
            } else {
                let node = net.alloc_node(AgentKind::Entity(id.clone()));
                Ok(Port::principal(node))
            }
        }
        CoreIR::Lit(lit) => {
            let node = net.alloc_node(AgentKind::Lit(lit.clone()));
            Ok(Port::principal(node))
        }
        CoreIR::Con(tag, args) => {
            let arity = u8::try_from(args.len()).map_err(|_| "constructor arity exceeds 255")?;
            let node = net.alloc_node(AgentKind::Con(*tag, arity));
            for (i, arg) in args.iter().enumerate() {
                let arg_port = emit(arg, net)?;
                net.wire(Port::new(node, (i + 1) as u8), arg_port);
            }
            Ok(Port::principal(node))
        }
        CoreIR::Lam(id, body) => {
            let node = net.alloc_node(AgentKind::Abs);
            let var_port = Port::new(node, 1);
            // Scoped: a nested binder of the same name shadows only inside its
            // own body, so the outer wire is still the one a later `Var` reads.
            let shadowed = net.replace_var(id, var_port.clone());
            let body_port = emit(body, net)?;
            net.restore_var(id, shadowed);
            net.wire(Port::new(node, 2), body_port);
            Ok(Port::principal(node))
        }
        CoreIR::App(f, arg) => {
            let node = net.alloc_node(AgentKind::App);
            let f_port = emit(f, net)?;
            let arg_port = emit(arg, net)?;
            net.wire(Port::principal(node), f_port);
            net.wire(Port::new(node, 1), arg_port);
            Ok(Port::new(node, 2))
        }
        CoreIR::Fold(f, init, list) => {
            if let Some(port) = emit_literal_fold(net, f, init, list)? {
                return Ok(port);
            }
            let node = net.alloc_node(AgentKind::Fold);
            let f_port = emit(f, net)?;
            let init_port = emit(init, net)?;
            let list_port = emit(list, net)?;
            net.wire(Port::new(node, 1), f_port);
            net.wire(Port::new(node, 2), init_port);
            net.wire(Port::new(node, 3), list_port);
            Ok(Port::principal(node))
        }
        CoreIR::Ite(cond, yes, no) => {
            let node = net.alloc_node(AgentKind::Ite);
            let cond_port = emit(cond, net)?;
            let yes_port = emit(yes, net)?;
            let no_port = emit(no, net)?;
            net.wire(Port::new(node, 1), cond_port);
            net.wire(Port::new(node, 2), yes_port);
            net.wire(Port::new(node, 3), no_port);
            Ok(Port::principal(node))
        }
        CoreIR::Prim(op, args) => {
            assert_eq!(args.len(), 2);
            let node = net.alloc_node(AgentKind::Prim(*op));
            let l = emit(&args[0], net)?;
            let r = emit(&args[1], net)?;
            net.wire(Port::new(node, 1), l);
            net.wire(Port::new(node, 2), r);
            Ok(Port::principal(node))
        }
        CoreIR::Clone(id, id1, id2, body) => {
            let node = net.alloc_node(AgentKind::Dup(0));
            let orig_port = free_or_bound_port(id, net);
            net.wire(Port::principal(node), orig_port);
            let p1 = Port::new(node, 1);
            let p2 = Port::new(node, 2);
            let shadowed_1 = net.replace_var(id1, p1);
            let shadowed_2 = net.replace_var(id2, p2);
            let body_port = emit(body, net)?;
            net.restore_var(id2, shadowed_2);
            net.restore_var(id1, shadowed_1);
            Ok(body_port)
        }
        CoreIR::Drop(id, body) => {
            let node = net.alloc_node(AgentKind::Era);
            let orig_port = free_or_bound_port(id, net);
            net.wire(Port::principal(node), orig_port);
            emit(body, net)
        }
        CoreIR::Let(id, value, body) => {
            let val_port = emit(value, net)?;
            let shadowed = net.replace_var(id, val_port);
            let body_port = emit(body, net)?;
            net.restore_var(id, shadowed);
            Ok(body_port)
        }
        CoreIR::Match(scrutinee, arms) => {
            // `Match` agent: aux 1 is the scrutinee, aux 2..=m+1 are the arm
            // bodies, then each arm's binders in order. The payload arity of
            // each pattern is part of the agent's label, so the firing rule
            // can check the scrutinee's constructor against the arm it picks
            // instead of trusting that the fronts agreed.
            let mut structure: Vec<(TagId, u8)> = Vec::with_capacity(arms.len());
            for (pat, _) in arms {
                let Pattern::Tag(tag, binders) = pat;
                let arity = u8::try_from(binders.len())
                    .map_err(|_| "match arm binds more than 255 fields")?;
                structure.push((*tag, arity));
            }
            let body_slots = u8::try_from(arms.len()).map_err(|_| "match has more than 255 arms")?;
            let binder_slots: u8 = structure.iter().map(|(_, n)| *n).sum();
            // Slot indices are `u8`s, so the arithmetic has to be checked
            // before it wraps rather than after.
            let total = body_slots
                .checked_add(binder_slots)
                .and_then(|n| n.checked_add(1))
                .ok_or("match has more than 255 aux slots")?;
            debug_assert_eq!(total, AgentKind::Match(structure.clone()).aux_count());
            let match_node = net.alloc_node(AgentKind::Match(structure));

            let scrutinee_port = emit(scrutinee, net)?;
            net.wire(Port::new(match_node, 1), scrutinee_port);

            let mut first_binder = body_slots + 2;
            for (i, (pat, body)) in arms.iter().enumerate() {
                let Pattern::Tag(_, binders) = pat;
                // `_` is a drop, not a binding: the body cannot name it, and
                // several `_`s in one pattern would otherwise share one var
                // slot. Its slot is wired to an `Era` below like any other
                // field the arm does not use.
                let mut shadowed: Vec<(String, Option<Port>)> = Vec::new();
                for (j, binder) in binders.iter().enumerate() {
                    if binder == "_" {
                        continue;
                    }
                    let previous = net.replace_var(
                        binder,
                        Port::new(match_node, first_binder + j as u8),
                    );
                    shadowed.push((binder.clone(), previous));
                }
                let body_port = emit(body, net)?;
                for (binder, previous) in shadowed {
                    net.restore_var(&binder, previous);
                }
                net.wire(Port::new(match_node, (i + 2) as u8), body_port);
                // A field the arm does not use is still a wire of the agent.
                // Leaving it unconnected would make the firing rule read an
                // absent port (a record projection does exactly this: it
                // destructures the record and keeps one field).
                for j in 0..binders.len() {
                    let slot = first_binder + j as u8;
                    if net.get_aux(match_node, slot).is_err() {
                        let era = net.alloc_node(AgentKind::Era);
                        net.wire(Port::new(match_node, slot), Port::principal(era));
                    }
                }
                first_binder += binders.len() as u8;
            }
            Ok(Port::principal(match_node))
        }
    }
}

/// Specialize a right fold whose length is visible in the constructor spine.
/// Each cell contributes one ordinary primitive to the net. Limiting the
/// nonempty case to a closed binary primitive step avoids duplicating a
/// captured linear value. Other steps and open spines retain the Fold node.
fn emit_literal_fold(
    net: &mut Net,
    step: &CoreIR,
    seed: &CoreIR,
    mut list: &CoreIR,
) -> Result<Option<Port>, String> {
    let mut heads = Vec::new();
    loop {
        match list {
            CoreIR::Con(NIL_TAG, args) if args.is_empty() => break,
            CoreIR::Con(CONS_TAG, args) if args.len() == 2 => {
                heads.push(&args[0]);
                list = &args[1];
            }
            CoreIR::Con(..) => return Err("fold requires Nil or Cons(head, tail)".into()),
            _ => return Ok(None),
        }
    }
    if heads.is_empty() {
        return emit(seed, net).map(Some);
    }
    let Some((op, head_first)) = binary_fold_step(step) else {
        return Ok(None);
    };
    let mut acc = emit(seed, net)?;
    for head in heads.into_iter().rev() {
        let head = emit(head, net)?;
        let (left, right) = if head_first { (head, acc) } else { (acc, head) };
        let node = net.alloc_node(AgentKind::Prim(op));
        net.wire(Port::new(node, 1), left);
        net.wire(Port::new(node, 2), right);
        acc = Port::principal(node);
    }
    Ok(Some(acc))
}

fn binary_fold_step(step: &CoreIR) -> Option<(PrimOp, bool)> {
    let CoreIR::Lam(head, inner) = step else {
        return None;
    };
    let CoreIR::Lam(acc, body) = inner.as_ref() else {
        return None;
    };
    let CoreIR::Prim(op, args) = body.as_ref() else {
        return None;
    };
    let [CoreIR::Var(left), CoreIR::Var(right)] = args.as_slice() else {
        return None;
    };
    if head == acc {
        None
    } else if left == head && right == acc {
        Some((*op, true))
    } else if left == acc && right == head {
        Some((*op, false))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ir::Literal;

    #[test]
    fn test_emit_literal() {
        let ir = CoreIR::Lit(Literal::Int64(42));
        let net = compile_to_net(&ir).unwrap();
        assert_eq!(net.nodes.len(), 1);
        assert!(matches!(
            net.nodes[0].as_ref().unwrap().kind,
            AgentKind::Lit(Literal::Int64(42))
        ));
    }

    #[test]
    fn test_emit_app() {
        let ir = CoreIR::App(
            Box::new(CoreIR::Var("f".to_string())),
            Box::new(CoreIR::Lit(Literal::Int64(1))),
        );
        let mut net = Net::new();
        let f_node = net.alloc_node(AgentKind::Lit(Literal::Int64(99)));
        net.bind_var("f", Port::principal(f_node));
        let root = emit(&ir, &mut net).unwrap();
        assert!(matches!(
            net.nodes[root.node as usize].as_ref().unwrap().kind,
            AgentKind::App
        ));
    }
}
