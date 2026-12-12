use super::types::*;
use crate::core_ir::{CONS_TAG, CoreIR, NIL_TAG, Pattern, PrimOp};

pub fn compile_to_net(term: &CoreIR) -> Result<Net, String> {
    let mut net = Net::new();
    let root_port = emit(term, &mut net)?;
    net.root = root_port;
    Ok(net)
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
            let orig_port = net.lookup_var_port(id)?;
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
            let orig_port = net.lookup_var_port(id)?;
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
            let scrutinee_port = emit(scrutinee, net)?;
            let match_node = net.alloc_node(AgentKind::Con(0, arms.len() as u8));
            net.wire(Port::principal(match_node), scrutinee_port);
            for (i, (pat, body)) in arms.iter().enumerate() {
                match pat {
                    Pattern::Tag(tag, binders) => {
                        let con_node = net.alloc_node(AgentKind::Con(*tag, binders.len() as u8));
                        net.wire(
                            Port::new(match_node, (i + 1) as u8),
                            Port::principal(con_node),
                        );
                        let mut shadowed = Vec::with_capacity(binders.len());
                        for (j, binder) in binders.iter().enumerate() {
                            shadowed.push(net.replace_var(binder, Port::new(con_node, (j + 1) as u8)));
                        }
                        let body_port = emit(body, net)?;
                        for (binder, previous) in binders.iter().zip(shadowed) {
                            net.restore_var(binder, previous);
                        }
                        net.wire(Port::new(con_node, 0), body_port);
                    }
                }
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
