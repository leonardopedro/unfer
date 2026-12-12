pub mod compiler;
pub mod linearity;
pub mod types;

pub use compiler::{BUILTIN_CONSTRUCTORS, compile_to_core_ir, known_constructor};
pub use linearity::{LinearityError, check_linearity, insert_linearity};
pub use types::*;

pub(crate) fn free_variables(term: &CoreIR) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    free_vars(term, &mut Vec::new(), &mut names);
    names
}

fn free_vars(term: &CoreIR, bound: &mut Vec<String>, out: &mut std::collections::HashSet<String>) {
    match term {
        CoreIR::Var(n) => {
            if !bound.iter().any(|b| b == n) {
                out.insert(n.clone());
            }
        }
        CoreIR::Lit(_) => {}
        CoreIR::Con(_, args) | CoreIR::Prim(_, args) => {
            for a in args {
                free_vars(a, bound, out);
            }
        }
        CoreIR::App(f, a) => {
            free_vars(f, bound, out);
            free_vars(a, bound, out);
        }
        CoreIR::Lam(p, body) | CoreIR::Let(p, _, body) => {
            if let CoreIR::Let(_, v, _) = term {
                free_vars(v, bound, out);
            }
            bound.push(p.clone());
            free_vars(body, bound, out);
            bound.pop();
        }
        CoreIR::Match(s, arms) => {
            free_vars(s, bound, out);
            for (Pattern::Tag(_, names), b) in arms {
                let depth = bound.len();
                bound.extend(names.iter().cloned());
                free_vars(b, bound, out);
                bound.truncate(depth);
            }
        }
        CoreIR::Fold(f, i, l) | CoreIR::Ite(f, i, l) => {
            free_vars(f, bound, out);
            free_vars(i, bound, out);
            free_vars(l, bound, out);
        }
        CoreIR::Clone(id, a, b, body) => {
            if !bound.contains(id) {
                out.insert(id.clone());
            }
            let depth = bound.len();
            bound.extend([a.clone(), b.clone()]);
            free_vars(body, bound, out);
            bound.truncate(depth);
        }
        CoreIR::Drop(id, body) => {
            if !bound.contains(id) {
                out.insert(id.clone());
            }
            free_vars(body, bound, out);
        }
    }
}
