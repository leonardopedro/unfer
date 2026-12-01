//! Extract an executable Austral module from a reduced Logos word function.
//! The primitives in this profile have wraparound Int64 semantics.
use crate::core_ir::{Literal, PrimOp, free_variables};
use crate::deltanet::SymExpr;
use crate::translate::conversion_subject;

/// Return the interface and implementation of `Extracted.evaluate`.
pub fn extract_word(src: &str) -> Result<(String, String), String> {
    let (term, signature) = conversion_subject(src)?;
    let arity = signature
        .as_ref()
        .map(|s| s.word_arity())
        .transpose()?
        .unwrap_or(0);
    if !term.verified || !free_variables(&term.ir).is_empty() {
        return Err("word extraction requires a reduced function with all names resolved".into());
    }
    let mut body = &term.sym_expr;
    let mut binders = Vec::new();
    for _ in 0..arity {
        let SymExpr::Abs(name, inner) = body else {
            return Err("word normal form disagrees with the declared parameter count".into());
        };
        binders.push(name.as_str());
        body = inner;
    }
    let expression = word_expression(body, &binders)?;
    let params = (0..arity)
        .map(|i| format!("arg{i}: Int64"))
        .collect::<Vec<_>>()
        .join(", ");
    let signature = format!("function evaluate({params}): Int64");
    Ok((
        format!("module Extracted is\n    {signature};\nend module.\n"),
        format!(
            "module body Extracted is\n    {signature} is\n        return {expression};\n    end;\nend module body.\n"
        ),
    ))
}

fn word_expression(expr: &SymExpr, binders: &[&str]) -> Result<String, String> {
    match expr {
        SymExpr::Lit(Literal::Int64(n)) => Ok(format!("({n}: Int64)")),
        SymExpr::Var(name) => binders
            .iter()
            .position(|b| *b == name)
            .map(|i| format!("arg{i}"))
            .ok_or_else(|| format!("unbound word variable {name}")),
        SymExpr::Prim(op, a, b) => {
            let name = match op {
                PrimOp::Add64 => "modularAdd",
                PrimOp::Sub64 => "modularSubtract",
                PrimOp::Mul64 => "modularMultiply",
                _ => {
                    return Err(format!(
                        "primitive {op:?} is outside the Int64 word profile"
                    ));
                }
            };
            Ok(format!(
                "{name}({}, {})",
                word_expression(a, binders)?,
                word_expression(b, binders)?
            ))
        }
        _ => Err("expected an Int64 word normal form".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_export_preserves_argument_order_and_wrapping_operations() {
        let source = "module body Probe is
            function step(h: Int64, a: Int64): Int64 is return (h - a); end;
            function main(s: Int64): Int64 is return fold(step, s, Tag101(10, Tag101(4, Tag100))); end;
            end module body.";
        let (interface, body) = extract_word(source).unwrap();
        assert!(interface.contains("evaluate(arg0: Int64): Int64;"));
        assert!(
            body.contains(
                "return modularSubtract((10: Int64), modularSubtract((4: Int64), arg0));"
            )
        );
        assert!(extract_word("function f(x: Float64): Float64 is return x; end;").is_err());
        assert!(extract_word("x + 1").is_err());
        assert!(extract_word("3 <= 4").is_err());
    }
}
