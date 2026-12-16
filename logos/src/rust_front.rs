//! `rust2coreir` — the Rust front end of §12's M2 milestone.
//!
//! The australVM side reads the Rust reference from its MIR
//! (`scripts/llm-translate mir`, G12.7) and *names* the fragment:
//! `i64` parameters, arithmetic (`add`/`sub`/`mul`), the six comparisons, an
//! `if` with no back edge, and a tuple return (`&mut T` as a returned
//! `(T, R)` pair). This module lowers the same fragment from Rust source to
//! [`CoreIR`], so the two front ends have one shape.
//!
//! The fragment is closed and small, and every construct outside it is
//! refused with its own message rather than dropped:
//!
//!   • `fn NAME(x: i64, ...) -> i64 { ... }`, `-> bool`, or `-> (i64, i64)`,
//!     with an optional leading `pub`. Parameters may be `i64` or `bool`, and
//!     a parameter of any other type is refused, as is a return type other
//!     than `i64`, `bool` or `(i64, i64)` (the type is shown, as the MIR
//!     reader shows it). One parameter may be `&mut i64`:
//!     it is lowered as `i64` and returned as the first half of the pair
//!     `(i64, i64)`, with the Rust return as the second — M2's convention for
//!     `&mut T`. `*x` reads it and `*x = EXPR;` rebinds it at the top level of
//!     the body (not inside an `if` arm, where the write would not thread out);
//!   • statement lists of `let NAME: i64 = EXPR;` (or `bool`, or no
//!     annotation) ending in a tail expression or `return EXPR;`;
//!   • `+ - *` as `Add64`/`Sub64`/`Mul64` and `< <= > >= ==` as the matching
//!     `PrimOp`; `!=` is `Not(Eq64(a, b))` in the encoding the Austral parser
//!     uses for `not` (a second `Bool(false)` operand, which the reducer
//!     ignores); `&&` and `||` are `And`/`Or`, and `!` is `Not(e, false)` as
//!     the Austral parser writes `not e`;
//!   • `if COND { A } else { B }` as `CoreIR::Ite`, where an arm may hold
//!     `let` lines and a tail expression or `return`;
//!   • `(a, b)` as `CoreIR::Con(TUPLE_TAG, [a, b])`.
//!
//! Refused by name: `while`, `for`, `loop`, `match`, a call (`f(...)`), a
//! `mut` binding, a unary operator that is not a negative literal, a
//! non-`i64` annotated `let`, and `else if` (which is an `if` inside the else
//! arm and must be written as one). The lowered term goes through
//! [`crate::core_ir::insert_linearity`], so a parameter read twice gets a
//! duplicator and an unused one an eraser, as on the Austral side.

use crate::core_ir::{insert_linearity, CoreIR, Literal, PrimOp, TUPLE_TAG};
use std::collections::HashMap;

/// A lowered Rust function: its name and its curried `CoreIR` lambda
/// (parameters outermost, first parameter first), as
/// [`crate::austral_codegen::parse_austral_function`] returns them.
/// A lowered Rust function: its name and its curried `CoreIR` lambda
/// (parameters outermost, first parameter first), as
/// [`crate::austral_codegen::parse_austral_function`] returns them.
pub fn lower_rust_function(src: &str) -> Result<(String, CoreIR), String> {
    let (name, term, _) = lower_rust_function_raw(src)?;
    Ok((name, insert_linearity(term)))
}

/// The lowering shared by [`lower_rust_function`] and [`lower_rust_cps_body`]:
/// the term before linearity, plus the statement-`if` shape when the whole
/// body was one (`Some((cond, yes, no))`).
fn lower_rust_function_raw(
    src: &str,
) -> Result<(String, CoreIR, Option<(CoreIR, CoreIR, CoreIR)>), String> {
    let mut p = Parser::new(src);
    p.skip_ws();
    if p.keyword("pub") {
        p.bump_word("pub")?;
        p.skip_ws();
    }
    if !p.keyword("fn") {
        return Err(format!(
            "expected `fn`, got `{}` at byte {}",
            p.rest_preview(),
            p.pos
        ));
    }
    p.bump_word("fn")?;
    p.skip_ws();
    let name = p.parse_ident()?;
    p.skip_ws();
    p.expect_char('(')?;
    p.skip_ws();
    let mut params: Vec<String> = Vec::new();
    let mut mut_param: Option<String> = None;
    if p.peek() != Some(')') {
        loop {
            p.skip_ws();
            if p.keyword("mut") {
                return Err("a `mut` parameter is outside the fragment".to_string());
            }
            let id = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(':')?;
            p.skip_ws();
            let mut is_mut = false;
            if p.peek() == Some('&') {
                p.bump();
                p.skip_ws();
                if !p.keyword("mut") {
                    return Err("a shared reference `&` is outside the fragment; only `&mut i64` is lowered".to_string());
                }
                p.bump_word("mut")?;
                p.skip_ws();
                is_mut = true;
            }
            let ty = p.parse_type_word()?;
            if is_mut {
                if mut_param.is_some() {
                    return Err(
                        "more than one `&mut` parameter is outside the fragment: the returned value is one `(i64, i64)` pair"
                            .to_string(),
                    );
                }
                if ty != "i64" {
                    return Err(format!(
                        "parameter `{}` has type `&mut {}`; the fragment requires `&mut i64`",
                        id, ty
                    ));
                }
                mut_param = Some(id.clone());
            } else if ty != "i64" && ty != "bool" {
                return Err(format!(
                    "parameter `{}` has type `{}`; the fragment requires `i64` or `bool`",
                    id, ty
                ));
            }
            params.push(id);
            p.skip_ws();
            if p.peek() == Some(',') {
                p.bump();
                continue;
            }
            break;
        }
    }
    p.skip_ws();
    p.expect_char(')')?;
    p.skip_ws();
    if !p.starts_with("->") {
        return Err("expected `->` after the parameter list".to_string());
    }
    p.bump();
    p.bump();
    p.skip_ws();
    let result = p.parse_return_type()?;
    if mut_param.is_some() {
        if result != "i64" {
            return Err(format!(
                "returns {}; a `&mut i64` parameter is returned as the `(i64, i64)` pair, so the Rust return must be `i64`",
                result
            ));
        }
    } else if result != "i64" && result != "bool" && result != "(i64, i64)" {
        return Err(format!(
            "returns {}; the fragment is `i64`, `bool` or the returned pair `(i64, i64)`",
            result
        ));
    }
    p.skip_ws();
    if let Some(ref name) = mut_param {
        p.cur_name = name.clone();
    }
    p.mut_param = mut_param.clone();
    let body = p.parse_block(true)?;
    p.skip_ws();
    if !p.at_end() {
        return Err(format!(
            "trailing input after the function at byte {}: `{}`",
            p.pos,
            p.rest_preview()
        ));
    }
    let stmt_if = if matches!(body, CoreIR::Ite(..)) {
        p.stmt_if.take()
    } else {
        None
    };
    let mut term = body;
    for param in params.into_iter().rev() {
        term = CoreIR::Lam(param, Box::new(term));
    }
    Ok((name, term, stmt_if))
}

/// Lower a Rust function of the M2 fragment to the CPS body text the
/// australVM compiler prints for the same function (`CpsGen.string_of_stmt`
/// shape): the Rust→CoreIR lowering is composed with a CoreIR→CPS lowering.
///
/// The conventions are the compiler's, measured on its own CPS output:
///   • a `let` is declared zeroed and then assigned: `let s = 0; s = (x + y);`
///   • an expression `if` is `__if_expr(cond, yes, no)`
///   • the returned pair `Con(TUPLE_TAG, [a, b])` is the union call
///     `__union_new(24, 0, a, b)` (two fields, first case)
///   • linearity's `Clone`/`Drop` nodes are erased: CPS variables are not linear,
///     so both copies read the same variable
/// The returned tuple is `(function name, CPS body text)`.
pub fn lower_rust_cps_body(src: &str) -> Result<(String, String), String> {
    if has_loop_keyword(src) {
        return lower_rust_loop_cps_body(src);
    }
    let (name, term, stmt_if) = lower_rust_function_raw(src)?;
    if let Some((cond, yes, no)) = stmt_if {
        let aliases = HashMap::new();
        let c = cps_expr_text(&cond, &aliases)?;
        let y = cps_expr_text(&yes, &aliases)?;
        let n = cps_expr_text(&no, &aliases)?;
        return Ok((
            name,
            format!("let __if = {c}; skip; if __if {{ return {y} }} else {{ return {n} }}"),
        ));
    }
    let term = insert_linearity(term);
    let mut body = &term;
    while let CoreIR::Lam(_, inner) = body {
        body = inner;
    }
    let text = cps_stmt_text(body, &HashMap::new())?;
    Ok((name, text))
}

/// Whether the source carries a `while` or `for` keyword outside comments and
/// string literals. Those two are the M3 loop fragment; `loop` stays outside
/// the fragment and reaches the refusal in [`lower_rust_function`].
fn has_loop_keyword(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            if word == "while" || word == "for" {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

/// The M3 loop fragment lowered to the compiler's CPS shape. A counted Rust
/// `for i in A..=B { ... }` and a bounded `while` (a mutable counter declared
/// just before it, guard `counter <= B`, body ending `counter = counter + 1;`)
/// both lower to the same finite-range fold the compiler emits for Austral's
/// `for i from A to B`: the two bound temporaries, the loop variable, the
/// `while (i <= end)` with the increment appended, and one temporary per
/// assignment. An `if COND { ... } [else { ... }]` statement inside a loop
/// body lowers to the compiler's `let t = COND; skip; if t { ... } else { ... }`
/// (`else { skip }` when the Rust `if` has no `else`). Only `i64` parameters
/// and an `i64` return are in this path.
fn lower_rust_loop_cps_body(src: &str) -> Result<(String, String), String> {
    let mut p = Parser::new(src);
    p.skip_ws();
    if p.keyword("pub") {
        p.bump_word("pub")?;
        p.skip_ws();
    }
    p.bump_word("fn")?;
    p.skip_ws();
    let name = p.parse_ident()?;
    p.skip_ws();
    p.expect_char('(')?;
    p.skip_ws();
    if p.peek() != Some(')') {
        loop {
            p.skip_ws();
            if p.keyword("mut") {
                return Err("a `mut` parameter is outside the loop fragment".to_string());
            }
            let id = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(':')?;
            p.skip_ws();
            if p.peek() == Some('&') {
                return Err("a `&mut` parameter is outside the loop fragment".to_string());
            }
            let ty = p.parse_type_word()?;
            if ty != "i64" {
                return Err(format!(
                    "parameter `{}` has type `{}`; the loop fragment requires `i64`",
                    id, ty
                ));
            }
            p.skip_ws();
            if p.peek() == Some(',') {
                p.bump();
                continue;
            }
            break;
        }
    }
    p.skip_ws();
    p.expect_char(')')?;
    p.skip_ws();
    if !p.starts_with("->") {
        return Err("expected `->` after the parameter list".to_string());
    }
    p.bump();
    p.bump();
    p.skip_ws();
    let ret = p.parse_return_type()?;
    if ret != "i64" {
        return Err(format!(
            "returns {}; the loop fragment is `i64`",
            ret
        ));
    }
    p.skip_ws();
    let mut env: HashMap<String, bool> = HashMap::new();
    // Re-read the parameters so assignments to them are refused unless declared
    // mutable, which the fragment does not do: mark them immutable.
    for word in header_param_names(src) {
        env.insert(word, false);
    }
    let (stmts, tail) = p.parse_loop_block(&mut env)?;
    p.skip_ws();
    if !p.at_end() {
        return Err(format!(
            "trailing input after the function at byte {}: `{}`",
            p.pos,
            p.rest_preview()
        ));
    }
    let tail = tail.ok_or_else(|| {
        "the function body must end in a tail expression or `return EXPR;`".to_string()
    })?;
    let stmts = rewrite_bounded_whiles(stmts)?;
    let mut tmp = 0usize;
    let prefix = emit_loop_stmts(&stmts, &mut tmp)?;
    let text = if prefix.is_empty() {
        tail
    } else {
        format!("{}; {}", prefix, tail)
    };
    Ok((name, text))
}

/// Parameter names from the header, only used to mark them immutable for the
/// loop body's assignment check.
fn header_param_names(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let Some(open) = src.find('(') else { return out };
    let Some(close) = src[open..].find(')').map(|i| open + i) else {
        return out;
    };
    for part in src[open + 1..close].split(',') {
        let piece = part.trim();
        if piece.is_empty() {
            continue;
        }
        let name = piece
            .split(|c: char| c == ':' || c.is_whitespace())
            .next()
            .unwrap_or("");
        if !name.is_empty() {
            out.push(name.to_string());
        }
    }
    out
}

#[derive(Clone)]
enum LoopStmt {
    Let {
        name: String,
        value: String,
        mutable: bool,
    },
    Assign {
        name: String,
        value: String,
    },
    For {
        var: String,
        start: String,
        end: String,
        body: Vec<LoopStmt>,
    },
    WhileBounded {
        var: String,
        end: String,
        body: Vec<LoopStmt>,
    },
    If {
        cond: String,
        then_body: Vec<LoopStmt>,
        else_body: Option<Vec<LoopStmt>>,
    },
}

fn assigns_var(stmts: &[LoopStmt], var: &str) -> bool {
    stmts.iter().any(|s| match s {
        LoopStmt::Assign { name, .. } => name == var,
        LoopStmt::For { body, .. } | LoopStmt::WhileBounded { body, .. } => {
            assigns_var(body, var)
        }
        LoopStmt::If {
            then_body,
            else_body,
            ..
        } => {
            assigns_var(then_body, var)
                || else_body.as_deref().is_some_and(|b| assigns_var(b, var))
        }
        LoopStmt::Let { .. } => false,
    })
}

fn rewrite_bounded_whiles(stmts: Vec<LoopStmt>) -> Result<Vec<LoopStmt>, String> {
    let mut out: Vec<LoopStmt> = Vec::new();
    for st in stmts {
        match st {
            LoopStmt::For { var, start, end, body } => {
                out.push(LoopStmt::For {
                    var,
                    start,
                    end,
                    body: rewrite_bounded_whiles(body)?,
                });
            }
            LoopStmt::WhileBounded { var, end, body } => {
                let body = rewrite_bounded_whiles(body)?;
                let Some(LoopStmt::Let {
                    name,
                    value,
                    mutable: true,
                }) = out.last().cloned()
                else {
                    return Err(format!(
                        "a bounded `while` on `{}` must follow its `let mut {} = START;` declaration",
                        var, var
                    ));
                };
                if name != var {
                    return Err(format!(
                        "a bounded `while` on `{}` must follow its `let mut {} = START;` declaration (the previous binding is `{}`)",
                        var, var, name
                    ));
                }
                out.pop();
                out.push(LoopStmt::For { var, start: value, end, body });
            }
            LoopStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(LoopStmt::If {
                    cond,
                    then_body: rewrite_bounded_whiles(then_body)?,
                    else_body: match else_body {
                        Some(b) => Some(rewrite_bounded_whiles(b)?),
                        None => None,
                    },
                });
            }
            LoopStmt::Let { .. } | LoopStmt::Assign { .. } => out.push(st),
        }
    }
    Ok(out)
}

fn emit_loop_stmts(stmts: &[LoopStmt], tmp: &mut usize) -> Result<String, String> {
    let mut parts = Vec::new();
    for st in stmts {
        parts.push(emit_loop_stmt(st, tmp)?);
    }
    Ok(parts.join("; "))
}

fn emit_loop_stmt(stmt: &LoopStmt, tmp: &mut usize) -> Result<String, String> {
    match stmt {
        LoopStmt::Let { name, value, .. } => {
            Ok(format!("let {name} = 0; {name} = {value}"))
        }
        LoopStmt::Assign { name, value } => {
            *tmp += 1;
            let t = format!("__cps_tmp_{tmp}");
            Ok(format!("let {t} = {value}; skip; {name} = {t}"))
        }
        LoopStmt::For { var, start, end, body } => {
            *tmp += 1;
            let s = format!("__cps_start_{tmp}");
            *tmp += 1;
            let e = format!("__cps_end_{tmp}");
            let inner = emit_loop_stmts(body, tmp)?;
            let body_text = if inner.is_empty() {
                format!("{var} = ({var} + 1)")
            } else {
                format!("{inner}; {var} = ({var} + 1)")
            };
            Ok(format!(
                "let {s} = {start}; skip; let {e} = {end}; skip; let {var} = {s}; skip; while ({var} <= {e}) {{ {body_text} }}"
            ))
        }
        LoopStmt::WhileBounded { var, .. } => Err(format!(
            "internal: bounded while on `{}` was not folded",
            var
        )),
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            *tmp += 1;
            let t = format!("__cps_tmp_{tmp}");
            let then_text = emit_loop_stmts(then_body, tmp)?;
            let then_text = if then_text.is_empty() {
                "skip".to_string()
            } else {
                then_text
            };
            let else_text = match else_body {
                Some(b) => {
                    let e = emit_loop_stmts(b, tmp)?;
                    if e.is_empty() {
                        "skip".to_string()
                    } else {
                        e
                    }
                }
                None => "skip".to_string(),
            };
            Ok(format!(
                "let {t} = {cond}; skip; if {t} {{ {then_text} }} else {{ {else_text} }}"
            ))
        }
    }
}

impl<'a> Parser<'a> {
    /// Parse a braced block of the loop fragment: `let`/`let mut`, assignments
    /// to mutable locals, `for` over an inclusive range, bounded `while`, and
    /// an optional tail expression or `return`. The body's tail is `None` for
    /// a loop body that closes after its statements.
    fn parse_loop_block(
        &mut self,
        env: &mut HashMap<String, bool>,
    ) -> Result<(Vec<LoopStmt>, Option<String>), String> {
        self.expect_char('{')?;
        let mut stmts: Vec<LoopStmt> = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                self.bump();
                return Ok((stmts, None));
            }
            if self.at_end() {
                return Err("unclosed block: expected `}`".to_string());
            }
            if self.keyword("let") {
                self.bump_word("let")?;
                self.skip_ws();
                let mut mutable = false;
                if self.keyword("mut") {
                    self.bump_word("mut")?;
                    self.skip_ws();
                    mutable = true;
                }
                let id = self.parse_ident()?;
                self.skip_ws();
                if self.peek() == Some(':') {
                    self.bump();
                    self.skip_ws();
                    let ty = self.parse_type_word()?;
                    if ty != "i64" {
                        return Err(format!(
                            "binding `{}` has type `{}`; the loop fragment binds `i64`",
                            id, ty
                        ));
                    }
                    self.skip_ws();
                }
                self.expect_char('=')?;
                self.skip_ws();
                let value_expr = self.parse_expr()?;
                self.skip_ws();
                self.expect_char(';')?;
                let value = cps_expr_text(&value_expr, &HashMap::new())?;
                env.insert(id.clone(), mutable);
                stmts.push(LoopStmt::Let {
                    name: id,
                    value,
                    mutable,
                });
                continue;
            }
            if self.keyword("for") {
                self.bump_word("for")?;
                self.skip_ws();
                let var = self.parse_ident()?;
                self.skip_ws();
                self.bump_word("in")?;
                self.skip_ws();
                let start_expr = self.parse_expr()?;
                self.skip_ws();
                let inclusive;
                if self.starts_with("..=") {
                    inclusive = true;
                    self.pos += 3;
                } else if self.starts_with("..") {
                    inclusive = false;
                    self.pos += 2;
                } else {
                    return Err(format!(
                        "`for {}` is admitted only over a counted range `A..=B` (`A..B` with a positive integer literal end) at byte {}",
                        var, self.pos
                    ));
                }
                self.skip_ws();
                let end_expr = self.parse_expr()?;
                self.skip_ws();
                let start = cps_expr_text(&start_expr, &HashMap::new())?;
                let end_raw = cps_expr_text(&end_expr, &HashMap::new())?;
                let end = if inclusive {
                    end_raw
                } else {
                    match end_raw.parse::<i64>() {
                        Ok(n) if n >= 1 => (n - 1).to_string(),
                        _ => {
                            return Err(format!(
                                "`for {}` over the exclusive range `A..B` is admitted only with a positive integer literal end (use `..=` for a variable bound) at byte {}",
                                var, self.pos
                            ))
                        }
                    }
                };
                let mut inner = env.clone();
                inner.insert(var.clone(), false);
                let (mut body, tail) = self.parse_loop_block(&mut inner)?;
                if tail.is_some() {
                    return Err(format!(
                        "the `for {}` body must end after its statements (no tail value)",
                        var
                    ));
                }
                // Rewrite an immediately preceding `let mut var = START;` here
                // would be wrong for `for` (the loop variable is new); leave it.
                stmts.push(LoopStmt::For {
                    var,
                    start,
                    end,
                    body: std::mem::take(&mut body),
                });
                continue;
            }
            if self.keyword("while") {
                self.bump_word("while")?;
                self.skip_ws();
                let var = self.parse_ident()?;
                self.skip_ws();
                if !self.starts_with("<=") {
                    return Err(format!(
                        "a `while` is admitted only as the bounded counter `{} <= END` (and the body ending `{} = {} + 1;`) at byte {}",
                        var, var, var, self.pos
                    ));
                }
                self.pos += 2;
                self.skip_ws();
                let end_expr = self.parse_expr()?;
                self.skip_ws();
                let end = cps_expr_text(&end_expr, &HashMap::new())?;
                if !env.get(&var).copied().unwrap_or(false) {
                    return Err(format!(
                        "bounded `while` counter `{}` must be a `let mut {}` local",
                        var, var
                    ));
                }
                let mut inner = env.clone();
                // Keep the counter assignable while parsing the body; the
                // final-increment check below is what admits the assignment.
                inner.insert(var.clone(), true);
                let (body, tail) = self.parse_loop_block(&mut inner)?;
                if tail.is_some() {
                    return Err(format!(
                        "the `while {}` body must end after its statements (no tail value)",
                        var
                    ));
                }
                let expected = format!("({var} + 1)");
                let valid_last = matches!(
                    body.last(),
                    Some(LoopStmt::Assign { name, value }) if name == &var && value == &expected
                );
                if !valid_last {
                    return Err(format!(
                        "bounded `while` on `{}` must end with `{} = {} + 1;`",
                        var, var, var
                    ));
                }
                let mut body = body;
                body.pop();
                if assigns_var(&body, &var) {
                    return Err(format!(
                        "bounded `while` on `{}` must not assign `{}` except in its final increment",
                        var, var
                    ));
                }
                stmts.push(LoopStmt::WhileBounded {
                    var,
                    end,
                    body,
                });
                continue;
            }
            if self.keyword("if") {
                self.bump_word("if")?;
                self.skip_ws();
                let cond_expr = self.parse_expr()?;
                let cond = cps_expr_text(&cond_expr, &HashMap::new())?;
                self.skip_ws();
                let mut then_env = env.clone();
                let (then_body, then_tail) = self.parse_loop_block(&mut then_env)?;
                if then_tail.is_some() {
                    return Err("the `if` in a loop body must not end with a tail value or `return`; assign inside the branch".to_string());
                }
                self.skip_ws();
                let else_body = if self.keyword("else") {
                    self.bump_word("else")?;
                    self.skip_ws();
                    if self.keyword("if") {
                        return Err(
                            "`else if` inside a loop body must be written as a nested `if`".to_string()
                        );
                    }
                    let mut else_env = env.clone();
                    let (eb, else_tail) = self.parse_loop_block(&mut else_env)?;
                    if else_tail.is_some() {
                        return Err("the `else` of an `if` in a loop body must not end with a tail value or `return`; assign inside the branch".to_string());
                    }
                    Some(eb)
                } else {
                    None
                };
                stmts.push(LoopStmt::If {
                    cond,
                    then_body,
                    else_body,
                });
                continue;
            }
            if self.keyword("return") {
                self.bump_word("return")?;
                self.skip_ws();
                let e = self.parse_expr()?;
                self.skip_ws();
                self.expect_char(';')?;
                let text = cps_expr_text(&e, &HashMap::new())?;
                self.skip_ws();
                self.expect_char('}')?;
                return Ok((stmts, Some(format!("return {text}"))));
            }
            // Either an assignment `NAME = EXPR;` or the block's tail expression.
            let save = self.pos;
            if self.peek() == Some('*') {
                return Err(
                    "a write through `*` is outside the loop fragment".to_string(),
                );
            }
            if matches!(self.peek(), Some(c) if c.is_ascii_alphabetic() || c == '_') {
                let id = self.parse_ident()?;
                self.skip_ws();
                if self.peek() == Some('=') && !self.starts_with("==") {
                    if !env.get(&id).copied().unwrap_or(false) {
                        return Err(format!(
                            "assignment to `{}` at byte {}: only a `let mut` local can be assigned in the loop fragment",
                            id, save
                        ));
                    }
                    self.bump();
                    self.skip_ws();
                    let value_expr = self.parse_expr()?;
                    self.skip_ws();
                    self.expect_char(';')?;
                    let value = cps_expr_text(&value_expr, &HashMap::new())?;
                    stmts.push(LoopStmt::Assign { name: id, value });
                    continue;
                }
            }
            self.pos = save;
            let e = self.parse_expr()?;
            let text = cps_expr_text(&e, &HashMap::new())?;
            self.skip_ws();
            if self.peek() != Some('}') {
                return Err(format!(
                    "expected `}}` after the tail expression at byte {}, got `{}`",
                    self.pos,
                    self.rest_preview()
                ));
            }
            self.bump();
            return Ok((stmts, Some(format!("return {text}"))));
        }
    }
}

fn resolve_cps_name(aliases: &HashMap<String, String>, id: &str) -> String {
    let mut cur = id.to_string();
    while let Some(next) = aliases.get(&cur) {
        if next == &cur {
            break;
        }
        cur = next.clone();
    }
    cur
}

fn cps_stmt_text(term: &CoreIR, aliases: &HashMap<String, String>) -> Result<String, String> {
    match term {
        CoreIR::Let(id, value, body) => {
            let v = cps_expr_text(value, aliases)?;
            let rest = cps_stmt_text(body, aliases)?;
            Ok(format!("let {id} = 0; {id} = {v}; {rest}"))
        }
        CoreIR::Clone(id, a, b, body) => {
            let source = resolve_cps_name(aliases, id);
            let mut next = aliases.clone();
            next.insert(a.clone(), source.clone());
            next.insert(b.clone(), source);
            cps_stmt_text(body, &next)
        }
        CoreIR::Drop(_, body) => cps_stmt_text(body, aliases),
        other => {
            let e = cps_expr_text(other, aliases)?;
            Ok(format!("return {e}"))
        }
    }
}

fn cps_expr_text(term: &CoreIR, aliases: &HashMap<String, String>) -> Result<String, String> {
    match term {
        CoreIR::Var(id) => Ok(resolve_cps_name(aliases, id)),
        CoreIR::Lit(Literal::Int64(n)) => Ok(n.to_string()),
        CoreIR::Lit(Literal::Bool(b)) => Ok(b.to_string()),
        CoreIR::Lit(Literal::F64(_)) => {
            Err("a float literal is outside the CPS fragment".to_string())
        }
        CoreIR::Prim(op, args) => {
            let text = |i: usize| -> Result<String, String> {
                args.get(i)
                    .ok_or_else(|| format!("operator {:?} has too few arguments", op))
                    .and_then(|a| cps_expr_text(a, aliases))
            };
            match op {
                PrimOp::Add64 => Ok(format!("({} + {})", text(0)?, text(1)?)),
                PrimOp::Sub64 => Ok(format!("({} - {})", text(0)?, text(1)?)),
                PrimOp::Mul64 => Ok(format!("({} * {})", text(0)?, text(1)?)),
                PrimOp::Lt64 => Ok(format!("({} < {})", text(0)?, text(1)?)),
                PrimOp::Gt64 => Ok(format!("({} > {})", text(0)?, text(1)?)),
                PrimOp::Le64 => Ok(format!("({} <= {})", text(0)?, text(1)?)),
                PrimOp::Ge64 => Ok(format!("({} >= {})", text(0)?, text(1)?)),
                PrimOp::Eq64 => Ok(format!("({} == {})", text(0)?, text(1)?)),
                PrimOp::And => Ok(format!("({} && {})", text(0)?, text(1)?)),
                PrimOp::Or => Ok(format!("({} || {})", text(0)?, text(1)?)),
                PrimOp::Not => Ok(format!("!{}", text(0)?)),
                other => Err(format!(
                    "operator {:?} is outside the CPS fragment",
                    other
                )),
            }
        }
        CoreIR::Ite(cond, yes, no) => Ok(format!(
            "__if_expr({}, {}, {})",
            cps_expr_text(cond, aliases)?,
            cps_expr_text(yes, aliases)?,
            cps_expr_text(no, aliases)?
        )),
        CoreIR::Con(TUPLE_TAG, args) if args.len() == 2 => Ok(format!(
            "__union_new(24, 0, {}, {})",
            cps_expr_text(&args[0], aliases)?,
            cps_expr_text(&args[1], aliases)?
        )),
        CoreIR::Con(tag, _) => Err(format!(
            "constructor Tag{tag} is outside the CPS fragment"
        )),
        CoreIR::Let(..) | CoreIR::Clone(..) | CoreIR::Drop(..) => {
            Err("a binding or linearity node inside an expression is outside the CPS fragment"
                .to_string())
        }
        CoreIR::Lam(..) => {
            Err("a lambda inside the body is outside the CPS fragment".to_string())
        }
        CoreIR::App(..) | CoreIR::Match(..) | CoreIR::Fold(..) => {
            Err("a call, match or fold is outside the CPS fragment".to_string())
        }
    }
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    /// The one `&mut i64` parameter, when present, and the current name its
    /// value is bound to (the parameter itself until an assignment rebinds it).
    mut_param: Option<String>,
    cur_name: String,
    next_id: usize,
    /// The statement `if` shape: set when an `if`'s two arms are each one
    /// explicit `return EXPR;` with no bindings, so the compiler's CPS prints
    /// it as `if` statement rather than `__if_expr`.
    stmt_if: Option<(CoreIR, CoreIR, CoreIR)>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Parser {
            src,
            pos: 0,
            mut_param: None,
            cur_name: String::new(),
            next_id: 0,
            stmt_if: None,
        }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn rest_preview(&self) -> String {
        self.rest().chars().take(24).collect()
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) {
        if let Some(c) = self.peek() {
            self.pos += c.len_utf8();
        }
    }

    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }

    fn skip_ws(&mut self) {
        loop {
            while matches!(self.peek(), Some(c) if c.is_whitespace()) {
                self.bump();
            }
            if self.starts_with("//") {
                while let Some(c) = self.peek() {
                    self.bump();
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    /// Whether the next token is the given keyword (whole word, not a prefix
    /// of a longer identifier).
    fn keyword(&self, kw: &str) -> bool {
        if !self.starts_with(kw) {
            return false;
        }
        let next = self.rest()[kw.len()..].chars().next();
        !matches!(next, Some(c) if c.is_ascii_alphanumeric() || c == '_')
    }

    fn bump_word(&mut self, kw: &str) -> Result<(), String> {
        if self.keyword(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(format!(
                "expected `{}` at byte {}, got `{}`",
                kw,
                self.pos,
                self.rest_preview()
            ))
        }
    }

    fn expect_char(&mut self, c: char) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.bump();
            Ok(())
        } else {
            Err(format!(
                "expected `{}` at byte {}, got `{}`",
                c,
                self.pos,
                self.rest_preview()
            ))
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let mut out = String::new();
        match self.peek() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                out.push(c);
                self.bump();
            }
            _ => {
                return Err(format!(
                    "expected an identifier at byte {}, got `{}`",
                    self.pos,
                    self.rest_preview()
                ));
            }
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' {
                out.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if is_reserved(&out) {
            return Err(format!(
                "`{}` is a keyword the fragment does not lower at byte {}",
                out, self.pos
            ));
        }
        Ok(out)
    }

    fn parse_type_word(&mut self) -> Result<String, String> {
        let mut out = String::new();
        match self.peek() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                out.push(c);
                self.bump();
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        out.push(c);
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            _ => {
                return Err(format!(
                    "expected a type at byte {}, got `{}`",
                    self.pos,
                    self.rest_preview()
                ));
            }
        }
        if out == "mut" {
            return Err("a `mut` type is outside the fragment".to_string());
        }
        Ok(out)
    }

    /// `i64`, `(i64, i64)` or any other type name, rendered back so the
    /// message can show what was declared.
    fn parse_return_type(&mut self) -> Result<String, String> {
        if self.peek() == Some('(') {
            self.bump();
            self.skip_ws();
            let a = self.parse_type_word()?;
            self.skip_ws();
            self.expect_char(',')?;
            self.skip_ws();
            let b = self.parse_type_word()?;
            self.skip_ws();
            self.expect_char(')')?;
            Ok(format!("({}, {})", a, b))
        } else {
            self.parse_type_word()
        }
    }

    /// A braced block: `let` lines, then a tail expression or `return EXPR;`.
    /// `wrap_mut` is true only for the function's own body: an assignment
    /// `*x = EXPR;` threads the new value forward there and adds it as the
    /// first half of the returned pair, and it is refused inside an `if` arm.
    fn parse_block(&mut self, wrap_mut: bool) -> Result<CoreIR, String> {
        Ok(self.parse_block_form(wrap_mut)?.0)
    }

    /// The block and whether it was a single explicit `return EXPR;` with no
    /// bindings (a statement-`if` arm).
    fn parse_block_form(&mut self, wrap_mut: bool) -> Result<(CoreIR, bool), String> {
        self.expect_char('{')?;
        let mut bindings: Vec<(String, CoreIR)> = Vec::new();
        let mut explicit_return = false;
        let tail;
        loop {
            self.skip_ws();
            if self.peek() == Some('*') {
                let start = self.pos;
                self.bump();
                self.skip_ws();
                let id = self.parse_ident()?;
                self.skip_ws();
                // `*x` alone is a deref expression; only `*x = ...` is a
                // statement. Look ahead for `=` and parse the rest as an
                // expression when it is not there.
                if self.starts_with("=") && !self.starts_with("==") {
                    if self.mut_param.as_deref() != Some(id.as_str()) {
                        return Err(format!(
                            "`*{} =` at byte {}: only the `&mut i64` parameter can be written through",
                            id, start
                        ));
                    }
                    if !wrap_mut {
                        return Err(
                            "an assignment inside an `if` arm is outside the fragment".to_string(),
                        );
                    }
                    self.bump();
                    self.skip_ws();
                    let value = self.parse_expr()?;
                    self.skip_ws();
                    self.expect_char(';')?;
                    self.next_id += 1;
                    let fresh = format!("__{}__{}", id, self.next_id);
                    self.cur_name = fresh.clone();
                    bindings.push((fresh, value));
                    continue;
                }
                self.pos = start;
            }
            if self.keyword("let") {
                self.bump_word("let")?;
                self.skip_ws();
                if self.keyword("mut") {
                    return Err("a `mut` binding is outside the fragment".to_string());
                }
                let id = self.parse_ident()?;
                self.skip_ws();
                if self.peek() == Some(':') {
                    self.bump();
                    self.skip_ws();
                    let ty = self.parse_type_word()?;
                    if ty != "i64" && ty != "bool" {
                        return Err(format!(
                            "binding `{}` has type `{}`; the fragment binds `i64` or `bool`",
                            id, ty
                        ));
                    }
                    self.skip_ws();
                }
                self.expect_char('=')?;
                self.skip_ws();
                let value = self.parse_expr()?;
                self.skip_ws();
                self.expect_char(';')?;
                bindings.push((id, value));
                continue;
            }
            if self.keyword("return") {
                self.bump_word("return")?;
                self.skip_ws();
                // A `return` whose expression is itself an `if` is an
                // expression, not a statement `if`.
                let saved = self.stmt_if.take();
                tail = self.parse_expr()?;
                self.stmt_if = saved;
                self.skip_ws();
                self.expect_char(';')?;
                explicit_return = true;
                break;
            }
            tail = self.parse_expr()?;
            break;
        }
        self.skip_ws();
        self.expect_char('}')?;
        let mut term = tail;
        if wrap_mut && self.mut_param.is_some() {
            term = CoreIR::Con(
                TUPLE_TAG,
                vec![CoreIR::Var(self.cur_name.clone()), term],
            );
        }
        let returned = explicit_return && bindings.is_empty();
        for (id, value) in bindings.into_iter().rev() {
            term = CoreIR::Let(id, Box::new(value), Box::new(term));
        }
        Ok((term, returned))
    }

    fn parse_expr(&mut self) -> Result<CoreIR, String> {
        self.skip_ws();
        if self.keyword("if") {
            return self.parse_if();
        }
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<CoreIR, String> {
        let mut left = self.parse_and()?;
        loop {
            self.skip_ws();
            if self.starts_with("||") {
                self.pos += 2;
                self.skip_ws();
                let right = self.parse_and()?;
                left = CoreIR::Prim(PrimOp::Or, vec![left, right]);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<CoreIR, String> {
        let mut left = self.parse_comparison()?;
        loop {
            self.skip_ws();
            if self.starts_with("&&") {
                self.pos += 2;
                self.skip_ws();
                let right = self.parse_comparison()?;
                left = CoreIR::Prim(PrimOp::And, vec![left, right]);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_if(&mut self) -> Result<CoreIR, String> {
        self.bump_word("if")?;
        self.skip_ws();
        let saved = self.stmt_if.take();
        let cond = self.parse_expr()?;
        self.skip_ws();
        let (yes, yes_return) = self.parse_block_form(false)?;
        self.skip_ws();
        if !self.keyword("else") {
            return Err(format!(
                "expected `else` after the `if` arm at byte {}, got `{}`",
                self.pos,
                self.rest_preview()
            ));
        }
        self.bump_word("else")?;
        self.skip_ws();
        if self.keyword("if") {
            return Err(
                "`else if` is outside the fragment: write the second `if` as the else arm"
                    .to_string(),
            );
        }
        let (no, no_return) = self.parse_block_form(false)?;
        if yes_return && no_return {
            self.stmt_if = Some((cond.clone(), yes.clone(), no.clone()));
        } else {
            self.stmt_if = saved;
        }
        Ok(CoreIR::Ite(Box::new(cond), Box::new(yes), Box::new(no)))
    }

    fn parse_comparison(&mut self) -> Result<CoreIR, String> {
        let left = self.parse_additive()?;
        self.skip_ws();
        let (op, len) = if self.starts_with("<=") {
            (PrimOp::Le64, 2)
        } else if self.starts_with(">=") {
            (PrimOp::Ge64, 2)
        } else if self.starts_with("==") {
            (PrimOp::Eq64, 2)
        } else if self.starts_with("!=") {
            // `Not(Eq64(a, b))` — the reducer's `Not` takes a second operand it
            // ignores, and the Austral parser uses the same shape for `not`.
            (PrimOp::Eq64, 2)
        } else if self.starts_with("<") {
            (PrimOp::Lt64, 1)
        } else if self.starts_with(">") {
            (PrimOp::Gt64, 1)
        } else {
            return Ok(left);
        };
        let negate = self.starts_with("!=");
        self.pos += len;
        self.skip_ws();
        let right = self.parse_additive()?;
        let cmp = CoreIR::Prim(op, vec![left, right]);
        if negate {
            Ok(CoreIR::Prim(
                PrimOp::Not,
                vec![cmp, CoreIR::Lit(Literal::Bool(false))],
            ))
        } else {
            Ok(cmp)
        }
    }

    fn parse_additive(&mut self) -> Result<CoreIR, String> {
        let mut left = self.parse_multiplicative()?;
        loop {
            self.skip_ws();
            let op = if self.starts_with("+") {
                Some(PrimOp::Add64)
            } else if self.starts_with("-") && !self.starts_with("->") {
                Some(PrimOp::Sub64)
            } else {
                None
            };
            let Some(op) = op else { break };
            self.bump();
            self.skip_ws();
            let right = self.parse_multiplicative()?;
            left = CoreIR::Prim(op, vec![left, right]);
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<CoreIR, String> {
        let mut left = self.parse_atom()?;
        loop {
            self.skip_ws();
            if self.starts_with("*") {
                self.bump();
                self.skip_ws();
                let right = self.parse_atom()?;
                left = CoreIR::Prim(PrimOp::Mul64, vec![left, right]);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_atom(&mut self) -> Result<CoreIR, String> {
        self.skip_ws();
        if self.starts_with("!") && !self.starts_with("!=") {
            self.bump();
            self.skip_ws();
            let operand = self.parse_atom()?;
            return Ok(CoreIR::Prim(
                PrimOp::Not,
                vec![operand, CoreIR::Lit(Literal::Bool(false))],
            ));
        }
        if self.peek() == Some('*') {
            let start = self.pos;
            self.bump();
            self.skip_ws();
            let id = self.parse_ident()?;
            if self.mut_param.as_deref() != Some(id.as_str()) {
                return Err(format!(
                    "`*{}` at byte {}: only the `&mut i64` parameter can be read through",
                    id, start
                ));
            }
            return Ok(CoreIR::Var(self.cur_name.clone()));
        }
        if self.starts_with("(") {
            self.bump();
            self.skip_ws();
            let first = self.parse_expr()?;
            self.skip_ws();
            if self.peek() == Some(',') {
                self.bump();
                self.skip_ws();
                let second = self.parse_expr()?;
                self.skip_ws();
                self.expect_char(')')?;
                return Ok(CoreIR::Con(TUPLE_TAG, vec![first, second]));
            }
            self.expect_char(')')?;
            return Ok(first);
        }
        if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            let start = self.pos;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.bump();
            }
            let text = &self.src[start..self.pos];
            let n: i64 = text
                .parse()
                .map_err(|_| format!("integer literal `{}` does not fit i64", text))?;
            return Ok(CoreIR::Lit(Literal::Int64(n)));
        }
        if self.starts_with("-") {
            let save = self.pos;
            self.bump();
            if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                let start = self.pos;
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.bump();
                }
                let text = &self.src[start..self.pos];
                let n: i64 = text
                    .parse()
                    .map_err(|_| format!("integer literal `-{}` does not fit i64", text))?;
                return Ok(CoreIR::Lit(Literal::Int64(-n)));
            }
            let _ = save;
            return Err("unary `-` on a non-literal is outside the fragment".to_string());
        }
        if self.keyword("true") {
            self.bump_word("true")?;
            return Ok(CoreIR::Lit(Literal::Bool(true)));
        }
        if self.keyword("false") {
            self.bump_word("false")?;
            return Ok(CoreIR::Lit(Literal::Bool(false)));
        }
        let start = self.pos;
        let id = self.parse_ident()?;
        self.skip_ws();
        if self.peek() == Some('(') {
            return Err(format!(
                "call `{}(...)` at byte {} is outside the fragment",
                id, start
            ));
        }
        Ok(CoreIR::Var(id))
    }
}

fn is_reserved(word: &str) -> bool {
    matches!(
        word,
        "while"
            | "for"
            | "loop"
            | "match"
            | "fn"
            | "let"
            | "return"
            | "if"
            | "else"
            | "mod"
            | "use"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "const"
            | "static"
            | "unsafe"
            | "async"
            | "await"
            | "move"
            | "dyn"
            | "ref"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::austral_codegen::parse_austral_function;
    use crate::translate::translate_coreir;

    fn lower(src: &str) -> (String, CoreIR) {
        lower_rust_function(src).unwrap_or_else(|e| panic!("lowering refused: {}", e))
    }

    fn refused(src: &str) -> String {
        match lower_rust_function(src) {
            Ok(_) => panic!("expected a refusal for: {}", src),
            Err(e) => e,
        }
    }

    #[test]
    fn add_pair_matches_the_austral_term() {
        let (name, term) = lower("pub fn add_pair(x: i64, y: i64) -> i64 { x + y }");
        assert_eq!(name, "add_pair");
        let (_, austral) = parse_austral_function(
            "function add_pair(x: Int64, y: Int64): Int64 is return (x + y); end;",
        )
        .expect("Austral reference parses");
        assert_eq!(term, austral);
    }

    #[test]
    fn arithmetic_and_comparisons_use_the_same_primops() {
        let (_, term) = lower("fn f(a: i64, b: i64, c: i64, d: i64) -> i64 { (a + b) * (c - d) }");
        let (_, austral) = parse_austral_function(
            "function f(a: Int64, b: Int64, c: Int64, d: Int64): Int64 is return ((a + b) * (c - d)); end;",
        )
        .expect("Austral reference parses");
        assert_eq!(term, austral);

        for (rust_op, expected) in [
            ("<", PrimOp::Lt64),
            (">", PrimOp::Gt64),
            ("<=", PrimOp::Le64),
            (">=", PrimOp::Ge64),
            ("==", PrimOp::Eq64),
        ] {
            let (_, term) = lower(&format!(
                "fn cmp(x: i64, y: i64) -> i64 {{ if x {} y {{ 1 }} else {{ 0 }} }}",
                rust_op
            ));
            let CoreIR::Lam(_, body) = term else {
                panic!("expected a Lam");
            };
            let CoreIR::Lam(_, body) = *body else {
                panic!("expected a second Lam");
            };
            let CoreIR::Ite(cond, _, _) = *body else {
                panic!("expected an Ite");
            };
            let CoreIR::Prim(op, _) = *cond else {
                panic!("expected a Prim condition");
            };
            assert_eq!(op, expected, "operator {}", rust_op);
        }
    }

    #[test]
    fn if_lowers_to_ite_and_matches_the_austral_term() {
        let (_, term) = lower("pub fn choose(n: i64) -> i64 { if n < 2 { 1 } else { 2 } }");
        let (_, austral) = parse_austral_function(
            "function choose(n: Int64): Int64 is return (if n < 2 then 1 else 2); end;",
        )
        .expect("Austral reference parses");
        assert_eq!(term, austral);
    }

    #[test]
    fn bool_parameters_and_a_bool_return_match_the_austral_term() {
        let (_, term) = lower(
            "pub fn pick(flag: bool, x: i64, y: i64) -> bool { if flag { x > 0 } else { y < 0 } }",
        );
        let (_, austral) = parse_austral_function(
            "function pick(flag: Bool, x: Int64, y: Int64): Bool is return (if flag then x > 0 else y < 0); end;",
        )
        .expect("Austral reference parses");
        assert_eq!(term, austral);
    }

    #[test]
    fn if_arms_may_return_and_a_let_is_a_binding() {
        let (_, term) = lower(
            "fn choose(n: i64) -> i64 { let k: i64 = 2; if n < k { return 1; } else { return 2; } }",
        );
        let CoreIR::Lam(_, body) = term else {
            panic!("expected a Lam");
        };
        let CoreIR::Let(k, _, body) = *body else {
            panic!("expected a Let");
        };
        assert_eq!(k, "k");
        let CoreIR::Ite(cond, yes, no) = *body else {
            panic!("expected an Ite");
        };
        assert!(matches!(*cond, CoreIR::Prim(PrimOp::Lt64, _)));
        assert_eq!(*yes, CoreIR::Lit(Literal::Int64(1)));
        assert_eq!(*no, CoreIR::Lit(Literal::Int64(2)));
    }

    #[test]
    fn tuple_return_lowers_to_a_tagged_pair() {
        let (_, term) = lower("pub fn swap_pair(x: i64, y: i64) -> (i64, i64) { (y, x) }");
        let CoreIR::Lam(_, body) = term else {
            panic!("expected a Lam");
        };
        let CoreIR::Lam(_, body) = *body else {
            panic!("expected a second Lam");
        };
        assert_eq!(
            *body,
            CoreIR::Con(
                TUPLE_TAG,
                vec![CoreIR::Var("y".into()), CoreIR::Var("x".into())]
            )
        );
    }

    #[test]
    fn mut_param_lowers_to_the_returned_pair() {
        let (_, term) = lower(
            "pub fn bump(x: &mut i64, y: i64) -> i64 { *x = *x + y; *x }",
        );
        let expected = insert_linearity(CoreIR::Lam(
            "x".into(),
            Box::new(CoreIR::Lam(
                "y".into(),
                Box::new(CoreIR::Let(
                    "__x__1".into(),
                    Box::new(CoreIR::Prim(
                        PrimOp::Add64,
                        vec![CoreIR::Var("x".into()), CoreIR::Var("y".into())],
                    )),
                    Box::new(CoreIR::Con(
                        TUPLE_TAG,
                        vec![
                            CoreIR::Var("__x__1".into()),
                            CoreIR::Var("__x__1".into()),
                        ],
                    )),
                )),
            )),
        ));
        assert_eq!(term, expected);
        // The lowered term translates, so the tuple convention is accepted by
        // the same reducer the Austral side goes through.
        let translated = translate_coreir(&term).expect("the &mut term reduces");
        assert!(translated.verified);
    }

    #[test]
    fn mut_param_refusals_name_the_construct() {
        assert!(refused("fn f(a: &mut i64, b: &mut i64) -> i64 { *a = *b; *a }")
            .contains("more than one `&mut`"));
        assert!(refused("fn f(a: &i64) -> i64 { *a }")
            .contains("shared reference"));
        assert!(refused("fn f(a: &mut bool) -> bool { *a }")
            .contains("&mut bool"));
        assert!(refused("fn f(a: &mut i64) -> (i64, i64) { (*a, *a) }")
            .contains("(i64, i64)"));
        assert!(refused("fn f(x: i64) -> i64 { *x = 1; x }")
            .contains("only the `&mut i64` parameter"));
        assert!(refused("fn f(x: i64) -> i64 { *x }")
            .contains("only the `&mut i64` parameter"));
        assert!(refused("fn f(x: &mut i64) -> i64 { if x < 2 { *x = 1; } else { *x = 2; } *x }")
            .contains("`if` arm"));
    }

    #[test]
    fn a_wrong_tuple_element_type_is_refused_with_the_type() {
        let e = lower_rust_function(
            "pub fn pair_bad(x: i64, y: i64) -> (i64, bool) { (x + y, x < y) }",
        )
        .expect_err("a (i64, bool) return must be refused");
        assert!(
            e.contains("(i64, bool)"),
            "message did not show the type: {}",
            e
        );
        assert!(
            e.contains("(i64, i64)"),
            "message did not name the pair: {}",
            e
        );
    }

    #[test]
    fn out_of_fragment_constructs_are_refused_by_name() {
        assert!(refused("fn f(x: i64) -> i64 { while x < 2 { x = x + 1; } x }").contains("while"));
        assert!(refused("fn f(x: i64) -> i64 { match x { _ => 1 } }").contains("match"));
        assert!(refused("fn f(x: i64) -> i64 { g(x) }").contains("call"));
        assert!(refused("fn f(x: i64, y: u8) -> i64 { x }").contains("u8"));
        assert!(refused("fn f(x: i64) -> i64 { let mut y: i64 = 1; y }").contains("mut"));
        assert!(
            refused("fn f(x: i64) -> i64 { if x < 2 { 1 } else if x < 3 { 2 } else { 3 } }")
                .contains("else if")
        );
    }

    #[test]
    fn a_lowered_term_reduces_to_the_same_unf_as_the_austral_one() {
        let (_, open) = lower("fn choose(n: i64) -> i64 { if n < 2 { 1 } else { 2 } }");
        let a = translate_coreir(&open).expect("Rust term translates");
        let (_, austral) = parse_austral_function(
            "function choose(n: Int64): Int64 is return (if n < 2 then 1 else 2); end;",
        )
        .expect("Austral reference parses");
        let b = translate_coreir(&austral).expect("Austral term translates");
        assert_eq!(a.unf_hash, b.unf_hash);
        assert_eq!(a.ted_hash, b.ted_hash);
        assert!(a.verified && b.verified);

        // A closed term evaluates to the same value on both sides.
        let (_, closed) = lower("fn answer() -> i64 { if 1 < 2 { 1 } else { 2 } }");
        let a = translate_coreir(&closed).expect("closed Rust term translates");
        assert_eq!(a.value, Some(Literal::Int64(1)));
    }

    #[test]
    fn linearity_inserts_a_drop_for_an_unused_parameter_and_a_clone_for_a_repeated_one() {
        let (_, term) = lower("fn keep_first(x: i64, y: i64) -> i64 { x }");
        let CoreIR::Lam(_, body) = term else {
            panic!("expected a Lam");
        };
        let CoreIR::Lam(y, body) = *body else {
            panic!("expected a second Lam");
        };
        assert_eq!(y, "y");
        assert!(matches!(*body, CoreIR::Drop(_, _)));

        let (_, term) = lower("fn twice(x: i64) -> i64 { x + x }");
        let CoreIR::Lam(_, body) = term else {
            panic!("expected a Lam");
        };
        assert!(matches!(*body, CoreIR::Clone(_, _, _, _)));
    }

    #[test]
    fn compare_rust_austral_agrees_and_catches_a_changed_body() {
        let rust = "pub fn add_pair(x: i64, y: i64) -> i64 { x + y }";
        let same = "module body AddPair is\n\
                    function add_pair(x: Int64, y: Int64): Int64 is\n\
                        return (x + y);\n\
                    end;\n\
                    function main(): Int64 is\n\
                        return add_pair(3, 4);\n\
                    end;\n\
                    end module body.\n";
        let ok = crate::translate::compare_rust_austral(rust, same, Some("add_pair"))
            .expect("the pair compares");
        assert!(ok.witness.is_some(), "add_pair must read equivalent");
        assert!(ok.verified());

        let changed = same.replace("x + y", "x - y");
        let diff = crate::translate::compare_rust_austral(rust, &changed, Some("add_pair"))
            .expect("the changed pair still compares");
        assert!(diff.witness.is_none(), "a changed body must read different");
        assert_ne!(diff.rust.unf_hash, diff.austral.unf_hash);

        let wrong_name = crate::translate::compare_rust_austral(rust, same, Some("other"));
        assert!(wrong_name.is_err());
    }

    #[test]
    fn cps_body_matches_the_compilers_shapes() {
        let body = |src: &str| lower_rust_cps_body(src).expect("lowers to CPS").1;
        assert_eq!(
            body("pub fn add_pair(x: i64, y: i64) -> i64 { x + y }"),
            "return (x + y)"
        );
        assert_eq!(
            body("pub fn choose(n: i64) -> i64 { if n < 2 { 1 } else { 2 } }"),
            "return __if_expr((n < 2), 1, 2)"
        );
        assert_eq!(
            body("pub fn double(x: i64, y: i64) -> i64 { let s = x + y; s * 2 }"),
            "let s = 0; s = (x + y); return (s * 2)"
        );
        assert_eq!(
            body("pub fn swap_pair(x: i64, y: i64) -> (i64, i64) { (y, x) }"),
            "return __union_new(24, 0, y, x)"
        );
        assert_eq!(
            body("pub fn bump(x: &mut i64, y: i64) -> i64 { *x = *x + y; *x }"),
            "let __x__1 = 0; __x__1 = (x + y); return __union_new(24, 0, __x__1, __x__1)"
        );
        // A statement `if` whose arms return is the compiler's `if` statement;
        // a `return (if ...)` stays an expression `__if_expr`.
        assert_eq!(
            body("pub fn pick(flag: bool, x: i64, y: i64) -> bool { if flag { return x > 0; } else { return y < 0; } }"),
            "let __if = flag; skip; if __if { return (x > 0) } else { return (y < 0) }"
        );
        assert_eq!(
            body("pub fn pick2(flag: bool, x: i64, y: i64) -> bool { return if flag { x > 0 } else { y < 0 }; }"),
            "return __if_expr(flag, (x > 0), (y < 0))"
        );
    }

    #[test]
    fn bool_operators_match_the_austral_terms() {
        let (_, term) = lower("pub fn both(a: bool, b: bool) -> bool { a && b }");
        let (_, austral) = parse_austral_function(
            "function both(a: Bool, b: Bool): Bool is return (a and b); end;",
        )
        .expect("Austral `and` parses");
        assert_eq!(term, austral);
        let (_, term) = lower("pub fn either(a: bool, b: bool) -> bool { a || b }");
        let (_, austral) = parse_austral_function(
            "function either(a: Bool, b: Bool): Bool is return (a or b); end;",
        )
        .expect("Austral `or` parses");
        assert_eq!(term, austral);
        let (_, term) = lower("pub fn flip(a: bool) -> bool { !a }");
        let (_, austral) = parse_austral_function(
            "function flip(a: Bool): Bool is return not a; end;",
        )
        .expect("Austral `not` parses");
        assert_eq!(term, austral);
        let body = |src: &str| lower_rust_cps_body(src).expect("lowers to CPS").1;
        assert_eq!(
            body("pub fn both(a: bool, b: bool) -> bool { a && b }"),
            "return (a && b)"
        );
        assert_eq!(
            body("pub fn either(a: bool, b: bool) -> bool { a || b }"),
            "return (a || b)"
        );
        assert_eq!(
            body("pub fn flip(a: bool) -> bool { !a }"),
            "return !a"
        );
        assert_eq!(
            body("pub fn mixed(a: bool, b: bool, c: bool) -> bool { (!a || b) && !c }"),
            "return ((!a || b) && !c)"
        );
    }

    #[test]
    fn cps_body_refusals_name_the_construct() {
        let err = lower_rust_cps_body("pub fn two(x: i64, y: i64) -> i64 { x + y }")
            .expect("add lowers");
        assert_eq!(err.0, "two");
        let e = lower_rust_cps_body("pub fn twice(x: i64) -> i64 { x * x }")
            .expect("twice lowers through the clone");
        assert_eq!(e.1, "return (x * x)");
        assert!(lower_rust_cps_body("pub fn looped(x: i64) -> i64 { loop { } }")
            .expect_err("a loop is refused")
            .contains("loop"));
    }

    #[test]
    fn loop_body_if_matches_the_compilers_shape() {
        let body = |src: &str| lower_rust_cps_body(src).expect("lowers to CPS").1;
        assert_eq!(
            body("pub fn sum_to(n: i64) -> i64 { let mut total: i64 = 0; for i in 0..=9 { if i > 5 { total = total + n; } } total }"),
            "let total = 0; total = 0; let __cps_start_1 = 0; skip; let __cps_end_2 = 9; skip; let i = __cps_start_1; skip; while (i <= __cps_end_2) { let __cps_tmp_3 = (i > 5); skip; if __cps_tmp_3 { let __cps_tmp_4 = (total + n); skip; total = __cps_tmp_4 } else { skip }; i = (i + 1) }; return total"
        );
        assert_eq!(
            body("pub fn sum_to(n: i64) -> i64 { let mut total: i64 = 0; for i in 0..=9 { if i > 5 { total = total + n; } else { total = total + 1; } } total }"),
            "let total = 0; total = 0; let __cps_start_1 = 0; skip; let __cps_end_2 = 9; skip; let i = __cps_start_1; skip; while (i <= __cps_end_2) { let __cps_tmp_3 = (i > 5); skip; if __cps_tmp_3 { let __cps_tmp_4 = (total + n); skip; total = __cps_tmp_4 } else { let __cps_tmp_5 = (total + 1); skip; total = __cps_tmp_5 }; i = (i + 1) }; return total"
        );
        let err = lower_rust_cps_body("pub fn f(n: i64) -> i64 { let mut t: i64 = 0; for i in 0..=9 { if i > 5 { t = t + n; } else if i < 2 { t = t + 1; } } t }")
            .expect_err("`else if` in a loop body is refused");
        assert!(err.contains("else if"), "{err}");
        let err = lower_rust_cps_body("pub fn f(n: i64) -> i64 { let mut t: i64 = 0; let mut i: i64 = 0; while i <= 9 { if i > 5 { i = i + 1; } t = t + n; i = i + 1; } t }")
            .expect_err("assigning the bounded-while counter inside an `if` is refused");
        assert!(err.contains("must not assign"), "{err}");
    }
}
