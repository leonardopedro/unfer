//! Austral → CoreIR lowering: the reverse direction of [`super::emit_austral`].
//!
//! The emitter turns a CoreIR term into Austral source; this parser turns the
//! emitted (or hand-written) Austral subset back into CoreIR, closing the
//! round trip `CoreIR → Austral → CoreIR → deltanet UNF`. The subset covers
//! exactly what the emitter produces for the L0 fragment — parenthesized
//! arithmetic (`(2 + 3) * 4`), boolean connectives (`and`, `or`, `not`),
//! comparisons (`=`, `>`, `<`), constructor terms (`TagN(...)`), single-
//! argument calls, `let`-bound locals and `function NAME(P: T): T is ... end`
//! bodies — so the translation between the austral/australVM language and the
//! unique normal form can be driven from Austral source alone.
//!
//! Unknown identifiers lower to [`CoreIR::Var`], which the deltanet compiler
//! renders as `Entity` agents: they survive reduction as symbolic unknowns
//! (see `deltanet::symbolic`).

use crate::core_ir::{CoreIR, Literal, PrimOp};
use std::collections::HashSet;

/// Parse a single Austral expression (no trailing semicolon).
pub fn parse_austral_expr(src: &str) -> Result<CoreIR, String> {
    let mut p = Parser::new(src);
    p.skip_ws();
    let e = p.parse_expr()?;
    p.skip_ws();
    if !p.at_end() {
        return Err(format!(
            "trailing tokens in Austral expression at byte {}: `{}`",
            p.pos,
            p.rest_preview()
        ));
    }
    Ok(e)
}

/// Parse a statement list (`let x: T = e;` … `return e;`) — the body shape
/// the emitter produces inside a function — into a CoreIR `Let` chain
/// ending in the returned expression.
pub fn parse_austral_statements(src: &str) -> Result<CoreIR, String> {
    let mut p = Parser::new(src);
    let term = parse_body(&mut p)?;
    if !p.at_end() {
        return Err(format!(
            "trailing statements after return at byte {}",
            p.pos
        ));
    }
    Ok(term)
}

/// Where a statement list stopped: the end of input or a token that belongs
/// to the enclosing `if` statement.
#[derive(Debug, PartialEq, Eq)]
enum BodyStop {
    Eof,
    Else,
    EndIf,
}

fn parse_body(p: &mut Parser<'_>) -> Result<CoreIR, String> {
    let (term, stop) = parse_stmt_list(p, false)?;
    if stop != BodyStop::Eof {
        return Err(format!("unexpected `if` clause at byte {}", p.pos));
    }
    Ok(term)
}

fn parse_stmt_list(p: &mut Parser<'_>, nested: bool) -> Result<(CoreIR, BodyStop), String> {
    // Statements in program order; folded into a chain from the inside out.
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut result: Option<CoreIR> = None;
    let mut stop = BodyStop::Eof;
    loop {
        p.skip_ws();
        if p.at_end() {
            break;
        }
        if nested && p.keyword("else") {
            stop = BodyStop::Else;
            break;
        }
        if nested && p.keyword("end") {
            stop = BodyStop::EndIf;
            break;
        }
        if p.keyword("return") {
            p.bump_word("return");
            p.skip_ws();
            let e = p.parse_expr()?;
            p.skip_ws();
            p.expect_char(';')?;
            p.skip_ws();
            result = Some(e);
            break;
        }
        // Statement `if`: `if COND then BODY else BODY end if;`, each body
        // ending in `return`. It lowers to the same `Ite` the expression form
        // and the Rust front use, so a statement branch is comparable.
        if p.keyword("if") {
            p.bump_word("if");
            p.skip_ws();
            let cond = p.parse_expr()?;
            p.skip_ws();
            if !p.keyword("then") {
                return Err(format!(
                    "expected `then` after the condition of `if` at byte {}",
                    p.pos
                ));
            }
            p.bump_word("then");
            let (yes, yes_stop) = parse_stmt_list(p, true)?;
            if yes_stop != BodyStop::Else {
                return Err(format!(
                    "expected `else` in the `if` statement at byte {}",
                    p.pos
                ));
            }
            p.bump_word("else");
            let (no, no_stop) = parse_stmt_list(p, true)?;
            if no_stop != BodyStop::EndIf {
                return Err(format!(
                    "expected `end if;` in the `if` statement at byte {}",
                    p.pos
                ));
            }
            p.bump_word("end");
            p.skip_ws();
            p.bump_word("if");
            p.skip_ws();
            p.expect_char(';')?;
            p.skip_ws();
            result = Some(CoreIR::Ite(
                Box::new(cond),
                Box::new(yes),
                Box::new(no),
            ));
            break;
        }
        if p.keyword("let") {
            p.bump_word("let");
            p.skip_ws();
            let id = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(':')?;
            // Type annotation: the term does not carry types, but a `Float64`
            // annotation is what makes the operator family of a later `x * y`
            // decidable, so that one name is recorded and the rest of the
            // annotation is skipped.
            let start = p.pos;
            while !p.at_end() && p.peek() != '=' {
                p.bump();
            }
            p.note_binder_sort(&id, &p.src[start..p.pos]);
            p.expect_char('=')?;
            p.skip_ws();
            let value = p.parse_expr()?;
            p.skip_ws();
            p.expect_char(';')?;
            p.shadow(&id);
            stmts.push(Stmt::Let(id, value));
            continue;
        }
        // Explicit replicator: `clone x -> y, z;` — the linearity escape
        // hatch that makes two uses of a value legal.
        if p.keyword("clone") {
            p.bump_word("clone");
            p.skip_ws();
            let id = p.parse_ident()?;
            p.skip_ws();
            // Arrow: `->` (optionally spaced).
            p.expect_char('-')?;
            p.expect_char('>')?;
            p.skip_ws();
            let c1 = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(',')?;
            p.skip_ws();
            let c2 = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(';')?;
            p.shadow(&c1);
            p.shadow(&c2);
            stmts.push(Stmt::Clone(id, c1, c2));
            continue;
        }
        // Explicit eraser: `destroy x;` — consumes the variable without a
        // use, closing the linearity book.
        if p.keyword("destroy") {
            p.bump_word("destroy");
            p.skip_ws();
            let id = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(';')?;
            stmts.push(Stmt::Drop(id));
            continue;
        }
        return Err(format!(
            "expected `let`, `clone`, `destroy`, `if`, or `return` statement at byte {}: `{}`",
            p.pos,
            p.rest_preview()
        ));
    }
    let mut term = result.ok_or_else(|| "empty statement list (no `return` found)".to_string())?;
    if nested {
        p.skip_ws();
        if p.keyword("else") {
            stop = BodyStop::Else;
        } else if p.keyword("end") {
            stop = BodyStop::EndIf;
        }
    }
    // Fold the statements from the inside out: the first statement is the
    // outermost binder — `let x = 1; clone x -> y, z; return e;` becomes
    // Let(x, 1, Clone(x, y, z, e)).
    for stmt in stmts.into_iter().rev() {
        term = match stmt {
            Stmt::Let(id, value) => CoreIR::Let(id, Box::new(value), Box::new(term)),
            Stmt::Clone(id, c1, c2) => CoreIR::Clone(id, c1, c2, Box::new(term)),
            Stmt::Drop(id) => CoreIR::Drop(id, Box::new(term)),
        };
    }
    Ok((term, stop))
}

/// One statement of the subset's statement list, in program order.
#[derive(Debug, Clone)]
enum Stmt {
    Let(String, CoreIR),
    Clone(String, String, String),
    Drop(String),
}

/// Parse a `function NAME(P: T, ...): T is BODY end;` declaration into a
/// CoreIR lambda over its parameters (curried), with `BODY` the statement
/// list. A standalone fragment may omit the final `end;`.
pub fn parse_austral_function(src: &str) -> Result<(String, CoreIR), String> {
    let (name, term, _) = parse_declaration(src)?;
    Ok((name, term))
}

/// Keep the declared input order and result annotation for conversion.
/// These are surface type names. Type elaboration belongs to australVM.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Signature {
    inputs: Vec<String>,
    result: String,
}

impl Signature {
    /// The declared input type names, in parameter order.
    pub(crate) fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// The declared result type name.
    pub(crate) fn result(&self) -> &str {
        &self.result
    }

    pub(crate) fn returns_literal(&self, value: Option<&Literal>) -> bool {
        self.inputs.is_empty()
            && matches!(
                (self.result.as_str(), value),
                ("Int64", Some(Literal::Int64(_)))
                    | ("Float64", Some(Literal::F64(_)))
                    | ("Bool", Some(Literal::Bool(_)))
            )
    }

    pub(crate) fn word_arity(&self) -> Result<usize, String> {
        if self.result == "Int64" && self.inputs.iter().all(|ty| ty == "Int64") {
            Ok(self.inputs.len())
        } else {
            Err("word extraction requires Int64 parameters and an Int64 result".into())
        }
    }
}

pub(crate) fn parse_declaration(src: &str) -> Result<(String, CoreIR, Signature), String> {
    parse_function_in_scope(src, &HashSet::new())
}

fn parse_function_in_scope(
    src: &str,
    module_intrinsics: &HashSet<String>,
) -> Result<(String, CoreIR, Signature), String> {
    let mut p = Parser::new(src);
    p.skip_ws();
    if !p.keyword("function") {
        return Err(format!("expected `function`, got `{}`", p.rest_preview()));
    }
    p.bump_word("function");
    p.skip_ws();
    let name = p.parse_ident()?;
    p.skip_ws();
    p.expect_char('(')?;
    let mut params: Vec<String> = Vec::new();
    let mut inputs = Vec::new();
    p.skip_ws();
    if p.peek() != ')' {
        loop {
            let id = p.parse_ident()?;
            p.skip_ws();
            p.expect_char(':')?;
            let start = p.pos;
            while !p.at_end() && p.peek() != ',' && p.peek() != ')' {
                p.bump();
            }
            inputs.push(p.src[start..p.pos].trim().to_owned());
            params.push(id);
            p.skip_ws();
            if p.peek() == ',' {
                p.bump();
                p.skip_ws();
                continue;
            }
            break;
        }
    }
    p.expect_char(')')?;
    p.skip_ws();
    p.expect_char(':')?;
    let start = p.pos;
    loop {
        p.skip_ws();
        if p.at_end() {
            return Err("expected `is` after the return type".to_string());
        }
        if p.keyword("is") {
            break;
        }
        p.bump();
    }
    let result = p.src[start..p.pos].trim().to_owned();
    if result.is_empty() || inputs.iter().any(String::is_empty) {
        return Err("empty type annotation in declaration".into());
    }
    p.bump_word("is");
    p.shadowed.clone_from(module_intrinsics);
    p.shadow(&name);
    p.float_binders.clear();
    for (id, ty) in params.iter().zip(&inputs) {
        p.shadow(id);
        p.note_binder_sort(id, ty);
    }
    let body = parse_body(&mut p)?;
    if p.starts_with("end;") {
        p.bump_word("end;");
        p.skip_ws();
    }
    if !p.at_end() {
        return Err(format!("trailing tokens in declaration at byte {}", p.pos));
    }
    let mut term = body;
    for param in params.into_iter().rev() {
        term = CoreIR::Lam(param, Box::new(term));
    }
    Ok((name, term, Signature { inputs, result }))
}

/// Parse an australVM module body — the real Austral software shape:
///
/// ```austral
/// module body NAME is
///     function f(x: Int64): Int64 is
///         return (x + 1);
///     end;
/// end module body.
/// ```
///
/// Returns the module name and the parsed functions as `(name, curried
/// lambda)` pairs. Function bodies in this subset are `let`/`return`
/// statement lists (no recursion, no nested definitions), so each function's
/// terminating `end;` is unambiguous.
pub fn parse_austral_module(src: &str) -> Result<(String, Vec<(String, CoreIR)>), String> {
    let (name, functions) = parse_module_declarations(src)?;
    Ok((
        name,
        functions.into_iter().map(|(n, t, _)| (n, t)).collect(),
    ))
}

type Declarations = Vec<(String, CoreIR, Signature)>;

/// The byte just past the `end;` that closes the declaration starting at
/// `start`, counting `match … end` nesting so a nested terminator is not
/// mistaken for the declaration's. `end module body.` is never a candidate: it
/// is not followed by `;`.
fn function_end(src: &str, start: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = start;
    let mut depth = 0usize;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_alphanumeric() || c == '_' {
            let from = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            match &src[from..i] {
                "match" => depth += 1,
                "end" if depth > 0 => depth -= 1,
                "end" => {
                    let mut next = i;
                    while next < bytes.len() && (bytes[next] as char).is_whitespace() {
                        next += 1;
                    }
                    if next < bytes.len() && bytes[next] == b';' {
                        return Some(next + 1);
                    }
                }
                _ => {}
            }
            continue;
        }
        i += 1;
    }
    None
}

pub(crate) fn parse_module_declarations(src: &str) -> Result<(String, Declarations), String> {
    let mut p = Parser::new(src);
    p.skip_ws();
    if !p.starts_with("module body") {
        return Err(format!(
            "expected `module body`, got `{}`",
            p.rest_preview()
        ));
    }
    p.bump_word("module body");
    p.skip_ws();
    let name = p.parse_ident()?;
    loop {
        p.skip_ws();
        if p.at_end() {
            return Err("expected `is` after the module name".to_string());
        }
        if p.keyword("is") {
            p.bump_word("is");
            break;
        }
        p.bump();
    }
    let mut declarations = Vec::new();
    loop {
        p.skip_ws();
        if p.at_end() {
            return Err("unterminated module (missing `end module body.`)".to_string());
        }
        if p.starts_with("end module body.") {
            p.bump_word("end module body.");
            p.skip_ws();
            if !p.at_end() {
                return Err("trailing tokens after module".into());
            }
            break;
        }
        if p.keyword("function") {
            let start = p.pos;
            // Not a plain `find("end;")`: an expression `match … end` closes
            // with the same word, and slicing at the first one truncated the
            // declaration. The scan tracks `match` nesting and takes the
            // `end;` that is at depth zero.
            let end = function_end(p.src, start)
                .ok_or_else(|| "function declaration missing its terminating `end;`".to_string())?;
            p.bump_word("function");
            let function_name = p.parse_ident()?;
            p.shadow(&function_name);
            declarations.push(&p.src[start..end]);
            p.pos = end;
            continue;
        }
        return Err(format!(
            "unexpected token at byte {}: `{}`",
            p.pos,
            p.rest_preview()
        ));
    }
    let funcs = declarations
        .into_iter()
        .map(|src| parse_function_in_scope(src, &p.shadowed))
        .collect::<Result<_, _>>()?;
    Ok((name, funcs))
}

// ─────────────────────────────────────────────────────────────────────
// Recursive-descent expression parser (byte-based; the Austral subset is
// ASCII, so byte offsets == char offsets).
// ─────────────────────────────────────────────────────────────────────

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    shadowed: HashSet<String>,
    /// Names known to hold a Float64 word, from the parameter list and from
    /// `let … : Float64 = …`. `+`/`-`/`*`/`/` and the comparisons are typed by
    /// their operands so that `x * y` on two Float64 parameters is `MulF64`,
    /// exactly as the OCaml front types it; without this the two sides would
    /// disagree about a program neither of them can typecheck alone.
    float_binders: HashSet<String>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            shadowed: HashSet::new(),
            float_binders: HashSet::new(),
        }
    }

    /// Record (or clear) a binder's arithmetic family from its surface type
    /// annotation. Only `Float64` is distinguished: everything else stays
    /// unknown/Int64, which is the parser's default typing.
    fn note_binder_sort(&mut self, name: &str, annotation: &str) {
        if annotation.trim() == "Float64" {
            self.float_binders.insert(name.to_owned());
        } else {
            self.float_binders.remove(name);
        }
    }

    fn shadow(&mut self, name: &str) {
        if name == "fold" || word_primitive(name).is_some() {
            self.shadowed.insert(name.to_owned());
        }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> char {
        self.src[self.pos..].chars().next().unwrap_or('\0')
    }

    fn bump(&mut self) -> char {
        let c = self.peek();
        if !self.at_end() {
            self.pos += c.len_utf8();
        }
        c
    }

    fn skip_ws(&mut self) {
        while !self.at_end() && self.peek().is_whitespace() {
            self.bump();
        }
    }

    fn starts_with(&self, word: &str) -> bool {
        self.src[self.pos..].starts_with(word)
    }

    fn keyword(&self, word: &str) -> bool {
        let ident = |c: char| c.is_alphanumeric() || c == '_';
        self.src[self.pos..].strip_prefix(word).is_some_and(|rest| {
            !self.src[..self.pos].chars().next_back().is_some_and(ident)
                && !rest.chars().next().is_some_and(ident)
        })
    }

    fn bump_word(&mut self, word: &str) {
        for _ in word.chars() {
            self.bump();
        }
    }

    fn expect_char(&mut self, c: char) -> Result<(), String> {
        self.skip_ws();
        if self.peek() == c {
            self.bump();
            Ok(())
        } else {
            Err(format!("expected `{c}` at byte {}", self.pos))
        }
    }

    fn rest_preview(&self) -> String {
        self.src[self.pos..].chars().take(24).collect()
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        while !self.at_end() && (self.peek().is_alphanumeric() || self.peek() == '_') {
            self.bump();
        }
        let name = &self.src[start..self.pos];
        if name.is_empty() || name.chars().next().unwrap().is_ascii_digit() {
            return Err(format!("expected an identifier at byte {}", self.pos));
        }
        Ok(name.to_string())
    }

    /// Parse an expression: an operand followed by any number of binary
    /// operators. The emitter always parenthesizes `(a OP b)`, but un- or
    /// partially-parenthesized Austral arithmetic (`(2 + 3) * 4`) is also
    /// accepted; the recursion makes chains right-associative.
    fn parse_expr(&mut self) -> Result<CoreIR, String> {
        self.skip_ws();
        let mut left = self.parse_operand()?;
        loop {
            self.skip_ws();
            match self.try_binop() {
                Some(tok) => {
                    let right = self.parse_operand()?;
                    let op = resolve_op(tok, &left, &right, &self.float_binders);
                    left = CoreIR::Prim(op, vec![left, right]);
                }
                None => break,
            }
        }
        Ok(left)
    }

    fn parse_operand(&mut self) -> Result<CoreIR, String> {
        self.skip_ws();
        if self.peek() == '(' {
            // Parenthesized group: `(a)`, `(a OP b)`, or application `(f x)`.
            self.bump();
            let inner = self.parse_expr()?;
            self.skip_ws();
            if self.peek() == ':' {
                self.bump();
                let ty = self.parse_ident()?;
                if ty != "Int64" || !matches!(inner, CoreIR::Lit(Literal::Int64(_))) {
                    return Err("only Int64 literal annotations are supported".into());
                }
                self.expect_char(')')?;
                return Ok(inner);
            }

            if self.peek() != ')' {
                // `(f x)` — the inner parse stopped before an argument.
                let arg = self.parse_expr()?;
                self.skip_ws();
                self.expect_char(')')?;
                return Ok(CoreIR::App(Box::new(inner), Box::new(arg)));
            }
            self.bump();
            return Ok(inner);
        }
        // `match e with | Tag N -> e | Tag M(x) -> e end` — the tag split.
        //
        // Patterns are tag numbers, not constructor names, because this parser
        // carries no type table: the number *is* the wire-level constructor
        // identity, the same way `Tag 100`/`Tag 101` are the list's. The OCaml
        // front end derives the numbers from its `type` declaration, so a
        // pair agrees as long as the two sides number their constructors in
        // the same order.
        if self.keyword("match") {
            self.bump_word("match");
            let scrutinee = self.parse_expr()?;
            if !self.keyword("with") {
                return Err(format!(
                    "expected `with` after the subject of `match` at byte {}",
                    self.pos
                ));
            }
            self.bump_word("with");
            let mut arms: Vec<(crate::core_ir::Pattern, CoreIR)> = Vec::new();
            loop {
                self.skip_ws();
                if self.peek() == '|' {
                    self.bump();
                    self.skip_ws();
                }
                if !self.starts_with("Tag") {
                    return Err(format!(
                        "expected a `Tag <n>` pattern at byte {} (found `{}`)",
                        self.pos,
                        self.rest_preview()
                    ));
                }
                self.bump_word("Tag");
                self.skip_ws();
                let start = self.pos;
                while !self.at_end() && self.peek().is_ascii_digit() {
                    self.bump();
                }
                let tag_text = &self.src[start..self.pos];
                if tag_text.is_empty() {
                    return Err(format!(
                        "expected a tag number after `Tag` at byte {}",
                        self.pos
                    ));
                }
                let tag: u32 = tag_text
                    .parse()
                    .map_err(|_| "tag number overflow".to_string())?;
                let mut binders: Vec<String> = Vec::new();
                self.skip_ws();
                if self.peek() == '(' {
                    self.bump();
                    self.skip_ws();
                    if self.peek() != ')' {
                        loop {
                            binders.push(self.parse_ident()?);
                            self.skip_ws();
                            if self.peek() == ',' {
                                self.bump();
                                self.skip_ws();
                                continue;
                            }
                            break;
                        }
                    }
                    self.expect_char(')')?;
                }
                self.skip_ws();
                if !self.starts_with("->") {
                    return Err(format!(
                        "expected `->` after the pattern `Tag {tag}` at byte {}",
                        self.pos
                    ));
                }
                self.bump_word("->");
                let body = self.parse_expr()?;
                arms.push((crate::core_ir::Pattern::Tag(tag, binders), body));
                self.skip_ws();
                if self.peek() == '|' {
                    continue;
                }
                break;
            }
            if !self.keyword("end") {
                return Err(format!(
                    "expected `end` after the arms of `match` at byte {}",
                    self.pos
                ));
            }
            self.bump_word("end");
            return Ok(CoreIR::Match(Box::new(scrutinee), arms));
        }
        if self.keyword("not") {
            self.bump_word("not");
            let arg = self.parse_expr()?;
            return Ok(CoreIR::Prim(
                PrimOp::Not,
                vec![arg, CoreIR::Lit(Literal::Bool(false))],
            ));
        }
        // `if cond then yes else no` — the same `Ite` agent the OCaml front end
        // lowers to, so a module with a branch is comparable instead of being
        // one-sided. Both arms are ordinary expressions; the reducer picks one
        // and erases the other once the condition is a `Bool` literal.
        if self.keyword("if") {
            self.bump_word("if");
            let condition = self.parse_expr()?;
            if !self.keyword("then") {
                return Err(format!(
                    "expected `then` after the condition of `if` at byte {}",
                    self.pos
                ));
            }
            self.bump_word("then");
            let yes = self.parse_expr()?;
            if !self.keyword("else") {
                return Err(format!(
                    "expected `else` after the `then` arm of `if` at byte {}",
                    self.pos
                ));
            }
            self.bump_word("else");
            let no = self.parse_expr()?;
            return Ok(CoreIR::Ite(
                Box::new(condition),
                Box::new(yes),
                Box::new(no),
            ));
        }
        if let Some(lit) = self.try_literal() {
            return Ok(CoreIR::Lit(lit));
        }
        if self.starts_with("Tag") {
            self.bump_word("Tag");
            // `Tag1(…)` and `Tag 1(…)` are the same constructor; the emitter
            // writes the first, and a pattern in a `match` reads better as
            // the second.
            self.skip_ws();
            let start = self.pos;
            while !self.at_end() && self.peek().is_ascii_digit() {
                self.bump();
            }
            let tag_str = &self.src[start..self.pos];
            if tag_str.is_empty() {
                return Err(format!(
                    "expected tag number after `Tag` at byte {}",
                    self.pos
                ));
            }
            let tag_id: u32 = tag_str
                .parse()
                .map_err(|_| "tag number overflow".to_string())?;
            self.skip_ws();
            if self.peek() == '(' {
                self.bump();
                let mut args = Vec::new();
                self.skip_ws();
                if self.peek() != ')' {
                    loop {
                        args.push(self.parse_expr()?);
                        self.skip_ws();
                        if self.peek() == ',' {
                            self.bump();
                            self.skip_ws();
                            continue;
                        }
                        break;
                    }
                }
                self.expect_char(')')?;
                return Ok(CoreIR::Con(tag_id, args));
            }
            return Ok(CoreIR::Con(tag_id, vec![]));
        }
        // Identifier: variable or function call `f(x)`.
        let id = self.parse_ident()?;
        self.skip_ws();
        if self.peek() == '(' {
            self.bump();
            let mut args = Vec::new();
            self.skip_ws();
            if self.peek() != ')' {
                loop {
                    args.push(self.parse_expr()?);
                    self.skip_ws();
                    if self.peek() == ',' {
                        self.bump();
                        self.skip_ws();
                        continue;
                    }
                    break;
                }
            }
            self.expect_char(')')?;
            if id == "fold" && !self.shadowed.contains(&id) {
                let [step, seed, list]: [CoreIR; 3] = args
                    .try_into()
                    .map_err(|_| "fold expects a step, a seed, and a list".to_owned())?;
                return Ok(CoreIR::Fold(Box::new(step), Box::new(seed), Box::new(list)));
            }
            if !self.shadowed.contains(&id)
                && let Some(op) = word_primitive(&id)
            {
                if args.len() != 2 {
                    return Err(format!("{id} requires two Int64 operands"));
                }
                return Ok(CoreIR::Prim(op, args));
            }
            let mut term = CoreIR::Var(id);
            for a in args {
                term = CoreIR::App(Box::new(term), Box::new(a));
            }
            return Ok(term);
        }
        Ok(CoreIR::Var(id))
    }

    fn try_literal(&mut self) -> Option<Literal> {
        self.skip_ws();
        if self.keyword("true") {
            self.bump_word("true");
            return Some(Literal::Bool(true));
        }
        if self.keyword("false") {
            self.bump_word("false");
            return Some(Literal::Bool(false));
        }
        let start = self.pos;
        let mut neg = false;
        if self.peek() == '-' {
            neg = true;
            self.bump();
        }
        let mut int_part = String::new();
        while !self.at_end() && self.peek().is_ascii_digit() {
            int_part.push(self.bump());
        }
        if int_part.is_empty() {
            self.pos = start;
            return None;
        }
        let mut float = false;
        let mut frac = String::new();
        if self.peek() == '.' {
            float = true;
            self.bump();
            while !self.at_end() && self.peek().is_ascii_digit() {
                frac.push(self.bump());
            }
        }
        if !float && (self.peek() == 'e' || self.peek() == 'E') {
            let save = self.pos;
            self.bump();
            if self.peek() == '-' || self.peek() == '+' {
                self.bump();
            }
            let mut exp = String::new();
            while !self.at_end() && self.peek().is_ascii_digit() {
                exp.push(self.bump());
            }
            if exp.is_empty() {
                self.pos = save;
            } else {
                float = true;
                frac = format!("e{exp}");
            }
        }
        let body = if float {
            let s = format!("{}{}.{}", if neg { "-" } else { "" }, int_part, frac);
            return Some(Literal::F64(s.parse().ok()?));
        } else {
            format!("{}{}", if neg { "-" } else { "" }, int_part)
        };
        Some(Literal::Int64(body.parse().ok()?))
    }

    fn try_binop(&mut self) -> Option<BinOpTok> {
        self.skip_ws();
        // Two-char operators first.
        if let Some(pair) = self.src.get(self.pos..self.pos + 2) {
            match pair {
                "==" => {
                    self.bump();
                    self.bump();
                    return Some(BinOpTok::Eq);
                }
                "<=" => {
                    self.bump();
                    self.bump();
                    return Some(BinOpTok::Le);
                }
                ">=" => {
                    self.bump();
                    self.bump();
                    return Some(BinOpTok::Ge);
                }
                _ => {}
            }
        }
        // Word operators `and` / `or` (word-boundary aware: `and` must not
        // match a longer identifier like `andrew`).
        for (word, tok) in [("and", BinOpTok::And), ("or", BinOpTok::Or)] {
            if self.starts_with(word) {
                let after = self.pos + word.len();
                let boundary = after >= self.src.len()
                    || !self.src[after..].chars().next().unwrap().is_alphanumeric();
                if boundary {
                    self.bump_word(word);
                    return Some(tok);
                }
            }
        }
        let op = match self.peek() {
            '+' => Some(BinOpTok::Add),
            '-' => Some(BinOpTok::Sub),
            '*' => Some(BinOpTok::Mul),
            '/' => Some(BinOpTok::Div),
            '=' => Some(BinOpTok::Eq),
            '>' => Some(BinOpTok::Gt),
            '<' => Some(BinOpTok::Lt),
            _ => None,
        };
        if op.is_some() {
            self.bump();
        }
        op
    }
}

/// The explicit word operations emitted by the executable extractor.
fn word_primitive(name: &str) -> Option<PrimOp> {
    match name {
        "modularAdd" => Some(PrimOp::Add64),
        "modularSubtract" => Some(PrimOp::Sub64),
        "modularMultiply" => Some(PrimOp::Mul64),
        _ => None,
    }
}

/// Operator token as lexed (before operand types are known).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOpTok {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Gt,
    Lt,
    Le,
    Ge,
    And,
    Or,
}

/// Resolve a lexed operator to a `PrimOp`, typing it by the operands: if
/// either operand is Float64 the F64 family is used (the emitter prints `+`
/// for both `Add64` and `AddF64`), otherwise the Int64 family. A Float64
/// operand is a float literal, a term already in the F64 family, or a binder
/// the declaration annotated `Float64` — the same rule the OCaml front end
/// applies to the same program. Unknowns default to the Int64 family (the
/// emitter's default typing).
fn resolve_op(tok: BinOpTok, a: &CoreIR, b: &CoreIR, floats: &HashSet<String>) -> PrimOp {
    let is_float = |term: &CoreIR| {
        matches!(
            term,
            CoreIR::Lit(Literal::F64(_))
                | CoreIR::Prim(
                    PrimOp::AddF64 | PrimOp::SubF64 | PrimOp::MulF64 | PrimOp::DivF64,
                    _
                )
        ) || matches!(term, CoreIR::Var(name) if floats.contains(name))
    };
    let float = is_float(a) || is_float(b);
    match (tok, float) {
        (BinOpTok::Add, false) => PrimOp::Add64,
        (BinOpTok::Add, true) => PrimOp::AddF64,
        (BinOpTok::Sub, false) => PrimOp::Sub64,
        (BinOpTok::Sub, true) => PrimOp::SubF64,
        (BinOpTok::Mul, false) => PrimOp::Mul64,
        (BinOpTok::Mul, true) => PrimOp::MulF64,
        // There is no integer division in PrimOp: `/` is always F64.
        (BinOpTok::Div, _) => PrimOp::DivF64,
        (BinOpTok::Eq, false) => PrimOp::Eq64,
        (BinOpTok::Eq, true) => PrimOp::EqF64,
        (BinOpTok::Gt, false) => PrimOp::Gt64,
        (BinOpTok::Gt, true) => PrimOp::GtF64,
        (BinOpTok::Lt, false) => PrimOp::Lt64,
        (BinOpTok::Lt, true) => PrimOp::LtF64,
        (BinOpTok::Le, false) => PrimOp::Le64,
        (BinOpTok::Le, true) => PrimOp::LeF64,
        (BinOpTok::Ge, false) => PrimOp::Ge64,
        (BinOpTok::Ge, true) => PrimOp::GeF64,
        (BinOpTok::And, _) => PrimOp::And,
        (BinOpTok::Or, _) => PrimOp::Or,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_literal_and_arithmetic() {
        let e = parse_austral_expr("(2 + 3) * 4").unwrap();
        assert_eq!(
            e,
            CoreIR::Prim(
                PrimOp::Mul64,
                vec![
                    CoreIR::Prim(
                        PrimOp::Add64,
                        vec![
                            CoreIR::Lit(Literal::Int64(2)),
                            CoreIR::Lit(Literal::Int64(3)),
                        ],
                    ),
                    CoreIR::Lit(Literal::Int64(4)),
                ],
            )
        );
    }

    #[test]
    fn parse_float_and_bool() {
        assert_eq!(
            parse_austral_expr("1.5").unwrap(),
            CoreIR::Lit(Literal::F64(1.5))
        );
        assert_eq!(
            parse_austral_expr("true").unwrap(),
            CoreIR::Lit(Literal::Bool(true))
        );
        assert_eq!(
            parse_austral_expr("(true and false)").unwrap(),
            CoreIR::Prim(
                PrimOp::And,
                vec![
                    CoreIR::Lit(Literal::Bool(true)),
                    CoreIR::Lit(Literal::Bool(false)),
                ],
            )
        );
    }

    #[test]
    fn parse_unknown_identifier_is_var() {
        assert_eq!(
            parse_austral_expr("x").unwrap(),
            CoreIR::Var("x".to_string())
        );
        assert_eq!(
            parse_austral_expr("(x + 3)").unwrap(),
            CoreIR::Prim(
                PrimOp::Add64,
                vec![CoreIR::Var("x".to_string()), CoreIR::Lit(Literal::Int64(3))],
            )
        );
    }

    #[test]
    fn parse_call_and_tag() {
        assert_eq!(
            parse_austral_expr("f(42)").unwrap(),
            CoreIR::App(
                Box::new(CoreIR::Var("f".to_string())),
                Box::new(CoreIR::Lit(Literal::Int64(42))),
            )
        );
        assert_eq!(
            parse_austral_expr("Tag1(2, 3)").unwrap(),
            CoreIR::Con(
                1,
                vec![
                    CoreIR::Lit(Literal::Int64(2)),
                    CoreIR::Lit(Literal::Int64(3))
                ]
            )
        );
        assert_eq!(parse_austral_expr("Tag5").unwrap(), CoreIR::Con(5, vec![]));
    }

    #[test]
    fn parse_statements_let_return() {
        let body = parse_austral_statements("let x: Int64 = 5; return (x + 3);").unwrap();
        assert_eq!(
            body,
            CoreIR::Let(
                "x".to_string(),
                Box::new(CoreIR::Lit(Literal::Int64(5))),
                Box::new(CoreIR::Prim(
                    PrimOp::Add64,
                    vec![CoreIR::Var("x".to_string()), CoreIR::Lit(Literal::Int64(3))],
                )),
            )
        );
    }

    #[test]
    fn parse_two_lets_ordered() {
        let body = parse_austral_statements("let x: Int64 = 1; let y: Int64 = 2; return (x + y);")
            .unwrap();
        match body {
            CoreIR::Let(x, vx, inner) => {
                assert_eq!(x, "x");
                assert_eq!(*vx, CoreIR::Lit(Literal::Int64(1)));
                match *inner {
                    CoreIR::Let(y, vy, ret) => {
                        assert_eq!(y, "y");
                        assert_eq!(*vy, CoreIR::Lit(Literal::Int64(2)));
                        assert!(matches!(*ret, CoreIR::Prim(PrimOp::Add64, ..)));
                    }
                    other => panic!("inner must be the second let, got {other}"),
                }
            }
            other => panic!("outermost must be the first let, got {other}"),
        }
    }

    #[test]
    fn parse_clone_statement() {
        // clone after a let: let x = 1; clone x -> y, z; return (y + z);
        let body =
            parse_austral_statements("let x: Int64 = 1; clone x -> y, z; return (y + z);").unwrap();
        match body {
            CoreIR::Let(x, vx, inner) => {
                assert_eq!(x, "x");
                assert_eq!(*vx, CoreIR::Lit(Literal::Int64(1)));
                match *inner {
                    CoreIR::Clone(c, y, z, ret) => {
                        assert_eq!(c, "x");
                        assert_eq!(y, "y");
                        assert_eq!(z, "z");
                        assert!(matches!(*ret, CoreIR::Prim(PrimOp::Add64, ..)));
                    }
                    other => panic!("inner must be the clone, got {other}"),
                }
            }
            other => panic!("outermost must be the let, got {other}"),
        }
    }

    #[test]
    fn parse_destroy_statement() {
        // destroy after a let: the variable is consumed without a use.
        let body = parse_austral_statements("let x: Int64 = 1; destroy x; return 2;").unwrap();
        match body {
            CoreIR::Let(x, vx, inner) => {
                assert_eq!(x, "x");
                assert_eq!(*vx, CoreIR::Lit(Literal::Int64(1)));
                match *inner {
                    CoreIR::Drop(d, ret) => {
                        assert_eq!(d, "x");
                        assert_eq!(*ret, CoreIR::Lit(Literal::Int64(2)));
                    }
                    other => panic!("inner must be the destroy, got {other}"),
                }
            }
            other => panic!("outermost must be the let, got {other}"),
        }
    }

    #[test]
    fn parse_function_shape() {
        let (name, term) =
            parse_austral_function("function f(x: Int64): Int64 is return (x + 1); end;").unwrap();
        assert_eq!(name, "f");
        assert!(matches!(term, CoreIR::Lam(..)));
    }

    #[test]
    fn a_float_parameter_types_the_operator() {
        // A literal does not have to appear for the F64 family to be the right
        // one: the declared parameter types are enough, and that is what makes
        // `x * y` on two Float64 parameters the same term the OCaml front end
        // builds for `x *. y`.
        let (_, term) = parse_austral_function(
            "function f(x: Float64, y: Float64): Float64 is return (x * y); end;",
        )
        .unwrap();
        let CoreIR::Lam(_, rest) = &term else {
            panic!("a parameter is a lambda, got {term}");
        };
        let CoreIR::Lam(_, body) = rest.as_ref() else {
            panic!("the second parameter is the second lambda, got {rest}");
        };
        assert!(matches!(body.as_ref(), CoreIR::Prim(PrimOp::MulF64, _)));

        // The same spelling on Int64 parameters is still the Int64 op, and a
        // `let` annotation carries the family too.
        let (_, term) = parse_austral_function(
            "function f(x: Int64, y: Int64): Int64 is return (x * y); end;",
        )
        .unwrap();
        let CoreIR::Lam(_, rest) = &term else { panic!("lambda") };
        let CoreIR::Lam(_, body) = rest.as_ref() else { panic!("lambda") };
        assert!(matches!(body.as_ref(), CoreIR::Prim(PrimOp::Mul64, _)));

        let (_, term) = parse_austral_function(
            "function f(n: Int64): Float64 is let q: Float64 = 1.5; return (q * 2.0); end;",
        )
        .unwrap();
        let CoreIR::Lam(_, body) = &term else { panic!("lambda") };
        let CoreIR::Let(_, _, ret) = body.as_ref() else {
            panic!("a let binding is a Let, got {body}")
        };
        assert!(matches!(ret.as_ref(), CoreIR::Prim(PrimOp::MulF64, _)));
    }

    #[test]
    fn parse_module_body() {
        let (name, funcs) = parse_austral_module(
            "module body Probe is\n\
                 function add(x: Int64): Int64 is\n\
                     return (x + 1);\n\
                 end;\n\
                 function main(): Int64 is\n\
                     return 42;\n\
                 end;\n\
             end module body.\n",
        )
        .unwrap();
        assert_eq!(name, "Probe");
        assert_eq!(funcs.len(), 2);
        assert_eq!(funcs[0].0, "add");
        assert!(matches!(funcs[0].1, CoreIR::Lam(..)));
        assert_eq!(funcs[1].0, "main");
    }
}
