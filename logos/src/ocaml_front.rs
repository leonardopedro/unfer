//! `ocaml2coreir` — the `OCaml-DN` front end of the UL7b translation bridge.
//!
//! `../australVM`'s Why3 leg proves a WhyML contract and extracts it with
//! `why3 extract -D unfer_ocaml.drv`, which produces pure OCaml. The DeltaNet
//! bridge compares that extraction against an AustralVM module, so both sides
//! have to become one `CoreIR` term: [`crate::translate`] already provides the
//! Austral half (`austral2coreir`); this module is the OCaml half.
//!
//! The fragment is deliberately closed and small, and every construct outside
//! it is refused by name instead of being dropped or approximated
//! (`PLAN_ULTRAFINITIST_LIQUID_COMPILER.md` UL7b.2 / N13.3):
//!
//!   • `let`-bound functions, with annotated parameters and result type;
//!   • `int`, `bool` and `float` values (only `int` arithmetic);
//!   • application by juxtaposition, `let … in`, `+ - *`, `= <> < <= > >=`,
//!     `&& || not`, and `-` as unary minus;
//!   • linear names: every `fun`/`let` binder is used exactly once, because a
//!     net has one wire per binder and the Austral side must say `clone`
//!     explicitly when it duplicates one.
//!
//! Refused, with the reason in the error: `let rec` and any call that would
//! close a cycle (unbounded recursion), `if`/`match`/`fun`/`[| … |]`, list
//! literals and `::` (there is no inductive `list` sort in the fragment yet),
//! `Z.t`/`string`/`Obj`, module-level `;;` value declarations, mutation
//! (`:=`, `ref`), exceptions and any float or string arithmetic.
//!
//! The by-product of the closed fragment is a `Signature`: the declared
//! parameter types in order and the result type. [`Signature::compatible_with`]
//! is what stops a comparison between `int -> int` and `bool -> bool` from
//! being reported as a disagreement (a *type* error is "could not compare",
//! not "different").

use crate::core_ir::{CoreIR, Literal, Pattern, PrimOp, free_variables};
use std::collections::{HashMap, HashSet};

/// Why a source is outside the fragment. Both variants mean "could not
/// compare" to a caller (`exit 2` in `logos iso-ocaml`); they are distinct so
/// a refusal report can say whether the input was malformed or merely outside
/// the closed fragment.
#[derive(Debug, Clone, PartialEq)]
pub enum OcamlError {
    /// Constructs the fragment deliberately excludes.
    Unsupported(String),
    /// Input that is not OCaml as far as this parser can tell.
    Syntax(String),
}

impl OcamlError {
    pub fn message(&self) -> &str {
        match self {
            OcamlError::Unsupported(m) | OcamlError::Syntax(m) => m,
        }
    }
}

impl std::fmt::Display for OcamlError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{}", self.message())
    }
}

/// The three sorts the bridge admits. The names are the AustralVM spellings
/// so a signature comparison is a string comparison (UL7b.2's A1 discipline:
/// `int` here means the 63-bit native `int` `unfer_ocaml.drv` maps Why3's
/// unbounded `int` to, and `Int64` is its AustralVM counterpart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    Int,
    Bool,
    Float,
}

impl Sort {
    pub fn name(self) -> &'static str {
        match self {
            Sort::Int => "Int64",
            Sort::Bool => "Bool",
            Sort::Float => "Float64",
        }
    }
}

/// A function's declared ports, in order, plus its result. This is what a
/// conversion subject is allowed to disagree about without being *equivalent*:
/// two subjects with different ports are not compared at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub inputs: Vec<Sort>,
    pub result: Sort,
}

impl Signature {
    /// The ordered port names the JSON report prints (`p0`, `p1`, …, `result`).
    pub fn ports(&self) -> Vec<String> {
        let mut ports: Vec<String> = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, sort)| format!("p{i}:{}", sort.name()))
            .collect();
        ports.push(format!("result:{}", self.result.name()));
        ports
    }

    /// Same arity, same input sorts in the same order, same result sort.
    pub fn compatible_with(&self, other: &Signature) -> bool {
        self.inputs == other.inputs && self.result == other.result
    }

    /// The signature in the AustralVM surface spelling, for the audit trail.
    pub fn describe(&self) -> String {
        let inputs: Vec<&str> = self.inputs.iter().map(|s| s.name()).collect();
        format!("({}) -> {}", inputs.join(", "), self.result.name())
    }
}

/// One top-level function of the fragment, already lowered: the curried
/// `CoreIR` term still carries its binders, because a conversion witness has
/// to cover them (the net's `Abs` aux slot is the binder, so a witness that
/// dropped them would compare two open bodies as if they were closed).
#[derive(Debug, Clone)]
pub struct Function {
    pub name: String,
    pub term: CoreIR,
    pub signature: Signature,
}

/// Parse and lower a whole extracted module. Function order is source order;
/// calls may only name an *earlier* function, which is what makes the
/// non-recursive inlining in [`crate::translate::link_functions`] total.
pub fn parse_module(src: &str) -> Result<Vec<Function>, OcamlError> {
    let tokens = lex(src)?;
    let mut p = Parser { tokens, pos: 0 };
    let mut functions: Vec<Function> = Vec::new();
    while !p.at_end() {
        let function = p.parse_function(&functions)?;
        functions.push(function);
    }
    if functions.is_empty() {
        return Err(OcamlError::Syntax(
            "no `let` binding found (the fragment is a sequence of `let` functions)".into(),
        ));
    }
    Ok(functions)
}

/// Parse and lower one function with an explicit port list.
pub fn parse_function(src: &str) -> Result<Function, OcamlError> {
    let functions = parse_module(src)?;
    if functions.len() != 1 {
        return Err(OcamlError::Syntax(format!(
            "expected one function, found {}",
            functions.len()
        )));
    }
    functions
        .into_iter()
        .next()
        .ok_or_else(|| OcamlError::Syntax("no function".into()))
}

// ─────────────────────────────────────────────────────────────────────
// Lexer
// ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    /// A binary/unary operator, kept as its source spelling.
    Op(&'static str),
    Punct(char),
}

impl Tok {
    fn is_ident(&self, word: &str) -> bool {
        matches!(self, Tok::Ident(id) if id == word)
    }
}

fn lex(src: &str) -> Result<Vec<Tok>, OcamlError> {
    let bytes: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        // Nested comments, as OCaml allows.
        if c == '(' && i + 1 < bytes.len() && bytes[i + 1] == '*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == '(' && i + 1 < bytes.len() && bytes[i + 1] == '*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == '*' && i + 1 < bytes.len() && bytes[i + 1] == ')' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(OcamlError::Syntax("unterminated `(* … *)` comment".into()));
            }
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let mut is_float = false;
            if i + 1 < bytes.len() && bytes[i] == '.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let text: String = bytes[start..i].iter().collect();
            if is_float {
                let value: f64 = text
                    .parse()
                    .map_err(|_| OcamlError::Syntax(format!("bad float literal `{text}`")))?;
                out.push(Tok::Float(value));
            } else {
                let value: i64 = text
                    .parse()
                    .map_err(|_| OcamlError::Syntax(format!("bad integer literal `{text}`")))?;
                out.push(Tok::Int(value));
            }
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_alphanumeric() || bytes[i] == '_' || bytes[i] == '\'')
            {
                i += 1;
            }
            out.push(Tok::Ident(bytes[start..i].iter().collect()));
            continue;
        }
        // Two-character operators first, so `<=` never becomes `<` then `=`.
        let two: String = bytes[i..(i + 2).min(bytes.len())].iter().collect();
        let op = match two.as_str() {
            "->" => Some("->"),
            "<=" => Some("<="),
            ">=" => Some(">="),
            "<>" => Some("<>"),
            "&&" => Some("&&"),
            "||" => Some("||"),
            "::" => Some("::"),
            ":=" => Some(":="),
            _ => None,
        };
        if let Some(op) = op {
            out.push(Tok::Op(op));
            i += 2;
            continue;
        }
        match c {
            '(' | ')' | '[' | ']' | ':' | ';' | ',' | '{' | '}' => {
                out.push(Tok::Punct(c));
                i += 1;
            }
            '+' | '-' | '*' | '/' | '=' | '<' | '>' | '|' | '@' | '\\' | '.' | '$' => {
                let op: &'static str = match c {
                    '+' => "+",
                    '-' => "-",
                    '*' => "*",
                    '/' => "/",
                    '=' => "=",
                    '<' => "<",
                    '>' => ">",
                    '|' => "|",
                    '@' => "@",
                    '\\' => "\\",
                    '.' => ".",
                    _ => "$",
                };
                out.push(Tok::Op(op));
                i += 1;
            }
            other => {
                return Err(OcamlError::Unsupported(format!(
                    "character `{other}` is outside the OCaml-DN fragment"
                )));
            }
        }
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────
// Parser + lowering
// ─────────────────────────────────────────────────────────────────────

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

type Env = HashMap<String, Sort>;

impl Parser {
    fn at_end(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<Tok> {
        let tok = self.tokens.get(self.pos).cloned();
        self.pos += 1;
        tok
    }

    fn at_punct(&self, c: char) -> bool {
        matches!(self.peek(), Some(Tok::Punct(p)) if *p == c)
    }

    fn eat_punct(&mut self, c: char) -> bool {
        if self.at_punct(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, c: char) -> Result<(), OcamlError> {
        if self.eat_punct(c) {
            Ok(())
        } else {
            Err(self.syntax(format!("expected `{c}`")))
        }
    }

    fn at_keyword(&self, word: &str) -> bool {
        self.peek().is_some_and(|t| t.is_ident(word))
    }

    fn eat_keyword(&mut self, word: &str) -> bool {
        if self.at_keyword(word) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn syntax(&self, what: String) -> OcamlError {
        let near = self
            .peek()
            .map(|t| format!("{t:?}"))
            .unwrap_or_else(|| "end of input".into());
        OcamlError::Syntax(format!("{what}, found {near}"))
    }

    fn expect_ident(&mut self) -> Result<String, OcamlError> {
        match self.bump() {
            Some(Tok::Ident(name)) => Ok(name),
            _ => {
                self.pos = self.pos.saturating_sub(1);
                Err(self.syntax("expected an identifier".into()))
            }
        }
    }

    fn parse_function(&mut self, earlier: &[Function]) -> Result<Function, OcamlError> {
        if !self.eat_keyword("let") {
            return Err(self.syntax("expected `let`".into()));
        }
        if self.eat_keyword("rec") {
            return Err(OcamlError::Unsupported(
                "`let rec` is unbounded recursion — outside the OCaml-DN fragment (UL7b N13.3)"
                    .into(),
            ));
        }
        let name = self.expect_ident()?;
        let mut inputs = Vec::new();
        let mut params: Vec<(String, Sort)> = Vec::new();
        let mut env: Env = Env::new();
        // Parameter groups are `(x: int)`. A `(` that is not a typed binder is
        // not a parameter list, so it is refused rather than read as a type.
        while self.at_punct('(') {
            self.pos += 1;
            let id = self.expect_ident()?;
            if !self.eat_punct(':') {
                return Err(OcamlError::Unsupported(format!(
                    "parameter `{id}` of `{name}` has no type annotation; the OCaml-DN fragment \
                     cannot check the A1 no-wrap range without it"
                )));
            }
            let sort = self.parse_type()?;
            self.expect_punct(')')?;
            if env.contains_key(&id) {
                return Err(OcamlError::Syntax(format!(
                    "parameter `{id}` is bound twice in `{name}`"
                )));
            }
            env.insert(id.clone(), sort);
            params.push((id, sort));
            inputs.push(sort);
        }
        if !self.eat_punct(':') {
            return Err(OcamlError::Unsupported(format!(
                "`{name}` has no result annotation; the OCaml-DN fragment requires one"
            )));
        }
        let result = self.parse_type()?;
        if !matches!(self.peek(), Some(Tok::Op("="))) {
            return Err(self.syntax(format!("expected `=` in the definition of `{name}`")));
        }
        self.pos += 1;
        // The function's own name is in scope so a self-call is reported as
        // recursion below, not as an unknown identifier; a *later* function's
        // name is not in scope, which is the forward reference the fragment
        // refuses.
        let mut scope: HashSet<String> = earlier.iter().map(|f| f.name.clone()).collect();
        scope.insert(name.clone());
        let body = self.parse_expr(&env, &scope)?;

        // A call to a later function would be a forward reference; the
        // non-recursive inliner has no name for it yet, and two functions
        // calling each other is exactly the cycle N13.3 refuses.
        for called in free_variables(&body) {
            if called == name {
                return Err(OcamlError::Unsupported(format!(
                    "`{name}` calls itself — recursion is outside the OCaml-DN fragment"
                )));
            }
        }

        let mut term = body;
        for (param, _) in params.into_iter().rev() {
            term = CoreIR::Lam(param, Box::new(term));
        }
        // Anything left over at this point is a construct the expression
        // grammar stopped before (`x / y`, `x 1`, …) — refused, never skipped.
        if !self.at_end() && !self.at_keyword("let") {
            return Err(self.syntax(format!("trailing tokens in the definition of `{name}`")));
        }
        check_linear(&term)?;
        Ok(Function {
            name,
            term,
            signature: Signature { inputs, result },
        })
    }

    fn parse_type(&mut self) -> Result<Sort, OcamlError> {
        let sort = if self.eat_punct('(') {
            let inner = self.parse_type()?;
            self.expect_punct(')')?;
            inner
        } else {
            let name = self.expect_ident()?;
            match name.as_str() {
                "int" | "int63" | "int64" => Sort::Int,
                "bool" => Sort::Bool,
                "float" => Sort::Float,
                "unit" => {
                    return Err(OcamlError::Unsupported(
                        "`unit` is not a value sort in the OCaml-DN fragment".into(),
                    ));
                }
                other => {
                    return Err(OcamlError::Unsupported(format!(
                        "type `{other}` is outside the OCaml-DN fragment (int, bool, float only)"
                    )));
                }
            }
        };
        // Postfix type constructors — `int list`, `int option` — are refused by
        // name rather than skipped.
        if let Some(Tok::Ident(word)) = self.peek()
            && matches!(word.as_str(), "list" | "option" | "array" | "ref")
        {
            return Err(OcamlError::Unsupported(format!(
                "`{} {word}` is outside the OCaml-DN fragment: no inductive or mutable carrier",
                sort.name()
            )));
        }
        Ok(sort)
    }

    fn parse_expr(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        if self.at_keyword("if") || self.at_keyword("match") || self.at_keyword("function") {
            return Err(OcamlError::Unsupported(
                "`if`/`match`/`function` is outside the OCaml-DN fragment: the reducer has no \
                 conditional agent, so a branch would be silently dropped"
                    .into(),
            ));
        }
        if self.at_keyword("let") {
            return self.parse_let_in(env, defined);
        }
        if self.at_keyword("fun") {
            return Err(OcamlError::Unsupported(
                "anonymous `fun` is outside the OCaml-DN fragment".into(),
            ));
        }
        let mut left = self.parse_and(env, defined)?;
        while matches!(self.peek(), Some(Tok::Op("||"))) {
            self.pos += 1;
            let right = self.parse_and(env, defined)?;
            require_bool(&left, env, "`||`")?;
            require_bool(&right, env, "`||`")?;
            left = CoreIR::Prim(PrimOp::Or, vec![left, right]);
        }
        Ok(left)
    }

    fn parse_and(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut left = self.parse_compare(env, defined)?;
        while matches!(self.peek(), Some(Tok::Op("&&"))) {
            self.pos += 1;
            let right = self.parse_compare(env, defined)?;
            require_bool(&left, env, "`&&`")?;
            require_bool(&right, env, "`&&`")?;
            left = CoreIR::Prim(PrimOp::And, vec![left, right]);
        }
        Ok(left)
    }

    fn parse_compare(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let left = self.parse_additive(env, defined)?;
        let op = match self.peek() {
            Some(Tok::Op(op)) if matches!(*op, "=" | "<>" | "<" | "<=" | ">" | ">=") => *op,
            _ => return Ok(left),
        };
        self.pos += 1;
        let right = self.parse_additive(env, defined)?;
        require_int(&left, env, op)?;
        require_int(&right, env, op)?;
        Ok(CoreIR::Prim(
            match op {
                "=" => PrimOp::Eq64,
                "<>" => PrimOp::Not,
                "<" => PrimOp::Lt64,
                "<=" => PrimOp::Le64,
                ">" => PrimOp::Gt64,
                _ => PrimOp::Ge64,
            },
            vec![left, right],
        ))
    }

    fn parse_additive(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut left = self.parse_multiplicative(env, defined)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op("+")) => PrimOp::Add64,
                Some(Tok::Op("-")) => PrimOp::Sub64,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_multiplicative(env, defined)?;
            require_int(&left, env, "arithmetic")?;
            require_int(&right, env, "arithmetic")?;
            left = CoreIR::Prim(op, vec![left, right]);
        }
        Ok(left)
    }

    fn parse_multiplicative(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut left = self.parse_unary(env, defined)?;
        loop {
            if matches!(self.peek(), Some(Tok::Op("/"))) {
                return Err(OcamlError::Unsupported(
                    "`/` has no CoreIR primitive (there is no `Div64`); the OCaml-DN fragment \
                     refuses it rather than approximating it"
                        .into(),
                ));
            }
            if !matches!(self.peek(), Some(Tok::Op("*"))) {
                break;
            }
            self.pos += 1;
            let right = self.parse_unary(env, defined)?;
            require_int(&left, env, "`*`")?;
            require_int(&right, env, "`*`")?;
            left = CoreIR::Prim(PrimOp::Mul64, vec![left, right]);
        }
        Ok(left)
    }

    fn parse_unary(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        if self.eat_keyword("not") {
            let arg = self.parse_unary(env, defined)?;
            require_bool(&arg, env, "`not`")?;
            return Ok(CoreIR::Prim(
                PrimOp::Not,
                vec![arg, CoreIR::Lit(Literal::Bool(false))],
            ));
        }
        if matches!(self.peek(), Some(Tok::Op("-"))) {
            self.pos += 1;
            let arg = self.parse_unary(env, defined)?;
            require_int(&arg, env, "unary `-`")?;
            return Ok(CoreIR::Prim(
                PrimOp::Sub64,
                vec![CoreIR::Lit(Literal::Int64(0)), arg],
            ));
        }
        self.parse_application(env, defined)
    }

    fn parse_application(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut term = self.parse_atom(env, defined)?;
        while self.starts_atom() {
            let arg = self.parse_atom(env, defined)?;
            term = CoreIR::App(Box::new(term), Box::new(arg));
        }
        Ok(term)
    }

    fn starts_atom(&self) -> bool {
        match self.peek() {
            // A keyword is never an argument: `let y = x in y` is a binding, not
            // an application of `x` to `in`.
            Some(Tok::Ident(word)) => !is_keyword(word),
            Some(Tok::Int(_)) | Some(Tok::Float(_)) => true,
            Some(Tok::Punct('(')) => true,
            _ => false,
        }
    }

    fn parse_atom(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        match self.bump() {
            Some(Tok::Int(n)) => Ok(CoreIR::Lit(Literal::Int64(n))),
            Some(Tok::Float(x)) => Ok(CoreIR::Lit(Literal::F64(x))),
            Some(Tok::Punct('(')) => {
                // `()` is the unit value; the fragment has no unit sort.
                if self.eat_punct(')') {
                    return Err(OcamlError::Unsupported(
                        "`()` has no value sort in the OCaml-DN fragment".into(),
                    ));
                }
                let inner = self.parse_expr(env, defined)?;
                self.expect_punct(')')?;
                Ok(inner)
            }
            Some(Tok::Punct('[')) => {
                // `[]` is Nil; anything else is a list literal, which needs the
                // carrier the fragment does not have.
                if self.eat_punct(']') {
                    return Err(OcamlError::Unsupported(
                        "the list carrier is not in the OCaml-DN fragment yet".into(),
                    ));
                }
                Err(OcamlError::Unsupported(
                    "list literals are outside the OCaml-DN fragment".into(),
                ))
            }
            Some(Tok::Ident(name)) => {
                if name == "true" {
                    return Ok(CoreIR::Lit(Literal::Bool(true)));
                }
                if name == "false" {
                    return Ok(CoreIR::Lit(Literal::Bool(false)));
                }
                if is_keyword(&name) {
                    return Err(OcamlError::Unsupported(format!(
                        "`{name}` is outside the OCaml-DN fragment"
                    )));
                }
                if defined.contains(&name) || env.contains_key(&name) {
                    return Ok(CoreIR::Var(name));
                }
                // An unbound name would become a symbolic `Entity`, which is
                // how an *unknown* is represented — not how a typo should be.
                Err(OcamlError::Syntax(format!(
                    "`{name}` is not a parameter, a local binding, or an earlier function"
                )))
            }
            Some(Tok::Op(op)) if op == "::" || op == "@" => Err(OcamlError::Unsupported(format!(
                "`{op}` needs the list carrier, which is outside the OCaml-DN fragment"
            ))),
            other => {
                self.pos = self.pos.saturating_sub(1);
                Err(self.syntax(format!("expected an expression, found {other:?}")))
            }
        }
    }

    fn parse_let_in(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        self.pos += 1; // `let`
        if self.eat_keyword("rec") {
            return Err(OcamlError::Unsupported(
                "`let rec … in` is recursion — outside the OCaml-DN fragment".into(),
            ));
        }
        let id = self.expect_ident()?;
        let mut local = env.clone();
        if self.eat_punct(':') {
            local.insert(id.clone(), self.parse_type()?);
        }
        if !matches!(self.peek(), Some(Tok::Op("="))) {
            return Err(self.syntax("expected `=` after a `let … in` binder".into()));
        }
        self.pos += 1;
        let value = self.parse_expr(&local, defined)?;
        local.insert(id.clone(), sort_of(&value, env).ok_or_else(|| {
            OcamlError::Unsupported(format!("cannot give `{id}` a sort in the OCaml-DN fragment"))
        })?);
        if !self.eat_keyword("in") {
            return Err(self.syntax("expected `in` after a `let … in` binding".into()));
        }
        let body = self.parse_expr(&local, defined)?;
        Ok(CoreIR::Let(id, Box::new(value), Box::new(body)))
    }
}

/// Reserved words of the surrounding OCaml grammar. They are not plausible
/// values here, so reading one as an argument would turn a syntax error into
/// a symbolic unknown — the one mistake the bridge must not make.
fn is_keyword(word: &str) -> bool {
    matches!(
        word,
        "let"
            | "in"
            | "rec"
            | "if"
            | "then"
            | "else"
            | "match"
            | "with"
            | "fun"
            | "function"
            | "try"
            | "raise"
            | "ref"
            | "assert"
            | "do"
            | "done"
            | "end"
    )
}

/// The sort a term denotes, when the fragment can tell. Only binders and
/// literals are annotated, so anything else is `None` and its caller refuses.
fn sort_of(term: &CoreIR, env: &Env) -> Option<Sort> {
    match term {
        CoreIR::Lit(Literal::Int64(_)) => Some(Sort::Int),
        CoreIR::Lit(Literal::Bool(_)) => Some(Sort::Bool),
        CoreIR::Lit(Literal::F64(_)) => Some(Sort::Float),
        CoreIR::Var(name) => env.get(name).copied(),
        CoreIR::Prim(op, _) => match op {
            PrimOp::Add64 | PrimOp::Sub64 | PrimOp::Mul64 => Some(Sort::Int),
            PrimOp::Eq64
            | PrimOp::Lt64
            | PrimOp::Le64
            | PrimOp::Gt64
            | PrimOp::Ge64
            | PrimOp::And
            | PrimOp::Or
            | PrimOp::Not => Some(Sort::Bool),
            _ => None,
        },
        _ => None,
    }
}

fn require_int(term: &CoreIR, env: &Env, what: &str) -> Result<(), OcamlError> {
    match sort_of(term, env) {
        Some(Sort::Int) => Ok(()),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} on {} — the OCaml-DN fragment has int arithmetic only",
            other.name()
        ))),
        None => Err(OcamlError::Unsupported(format!(
            "cannot type the operand of {what}"
        ))),
    }
}

fn require_bool(term: &CoreIR, env: &Env, what: &str) -> Result<(), OcamlError> {
    match sort_of(term, env) {
        Some(Sort::Bool) => Ok(()),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} on {} — it is a bool connective",
            other.name()
        ))),
        None => Err(OcamlError::Unsupported(format!(
            "cannot type the operand of {what}"
        ))),
    }
}

/// A net has one wire per binder, so a binder used twice would put two edges
/// on one principal port. The Austral side spells duplication `clone`; the
/// OCaml side has no spelling for it here, so it is refused with the count.
fn check_linear(term: &CoreIR) -> Result<(), OcamlError> {
    match term {
        CoreIR::Lam(id, body) | CoreIR::Let(id, _, body) => {
            let uses = occurrences(body, id);
            if uses != 1 {
                return Err(OcamlError::Unsupported(format!(
                    "`{id}` is used {uses} time(s); the OCaml-DN fragment is linear (nets have \
                     one wire per binder, and Austral spells duplication `clone`)"
                )));
            }
        }
        _ => {}
    }
    match term {
        CoreIR::Lam(_, body) | CoreIR::Drop(_, body) => check_linear(body),
        CoreIR::Let(_, value, body) => {
            check_linear(value)?;
            check_linear(body)
        }
        CoreIR::Con(_, args) | CoreIR::Prim(_, args) => {
            for a in args {
                check_linear(a)?;
            }
            Ok(())
        }
        CoreIR::App(f, a) => {
            check_linear(f)?;
            check_linear(a)
        }
        CoreIR::Match(s, arms) => {
            check_linear(s)?;
            for (Pattern::Tag(_, _), body) in arms {
                check_linear(body)?;
            }
            Ok(())
        }
        CoreIR::Fold(f, i, l) => {
            check_linear(f)?;
            check_linear(i)?;
            check_linear(l)
        }
        CoreIR::Clone(_, _, _, body) => check_linear(body),
        CoreIR::Var(_) | CoreIR::Lit(_) => Ok(()),
    }
}

fn occurrences(term: &CoreIR, name: &str) -> usize {
    match term {
        CoreIR::Var(n) => usize::from(n == name),
        CoreIR::Lit(_) => 0,
        CoreIR::Con(_, args) | CoreIR::Prim(_, args) => {
            args.iter().map(|a| occurrences(a, name)).sum()
        }
        CoreIR::App(f, a) => occurrences(f, name) + occurrences(a, name),
        CoreIR::Lam(id, body) => {
            if id == name {
                0
            } else {
                occurrences(body, name)
            }
        }
        CoreIR::Let(id, value, body) => {
            let value = occurrences(value, name);
            if id == name {
                value
            } else {
                value + occurrences(body, name)
            }
        }
        CoreIR::Match(s, arms) => {
            occurrences(s, name)
                + arms
                    .iter()
                    .map(|(Pattern::Tag(_, binders), body)| {
                        if binders.iter().any(|b| b == name) {
                            0
                        } else {
                            occurrences(body, name)
                        }
                    })
                    .sum::<usize>()
        }
        CoreIR::Fold(f, i, l) => occurrences(f, name) + occurrences(i, name) + occurrences(l, name),
        CoreIR::Clone(orig, a, b, body) => {
            let mut n = if orig == name { 1 } else { 0 };
            n += usize::from(a == name) + usize::from(b == name);
            if !body_uses(body, name) {
                n
            } else {
                n + occurrences(body, name)
            }
        }
        CoreIR::Drop(id, body) => usize::from(id == name) + occurrences(body, name),
    }
}

fn body_uses(term: &CoreIR, name: &str) -> bool {
    occurrences(term, name) > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_two_parameter_function_lowers_to_a_curried_lambda() {
        let f = parse_function("let add (x: int) (y: int) : int = x + y").unwrap();
        assert_eq!(f.name, "add");
        assert_eq!(
            f.signature,
            Signature {
                inputs: vec![Sort::Int, Sort::Int],
                result: Sort::Int
            }
        );
        let CoreIR::Lam(x, body) = &f.term else {
            panic!("a parameter group is a lambda");
        };
        assert_eq!(x, "x");
        let CoreIR::Lam(y, body) = body.as_ref() else {
            panic!("the second parameter is the second lambda");
        };
        assert_eq!(y, "y");
        assert_eq!(
            body.as_ref(),
            &CoreIR::Prim(
                PrimOp::Add64,
                vec![CoreIR::Var("x".into()), CoreIR::Var("y".into())]
            )
        );
    }

    #[test]
    fn recursion_is_refused_by_name() {
        let err = parse_function("let rec f (x: int) : int = f x").unwrap_err();
        assert!(
            matches!(&err, OcamlError::Unsupported(m) if m.contains("recursion")),
            "{err}"
        );
    }

    #[test]
    fn a_self_call_is_refused_even_without_let_rec() {
        let err = parse_function("let f (x: int) : int = f x").unwrap_err();
        assert!(err.message().contains("calls itself"), "{err}");
    }

    #[test]
    fn branch_and_list_forms_are_refused_rather_than_dropped() {
        for (src, needle) in [
            ("let f (x: int) : int = if x then 1 else 0", "if"),
            ("let f (x: (int) list) : bool = true", "list"),
            ("let f (x: int) : int = [1; 2]", "list literal"),
            ("let f (x: float) : float = x + x", "Float64"),
            ("let f (x: int) : int = x / x", "Div64"),
            ("let f (x: string) : int = 1", "string"),
        ] {
            let err = parse_function(src).unwrap_err();
            assert!(
                err.message().contains(needle) || err.message().contains("fragment"),
                "{src}: {err}"
            );
        }
    }

    #[test]
    fn a_duplicated_binder_is_refused_with_its_count() {
        let err = parse_function("let f (x: int) : int = x * x").unwrap_err();
        assert!(err.message().contains("used 2 time(s)"), "{err}");
    }

    #[test]
    fn a_let_binding_is_a_let_node_and_must_stay_linear() {
        let f = parse_function("let f (x: int) : int = let y = x + 1 in y * 2").unwrap();
        let CoreIR::Lam(_, body) = &f.term else {
            panic!("lambda expected");
        };
        assert!(matches!(body.as_ref(), CoreIR::Let(id, _, _) if id == "y"));
        assert!(parse_function("let f (x: int) : int = let y = x in x").is_err());
    }

    #[test]
    fn comments_are_skipped_and_a_module_keeps_source_order() {
        let src = "(* header *)\n\
                   let one : int = 1\n\
                   let add (x: int) (y: int) : int = x + y";
        let functions = parse_module(src).unwrap();
        assert_eq!(
            functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["one", "add"]
        );
        assert_eq!(functions[0].signature.ports(), ["result:Int64"]);
    }

    #[test]
    fn signatures_compare_ports_in_order() {
        let a = Signature {
            inputs: vec![Sort::Int, Sort::Bool],
            result: Sort::Int,
        };
        let b = a.clone();
        assert!(a.compatible_with(&b));
        let swapped = Signature {
            inputs: vec![Sort::Bool, Sort::Int],
            result: Sort::Int,
        };
        assert!(!a.compatible_with(&swapped));
        assert_eq!(a.ports(), ["p0:Int64", "p1:Bool", "result:Int64"]);
    }
}
