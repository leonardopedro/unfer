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
//!   • `int`, `bool` and `float` values, with `int`/`int64` and `float`
//!     arithmetic. An operator's family is its operands' sort (so `+` on two
//!     Float64 operands is `AddF64`), which is the Austral half's own rule, so
//!     the same program is the same `PrimOp` on both sides. Mixing Int64 and
//!     Float64 is refused: the fragment does not coerce;
//!   • application by juxtaposition, `let … in`, `+ - * /`, `= <> < <= > >=`,
//!     `&& || not`, and `-` as unary minus; `+.` `-.` `*.` `/.` are accepted as
//!     the OCaml spellings of the same four operators when the operands are
//!     Float64 (the subject is `why3 extract`'s output, which writes `*.`);
//!   • the `int list` carrier: `[]`, `[a; b]`, `h :: t` and the `int list`
//!     type. Both tags are the `CoreIR` list tags (NIL_TAG/CONS_TAG), so the
//!     OCaml `[]`/`::` and the Austral `Tag` spine are the same term;
//!   • **declared finite-tag types** — `type t = { a: int; b: bool }` (a
//!     record) and `type t = A | B of int | C of int * bool` (a variant).
//!     Tags are the constructors' declaration order, and a record is the
//!     single-constructor case, so the net has one mechanism (`Match`) and not
//!     two. A record projection `x.a` is a one-arm `Match` that keeps the
//!     selected field and drops the rest (a `_` binder the compiler wires to
//!     an `Era`); `match x with A -> … | B n -> …` is the multi-arm one and is
//!     required to cover the type's constructors exactly once. Polymorphic
//!     parameters, mutually recursive types and self-referential fields are
//!     refused: the tag set has to be finite for either side to enumerate it;
//!   • **bounded folds** — `let rec f … = match l with [] -> seed | h :: t ->
//!     step`, where `l` is the single `int list` parameter and `step` contains
//!     exactly one call `f a₁ … t … aₙ` whose arguments are the parameters in
//!     order. That is lowered to `CoreIR::Fold(λh.λacc.step[acc], seed, l)`,
//!     which is the reducer's own right fold over `Nil`/`Cons`: the recursion
//!     depth is the list's length, so it terminates on every finite list. It
//!     is *not* general recursion — the reduction says
//!     `Fold f i (Cons h t) → f h (Fold f i t)`, so the swapped/duplicated
//!     shapes below are refused;
//!   • **module-level constants** — `let max : int = 262144`. The definition is
//!     a nullary term and every read of the name is inlined at link time, so
//!     the two sides agree on the wire (the literal) without a constant table
//!     and without the front end having to invent a global cell;
//!   • **`begin … end`** — Why3's extraction wraps a branch that needs
//!     grouping in it. It is the grouping `( … )` already gives, so it lowers
//!     to the same term; a `;` inside is still refused, not read as a
//!     sequence;
//!   • **sharing** — OCaml may read a binder more than once, where a net has
//!     one wire per binder. The front end inserts the duplicator for it: the
//!     second and later reads get fresh names fed by nested `CoreIR::Clone`
//!     agents, placed as deep as the uses allow (inside a following `Lam`/`Let`
//!     chain), which is exactly where the Austral side's `clone …;` statement
//!     sits. It is the same agent on both sides, so a duplicated value still
//!     compares net-for-net instead of being a second, weaker mechanism.
//!     Several binders of one function may each be read more than once: an
//!     enclosing binder's copies are renamed *through* an already inserted
//!     `Clone`, so each binder gets its own duplicator and a function with two
//!     twice-read parameters lowers instead of being refused.
//!
//! Refused, with the reason in the error: any `let rec` that is not the fold
//! shape above (non-list recursion, two recursive calls, a recursive call with
//! permuted arguments, mutual recursion), a `match` that is not exhaustive, a
//! `match` that would bind one field twice, a binder nothing reads, a
//! `fun`/`function`/`[| … |]`, `Z.t`/`string`/`Obj`, `bool list`/`float list`/
//! nested lists, a type that was not declared earlier, module-level `;;` value
//! declarations, mutation (`:=`, `ref`), exceptions, `float`/`string`
//! comparisons beyond the six above, and any conversion between Int64 and
//! Float64 (`float_of_int`, `Int64.to_float`).
//!
//! The by-product of the closed fragment is a `Signature`: the declared
//! parameter types in order and the result type. [`Signature::compatible_with`]
//! is what stops a comparison between `int -> int` and `bool -> bool` from
//! being reported as a disagreement (a *type* error is "could not compare",
//! not "different").

use crate::core_ir::{
    CONS_TAG, CoreIR, Id, Literal, NIL_TAG, Pattern, PrimOp, TagId, free_variables,
};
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

/// The sorts the bridge admits. The names are the AustralVM spellings so a
/// signature comparison is a string comparison (UL7b.2's A1 discipline: `int`
/// here means the 63-bit native `int` `unfer_ocaml.drv` maps Why3's unbounded
/// `int` to, and `Int64` is its AustralVM counterpart).
///
/// `IntList` is the one built-in inductive carrier: `[Int64]` is how an
/// AustralVM declaration spells the list whose `Tag` spine `[]`/`::` lowers
/// to. `Adt` is a type the module *declares* (`type …`); its name is carried
/// verbatim so the port check compares the two sides' spelling of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sort {
    Int,
    Bool,
    Float,
    IntList,
    /// A type declared by the module. Its constructors, tags and fields are in
    /// the [`Types`] table — the sort is only the name.
    Adt(String),
}

impl Sort {
    pub fn name(&self) -> &str {
        match self {
            Sort::Int => "Int64",
            Sort::Bool => "Bool",
            Sort::Float => "Float64",
            Sort::IntList => "[Int64]",
            Sort::Adt(name) => name,
        }
    }
}

/// One field of a constructor. Records name their fields (that is what a
/// projection `x.field` selects); a variant's fields are positional and their
/// names are `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub name: Option<String>,
    pub sort: Sort,
}

/// One constructor of a declared type. `tag` is its index in the declaration,
/// which is the number the net's `Match`/`Con` agents carry: the two sides of
/// a comparison agree on it because the fixture pins the same order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constructor {
    pub name: String,
    pub tag: TagId,
    pub fields: Vec<Field>,
}

/// A `type` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeDecl {
    pub name: String,
    /// Tag order is declaration order. A record (`type r = { … }`) is the
    /// single-constructor case with named fields, so a projection is a
    /// one-arm `Match` and nothing else.
    pub constructors: Vec<Constructor>,
}

impl TypeDecl {
    pub fn is_record(&self) -> bool {
        self.constructors.len() == 1
            && self.constructors[0].fields.iter().all(|f| f.name.is_some())
    }
}

/// The module's declared types, by name.
pub type Types = HashMap<String, TypeDecl>;

/// Tags are handed out per declaration (0, 1, …). The net compares tags
/// within one `Match`, whose scrutinee's type the fronts have already agreed
/// on, so two unrelated types may both use tag 0.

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
    let (functions, skipped) = parse_module_inner(src, false)?;
    if let Some(skipped) = skipped.into_iter().next() {
        // The strict pass never skips; this is unreachable and kept as a
        // guard rather than an assumption.
        return Err(OcamlError::Unsupported(skipped.reason));
    }
    Ok(functions)
}

/// A top-level definition that could not be lowered, with the reason.
///
/// The recovering parse exists because a `why3 extract` module is a *file*,
/// not a subject: `authorize_gate.ml` contains `gate_verdict`, whose `if` has
/// no net agent, while the entry under comparison is `authorize`. Nothing is
/// dropped silently — a skipped definition is **not in scope** for the rest of
/// the module, so any call to it is refused by name ([`parse_atom`]'s "not a
/// parameter, a local binding, or an earlier function"); only definitions that
/// nothing calls can be skipped, and they are reported with this reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    pub name: Option<String>,
    pub reason: String,
}

/// Parse a module, recovering at the next top-level `let` after a definition
/// the fragment cannot lower. The strict [`parse_module`] is the same loop with
/// recovery disabled.
pub fn parse_module_recovering(src: &str) -> Result<(Vec<Function>, Vec<Skipped>), OcamlError> {
    parse_module_inner(src, true)
}

fn parse_module_inner(
    src: &str,
    recover: bool,
) -> Result<(Vec<Function>, Vec<Skipped>), OcamlError> {
    let tokens = lex(src)?;
    let mut p = Parser {
        tokens,
        pos: 0,
        types: Types::new(),
    };
    let mut functions: Vec<Function> = Vec::new();
    let mut skipped: Vec<Skipped> = Vec::new();
    while !p.at_end() {
        let start = p.pos;
        // A `type` declaration is module structure, not a subject: a module
        // that declares types and then functions is one file, and the
        // functions are what a comparison picks up. A malformed declaration is
        // reported directly rather than skipped — every later function would
        // fail on the same missing type, and a cascade of skips hides the one
        // line that is wrong.
        if p.at_keyword("type") {
            let decl = p.parse_type_decl()?;
            if p.types.insert(decl.name.clone(), decl).is_some() {
                return Err(OcamlError::Syntax(
                    "a `type` is declared twice in this module".into(),
                ));
            }
            continue;
        }
        match p.parse_function(&functions) {
            Ok(function) => functions.push(function),
            Err(err) if !recover => return Err(err),
            Err(err) => {
                let name = p.definition_name(start);
                // `start + 1` so a failure at the `let` itself still moves.
                let mut next = start + 1;
                while next < p.tokens.len() && !p.tokens[next].is_ident("let") {
                    next += 1;
                }
                p.pos = next;
                skipped.push(Skipped {
                    name,
                    reason: err.message().to_string(),
                });
            }
        }
    }
    if functions.is_empty() && skipped.is_empty() {
        return Err(OcamlError::Syntax(
            "no `let` binding found (the fragment is a sequence of `let` functions)".into(),
        ));
    }
    Ok((functions, skipped))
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
            // The OCaml spellings of the Float64 operators. Which family an
            // operator lands in is decided by its operands' sorts, not by the
            // dot, so `*.` on Int64 operands is refused like any other
            // mixed-typing; keeping the token distinct is what lets the
            // subject be `why3 extract`'s text rather than a rewrite of it.
            "+." => Some("+."),
            "-." => Some("-."),
            "*." => Some("*."),
            "/." => Some("/."),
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
    /// The types declared *before* the current position. A function can only
    /// name a type its module declared earlier, which is the same total order
    /// the function inliner relies on.
    types: Types,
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

    /// `|` lexes as an operator, not as punctuation, so the match arms take
    /// it through these two.
    fn at_bar(&self) -> bool {
        matches!(self.peek(), Some(Tok::Op("|")))
    }

    fn eat_bar(&mut self) -> bool {
        if self.at_bar() {
            self.pos += 1;
            true
        } else {
            false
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

    /// The name of the definition starting at `start`, for a skip report.
    fn definition_name(&self, start: usize) -> Option<String> {
        let mut i = start;
        if !self.tokens.get(i).is_some_and(|t| t.is_ident("let")) {
            return None;
        }
        i += 1;
        if self.tokens.get(i).is_some_and(|t| t.is_ident("rec")) {
            i += 1;
        }
        match self.tokens.get(i) {
            Some(Tok::Ident(name)) if !is_keyword(name) => Some(name.clone()),
            _ => None,
        }
    }

    /// `type t = { a: int; b: int }` or `type t = A | B of int | C of int * bool`.
    ///
    /// Tags are the constructors' indices in declaration order, and a record
    /// is the single-constructor type whose fields are named — so a projection
    /// `x.a` is a one-arm match on tag 0 and a variant is a multi-arm one, with
    /// no second mechanism. Parameters are refused: a type variable would make
    /// the tag set infinite, which is exactly what the net cannot encode.
    fn parse_type_decl(&mut self) -> Result<TypeDecl, OcamlError> {
        self.pos += 1; // `type`
        if matches!(self.peek(), Some(Tok::Ident(word)) if word.starts_with('\'')) {
            return Err(OcamlError::Unsupported(
                "a polymorphic `type` parameter is outside the OCaml-DN fragment: the tag set \
                 has to be finite"
                    .into(),
            ));
        }
        let name = self.expect_ident()?;
        if self.at_keyword("and") {
            return Err(OcamlError::Unsupported(format!(
                "`type {name} … and …` is a mutually recursive type group; the OCaml-DN fragment \
                 declares finite, non-recursive types one at a time"
            )));
        }
        if !matches!(self.peek(), Some(Tok::Op("="))) {
            return Err(self.syntax(format!("expected `=` in the declaration of `{name}`")));
        }
        self.pos += 1;
        if self.at_punct('{') {
            self.pos += 1;
            let mut fields: Vec<Field> = Vec::new();
            if !self.eat_punct('}') {
                loop {
                    let field = self.expect_ident()?;
                    self.expect_punct(':')?;
                    let sort = self.parse_type()?;
                    if fields.iter().any(|f| f.name.as_deref() == Some(field.as_str())) {
                        return Err(OcamlError::Syntax(format!(
                            "`{name}` declares the field `{field}` twice"
                        )));
                    }
                    fields.push(Field {
                        name: Some(field),
                        sort,
                    });
                    if self.eat_punct(';') {
                        if self.eat_punct('}') {
                            break;
                        }
                        continue;
                    }
                    self.expect_punct('}')?;
                    break;
                }
            }
            if fields.is_empty() {
                return Err(OcamlError::Unsupported(format!(
                    "`type {name} = {{}}` has no field, so its projection has nothing to select"
                )));
            }
            return Ok(TypeDecl {
                name,
                constructors: vec![Constructor {
                    name: String::new(),
                    tag: 0,
                    fields,
                }],
            });
        }
        let mut constructors: Vec<Constructor> = Vec::new();
        // OCaml allows the first constructor to be written `| A | B`.
        let _ = self.eat_bar();
        loop {
            let mut name_of = self.expect_ident()?;
            // `exception`-style capitalisation is not checked; a lowercase
            // constructor would still be a tag, and the OCaml compiler is the
            // one that rejects it upstream.
            let mut fields: Vec<Field> = Vec::new();
            if self.eat_keyword("of") {
                loop {
                    let sort = self.parse_type()?;
                    fields.push(Field { name: None, sort });
                    if matches!(self.peek(), Some(Tok::Op("*"))) {
                        self.pos += 1;
                        continue;
                    }
                    break;
                }
            }
            if constructors.iter().any(|c| c.name == name_of) {
                return Err(OcamlError::Syntax(format!(
                    "`{name_of}` is a constructor of `{name}` twice"
                )));
            }
            let tag = TagId::try_from(constructors.len())
                .map_err(|_| OcamlError::Unsupported(format!("`{name}` has too many constructors")))?;
            constructors.push(Constructor {
                name: std::mem::take(&mut name_of),
                tag,
                fields,
            });
            if !self.eat_bar() {
                break;
            }
        }
        Ok(TypeDecl { name, constructors })
    }

    fn parse_function(&mut self, earlier: &[Function]) -> Result<Function, OcamlError> {
        if !self.eat_keyword("let") {
            return Err(self.syntax("expected `let`".into()));
        }
        let is_rec = self.eat_keyword("rec");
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
            env.insert(id.clone(), sort.clone());
            params.push((id, sort.clone()));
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
        let body = if is_rec {
            self.parse_bounded_fold(&name, &params, &env, &scope)?
        } else {
            let body = self.parse_expr(&env, &scope)?;
            // A call to a later function would be a forward reference; the
            // non-recursive inliner has no name for it yet, and two functions
            // calling each other is exactly the cycle N13.3 refuses.
            for called in free_variables(&body) {
                if called == name {
                    return Err(OcamlError::Unsupported(format!(
                        "`{name}` calls itself — recursion is outside the OCaml-DN fragment; \
                         `let rec` is accepted only as a bounded fold over an `int list`"
                    )));
                }
            }
            body
        };

        let mut term = body;
        for (param, _) in params.into_iter().rev() {
            term = CoreIR::Lam(param, Box::new(term));
        }
        // Anything left over at this point is a construct the expression
        // grammar stopped before (`x / y`, `x 1`, …) — refused, never skipped.
        // A following `let` or `type` is the next top-level item, not a tail.
        if !self.at_end() && !self.at_keyword("let") && !self.at_keyword("type") {
            return Err(self.syntax(format!("trailing tokens in the definition of `{name}`")));
        }
        let mut fresh = 0usize;
        let term = share(term, &mut fresh);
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
                    if !self.types.contains_key(other) {
                        return Err(OcamlError::Unsupported(format!(
                            "type `{other}` is not declared before this point; the OCaml-DN \
                             fragment resolves a named type only through an earlier `type` \
                             declaration (built-ins: int, bool, float, int list)"
                        )));
                    }
                    Sort::Adt(other.to_string())
                }
            }
        };
        // Postfix type constructors. `int list` is the one carrier the
        // fragment has; every other one is refused by name rather than
        // skipped.
        if let Some(Tok::Ident(word)) = self.peek() {
            if word == "list" {
                if sort != Sort::Int {
                    return Err(OcamlError::Unsupported(format!(
                        "`{} list` is outside the OCaml-DN fragment: the only inductive \
                         carrier is `int list` (one wire sort, one tag pair)",
                        sort.name()
                    )));
                }
                self.pos += 1;
                if let Some(Tok::Ident(next)) = self.peek()
                    && matches!(next.as_str(), "list" | "option" | "array" | "ref")
                {
                    return Err(OcamlError::Unsupported(format!(
                        "`int list {next}` is outside the OCaml-DN fragment: the carrier does \
                         not nest"
                    )));
                }
                return Ok(Sort::IntList);
            }
            if matches!(word.as_str(), "option" | "array" | "ref") {
                return Err(OcamlError::Unsupported(format!(
                    "`{} {word}` is outside the OCaml-DN fragment: no inductive or mutable carrier",
                    sort.name()
                )));
            }
        }
        Ok(sort)
    }

    fn parse_expr(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        if self.at_keyword("if") {
            return self.parse_if(env, defined);
        }
        if self.at_keyword("match") {
            return self.parse_match(env, defined);
        }
        if self.at_keyword("function") {
            return Err(OcamlError::Unsupported(
                "`function` is outside the OCaml-DN fragment: write the arms as `match x with …` \
                 so the scrutinee (and therefore its tag set) is named"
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
        let left = self.parse_cons(env, defined)?;
        let op = match self.peek() {
            Some(Tok::Op(op)) if matches!(*op, "=" | "<>" | "<" | "<=" | ">" | ">=") => *op,
            _ => return Ok(left),
        };
        self.pos += 1;
        let right = self.parse_cons(env, defined)?;
        let float = numeric_family(&left, &right, env, op)?;
        // `<>` is the negation of the equality, and `Not` takes a second
        // argument on this transport (the Austral half writes `not e` the same
        // way), so the whole comparison is the operand rather than half of it.
        if op == "<>" {
            let eq = CoreIR::Prim(
                if float { PrimOp::EqF64 } else { PrimOp::Eq64 },
                vec![left, right],
            );
            return Ok(CoreIR::Prim(
                PrimOp::Not,
                vec![eq, CoreIR::Lit(Literal::Bool(false))],
            ));
        }
        Ok(CoreIR::Prim(
            match (op, float) {
                ("=", false) => PrimOp::Eq64,
                ("=", true) => PrimOp::EqF64,
                ("<", false) => PrimOp::Lt64,
                ("<", true) => PrimOp::LtF64,
                ("<=", false) => PrimOp::Le64,
                ("<=", true) => PrimOp::LeF64,
                (">", false) => PrimOp::Gt64,
                (">", true) => PrimOp::GtF64,
                (_, false) => PrimOp::Ge64,
                (_, true) => PrimOp::GeF64,
            },
            vec![left, right],
        ))
    }

    /// `h :: t`, right-associative and tighter than comparison, as in OCaml.
    /// Both tags are the `CoreIR` list tags, which is what makes the OCaml
    /// spine and an Austral `Tag` spine one term.
    fn parse_cons(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let head = self.parse_additive(env, defined)?;
        if matches!(self.peek(), Some(Tok::Op("@"))) {
            return Err(OcamlError::Unsupported(
                "`@` stays outside the OCaml-DN fragment: it concatenates two lists instead of \
                 consuming one, so it is not a bounded fold"
                    .into(),
            ));
        }
        if !matches!(self.peek(), Some(Tok::Op("::"))) {
            return Ok(head);
        }
        self.pos += 1;
        let tail = self.parse_cons(env, defined)?;
        require_int(&head, env, "the head of `::`")?;
        require_int_list(&tail, env, "the tail of `::`")?;
        Ok(CoreIR::Con(CONS_TAG, vec![head, tail]))
    }

    fn parse_additive(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut left = self.parse_multiplicative(env, defined)?;
        loop {
            let add = match self.peek() {
                Some(Tok::Op("+")) | Some(Tok::Op("+.")) => true,
                Some(Tok::Op("-")) | Some(Tok::Op("-.")) => false,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_multiplicative(env, defined)?;
            let float = numeric_family(&left, &right, env, "arithmetic")?;
            let op = match (add, float) {
                (true, false) => PrimOp::Add64,
                (true, true) => PrimOp::AddF64,
                (false, false) => PrimOp::Sub64,
                (false, true) => PrimOp::SubF64,
            };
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
            let multiply = match self.peek() {
                Some(Tok::Op("*")) | Some(Tok::Op("*.")) => true,
                Some(Tok::Op("/")) | Some(Tok::Op("/.")) => false,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_unary(env, defined)?;
            let float = numeric_family(&left, &right, env, if multiply { "`*`" } else { "`/`" })?;
            if !multiply && !float {
                return Err(OcamlError::Unsupported(
                    "`/` has no Int64 CoreIR primitive (there is no `Div64`); the OCaml-DN \
                     fragment refuses integer division rather than approximating it — only \
                     Float64 `/` is admitted"
                        .into(),
                ));
            }
            let op = match (multiply, float) {
                (true, false) => PrimOp::Mul64,
                (true, true) => PrimOp::MulF64,
                (false, _) => PrimOp::DivF64,
            };
            left = CoreIR::Prim(op, vec![left, right]);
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
            let float = numeric_sort(&arg, env, "unary `-`")? == Some(Sort::Float);
            let (op, zero) = if float {
                (PrimOp::SubF64, Literal::F64(0.0))
            } else {
                (PrimOp::Sub64, Literal::Int64(0))
            };
            return Ok(CoreIR::Prim(op, vec![CoreIR::Lit(zero), arg]));
        }
        self.parse_application(env, defined)
    }

    fn parse_application(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        let mut term = self.parse_atom(env, defined)?;
        loop {
            // Field access binds tighter than application, as in OCaml:
            // `f b.offset` is `f (b.offset)`.
            if matches!(self.peek(), Some(Tok::Op("."))) {
                self.pos += 1;
                let field = self.expect_ident()?;
                term = self.project(term, &field, env)?;
                continue;
            }
            if !self.starts_atom() {
                break;
            }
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
                // `[]` is Nil and `[a; b; c]` is the Cons spine of the same
                // carrier, so both reduce against the same tags an Austral
                // `Tag 100`/`Tag 101` module does.
                let mut elements: Vec<CoreIR> = Vec::new();
                if !self.eat_punct(']') {
                    loop {
                        let element = self.parse_expr(env, defined)?;
                        require_int(&element, env, "a list element")?;
                        elements.push(element);
                        if self.eat_punct(';') {
                            if self.eat_punct(']') {
                                break;
                            }
                            continue;
                        }
                        self.expect_punct(']')?;
                        break;
                    }
                }
                let mut list = CoreIR::Con(NIL_TAG, Vec::new());
                for element in elements.into_iter().rev() {
                    list = CoreIR::Con(CONS_TAG, vec![element, list]);
                }
                Ok(list)
            }
            Some(Tok::Ident(name)) => {
                if name == "begin" {
                    // Why3's extraction wraps a branch that needs grouping in
                    // `begin … end`. It is the grouping this fragment already
                    // has as parentheses, written the way the extractor writes
                    // it, so it lowers to the same term — and a `;` inside it
                    // is still not a sequence, which is what the `end`
                    // expectation below refuses.
                    let inner = self.parse_expr(env, defined)?;
                    return match self.bump() {
                        Some(Tok::Ident(word)) if word == "end" => Ok(inner),
                        other => Err(self.syntax(format!(
                            "`begin` is only grouping in the OCaml-DN fragment: it has to be closed by `end` and hold a single expression, found {other:?}"
                        ))),
                    };
                }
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
            Some(Tok::Op(op)) if op == "@" => Err(OcamlError::Unsupported(format!(
                "`{op}` stays outside the OCaml-DN fragment: it concatenates two lists instead \
                 of consuming one, so it is not a bounded fold"
            ))),
            other => {
                self.pos = self.pos.saturating_sub(1);
                Err(self.syntax(format!("expected an expression, found {other:?}")))
            }
        }
    }

    /// `if cond then yes else no` — the conditional agent's source form.
    ///
    /// The reducer's `Ite` node has the result on its principal port and
    /// `(condition, then, else)` on aux 1–3; the condition has to be a `Bool`,
    /// and both arms have to be the same sort (the fragment refuses a branch
    /// whose type it cannot tell, rather than comparing two different things).
    fn parse_if(&mut self, env: &Env, defined: &HashSet<String>) -> Result<CoreIR, OcamlError> {
        self.pos += 1; // `if`
        let condition = self.parse_expr(env, defined)?;
        require_bool(&condition, env, "the condition of `if`")?;
        if !self.eat_keyword("then") {
            return Err(self.syntax("expected `then` after the condition of `if`".into()));
        }
        let yes = self.parse_expr(env, defined)?;
        if !self.eat_keyword("else") {
            return Err(self.syntax("expected `else` after the `then` arm of `if`".into()));
        }
        let no = self.parse_expr(env, defined)?;
        // Both arms must denote the same sort. An arm whose sort the fragment
        // cannot tell (a call) is admitted: the extracted module is type-correct
        // by construction, and the comparison is structural.
        if let (Some(yes_sort), Some(no_sort)) = (sort_of(&yes, env), sort_of(&no, env))
            && yes_sort != no_sort
        {
            return Err(OcamlError::Unsupported(format!(
                "the arms of `if` return {} and {} — a branch must have one result sort",
                yes_sort.name(),
                no_sort.name()
            )));
        }
        Ok(CoreIR::Ite(Box::new(condition), Box::new(yes), Box::new(no)))
    }

    /// `match x with A -> e | B n -> f n` on a declared finite-tag type.
    ///
    /// Where a bounded fold is the *one* recursive `match`, this is the
    /// non-recursive one: every arm is an ordinary expression, the arms cover
    /// the type's constructors exactly once, and each pattern binds as many
    /// values as its constructor has fields. Because the type is declared in
    /// this module, the tag set is finite and known — which is what makes
    /// "an arm is missing" a refusal here instead of a stuck net later.
    fn parse_match(
        &mut self,
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        self.pos += 1; // `match`
        let scrutinee = self.parse_expr(env, defined)?;
        let sort = sort_of(&scrutinee, env).ok_or_else(|| {
            OcamlError::Unsupported(
                "cannot tell the type of the value `match` destructures; annotate the binding \
                 (the OCaml-DN fragment reads the arm set from the type declaration)"
                    .into(),
            )
        })?;
        let Sort::Adt(type_name) = sort else {
            return Err(OcamlError::Unsupported(format!(
                "`match` on {} — only a declared finite-tag type has constructors to split on",
                sort.name()
            )));
        };
        let decl = self
            .types
            .get(&type_name)
            .cloned()
            .ok_or_else(|| OcamlError::Syntax(format!("type `{type_name}` is not declared")))?;
        if decl.is_record() {
            return Err(OcamlError::Unsupported(format!(
                "`{type_name}` is a record: a record is destructured by projecting a field \
                 (`x.field`), not by `match`"
            )));
        }
        if !self.eat_keyword("with") {
            return Err(self.syntax("expected `with` after the subject of `match`".into()));
        }
        let _ = self.eat_bar();
        let mut arms: Vec<(Pattern, CoreIR)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        loop {
            let constructor_name = self.expect_ident()?;
            let Some(constructor) = decl
                .constructors
                .iter()
                .find(|c| c.name == constructor_name)
                .cloned()
            else {
                return Err(OcamlError::Unsupported(format!(
                    "`{constructor_name}` is not a constructor of `{type_name}` (its constructors \
                     are {})",
                    decl.constructors
                        .iter()
                        .map(|c| c.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            };
            if !seen.insert(constructor_name.clone()) {
                return Err(OcamlError::Syntax(format!(
                    "`{constructor_name}` is matched twice in the `match` on `{type_name}`"
                )));
            }
            let mut local = env.clone();
            let mut binders: Vec<Id> = Vec::with_capacity(constructor.fields.len());
            if !constructor.fields.is_empty() {
                if self.eat_punct('(') {
                    for (i, field) in constructor.fields.iter().enumerate() {
                        if i > 0 {
                            self.expect_punct(',')?;
                        }
                        let binder = self.pattern_binder(&local)?;
                        local.insert(binder.clone(), field.sort.clone());
                        binders.push(binder);
                    }
                    self.expect_punct(')')?;
                } else {
                    let binder = self.pattern_binder(&local)?;
                    local.insert(binder.clone(), constructor.fields[0].sort.clone());
                    binders.push(binder);
                }
            }
            if !matches!(self.peek(), Some(Tok::Op("->"))) {
                return Err(self.syntax(format!(
                    "expected `->` after the pattern `{constructor_name}`"
                )));
            }
            self.pos += 1;
            let body = self.parse_expr(&local, defined)?;
            arms.push((Pattern::Tag(constructor.tag, binders), body));
            if !self.eat_bar() {
                break;
            }
        }
        if let Some(missing) = decl
            .constructors
            .iter()
            .find(|c| !seen.contains(&c.name))
        {
            return Err(OcamlError::Unsupported(format!(
                "the `match` on `{type_name}` has no arm for `{}` — a finite-tag type is matched \
                 exhaustively or not at all (an uncovered tag would leave the net stuck)",
                missing.name
            )));
        }
        Ok(CoreIR::Match(Box::new(scrutinee), arms))
    }

    /// One pattern binder: `x`, or `_` for a field the arm does not use. The
    /// unused name is fresh and unreachable, so the compiler wires it to an
    /// `Era` rather than leaving the slot dangling.
    fn pattern_binder(&mut self, env: &Env) -> Result<Id, OcamlError> {
        let name = self.expect_ident()?;
        if name != "_" {
            if env.contains_key(&name) {
                return Err(OcamlError::Syntax(format!(
                    "the pattern binds `{name}`, which is already in scope"
                )));
            }
            return Ok(name);
        }
        Ok(format!("#{}", self.pos))
    }

    /// `x.field` — a record projection is a one-arm `Match` on the record's
    /// single constructor, keeping the selected field and erasing the rest.
    /// The net has no separate projection agent for the same reason it has no
    /// separate variant agent: both are the tag split.
    fn project(&self, base: CoreIR, field: &str, env: &Env) -> Result<CoreIR, OcamlError> {
        let sort = sort_of(&base, env).ok_or_else(|| {
            OcamlError::Unsupported(format!(
                "cannot tell the type of the value `.{field}` projects; annotate the binding"
            ))
        })?;
        let Sort::Adt(type_name) = sort else {
            return Err(OcamlError::Unsupported(format!(
                "`{}.{field}` — {} has no fields",
                base,
                sort.name()
            )));
        };
        let decl = self
            .types
            .get(&type_name)
            .ok_or_else(|| OcamlError::Syntax(format!("type `{type_name}` is not declared")))?;
        if !decl.is_record() {
            return Err(OcamlError::Unsupported(format!(
                "`{type_name}` is a variant, not a record: split it with `match`, not with \
                 `.{field}`"
            )));
        }
        let constructor = &decl.constructors[0];
        let Some(index) = constructor
            .fields
            .iter()
            .position(|f| f.name.as_deref() == Some(field))
        else {
            return Err(OcamlError::Unsupported(format!(
                "`{type_name}` has no field `{field}` (its fields are {})",
                constructor
                    .fields
                    .iter()
                    .filter_map(|f| f.name.as_deref())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        };
        // The binders are named after the projection so a refusal or a test
        // can read which field it kept; `#` cannot appear in a source
        // identifier, so they never capture a user name.
        let binders: Vec<Id> = constructor
            .fields
            .iter()
            .map(|f| format!("{field}#{}", f.name.as_deref().unwrap_or("?")))
            .collect();
        Ok(CoreIR::Match(
            Box::new(base),
            vec![(
                Pattern::Tag(constructor.tag, binders.clone()),
                CoreIR::Var(binders[index].clone()),
            )],
        ))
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
        let annotated = if self.eat_punct(':') {
            Some(self.parse_type()?)
        } else {
            None
        };
        if !matches!(self.peek(), Some(Tok::Op("="))) {
            return Err(self.syntax("expected `=` after a `let … in` binder".into()));
        }
        self.pos += 1;
        let value = self.parse_expr(&local, defined)?;
        // An annotation is what lets a `let` whose right-hand side the fragment
        // cannot type (a projection, a call) stay usable — but an annotation
        // that disagrees with the value's evident sort is still a mistake.
        let sort = match (annotated, sort_of(&value, env)) {
            (Some(declared), Some(inferred)) if declared != inferred => {
                return Err(OcamlError::Unsupported(format!(
                    "`{id}: {}` is bound to a {} value",
                    declared.name(),
                    inferred.name()
                )));
            }
            (Some(declared), _) => Some(declared),
            (None, inferred) => inferred,
        };
        local.insert(
            id.clone(),
            sort.ok_or_else(|| {
                OcamlError::Unsupported(format!(
                    "cannot give `{id}` a sort in the OCaml-DN fragment; annotate the binding"
                ))
            })?,
        );
        if !self.eat_keyword("in") {
            return Err(self.syntax("expected `in` after a `let … in` binding".into()));
        }
        let body = self.parse_expr(&local, defined)?;
        Ok(CoreIR::Let(id, Box::new(value), Box::new(body)))
    }

    /// `let rec f … = match l with [] -> seed | h :: t -> step` — the one
    /// recursive shape the fragment has, lowered to the reducer's own right
    /// fold. The recursion depth is the list's length, so it terminates on
    /// every finite list, and `Fold f i (Cons h t)` is *by definition*
    /// `f h (Fold f i t)`: the step is `step` with its single self-call
    /// replaced by the accumulator.
    fn parse_bounded_fold(
        &mut self,
        name: &str,
        params: &[(String, Sort)],
        env: &Env,
        defined: &HashSet<String>,
    ) -> Result<CoreIR, OcamlError> {
        if !self.eat_keyword("match") {
            return Err(OcamlError::Unsupported(format!(
                "`let rec {name}` must be the bounded fold `match <int list param> with [] -> … | h \
                 :: t -> …`; general recursion is outside the OCaml-DN fragment (UL7b N13.3)"
            )));
        }
        let scrutinee = self.parse_expr(env, defined)?;
        // The matched value is the recursion's driver, so it has to be a list
        // parameter. Other list parameters may ride along unfolded; they are
        // just values the step passes through.
        let list_param = match &scrutinee {
            CoreIR::Var(param) if env.get(param) == Some(&Sort::IntList) => param.clone(),
            CoreIR::Var(param) => {
                return Err(OcamlError::Unsupported(format!(
                    "the fold of `{name}` matches `{param}`, which is {} — a bounded fold has to \
                     consume an `int list` parameter",
                    sort_of(&scrutinee, env)
                        .map(|s| s.name().to_string())
                        .unwrap_or_else(|| "untyped".to_string())
                )));
            }
            _ => {
                return Err(OcamlError::Unsupported(format!(
                    "the fold of `{name}` matches a computed value; the recursion has to consume an \
                     `int list` parameter"
                )));
            }
        };
        if !self.eat_keyword("with") {
            return Err(self.syntax(format!("expected `with` in the fold of `{name}`")));
        }
        let _ = self.eat_bar();
        if !self.eat_punct('[') {
            return Err(self.syntax(format!(
                "expected the `[]` case of the fold of `{name}`"
            )));
        }
        self.expect_punct(']')?;
        if !matches!(self.peek(), Some(Tok::Op("->"))) {
            return Err(self.syntax(format!("expected `->` after `[]` in `{name}`")));
        }
        self.pos += 1;
        let seed = self.parse_expr(env, defined)?;
        if !self.eat_bar() {
            return Err(self.syntax(format!(
                "expected the `h :: t` case of the fold of `{name}`"
            )));
        }
        let head = self.expect_ident()?;
        if !matches!(self.peek(), Some(Tok::Op("::"))) {
            return Err(self.syntax(format!(
                "expected `h :: t` as the second pattern of `{name}`"
            )));
        }
        self.pos += 1;
        let tail = self.expect_ident()?;
        if !matches!(self.peek(), Some(Tok::Op("->"))) {
            return Err(self.syntax(format!(
                "expected `->` after `{head} :: {tail}` in `{name}`"
            )));
        }
        self.pos += 1;
        let mut local = env.clone();
        local.insert(head.clone(), Sort::Int);
        local.insert(tail.clone(), Sort::IntList);
        let step = self.parse_expr(&local, defined)?;
        if self.at_bar() {
            return Err(OcamlError::Unsupported(format!(
                "`{name}` has a third match arm; the bounded fold is the two-arm `Nil`/`Cons` \
                 right fold and nothing else"
            )));
        }
        if head == FOLD_ACCUMULATOR || binds_name(&step, FOLD_ACCUMULATOR) {
            return Err(OcamlError::Unsupported(format!(
                "the fold step of `{name}` binds `{FOLD_ACCUMULATOR}`; rename it (the fold's \
                 accumulator is spelled `{FOLD_ACCUMULATOR}` on the net)"
            )));
        }
        // The self-call must be the parameters in order, with the list
        // argument replaced by the tail. Anything else (a permutation, a
        // constant, two calls) is not the fold the reducer performs.
        let expected: Vec<CoreIR> = params
            .iter()
            .map(|(param, _)| {
                if *param == list_param {
                    CoreIR::Var(tail.clone())
                } else {
                    CoreIR::Var(param.clone())
                }
            })
            .collect();
        let (spliced, calls) = splice_self_call(&step, name, &expected, FOLD_ACCUMULATOR)
            .map_err(OcamlError::Unsupported)?;
        if calls != 1 {
            return Err(OcamlError::Unsupported(format!(
                "`{name}` makes {calls} recursive call(s) in its fold step; the bounded fold is \
                 exactly one, applied to the tail"
            )));
        }
        let step_fn = CoreIR::Lam(
            head,
            Box::new(CoreIR::Lam(
                FOLD_ACCUMULATOR.to_string(),
                Box::new(spliced),
            )),
        );
        Ok(CoreIR::Fold(
            Box::new(step_fn),
            Box::new(seed),
            Box::new(CoreIR::Var(list_param)),
        ))
    }
}

/// The accumulator binder of a lowered fold. It is named in the refusal when
/// a step already binds it, so the collision is fixable from the message.
const FOLD_ACCUMULATOR: &str = "acc";

/// The arguments of `name` applied to anything, when `term` is such a call.
fn self_call_args(term: &CoreIR, name: &str) -> Option<Vec<CoreIR>> {
    let mut args = Vec::new();
    let mut cursor = term;
    while let CoreIR::App(f, a) = cursor {
        args.push((**a).clone());
        cursor = f;
    }
    args.reverse();
    match cursor {
        CoreIR::Var(head) if head == name => Some(args),
        _ => None,
    }
}

/// Replace the single self-call by the accumulator, returning the rebuilt step
/// and how many self-calls it contained. A call with the wrong arguments is an
/// error, not a count: the reducer will never perform that call.
fn splice_self_call(
    term: &CoreIR,
    name: &str,
    expected: &[CoreIR],
    accumulator: &str,
) -> Result<(CoreIR, usize), String> {
    if let Some(args) = self_call_args(term, name) {
        if args.len() != expected.len() || args.iter().zip(expected).any(|(a, e)| a != e) {
            return Err(format!(
                "`{name}` calls itself with different arguments than its parameters in order \
                 (the list argument replaced by the tail); the bounded fold cannot express that"
            ));
        }
        return Ok((CoreIR::Var(accumulator.to_string()), 1));
    }
    let children = |terms: &[CoreIR]| -> Result<(Vec<CoreIR>, usize), String> {
        let mut out = Vec::with_capacity(terms.len());
        let mut calls = 0;
        for term in terms {
            let (rebuilt, n) = splice_self_call(term, name, expected, accumulator)?;
            out.push(rebuilt);
            calls += n;
        }
        Ok((out, calls))
    };
    match term {
        CoreIR::Var(_) | CoreIR::Lit(_) => Ok((term.clone(), 0)),
        CoreIR::Con(tag, args) => {
            let (args, calls) = children(args)?;
            Ok((CoreIR::Con(*tag, args), calls))
        }
        CoreIR::Prim(op, args) => {
            let (args, calls) = children(args)?;
            Ok((CoreIR::Prim(*op, args), calls))
        }
        CoreIR::Lam(id, body) => {
            let (body, calls) = splice_self_call(body, name, expected, accumulator)?;
            Ok((CoreIR::Lam(id.clone(), Box::new(body)), calls))
        }
        CoreIR::App(f, a) => {
            let (f, calls_f) = splice_self_call(f, name, expected, accumulator)?;
            let (a, calls_a) = splice_self_call(a, name, expected, accumulator)?;
            Ok((CoreIR::App(Box::new(f), Box::new(a)), calls_f + calls_a))
        }
        CoreIR::Let(id, value, body) => {
            let (value, calls_v) = splice_self_call(value, name, expected, accumulator)?;
            let (body, calls_b) = splice_self_call(body, name, expected, accumulator)?;
            Ok((
                CoreIR::Let(id.clone(), Box::new(value), Box::new(body)),
                calls_v + calls_b,
            ))
        }
        CoreIR::Match(scrutinee, arms) => {
            let (scrutinee, mut calls) = splice_self_call(scrutinee, name, expected, accumulator)?;
            let mut rebuilt = Vec::with_capacity(arms.len());
            for (pattern, body) in arms {
                let (body, n) = splice_self_call(body, name, expected, accumulator)?;
                calls += n;
                rebuilt.push((pattern.clone(), body));
            }
            Ok((CoreIR::Match(Box::new(scrutinee), rebuilt), calls))
        }
        CoreIR::Fold(f, init, list) => {
            let (f, calls_f) = splice_self_call(f, name, expected, accumulator)?;
            let (init, calls_i) = splice_self_call(init, name, expected, accumulator)?;
            let (list, calls_l) = splice_self_call(list, name, expected, accumulator)?;
            Ok((
                CoreIR::Fold(Box::new(f), Box::new(init), Box::new(list)),
                calls_f + calls_i + calls_l,
            ))
        }
        CoreIR::Ite(cond, yes, no) => {
            let (cond, calls_c) = splice_self_call(cond, name, expected, accumulator)?;
            let (yes, calls_y) = splice_self_call(yes, name, expected, accumulator)?;
            let (no, calls_n) = splice_self_call(no, name, expected, accumulator)?;
            Ok((
                CoreIR::Ite(Box::new(cond), Box::new(yes), Box::new(no)),
                calls_c + calls_y + calls_n,
            ))
        }
        CoreIR::Clone(orig, a, b, body) => {
            let (body, calls) = splice_self_call(body, name, expected, accumulator)?;
            Ok((CoreIR::Clone(orig.clone(), a.clone(), b.clone(), Box::new(body)), calls))
        }
        CoreIR::Drop(id, body) => {
            let (body, calls) = splice_self_call(body, name, expected, accumulator)?;
            Ok((CoreIR::Drop(id.clone(), Box::new(body)), calls))
        }
    }
}

/// Whether a term binds `name` with a `Lam`/`Let`/`Match` binder. Used to keep
/// the fold's accumulator from being captured by the step.
fn binds_name(term: &CoreIR, name: &str) -> bool {
    match term {
        CoreIR::Var(_) | CoreIR::Lit(_) => false,
        CoreIR::Con(_, args) | CoreIR::Prim(_, args) => args.iter().any(|a| binds_name(a, name)),
        CoreIR::Lam(id, body) => id == name || binds_name(body, name),
        CoreIR::App(f, a) => binds_name(f, name) || binds_name(a, name),
        CoreIR::Let(id, value, body) => {
            id == name || binds_name(value, name) || binds_name(body, name)
        }
        CoreIR::Match(scrutinee, arms) => {
            binds_name(scrutinee, name)
                || arms.iter().any(|(Pattern::Tag(_, binders), body)| {
                    binders.iter().any(|b| b == name) || binds_name(body, name)
                })
        }
        CoreIR::Fold(f, init, list) | CoreIR::Ite(f, init, list) => {
            binds_name(f, name) || binds_name(init, name) || binds_name(list, name)
        }
        CoreIR::Clone(orig, a, b, body) => {
            orig == name
                || a == name
                || b == name
                || binds_name(body, name)
        }
        CoreIR::Drop(id, body) => id == name || binds_name(body, name),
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
            | "begin"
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
            // Declarations, not values: a module-level `let c = 1` followed by
            // `type …` would otherwise read as `1` applied to `type` (the
            // extraction of `npu_dma_gate.ml` puts a constant first).
            | "type"
            | "of"
            | "and"
            | "module"
            | "open"
            | "val"
            | "external"
            | "exception"
    )
}

/// The sort a term denotes, when the fragment can tell. Only binders and
/// literals are annotated, so anything else is `None` and its caller refuses.
fn sort_of(term: &CoreIR, env: &Env) -> Option<Sort> {
    match term {
        CoreIR::Lit(Literal::Int64(_)) => Some(Sort::Int),
        CoreIR::Lit(Literal::Bool(_)) => Some(Sort::Bool),
        CoreIR::Lit(Literal::F64(_)) => Some(Sort::Float),
        CoreIR::Var(name) => env.get(name).cloned(),
        CoreIR::Ite(_, yes, no) => {
            let yes = sort_of(yes, env);
            (yes == sort_of(no, env)).then_some(yes).flatten()
        }
        // A split denotes one sort only when every arm agrees; otherwise the
        // caller is told it cannot tell, not handed a guess.
        CoreIR::Match(_, arms) => {
            let mut sorts = arms.iter().map(|(_, body)| sort_of(body, env));
            let first = sorts.next()??;
            sorts.all(|s| s.as_ref() == Some(&first)).then_some(first)
        }
        CoreIR::Con(tag, args) if *tag == NIL_TAG && args.is_empty() => Some(Sort::IntList),
        CoreIR::Con(tag, args) if *tag == CONS_TAG && args.len() == 2 => Some(Sort::IntList),
        CoreIR::Prim(op, _) => match op {
            PrimOp::Add64 | PrimOp::Sub64 | PrimOp::Mul64 => Some(Sort::Int),
            PrimOp::AddF64 | PrimOp::SubF64 | PrimOp::MulF64 | PrimOp::DivF64 => {
                Some(Sort::Float)
            }
            PrimOp::Eq64
            | PrimOp::Lt64
            | PrimOp::Le64
            | PrimOp::Gt64
            | PrimOp::Ge64
            | PrimOp::EqF64
            | PrimOp::LtF64
            | PrimOp::LeF64
            | PrimOp::GtF64
            | PrimOp::GeF64
            | PrimOp::And
            | PrimOp::Or
            | PrimOp::Not => Some(Sort::Bool),
        },
        _ => None,
    }
}

/// A known sort must be the required one. `None` is a call to another
/// function, whose result sort this front end does not track — the extracted
/// module is type-correct by construction and the comparison is structural, so
/// an untyped call is admitted here rather than guessed at.
fn require_int(term: &CoreIR, env: &Env, what: &str) -> Result<(), OcamlError> {
    match sort_of(term, env) {
        Some(Sort::Int) | None => Ok(()),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} on {} — the OCaml-DN fragment has Int64 arithmetic only there",
            other.name()
        ))),
    }
}

/// The numeric sort a term denotes, when the fragment can tell. `None` is a
/// call whose result sort this front end does not track; it is passed through
/// the same way [`require_int`] passes it, and the family decision below then
/// reads only the other operand.
fn numeric_sort(term: &CoreIR, env: &Env, what: &str) -> Result<Option<Sort>, OcamlError> {
    match sort_of(term, env) {
        Some(Sort::Int) => Ok(Some(Sort::Int)),
        Some(Sort::Float) => Ok(Some(Sort::Float)),
        None => Ok(None),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} on {} — the OCaml-DN fragment has Int64 and Float64 arithmetic only",
            other.name()
        ))),
    }
}

/// Which arithmetic family a binary operator lands in: `true` for Float64.
///
/// An operator is typed by its operands, which is exactly the Austral half's
/// `resolve_op` rule, so `x + 3` and `1.5 + 2.25` lower to the same `PrimOp` on
/// both sides of the comparison instead of depending on which front end read
/// the source. A known Int64 next to a known Float64 is refused rather than
/// coerced — OCaml would not type-check it either, so admitting it would be a
/// guess.
fn numeric_family(
    left: &CoreIR,
    right: &CoreIR,
    env: &Env,
    what: &str,
) -> Result<bool, OcamlError> {
    let left = numeric_sort(left, env, what)?;
    let right = numeric_sort(right, env, what)?;
    if matches!(
        (&left, &right),
        (Some(Sort::Int), Some(Sort::Float)) | (Some(Sort::Float), Some(Sort::Int))
    ) {
        return Err(OcamlError::Unsupported(format!(
            "{what} mixes Int64 and Float64 — the OCaml-DN fragment does not coerce between them"
        )));
    }
    Ok(left == Some(Sort::Float) || right == Some(Sort::Float))
}

fn require_int_list(term: &CoreIR, env: &Env, what: &str) -> Result<(), OcamlError> {
    match sort_of(term, env) {
        Some(Sort::IntList) | None => Ok(()),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} is {}, not `int list`",
            other.name()
        ))),
    }
}

fn require_bool(term: &CoreIR, env: &Env, what: &str) -> Result<(), OcamlError> {
    match sort_of(term, env) {
        Some(Sort::Bool) | None => Ok(()),
        Some(other) => Err(OcamlError::Unsupported(format!(
            "{what} on {} — it is a bool connective",
            other.name()
        ))),
    }
}

/// Insert the sharing a duplicated binder needs, as the nested `CoreIR::Clone`
/// agents the Austral side spells `clone`. OCaml has no spelling for it, but a
/// net has one wire per binder, so a value read twice is materialised as a
/// duplicator instead of putting two edges on one principal port. The two
/// sides still compare because it is the same agent on both.
fn share(term: CoreIR, fresh: &mut usize) -> CoreIR {
    match term {
        CoreIR::Lam(id, body) => {
            let body = share(*body, fresh);
            let body = share_uses(&id, body, fresh);
            CoreIR::Lam(id, Box::new(body))
        }
        CoreIR::Let(id, value, body) => {
            let value = share(*value, fresh);
            let body = share(*body, fresh);
            let body = share_uses(&id, body, fresh);
            CoreIR::Let(id, Box::new(value), Box::new(body))
        }
        CoreIR::Match(scrutinee, arms) => {
            let scrutinee = share(*scrutinee, fresh);
            let arms = arms
                .into_iter()
                .map(|(Pattern::Tag(tag, binders), body)| {
                    let body = binders
                        .iter()
                        .fold(share(body, fresh), |body, binder| {
                            share_uses(binder, body, fresh)
                        });
                    (Pattern::Tag(tag, binders), body)
                })
                .collect();
            CoreIR::Match(Box::new(scrutinee), arms)
        }
        CoreIR::Con(tag, args) => CoreIR::Con(
            tag,
            args.into_iter().map(|a| share(a, fresh)).collect(),
        ),
        CoreIR::Prim(op, args) => CoreIR::Prim(
            op,
            args.into_iter().map(|a| share(a, fresh)).collect(),
        ),
        CoreIR::App(f, a) => CoreIR::App(Box::new(share(*f, fresh)), Box::new(share(*a, fresh))),
        CoreIR::Fold(f, i, l) => CoreIR::Fold(
            Box::new(share(*f, fresh)),
            Box::new(share(*i, fresh)),
            Box::new(share(*l, fresh)),
        ),
        CoreIR::Ite(c, y, n) => CoreIR::Ite(
            Box::new(share(*c, fresh)),
            Box::new(share(*y, fresh)),
            Box::new(share(*n, fresh)),
        ),
        CoreIR::Drop(id, body) => CoreIR::Drop(id, Box::new(share(*body, fresh))),
        // The parser never emits these; `share` is what introduces `Clone`.
        CoreIR::Clone(..) | CoreIR::Var(_) | CoreIR::Lit(_) => term,
    }
}

/// Give every use of `id` in `body` its own fresh name, fed by nested `Clone`s.
/// The first `Clone` consumes the binder, so the enclosing scope still sees one
/// use — which is what keeps a net one-wire-per-binder.
///
/// The duplicator goes as deep as the uses allow: when every use is inside a
/// `Lam`/`Let` body, the `Clone` is pushed inside that binder. That is where the
/// Austral side's `clone …;` statement sits — after the binders it reads — so
/// the two nets of a comparison are the same shape, not merely bisimilar.
fn share_uses(id: &str, body: CoreIR, fresh: &mut usize) -> CoreIR {
    let uses = occurrences(&body, id);
    if uses < 2 {
        return body;
    }
    let body = match body {
        CoreIR::Lam(inner, body) if occurrences(&body, id) == uses => {
            return CoreIR::Lam(inner, Box::new(share_uses(id, *body, fresh)));
        }
        CoreIR::Let(inner, value, body) if occurrences(&body, id) == uses => {
            return CoreIR::Let(inner, value, Box::new(share_uses(id, *body, fresh)));
        }
        body => body,
    };
    let names: Vec<Id> = (0..uses)
        .map(|_| {
            *fresh += 1;
            // `#` cannot appear in a source identifier, so a copy never
            // captures a name the module declared.
            format!("{id}#{fresh}")
        })
        .collect();
    let mut copies = names.iter().cloned();
    let body = rename_uses(&body, id, &mut copies);
    chain_clones(id, &names, body, fresh)
}

fn chain_clones(source: &str, names: &[Id], body: CoreIR, fresh: &mut usize) -> CoreIR {
    match names {
        [first, second] => CoreIR::Clone(
            source.to_string(),
            first.clone(),
            second.clone(),
            Box::new(body),
        ),
        [first, rest @ ..] => {
            *fresh += 1;
            let mid = format!("{source}#{fresh}");
            let inner = chain_clones(&mid, rest, body, fresh);
            CoreIR::Clone(
                source.to_string(),
                first.clone(),
                mid,
                Box::new(inner),
            )
        }
        // `share_uses` only calls this with two or more copies.
        [] => body,
    }
}

/// Rename each free occurrence of `name` to the next of `copies`, honouring
/// shadowing exactly as [`occurrences`] counts them — the two have to agree or
/// a copy would be wired to a binder it does not belong to.
fn rename_uses(term: &CoreIR, name: &str, copies: &mut impl Iterator<Item = Id>) -> CoreIR {
    let next = |copies: &mut dyn Iterator<Item = Id>| {
        copies
            .next()
            .expect("`share_uses` made exactly as many names as there are uses")
    };
    match term {
        CoreIR::Var(n) if n == name => CoreIR::Var(next(copies)),
        CoreIR::Var(_) | CoreIR::Lit(_) => term.clone(),
        CoreIR::Con(tag, args) => CoreIR::Con(
            *tag,
            args.iter().map(|a| rename_uses(a, name, copies)).collect(),
        ),
        CoreIR::Prim(op, args) => CoreIR::Prim(
            *op,
            args.iter().map(|a| rename_uses(a, name, copies)).collect(),
        ),
        CoreIR::App(f, a) => CoreIR::App(
            Box::new(rename_uses(f, name, copies)),
            Box::new(rename_uses(a, name, copies)),
        ),
        CoreIR::Lam(id, body) => {
            let body = if id == name {
                body.as_ref().clone()
            } else {
                rename_uses(body, name, copies)
            };
            CoreIR::Lam(id.clone(), Box::new(body))
        }
        CoreIR::Let(id, value, body) => {
            let value = rename_uses(value, name, copies);
            let body = if id == name {
                body.as_ref().clone()
            } else {
                rename_uses(body, name, copies)
            };
            CoreIR::Let(id.clone(), Box::new(value), Box::new(body))
        }
        CoreIR::Match(scrutinee, arms) => CoreIR::Match(
            Box::new(rename_uses(scrutinee, name, copies)),
            arms.iter()
                .map(|(Pattern::Tag(tag, binders), body)| {
                    let body = if binders.iter().any(|b| b == name) {
                        body.clone()
                    } else {
                        rename_uses(body, name, copies)
                    };
                    (Pattern::Tag(*tag, binders.clone()), body)
                })
                .collect(),
        ),
        CoreIR::Fold(f, i, l) => CoreIR::Fold(
            Box::new(rename_uses(f, name, copies)),
            Box::new(rename_uses(i, name, copies)),
            Box::new(rename_uses(l, name, copies)),
        ),
        CoreIR::Ite(c, y, n) => CoreIR::Ite(
            Box::new(rename_uses(c, name, copies)),
            Box::new(rename_uses(y, name, copies)),
            Box::new(rename_uses(n, name, copies)),
        ),
        CoreIR::Drop(id, body) => {
            CoreIR::Drop(id.clone(), Box::new(rename_uses(body, name, copies)))
        }
        // A `Clone` a previous `share_uses` inserted is on the way to the uses
        // of an enclosing binder, so the rename has to pass through it: its
        // source is one read like any other, and its body carries the rest.
        // Leaving it alone was the bug that made a second duplicated binder
        // look unread — its copies were named, but nothing was wired to them.
        CoreIR::Clone(orig, first, second, body) => CoreIR::Clone(
            if orig == name {
                next(copies)
            } else {
                orig.clone()
            },
            first.clone(),
            second.clone(),
            Box::new(rename_uses(body, name, copies)),
        ),
    }
}

/// A net has one wire per binder, so every binder this front end emits has to
/// be read exactly once — [`share`] is what turns the source's several reads
/// into that shape. A `Lam`/`Let` binder read zero times is refused (a value
/// nobody asked for), and a `Match` binder read zero times is an `Era`.
fn check_linear(term: &CoreIR) -> Result<(), OcamlError> {
    match term {
        CoreIR::Lam(id, body) | CoreIR::Let(id, _, body) => {
            let uses = occurrences(body, id);
            if uses != 1 {
                return Err(OcamlError::Unsupported(format!(
                    "`{id}` is bound and never used; the OCaml-DN fragment has one wire per \
                     binder, so a definition nothing reads is refused rather than left dangling"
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
            for (Pattern::Tag(_, binders), body) in arms {
                check_linear(body)?;
                for binder in binders {
                    // Zero uses is a drop (the compiler wires it to an `Era`),
                    // which is how a record projection ignores a field.
                    // Duplication is already materialised by `share`, so a
                    // binder read more than once here would be a bug in that
                    // pass rather than a property of the source.
                    debug_assert!(
                        occurrences(body, binder) <= 1,
                        "`share` should have duplicated `{binder}`"
                    );
                }
            }
            Ok(())
        }
        CoreIR::Fold(f, i, l) | CoreIR::Ite(f, i, l) => {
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
        CoreIR::Fold(f, i, l) | CoreIR::Ite(f, i, l) => {
            occurrences(f, name) + occurrences(i, name) + occurrences(l, name)
        }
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

    /// Why3's extraction groups an `else` branch in `begin … end`. That is the
    /// same grouping `( … )` already gives, so it has to lower to the same term
    /// rather than be read as a value name.
    #[test]
    fn a_begin_end_block_is_the_grouping_parentheses_are() {
        let parenthesised =
            parse_function("let f (x: int) : int = (if x = 0 then 0 else 1)").unwrap();
        let blocked =
            parse_function("let f (x: int) : int = begin if x = 0 then 0 else 1 end").unwrap();
        assert_eq!(parenthesised.term, blocked.term);
    }

    /// A `;` inside `begin … end` is a sequence, which the fragment does not
    /// have: it must be refused with that reason, not read as grouping.
    #[test]
    fn a_begin_end_holding_a_sequence_is_refused() {
        let err = parse_function("let f (x: int) : int = begin x; x + 1 end").unwrap_err();
        assert!(err.to_string().contains("`begin` is only grouping"), "{err}");
    }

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
    fn non_fold_recursion_is_refused_by_name() {
        // No list parameter: there is nothing to bound the recursion.
        let err = parse_function("let rec f (x: int) : int = f x").unwrap_err();
        assert!(err.message().contains("bounded fold"), "{err}");
        // A list parameter whose recursion does not consume the tail is the
        // same defect: the net would have an unbounded `Fold` step.
        let err = parse_function(
            "let rec f (l: (int) list) : int = match l with [] -> 0 | h :: t -> f l",
        )
        .unwrap_err();
        assert!(err.message().contains("tail"), "{err}");
    }

    #[test]
    fn a_bounded_fold_lowers_to_the_reducer_fold() {
        let f = parse_function(
            "let rec mem (x: int) (l: (int) list) : bool =\n\
             match l with [] -> false | y :: r -> x = y || mem x r",
        )
        .unwrap();
        assert_eq!(
            f.signature,
            Signature {
                inputs: vec![Sort::Int, Sort::IntList],
                result: Sort::Bool
            }
        );
        assert_eq!(f.signature.ports(), ["p0:Int64", "p1:[Int64]", "result:Bool"]);
        let CoreIR::Lam(x, body) = &f.term else {
            panic!("first parameter is a lambda");
        };
        assert_eq!(x, "x");
        let CoreIR::Lam(l, body) = body.as_ref() else {
            panic!("second parameter is a lambda");
        };
        assert_eq!(l, "l");
        let CoreIR::Fold(step, seed, list) = body.as_ref() else {
            panic!("the recursion is a fold, found {body:?}");
        };
        assert_eq!(list.as_ref(), &CoreIR::Var("l".into()));
        assert_eq!(seed.as_ref(), &CoreIR::Lit(Literal::Bool(false)));
        // λy.λacc. x = y || acc — the self-call became the accumulator.
        let CoreIR::Lam(y, step) = step.as_ref() else {
            panic!("the step has the head as its first binder");
        };
        assert_eq!(y, "y");
        let CoreIR::Lam(acc, step) = step.as_ref() else {
            panic!("the step has the accumulator as its second binder");
        };
        assert_eq!(acc, "acc");
        assert_eq!(
            step.as_ref(),
            &CoreIR::Prim(
                PrimOp::Or,
                vec![
                    CoreIR::Prim(PrimOp::Eq64, vec![CoreIR::Var("x".into()), CoreIR::Var("y".into())]),
                    CoreIR::Var("acc".into())
                ]
            )
        );
        assert!(matches!(step.as_ref(), CoreIR::Prim(_, _)));
    }

    #[test]
    fn a_fold_whose_recursive_call_is_not_the_tail_argument_is_refused() {
        // `f r y x` — a permutation of the parameter list is not the fold the
        // reducer performs, so it must not be accepted as one.
        let err = parse_function(
            "let rec f (x: int) (l: (int) list) : bool =\n\
             match l with [] -> false | y :: r -> f r x",
        )
        .unwrap_err();
        assert!(err.message().contains("different arguments"), "{err}");
        // Two recursive calls are a tree, not a fold.
        let err = parse_function(
            "let rec f (l: (int) list) : bool =\n\
             match l with [] -> true | y :: r -> f r && f r",
        )
        .unwrap_err();
        assert!(err.message().contains("2 recursive call"), "{err}");
    }

    #[test]
    fn list_values_carry_the_nil_and_cons_tags() {
        let f = parse_function("let one : (int) list = [1; 2;]").unwrap();
        assert_eq!(f.signature.inputs, Vec::<Sort>::new());
        assert_eq!(f.signature.result, Sort::IntList);
        assert_eq!(
            f.term,
            CoreIR::Con(
                CONS_TAG,
                vec![
                    CoreIR::Lit(Literal::Int64(1)),
                    CoreIR::Con(
                        CONS_TAG,
                        vec![
                            CoreIR::Lit(Literal::Int64(2)),
                            CoreIR::Con(NIL_TAG, Vec::new())
                        ]
                    )
                ]
            )
        );
        let empty = parse_function("let none : (int) list = []").unwrap();
        assert_eq!(empty.term, CoreIR::Con(NIL_TAG, Vec::new()));
        let consed = parse_function("let more (h: int) (t: (int) list) : (int) list = h :: t").unwrap();
        assert_eq!(
            consed.signature.ports(),
            ["p0:Int64", "p1:[Int64]", "result:[Int64]"]
        );
        assert!(matches!(
            consed.term,
            CoreIR::Lam(_, ref body) if matches!(body.as_ref(), CoreIR::Lam(_, inner) if matches!(inner.as_ref(), CoreIR::Con(CONS_TAG, _)))
        ));
    }

    #[test]
    fn a_conditional_lowers_to_the_ite_agent() {
        let f = parse_function("let sign (x: int) : int = if x < 0 then -1 else 1").unwrap();
        let CoreIR::Lam(_, body) = &f.term else {
            panic!("lambda expected");
        };
        let CoreIR::Ite(cond, yes, no) = body.as_ref() else {
            panic!("the branch is an Ite, found {body:?}");
        };
        assert!(matches!(cond.as_ref(), CoreIR::Prim(PrimOp::Lt64, _)));
        // Unary minus is the `0 - x` primitive, not a negative literal.
        assert_eq!(
            yes.as_ref(),
            &CoreIR::Prim(
                PrimOp::Sub64,
                vec![CoreIR::Lit(Literal::Int64(0)), CoreIR::Lit(Literal::Int64(1))]
            )
        );
        assert_eq!(no.as_ref(), &CoreIR::Lit(Literal::Int64(1)));
        assert_eq!(f.signature.result, Sort::Int);
        // A branch on a non-`bool` is a type error, and two arms of different
        // sorts cannot be one value.
        for (src, needle) in [
            ("let f (x: int) : int = if x then 1 else 0", "bool connective"),
            ("let f (c: bool) : int = if c then true else 1", "one result sort"),
            ("let f (c: bool) : int = if c then 1", "then"),
        ] {
            let err = parse_function(src).unwrap_err();
            assert!(err.message().contains(needle), "{src}: {err}");
        }
    }

    #[test]
    fn float_operators_are_typed_by_their_operands() {
        // The same spelling on Int64 stays the Int64 op; the dotted spelling and
        // a Float64 operand select the F64 family, which is the Austral half's
        // `resolve_op` rule applied to the same program.
        let f = parse_function("let scale (x: float) (y: float) : float = x *. y +. 1.5").unwrap();
        let CoreIR::Lam(_, rest) = &f.term else {
            panic!("lambda expected");
        };
        let CoreIR::Lam(_, body) = rest.as_ref() else {
            panic!("two parameters are two lambdas");
        };
        let CoreIR::Prim(PrimOp::AddF64, args) = body.as_ref() else {
            panic!("`+.` on Float64 is an AddF64, found {body:?}");
        };
        assert!(matches!(args[0], CoreIR::Prim(PrimOp::MulF64, _)));
        assert_eq!(args[1], CoreIR::Lit(Literal::F64(1.5)));
        assert_eq!(f.signature.result, Sort::Float);

        // Division is admitted for Float64 only: there is no `Div64`.
        let g = parse_function("let half (x: float) : float = x /. 2.0").unwrap();
        assert!(matches!(&g.term, CoreIR::Lam(_, body)
            if matches!(body.as_ref(), CoreIR::Prim(PrimOp::DivF64, _))));
        assert!(parse_function("let f (x: int) : int = x / 2").is_err());

        // A float comparison is the F64 family, and `<>` is its negation — not
        // `Not` applied to the left operand, which is what the Int64 path used
        // to build.
        let h = parse_function("let ne (x: float) (y: float) : bool = x <> y").unwrap();
        let CoreIR::Lam(_, rest) = &h.term else {
            panic!("lambda expected");
        };
        let CoreIR::Lam(_, body) = rest.as_ref() else {
            panic!("two parameters are two lambdas");
        };
        let CoreIR::Prim(PrimOp::Not, args) = body.as_ref() else {
            panic!("`<>` is a negation, found {body:?}");
        };
        assert!(matches!(args[0], CoreIR::Prim(PrimOp::EqF64, _)));
        assert_eq!(args[1], CoreIR::Lit(Literal::Bool(false)));

        // Unary minus on a Float64 is `0.0 - x`, not an Int64 subtraction.
        let u = parse_function("let neg (x: float) : float = -x").unwrap();
        assert!(matches!(&u.term, CoreIR::Lam(_, body) if matches!(
            body.as_ref(),
            CoreIR::Prim(PrimOp::SubF64, args)
                if args[0] == CoreIR::Lit(Literal::F64(0.0)))));
    }

    #[test]
    fn only_the_int_list_carrier_is_admitted() {
        for (src, needle) in [
            ("let f (b: bool list) : bool = true", "int list"),
            ("let f (n: (int) list list) : bool = true", "does not nest"),
            ("let f (x: int) : int = [1] @ [2]", "concatenates"),
            ("let f (x: int) : int = [true]", "list element"),
        ] {
            let err = parse_function(src).unwrap_err();
            assert!(err.message().contains(needle), "{src}: {err}");
        }
    }

    #[test]
    fn a_self_call_is_refused_even_without_let_rec() {
        let err = parse_function("let f (x: int) : int = f x").unwrap_err();
        assert!(err.message().contains("calls itself"), "{err}");
    }

    #[test]
    fn branch_and_list_forms_are_refused_rather_than_dropped() {
        for (src, needle) in [
            ("let f (x: int) : int = match x with _ -> 1", "match"),
            ("let f (x: int) : int = fun y -> y", "fun"),
            ("let f (x: int) : int = x / x", "Div64"),
            ("let f (x: float) (n: int) : float = x + n", "mixes"),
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
    fn a_duplicated_binder_becomes_a_clone_of_the_value() {
        // A net has one wire per binder, so the second read is fed by a
        // duplicator — the same `Clone` agent the Austral side spells
        // `clone`. The second name is fresh, and the binder itself is read
        // once (as the duplicator's source), which is what keeps the net
        // well-formed.
        let f = parse_function("let f (x: int) : int = x * x").unwrap();
        let CoreIR::Lam(x, body) = &f.term else {
            panic!("a parameter is a lambda");
        };
        assert_eq!(x, "x");
        let CoreIR::Clone(source, first, second, inner) = body.as_ref() else {
            panic!("a duplicated binder is a clone, got {}", body);
        };
        assert_eq!(source, "x");
        assert_ne!(first, second);
        assert_eq!(
            inner.as_ref(),
            &CoreIR::Prim(
                PrimOp::Mul64,
                vec![CoreIR::Var(first.clone()), CoreIR::Var(second.clone())]
            )
        );
    }

    #[test]
    fn three_reads_nest_a_second_duplicator() {
        let f = parse_function("let f (x: int) : int = x + x * x").unwrap();
        let CoreIR::Lam(_, body) = &f.term else {
            panic!("a parameter is a lambda");
        };
        let CoreIR::Clone(_, _, mid, inner) = body.as_ref() else {
            panic!("three reads duplicate twice, got {}", body);
        };
        assert!(
            matches!(inner.as_ref(), CoreIR::Clone(source, _, _, _) if source == mid),
            "the second duplicator is fed by the first's copy, got {}",
            inner
        );
    }

    #[test]
    fn two_duplicated_binders_each_get_their_duplicator() {
        // `d` and `q` are both read twice. The second duplicator is inserted
        // around a term that already contains the first, so the rename for the
        // outer binder has to pass *through* that `Clone` — otherwise the
        // outer copies are named but never wired and the binder reads as
        // unused, which is the refusal this used to hit.
        let f = parse_function("let f (d: int) (q: int) : bool = d > 0 && q >= 0 && d < q")
            .unwrap_or_else(|e| panic!("two duplicated binders: {e}"));
        let CoreIR::Lam(d, rest) = &f.term else {
            panic!("a parameter is a lambda");
        };
        assert_eq!(d, "d");
        let CoreIR::Lam(q, rest) = rest.as_ref() else {
            panic!("the second parameter is the second lambda, got {rest}");
        };
        assert_eq!(q, "q");
        // Both duplicators sit inside both binders, the outer binder's first.
        let CoreIR::Clone(d_source, d_first, d_second, rest) = rest.as_ref() else {
            panic!("`d` is read twice, so it is duplicated, got {rest}");
        };
        assert_eq!(d_source, "d");
        let CoreIR::Clone(q_source, q_first, q_second, body) = rest.as_ref() else {
            panic!("`q` is read twice, so it is duplicated, got {rest}");
        };
        assert_eq!(q_source, "q");
        // Each copy is read exactly once and the binder itself only as the
        // duplicator's source, which is the one-wire-per-binder shape.
        for copy in [d_first, d_second, q_first, q_second] {
            assert_eq!(occurrences(body, copy), 1, "`{copy}` is read once");
        }
        assert_eq!(occurrences(rest, d), 0, "`d` reaches the body only as a copy");
        assert_eq!(occurrences(body, q), 0, "`q` reaches the body only as a copy");
    }

    #[test]
    fn a_projection_read_twice_duplicates_the_record() {
        // `buf.offset` twice used to be a refusal (two matches on one wire).
        // The record is a value like any other, so the front end clones it and
        // each copy is projected once.
        let functions = parse_module(
            "type probe = { size: int; offset: int }\n\
             let f (buf: probe) : bool = buf.offset <= 8 && buf.offset >= 0",
        )
        .unwrap();
        let CoreIR::Lam(_, body) = &functions[0].term else {
            panic!("a parameter is a lambda");
        };
        assert!(
            matches!(body.as_ref(), CoreIR::Clone(source, _, _, _) if source == "buf"),
            "the record is cloned, got {}",
            body
        );
    }

    #[test]
    fn a_let_binding_is_a_let_node_and_an_unused_one_is_refused() {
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

    // ── declared finite-tag types ──────────────────────────────────

    #[test]
    fn a_record_projection_is_a_one_arm_match() {
        let f = parse_function(
            "type buffer = { size: int; width: int }\n\
             let size_of (b: buffer) : int = b.size",
        )
        .unwrap();
        assert_eq!(f.signature.inputs, [Sort::Adt("buffer".into())]);
        assert_eq!(f.signature.ports(), ["p0:buffer", "result:Int64"]);
        let CoreIR::Lam(_, body) = &f.term else {
            panic!("lambda expected");
        };
        let CoreIR::Match(scrutinee, arms) = body.as_ref() else {
            panic!("a projection is a match, found {body:?}");
        };
        assert_eq!(scrutinee.as_ref(), &CoreIR::Var("b".into()));
        let [(Pattern::Tag(tag, binders), kept)] = arms.as_slice() else {
            panic!("one arm over the record's single constructor");
        };
        // The record is a single constructor at tag 0; the projection selects
        // the field and erases the other, which the compiler wires to an `Era`.
        assert_eq!(*tag, 0);
        assert_eq!(binders.len(), 2);
        assert_eq!(kept, &CoreIR::Var(binders[0].clone()));
    }

    #[test]
    fn a_variant_match_carries_declaration_order_tags() {
        let f = parse_function(
            "type verdict = Pass | Fail of int\n\
             let code (v: verdict) (fallback: int) : int =\n\
             match v with Pass -> fallback | Fail n -> n",
        )
        .unwrap();
        let CoreIR::Lam(_, body) = &f.term else {
            panic!("lambda expected");
        };
        let CoreIR::Lam(_, body) = body.as_ref() else {
            panic!("second lambda expected");
        };
        let CoreIR::Match(_, arms) = body.as_ref() else {
            panic!("a split is a match");
        };
        let tags: Vec<TagId> = arms
            .iter()
            .map(|(Pattern::Tag(tag, _), _)| *tag)
            .collect();
        assert_eq!(tags, [0, 1]);
    }

    #[test]
    fn a_missing_arm_is_refused_rather_than_left_stuck() {
        let err = parse_function(
            "type verdict = Pass | Fail of int\n\
             let code (v: verdict) : int = match v with Pass -> 1",
        )
        .unwrap_err();
        assert!(err.message().contains("no arm for `Fail`"), "{err}");
    }

    #[test]
    fn a_record_is_projected_and_not_matched() {
        let err = parse_function(
            "type buffer = { size: int }\n\
             let f (b: buffer) : int = match b with size -> size",
        )
        .unwrap_err();
        assert!(err.message().contains("projecting a field"), "{err}");
    }

    #[test]
    fn an_unknown_field_or_type_is_named_in_the_refusal() {
        let err = parse_function(
            "type buffer = { size: int }\n\
             let f (b: buffer) : int = b.width",
        )
        .unwrap_err();
        assert!(err.message().contains("no field `width`"), "{err}");

        let err = parse_function("let f (x: missing) : int = 1").unwrap_err();
        assert!(err.message().contains("`missing` is not declared"), "{err}");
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
