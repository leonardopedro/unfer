//! The austral ↔ unique-normal-form translation orchestrator.
//!
//! This is the finished form of the translation started across
//! `austral_codegen` (CoreIR → Austral) and `deltanet` (CoreIR → interaction
//! net → UNF): a single entry point that takes **Austral source** (or a
//! CoreIR term), lowers it to an interaction net, reduces it to its unique
//! normal form, and — whenever the term has **no unknown variables** —
//! replaces the normal form with the numerical result of its calculation
//! (e.g. `ADD` of two 64-bit integers → `5`). When unknowns remain, the
//! translation yields the *symbolic expression* (`Add64(x, 3)`), which
//! [`SymExpr::eval`] refuses until the unknown is resolved.
//!
//! Every report carries:
//!   • `sym_expr` — the structured symbolic readback (prefix, canonical);
//!   • `infix`    — the arithmetic fragment in infix form (`(2 + 3) * 4`);
//!   • `value`    — `Some(literal)` iff the term is closed and numeric;
//!   • `unf_hash` — the content-addressable digest of the reduced net;
//!   • `verified` — the reduction self-check: a second reduction reproduces
//!     the identical UNF, *and* the reduced net is a fixed point (reducing it
//!     again changes nothing). Not full confluence — see
//!     `logos/lean/Confluence.lean`.

use std::collections::HashMap;

use crate::austral_codegen::{
    parse_austral_function, parse_austral_module, parse_austral_statements, validate_body,
    validate_module,
};
use crate::core_ir::{CoreIR, Literal};
use crate::deltanet::{self, SymExpr, Ted};

/// The result of translating a term to its unique normal form.
#[derive(Debug, Clone)]
pub struct UnfTranslation {
    /// The lowered CoreIR term (its `Display` is the S-expression form).
    pub ir: CoreIR,
    /// The structured symbolic readback of the reduced net.
    pub sym_expr: SymExpr,
    /// The infix rendering of the arithmetic fragment.
    pub infix: String,
    /// `Some(literal)` iff the term is closed (no unknowns) — the numerical
    /// result of the calculation. `None` for open (symbolic) terms.
    pub value: Option<Literal>,
    /// Content-addressable UNF digest (SHA-256 of the canonical net
    /// serialization).
    pub unf_hash: String,
    /// The word-level TED (Phase 3): the canonical polynomial normal form
    /// of the Int64-arithmetic fragment over ℤ/2⁶⁴. `Some(poly)` when the
    /// term lies in that fragment, `None` otherwise (F64/bool/application
    /// … — fall back to `unf_hash`).
    pub ted: Option<Ted>,
    /// The canonical TED string (e.g. `"3*x + 6"`, `"20"`), when in the
    /// arithmetic fragment.
    pub ted_string: Option<String>,
    /// SHA-256 of the canonical TED serialization — the content-addressable
    /// *algebraic* UNF, independent of the net encoding.
    pub ted_hash: Option<String>,
    /// Confluence self-check: a second reduction of the same term reproduces
    /// the identical UNF.
    pub verified: bool,
    /// The reduced net itself — the single net representation the UNF digest
    /// was taken over. Carried so a *conversion check* between two
    /// translations ([`check_equivalence`]) can produce an isomorphism
    /// witness from the nets the pipeline already reduced, instead of
    /// re-compiling them.
    pub net: deltanet::Net,
}

impl UnfTranslation {
    /// True iff the translation collapsed to a concrete value (no unknowns).
    pub fn is_closed(&self) -> bool {
        self.sym_expr.is_closed()
    }
}

/// Translate a CoreIR term: compile → reduce → symbolic readback → value →
/// UNF hash → TED, with the reduction self-check.
pub fn translate_coreir(ir: &CoreIR) -> Result<UnfTranslation, String> {
    let (sym_expr, unf_hash, net) = reduce_once(ir)?;
    let verified = second_pass_agrees(ir, &unf_hash)?;

    let value = if sym_expr.is_closed() {
        sym_expr.eval()
    } else {
        None
    };

    let ted = deltanet::ted::from_sym_expr(&sym_expr);
    let (ted_string, ted_hash) = match &ted {
        Some(t) => (Some(t.to_canonical_string()), Some(t.ted_hash())),
        None => (None, None),
    };

    Ok(UnfTranslation {
        ir: ir.clone(),
        infix: sym_expr.to_infix_string(),
        sym_expr,
        value,
        unf_hash,
        ted,
        ted_string,
        ted_hash,
        verified,
        net,
    })
}

/// Dispatch a source fragment by shape, mirroring the kernel-side ingestion
/// order (`prob_kernel::logos::austral_unf`): a whole `module body …` yields
/// its linked `main`; a `function …` declaration yields its body-with-unknowns;
/// otherwise a statement list (`let … return e;`) is tried first and a bare
/// expression is the fallback. A *validation* rejection (recursion,
/// linearity) on a statement list is surfaced as an error, not swallowed as
/// "wrong form".
pub fn translate_austral_any(src: &str) -> Result<UnfTranslation, String> {
    let s = src.trim_start();
    if s.starts_with("module body") {
        return translate_austral_module(src).map(|m| m.main);
    }
    if s.starts_with("function") {
        return translate_austral_function(src).map(|(_name, t)| t);
    }
    match translate_austral(src) {
        Ok(t) => Ok(t),
        Err(e) => {
            if looks_like_statement_list(src) {
                Err(e)
            } else {
                translate_austral_expr(src)
            }
        }
    }
}

/// Heuristic: does the source look like a `let … return …;` statement list
/// (as opposed to a bare expression)?
pub fn looks_like_statement_list(src: &str) -> bool {
    let s = src.trim_start();
    s.starts_with("let ") || s.starts_with("let\t") || s.contains(" return ")
}

/// Graph-level conversion only. Standalone function UNF reports project the
/// body onto named unknowns. Use [`compare_austral_sources`] to check source
/// declarations with their binders and signatures.
/// The conversion check between two reduced translations: `Some(witness)`
/// when their unique normal forms are isomorphic (equal canonical
/// serialization — the same content-addressed identity the pipeline already
/// trusts), `None` when they are not.
///
/// The digest comparison is the fast path; the witness is computed from the
/// two reduced nets the translations already carry, so no reduction is
/// repeated.
pub fn check_equivalence(
    a: &UnfTranslation,
    b: &UnfTranslation,
) -> Result<Option<deltanet::IsomorphismWitness>, String> {
    if a.unf_hash != b.unf_hash {
        return Ok(None);
    }
    let witness = deltanet::isomorphism_witness(&a.net, &b.net)?;
    if witness
        .as_ref()
        .is_some_and(|w| !w.verifies(&a.net, &b.net))
    {
        return Err("conversion witness failed port-by-port verification".into());
    }
    Ok(witness)
}

/// Compare source subjects. Standalone UNF reports display the body of a
/// declaration with named unknowns. A conversion witness must instead cover
/// its binders, under the same ordered input and output annotations.
pub fn compare_austral_sources(a: &str, b: &str) -> Result<SourceComparison, String> {
    let (a, signature_a) = conversion_subject(a)?;
    let (b, signature_b) = conversion_subject(b)?;
    let compatible = match (&signature_a, &signature_b) {
        (Some(sig), None) => sig.returns_literal(b.value.as_ref()),
        (None, Some(sig)) => sig.returns_literal(a.value.as_ref()),
        _ => signature_a == signature_b,
    };
    if !compatible {
        return Err("conversion subjects have incompatible parameter or result types".into());
    }
    let witness = check_equivalence(&a, &b)?;
    Ok(SourceComparison { a, b, witness })
}

pub struct SourceComparison {
    pub a: UnfTranslation,
    pub b: UnfTranslation,
    pub witness: Option<deltanet::IsomorphismWitness>,
}

/// The UL7b comparison: a `why3 extract`-shaped OCaml source against an
/// AustralVM source. The two sides are lowered by different front ends
/// (`ocaml2coreir` / `austral2coreir`), reduced to their unique normal forms,
/// and related by the same checked witness `SourceComparison` uses.
///
/// `ports` is the ordered port list the witness is indexed by — the OCaml
/// function's parameters in declaration order followed by its result — so a
/// report can name the port a disagreement was found at instead of printing a
/// pair of digests.
pub struct OcamlComparison {
    pub ml: UnfTranslation,
    pub austral: UnfTranslation,
    pub witness: Option<deltanet::IsomorphismWitness>,
    pub ports: Vec<String>,
    /// Definitions of the OCaml module that are outside the fragment, with
    /// the reason. They are *not* part of the subject: a call to one is
    /// refused by name, so only unreachable definitions appear here, and the
    /// report prints them instead of dropping them.
    pub skipped: Vec<crate::ocaml_front::Skipped>,
}

impl OcamlComparison {
    /// Both reductions reproduced their own normal form. A comparison of two
    /// unreduced terms is not a claim, so callers report this separately from
    /// `witness.is_some()`.
    pub fn verified(&self) -> bool {
        self.ml.verified && self.austral.verified
    }
}

/// Lower both sides and compare. The OCaml side is the closed `OCaml-DN`
/// fragment ([`crate::ocaml_front`]); anything outside it is an error, never
/// a silently smaller subject. The two signature trees must agree port for
/// port (UL7b.2's A1 discipline): `int`/`Int64` are the same width here, and a
/// mismatch of sort is a call that could not compare, not a verdict of
/// "different".
pub fn compare_ocaml_austral(
    ml_src: &str,
    austral_src: &str,
    entry: Option<&str>,
) -> Result<OcamlComparison, String> {
    let (functions, skipped) = crate::ocaml_front::parse_module_recovering(ml_src)
        .map_err(|e| format!("ocaml2coreir: {e}"))?;
    if functions.is_empty() {
        // Nothing was lowered, so the refusal that explains why is the error —
        // not "0 functions", which would hide the construct's name.
        let reason = skipped
            .first()
            .map(|s| s.reason.clone())
            .unwrap_or_else(|| "no `let` binding found".to_string());
        return Err(format!("ocaml2coreir: {reason}"));
    }
    let selected = match entry {
        Some(name) => match functions.iter().position(|f| f.name == name) {
            Some(index) => index,
            None => {
                if let Some(skip) = skipped.iter().find(|s| s.name.as_deref() == Some(name)) {
                    return Err(format!(
                        "OCaml entry `{name}` is outside the OCaml-DN fragment: {}",
                        skip.reason
                    ));
                }
                return Err(format!("OCaml module has no function `{name}`"));
            }
        },
        None => match functions.iter().position(|f| f.name == "main") {
            Some(index) => index,
            None if functions.len() == 1 => 0,
            None => {
                return Err(format!(
                    "OCaml module defines {} functions; name one with --entry",
                    functions.len()
                ));
            }
        },
    };
    let signature = functions[selected].signature.clone();
    let term = link_at(
        &functions
            .iter()
            .map(|f| (f.name.clone(), f.term.clone()))
            .collect::<Vec<_>>(),
        selected,
    );
    let ml = translate_coreir(&term)?;

    let (austral, austral_signature) = austral_subject(austral_src, entry)?;
    if let Some(austral_signature) = &austral_signature {
        let inputs = austral_signature.inputs();
        let expected: Vec<&str> = signature.inputs.iter().map(|s| s.name()).collect();
        if inputs.len() != expected.len()
            || inputs
                .iter()
                .zip(&expected)
                .any(|(declared, got)| declared != got)
            || austral_signature.result() != signature.result.name()
        {
            return Err(format!(
                "incompatible ports: OCaml {} vs Austral ({}) -> {}",
                signature.describe(),
                inputs.join(", "),
                austral_signature.result()
            ));
        }
    }

    let witness = check_equivalence(&ml, &austral)?;
    Ok(OcamlComparison {
        ml,
        austral,
        witness,
        ports: signature.ports(),
        skipped,
    })
}

pub(crate) fn conversion_subject(
    src: &str,
) -> Result<
    (
        UnfTranslation,
        Option<crate::austral_codegen::parser::Signature>,
    ),
    String,
> {
    austral_subject(src, None)
}

/// The Austral half of a conversion subject, with an optional module entry
/// name. A bare `function …` declaration is its own subject; a `module body …`
/// links its declarations and reduces the named function (`main` by default),
/// so the OCaml-DN side can be pointed at the same one.
pub(crate) fn austral_subject(
    src: &str,
    entry: Option<&str>,
) -> Result<
    (
        UnfTranslation,
        Option<crate::austral_codegen::parser::Signature>,
    ),
    String,
> {
    use crate::austral_codegen::parser::{parse_declaration, parse_module_declarations};
    let src = src.trim_start();
    if src.starts_with("function") {
        let (name, term, signature) = parse_declaration(src)?;
        if let Some(entry) = entry
            && entry != name
        {
            return Err(format!(
                "entry `{entry}` is not the declared function `{name}`"
            ));
        }
        validate_body(&[name.clone()].into(), &name, &term)?;
        return Ok((translate_coreir(&term)?, Some(signature)));
    }
    if src.starts_with("module body") {
        let (_, declarations) = parse_module_declarations(src)?;
        let (funcs, mut signatures): (Vec<_>, Vec<_>) = declarations
            .into_iter()
            .map(|(name, term, signature)| ((name, term), signature))
            .unzip();
        validate_module(&funcs)?;
        if funcs.is_empty() {
            return Err("module has no entry function to compare".into());
        }
        let selected = match entry {
            Some(name) => funcs
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| format!("module has no function `{name}`"))?,
            None => funcs
                .iter()
                .position(|(name, _)| name == "main")
                .unwrap_or(0),
        };
        // `link_at` reduces the selected function, so a module that also has a
        // function literally named `main` cannot shadow the named entry.
        return Ok((
            translate_coreir(&link_at(&funcs, selected))?,
            Some(signatures.swap_remove(selected)),
        ));
    }
    Ok((translate_austral_any(src)?, None))
}

/// Translate an Austral source fragment (statement list: `let`s then
/// `return <expr>;` — the emitter dialect) to its unique normal form.
/// The statement list is validated for totality & linearity first (Phase 1.3)
/// — there are no defined functions in scope, so any call is an unknown.
pub fn translate_austral(src: &str) -> Result<UnfTranslation, String> {
    let ir = parse_austral_statements(src)?;
    let names = std::collections::HashSet::new();
    validate_body(&names, "<top-level>", &ir)?;
    translate_coreir(&ir)
}

/// Translate a single Austral expression (e.g. `"(2 + 3) * 4"` or
/// `"(x + 3)"`) to its unique normal form.
pub fn translate_austral_expr(src: &str) -> Result<UnfTranslation, String> {
    let ir = crate::austral_codegen::parse_austral_expr(src)?;
    translate_coreir(&ir)
}

/// Compile `ir` to a net, reduce it, and return the symbolic readback +
/// UNF hash.
/// Reduce a second time and require the identity to be reproduced.
///
/// This used to call `reduce_once(ir)` twice on the *same* `ir` and compare.
/// Every step of that path is deterministic — the active-pair stack is a
/// `Vec`, the free list is LIFO, `readback` uses hash sets only as a visited
/// guard — so the two results were the same value by construction and `verified`
/// could only ever be `true`. The whole trust gate rested on it:
/// `formalize_node_verified` retries on `!verified`, `LemmaStore::insert`
/// refuses unverified lemmas, and `is_trustworthy()` maps it to exit code 0 vs 2.
///
/// What it checks now is a genuine property: that the reduced net is a **fixed
/// point** — reducing it again changes nothing. That is not full confluence, and
/// the docs should not pretend it is; confluence is what
/// `logos/lean/Confluence.lean` machine-verifies over the finite state space.
/// This is the cheap local check that the reducer actually finished: when
/// `reduce` used to bail at the iteration cap and return `Ok`, the net still had
/// work left, and this catches it.
fn second_pass_agrees(ir: &CoreIR, first_hash: &str) -> Result<bool, String> {
    let (_second_sym, second_hash, _second_net) = reduce_once(ir)?;
    if second_hash != first_hash {
        return Ok(false);
    }
    // Fixed point: the *reduced* net must not change under further reduction.
    let mut net = deltanet::compile_to_net(ir)?;
    deltanet::reduce(&mut net)?;
    let before = deltanet::unf_hash_string(&net)?;
    deltanet::reduce(&mut net)?;
    Ok(deltanet::unf_hash_string(&net)? == before)
}

fn reduce_once(ir: &CoreIR) -> Result<(SymExpr, String, deltanet::Net), String> {
    let mut net = deltanet::compile_to_net(ir)?;
    deltanet::reduce(&mut net)?;
    let sym = deltanet::sym_readback(&net)?;
    let hash = deltanet::unf_hash_string(&net)?;
    Ok((sym, hash, net))
}

/// Peel the outer lambda(s) off a function term, leaving the body with the
/// parameters as **free** unknowns (`CoreIR::Var` → deltanet `Entity`). This
/// is how a function definition is translated: its computation stays
/// symbolic (`Add64(x, 1)`) until the parameters are known.
pub fn strip_lams(term: &CoreIR) -> CoreIR {
    match term {
        CoreIR::Lam(_, body) => strip_lams(body),
        other => other.clone(),
    }
}

/// Rename the free occurrences of `from` to `to`, stopping at a rebinding.
///
/// Substitution into a function body has to be capture-avoiding: two functions
/// written by hand both name their parameter `x`, and inlining one into the
/// other would capture the caller's `x` (measured: `main(x) is return f(x)` with
/// `f(x) is return (x + 1)` failed to translate at all, and the readback of a
/// single-function module showed a `(lam x0 <cycle>)` where a variable belonged).
fn rename_free(term: &CoreIR, from: &str, to: &str) -> CoreIR {
    fn go(t: &CoreIR, from: &str, to: &str) -> CoreIR {
        match t {
            CoreIR::Var(name) => {
                if name == from {
                    CoreIR::Var(to.to_string())
                } else {
                    t.clone()
                }
            }
            CoreIR::Lit(_) => t.clone(),
            CoreIR::Con(tag, args) => {
                CoreIR::Con(*tag, args.iter().map(|a| go(a, from, to)).collect())
            }
            CoreIR::Prim(op, args) => {
                CoreIR::Prim(*op, args.iter().map(|a| go(a, from, to)).collect())
            }
            CoreIR::App(f, a) => CoreIR::App(Box::new(go(f, from, to)), Box::new(go(a, from, to))),
            CoreIR::Lam(id, body) => {
                if id == from {
                    // Shadowed: the inner binder owns this name.
                    t.clone()
                } else {
                    CoreIR::Lam(id.clone(), Box::new(go(body, from, to)))
                }
            }
            CoreIR::Let(id, v, body) => CoreIR::Let(
                id.clone(),
                Box::new(go(v, from, to)),
                Box::new(if id == from {
                    *body.clone()
                } else {
                    go(body, from, to)
                }),
            ),
            CoreIR::Match(s, arms) => CoreIR::Match(
                Box::new(go(s, from, to)),
                arms.iter()
                    .map(|(p, b)| (p.clone(), go(b, from, to)))
                    .collect(),
            ),
            CoreIR::Fold(f, i, l) | CoreIR::Ite(f, i, l) => {
                let (f, i, l) = (go(f, from, to), go(i, from, to), go(l, from, to));
                match t {
                    CoreIR::Ite(..) => CoreIR::Ite(Box::new(f), Box::new(i), Box::new(l)),
                    _ => CoreIR::Fold(Box::new(f), Box::new(i), Box::new(l)),
                }
            }
            CoreIR::Clone(id, a, b, body) => CoreIR::Clone(
                if id == from {
                    to.to_owned()
                } else {
                    id.clone()
                },
                a.clone(),
                b.clone(),
                if a == from || b == from {
                    body.clone()
                } else {
                    Box::new(go(body, from, to))
                },
            ),
            CoreIR::Drop(id, body) => CoreIR::Drop(
                if id == from {
                    to.to_owned()
                } else {
                    id.clone()
                },
                Box::new(go(body, from, to)),
            ),
        }
    }
    go(term, from, to)
}

/// Alpha-rename every function's parameters to names unique to that function,
/// so linking is capture-avoiding without depending on how the source spelled
/// its parameters.
fn uniquify_params(funcs: &[(String, CoreIR)]) -> Vec<(String, CoreIR)> {
    funcs
        .iter()
        .map(|(name, term)| {
            // Peel the spine first: re-wrapping a λ inside the loop peels nothing
            // and spins forever (measured: every module translation hung).
            let mut params: Vec<String> = Vec::new();
            let mut body = term.clone();
            while let CoreIR::Lam(param, inner) = body {
                params.push(param);
                body = *inner;
            }
            let mut t = body;
            for (idx, param) in params.iter().enumerate().rev() {
                let fresh = format!("$param:{name}:{idx}");
                t = CoreIR::Lam(fresh.clone(), Box::new(rename_free(&t, param, &fresh)));
            }
            (name.clone(), t)
        })
        .collect()
}

/// `term[name := arg]`, capture-avoiding.
///
/// The binder is alpha-renamed when `arg` has a free variable the binder would
/// capture, which is what makes substitution safe under nested `let`/`λ`.
fn subst(term: &CoreIR, name: &str, arg: &CoreIR, counter: &mut usize) -> CoreIR {
    match term {
        CoreIR::Var(n) => {
            if n == name {
                arg.clone()
            } else {
                term.clone()
            }
        }
        CoreIR::Lit(_) => term.clone(),
        CoreIR::Con(tag, args) => CoreIR::Con(
            *tag,
            args.iter().map(|a| subst(a, name, arg, counter)).collect(),
        ),
        CoreIR::Prim(op, args) => CoreIR::Prim(
            *op,
            args.iter().map(|a| subst(a, name, arg, counter)).collect(),
        ),
        CoreIR::App(f, a) => CoreIR::App(
            Box::new(subst(f, name, arg, counter)),
            Box::new(subst(a, name, arg, counter)),
        ),
        CoreIR::Lam(p, body) => {
            if p == name {
                return term.clone();
            }
            if crate::core_ir::free_variables(arg).contains(p) {
                *counter += 1;
                let fresh = format!("{p}__b{counter}");
                let renamed = rename_free(body, p, &fresh);
                return CoreIR::Lam(fresh, Box::new(subst(&renamed, name, arg, counter)));
            }
            CoreIR::Lam(p.clone(), Box::new(subst(body, name, arg, counter)))
        }
        CoreIR::Let(p, v, body) => {
            let v2 = subst(v, name, arg, counter);
            if p == name {
                return CoreIR::Let(p.clone(), Box::new(v2), body.clone());
            }
            if crate::core_ir::free_variables(arg).contains(p) {
                *counter += 1;
                let fresh = format!("{p}__b{counter}");
                let renamed = rename_free(body, p, &fresh);
                return CoreIR::Let(
                    fresh,
                    Box::new(v2),
                    Box::new(subst(&renamed, name, arg, counter)),
                );
            }
            CoreIR::Let(
                p.clone(),
                Box::new(v2),
                Box::new(subst(body, name, arg, counter)),
            )
        }
        CoreIR::Match(s, arms) => CoreIR::Match(
            Box::new(subst(s, name, arg, counter)),
            arms.iter()
                .map(|(p, b)| (p.clone(), subst(b, name, arg, counter)))
                .collect(),
        ),
        CoreIR::Fold(f, i, l) => CoreIR::Fold(
            Box::new(subst(f, name, arg, counter)),
            Box::new(subst(i, name, arg, counter)),
            Box::new(subst(l, name, arg, counter)),
        ),
        CoreIR::Ite(cond, yes, no) => CoreIR::Ite(
            Box::new(subst(cond, name, arg, counter)),
            Box::new(subst(yes, name, arg, counter)),
            Box::new(subst(no, name, arg, counter)),
        ),
        CoreIR::Clone(id, a, b, body) => CoreIR::Clone(
            id.clone(),
            a.clone(),
            b.clone(),
            Box::new(subst(body, name, arg, counter)),
        ),
        CoreIR::Drop(id, body) => {
            CoreIR::Drop(id.clone(), Box::new(subst(body, name, arg, counter)))
        }
    }
}

/// Beta-reduce one application: `(λp. b) a` → `b[p := a]`.
fn beta_apply(func: &CoreIR, arg: &CoreIR) -> CoreIR {
    match func {
        CoreIR::Lam(p, body) => {
            let mut counter = 0usize;
            subst(body, p, arg, &mut counter)
        }
        other => CoreIR::App(Box::new(other.clone()), Box::new(arg.clone())),
    }
}

/// Link a module's function definitions into a single closed term: every
/// call to a defined function (`CoreIR::Var(f)`) is replaced by the function's
/// lambda and beta-reduced here, because the net reducer does not reduce under a
/// binder. The subset is non-recursive, so substitution terminates. Returns the
/// linked `main` (or the first function when no `main` is defined).
pub fn link_functions(funcs: &[(String, CoreIR)]) -> CoreIR {
    let entry = funcs.iter().position(|(n, _)| n == "main").unwrap_or(0);
    link_at(funcs, entry)
}

/// Link a module whose entry function is selected by position.
///
/// `link_functions` prefers a function literally named `main`; a conversion
/// subject can instead name its entry (`--entry`), and then the position is
/// the entry — a second, differently named function must not shadow it.
pub fn link_at(funcs: &[(String, CoreIR)], entry: usize) -> CoreIR {
    let funcs = uniquify_params(funcs);
    let env: HashMap<String, CoreIR> = funcs.iter().cloned().collect();
    let main = funcs
        .get(entry)
        .map(|(_, t)| t.clone())
        .unwrap_or_else(|| CoreIR::Lit(Literal::Int64(0)));
    rewrite_calls(&main, &env)
}

/// Remove module definitions shadowed by local binders during inlining.
fn rewrite_bound(body: &CoreIR, env: &HashMap<String, CoreIR>, names: &[&String]) -> CoreIR {
    if names.iter().any(|name| env.contains_key(*name)) {
        let mut local = env.clone();
        for name in names {
            local.remove(*name);
        }
        rewrite_calls(body, &local)
    } else {
        rewrite_calls(body, env)
    }
}

fn rewrite_calls(term: &CoreIR, env: &HashMap<String, CoreIR>) -> CoreIR {
    match term {
        CoreIR::Var(name) => env
            .get(name)
            .cloned()
            .unwrap_or_else(|| CoreIR::Var(name.clone())),
        CoreIR::Lit(_) => term.clone(),
        CoreIR::Con(tag, args) => {
            CoreIR::Con(*tag, args.iter().map(|a| rewrite_calls(a, env)).collect())
        }
        CoreIR::Lam(id, body) => CoreIR::Lam(id.clone(), Box::new(rewrite_bound(body, env, &[id]))),
        CoreIR::App(f, a) => {
            let f2 = rewrite_calls(f, env);
            let a2 = rewrite_calls(a, env);
            // Inline the call here rather than leaving a redex: the net reducer
            // does not reduce under a binder, so a call inside a λ stayed an
            // `App(Lam .., x)` all the way to readback (`(lam x0 (Add64
            // (lam x0 <cycle>) 1))`).
            match &f2 {
                CoreIR::Lam(..) => rewrite_calls(&beta_apply(&f2, &a2), env),
                _ => CoreIR::App(Box::new(f2), Box::new(a2)),
            }
        }
        CoreIR::Let(id, value, body) => CoreIR::Let(
            id.clone(),
            Box::new(rewrite_calls(value, env)),
            Box::new(rewrite_bound(body, env, &[id])),
        ),
        CoreIR::Match(s, arms) => CoreIR::Match(
            Box::new(rewrite_calls(s, env)),
            arms.iter()
                .map(|(p, b)| {
                    let crate::core_ir::Pattern::Tag(_, names) = p;
                    (
                        p.clone(),
                        rewrite_bound(b, env, &names.iter().collect::<Vec<_>>()),
                    )
                })
                .collect(),
        ),
        CoreIR::Fold(f, i, l) => CoreIR::Fold(
            Box::new(rewrite_calls(f, env)),
            Box::new(rewrite_calls(i, env)),
            Box::new(rewrite_calls(l, env)),
        ),
        CoreIR::Ite(cond, yes, no) => CoreIR::Ite(
            Box::new(rewrite_calls(cond, env)),
            Box::new(rewrite_calls(yes, env)),
            Box::new(rewrite_calls(no, env)),
        ),
        CoreIR::Clone(id, id1, id2, body) => CoreIR::Clone(
            id.clone(),
            id1.clone(),
            id2.clone(),
            Box::new(rewrite_bound(body, env, &[id1, id2])),
        ),
        CoreIR::Drop(id, body) => CoreIR::Drop(id.clone(), Box::new(rewrite_calls(body, env))),
        CoreIR::Prim(op, args) => {
            CoreIR::Prim(*op, args.iter().map(|a| rewrite_calls(a, env)).collect())
        }
    }
}

/// The translation of a whole AustralVM module: per-function symbolic
/// forms plus the linked, reduced `main`.
#[derive(Debug, Clone)]
pub struct ModuleTranslation {
    pub module_name: String,
    /// Each function, translated with its parameters as unknowns (the
    /// body-with-free-variables symbolic form).
    pub functions: Vec<(String, UnfTranslation)>,
    /// The linked `main` (calls inlined), reduced to its unique normal form:
    /// a closed module yields the numerical result.
    pub main: UnfTranslation,
}

/// Translate a single Austral function declaration: `function f(x: T): T is
/// <stmts> end;` → its body-with-unknowns symbolic form (e.g. `(Add64 x 1)`).
/// The body is validated for totality & linearity first (Phase 1.3).
pub fn translate_austral_function(src: &str) -> Result<(String, UnfTranslation), String> {
    let (name, term) = parse_austral_function(src)?;
    // The function body is the lambda chain peeled off; validate the whole
    // term with the single function name in scope (self-calls rejected).
    let mut names = std::collections::HashSet::new();
    names.insert(name.clone());
    validate_body(&names, &name, &term)?;
    let t = translate_coreir(&strip_lams(&term))?;
    Ok((name, t))
}

/// Translate a single Rust function of the M2 fragment ([`crate::rust_front`])
/// into its body-with-unknowns symbolic form — the Rust twin of
/// [`translate_austral_function`]: parameters are peeled off and left as
/// unknowns, and the totality/linearity validator runs on the term.
pub fn translate_rust_function(src: &str) -> Result<(String, UnfTranslation), String> {
    let (name, term) = crate::rust_front::lower_rust_function(src)?;
    let mut names = std::collections::HashSet::new();
    names.insert(name.clone());
    validate_body(&names, &name, &term)?;
    let t = translate_coreir(&strip_lams(&term))?;
    Ok((name, t))
}

/// A Rust source against an Austral one: the two sides are lowered by their
/// own front ends (`rust_front` / `austral_codegen`), reduced to their unique
/// normal forms, and related by the same checked witness
/// [`check_equivalence`] uses. This is the differential check on M2's
/// fragment: the Rust source the loop is given against the Austral module the
/// gates compare against.
pub struct RustComparison {
    /// The function both sides lowered (the name comes from the Rust source).
    pub function: String,
    pub rust: UnfTranslation,
    pub austral: UnfTranslation,
    pub witness: Option<deltanet::IsomorphismWitness>,
}

impl RustComparison {
    /// Both reductions reproduced their own normal form.
    pub fn verified(&self) -> bool {
        self.rust.verified && self.austral.verified
    }
}

/// Lower both sides and compare. `entry` may name the Rust function, and when
/// given it must be the one the file defines. Anything outside either
/// fragment is an error, never a silently smaller subject; an Austral source
/// with no function of that name is an error too.
pub fn compare_rust_austral(
    rust_src: &str,
    austral_src: &str,
    entry: Option<&str>,
) -> Result<RustComparison, String> {
    let (function, rust_term) = crate::rust_front::lower_rust_function(rust_src)?;
    if let Some(want) = entry
        && want != function
    {
        return Err(format!(
            "the Rust source defines `{}`, not `{want}`",
            function
        ));
    }
    let mut names = std::collections::HashSet::new();
    names.insert(function.clone());
    validate_body(&names, &function, &rust_term)?;
    let rust = translate_coreir(&strip_lams(&rust_term))?;

    let austral = austral_comparison_subject(austral_src, &function)?;
    let witness = check_equivalence(&rust, &austral)?;
    Ok(RustComparison {
        function,
        rust,
        austral,
        witness,
    })
}

/// The Austral side of [`compare_rust_austral`]: a `module body …` is parsed
/// and validated as a module (so a `main` that calls the function is legal),
/// a single `function …` declaration is validated on its own. The named
/// function is then translated with its parameters as unknowns.
fn austral_comparison_subject(src: &str, function: &str) -> Result<UnfTranslation, String> {
    let trimmed = src.trim_start();
    let term = if trimmed.starts_with("module body") {
        let (_module, funcs) = parse_austral_module(src)?;
        validate_module(&funcs)?;
        funcs
            .iter()
            .find(|(name, _)| name == function)
            .map(|(_, term)| term.clone())
            .ok_or_else(|| format!("the Austral module has no function `{function}`"))?
    } else {
        let (name, term) = parse_austral_function(src)?;
        if name != function {
            return Err(format!(
                "the Austral function is `{name}`, not `{function}`"
            ));
        }
        let mut names = std::collections::HashSet::new();
        names.insert(name.clone());
        validate_body(&names, &name, &term)?;
        term
    };
    translate_coreir(&strip_lams(&term))
}

/// Translate a whole AustralVM module body to DeltaNets: every function is
/// validated (totality & linearity) then reduced to its symbolic unique
/// normal form, and the linked `main` is reduced to a value when the module
/// is closed.
pub fn translate_austral_module(src: &str) -> Result<ModuleTranslation, String> {
    let (module_name, funcs) = parse_austral_module(src)?;
    validate_module(&funcs)?;
    let mut functions = Vec::with_capacity(funcs.len());
    for (fname, term) in &funcs {
        let t = translate_coreir(&strip_lams(term))?;
        functions.push((fname.clone(), t));
    }
    let main_ir = link_functions(&funcs);
    let main = translate_coreir(&main_ir)?;
    Ok(ModuleTranslation {
        module_name,
        functions,
        main,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ir::PrimOp;

    #[test]
    fn closed_austral_arithmetic_yields_value() {
        // `let x: Int64 = 2; return ((x + 3) * 4);` — closed → 20.
        let t = translate_austral("let x: Int64 = 2; return ((x + 3) * 4);").unwrap();
        assert!(t.is_closed());
        assert_eq!(t.value, Some(Literal::Int64(20)));
        assert!(t.verified);
        assert!(!t.unf_hash.is_empty());
        assert_eq!(t.infix, "20");
    }

    #[test]
    fn add_two_64bit_integers() {
        // The user-level example: ADD of two 64-bit integers → 5.
        let t = translate_austral_expr("(2 + 3)").unwrap();
        assert_eq!(t.value, Some(Literal::Int64(5)));
        assert_eq!(t.infix, "5");
        assert!(t.verified);
    }

    #[test]
    fn open_term_stays_symbolic() {
        // x + 3 with unknown x: the ADD remains a visible symbolic
        // operation; no value.
        let t = translate_austral_expr("(x + 3)").unwrap();
        assert!(!t.is_closed());
        assert_eq!(t.value, None);
        assert_eq!(t.infix, "(x + 3)");
        assert!(t.verified);
        // And a closed subterm inside an open term is still evaluated: the
        // reducer folds `2 * 3` inside `x + (2 * 3)` → `(x + 6)`.
        let t2 = translate_austral_expr("(x + (2 * 3))").unwrap();
        assert_eq!(t2.infix, "(x + 6)");
    }

    #[test]
    fn f64_and_bool_calculation() {
        let t = translate_austral_expr("(1.5 + 2.25)").unwrap();
        assert_eq!(t.value, Some(Literal::F64(3.75)));
        let t2 = translate_austral_expr("(5 > 2)").unwrap();
        assert_eq!(t2.value, Some(Literal::Bool(true)));
    }

    #[test]
    fn confluence_repeat_translation() {
        let a = translate_austral_expr("((2 + 3) * 4)").unwrap();
        let b = translate_austral_expr("((2 + 3) * 4)").unwrap();
        assert_eq!(a.unf_hash, b.unf_hash);
        assert_eq!(a.sym_expr, b.sym_expr);
    }

    #[test]
    fn round_trip_coreir_emit_parse_unf() {
        // The translation is round-trip stable: CoreIR → Austral (reduced) →
        // parse → UNF is identical to the direct CoreIR → UNF.
        use crate::austral_codegen::emit_austral_reduced;
        let ir = CoreIR::Prim(
            PrimOp::Add64,
            vec![
                CoreIR::Lit(Literal::Int64(2)),
                CoreIR::Lit(Literal::Int64(3)),
            ],
        );
        let direct = translate_coreir(&ir).unwrap();
        let emitted = emit_austral_reduced(&ir);
        // The reduced emission contains the folded literal.
        assert!(emitted.contains("return 5;"), "{emitted}");
        let reparsed = parse_austral_statements(&extract_body(&emitted)).unwrap();
        let round = translate_coreir(&reparsed).unwrap();
        assert_eq!(round.unf_hash, direct.unf_hash);
        assert_eq!(round.value, Some(Literal::Int64(5)));
    }

    fn extract_body(module: &str) -> String {
        // Pull out everything between `is` and `end;` of logos_main — the
        // statement list the parser accepts. The signature is
        // `function logos_main(): Int64 is\n`, so the body begins after
        // the `is\n` marker.
        let start = module.find("function logos_main").unwrap();
        let tail = &module[start..];
        let is_pos = tail.find("is\n").unwrap();
        let end_pos = tail.find("end;").unwrap();
        module[start + is_pos + 3..start + end_pos].to_string()
    }

    /// A `match` on each side of the bridge, applied to a constructor, has to
    /// *evaluate*: the arm is chosen by tag, the payload is spliced onto the
    /// binder, and the projection's discarded field reaches an `Era`. Both
    /// fronts emit the same `Match` agent, so an applied split is a value and
    /// not a stuck term with two equal hashes.
    #[test]
    fn an_applied_match_reduces_to_the_selected_arm() {
        let src = "module body TagPick is\n\
                   function pick(v: verdict, fallback: Int64): Int64 is\n\
                       return match v with\n\
                           | Tag 0 -> fallback\n\
                           | Tag 1(code) -> code\n\
                           end;\n\
                   end;\n\
                   function main(): Int64 is\n\
                       return pick(Tag 1(7), 0);\n\
                   end;\n\
                   end module body.\n";
        let module = translate_austral_module(src).unwrap();
        assert_eq!(module.main.value, Some(Literal::Int64(7)));
        assert!(module.main.verified);

        // The other arm, and a projection that drops one field.
        let src = "module body TagZero is\n\
                   function pick(v: verdict, fallback: Int64): Int64 is\n\
                       return match v with\n\
                           | Tag 0 -> fallback\n\
                           | Tag 1(code) -> code\n\
                           end;\n\
                   end;\n\
                   function main(): Int64 is\n\
                       return pick(Tag 0, 5);\n\
                   end;\n\
                   end module body.\n";
        let module = translate_austral_module(src).unwrap();
        assert_eq!(module.main.value, Some(Literal::Int64(5)));
    }

    #[test]
    fn translate_function_body_stays_symbolic() {
        // f(x) = x + 1 — the parameter is an unknown, so the translation is
        // the symbolic ADD of two 64-bit integers, not a value.
        let (name, t) =
            translate_austral_function("function f(x: Int64): Int64 is return (x + 1); end;")
                .unwrap();
        assert_eq!(name, "f");
        assert!(!t.is_closed());
        assert_eq!(t.value, None);
        assert_eq!(t.infix, "(x + 1)");
        assert!(t.verified);
    }

    #[test]
    fn translate_closed_module_reduces_main_to_value() {
        // The australVM software shape: two functions, main calling add.
        let src = "module body Probe is\n\
                   function add(x: Int64): Int64 is\n\
                       return (x + 1);\n\
                   end;\n\
                   function main(): Int64 is\n\
                       return add(41);\n\
                   end;\n\
               end module body.\n";
        let m = translate_austral_module(src).unwrap();
        assert_eq!(m.module_name, "Probe");
        assert_eq!(m.functions.len(), 2);
        // add stays symbolic (unknown parameter).
        assert_eq!(m.functions[0].1.infix, "(x + 1)");
        // main is linked (add inlined) and closed: add(41) → 42.
        assert!(m.main.is_closed());
        assert_eq!(m.main.value, Some(Literal::Int64(42)));
        assert!(m.main.verified);
    }

    #[test]
    fn module_call_with_a_parameter_inlines_without_capture() {
        // Both functions name their parameter `x`. Linking used to capture the
        // caller's `x` (and then fail to translate at all); with alpha-renaming
        // and beta-reduction in the linker, `main(x) = f(x)` is `main(x) = x+1`.
        let calling = "module body Probe is\n\
                       function f(x: Int64): Int64 is\n\
                           return (x + 1);\n\
                       end;\n\
                       function main(x: Int64): Int64 is\n\
                           return f(x);\n\
                       end;\n\
                   end module body.\n";
        let inlined = "module body Probe is\n\
                       function main(x: Int64): Int64 is\n\
                           return (x + 1);\n\
                       end;\n\
                   end module body.\n";
        let a = translate_austral_module(calling).unwrap();
        let b = translate_austral_module(inlined).unwrap();
        assert_eq!(a.main.unf_hash, b.main.unf_hash);
        assert!(!a.main.is_closed());
    }

    #[test]
    fn module_call_beta_reduces_a_parameterised_callee() {
        // The reduced term must not still contain a redex: `f(2)` where
        // `f(x) = x + 1` is 3, and a call left for the net reducer would keep
        // the application node (the net reducer does not reduce under a binder).
        let src = "module body Probe is\n\
                   function f(x: Int64): Int64 is\n\
                       return (x + 1);\n\
                   end;\n\
                   function main(): Int64 is\n\
                       return f(2);\n\
                   end;\n\
               end module body.\n";
        let m = translate_austral_module(src).unwrap();
        assert_eq!(m.main.value, Some(Literal::Int64(3)));
    }

    #[test]
    fn a_bound_variable_reads_back_as_a_variable() {
        // A λ's aux slot 1 is its bound variable; the symbolic readback used to
        // follow it into the body and report `(lam x0 <cycle>)` instead of the
        // variable, so `main(x) = x + 1` printed a term it is not.
        let src = "module body Probe is\n\
                   function main(x: Int64): Int64 is\n\
                       return (x + 1);\n\
                   end;\n\
               end module body.\n";
        let m = translate_austral_module(src).unwrap();
        let printed = m.main.sym_expr.to_prefix_string();
        assert!(!printed.contains("cycle"), "printed a cycle: {printed}");
        assert!(printed.contains("Add64"), "lost the body: {printed}");
        assert!(
            printed.matches("lam").count() == 1,
            "a variable occurrence read back as an abstraction: {printed}"
        );
    }
}
