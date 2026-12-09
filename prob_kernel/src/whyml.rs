//! WhyML codegen + Why3 verification seam (S36, the Why3 cycle).
//!
//! The kernel produces **WhyML** programs that the external Why3 toolchain
//! verifies and extracts to OCaml modules which extend the australVM
//! compiler — closing the loop where the probability kernel supplies the
//! compiler extension that compiles the modules calling the probability
//! kernel (see `docs/WHYML_CYCLE.md`).
//!
//! License seam (identical to the Cadabra2 coupling in `symbolic.rs`):
//! Why3 is LGPL-2.1 and is invoked only as a **subprocess** (`why3`), so the
//! Apache-2.0 Rust binary never links against it. The extracted OCaml is a
//! mechanical translation of the *user's* WhyML program (an independent
//! work, Apache-able), not of Why3's own code.
//!
//! The default emitted program is the **authorization gate**: the kernel's
//! own grant-subset semantics (`GrantSet::is_subset_of`, S21 — capability
//! non-escalation) written in WhyML with a postcondition that Why3 proves:
//!
//! ```text
//! authorize grants required = True  <->  required ⊆ grants
//! ```
//!
//! plus the subset lattice lemmas (reflexivity, transitivity — the "no
//! escalation path" theorem). Extraction is semantics-preserving, so the
//! OCaml module the australVM compiler loads satisfies the property by
//! construction. `WhymlOp::Prove` additionally runs `why3 prove` and reduces
//! the outcome to a boolean verdict (all goals discharged?).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use unfer_protocol::{WhymlOp, WhymlReport, WhymlSpec};

use crate::error::KernelError;
use crate::hwprofile::{Footprint, MemSpace};
use crate::usmk::{CrtFrame, Enclosure, GramWitness, ProbVec, Rat, UsmkError};

/// Env var overriding the Why3 binary location.
pub const WHY3_CLI_ENV: &str = "WHY3_CLI";

/// Number of proof obligations the default (authorization gate) program
/// declares: the two subset lemmas (reflexive, transitive), the `mem`
/// postcondition (Why3 1.8 rejects the logical `Mem.mem` predicate in
/// program code, so a program-level `mem` function links the two), plus the
/// two postconditions (`authorize` and the gate entrypoint).
pub const PROOF_OBLIGATIONS: usize = 5;

/// Number of proof obligations the NPU DMA gate program declares: the
/// `dma_ok` postcondition (soundness+completeness of the SRAM bound) and the
/// gate entrypoint's postcondition. Both are linear integer arithmetic that
/// alt-ergo discharges directly.
pub const NPU_PROOF_OBLIGATIONS: usize = 2;

/// The proof-obligation count for the spec's program.
pub fn proof_obligations_of(spec: &WhymlSpec) -> usize {
    match spec.program {
        unfer_protocol::WhymlProgram::AuthorizeGate => PROOF_OBLIGATIONS,
        unfer_protocol::WhymlProgram::NpuDmaGate => NPU_PROOF_OBLIGATIONS,
    }
}

/// Locate the `why3` binary: `WHY3_CLI` env override, then PATH.
pub fn why3_cli_path() -> Option<PathBuf> {
    if let Ok(over) = std::env::var(WHY3_CLI_ENV)
        && !over.is_empty()
    {
        return Some(PathBuf::from(over));
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join("why3");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// True iff a `why3` binary is discoverable.
pub fn why3_available() -> bool {
    why3_cli_path().is_some()
}

/// Is `s` a valid WhyML identifier (`[A-Za-z_][A-Za-z0-9_]*`)?
fn valid_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Validate a `uk_*`/`uz_*` symbol name against the kernel's own registry.
/// The emission refuses to produce a gate for a symbol the kernel does not
/// know — the kernel's knowledge (the symbol census) bounds the codegen.
fn registered_symbol(name: &str) -> Result<(), KernelError> {
    if unfer_protocol::symbols::SymbolRecord::by_name(name).is_none() {
        return Err(KernelError::WhymlInvalid {
            reason: format!(
                "`{name}` is not a registered kernel symbol (see unfer_protocol::symbols::SYMBOL_REGISTRY)"
            ),
        });
    }
    Ok(())
}

/// Validate the spec and normalize the module/function identifiers.
fn validate(spec: &WhymlSpec) -> Result<(), KernelError> {
    let bad = |what: &str, v: &str| KernelError::WhymlInvalid {
        reason: format!("{what} `{v}` is not a valid WhyML identifier"),
    };
    if !valid_identifier(&spec.module_name) {
        return Err(bad("module_name", &spec.module_name));
    }
    if !valid_identifier(&spec.function_name) {
        return Err(bad("function_name", &spec.function_name));
    }
    for g in &spec.grants {
        registered_symbol(g)?;
    }
    for r in &spec.required {
        registered_symbol(r)?;
    }
    for e in &spec.kernel_externals {
        registered_symbol(e)?;
    }
    Ok(())
}

/// The full WhyML pipeline: emit, and optionally verify with `why3 prove`.
///
/// [`WhymlOp::Emit`] is pure — it always succeeds for a valid spec.
/// [`WhymlOp::Prove`] additionally requires the external `why3` binary
/// ([`KernelError::WhymlUnavailable`] when missing) and runs the prover.
pub fn whyml_emit(spec: &WhymlSpec) -> Result<WhymlReport, KernelError> {
    validate(spec)?;
    let obligations = proof_obligations_of(spec);
    let whyml = build_mlw(spec);
    let sha256 = hex::encode(Sha256::digest(whyml.as_bytes()));
    match spec.op {
        WhymlOp::Emit => Ok(WhymlReport {
            whyml,
            sha256,
            proof_obligations: obligations,
            verified: None,
            error: None,
            engine_ms: 0,
        }),
        WhymlOp::Prove => {
            let cli = why3_cli_path().ok_or_else(|| KernelError::WhymlUnavailable {
                reason: format!("why3 not found (set {WHY3_CLI_ENV} or install the why3 package)"),
            })?;
            let (verified, err, engine_ms) =
                prove_with_cli(&cli, &whyml, obligations, spec.timeout_ms)?;
            Ok(WhymlReport {
                whyml,
                sha256,
                proof_obligations: obligations,
                verified: Some(verified),
                error: err,
                engine_ms,
            })
        }
    }
}

/// Run `why3 prove -P alt-ergo` on the emitted program and reduce the output
/// to a boolean verdict (every declared goal proved by the prover).
///
/// `why3 prove` prints one line per goal (e.g. `...: Valid`) followed by a
/// summary; a missing/unconfigured prover produces a non-"Valid" line. The
/// verdict is `verified` iff at least `PROOF_OBLIGATIONS` goals report
/// `Valid` and no goal reports `Invalid`/`Failure`/`Timeout`.
fn prove_with_cli(
    cli: &PathBuf,
    whyml: &str,
    expected_goals: usize,
    timeout_ms: u64,
) -> Result<(bool, Option<String>, u64), KernelError> {
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    // `(pid, ms)` alone collides when two proofs start in the same
    // millisecond (they did: three ul2 tests proving in parallel wrote and read
    // one file, and why3 reported a syntax error from a half-written program).
    // The sequence number makes each invocation's file its own.
    static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "unfer_whyml_{}_{}_{}.mlw",
        std::process::id(),
        started,
        seq
    ));
    let mut file = std::fs::File::create(&path).map_err(|e| KernelError::WhymlInvalid {
        reason: format!("failed to create temp .mlw: {e}"),
    })?;
    file.write_all(whyml.as_bytes())
        .map_err(|e| KernelError::WhymlInvalid {
            reason: format!("failed to write temp .mlw: {e}"),
        })?;
    let _ = file.sync_all();

    // An explicit, short per-goal timelimit. A goal that is *false* costs the
    // whole limit (there is nothing for the prover to find), so this is what
    // bounds a falsification test on a slower engine: measured on why3 1.7.2 +
    // alt-ergo 2.5.4 an unprovable ground word goal runs to the limit instead
    // of returning early, while the true goals of this fragment close in
    // milliseconds on every version tried (1.7.2/2.5.4 and 1.8.2/2.6.3).
    let timelimit = (timeout_ms / 1000).clamp(1, 5).to_string();
    let child = Command::new(cli)
        .arg("prove")
        .arg("-P")
        .arg("alt-ergo")
        .arg("-t")
        .arg(&timelimit)
        .arg(&path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| KernelError::WhymlUnavailable {
            reason: format!("failed to spawn why3: {e}"),
        })?;

    let guard = wait_with_timeout(child, timeout_ms);
    let _ = std::fs::remove_file(&path);
    let output = guard.ok_or_else(|| KernelError::WhymlUnavailable {
        reason: format!("why3 prove timed out after {timeout_ms} ms"),
    })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let valid = stdout.lines().filter(|l| l.contains("Valid")).count();
    let failed = stdout
        .lines()
        .any(|l| l.contains("Invalid") || l.contains("Failure") || l.contains("Timeout"));

    let elapsed_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
        .saturating_sub(started);

    if valid == 0 {
        // No goal reported Valid — either the prover is missing/unconfigured
        // or the file failed to type-check. Surface the engine diagnostics.
        let detail = if stdout.trim().is_empty() {
            stderr.trim().to_string()
        } else {
            stdout.trim().to_string()
        };
        return Err(KernelError::WhymlUnavailable {
            reason: format!("why3 prove produced no Valid goals: {detail}"),
        });
    }

    let verified = !failed && valid >= expected_goals;
    let err = if verified {
        None
    } else {
        Some(format!(
            "why3 prove: {valid}/{expected_goals} goals Valid{}",
            if failed { " (a goal was rejected)" } else { "" }
        ))
    };
    Ok((verified, err, elapsed_ms))
}

/// Build the WhyML `.mlw` program for the spec.
///
/// The program is self-contained (only Why3 standard theories: `int.Int`,
/// `list.List`, `list.Mem`) so it type-checks and extracts standalone. The
/// grants/required symbol *names* are embedded as comments for traceability;
/// the gate itself is parametric over `int` lists (the extracted OCaml is
/// called with the manifest's symbol ids). Kernel-call externals (the
/// "call the probability kernel from WhyML" direction) are emitted as
/// commented `val` declarations — the extracted OCaml binds them at link
/// time via the `CamlCompiler_stubs` C shim.
fn build_mlw(spec: &WhymlSpec) -> String {
    match spec.program {
        unfer_protocol::WhymlProgram::AuthorizeGate => build_authorize_gate_mlw(spec),
        unfer_protocol::WhymlProgram::NpuDmaGate => build_npu_dma_gate_mlw(spec),
    }
}

/// The authorization gate `.mlw` (default): grant-subset semantics (S21).
fn build_authorize_gate_mlw(spec: &WhymlSpec) -> String {
    let module = &spec.module_name;
    let entry = &spec.function_name;
    let grants = if spec.grants.is_empty() {
        "<none>".to_string()
    } else {
        spec.grants.join(", ")
    };
    let required = if spec.required.is_empty() {
        "<none>".to_string()
    } else {
        spec.required.join(", ")
    };

    let externals: String = if spec.kernel_externals.is_empty() {
        String::new()
    } else {
        let mut s = String::from(
            "\n  (* Kernel-call externals (the \"calling the probability kernel\n\
             \x20    from WhyML\" direction). Uncomment to declare; the extracted\n\
             \x20    OCaml must bind them at link time to the unfer C ABI (the\n\
             \x20    CamlCompiler_stubs shim). *)\n",
        );
        for e in &spec.kernel_externals {
            s.push_str(&format!("  (* val {e} : int -> int -> int *)\n"));
        }
        s
    };

    format!(
        "(*\n\
         \x20  Generated by the unfer probability kernel — uk_whyml_emit (S36).\n\
         \x20  module:      {module}\n\
         \x20  entrypoint:  {entry}\n\
         \x20  grants:      {grants}\n\
         \x20  required:    {required}\n\
         \x20  property:    authorize grants required = true  <->  required ⊆ grants\n\
         \x20               (the kernel's S21 GrantSet::is_subset_of semantics: a\n\
         \x20               caller can never exercise a symbol it is not granted).\n\
         \x20  proof goals: {PROOF_OBLIGATIONS} (2 subset lemmas + mem postcondition\n\
         \x20               + 2 postconditions)\n\
         \x20\n\
         \x20  Verify and extract with the Why3 toolchain:\n\
         \x20    why3 prove -P alt-ergo {module}.mlw\n\
         \x20    why3 extract -D unfer_ocaml.drv {module}.mlw -o extracted/\n\
         \x20  The extracted OCaml module satisfies the postcondition below\n\
         \x20  (Why3 extraction is semantics-preserving).\n\
         *)\n\
         \n\
         module {module}\n\
         \x20 use bool.Bool\n\
         \x20 use int.Int\n\
         \x20 use list.List\n\
         \x20 use list.Length\n\
         \x20 use list.Mem\n\
         \n\
         \x20 (* A grant set is a list of kernel symbol ids. *)\n\
         \x20 predicate is_subset (a b: list int) = forall x. Mem.mem x a -> Mem.mem x b\n\
         \n\
         \x20 (* Program-level list membership: `Mem.mem` is a logical predicate and\n\
         \x20    cannot appear in program code, so we mirror it with a recursive\n\
         \x20    function whose postcondition links the two (Why3 1.8). *)\n\
         \x20 let rec mem (x: int) (l: list int) : bool\n\
         \x20   variant {{ l }}\n\
         \x20   ensures {{ result = True <-> Mem.mem x l }}\n\
         \x20 = match l with\n\
         \x20   | Nil -> False\n\
         \x20   | Cons y r -> if x = y then True else mem x r\n\
         \x20   end\n\
         \n\
         \x20 (* The capability lattice: subset is reflexive and transitive — there is\n\
         \x20    no escalation path (A ⊆ B ∧ B ⊆ C ⇒ A ⊆ C). *)\n\
         \x20 lemma subset_reflexive: forall a. is_subset a a\n\
         \x20 lemma subset_transitive: forall a b c. is_subset a b /\\ is_subset b c -> is_subset a c\n\
         \n\
         \x20 (* Soundness + completeness of the authorization gate: it returns True\n\
         \x20    exactly when every required symbol is granted. *)\n\
         \x20 let rec authorize (grants required: list int) : bool\n\
         \x20   variant {{ length required }}\n\
         \x20   ensures {{ result = True <-> is_subset required grants }}\n\
         \x20 = match required with\n\
         \x20   | Nil -> True\n\
         \x20   | Cons x rest -> if mem x grants then authorize grants rest else False\n\
         \x20   end\n\
         \n\
         \x20 (* The compiler-pass entrypoint: 0 = allow, 1 = reject.\n\
         \x20    The compiler loads the extracted OCaml and refuses a module whose\n\
         \x20    imported uk_* symbols are not covered by its grant set. *)\n\
         \x20 let {entry} (grants required: list int) : int\n\
         \x20   ensures {{ result = 0 <-> is_subset required grants }}\n\
         \x20 = if authorize grants required then 0 else 1\n\
         {externals}\n\
         end\n"
    )
}

/// The NPU DMA gate `.mlw` (GPU.md): a DMA transfer into a linear NPU buffer
/// is physically safe iff it stays inside the SRAM —
/// `buf.offset + bytes <= MAX_NPU_SRAM`. Why3 proves the `dma_ok` and
/// `gate_verdict` postconditions (linear integer arithmetic); extraction is
/// semantics-preserving, so the OCaml module the australVM compiler loads
/// never accepts an over-limit transfer.
fn build_npu_dma_gate_mlw(spec: &WhymlSpec) -> String {
    let module = &spec.module_name;
    let entry = &spec.function_name;

    format!(
        "(*\n\
         \x20  Generated by the unfer probability kernel — uk_whyml_emit (S36).\n\
         \x20  program:     NPU DMA gate (GPU.md)\n\
         \x20  module:      {module}\n\
         \x20  entrypoint:  {entry}\n\
         \x20  property:    dma_ok buf bytes = true  <->  buf.offset + bytes <= MAX_NPU_SRAM\n\
         \x20               (an async DMA load never overflows the NPU SRAM; the\n\
         \x20               hardware invariant from GPU.md).\n\
         \x20  proof goals: {NPU_PROOF_OBLIGATIONS} (dma_ok postcondition + gate_verdict\n\
         \x20               postcondition)\n\
         \x20\n\
         \x20  Verify and extract with the Why3 toolchain:\n\
         \x20    why3 prove -P alt-ergo {module}.mlw\n\
         \x20    why3 extract -D unfer_ocaml.drv {module}.mlw -o extracted/\n\
         \x20  The extracted OCaml module satisfies the postcondition below\n\
         \x20  (Why3 extraction is semantics-preserving).\n\
         *)\n\
         \n\
         module {module}\n\
         \x20 use int.Int\n\
         \n\
         \x20 (* Hardware constant: NPU SRAM capacity in bytes (256 KiB). *)\n\
         \x20 val constant MAX_NPU_SRAM : int = 262144\n\
         \n\
         \x20 (* A linear NPU memory buffer: the transfer region is\n\
         \x20    [offset, offset + bytes). The buffer is a Linear Resource — the\n\
         \x20    runtime handoff borrows it, it is never copied. *)\n\
         \x20 type npu_buffer = {{ size: int; offset: int }}\n\
         \n\
         \x20 (* Soundness + completeness of the physical-safety check: the async\n\
         \x20    DMA load is safe iff the transfer stays inside the SRAM. *)\n\
         \x20 let dma_ok (buf: npu_buffer) (bytes: int) : bool\n\
         \x20   requires {{ 0 <= buf.offset /\\ 0 <= bytes }}\n\
         \x20   ensures {{ result = True <-> buf.offset + bytes <= MAX_NPU_SRAM }}\n\
         \x20 = buf.offset + bytes <= MAX_NPU_SRAM\n\
         \n\
         \x20 (* The compiler-pass entrypoint: 0 = allow, 1 = reject. The\n\
         \x20    compiler loads the extracted OCaml and refuses any module whose\n\
         \x20    declared DMA transfer would overflow the NPU SRAM. *)\n\
         \x20 let {entry} (offset: int) (bytes: int) : int\n\
         \x20   requires {{ 0 <= offset /\\ 0 <= bytes }}\n\
         \x20   ensures {{ result = 0 <-> offset + bytes <= MAX_NPU_SRAM }}\n\
         \x20 = if offset + bytes <= MAX_NPU_SRAM then 0 else 1\n\
         end\n"
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// UL2 — the `TRL-U` obligation leg
// ─────────────────────────────────────────────────────────────────────────────
//
// The obligation leg of the ultrafinitist liquid compiler
// ([PLAN_ULTRAFINITIST_LIQUID_COMPILER](PLAN_ULTRAFINITIST_LIQUID_COMPILER.md)
// UL2): the Rust witness layer (`crate::usmk`) *synthesizes* a certificate —
// a rational in the A1 carrier, an ordered `Enclosure`, a `ProbVec` on the
// simplex, an LDLᵀ pivot list from `decideGram` — and Why3 *re-checks* it
// against a `TRL-U` predicate in integer arithmetic. The Rust values are never
// trusted on their own: the emitted goal is a closed integer formula that
// alt-ergo must make `Valid`, and a wrong rational, an inverted enclosure, a
// vector that does not sum to its denominator, or a negative pivot leaves the
// goal unprovable (see the falsification tests).
//
// Deliberately integer-only: every predicate is over `int`, so the discharge
// never needs a real-closed-field procedure, a `real` carrier, Zarith, or a
// transcendental SMT heuristic (`TRL-U` §3.1's elimination discipline). A
// rational is a `(num, den)` pair with `den > 0`, exactly as in `usmk`.

/// Fixed theory goals every emitted `TRL-U` module declares: the interval
/// rules an `Enclosure` operation relies on. Proved once per module instead of
/// being restated per instance.
pub const TRL_U_THEORY_GOALS: usize = 4;

/// The U-SMK carrier bound `2⁶²` (A1) as a Why3 integer literal.
const CARRIER_BOUND_LITERAL: i64 = 1 << 62;

/// The `2⁻⁴⁸` dyadic grid the enclosure arithmetic rounds out to.
const GRID_DENOMINATOR_LITERAL: i64 = 1 << 48;

/// A `TRL-U` value the kernel asks Why3 to re-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrlUDeclaration {
    /// Human-readable origin (a witness name); sanitized into the goal id.
    pub name: String,
    pub kind: TrlUKind,
}

/// The comparison a [`TrlUKind::TentBound`] states: `lhs <= rhs`, `lhs < rhs`,
/// or `lhs = rhs` (emitted as both inequalities, so a bound *below* the
/// theorem's figure is not silently accepted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TentRelation {
    Le,
    Lt,
    Eq,
}

/// The `UL3b` CRT finite-precision guards, as the integer formulas
/// `ChapterSirkCrtPrecision` states them. Each is a *precondition* a cell must
/// meet before its `Tent2M` bounds may be read at the frame's scale, so a
/// violated guard is a `false` verdict here rather than a weaker goal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrtObligation {
    /// `crtQuantInt_range_of_bound`: the centered representative of
    /// `x = num/den` cannot wrap the dynamic range, `2·S·|x| + 1 < P`.
    Wraparound {
        num: i64,
        den: i64,
        scale: i64,
        range: i128,
    },
    /// `real_eq_uSirk_error_of_exact_crt`: `q.den | S`, the hypothesis under
    /// which the CRT round trip carries `q` with zero quantization error.
    Divisibility { den: i64, scale: i64 },
    /// `crtRoundingTerm_le`: the rank-uniform error budget `m <= F₀·S`.
    MatrixBudget { m: u64, f0: i64, scale: i64 },
    /// `crt_u4_transfer_from_uSirk`: the *two-sided* bridge gap
    /// `|e_real − e_uSirk| <= gap` between the real and `Tent2M` evolutions.
    BridgeGap {
        real: (i64, i64),
        usirk: (i64, i64),
        gap: (i64, i64),
    },
}

/// The `TRL-U` sorts this leg emits obligations for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrlUKind {
    /// A rational inside the A1 carrier: `den > 0`, `|num/den| < 2⁶²`.
    Rat { num: i64, den: i64 },
    /// An ordered rational pair `lo <= hi` (the only `f64` entry point, N3).
    Enclosure { lo: (i64, i64), hi: (i64, i64) },
    /// Nonnegative numerators over a shared denominator, summing to it.
    ProbVec { den: i64, nums: Vec<i64> },
    /// A `decideGram` certificate: nonnegative pivots plus the rank claim.
    Gram {
        pivots: Vec<(i64, i64)>,
        rank: usize,
        rank_bound: usize,
    },
    /// One of §8's `2M` tent U-SIRK bounds, as the exact rational pair the Rust
    /// parity layer compares (`crate::usmk`'s `tent_*_pair` functions) and the
    /// comparison it would use. Why3 re-checks the pair cross-multiplied, so a
    /// Rust `bool` a caller never saw is a named `Valid` goal instead.
    TentBound {
        lhs: (i64, i64),
        rhs: (i64, i64),
        relation: TentRelation,
    },
    /// One `UL3b` CRT guard, re-checked cross-multiplied in integer arithmetic
    /// (zero real axioms), exactly as [`TrlUKind::TentBound`] re-checks §8.
    CrtBound(CrtObligation),
}

impl TrlUDeclaration {
    /// A `Rat` witness.
    pub fn rat(name: impl Into<String>, r: Rat) -> TrlUDeclaration {
        TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::Rat {
                num: r.num(),
                den: r.den(),
            },
        }
    }

    /// An `Enclosure` witness, both endpoints as `num/den`.
    pub fn enclosure(name: impl Into<String>, e: &Enclosure) -> TrlUDeclaration {
        let lo = e.lo();
        let hi = e.hi();
        TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::Enclosure {
                lo: (lo.num(), lo.den()),
                hi: (hi.num(), hi.den()),
            },
        }
    }

    /// A `ProbVec` witness (exact rationals, so one denominator suffices).
    pub fn prob_vec(name: impl Into<String>, p: &ProbVec) -> TrlUDeclaration {
        let entries = p.as_slice();
        // The witness layer already guarantees the common denominator; recover
        // it as the lcm of the entry denominators so the emitted goal is a
        // single integer equation rather than one per entry.
        let den = entries.iter().fold(1i64, |acc, r| lcm(acc, r.den()));
        let nums = entries
            .iter()
            .map(|r| r.num().saturating_mul(den / r.den()))
            .collect();
        TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::ProbVec { den, nums },
        }
    }

    /// A `GramWitness` from [`crate::usmk::decide_gram`].
    pub fn gram(name: impl Into<String>, w: &GramWitness, rank_bound: usize) -> TrlUDeclaration {
        TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::Gram {
                pivots: w.pivots.iter().map(|p| (p.num(), p.den())).collect(),
                rank: w.rank,
                rank_bound,
            },
        }
    }

    /// A §8 tent U-SIRK bound from its two exact rational sides.
    fn tent_bound(
        name: impl Into<String>,
        lhs: Rat,
        rhs: Rat,
        relation: TentRelation,
    ) -> TrlUDeclaration {
        TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::TentBound {
                lhs: (lhs.num(), lhs.den()),
                rhs: (rhs.num(), rhs.den()),
                relation,
            },
        }
    }

    /// §8's **`tentCommMat_opBound_one`**: the `2M` tent commutator's operator
    /// bound is exactly the theorem's `1`.
    pub fn tent_comm_bound(m: u32) -> Result<TrlUDeclaration, UsmkError> {
        let (lhs, rhs) = crate::usmk::tent_comm_bound_pair(m)?;
        Ok(Self::tent_bound(
            format!("tentCommMat_opBound_one (M = {m})"),
            lhs,
            rhs,
            TentRelation::Eq,
        ))
    }

    /// §8's **`tentShiftInvert_mirror_bound`**: `‖(N̂ + γ I)⁻¹ v‖² ≤
    /// (1/(M+γ))² ‖v‖²` for a mirror-sector `v`. A vector with weight below `M`
    /// is refused by [`crate::usmk::tent_mirror_contract_pair`], so the goal can
    /// never be the weaker `1/γ` statement.
    pub fn tent_mirror_contract(
        m: u32,
        gamma: Rat,
        v: &[Rat],
    ) -> Result<TrlUDeclaration, UsmkError> {
        let (lhs, rhs) = crate::usmk::tent_mirror_contract_pair(m, gamma, v)?;
        Ok(Self::tent_bound(
            format!("tentShiftInvert_mirror_bound (M = {m}, gamma = {gamma})"),
            lhs,
            rhs,
            TentRelation::Le,
        ))
    }

    /// §8's **`tent_uSirk_order_mehler_feasible`**: the Mehler/Bernoulli floor
    /// `1 − m/M` stays under `(1 − 1/M)^m` at `m = ⌊log₂ M⌋ + 3`.
    pub fn tent_mehler_order(m: u32) -> Result<TrlUDeclaration, UsmkError> {
        let (lhs, rhs) = crate::usmk::tent_mehler_pair(m)?;
        Ok(Self::tent_bound(
            format!("tent_uSirk_order_mehler_feasible (M = {m})"),
            lhs,
            rhs,
            TentRelation::Le,
        ))
    }

    /// §8's **`tent_uSirk_U4_stopping`**: the order-`⌊log₂ M⌋ + 3` budget is
    /// *strictly* below `Δ_cert`.
    pub fn tent_u4_stopping(
        m: u32,
        q_sirk: Rat,
        tail: Rat,
        delta_cert: Rat,
    ) -> Result<TrlUDeclaration, UsmkError> {
        let (lhs, rhs) = crate::usmk::tent_u4_stopping_pair(m, q_sirk, tail, delta_cert)?;
        Ok(Self::tent_bound(
            format!("tent_uSirk_U4_stopping (M = {m}, q = {q_sirk})"),
            lhs,
            rhs,
            TentRelation::Lt,
        ))
    }

    /// §8's **`tent_uSirk_c6_bound`**: the telescoped Cauchy increment
    /// `|s_n − s_0|` is at most `Σ|ΔŜ| + 1/6`. The theorem's two premises are
    /// re-checked by [`crate::usmk::tent_c6_bound_holds`], which reports a
    /// violated premise as a `false` verdict rather than a goal.
    pub fn tent_c6_telescoping(
        n: usize,
        s: &[Rat],
        s_hat: &[Rat],
    ) -> Result<TrlUDeclaration, UsmkError> {
        let (lhs, rhs) = crate::usmk::tent_c6_pair(n, s, s_hat)?;
        Ok(Self::tent_bound(
            format!("tent_uSirk_c6_bound (n = {n})"),
            lhs,
            rhs,
            TentRelation::Le,
        ))
    }

    // ── UL3b: the CRT finite-precision guards ───────────────────────────────
    //
    // The four constructors below read their figures from the same values the
    // Rust checkers in [`crate::usmk::CrtFrame`] decide on: the frame's own
    // `(P, S)` and the same [`Rat`] the witness used. A caller therefore cannot
    // state a guard at one frame and certify the witness at another, and a
    // guard the Rust side refused is a domain error here rather than a goal.

    /// `crtQuantInt_range_of_bound`: the centered integer `v = x·S` of
    /// `x = num/den` stays inside the wraparound margin, `2·S·|x| + 1 < P`.
    ///
    /// Stated cross-multiplied, so it holds or fails independently of whether
    /// `den` divides `S` — that separate hypothesis is
    /// [`TrlUDeclaration::crt_divisibility`].
    pub fn crt_wraparound(
        name: impl Into<String>,
        frame: &CrtFrame,
        value: Rat,
    ) -> Result<TrlUDeclaration, UsmkError> {
        if value.den() <= 0 {
            return Err(UsmkError::CrtDomain {
                reason: "the wraparound guard needs a positive denominator".into(),
            });
        }
        Ok(TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::CrtBound(CrtObligation::Wraparound {
                num: value.num(),
                den: value.den(),
                scale: frame.scale(),
                range: frame.range(),
            }),
        })
    }

    /// `real_eq_uSirk_error_of_exact_crt`'s first hypothesis: `q.den | S`.
    ///
    /// Emitted as the quotient it names (`den · (S div den) = S`) rather than as
    /// a divisibility predicate, so the goal stays in Why3's linear integer
    /// fragment. When `den` does not divide `S` the truncating quotient makes
    /// the goal unprovable, which is the honest reading of the refusal.
    pub fn crt_divisibility(
        name: impl Into<String>,
        frame: &CrtFrame,
        value: Rat,
    ) -> Result<TrlUDeclaration, UsmkError> {
        if value.den() <= 0 {
            return Err(UsmkError::CrtDomain {
                reason: "a divisibility hypothesis needs a positive denominator".into(),
            });
        }
        Ok(TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::CrtBound(CrtObligation::Divisibility {
                den: value.den(),
                scale: frame.scale(),
            }),
        })
    }

    /// `crtRoundingTerm_le`: the rank-uniform error budget `m <= F₀·S` at the
    /// frame's fixed scale.
    pub fn crt_matrix_budget(
        name: impl Into<String>,
        frame: &CrtFrame,
        m: usize,
        f0: i64,
    ) -> Result<TrlUDeclaration, UsmkError> {
        if f0 <= 0 {
            return Err(UsmkError::CrtDomain {
                reason: format!("F₀ = {f0} must be positive"),
            });
        }
        Ok(TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::CrtBound(CrtObligation::MatrixBudget {
                m: m as u64,
                f0,
                scale: frame.scale(),
            }),
        })
    }

    /// `crt_u4_transfer_from_uSirk`: the real and `Tent2M` SIRK errors differ by
    /// at most `gap`, `|e_real − e_uSirk| <= gap`. Two-sided, so a bridge that
    /// only holds from one side does not discharge it.
    pub fn crt_bridge_gap(
        name: impl Into<String>,
        real: Rat,
        usirk: Rat,
        gap: Rat,
    ) -> Result<TrlUDeclaration, UsmkError> {
        if real.den() <= 0 || usirk.den() <= 0 || gap.den() <= 0 {
            return Err(UsmkError::CrtDomain {
                reason: "the bridge gap needs positive denominators".into(),
            });
        }
        Ok(TrlUDeclaration {
            name: name.into(),
            kind: TrlUKind::CrtBound(CrtObligation::BridgeGap {
                real: (real.num(), real.den()),
                usirk: (usirk.num(), usirk.den()),
                gap: (gap.num(), gap.den()),
            }),
        })
    }

    /// How many `goal`s this declaration contributes.
    fn goal_count(&self) -> usize {
        match &self.kind {
            TrlUKind::ProbVec { nums, .. } if nums.is_empty() => 0,
            TrlUKind::Gram { .. } => 2,
            TrlUKind::TentBound { relation, .. } => match relation {
                TentRelation::Eq => 2,
                TentRelation::Le | TentRelation::Lt => 1,
            },
            // The bridge gap is two-sided; the other three guards are one goal.
            TrlUKind::CrtBound(CrtObligation::BridgeGap { .. }) => 2,
            TrlUKind::CrtBound(_) => 1,
            _ => 1,
        }
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn lcm(a: i64, b: i64) -> i64 {
    a.checked_div(gcd(a, b))
        .and_then(|q| q.checked_mul(b))
        .unwrap_or_else(|| a.saturating_mul(b))
}

/// The outcome of a `TRL-U` emission (and, for [`WhymlOp::Prove`], of the
/// why3 run that follows it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrlUReport {
    pub whyml: String,
    pub sha256: String,
    /// Goals the module declares: [`TRL_U_THEORY_GOALS`] plus one per
    /// declaration (two for a Gram certificate).
    pub goals: usize,
    /// `None` for [`WhymlOp::Emit`]; otherwise whether every goal was `Valid`.
    pub verified: Option<bool>,
    pub error: Option<String>,
    pub engine_ms: u64,
}

/// Emit (and optionally prove) the `TRL-U` obligations for `decls`.
pub fn trl_u_emit(
    module_name: &str,
    decls: &[TrlUDeclaration],
    op: WhymlOp,
    timeout_ms: u64,
) -> Result<TrlUReport, KernelError> {
    if !valid_identifier(module_name) {
        return Err(KernelError::WhymlInvalid {
            reason: format!("module_name `{module_name}` is not a valid WhyML identifier"),
        });
    }
    let whyml = build_trl_u_mlw(module_name, decls);
    let goals = TRL_U_THEORY_GOALS + decls.iter().map(TrlUDeclaration::goal_count).sum::<usize>();
    let sha256 = hex::encode(Sha256::digest(whyml.as_bytes()));
    match op {
        WhymlOp::Emit => Ok(TrlUReport {
            whyml,
            sha256,
            goals,
            verified: None,
            error: None,
            engine_ms: 0,
        }),
        WhymlOp::Prove => {
            let cli = why3_cli_path().ok_or_else(|| KernelError::WhymlUnavailable {
                reason: format!("why3 not found (set {WHY3_CLI_ENV} or install the why3 package)"),
            })?;
            let (verified, err, engine_ms) = prove_with_cli(&cli, &whyml, goals, timeout_ms)?;
            Ok(TrlUReport {
                whyml,
                sha256,
                goals,
                verified: Some(verified),
                error: err,
                engine_ms,
            })
        }
    }
}

/// A WhyML identifier derived from a witness name (`[A-Za-z0-9_]{1,}`), made
/// unique by the caller's index prefix.
fn oblig_slug(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "value".to_string()
    } else if trimmed.starts_with(|c: char| c.is_ascii_digit()) {
        format!("v_{trimmed}")
    } else {
        trimmed.to_lowercase()
    }
}

/// Render an integer literal so a leading minus cannot be read as subtraction.
fn lit(v: i64) -> String {
    if v < 0 {
        format!("(0 - {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

/// [`lit`] for the dynamic range `P`, which outgrows `i64` by design (§6).
fn lit_i128(v: i128) -> String {
    if v < 0 {
        format!("(0 - {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

fn build_trl_u_mlw(module_name: &str, decls: &[TrlUDeclaration]) -> String {
    let mut goals = String::new();
    for (i, decl) in decls.iter().enumerate() {
        let id = format!("d{i}_{}", oblig_slug(&decl.name));
        match &decl.kind {
            TrlUKind::Rat { num, den } => goals.push_str(&format!(
                "  (* {name}: a rational inside the A1 carrier. *)\n  goal {id}_carrier: carrier_ok {num} {den}\n\n",
                name = decl.name,
                num = lit(*num),
                den = lit(*den),
            )),
            TrlUKind::Enclosure { lo, hi } => goals.push_str(&format!(
                "  (* {name}: an ordered enclosure (lo <= hi). *)\n  goal {id}_ordered: enclosure_ok {a} {b} {c} {d}\n\n",
                name = decl.name,
                a = lit(lo.0),
                b = lit(lo.1),
                c = lit(hi.0),
                d = lit(hi.1),
            )),
            TrlUKind::ProbVec { den, nums } if !nums.is_empty() => {
                let nonneg = nums
                    .iter()
                    .map(|n| format!("0 <= {}", lit(*n)))
                    .collect::<Vec<_>>()
                    .join(" /\\ ");
                let sum = nums
                    .iter()
                    .map(|n| lit(*n))
                    .collect::<Vec<_>>()
                    .join(" + ");
                goals.push_str(&format!(
                    "  (* {name}: a probability vector on the simplex. *)\n  goal {id}_simplex: {nonneg} /\\ {sum} = {den}\n\n",
                    name = decl.name,
                    den = lit(*den),
                ))
            }
            TrlUKind::ProbVec { .. } => {}
            TrlUKind::TentBound {
                lhs,
                rhs,
                relation,
            } => {
                let (ln, ld) = *lhs;
                let (rn, rd) = *rhs;
                let guards = format!("0 < {} /\\ 0 < {}", lit(ld), lit(rd));
                let upper_op = match relation {
                    TentRelation::Lt => "<",
                    TentRelation::Le | TentRelation::Eq => "<=",
                };
                let upper = format!(
                    "{} * {} {upper_op} {} * {}",
                    lit(ln),
                    lit(rd),
                    lit(rn),
                    lit(ld)
                );
                goals.push_str(&format!(
                    "  (* {name}: a section 8 tent U-SIRK bound, exact rationals\n     cross-multiplied; both denominators positive. *)\n  goal {id}_upper: {upper} /\\ {guards}\n\n",
                    name = decl.name,
                ));
                if *relation == TentRelation::Eq {
                    goals.push_str(&format!(
                        "  (* {name}: the reverse inequality, so the bound is an equality. *)\n  goal {id}_lower: {} * {} <= {} * {} /\\ {guards}\n\n",
                        lit(rn),
                        lit(ld),
                        lit(ln),
                        lit(rd),
                        name = decl.name,
                    ));
                }
            }
            TrlUKind::CrtBound(obligation) => match *obligation {
                CrtObligation::Wraparound {
                    num,
                    den,
                    scale,
                    range,
                } => {
                    // `2·S·|x| + 1 < P` cross-multiplied by `den > 0`, so the
                    // left side is the closed integer `2·S·|num| + den`.
                    let guard = 2 * (scale as i128) * (num as i128).abs() + den as i128;
                    goals.push_str(&format!(
                        "  (* {name}: UL3b crtQuantInt_range_of_bound, cross-multiplied by\n     the denominator: the centered representative cannot wrap P. *)\n  goal {id}_clearance: {guard} < {range} * {den} /\\ 0 < {den}\n\n",
                        name = decl.name,
                        guard = lit_i128(guard),
                        range = lit_i128(range),
                        den = lit(den),
                    ));
                }
                CrtObligation::Divisibility { den, scale } => {
                    // `den | S` as the quotient it names, the linear form Why3
                    // decides: a truncating quotient only satisfies it exactly.
                    let quotient = scale / den;
                    goals.push_str(&format!(
                        "  (* {name}: real_eq_uSirk_error_of_exact_crt — the exact-rational\n     hypothesis `q.den | S`, stated as the quotient it names. *)\n  goal {id}_divides: 0 < {den} /\\ {den} * {quotient} = {scale}\n\n",
                        name = decl.name,
                        den = lit(den),
                        quotient = lit(quotient),
                        scale = lit(scale),
                    ));
                }
                CrtObligation::MatrixBudget { m, f0, scale } => {
                    goals.push_str(&format!(
                        "  (* {name}: crtRoundingTerm_le — the rank-uniform error budget\n     `m <= F0 * S` at the frame's fixed scale. *)\n  goal {id}_budget: 0 < {f0} /\\ {m} <= {f0} * {scale}\n\n",
                        name = decl.name,
                        f0 = lit(f0),
                        m = m,
                        scale = lit(scale),
                    ));
                }
                CrtObligation::BridgeGap { real, usirk, gap } => {
                    let (a, b) = real;
                    let (c, d) = usirk;
                    let (e, f) = gap;
                    let guards = format!("0 < {} /\\ 0 < {} /\\ 0 < {}", lit(b), lit(d), lit(f));
                    goals.push_str(&format!(
                        "  (* {name}: crt_u4_transfer_from_uSirk — the real and uSIRK errors\n     differ by at most the gap, cross-multiplied; each side is one\n     direction of |e_real - e_uSirk| <= gap. *)\n  goal {id}_gap_upper: {f} * ({a} * {d} - {c} * {b}) <= {e} * {b} * {d} /\\ {guards}\n\n",
                        name = decl.name,
                        f = lit(f),
                        a = lit(a),
                        d = lit(d),
                        c = lit(c),
                        b = lit(b),
                        e = lit(e),
                    ));
                    goals.push_str(&format!(
                        "  (* {name}: the other direction, so the bridge is two-sided. *)\n  goal {id}_gap_lower: {f} * ({c} * {b} - {a} * {d}) <= {e} * {b} * {d} /\\ {guards}\n\n",
                        name = decl.name,
                        f = lit(f),
                        c = lit(c),
                        b = lit(b),
                        a = lit(a),
                        d = lit(d),
                        e = lit(e),
                    ));
                }
            },
            TrlUKind::Gram {
                pivots,
                rank,
                rank_bound,
            } => {
                let nonneg = if pivots.is_empty() {
                    "True".to_string()
                } else {
                    pivots
                        .iter()
                        .map(|(n, d)| format!("(0 < {} /\\ 0 <= {})", lit(*d), lit(*n)))
                        .collect::<Vec<_>>()
                        .join(" /\\ ")
                };
                goals.push_str(&format!(
                    "  (* {name}: a decideGram pivot list (PSD). *)\n  goal {id}_psd: {nonneg}\n\n  (* {name}: the decided rank stays inside its declared bound. *)\n  goal {id}_rank: {rank} <= {bound}\n\n",
                    name = decl.name,
                    bound = rank_bound,
                ))
            }
        }
    }

    format!(
        "(*\n\
         \x20  Generated by the unfer probability kernel — UL2 `TRL-U` obligations.\n\
         \x20  module:   {module_name}\n\
         \x20  carrier:  U-SMK_(D,M,rho,B) — |num/den| < 2^62, den > 0 (A1)\n\
         \x20  grid:     2^-48 (TRL-U enclosure rounding)\n\
         \x20  goals:    {goals_total} ({TRL_U_THEORY_GOALS} theory lemmas + {n} instances)\n\
         \x20\n\
         \x20  Integers only: no real carrier, no Zarith, no transcendental SMT\n\
         \x20  heuristic. Discharge with the Why3 toolchain as a subprocess\n\
         \x20  (LGPL isolation — why3 is never linked):\n\
         \x20    why3 prove -P alt-ergo {module_name}.mlw\n\
         \x20  A goal that does not come back Valid falsifies the witness.\n\
         *)\n\
         \n\
         module {module_name}\n\
         \x20 use int.Int\n\
         \n\
         \x20 constant carrier_bound : int = {carrier_bound}\n\
         \x20 constant grid_denominator : int = {grid}\n\
         \n\
         \x20 (* The TRL-U `Rat` sort: a canonical num/den pair, den > 0, inside\n\
         \x20    the A1 carrier. *)\n\
         \x20 predicate carrier_ok (num den: int) =\n\
         \x20   0 < den /\\ - carrier_bound * den < num /\\ num < carrier_bound * den\n\
         \n\
         \x20 (* The TRL-U `Enclosure` sort: an ordered pair of rationals. *)\n\
         \x20 predicate enclosure_ok (lo_n lo_d hi_n hi_d: int) =\n\
         \x20   0 < lo_d /\\ 0 < hi_d /\\ lo_n * hi_d <= hi_n * lo_d\n\
         \n\
         \x20 (* The interval rules every Enclosure operation relies on. Proved\n\
         \x20    once here rather than restated per instance. *)\n\
         \x20 lemma interval_add_sound:\n\
         \x20   forall a b c d: int. a <= b -> c <= d -> a + c <= b + d\n\
         \x20 lemma interval_neg_sound: forall a b: int. a <= b -> - b <= - a\n\
         \x20 lemma enclosure_contains:\n\
         \x20   forall lo hi x: int. lo <= x -> x <= hi -> lo <= hi\n\
         \x20 lemma grid_scale_monotone:\n\
         \x20   forall a b: int. a <= b -> a * grid_denominator <= b * grid_denominator\n\
         \n\
         {goals}\
\
         end\n",
        goals_total =
            TRL_U_THEORY_GOALS + decls.iter().map(TrlUDeclaration::goal_count).sum::<usize>(),
        n = decls.iter().map(TrlUDeclaration::goal_count).sum::<usize>(),
        carrier_bound = CARRIER_BOUND_LITERAL,
        grid = GRID_DENOMINATOR_LITERAL,
        goals = goals,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
//
// The hardware-bound leg (UL4b, `E6009`/`E6010`/`E6029`). The Rust checker in
// [`crate::hwprofile`] decides each rule structurally; this leg re-checks the
// same numbers in the **target's own word width**, which is the part a
// structural check cannot see: a byte budget that only fits because a 64-bit
// accumulation wrapped.
//
// The emitted module uses Why3's `bv.BV64`, and its goals are the ground
// fragment alt-ergo actually decides (measured: ground `add`/`ule`/`ult` close
// in ~0.01 s, while the pointwise `bw_and`/`bw_not` axioms blow up). Each goal
// is therefore an `ule`/`ult` comparison over ground 64-bit words:
//
//   * no-wrap:    `ule a (add a b)` — unsigned add wraps iff the sum drops
//                 below `a`, so this is exactly the width check;
//   * admission:  `ule total cap`;
//   * seam:       every hop's footprint word `ule` the seam's claimed
//                 footprint, and that claim `ule` the consumer's demand
//                 (`Bot = 0`, `Const = 1`, `Top = 2`, so `Bot` satisfies any
//                 demand and `Top` satisfies only `Top`).
//
// A tampered claim or a wrapped budget leaves a goal unproved, so this leg can
// reject a bound that the structural checker believed.
//
// `E6002` (declared transfer edge) and `E6003` (address visibility) are **not**
// in this fragment: each is the bit test `mask & (1 << index)`, which needs
// `bw_and`/`lsl`, and the pointwise `bw_*` axioms do not close at 64 bits. This
// leg refuses them by name ([`arithmetic_obligations`] is the view it can emit);
// they are certified by [`crate::bvcert`], whose bit-blasted LRAT derivation has
// no such width limit. The gate requires the whole set, so no code falls between
// the two legs.

/// Fixed-theory `goal`s every emitted hardware-bound module declares: the
/// `ule` order the seam rule folds over.
pub const HW_THEORY_GOALS: usize = 3;

/// A hardware-bound obligation, mirroring one check in [`crate::hwprofile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HwObligation {
    /// `E6009` — one allocation: its granule-rounded size must not wrap and
    /// must fit the space.
    Capacity {
        name: String,
        space: String,
        bytes: u64,
        granule: u64,
        capacity: u64,
    },
    /// `E6010` — the peak live set: the sizes live at the peak, summed in
    /// 64-bit words.
    Peak {
        name: String,
        space: String,
        sizes: Vec<u64>,
        capacity: u64,
    },
    /// `E6029` — a seam: each hop's footprint word, the claim about the seam's
    /// footprint, and the consumer's demand.
    Seam {
        name: String,
        hops: Vec<Footprint>,
        claimed: Footprint,
        required: Footprint,
    },
    /// `E6002` — a transfer hop: bit `index` of the declared-edge `mask` out of
    /// the source space must be set.
    Edge { name: String, mask: u64, index: u32 },
    /// `E6003` — a placement: bit `index` of the space's visibility `mask`
    /// (indexed by scope) must be set.
    Visibility { name: String, mask: u64, index: u32 },
}

impl HwObligation {
    /// `E6009` for one allocation of `bytes` on `space`.
    pub fn capacity(
        name: impl Into<String>,
        space: MemSpace,
        bytes: u64,
        granule: u64,
        capacity: u64,
    ) -> HwObligation {
        HwObligation::Capacity {
            name: name.into(),
            space: space.as_str().to_string(),
            bytes,
            granule,
            capacity,
        }
    }

    /// `E6010` for the overlapping sizes at the peak live instant.
    pub fn peak(
        name: impl Into<String>,
        space: MemSpace,
        sizes: &[u64],
        capacity: u64,
    ) -> HwObligation {
        HwObligation::Peak {
            name: name.into(),
            space: space.as_str().to_string(),
            sizes: sizes.to_vec(),
            capacity,
        }
    }

    /// `E6029` for a seam whose claimed footprint is the weakest hop (the
    /// honest value; the struct is public so a tampered claim is expressible,
    /// which is what the falsification test does).
    pub fn seam(name: impl Into<String>, hops: &[Footprint], required: Footprint) -> HwObligation {
        HwObligation::Seam {
            name: name.into(),
            hops: hops.to_vec(),
            claimed: hops.iter().copied().max().unwrap_or(Footprint::Bot),
            required,
        }
    }

    /// `E6002` for a hop out of a space with declared-edge `mask` (see
    /// [`crate::hwprofile::MachineProfile::edge_mask`]).
    pub fn edge(name: impl Into<String>, mask: u64, index: u32) -> HwObligation {
        HwObligation::Edge {
            name: name.into(),
            mask,
            index,
        }
    }

    /// `E6003` for a placement in a space with visibility `mask` (see
    /// [`crate::hwprofile::MemSpaceDecl::visibility_mask`]).
    pub fn visibility(name: impl Into<String>, mask: u64, index: u32) -> HwObligation {
        HwObligation::Visibility {
            name: name.into(),
            mask,
            index,
        }
    }

    /// How many `goal`s this obligation contributes. The `QF_BV` certificate
    /// leg ([`crate::bvcert::hw_goals`]) must agree with this count.
    pub fn goal_count(&self) -> usize {
        match self {
            // no-wrap rounding + admission
            HwObligation::Capacity { .. } => 2,
            // one no-wrap step per added size, plus the admission
            HwObligation::Peak { sizes, .. } => sizes.len().max(1),
            // one goal per hop, plus the demand
            HwObligation::Seam { hops, .. } => hops.len() + 1,
            // one bit test
            HwObligation::Edge { .. } | HwObligation::Visibility { .. } => 1,
        }
    }
}

/// The outcome of a hardware-bound emission (and, for [`WhymlOp::Prove`], of
/// the why3 run that follows it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwReport {
    pub whyml: String,
    pub sha256: String,
    /// Goals the module declares: [`HW_THEORY_GOALS`] plus every obligation's
    /// own goals.
    pub goals: usize,
    /// `None` for [`WhymlOp::Emit`]; otherwise whether every goal was `Valid`.
    pub verified: Option<bool>,
    pub error: Option<String>,
    pub engine_ms: u64,
}

/// The arithmetic half of an obligation set: the `E6009`/`E6010`/`E6029`
/// obligations this leg can emit. `E6002`/`E6003` are bit tests, which
/// [`hw_emit`] refuses (see its validation) and [`crate::bvcert`] certifies.
///
/// A caller that wants both legs to cover a plan passes the full set to the
/// certificate path and this view of it to the solver path — so the solver is a
/// cross-check of what it can decide, and the bit tests are still proven rather
/// than dropped.
pub fn arithmetic_obligations(obligations: &[HwObligation]) -> Vec<HwObligation> {
    obligations
        .iter()
        .filter(|o| {
            !matches!(
                o,
                HwObligation::Edge { .. } | HwObligation::Visibility { .. }
            )
        })
        .cloned()
        .collect()
}

/// Emit (and optionally prove) the hardware-bound `QF_BV` obligations.
pub fn hw_emit(
    module_name: &str,
    obligations: &[HwObligation],
    op: WhymlOp,
    timeout_ms: u64,
) -> Result<HwReport, KernelError> {
    if !valid_identifier(module_name) {
        return Err(KernelError::WhymlInvalid {
            reason: format!("module_name `{module_name}` is not a valid WhyML identifier"),
        });
    }
    for obligation in obligations {
        match obligation {
            HwObligation::Capacity { name, granule, .. } => {
                if *granule == 0 {
                    return Err(KernelError::WhymlInvalid {
                        reason: format!(
                            "`{name}`: a zero granule has no aligned size, so there is no width obligation to emit"
                        ),
                    });
                }
            }
            HwObligation::Peak { name, sizes, .. } => {
                if sizes.is_empty() {
                    return Err(KernelError::WhymlInvalid {
                        reason: format!(
                            "`{name}`: a peak with no live allocation has nothing to admit"
                        ),
                    });
                }
            }
            HwObligation::Seam { name, hops, .. } => {
                if hops.is_empty() {
                    return Err(KernelError::WhymlInvalid {
                        reason: format!("`{name}`: a seam with no hop has no footprint to check"),
                    });
                }
            }
            // `E6002`/`E6003` are bit tests (`mask & (1 << index)`), which this
            // leg cannot emit: they need `bw_and`/`lsl`, and the pointwise
            // `bw_*` axioms only close on small widths (see the module header).
            // They are refused here and certified by `crate::bvcert` instead,
            // whose bit-blasted LRAT path is not limited to the ground
            // `ule`/`ult` fragment.
            HwObligation::Edge { name, .. } | HwObligation::Visibility { name, .. } => {
                return Err(KernelError::WhymlInvalid {
                    reason: format!(
                        "`{name}`: a membership obligation is a 64-bit bit test, outside the ground `ule`/`ult` fragment this leg emits; certify it with `crate::bvcert` instead"
                    ),
                });
            }
        }
    }
    let whyml = build_hw_mlw(module_name, obligations);
    let goals = HW_THEORY_GOALS
        + obligations
            .iter()
            .map(HwObligation::goal_count)
            .sum::<usize>();
    let sha256 = hex::encode(Sha256::digest(whyml.as_bytes()));
    match op {
        WhymlOp::Emit => Ok(HwReport {
            whyml,
            sha256,
            goals,
            verified: None,
            error: None,
            engine_ms: 0,
        }),
        WhymlOp::Prove => {
            let cli = why3_cli_path().ok_or_else(|| KernelError::WhymlUnavailable {
                reason: format!("why3 not found (set {WHY3_CLI_ENV} or install the why3 package)"),
            })?;
            let (verified, err, engine_ms) = prove_with_cli(&cli, &whyml, goals, timeout_ms)?;
            Ok(HwReport {
                whyml,
                sha256,
                goals,
                verified: Some(verified),
                error: err,
                engine_ms,
            })
        }
    }
}

/// A 64-bit word literal, grouped for readability and annotated so Why3 reads
/// it as a word rather than an `int` (`(0x0000_0000_0000_1000 : BV64.t)`).
fn bv(v: u64) -> String {
    let hex = format!("{v:016X}");
    let mut out = String::from("(0x");
    for (i, chunk) in hex.as_bytes().chunks(4).enumerate() {
        if i > 0 {
            out.push('_');
        }
        out.push_str(std::str::from_utf8(chunk).expect("hex digits are ASCII"));
    }
    out.push_str(" : BV64.t)");
    out
}

/// The footprint word the seam rule compares: `Bot = 0`, `Const = 1`,
/// `Top = 2` — the information order is also the unsigned order.
pub fn footprint_word(f: Footprint) -> u64 {
    match f {
        Footprint::Bot => 0,
        Footprint::Const => 1,
        Footprint::Top => 2,
    }
}

fn build_hw_mlw(module_name: &str, obligations: &[HwObligation]) -> String {
    let mut goals = String::new();
    for (i, obligation) in obligations.iter().enumerate() {
        match obligation {
            HwObligation::Capacity {
                name,
                space,
                bytes,
                granule,
                capacity,
            } => {
                let id = format!("h{i}_{}", oblig_slug(name));
                let aligned = align_up_u64(*bytes, *granule);
                goals.push_str(&format!(
                    "  (* {name} ({space}): the granule rounding must not wrap a 64-bit word. *)\n  goal {id}_round: BV64.ule {b} (BV64.add {b} (BV64.sub {g} {one}))\n\n  (* {name} ({space}): the aligned size must fit the declared capacity. *)\n  goal {id}_fits: BV64.ule {a} {c}\n\n",
                    b = bv(*bytes),
                    g = bv(*granule),
                    one = bv(1),
                    a = bv(aligned),
                    c = bv(*capacity),
                ))
            }
            HwObligation::Peak {
                name,
                space,
                sizes,
                capacity,
            } => {
                let id = format!("h{i}_{}", oblig_slug(name));
                let mut total = bv(sizes[0]);
                let mut acc = String::from(&total);
                for (step, size) in sizes.iter().enumerate().skip(1) {
                    total = format!("BV64.add {} {}", paren_if_call(&total), bv(*size));
                    goals.push_str(&format!(
                        "  (* {name} ({space}): adding chunk {step} must not wrap. *)\n  goal {id}_narrow{step}: BV64.ule {a} ({total})\n\n",
                        a = paren_if_call(&acc),
                    ));
                    acc = total.clone();
                }
                goals.push_str(&format!(
                    "  (* {name} ({space}): the peak live set must fit the declared capacity. *)\n  goal {id}_fits: BV64.ule ({total}) {c}\n\n",
                    c = bv(*capacity),
                ))
            }
            HwObligation::Seam {
                name,
                hops,
                claimed,
                required,
            } => {
                let id = format!("h{i}_{}", oblig_slug(name));
                for (hop, arrival) in hops.iter().enumerate() {
                    goals.push_str(&format!(
                        "  (* {name}: hop {hop} arrives at most as weak as the seam's claim. *)\n  goal {id}_hop{hop}: BV64.ule {a} {claim}\n\n",
                        a = bv(footprint_word(*arrival)),
                        claim = bv(footprint_word(*claimed)),
                    ));
                }
                goals.push_str(&format!(
                    "  (* {name}: the seam's claim meets the consumer's demand. *)\n  goal {id}_demand: BV64.ule {claim} {req}\n\n",
                    claim = bv(footprint_word(*claimed)),
                    req = bv(footprint_word(*required)),
                ))
            }
            // Unreachable: `hw_emit` refuses these before the module is built
            // (a 64-bit bit test is outside the fragment this leg emits). The
            // arm exists so a future caller that reaches it gets a stated
            // reason rather than a silently missing goal.
            HwObligation::Edge { name, .. } | HwObligation::Visibility { name, .. } => {
                goals.push_str(&format!(
                    "  (* {name}: NOT EMITTED — a bit test is outside the ground `ule`/`ult` fragment;\n     it is certified by the LRAT/BV path in `bvcert`. *)\n\n"
                ))
            }
        }
    }

    format!(
        "(*\n\
         \x20  Generated by the unfer probability kernel — UL4b hardware-bound\n\
         \x20  obligations (E6009 capacity, E6010 peak live set, E6029 per-hop seam).\n\
         \x20  module:   {module_name}\n\
         \x20  width:    64-bit words (bv.BV64) — the target's own width\n\
         \x20  goals:    {goals_total} ({HW_THEORY_GOALS} order lemmas + {n} instances)\n\
         \x20\n\
         \x20  Ground `ule`/`ult` over 64-bit words only: no bitwise op (the\n\
         \x20  pointwise `bw_*` axioms do not close at 64 bits), no float, no\n\
         \x20  modelled heap. A wrapped budget or a tampered seam claim leaves a\n\
         \x20  goal unproved. Discharge as a subprocess (LGPL isolation):\n\
         \x20    why3 prove -P alt-ergo {module_name}.mlw\n\
         *)\n\
         \n\
         module {module_name}\n\
         \x20 use bv.BV64\n\
         \n\
         \x20 (* The order the seam rule folds over: the footprint words are\n\
         \x20    Bot = 0, Const = 1, Top = 2. *)\n\
         \x20 lemma word_ule_refl: forall a: BV64.t. BV64.ule a a\n\
         \x20 lemma word_ule_trans:\n\
         \x20   forall a b c: BV64.t. BV64.ule a b -> BV64.ule b c -> BV64.ule a c\n\
         \x20 lemma word_ult_ule: forall a b: BV64.t. BV64.ult a b -> BV64.ule a b\n\
         \n\
         {goals}\
\
         end\n",
        goals_total = HW_THEORY_GOALS
            + obligations
                .iter()
                .map(HwObligation::goal_count)
                .sum::<usize>(),
        n = obligations
            .iter()
            .map(HwObligation::goal_count)
            .sum::<usize>(),
        goals = goals,
    )
}

/// Parenthesize a rendered term only when it is an application (`BV64.add … `);
/// a bare annotated literal is already parenthesized.
fn paren_if_call(term: &str) -> String {
    if term.starts_with("BV64.") {
        format!("({term})")
    } else {
        term.to_string()
    }
}

/// The granule-rounded footprint, computed in `u128` so the value is exact; a
/// rounding that does not fit a 64-bit word saturates here, which makes the
/// emitted `_round` goal (and usually `_fits`) unprovable — the solver, not the
/// emitter, is what refuses it.
pub fn align_up_u64(bytes: u64, granule: u64) -> u64 {
    let b = u128::from(bytes);
    let g = u128::from(granule);
    let rounded = b.div_ceil(g) * g;
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

fn wait_with_timeout(child: std::process::Child, timeout_ms: u64) -> Option<std::process::Output> {
    let start = std::time::Instant::now();
    let mut child = Some(child);
    loop {
        if let Some(c) = child.as_mut()
            && let Ok(Some(status)) = c.try_wait()
        {
            let c = child.take().unwrap();
            return match c.wait_with_output() {
                Ok(mut out) => {
                    out.status = status;
                    Some(out)
                }
                Err(_) => None,
            };
        }
        if start.elapsed().as_millis() as u64 >= timeout_ms {
            if let Some(mut c) = child.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unfer_protocol::WhymlSpec;

    fn sample_spec() -> WhymlSpec {
        WhymlSpec {
            module_name: "AuthorizeGate".into(),
            function_name: "gate_verdict".into(),
            grants: vec![
                "uk_version".into(),
                "uk_evolve".into(),
                "uk_model_create".into(),
            ],
            required: vec!["uk_version".into(), "uk_evolve".into()],
            kernel_externals: vec![],
            program: unfer_protocol::WhymlProgram::AuthorizeGate,
            op: WhymlOp::Emit,
            timeout_ms: 30_000,
        }
    }

    fn npu_spec() -> WhymlSpec {
        WhymlSpec {
            module_name: "NpuDmaGate".into(),
            function_name: "dma_verdict".into(),
            grants: vec![],
            required: vec![],
            kernel_externals: vec![],
            program: unfer_protocol::WhymlProgram::NpuDmaGate,
            op: WhymlOp::Emit,
            timeout_ms: 30_000,
        }
    }

    #[test]
    fn emit_produces_wellformed_whyml() {
        let report = whyml_emit(&sample_spec()).unwrap();
        assert!(report.verified.is_none(), "Emit op must not verify");
        assert!(
            report.whyml.contains("module AuthorizeGate"),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains("let rec authorize"),
            "{}",
            report.whyml
        );
        assert!(report.whyml.contains("gate_verdict"), "{}", report.whyml);
        assert!(
            report
                .whyml
                .contains("ensures { result = True <-> is_subset required grants }"),
            "the soundness+completeness postcondition must be emitted: {}",
            report.whyml
        );
        assert!(
            report.whyml.contains("lemma subset_transitive"),
            "the no-escalation-path lemma must be emitted"
        );
        assert!(
            report.whyml.contains("why3 extract -D unfer_ocaml.drv"),
            "the extraction instructions must be embedded"
        );
        assert_eq!(report.proof_obligations, PROOF_OBLIGATIONS);
        assert_eq!(report.sha256.len(), 64);
    }

    #[test]
    fn emit_embeds_the_grant_context_for_audit() {
        let report = whyml_emit(&sample_spec()).unwrap();
        assert!(
            report
                .whyml
                .contains("uk_version, uk_evolve, uk_model_create")
        );
        assert!(report.whyml.contains("uk_version, uk_evolve"));
    }

    #[test]
    fn unknown_symbol_is_rejected() {
        let spec = WhymlSpec {
            required: vec!["uk_does_not_exist".into()],
            ..sample_spec()
        };
        let err = whyml_emit(&spec).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");
    }

    #[test]
    fn invalid_identifier_is_rejected() {
        let spec = WhymlSpec {
            module_name: "9lives".into(),
            ..sample_spec()
        };
        let err = whyml_emit(&spec).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");
    }

    #[test]
    fn kernel_externals_are_emitted_as_bindable_vals() {
        let spec = WhymlSpec {
            kernel_externals: vec!["uk_evolve".into()],
            ..sample_spec()
        };
        let report = whyml_emit(&spec).unwrap();
        assert!(
            report.whyml.contains("val uk_evolve"),
            "the external kernel call must be declared: {}",
            report.whyml
        );
        assert!(
            report.whyml.contains("calling the probability kernel"),
            "the direction must be documented"
        );
    }

    #[test]
    fn npu_gate_emits_the_sram_invariant() {
        let report = whyml_emit(&npu_spec()).unwrap();
        assert!(
            report.whyml.contains("module NpuDmaGate"),
            "{}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("val constant MAX_NPU_SRAM : int = 262144"),
            "the hardware constant must be emitted: {}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("ensures { result = True <-> buf.offset + bytes <= MAX_NPU_SRAM }"),
            "the dma_ok soundness+completeness postcondition must be emitted: {}",
            report.whyml
        );
        assert!(
            report.whyml.contains("dma_verdict"),
            "the compiler-pass entrypoint must be emitted"
        );
        assert_eq!(report.proof_obligations, NPU_PROOF_OBLIGATIONS);
        assert_eq!(report.sha256.len(), 64);
    }

    #[test]
    fn npu_gate_emission_is_deterministic() {
        let a = whyml_emit(&npu_spec()).unwrap();
        let b = whyml_emit(&npu_spec()).unwrap();
        assert_eq!(a.whyml, b.whyml);
        assert_eq!(a.sha256, b.sha256);
        assert_eq!(a.proof_obligations, b.proof_obligations);
    }

    #[test]
    fn authorize_gate_emission_is_unchanged_by_the_program_variant() {
        // The default (AuthorizeGate) emission must stay byte-identical to the
        // pinned `lib/why3_plugin/authorize_gate.mlw` in australVM — the
        // `program` field must not perturb it.
        let spec = WhymlSpec {
            program: unfer_protocol::WhymlProgram::AuthorizeGate,
            ..sample_spec()
        };
        let report = whyml_emit(&spec).unwrap();
        assert!(report.whyml.contains("let rec authorize"));
        assert!(report.whyml.contains("lemma subset_transitive"));
        assert_eq!(report.proof_obligations, PROOF_OBLIGATIONS);
    }

    #[test]
    fn prove_without_engine_reports_unavailable() {
        let spec = WhymlSpec {
            op: WhymlOp::Prove,
            ..sample_spec()
        };
        if why3_available() {
            eprintln!("SKIP: why3 present — engine-absence path not exercised");
            return;
        }
        let err = whyml_emit(&spec).unwrap_err();
        assert!(
            matches!(err, KernelError::WhymlUnavailable { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn report_round_trips_through_json() {
        let report = whyml_emit(&sample_spec()).unwrap();
        let json = serde_json::to_string(&report).unwrap();
        let back: WhymlReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back, report);
    }

    #[test]
    fn spec_round_trips_through_json() {
        let spec = WhymlSpec {
            module_name: "AuthorizeGate".into(),
            function_name: "gate_verdict".into(),
            grants: vec!["uk_version".into()],
            required: vec!["uk_version".into()],
            kernel_externals: vec![],
            program: unfer_protocol::WhymlProgram::AuthorizeGate,
            op: WhymlOp::Emit,
            timeout_ms: 5_000,
        };
        let json = serde_json::to_string(&spec).unwrap();
        let back: WhymlSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, spec);
    }

    #[test]
    fn emitted_program_is_deterministic() {
        let a = whyml_emit(&sample_spec()).unwrap();
        let b = whyml_emit(&sample_spec()).unwrap();
        assert_eq!(a.whyml, b.whyml, "the same spec must emit the same program");
        assert_eq!(a.sha256, b.sha256);
    }

    // ── UL2: TRL-U obligations ──────────────────────────────────────────────

    fn trl_u_decls() -> Vec<TrlUDeclaration> {
        let half = Rat::new(1, 2).unwrap();
        let three_quarters = Rat::new(3, 4).unwrap();
        let prob =
            ProbVec::new(vec![half, Rat::new(1, 4).unwrap(), Rat::new(1, 4).unwrap()]).unwrap();
        vec![
            TrlUDeclaration::rat("ln2 / 2", three_quarters),
            TrlUDeclaration::enclosure(
                "kl lower bound",
                &Enclosure::new(half, three_quarters).unwrap(),
            ),
            TrlUDeclaration::prob_vec("pcnl mixture", &prob),
        ]
    }

    #[test]
    fn trl_u_emits_the_fixed_theory_and_counts_goals() {
        let decls = trl_u_decls();
        let report = trl_u_emit("TrlU", &decls, WhymlOp::Emit, 30_000).unwrap();
        assert!(report.verified.is_none(), "Emit must not run the prover");
        for lemma in [
            "lemma interval_add_sound",
            "lemma interval_neg_sound",
            "lemma enclosure_contains",
            "lemma grid_scale_monotone",
        ] {
            assert!(report.whyml.contains(lemma), "{lemma} missing");
        }
        assert!(report.whyml.contains("module TrlU"));
        assert!(
            report
                .whyml
                .contains("constant carrier_bound : int = 4611686018427387904")
        );
        assert!(
            report
                .whyml
                .contains("constant grid_denominator : int = 281474976710656")
        );
        assert_eq!(
            report.goals,
            TRL_U_THEORY_GOALS + decls.len(),
            "one goal per declaration plus the fixed theory"
        );
        assert_eq!(report.sha256.len(), 64);
    }

    #[test]
    fn trl_u_emits_one_goal_per_sort() {
        let report = trl_u_emit("TrlU", &trl_u_decls(), WhymlOp::Emit, 30_000).unwrap();
        assert!(
            report
                .whyml
                .contains("goal d0_ln2_2_carrier: carrier_ok 3 4"),
            "{}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("goal d1_kl_lower_bound_ordered: enclosure_ok 1 2 3 4"),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains(
                "goal d2_pcnl_mixture_simplex: 0 <= 2 /\\ 0 <= 1 /\\ 0 <= 1 /\\ 2 + 1 + 1 = 4"
            ),
            "the simplex goal must use one shared denominator: {}",
            report.whyml
        );
    }

    #[test]
    fn trl_u_gram_certificate_emits_psd_and_rank_goals() {
        let g = vec![
            vec![Rat::from_i64(2).unwrap(), Rat::ZERO],
            vec![Rat::ZERO, Rat::from_i64(3).unwrap()],
        ];
        let witness = crate::usmk::decide_gram(&g, 2).unwrap();
        let decl = TrlUDeclaration::gram("sirk gram", &witness, 2);
        let report = trl_u_emit("TrlU", &[decl], WhymlOp::Emit, 30_000).unwrap();
        assert!(
            report.whyml.contains("goal d0_sirk_gram_psd:"),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains("goal d0_sirk_gram_rank: 2 <= 2"),
            "{}",
            report.whyml
        );
        assert_eq!(report.goals, TRL_U_THEORY_GOALS + 2);
    }

    #[test]
    fn trl_u_emission_is_deterministic() {
        let decls = trl_u_decls();
        let a = trl_u_emit("TrlU", &decls, WhymlOp::Emit, 30_000).unwrap();
        let b = trl_u_emit("TrlU", &decls, WhymlOp::Emit, 30_000).unwrap();
        assert_eq!(a.whyml, b.whyml);
        assert_eq!(a.sha256, b.sha256);
    }

    #[test]
    fn trl_u_refuses_an_invalid_module_name() {
        let err = trl_u_emit("9TrlU", &[], WhymlOp::Emit, 30_000).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");
    }

    #[test]
    fn trl_u_prove_discharges_the_valid_obligations() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL2 leg needs it; the gate requires it)");
            return;
        }
        let report = trl_u_emit("TrlU", &trl_u_decls(), WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(true),
            "every emitted goal must be Valid: {:?}",
            report.error
        );
        assert!(report.error.is_none());
    }

    #[test]
    fn trl_u_prove_rejects_a_falsified_enclosure() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL2 leg needs it; the gate requires it)");
            return;
        }
        // An inverted enclosure is exactly what a buggy `Enclosure::new`
        // (or a mis-rounded grid endpoint) would produce; Why3 must not
        // discharge it, so the solver can reject a wrong witness but never
        // accept one.
        let bad = TrlUDeclaration {
            name: "inverted".into(),
            kind: TrlUKind::Enclosure {
                lo: (1, 2),
                hi: (1, 4),
            },
        };
        let report = trl_u_emit("TrlUBad", &[bad], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(false),
            "an inverted enclosure must fail"
        );
        assert!(report.error.is_some());
    }

    // ── UL3: the §8 tent U-SIRK bounds ──────────────────────────────────────

    /// A mirror-sector vector: zero on `k < M`, and weights on the two lowest
    /// mirror modes so the contraction test is not the trivial zero one and the
    /// exact rationals stay inside the A1 carrier.
    fn mirror_vector(m: u32) -> Vec<Rat> {
        (0..2 * m as usize)
            .map(|k| {
                let k = k as u32;
                match k {
                    _ if k < m => Rat::ZERO,
                    _ if k == m => Rat::ONE,
                    _ if k == m + 1 => Rat::new(1, 2).unwrap(),
                    _ => Rat::ZERO,
                }
            })
            .collect()
    }

    fn tent_bounds(m: u32) -> Vec<TrlUDeclaration> {
        let half = Rat::HALF;
        let s: Vec<Rat> = (0..=3).map(|k| Rat::new(k as i64, 2).unwrap()).collect();
        let s_hat: Vec<Rat> = (0..=3).map(|k| Rat::from_i64(k as i64).unwrap()).collect();
        vec![
            TrlUDeclaration::tent_comm_bound(m).unwrap(),
            TrlUDeclaration::tent_mirror_contract(m, half, &mirror_vector(m)).unwrap(),
            TrlUDeclaration::tent_mehler_order(m).unwrap(),
            TrlUDeclaration::tent_u4_stopping(m, half, Rat::ZERO, Rat::new(1, 10).unwrap())
                .unwrap(),
            TrlUDeclaration::tent_c6_telescoping(3, &s, &s_hat).unwrap(),
        ]
    }

    #[test]
    fn tent_bounds_emit_as_named_goals() {
        let report = trl_u_emit("TentSirk", &tent_bounds(8), WhymlOp::Emit, 30_000).unwrap();
        // The commutator bound is an equality (two goals), the other four are
        // one-sided, so the five §8 bounds declare six goals.
        assert_eq!(report.goals, TRL_U_THEORY_GOALS + 6);
        assert!(
            report
                .whyml
                .contains("goal d0_tentcommmat_opbound_one_m_8_upper: 1 * 1 <= 1 * 1"),
            "{}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("goal d0_tentcommmat_opbound_one_m_8_lower: 1 * 1 <= 1 * 1"),
            "the reverse inequality must make the bound an equality: {}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("goal d1_tentshiftinvert_mirror_bound_m_8_gamma_1_2_upper:"),
            "{}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("goal d2_tent_usirk_order_mehler_feasible_m_8_upper:"),
            "{}",
            report.whyml
        );
        // `U4`'s budget is *strictly* below `Δ_cert`, so its goal is `<`.
        assert!(
            report
                .whyml
                .contains("goal d3_tent_usirk_u4_stopping_m_8_q_1_2_upper: 1 * 10 < 1 * 16"),
            "the stopping budget 1/16 must be strictly below 1/10: {}",
            report.whyml
        );
        assert!(
            report
                .whyml
                .contains("goal d4_tent_usirk_c6_bound_n_3_upper:"),
            "{}",
            report.whyml
        );
        // Each bound is stated once (documented as cross-multiplied), and both
        // denominators' positivity rides along in the goal itself.
        assert_eq!(
            report.whyml.matches("cross-multiplied").count(),
            5,
            "one goal per §8 theorem"
        );
        assert_eq!(
            report.whyml.matches("_upper:").count(),
            5,
            "one upper inequality per §8 theorem"
        );
        assert_eq!(
            report.whyml.matches("_lower:").count(),
            1,
            "only the commutator bound is an equality"
        );
    }

    #[test]
    fn tent_bounds_prove_under_why3() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL2 leg needs it; the gate requires it)");
            return;
        }
        let report = trl_u_emit("TentSirk", &tent_bounds(8), WhymlOp::Prove, 120_000).unwrap();
        assert_eq!(
            report.verified,
            Some(true),
            "every §8 bound must be Valid: {:?}",
            report.error
        );
    }

    #[test]
    fn tent_bounds_refuse_the_section_8_hypotheses() {
        // The order/stopping theorems need M ≥ 8; a smaller horizon is a domain
        // error, not an unprovable goal.
        let err = TrlUDeclaration::tent_mehler_order(4).unwrap_err();
        assert!(matches!(err, UsmkError::SirkDomain { .. }), "{err:?}");
        // A vector with weight below M is not a mirror vector, so the mirror
        // bound cannot be stated for it.
        let mut v = mirror_vector(8);
        v[0] = Rat::ONE;
        let err = TrlUDeclaration::tent_mirror_contract(8, Rat::HALF, &v).unwrap_err();
        assert!(matches!(err, UsmkError::SirkDomain { .. }), "{err:?}");
    }

    #[test]
    fn tent_bound_tampering_is_unprovable() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL2 leg needs it; the gate requires it)");
            return;
        }
        // A bound whose two sides are swapped is exactly what a wrong figure in
        // the Rust parity layer would state; why3 must not discharge it.
        let bad = TrlUDeclaration {
            name: "swapped mirror bound".into(),
            kind: TrlUKind::TentBound {
                lhs: (1, 2),
                rhs: (1, 4),
                relation: TentRelation::Le,
            },
        };
        let report = trl_u_emit("TentSirkBad", &[bad], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(report.verified, Some(false), "1/2 <= 1/4 must fail");
        assert!(report.error.is_some());
    }

    // ── UL3b: CRT finite-precision guards ──────────────────────────────────

    /// The `crt_tent_m2_entry00_exact` frame: `M = 2`, moduli `[3, 5, 7]`, so
    /// `P = 105`, at scale `S = 4`.
    fn crt_frame() -> CrtFrame {
        CrtFrame::new(vec![3, 5, 7], 4).unwrap()
    }

    fn crt_bounds() -> Vec<TrlUDeclaration> {
        let frame = crt_frame();
        vec![
            TrlUDeclaration::crt_wraparound("crt entry00", &frame, Rat::new(7, 4).unwrap())
                .unwrap(),
            TrlUDeclaration::crt_divisibility("crt entry00", &frame, Rat::new(7, 4).unwrap())
                .unwrap(),
            TrlUDeclaration::crt_matrix_budget("crt rank 2", &frame, 2, 1).unwrap(),
            // |1/2 - 1/3| = 1/6 exactly, at the edge of the gap.
            TrlUDeclaration::crt_bridge_gap(
                "crt bridge",
                Rat::HALF,
                Rat::new(1, 3).unwrap(),
                Rat::new(1, 6).unwrap(),
            )
            .unwrap(),
        ]
    }

    #[test]
    fn crt_bounds_emit_as_named_goals() {
        let report = trl_u_emit("CrtSirk", &crt_bounds(), WhymlOp::Emit, 30_000).unwrap();
        // Three one-sided guards plus the two-sided bridge gap.
        assert_eq!(report.goals, TRL_U_THEORY_GOALS + 5);
        // 2·S·|x| + 1 < P at x = 7/4, S = 4, P = 105 → 60 < 105·4.
        assert!(
            report
                .whyml
                .contains("goal d0_crt_entry00_clearance: 60 < 105 * 4 /\\ 0 < 4"),
            "{}",
            report.whyml
        );
        // q.den | S at 7/4 and S = 4 → 4 · 1 = 4.
        assert!(
            report
                .whyml
                .contains("goal d1_crt_entry00_divides: 0 < 4 /\\ 4 * 1 = 4"),
            "{}",
            report.whyml
        );
        // m <= F₀·S at m = 2, F₀ = 1, S = 4.
        assert!(
            report
                .whyml
                .contains("goal d2_crt_rank_2_budget: 0 < 1 /\\ 2 <= 1 * 4"),
            "{}",
            report.whyml
        );
        // The bridge gap is stated from both sides: 6·(1·3 − 1·2) = 6 <= 1·2·3.
        assert!(
            report.whyml.contains(
                "goal d3_crt_bridge_gap_upper: 6 * (1 * 3 - 1 * 2) <= 1 * 2 * 3 /\\ 0 < 2 /\\ 0 < 3 /\\ 0 < 6"
            ),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains(
                "goal d3_crt_bridge_gap_lower: 6 * (1 * 2 - 1 * 3) <= 1 * 2 * 3 /\\ 0 < 2 /\\ 0 < 3 /\\ 0 < 6"
            ),
            "the reverse direction must be a goal of its own: {}",
            report.whyml
        );
    }

    #[test]
    fn crt_bounds_prove_under_why3() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL3b leg needs it; the gate requires it)");
            return;
        }
        let report = trl_u_emit("CrtSirk", &crt_bounds(), WhymlOp::Prove, 120_000).unwrap();
        assert_eq!(
            report.verified,
            Some(true),
            "every UL3b CRT guard must be Valid: {:?}",
            report.error
        );
    }

    #[test]
    fn crt_bound_tampering_is_unprovable() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL3b leg needs it; the gate requires it)");
            return;
        }
        let frame = crt_frame();
        // `x = 100` needs `2·4·100 + 1 = 801 < 105`, which the frame cannot
        // hold: exactly the wraparound the Rust checker refuses as
        // `UsmkError::CrtWraparound`, and why3 must not discharge it either.
        let bad =
            TrlUDeclaration::crt_wraparound("wrapped entry", &frame, Rat::from_i64(100).unwrap())
                .unwrap();
        let report = trl_u_emit("CrtSirkBad", &[bad], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(report.verified, Some(false), "801 < 105 must fail");
        assert!(report.error.is_some());
        // A denominator outside the scale (`1/3` at `S = 4`) is refused by the
        // Rust checker as `CrtScale`; the goal states it so the prover agrees.
        let bad =
            TrlUDeclaration::crt_divisibility("off-scale entry", &frame, Rat::new(1, 3).unwrap())
                .unwrap();
        let report = trl_u_emit("CrtSirkBad", &[bad], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(report.verified, Some(false), "3 does not divide 4");
    }

    #[test]
    fn crt_bounds_refuse_a_negative_budget() {
        let frame = crt_frame();
        let err = TrlUDeclaration::crt_matrix_budget("bad rank", &frame, 2, 0).unwrap_err();
        assert!(matches!(err, UsmkError::CrtDomain { .. }), "{err:?}");
    }

    // ── UL4b: hardware-bound QF_BV obligations ──────────────────────────────

    fn hw_obligations() -> Vec<HwObligation> {
        vec![
            // A 256 KiB NPU checkpoint on a 16 MiB SRAM with a 256-byte granule.
            HwObligation::capacity(
                "pcnl checkpoint",
                MemSpace::NpuSram,
                262_144,
                256,
                16_777_216,
            ),
            // Three concurrent 512 KiB checkpoints at the peak.
            HwObligation::peak(
                "pcnl peak",
                MemSpace::NpuSram,
                &[524_288, 524_288, 524_288],
                16_777_216,
            ),
            // L2 -> SMEM after a release-acquire, consumed as `Const`.
            HwObligation::seam(
                "sirk tile stage",
                &[Footprint::Const, Footprint::Const],
                Footprint::Const,
            ),
        ]
    }

    #[test]
    fn hw_emits_the_order_lemmas_and_counts_goals() {
        let obligations = hw_obligations();
        let report = hw_emit("HwBounds", &obligations, WhymlOp::Emit, 30_000).unwrap();
        assert!(report.verified.is_none(), "Emit must not run the prover");
        assert!(report.whyml.contains("module HwBounds"));
        assert!(report.whyml.contains("use bv.BV64"));
        for lemma in [
            "lemma word_ule_refl",
            "lemma word_ule_trans",
            "lemma word_ult_ule",
        ] {
            assert!(report.whyml.contains(lemma), "{lemma} missing");
        }
        // 2 (capacity) + 3 (peak: 2 narrow steps + fits) + 3 (seam: 2 hops + demand)
        assert_eq!(report.goals, HW_THEORY_GOALS + 2 + 3 + 3);
        assert_eq!(report.sha256.len(), 64);
    }

    #[test]
    fn hw_capacity_goal_is_a_ground_word_comparison() {
        let report = hw_emit("HwBounds", &hw_obligations(), WhymlOp::Emit, 30_000).unwrap();
        assert!(
            report.whyml.contains(
                "goal h0_pcnl_checkpoint_round: BV64.ule (0x0000_0000_0004_0000 : BV64.t) (BV64.add"
            ),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains(
                "goal h0_pcnl_checkpoint_fits: BV64.ule (0x0000_0000_0004_0000 : BV64.t) (0x0000_0000_0100_0000 : BV64.t)"
            ),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains(
                "goal h1_pcnl_peak_narrow1: BV64.ule (0x0000_0000_0008_0000 : BV64.t) (BV64.add (0x0000_0000_0008_0000 : BV64.t) (0x0000_0000_0008_0000 : BV64.t))"
            ),
            "{}",
            report.whyml
        );
    }

    #[test]
    fn hw_seam_goals_encode_the_footprint_order() {
        let report = hw_emit(
            "HwSeam",
            &[HwObligation::seam(
                "npu return",
                &[Footprint::Const, Footprint::Top],
                Footprint::Const,
            )],
            WhymlOp::Emit,
            30_000,
        )
        .unwrap();
        // The claim is the weakest hop (Top = 2), and a Const demand is 1.
        assert!(
            report.whyml.contains(
                "goal h0_npu_return_hop1: BV64.ule (0x0000_0000_0000_0002 : BV64.t) (0x0000_0000_0000_0002 : BV64.t)"
            ),
            "{}",
            report.whyml
        );
        assert!(
            report.whyml.contains(
                "goal h0_npu_return_demand: BV64.ule (0x0000_0000_0000_0002 : BV64.t) (0x0000_0000_0000_0001 : BV64.t)"
            ),
            "{}",
            report.whyml
        );
    }

    #[test]
    fn hw_refuses_an_unemittable_obligation() {
        let zero_granule = HwObligation::capacity("bad", MemSpace::Hbm, 8, 0, 1024);
        let err = hw_emit("HwBad", &[zero_granule], WhymlOp::Emit, 30_000).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");

        let empty_peak = HwObligation::peak("empty", MemSpace::Hbm, &[], 1024);
        let err = hw_emit("HwBad", &[empty_peak], WhymlOp::Emit, 30_000).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");

        let empty_seam = HwObligation::seam("no hop", &[], Footprint::Const);
        let err = hw_emit("HwBad", &[empty_seam], WhymlOp::Emit, 30_000).unwrap_err();
        assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");
    }

    #[test]
    fn the_arithmetic_view_keeps_the_cross_check_alive() {
        // A plan's obligations include bit tests the solver leg cannot emit, so
        // the cross-check sees the arithmetic half instead of silently losing
        // the whole set.
        let full = vec![
            HwObligation::capacity("tile", MemSpace::Smem, 4096, 128, 233472),
            HwObligation::edge("cpu_dram -> hbm", 0b10, 1),
            HwObligation::visibility("hbm from device", 0b1111, 3),
            HwObligation::seam("stage", &[Footprint::Const], Footprint::Const),
        ];
        let arithmetic = arithmetic_obligations(&full);
        assert_eq!(arithmetic.len(), 2);
        assert!(matches!(arithmetic[0], HwObligation::Capacity { .. }));
        assert!(matches!(arithmetic[1], HwObligation::Seam { .. }));
        // And it emits, which the full set does not.
        assert!(hw_emit("HwHalf", &arithmetic, WhymlOp::Emit, 30_000).is_ok());
    }

    #[test]
    fn hw_refuses_the_bit_tests_it_cannot_emit() {
        // `E6002`/`E6003` are `mask & (1 << index)`: bitwise, and the pointwise
        // `bw_*` axioms do not close at 64 bits, so this leg refuses them rather
        // than emitting a goal it cannot discharge. They stay certified — by
        // `bvcert`, which bit-blasts them (see the `buildgate` tests).
        for obligation in [
            HwObligation::edge("cpu_dram -> hbm", 0b10, 1),
            HwObligation::visibility("hbm from device", 0b1111, 3),
        ] {
            let err = hw_emit("HwBits", &[obligation], WhymlOp::Emit, 30_000).unwrap_err();
            assert!(matches!(err, KernelError::WhymlInvalid { .. }), "{err:?}");
            assert!(err.to_string().contains("bit test"), "{err}");
        }
    }

    #[test]
    fn hw_emission_is_deterministic() {
        let a = hw_emit("HwBounds", &hw_obligations(), WhymlOp::Emit, 30_000).unwrap();
        let b = hw_emit("HwBounds", &hw_obligations(), WhymlOp::Emit, 30_000).unwrap();
        assert_eq!(a.whyml, b.whyml);
        assert_eq!(a.sha256, b.sha256);
    }

    #[test]
    fn hw_prove_discharges_the_admitted_bounds() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL4b BV leg needs it; the gate requires it)");
            return;
        }
        let report = hw_emit("HwBounds", &hw_obligations(), WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(true),
            "every emitted word goal must be Valid: {:?}",
            report.error
        );
        assert!(report.error.is_none());
    }

    #[test]
    fn hw_prove_rejects_a_wrapped_budget() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL4b BV leg needs it; the gate requires it)");
            return;
        }
        // A granule rounding that overflows 64 bits: the structural checker
        // would refuse it too, but the point here is that the *solver* refuses
        // it — a budget admitted only by wraparound stays unproved.
        let wrapped = HwObligation::Capacity {
            name: "wraps".into(),
            space: "hbm".into(),
            bytes: u64::MAX - 8,
            granule: 4096,
            capacity: u64::MAX,
        };
        let report = hw_emit("HwWrap", &[wrapped], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(false),
            "a wrapping budget must not be discharged"
        );
    }

    #[test]
    fn hw_prove_rejects_a_tampered_seam_claim() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL4b BV leg needs it; the gate requires it)");
            return;
        }
        // Claiming `Const` for a seam whose second hop arrived `Top` is the
        // bug this leg exists to catch: `check_seam` computes the max, but a
        // caller can construct the claim, and the solver must refute it.
        let tampered = HwObligation::Seam {
            name: "optimistic".into(),
            hops: vec![Footprint::Const, Footprint::Top],
            claimed: Footprint::Const,
            required: Footprint::Const,
        };
        let report = hw_emit("HwSeamBad", &[tampered], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(false),
            "a Top hop under a Const claim must fail"
        );
    }

    #[test]
    fn trl_u_prove_rejects_a_carrier_overflow() {
        if !why3_available() {
            eprintln!("SKIP: why3 not on PATH (the UL2 leg needs it; the gate requires it)");
            return;
        }
        let over = TrlUDeclaration {
            name: "over".into(),
            kind: TrlUKind::Rat {
                num: 1 << 62,
                den: 1,
            },
        };
        let report = trl_u_emit("TrlUOver", &[over], WhymlOp::Prove, 60_000).unwrap();
        assert_eq!(
            report.verified,
            Some(false),
            "|v| = 2^62 is outside the carrier"
        );
    }
}
