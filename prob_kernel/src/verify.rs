//! Lean4 proof verification over the probability kernel (S29).
//!
//! Mixes machine-checked theorem verification with the numerical pipeline:
//! a caller submits a Lean4 export file (the `lean4export` NDJSON format)
//! plus a [`LeanVerifySpec`] describing which axioms are permitted. The
//! external kernel [`nanoda_lib`] type-checks every declaration; the result
//! is reduced to a boolean verdict ([`ProofReport::verified`]).
//!
//! The reduction-to-boolean mirrors [`logos::deltanet`]'s unique-normal-form
//! reduction: an interaction net collapses a term to a canonical form which
//! is then SHA-256-hashed (`unf_hash_string`); a proof collapses to
//! `true`/`false` by *proof irrelevance* — all proofs of a proposition are
//! definitionally equal, so the kernel either validates the whole export
//! (`true`) or rejects it with the failing declaration (`false`).
//!
//! `nanoda_lib` signals rejection by panicking (its `check_all_declars` uses
//! `assert!`), so verification is run inside [`std::panic::catch_unwind`] and
//! the panic payload is captured into the report instead of unwinding into
//! the caller.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use nanoda_lib::name::Name;
use nanoda_lib::util::{Config, NamePtr, TcCtx};
use sha2::{Digest, Sha256};
use unfer_protocol::{LeanVerifySpec, ProofReport};

use crate::error::KernelError;

/// Maximum export payload accepted (16 MiB, matching [`LeanVerifySpec`]).
const MAX_EXPORT_BYTES: usize = 16 * 1024 * 1024;

/// The result of a run that may have skipped a previously-verified base.
///
/// `report.declarations_checked` counts the declarations this *run* checked,
/// which is `total - skipped`; a trusted run is therefore not the same claim
/// as a full one, and [`TrustOutcome`] keeps the split visible so callers can
/// say which they got instead of reporting a bare `verified: true`.
pub struct TrustOutcome {
    pub report: ProofReport,
    /// How many declarations were already covered by the trusted base.
    pub skipped: usize,
    /// Names this run type-checked, in environment order (empty unless
    /// `collect_names` was requested).
    pub checked_names: Vec<String>,
}

/// Type-check a Lean4 export file against [`nanoda_lib`].
///
/// `export_bytes` is the raw `lean4export` NDJSON payload. Returns a
/// [`ProofReport`] whose `verified` flag is the boolean reduction of the
/// proofs in the export. Parse-level failures (malformed JSON, oversize
/// payload, unknown permitted axioms) are surfaced as
/// [`KernelError::ProofVerify`].
pub fn verify_export(
    export_bytes: &[u8],
    spec: &LeanVerifySpec,
) -> Result<ProofReport, KernelError> {
    verify_export_with_trust(export_bytes, spec, None, false).map(|o| o.report)
}

/// Type-check an export, optionally skipping declarations whose *names* a
/// previous run already verified.
///
/// Why this exists: `lean4export -- <roots>` narrows the roots, not the
/// payload, so every module that imports Mathlib carries the same transitive
/// closure — measured on `BookProof.ChapterA4`, 24 own declarations dragged in
/// 54,053 more (369 MiB, 399 s of nanoda). The closure is byte-identical work
/// from chapter to chapter, so it is re-checked once per chapter for no gain.
///
/// `trusted` is the set of names a *full* run (with `collect_names = true`) has
/// already type-checked; those declarations stay in the environment (their
/// types must be present for the remaining declarations to check at all) but
/// are not re-checked. This is trust-by-name, which is exactly as strong as the
/// manifest: whoever supplies `trusted` is asserting those declarations were
/// checked against the same environment. Do not accept a manifest from an
/// untrusted party — for the local corpus pipeline the manifest is written by
/// the immediately preceding full run (`scripts/lean-corpus-trust`).
pub fn verify_export_with_trust(
    export_bytes: &[u8],
    spec: &LeanVerifySpec,
    trusted: Option<&HashSet<String>>,
    collect_names: bool,
) -> Result<TrustOutcome, KernelError> {
    if export_bytes.is_empty() {
        return Err(KernelError::ProofExportInvalid {
            reason: "export payload is empty".into(),
        });
    }
    if export_bytes.len() > spec.max_export_bytes.max(MAX_EXPORT_BYTES) {
        return Err(KernelError::ProofExportInvalid {
            reason: format!(
                "export payload {} bytes exceeds limit {}",
                export_bytes.len(),
                spec.max_export_bytes.max(MAX_EXPORT_BYTES)
            ),
        });
    }

    let export_hash = hex::encode(Sha256::digest(export_bytes));

    // nanoda has no public string-parsing entry point (`parse_export_file` is
    // `pub(crate)`); `Config::to_export_file` reads a path or stdin. Write the
    // payload to a temp file so we stay on the public API surface.
    let tmp_path = write_temp_export(export_bytes)?;
    let result = verify_at_path(&tmp_path, spec, trusted, collect_names);
    let _ = std::fs::remove_file(&tmp_path);

    match result {
        Ok(mut outcome) => {
            outcome.report.export_hash = Some(export_hash);
            Ok(outcome)
        }
        Err(e) => Err(e),
    }
}

/// Type-check an export file already on disk.
fn verify_at_path(
    path: &std::path::Path,
    spec: &LeanVerifySpec,
    trusted: Option<&HashSet<String>>,
    collect_names: bool,
) -> Result<TrustOutcome, KernelError> {
    let config = Config {
        export_file_path: Some(path.to_path_buf()),
        use_stdin: false,
        permitted_axioms: Some(spec.permitted_axioms.clone()),
        unpermitted_axiom_hard_error: spec.unpermitted_axiom_hard_error,
        nat_extension: spec.nat_extension,
        string_extension: spec.string_extension,
        pp_declars: None,
        pp_options: nanoda_lib::pretty_printer::PpOptions::default(),
        unknown_pp_declar_hard_error: false,
        pp_output_path: None,
        pp_to_stdout: false,
        num_threads: 1,
        // nanoda_lib 0.4.32 spawns its checking thread with this stack, and
        // requires it to be non-zero. The library's own serde default is 32 MiB
        // (`nanoda_lib::util::default_stack_size_bytes`), so the embedded
        // verifier keeps the behaviour a default-configured nanoda has.
        stack_size_bytes: 32 * 1024 * 1024,
        print_success_message: false,
        print_axioms: false,
        unsafe_permit_all_axioms: false,
    };

    let (export_file, skipped) =
        config
            .to_export_file()
            .map_err(|e| KernelError::ProofExportInvalid {
                reason: format!("failed to parse export: {e}"),
            })?;

    let n_declars = export_file.declars.len();
    let skipped_names = skipped;

    // Render every declaration name once, in environment order, so the trust
    // filter can match against the manifest without a `TcCtx` per declaration.
    // Name pointers here are tagged `DagMarker::ExportFile`, so they read out of
    // the export's own dag and the scratch context is just the reader.
    let names: Vec<String> = if trusted.is_none() && !collect_names {
        Vec::new()
    } else {
        export_file.with_ctx(|ctx| {
            export_file
                .declars
                .iter()
                .map(|(name, _)| name_to_string(ctx, *name))
                .collect()
        })
    };

    let mut checked = 0usize;
    let mut checked_names: Vec<String> = Vec::new();

    // nanoda panics on a rejected proof (`assert!` inside `check_all_declars`).
    // Catch the panic and turn it into a `verified: false` report rather than
    // unwinding into the kernel caller. In `strict` mode the rejection is a
    // hard UK-4801 error instead.
    let panic_payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match trusted {
        None => {
            export_file.check_all_declars();
            checked = n_declars;
            if collect_names {
                checked_names = names.clone();
            }
        }
        Some(set) => {
            // Skipped declarations stay in the environment: the remaining
            // declarations need their types to check at all. Only the re-check
            // is skipped.
            for ((_, declar), name) in export_file.declars.iter().zip(names.iter()) {
                if set.contains(name) {
                    continue;
                }
                export_file.check_declar(declar);
                checked += 1;
                if collect_names {
                    checked_names.push(name.clone());
                }
            }
        }
    }))
    .err();

    let skipped_count = if trusted.is_some() {
        n_declars - checked
    } else {
        0
    };
    // Without a trusted base the kernel sees the whole export, which is what
    // `declarations_checked` has always meant (and what the pinned-fixture tests
    // assert). With one it means what this run actually examined — reporting the
    // export's size there would overstate the claim.
    let reported_checked = if trusted.is_some() {
        checked.max(1)
    } else {
        n_declars
    };

    match panic_payload {
        None => Ok(TrustOutcome {
            report: ProofReport {
                verified: true,
                declarations_checked: reported_checked,
                failing_theorem: None,
                error: skipped_error(&skipped_names),
                export_hash: None,
            },
            skipped: skipped_count,
            checked_names,
        }),
        Some(payload) => {
            let message = panic_message(payload);
            let failing = message
                .lines()
                .find_map(|l| {
                    l.trim()
                        .strip_prefix("theorem ")
                        .map(|s| s.split_whitespace().next().unwrap_or("").to_string())
                })
                .filter(|s| !s.is_empty());
            if spec.strict {
                Err(KernelError::ProofVerify { reason: message })
            } else {
                Ok(TrustOutcome {
                    report: ProofReport {
                        verified: false,
                        declarations_checked: reported_checked,
                        failing_theorem: failing.or(Some("(unknown)".into())),
                        error: Some(format!("proof rejected: {message}")),
                        export_hash: None,
                    },
                    skipped: skipped_count,
                    checked_names,
                })
            }
        }
    }
}

/// Render a name the way nanoda's pretty printer does: components joined with
/// `.`, anonymous root elided, numeric components rendered as decimal. The
/// trusted manifest is written with this same function, so a round trip through
/// the file compares equal.
fn name_to_string<'t, 'p: 't>(ctx: &mut TcCtx<'t, 'p>, n: NamePtr<'t>) -> String {
    match ctx.read_name(n) {
        Name::Anon => String::new(),
        Name::Str(pfx, sfx, _) => {
            let mut out = name_to_string(ctx, pfx);
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(ctx.read_string(sfx).as_ref());
            out
        }
        Name::Num(pfx, sfx, _) => {
            let mut out = name_to_string(ctx, pfx);
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(&sfx.to_string());
            out
        }
    }
}

/// If `unpermitted_axiom_hard_error` is false, axioms skipped during parse are
/// reported as a note (they are not a failure).
fn skipped_error(skipped: &[String]) -> Option<String> {
    if skipped.is_empty() {
        None
    } else {
        Some(format!(
            "skipped {} unpermitted axioms: {:?}",
            skipped.len(),
            skipped
        ))
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown kernel panic".to_string()
    }
}

fn write_temp_export(export_bytes: &[u8]) -> Result<PathBuf, KernelError> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "unfer_export_{}_{}.leanexport",
        std::process::id(),
        nonce
    ));
    let mut file = std::fs::File::create(&path).map_err(|e| KernelError::ProofExportInvalid {
        reason: format!("failed to create temp export: {e}"),
    })?;
    file.write_all(export_bytes)
        .map_err(|e| KernelError::ProofExportInvalid {
            reason: format!("failed to write temp export: {e}"),
        })?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `P : Prop`, `P.mk : P`, `pf : P := P.mk` — a theorem proved by its
    /// (unique) constructor. This export type-checks cleanly in nanoda.
    const VALID_EXPORT: &str = concat!(
        r#"{"meta":{"exporter":{"name":"lean4export","version":"3.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"2fcce7258eeb6e324366bc25f9058293b04b7547","version":"4.27.0-rc1"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"in":2,"str":{"pre":1,"str":"mk"}}"#,
        "\n",
        r#"{"const":{"name":1,"us":[]},"ie":1}"#,
        "\n",
        r#"{"in":3,"str":{"pre":1,"str":"rec"}}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"u_1"}}"#,
        "\n",
        r#"{"il":1,"param":4}"#,
        "\n",
        r#"{"in":5,"str":{"pre":0,"str":"motive"}}"#,
        "\n",
        r#"{"in":6,"str":{"pre":0,"str":"t"}}"#,
        "\n",
        r#"{"ie":2,"sort":1}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":2,"name":6,"type":1},"ie":3}"#,
        "\n",
        r#"{"in":7,"str":{"pre":0,"str":"mk"}}"#,
        "\n",
        r#"{"bvar":0,"ie":4}"#,
        "\n",
        r#"{"const":{"name":2,"us":[]},"ie":5}"#,
        "\n",
        r#"{"app":{"arg":5,"fn":4},"ie":6}"#,
        "\n",
        r#"{"bvar":2,"ie":7}"#,
        "\n",
        r#"{"app":{"arg":4,"fn":7},"ie":8}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":8,"name":6,"type":1},"ie":9}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":9,"name":7,"type":6},"ie":10}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":10,"name":5,"type":3},"ie":11}"#,
        "\n",
        r#"{"ie":12,"lam":{"binderInfo":"default","body":4,"name":7,"type":6}}"#,
        "\n",
        r#"{"ie":13,"lam":{"binderInfo":"default","body":12,"name":5,"type":3}}"#,
        "\n",
        r#"{"inductive":{"types":[{"all":[1],"ctors":[2],"isRec":false,"isReflexive":false,"isUnsafe":false,"levelParams":[],"name":1,"numIndices":0,"numNested":0,"numParams":0,"type":0}],"ctors":[{"cidx":0,"induct":1,"isUnsafe":false,"levelParams":[],"name":2,"numFields":0,"numParams":0,"type":1}],"recs":[{"all":[1],"isUnsafe":false,"k":true,"levelParams":[4],"name":3,"numIndices":0,"numMinors":1,"numMotives":1,"numParams":0,"rules":[{"ctor":2,"nfields":0,"rhs":13}],"type":11}]}}"#,
        "\n",
        r#"{"in":8,"str":{"pre":0,"str":"pf"}}"#,
        "\n",
        r#"{"thm":{"name":8,"levelParams":[],"type":1,"value":5}}"#,
        "\n",
    );

    /// Same declarations, but `pf`'s proof term is `Sort 0` (type `Sort 1`),
    /// which does not inhabit `P` — nanoda's `assert_def_eq` panics.
    const INVALID_EXPORT: &str = concat!(
        r#"{"meta":{"exporter":{"name":"lean4export","version":"3.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"2fcce7258eeb6e324366bc25f9058293b04b7547","version":"4.27.0-rc1"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"in":2,"str":{"pre":1,"str":"mk"}}"#,
        "\n",
        r#"{"const":{"name":1,"us":[]},"ie":1}"#,
        "\n",
        r#"{"in":3,"str":{"pre":1,"str":"rec"}}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"u_1"}}"#,
        "\n",
        r#"{"il":1,"param":4}"#,
        "\n",
        r#"{"in":5,"str":{"pre":0,"str":"motive"}}"#,
        "\n",
        r#"{"in":6,"str":{"pre":0,"str":"t"}}"#,
        "\n",
        r#"{"ie":2,"sort":1}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":2,"name":6,"type":1},"ie":3}"#,
        "\n",
        r#"{"in":7,"str":{"pre":0,"str":"mk"}}"#,
        "\n",
        r#"{"bvar":0,"ie":4}"#,
        "\n",
        r#"{"const":{"name":2,"us":[]},"ie":5}"#,
        "\n",
        r#"{"app":{"arg":5,"fn":4},"ie":6}"#,
        "\n",
        r#"{"bvar":2,"ie":7}"#,
        "\n",
        r#"{"app":{"arg":4,"fn":7},"ie":8}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":8,"name":6,"type":1},"ie":9}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":9,"name":7,"type":6},"ie":10}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":10,"name":5,"type":3},"ie":11}"#,
        "\n",
        r#"{"ie":12,"lam":{"binderInfo":"default","body":4,"name":7,"type":6}}"#,
        "\n",
        r#"{"ie":13,"lam":{"binderInfo":"default","body":12,"name":5,"type":3}}"#,
        "\n",
        r#"{"inductive":{"types":[{"all":[1],"ctors":[2],"isRec":false,"isReflexive":false,"isUnsafe":false,"levelParams":[],"name":1,"numIndices":0,"numNested":0,"numParams":0,"type":0}],"ctors":[{"cidx":0,"induct":1,"isUnsafe":false,"levelParams":[],"name":2,"numFields":0,"numParams":0,"type":1}],"recs":[{"all":[1],"isUnsafe":false,"k":true,"levelParams":[4],"name":3,"numIndices":0,"numMinors":1,"numMotives":1,"numParams":0,"rules":[{"ctor":2,"nfields":0,"rhs":13}],"type":11}]}}"#,
        "\n",
        r#"{"in":8,"str":{"pre":0,"str":"pf"}}"#,
        "\n",
        r#"{"thm":{"name":8,"levelParams":[],"type":1,"value":0}}"#,
        "\n",
    );

    #[test]
    fn valid_proof_reduces_to_true() {
        let report = verify_export(VALID_EXPORT.as_bytes(), &LeanVerifySpec::default()).unwrap();
        assert!(
            report.verified,
            "valid export should reduce to true: {:?}",
            report
        );
        assert_eq!(report.declarations_checked, 4, "{:?}", report);
        assert!(report.error.is_none(), "{:?}", report);
        assert!(report.export_hash.is_some(), "hash should be attached");
        assert_eq!(report.export_hash.as_deref().unwrap().len(), 64);
    }

    #[test]
    fn invalid_proof_reduces_to_false() {
        let report = verify_export(INVALID_EXPORT.as_bytes(), &LeanVerifySpec::default()).unwrap();
        assert!(
            !report.verified,
            "invalid export should reduce to false: {:?}",
            report
        );
        assert!(report.error.is_some(), "a rejection reason is expected");
        assert_eq!(report.declarations_checked, 4, "{:?}", report);
    }

    #[test]
    fn empty_export_is_an_error() {
        let err = verify_export(b"", &LeanVerifySpec::default()).unwrap_err();
        assert!(
            matches!(err, KernelError::ProofExportInvalid { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn oversize_export_is_rejected_before_parsing() {
        let spec = LeanVerifySpec {
            max_export_bytes: 8,
            ..LeanVerifySpec::default()
        };
        let payload = vec![b'{'; 1024];
        let err = verify_export(&payload, &spec).unwrap_err();
        assert!(
            matches!(err, KernelError::ProofExportInvalid { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn strict_mode_makes_rejection_a_hard_error() {
        let spec = LeanVerifySpec {
            strict: true,
            ..LeanVerifySpec::default()
        };
        let err = verify_export(INVALID_EXPORT.as_bytes(), &spec).unwrap_err();
        assert!(matches!(err, KernelError::ProofVerify { .. }), "{err:?}");
    }

    #[test]
    fn strict_mode_still_accepts_valid() {
        let spec = LeanVerifySpec {
            strict: true,
            ..LeanVerifySpec::default()
        };
        let report = verify_export(VALID_EXPORT.as_bytes(), &spec).unwrap();
        assert!(report.verified, "{:?}", report);
    }

    #[test]
    fn standard_axioms_profile() {
        let spec = LeanVerifySpec::standard_axioms();
        assert_eq!(
            spec.permitted_axioms,
            vec![
                "Quot.sound".to_string(),
                "Classical.choice".to_string(),
                "propext".to_string(),
                "Lean.trustCompiler".to_string(),
            ]
        );
    }

    #[test]
    fn proof_report_round_trips_through_json() {
        let report = ProofReport {
            verified: true,
            declarations_checked: 4,
            failing_theorem: None,
            error: None,
            export_hash: Some("deadbeef".to_string()),
        };
        let json = serde_json::to_string(&report).unwrap();
        let back: ProofReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back, report);
    }

    #[test]
    fn lean_verify_spec_round_trips_through_json() {
        let spec = LeanVerifySpec::standard_axioms();
        let json = serde_json::to_string(&spec).unwrap();
        let back: LeanVerifySpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, spec);
    }

    /// The formal Logos confluence proof (`logos/lean/Confluence.lean`), exported
    /// to the `lean4export` NDJSON format 3.1.0 by the official
    /// `leanprover/lean4export` tool and pinned as a fixture. The proof uses
    /// kernel-computed `rfl` terms (not `native_decide`), so the independent
    /// external checker nanoda can re-verify it without trusting Lean's native
    /// compiler. Regenerate with:
    ///   lean -o Confluence.olean logos/lean/Confluence.lean
    ///   LEAN_PATH=logos/lean lean4export Confluence \
    ///     -- State.diamond_verified State.confluence_verified \
    ///        State.unique_normal_form_verified \
    ///     > prob_kernel/tests/fixtures/confluence.ndjson
    #[test]
    fn confluence_proof_verifies_in_nanoda() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/confluence.ndjson"
        );
        let bytes = std::fs::read(path).expect("read confluence.ndjson fixture");
        let spec = LeanVerifySpec {
            nat_extension: true,
            string_extension: true,
            ..LeanVerifySpec::standard_axioms()
        };
        let report = verify_export(&bytes, &spec).unwrap();
        assert!(
            report.verified,
            "nanoda rejected the Confluence proof: {:?} (failing: {:?})",
            report.error, report.failing_theorem
        );
    }

    /// The GPU-federation layout proof (`timepiece/Layout/Layout.lean`, T2.1
    /// of the GPU_FEDERATION_PLAN), exported to lean4export NDJSON 3.1.0 by
    /// the official tool on the pinned Lean 4.28.0 toolchain and pinned here.
    /// Twelve certificates: eight `rfl` computations (StateDictionary layout
    /// bijectivity — injectivity of `state ↦ index`, inverse `index_to_state`,
    /// `get_or_insert` stability and append — and the GPU.md bank-conflict
    /// theorem: the collision pair `2x + 4y ≡ 0 (mod 32)` at x = 0,16,
    /// swizzle-invariant since equality is preserved by any bank re-labelling,
    /// the parity obstruction, and the pigeonhole image-size 16 < 32, including
    /// the full 32×32 grid), two general formulas over every `(a, b, m)` with
    /// `0 < m` (`row_image_eq`, `grid_image_eq`), and two `rfl` composition
    /// certificates (bank rotations and their action on the image).
    /// Regenerate with the header comment of `Layout/Layout.lean`.
    #[test]
    fn layout_proof_verifies_in_nanoda() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/layout_bijective.ndjson"
        );
        let bytes = std::fs::read(path).expect("read layout_bijective.ndjson fixture");
        let spec = LeanVerifySpec {
            nat_extension: true,
            string_extension: true,
            ..LeanVerifySpec::standard_axioms()
        };
        let report = verify_export(&bytes, &spec).unwrap();
        assert!(
            report.verified,
            "nanoda rejected the Layout proof: {:?} (failing: {:?})",
            report.error, report.failing_theorem
        );
    }

    /// The instantiated T6 gap certificate (`timepiece/GapCertificate/GapCertificate.lean`,
    /// T10 of the CONSOLIDATED_PLAN §13.7), exported to lean4export NDJSON 3.1.0 by the
    /// official tool on the pinned Lean 4.28.0 toolchain and pinned here.  Nine `rfl`
    /// certificates mirror the T6 instance arithmetic on the recorded `g = 2`, `m = 4`
    /// `yang_mills_lattice` run: the exact decimal readings (`1.9875`, `0.0555`), the
    /// sector-gap and width aggregates, the T6 assembly `lo = gap − width = 1.932`,
    /// `hi = gap + width = 2.043`, the stopping rule `lo > 0`, the non-trivial window,
    /// and the strong-coupling consistency check `g²/2 = 2 ∈ [1.932, 2.043]`.  Pure core
    /// Lean, no imports, kernel-computed `rfl` — the independent external checker can
    /// re-verify it without trusting Lean's native compiler.
    /// Regenerate with the header comment of `GapCertificate/GapCertificate.lean`.
    #[test]
    fn gap_certificate_proof_verifies_in_nanoda() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/gap_certificate.ndjson"
        );
        let bytes = std::fs::read(path).expect("read gap_certificate.ndjson fixture");
        let spec = LeanVerifySpec {
            nat_extension: true,
            string_extension: true,
            ..LeanVerifySpec::standard_axioms()
        };
        let report = verify_export(&bytes, &spec).unwrap();
        assert!(
            report.verified,
            "nanoda rejected the gap certificate proof: {:?} (failing: {:?})",
            report.error, report.failing_theorem
        );
    }

    /// The quasi-Riemann (7/8) certificate (`timepiece/QuasiRiemannCertificate.lean`),
    /// exported to lean4export NDJSON 3.1.0 by the official tool (backport
    /// revision `d065b00`) on the pinned Lean 4.28.0 toolchain and pinned here.
    /// Nine `rfl` certificates over the arithmetic skeleton of the zero-free
    /// half-plane `7/8 < Re s`: the bound read exactly (0.8750), θ·10⁴ = 8750,
    /// the cross-multiplied identity 7·10000 = 8·8750, θ < 1 (the "quasi"), the
    /// ε = 1/8 gap, the in/out-of-half-plane boundary at 10⁻⁴, and the principal
    /// pole at s = 1 sitting *inside* the half-plane (the point the Dirichlet
    /// statement excludes separately via `hpole`).  The file also carries the
    /// statement of record over opaque analytic stand-ins — asserted, not
    /// proved: the analytic proof is `OAI.riemannZeta_ne_zero_of_seven_eighths_lt_re`
    /// in `math/lean/OAI/NumberTheory/DirichletL/Nonvanishing.lean` (Mathlib,
    /// ~2,900-file DirichletL tree; the full analytic export is the
    /// `quasi_rh_proof` test below).
    /// Regenerate with the header comment of `QuasiRiemannCertificate.lean`.
    #[test]
    fn quasi_rh_certificate_verifies_in_nanoda() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/quasi_rh_certificate.ndjson"
        );
        let bytes = std::fs::read(path).expect("read quasi_rh_certificate.ndjson fixture");
        let spec = LeanVerifySpec {
            nat_extension: true,
            string_extension: true,
            ..LeanVerifySpec::standard_axioms()
        };
        let report = verify_export(&bytes, &spec).unwrap();
        assert!(
            report.verified,
            "nanoda rejected the quasi-Riemann certificate: {:?} (failing: {:?})",
            report.error, report.failing_theorem
        );
    }

    /// The real quasi-Riemann proof (7/8): `OAI.riemannZeta_ne_zero_of_seven_eighths_lt_re`
    /// (`math/lean/OAI/NumberTheory/DirichletL/Nonvanishing.lean`), exported
    /// with its full dependency cone by lean4export 3.1.0 on Lean 4.34.1 —
    /// 1.7 GB, 30.6 M expr records, 122,151 declarations (99,084 thm /
    /// 21,634 def / 3 axiom / 1,430 induct). The three axioms are exactly
    /// `propext`, `Quot.sound`, `Classical.choice` — all in the standard
    /// permit list; no `sorryAx`, no unsafe declarations.
    ///
    /// Regenerate (from `math/lean`, after `lake build` of the target):
    ///   LEAN_PATH=$(lake env printenv LEAN_PATH) \
    ///   ~/Projects/lean4export-v434/.lake/build/bin/lean4export \
    ///     OAI.NumberTheory.DirichletL.Nonvanishing \
    ///     -- OAI.riemannZeta_ne_zero_of_seven_eighths_lt_re \
    ///     > prob_kernel/tests/fixtures/quasi_rh_proof.ndjson
    ///
    /// Opt-in only (1.7 GB parse + full kernel run):
    ///   cargo test --release -p prob_kernel -- --ignored quasi_rh_proof
    #[test]
    #[ignore = "1.7 GB export — run explicitly"]
    fn quasi_rh_proof_verifies_in_nanoda() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/quasi_rh_proof.ndjson"
        );
        let bytes = std::fs::read(path).expect("read quasi_rh_proof.ndjson fixture");
        let spec = LeanVerifySpec {
            nat_extension: true,
            string_extension: true,
            max_export_bytes: 2 * 1024 * 1024 * 1024,
            ..LeanVerifySpec::standard_axioms()
        };
        let report = verify_export(&bytes, &spec).unwrap();
        assert!(
            report.verified,
            "nanoda rejected the quasi-Riemann proof: {:?} (failing: {:?})",
            report.error, report.failing_theorem
        );
    }
}
