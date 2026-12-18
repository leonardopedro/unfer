use crate::deltanet;
use crate::deltanet::unf_hash_string;
use crate::l1::{self, TriggerTable};
use crate::lexicon::Lexicon;
use std::process;

pub mod formalize;

fn compile_or_die(tree: &crate::ccg::DerivationTree, lexicon: &Lexicon) -> crate::core_ir::CoreIR {
    match crate::core_ir::compile_to_core_ir(tree, lexicon) {
        Ok(ir) => ir,
        Err(msg) => {
            eprintln!("Compile error: {}", msg);
            process::exit(1);
        }
    }
}

fn compile_to_reduced_net(ir: &crate::core_ir::CoreIR) -> deltanet::Net {
    let mut net = match deltanet::compile_to_net(ir) {
        Ok(net) => net,
        Err(msg) => {
            eprintln!("Compile error: {}", msg);
            process::exit(1);
        }
    };
    deltanet::reduce(&mut net).unwrap_or_else(|msg| {
        eprintln!("Reduction error: {}", msg);
        process::exit(1);
    });
    net
}

fn readback_or_die(net: &deltanet::Net) -> String {
    match deltanet::readback(net) {
        Ok(result) => result,
        Err(msg) => {
            eprintln!("Readback error: {}", msg);
            process::exit(1);
        }
    }
}

pub fn run_cli(args: Vec<String>) {
    if args.len() < 2 {
        eprintln!("Usage: logos <subcommand> [args]");
        eprintln!(
            "Subcommands: parse, run, verify, hash, l1, unf, iso, iso-ocaml, iso-rust, rust-cps, extract-word, formalize, mm0"
        );
        process::exit(1);
    }

    match args[1].as_str() {
        "parse" => cmd_parse(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "hash" => cmd_hash(&args[2..]),
        "l1" => cmd_l1(&args[2..]),
        "unf" => cmd_unf(&args[2..]),
        "iso" => cmd_iso(&args[2..]),
        "iso-ocaml" => cmd_iso_ocaml(&args[2..]),
        "iso-rust" => cmd_iso_rust(&args[2..]),
        "rust-cps" => cmd_rust_cps(&args[2..]),
        "extract-word" => cmd_extract_word(&args[2..]),
        "formalize" => process::exit(formalize::run(&args[2..])),
        "mm0" => process::exit(crate::mm0::run(&args[2..])),
        _ => {
            eprintln!("Unknown subcommand: {}", args[1]);
            eprintln!(
                "Subcommands: parse, run, verify, hash, l1, unf, iso, iso-ocaml, iso-rust, rust-cps, extract-word, formalize, mm0"
            );
            process::exit(1);
        }
    }
}

fn cmd_parse(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: logos parse <sentence>");
        process::exit(1);
    }
    let sentence = args.join(" ");
    let tokens: Vec<String> = sentence.split_whitespace().map(String::from).collect();

    let lex_path = find_lexicon();
    let lexicon = Lexicon::load(&lex_path).expect("failed to load lexicon");

    let trees = crate::ccg::parse_sentence(&tokens, &lexicon);
    if trees.is_empty() {
        eprintln!("No parse found for: {}", sentence);
        process::exit(1);
    }

    println!("Found {} parse(s):", trees.len());
    for (i, tree) in trees.iter().enumerate() {
        println!("  Parse {}: {}", i + 1, tree_to_string(tree));
        match crate::core_ir::compile_to_core_ir(tree, &lexicon) {
            Ok(ir) => println!("    Core IR: {}", ir),
            Err(msg) => {
                eprintln!("    Compile error: {}", msg);
                process::exit(1);
            }
        }
    }
}

fn cmd_run(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: logos run <sentence>");
        process::exit(1);
    }
    let sentence = args.join(" ");
    let tokens: Vec<String> = sentence.split_whitespace().map(String::from).collect();

    let lex_path = find_lexicon();
    let lexicon = Lexicon::load(&lex_path).expect("failed to load lexicon");

    let trees = crate::ccg::parse_sentence(&tokens, &lexicon);
    if trees.is_empty() {
        eprintln!("No parse found for: {}", sentence);
        process::exit(1);
    }

    let tree = &trees[0];
    let ir = compile_or_die(tree, &lexicon);
    let result = readback_or_die(&compile_to_reduced_net(&ir));
    println!("{}", result);
}

fn cmd_verify(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: logos verify <sentence> <expected>");
        process::exit(1);
    }
    let sentence = args[0].clone();
    let expected = args[1].clone();
    let tokens: Vec<String> = sentence.split_whitespace().map(String::from).collect();

    let lex_path = find_lexicon();
    let lexicon = Lexicon::load(&lex_path).expect("failed to load lexicon");

    let trees = crate::ccg::parse_sentence(&tokens, &lexicon);
    if trees.is_empty() {
        eprintln!("FAIL: No parse found");
        process::exit(1);
    }

    let tree = &trees[0];
    let ir = compile_or_die(tree, &lexicon);
    let net = compile_to_reduced_net(&ir);
    let result = readback_or_die(&net);

    if result == expected {
        println!("PASS: {} → {}", sentence, result);
    } else {
        eprintln!("FAIL: expected '{}', got '{}'", expected, result);
        process::exit(1);
    }
}

fn cmd_hash(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: logos hash <sentence>");
        process::exit(1);
    }
    let sentence = args.join(" ");
    let tokens: Vec<String> = sentence.split_whitespace().map(String::from).collect();

    let lex_path = find_lexicon();
    let lexicon = Lexicon::load(&lex_path).expect("failed to load lexicon");

    let trees = crate::ccg::parse_sentence(&tokens, &lexicon);
    if trees.is_empty() {
        eprintln!("No parse found for: {}", sentence);
        process::exit(1);
    }

    let tree = &trees[0];
    let ir = compile_or_die(tree, &lexicon);
    let net = compile_to_reduced_net(&ir);
    let hash = unf_hash_string(&net).unwrap_or_else(|msg| {
        eprintln!("Hash error: {}", msg);
        process::exit(1);
    });
    println!("{}", hash);
}

fn cmd_l1(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: logos l1 <sentence>");
        process::exit(1);
    }
    let sentence = args.join(" ");
    let tokens: Vec<String> = sentence.split_whitespace().map(String::from).collect();

    let lex_path = find_lexicon();
    let lexicon = Lexicon::load(&lex_path).expect("failed to load lexicon");

    let trees = crate::ccg::parse_sentence(&tokens, &lexicon);
    if trees.is_empty() {
        eprintln!("No parse found for: {}", sentence);
        process::exit(1);
    }

    let tree = &trees[0];
    let triggers = TriggerTable::new();
    let worlds = l1::split_l1(tree, &triggers);

    println!("{} worlds:", worlds.len());
    for (prob, world_tree) in &worlds {
        let ir = compile_or_die(world_tree, &lexicon);
        let net = compile_to_reduced_net(&ir);
        let result = readback_or_die(&net);
        let hash = unf_hash_string(&net).unwrap_or_else(|msg| {
            eprintln!("Hash error: {}", msg);
            process::exit(1);
        });
        println!("  p={:.4} result={} hash={}", prob, result, hash);
    }
}

/// `logos unf <sentence> [--json]` — one CNL sentence to its unique normal form.
///
/// This is the kernel surface the Austral VM plugin calls
/// (`australVM/lib/formalize_plugin.ml`, P5 of the rewrite plan): the
/// `uk_logos_compile` protocol op is one call into the kernel process, which is
/// not reachable from an OCaml compiler plugin, so the same operation is exposed
/// as a subprocess whose stdout is a `LogosReport`-shaped object.
///
/// It prints `prob_kernel::logos::logos_compile`'s four fields — `result`,
/// `unf_hash`, `verified`, `sentence` — and exits non-zero on any failure, so a
/// caller can distinguish "did not reduce" from "ran and disagreed" without
/// parsing prose.
/// The body of [`cmd_unf`], without the `process::exit`.
///
/// Returns the line to print and the exit code. Split out because every other
/// subcommand here exits on failure, and this one is the surface an external
/// plugin parses — so its output and its exit codes are a contract, and a
/// contract should be testable without a subprocess.
fn unf_report(
    sentence: &str,
    lexicon: &Lexicon,
    json: bool,
) -> Result<(String, i32), (String, i32)> {
    match crate::formalize::formalizer::verify_cnl(sentence, lexicon) {
        Ok(r) => {
            let line = if json {
                // `LogosReport`'s shape, so a caller can parse this with the same
                // schema the kernel protocol op uses.
                let report = serde_json::json!({
                    "result": r.readback,
                    "unf_hash": r.unf_hash,
                    "verified": r.verified,
                    "sentence": r.cnl,
                });
                serde_json::to_string(&report).expect("a report of four strings serializes")
            } else {
                // Tab-separated rather than space-separated: `result` contains
                // spaces (`Love(john, mary)`), so a caller splitting on
                // whitespace would get the wrong fields.
                format!("{}\t{}\t{}", r.readback, r.unf_hash, r.verified)
            };
            // Compiled but not *uniquely* reduced: still a success as a
            // compilation, so code 2 rather than 1. The Austral plugin
            // distinguishes them — a 1 is "the kernel rejected this", a 2 is "the
            // kernel accepted it but cannot vouch for its identity".
            //
            // `--json` does not buy a pass here. The documented contract, three
            // lines up, is that this "exits non-zero on any failure, so a caller
            // can distinguish 'did not reduce' from 'ran and disagreed'"; folding `json` in
            // made code 2 unreachable for exactly the callers who asked for
            // machine-readable output and are best placed to act on it.
            Ok((line, if r.verified { 0 } else { 2 }))
        }
        Err(e) => Err((format!("error: {e}"), 1)),
    }
}

fn cmd_unf(args: &[String]) {
    let mut json = false;
    let mut lexicon_path: Option<std::path::PathBuf> = None;
    let mut words: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--lexicon" => {
                i += 1;
                match args.get(i) {
                    Some(p) => lexicon_path = Some(std::path::PathBuf::from(p)),
                    None => {
                        eprintln!("error: --lexicon needs a value");
                        process::exit(1);
                    }
                }
            }
            "-h" | "--help" => {
                println!("Usage: logos unf <sentence> [--json] [--lexicon <tsv>]");
                return;
            }
            other => words.push(other.to_string()),
        }
        i += 1;
    }

    if words.is_empty() {
        eprintln!("Usage: logos unf <sentence> [--json] [--lexicon <tsv>]");
        process::exit(1);
    }
    let sentence = words.join(" ");

    // The embedded lexicon by default, so this works from any directory — the
    // plugin runs with whatever CWD the compiler has. `find_lexicon`'s
    // CWD-relative search would only find it inside an unfer checkout.
    let lex_path = lexicon_path.unwrap_or_else(|| {
        let p = std::path::PathBuf::from("corpus/lexicon.tsv");
        if p.exists() {
            p
        } else {
            std::path::PathBuf::new()
        }
    });
    let lexicon = if lex_path.as_os_str().is_empty() {
        crate::formalize::formalizer::base_lexicon()
    } else {
        match Lexicon::load(&lex_path) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("error: {}: {e}", lex_path.display());
                process::exit(1);
            }
        }
    };

    match unf_report(&sentence, &lexicon, json) {
        Ok((line, 0)) => println!("{line}"),
        Ok((line, code)) => {
            println!("{line}");
            process::exit(code);
        }
        Err((msg, code)) => {
            eprintln!("{msg}");
            process::exit(code);
        }
    }
}

fn find_lexicon() -> std::path::PathBuf {
    let candidates = [
        "corpus/lexicon.tsv",
        "../corpus/lexicon.tsv",
        "../../corpus/lexicon.tsv",
    ];
    for c in &candidates {
        let p = std::path::Path::new(c);
        if p.exists() {
            return p.to_path_buf();
        }
    }
    eprintln!("Error: lexicon.tsv not found");
    process::exit(1);
}

/// `logos iso <source-a> <source-b> [--json]` — the conversion check.
///
/// The two sources (any shape `logos unf`'s kernel ingestion accepts:
/// expression, statement list, function, module body) are each lowered,
/// reduced to their unique normal form, and compared. Equivalent sources
/// additionally yield the **isomorphism witness** — the node permutation π
/// between the two reduced nets — which is the conversion certificate the
/// lean4mm0 plan (`australVM/docs/lean4mm0.md`) packages into proof traces.
///
/// Exit-code contract, mirroring [`unf_report`]: 0 = equivalent (with a
/// witness), 2 = both compiled but are *not* equivalent, 1 = a source failed
/// to compile/translate. Callers can therefore distinguish "not equal" from
/// "did not run" without parsing prose.
fn iso_report(src_a: &str, src_b: &str, json: bool) -> Result<(String, i32), (String, i32)> {
    let fail = |e: String| (format!("error: {e}"), 1);
    let crate::translate::SourceComparison {
        a: ta,
        b: tb,
        witness,
    } = crate::translate::compare_austral_sources(src_a, src_b).map_err(fail)?;

    let equivalent = witness.is_some();
    let pairs: Vec<(u32, u32)> = witness
        .map(|w| w.pairs)
        .unwrap_or_default()
        .into_iter()
        .collect();
    let line = if json {
        let report = serde_json::json!({
            "equivalent": equivalent,
            "unf_hash_a": ta.unf_hash,
            "unf_hash_b": tb.unf_hash,
            "sym_expr_a": ta.sym_expr.to_prefix_string(),
            "sym_expr_b": tb.sym_expr.to_prefix_string(),
            // null (not []) when not equivalent: an absent certificate is a
            // different statement than an empty one.
            "witness": if equivalent {
                serde_json::Value::from(
                    pairs
                        .iter()
                        .map(|(a, b)| serde_json::json!([a, b]))
                        .collect::<Vec<_>>(),
                )
            } else {
                serde_json::Value::Null
            },
        });
        serde_json::to_string(&report).expect("a report of strings and pairs serializes")
    } else {
        // Tab-separated, like `unf_report`'s plain line; the witness is
        // comma-separated `g1>g2` node-id pairs, or `-` when absent.
        let w = if equivalent {
            let s = pairs
                .iter()
                .map(|(a, b)| format!("{a}>{b}"))
                .collect::<Vec<_>>()
                .join(",");
            if s.is_empty() { "-".to_string() } else { s }
        } else {
            "-".to_string()
        };
        format!("{}\t{}\t{}\t{}", equivalent, ta.unf_hash, tb.unf_hash, w)
    };
    Ok((line, if equivalent { 0 } else { 2 }))
}

fn cmd_extract_word(args: &[String]) {
    let (source, interface) = match args {
        [source] => (source, false),
        [flag, source] if flag == "--interface" => (source, true),
        _ => {
            eprintln!("Usage: logos extract-word [--interface] <Austral source>");
            process::exit(1);
        }
    };
    match crate::austral_codegen::extract_word(source) {
        Ok((aui, aum)) => print!("{}", if interface { aui } else { aum }),
        Err(reason) => {
            eprintln!("word extraction failed: {reason}");
            process::exit(1);
        }
    }
}

/// `logos iso-ocaml <a.ml> <b.aum> [--entry f] [--json]` — the UL7b bridge's
/// comparison of a `why3 extract` OCaml module against an AustralVM module.
///
/// Exit codes follow the `dnx-verify` convention the plan's translation
/// workflow quotes, not `iso`'s: 0 = equivalent (with a witness), 1 = both
/// compiled but **different**, 2 = could not compare (a source outside the
/// `OCaml-DN` fragment, or ports that do not match). A mutated literal
/// therefore reports 1, which is what N13.4 requires, and a construct the
/// front end refuses reports 2 rather than being approximated.
fn iso_ocaml_report(
    ml: &str,
    austral: &str,
    entry: Option<&str>,
    json: bool,
) -> Result<(String, i32), (String, i32)> {
    let fail = |e: String| (format!("error: {e}"), 2);
    let comparison = crate::translate::compare_ocaml_austral(ml, austral, entry).map_err(fail)?;
    let equivalent = comparison.witness.is_some();
    let pairs: Vec<(u32, u32)> = comparison
        .witness
        .as_ref()
        .map(|w| w.pairs.clone())
        .unwrap_or_default();
    let line = if json {
        let report = serde_json::json!({
            "equivalent": equivalent,
            "verified": comparison.verified(),
            "ports": comparison.ports,
            "unf_hash_ml": comparison.ml.unf_hash,
            "unf_hash_austral": comparison.austral.unf_hash,
            "sym_expr_ml": comparison.ml.sym_expr.to_prefix_string(),
            "sym_expr_austral": comparison.austral.sym_expr.to_prefix_string(),
            // Definitions of the module that are outside the fragment and are
            // therefore *not* part of the subject. A call to one is refused by
            // name, so these are unreachable from the entry by construction;
            // they are listed rather than dropped.
            "not_lowered": comparison
                .skipped
                .iter()
                .map(|skip| {
                    serde_json::json!({
                        "name": skip.name,
                        "reason": skip.reason,
                    })
                })
                .collect::<Vec<_>>(),
            // null (not []) when not equivalent: an absent certificate is a
            // different statement than an empty one.
            "witness": if equivalent {
                serde_json::Value::from(
                    pairs
                        .iter()
                        .map(|(a, b)| serde_json::json!([a, b]))
                        .collect::<Vec<_>>(),
                )
            } else {
                serde_json::Value::Null
            },
        });
        serde_json::to_string(&report).expect("a report of strings and pairs serializes")
    } else {
        let witness = if equivalent {
            pairs
                .iter()
                .map(|(a, b)| format!("{a}>{b}"))
                .collect::<Vec<_>>()
                .join(",")
        } else {
            "-".to_string()
        };
        let not_lowered = comparison
            .skipped
            .iter()
            .map(|skip| {
                format!(
                    "{} ({})",
                    skip.name.as_deref().unwrap_or("<unnamed>"),
                    skip.reason
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            equivalent,
            comparison.verified(),
            comparison.ports.join(","),
            comparison.ml.unf_hash,
            comparison.austral.unf_hash,
            if witness.is_empty() { "-" } else { &witness },
            if not_lowered.is_empty() {
                "-".to_string()
            } else {
                not_lowered
            },
        )
    };
    Ok((line, if equivalent { 0 } else { 1 }))
}

/// The manifest form: `pairs.json` lists `{name, ocaml, austral, entry?,
/// expect?}` and every path is relative to the manifest. `expect` is
/// `"equivalent"` by default, or `"different"` for the declared-mismatch
/// control. Exit: 0 all expectations met, 2 a pair could not be compared,
/// 1 an expectation was violated (which is how a 1-literal mutation or a
/// swapped-argument pair reports).
fn iso_ocaml_manifest(path: &str, json: bool) -> Result<(String, i32), (String, i32)> {
    let fail = |e: String| (format!("error: {e}"), 2);
    let text = std::fs::read_to_string(path)
        .map_err(|e| fail(format!("cannot read manifest `{path}`: {e}")))?;
    let manifest: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| fail(format!("manifest `{path}` is not JSON: {e}")))?;
    let base = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| ".".as_ref());
    let pairs = manifest
        .get("pairs")
        .and_then(|p| p.as_array())
        .ok_or_else(|| fail("manifest has no `pairs` array".to_string()))?;
    let mut rows = Vec::new();
    let mut text_rows: Vec<(String, String, String, bool)> = Vec::new();
    let (mut equivalent, mut different, mut errors, mut violated) =
        (0usize, 0usize, 0usize, 0usize);
    for pair in pairs {
        let name = pair
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("<unnamed>")
            .to_string();
        let expect = pair
            .get("expect")
            .and_then(|v| v.as_str())
            .unwrap_or("equivalent")
            .to_string();
        let entry = pair.get("entry").and_then(|v| v.as_str());
        let read = |key: &str| -> Result<String, String> {
            let rel = pair
                .get(key)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("pair `{name}` has no `{key}`"))?;
            let full = base.join(rel);
            std::fs::read_to_string(&full)
                .map_err(|e| format!("pair `{name}`: cannot read `{}`: {e}", full.display()))
        };
        let outcome = read("ocaml").and_then(|ml| {
            read("austral").and_then(|au| {
                crate::translate::compare_ocaml_austral(&ml, &au, entry)
                    .map_err(|e| format!("pair `{name}`: {e}"))
            })
        });
        let (verdict, verified, ok) = match outcome {
            Ok(c) => {
                let equal = c.witness.is_some();
                if equal {
                    equivalent += 1;
                } else {
                    different += 1;
                }
                let wanted = expect != "different";
                let ok = equal == wanted;
                if !ok {
                    violated += 1;
                }
                (
                    if equal { "equivalent" } else { "different" },
                    c.verified(),
                    ok,
                )
            }
            Err(e) => {
                errors += 1;
                text_rows.push((name.clone(), "error".into(), expect.clone(), false));
                rows.push(serde_json::json!({
                    "name": name,
                    "verdict": "error",
                    "expect": expect,
                    "ok": false,
                    "detail": e,
                }));
                continue;
            }
        };
        text_rows.push((name.clone(), verdict.to_string(), expect.clone(), ok));
        rows.push(serde_json::json!({
            "name": name,
            "verdict": verdict,
            "expect": expect,
            "ok": ok,
            "verified": verified,
        }));
    }
    let met = errors == 0 && violated == 0;
    let line = if json {
        serde_json::to_string(&serde_json::json!({
            "equivalent": equivalent,
            "different": different,
            "errors": errors,
            "expectations_met": met,
            "pairs": rows,
        }))
        .expect("a report of counts and rows serializes")
    } else {
        let mut line = format!(
            "{} pair(s): {equivalent} equivalent, {different} different, {errors} error(s); \
             expectations {}",
            pairs.len(),
            if met { "met" } else { "NOT met" }
        );
        for (name, verdict, expect, ok) in &text_rows {
            line.push_str(&format!(
                "\n{name}\t{verdict}\t{expect}\t{}",
                if *ok { "ok" } else { "FAIL" }
            ));
        }
        line
    };
    Ok((
        line,
        if errors > 0 {
            2
        } else if violated > 0 {
            1
        } else {
            0
        },
    ))
}

fn cmd_iso_ocaml(args: &[String]) {
    let mut json = false;
    let mut manifest: Option<String> = None;
    let mut entry: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        match a.as_str() {
            "--json" => json = true,
            "--manifest" => {
                manifest = Some(iter.next().cloned().unwrap_or_else(|| usage_iso_ocaml()));
            }
            "--entry" => {
                entry = Some(iter.next().cloned().unwrap_or_else(|| usage_iso_ocaml()));
            }
            "-h" | "--help" => usage_iso_ocaml(),
            other => positional.push(other.to_string()),
        }
    }
    let outcome = match &manifest {
        Some(path) => {
            if !positional.is_empty() || entry.is_some() {
                eprintln!("--manifest takes no sources and no --entry");
                process::exit(2);
            }
            iso_ocaml_manifest(path, json)
        }
        None => {
            if positional.len() != 2 {
                usage_iso_ocaml()
            }
            match (
                std::fs::read_to_string(&positional[0]),
                std::fs::read_to_string(&positional[1]),
            ) {
                (Ok(ml), Ok(au)) => iso_ocaml_report(&ml, &au, entry.as_deref(), json),
                (Err(e), _) | (_, Err(e)) => Err((format!("error: {e}"), 2)),
            }
        }
    };
    match outcome {
        Ok((line, 0)) => println!("{line}"),
        Ok((line, code)) => {
            println!("{line}");
            process::exit(code);
        }
        Err((msg, code)) => {
            eprintln!("{msg}");
            process::exit(code);
        }
    }
}

fn usage_iso_ocaml() -> ! {
    eprintln!(
        "Usage: logos iso-ocaml <a.ml> <b.aum> [--entry NAME] [--json]\n\
         \x20      logos iso-ocaml --manifest pairs.json [--json]"
    );
    process::exit(2);
}

/// The Rust side of the translation bridge (`rust_front`, M2's fragment): two
/// files — a Rust function and an Austral module or function — lowered by
/// their own front ends and compared by UNF hash plus the checked witness.
/// Exit 0 equivalent, 1 different, 2 the sources could not be compared.
fn cmd_iso_rust(args: &[String]) {
    let mut json = false;
    let mut entry: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        match a.as_str() {
            "--json" => json = true,
            "--entry" => {
                entry = Some(iter.next().cloned().unwrap_or_else(|| usage_iso_rust()));
            }
            "-h" | "--help" => usage_iso_rust(),
            other => positional.push(other.to_string()),
        }
    }
    if positional.len() != 2 {
        usage_iso_rust();
    }
    let outcome = match (
        std::fs::read_to_string(&positional[0]),
        std::fs::read_to_string(&positional[1]),
    ) {
        (Ok(rust), Ok(au)) => iso_rust_report(&rust, &au, entry.as_deref(), json),
        (Err(e), _) | (_, Err(e)) => Err((format!("error: {e}"), 2)),
    };
    match outcome {
        Ok((line, 0)) => println!("{line}"),
        Ok((line, code)) => {
            println!("{line}");
            process::exit(code);
        }
        Err((msg, code)) => {
            eprintln!("{msg}");
            process::exit(code);
        }
    }
}

fn usage_iso_rust() -> ! {
    eprintln!("Usage: logos iso-rust <a.rs> <b.aum> [--entry NAME] [--json]");
    process::exit(2);
}

fn iso_rust_report(
    rust: &str,
    austral: &str,
    entry: Option<&str>,
    json: bool,
) -> Result<(String, i32), (String, i32)> {
    let fail = |e: String| (format!("error: {e}"), 2);
    let comparison = crate::translate::compare_rust_austral(rust, austral, entry).map_err(fail)?;
    let equivalent = comparison.witness.is_some();
    let pairs: Vec<(u32, u32)> = comparison
        .witness
        .as_ref()
        .map(|w| w.pairs.clone())
        .unwrap_or_default();
    let witness = if equivalent {
        pairs
            .iter()
            .map(|(a, b)| format!("{a}>{b}"))
            .collect::<Vec<_>>()
            .join(",")
    } else {
        "-".to_string()
    };
    let line = if json {
        let report = serde_json::json!({
            "function": comparison.function,
            "equivalent": equivalent,
            "verified": comparison.verified(),
            "unf_hash_rust": comparison.rust.unf_hash,
            "unf_hash_austral": comparison.austral.unf_hash,
            "sym_expr_rust": comparison.rust.sym_expr.to_prefix_string(),
            "sym_expr_austral": comparison.austral.sym_expr.to_prefix_string(),
            "witness": if equivalent {
                serde_json::Value::from(
                    pairs
                        .iter()
                        .map(|(a, b)| serde_json::json!([a, b]))
                        .collect::<Vec<_>>()
                )
            } else {
                serde_json::Value::Null
            },
        });
        serde_json::to_string(&report).expect("a report of strings and pairs serializes")
    } else {
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            comparison.function,
            equivalent,
            comparison.verified(),
            comparison.rust.unf_hash,
            comparison.austral.unf_hash,
            witness,
            comparison.rust.sym_expr.to_prefix_string(),
            comparison.austral.sym_expr.to_prefix_string(),
        )
    };
    Ok((line, if equivalent { 0 } else { 1 }))
}

fn cmd_rust_cps(args: &[String]) {
    let mut entry: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        match a.as_str() {
            "--entry" => {
                entry = Some(iter.next().cloned().unwrap_or_else(|| usage_rust_cps()));
            }
            "-h" | "--help" => usage_rust_cps(),
            other => positional.push(other.to_string()),
        }
    }
    if positional.len() != 1 {
        usage_rust_cps();
    }
    let src = match std::fs::read_to_string(&positional[0]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    match crate::rust_front::lower_rust_cps_body(&src) {
        Ok((name, body)) => {
            if let Some(want) = entry.as_deref()
                && want != name
            {
                eprintln!("error: the Rust source defines `{name}`, not `{want}`");
                process::exit(2);
            }
            println!("{body}");
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    }
}

fn usage_rust_cps() -> ! {
    eprintln!("Usage: logos rust-cps <file.rs> [--entry NAME]");
    process::exit(2);
}

fn cmd_iso(args: &[String]) {
    let mut json = false;
    let mut positional: Vec<String> = Vec::new();
    for a in args {
        match a.as_str() {
            "--json" => json = true,
            "-h" | "--help" => {
                println!("Usage: logos iso <source-a> <source-b> [--json]");
                return;
            }
            other => positional.push(other.to_string()),
        }
    }
    if positional.len() != 2 {
        eprintln!("Usage: logos iso <source-a> <source-b> [--json]");
        process::exit(1);
    }

    match iso_report(&positional[0], &positional[1], json) {
        Ok((line, 0)) => println!("{line}"),
        Ok((line, code)) => {
            println!("{line}");
            process::exit(code);
        }
        Err((msg, code)) => {
            eprintln!("{msg}");
            process::exit(code);
        }
    }
}

#[cfg(test)]
mod iso_tests {
    use super::iso_report;

    /// The plain line is tab-separated and the exit code is 0 for equivalent
    /// sources — a contract, like `unf_report`'s.
    #[test]
    fn application_witness_preserves_the_callee_and_its_arguments() {
        for (lhs, rhs, code) in [
            ("f(x)", "g(x)", 2),
            ("f(g(x))", "f(h(x))", 2),
            ("f(2 + 3)", "f(5)", 0),
        ] {
            assert_eq!(iso_report(lhs, rhs, true).unwrap().1, code, "{lhs} / {rhs}");
        }
    }

    #[test]
    fn declaration_witness_preserves_positional_arguments_and_signature() {
        let f = "function f(x: Int64, y: Int64): Int64 is return (x - y); end;";
        let renamed = "function g(a: Int64, b: Int64): Int64 is return (a - b); end;";
        let swapped = "function g(y: Int64, x: Int64): Int64 is return (x - y); end;";
        assert_eq!(iso_report(f, renamed, true).unwrap().1, 0);
        assert_eq!(iso_report(f, swapped, true).unwrap().1, 2);
        let id = "function id(x: Int64): Int64 is return x; end;";
        assert!(iso_report(id, &id.replace("Int64", "Bool"), true).is_err());
        assert!(iso_report(id, "x", true).is_err());
    }

    #[test]
    fn bounded_right_fold_preserves_operand_order_and_open_seed() {
        let module = |body: &str| {
            format!(
            "module body Probe is function step(h: Int64, a: Int64): Int64 is return (h - a); end;
             function main(s: Int64): Int64 is return {body}; end; end module body."
        )
        };
        let folded = module("fold(step, s, Tag101(10, Tag101(4, Tag100)))");
        let expanded = module("(10 - (4 - s))");
        assert_eq!(iso_report(&folded, &expanded, true).unwrap().1, 0);
        for different in ["((s - 10) - 4)", "(4 - (10 - s))", "(11 - (4 - s))"] {
            assert_eq!(iso_report(&folded, &module(different), true).unwrap().1, 2);
        }
        let reversed_step = folded.replace("(h - a)", "(a - h)");
        assert_eq!(
            iso_report(&reversed_step, &module("((s - 4) - 10)"), true)
                .unwrap()
                .1,
            0
        );
        assert_eq!(
            iso_report("fold(step, 3, Tag100())", "3", true).unwrap().1,
            0
        );
        assert!(iso_report("fold(step, 3, Tag101(1))", "3", true).is_err());
    }

    #[test]
    fn a_module_function_named_fold_shadows_the_intrinsic() {
        let source = "module body Probe is
            function main(): Int64 is return fold(10, 4, 3); end;
            function fold(x: Int64, y: Int64, z: Int64): Int64 is return ((x - y) - z); end;
            end module body.";
        let expected = "function main(): Int64 is return 3; end;";
        assert_eq!(iso_report(source, expected, true).unwrap().1, 0);
    }

    #[test]
    fn non_strict_comparisons_include_equality_and_preserve_order() {
        for (source, result) in [
            ("3 <= 3", "true"),
            ("3 >= 3", "true"),
            ("2 >= 3", "false"),
            ("3 <= 2", "false"),
            ("9007199254740993 <= 9007199254740992", "false"),
            ("1.5 >= 1.5", "true"),
            ("(0.0 / 0.0) <= 1.0", "false"),
        ] {
            assert_eq!(iso_report(source, result, true).unwrap().1, 0, "{source}");
        }
    }

    #[test]
    fn equivalent_sources_yield_zero_and_a_witness() {
        let (line, code) = iso_report("(x + (2 + 3))", "(x + 5)", false).unwrap();
        assert_eq!(code, 0);
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "{line}");
        assert_eq!(fields[0], "true");
        assert_eq!(fields[1], fields[2], "equal normal forms share a digest");
        assert!(
            fields[3].contains('>'),
            "a witness lists g1>g2 pairs: {line}"
        );
    }

    #[test]
    fn equivalent_json_carries_the_witness_pairs() {
        let (line, code) = iso_report("(2 + 3)", "5", true).unwrap();
        assert_eq!(code, 0);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["equivalent"], true);
        let w = v["witness"].as_array().expect("a witness is present");
        assert!(!w.is_empty());
        // The permutation is injective on both sides. It is genuinely
        // non-trivial: "(2 + 3)" reaches its result literal through nodes
        // the literal-only source "5" never allocated, so positions map
        // across different node ids (e.g. [3, 0]).
        let mut from = std::collections::HashSet::new();
        let mut to = std::collections::HashSet::new();
        for pair in w {
            assert_eq!(pair.as_array().unwrap().len(), 2, "{pair}");
            let a = pair[0].as_u64().unwrap();
            let b = pair[1].as_u64().unwrap();
            assert!(from.insert(a), "g1 node {a} paired twice");
            assert!(to.insert(b), "g2 node {b} paired twice");
        }
        assert!(
            w.iter().any(|p| p[0] != p[1]),
            "the witness is a real permutation, not the identity: {line}"
        );
    }

    /// Not equivalent: code 2 (both compiled) and no witness — never a 1,
    /// which would mean a source failed to run.
    #[test]
    fn nonequivalent_sources_yield_two_and_no_witness() {
        let (line, code) = iso_report("(x + 1)", "(x + 2)", false).unwrap();
        assert_eq!(code, 2);
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields[0], "false");
        assert_eq!(fields[3], "-");
        // Different digests, so the disagreement is visible to a caller.
        assert_ne!(fields[1], fields[2]);
    }

    #[test]
    fn nonequivalent_json_has_a_null_witness() {
        let (line, code) = iso_report("(x + 1)", "(1 + x)", true).unwrap();
        assert_eq!(code, 2);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["equivalent"], false);
        assert!(v["witness"].is_null(), "absent ≠ empty: {line}");
    }

    /// A source that will not compile is a 1 with the reason on stderr — the
    /// caller can tell "did not run" from "ran and disagreed".
    #[test]
    fn an_uncompilable_source_is_exit_one() {
        let (msg, code) = iso_report("(x + 1)", "@@@ nonsense @@@", true).unwrap_err();
        assert_eq!(code, 1);
        assert!(msg.starts_with("error:"), "{msg}");
    }
}

#[cfg(test)]
mod iso_ocaml_tests {
    use super::{iso_ocaml_manifest, iso_ocaml_report};

    const ADD_ML: &str = "let add (x: int) (y: int) : int = x + y";
    const ADD_AU: &str = "function add(x: Int64, y: Int64): Int64 is return (x + y); end;";

    #[test]
    fn an_equivalent_pair_is_zero_with_a_witness_and_ports() {
        let (line, code) = iso_ocaml_report(ADD_ML, ADD_AU, None, true).unwrap();
        assert_eq!(code, 0, "{line}");
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["equivalent"], true);
        assert_eq!(v["verified"], true);
        assert_eq!(
            v["ports"],
            serde_json::json!(["p0:Int64", "p1:Int64", "result:Int64"])
        );
        let witness = v["witness"].as_array().expect("a witness is present");
        assert!(!witness.is_empty());
        // The plain line carries the same witness in `g1>g2` form.
        let (plain, code) = iso_ocaml_report(ADD_ML, ADD_AU, None, false).unwrap();
        assert_eq!(code, 0);
        let fields: Vec<&str> = plain.split('\t').collect();
        // equivalent, verified, ports, hash_ml, hash_austral, witness, not_lowered
        assert_eq!(fields.len(), 7, "{plain}");
        assert_eq!(fields[0], "true");
        assert_eq!(fields[1], "true");
        assert_eq!(fields[2], "p0:Int64,p1:Int64,result:Int64");
        assert!(fields[5].contains('>'), "{plain}");
        // Nothing was skipped for a source that is entirely in the fragment.
        assert_eq!(fields[6], "-", "{plain}");
    }

    /// N13.4: a one-literal change must be reported *different* (exit 1), not
    /// as "could not compare" (exit 2).
    #[test]
    fn a_one_literal_mutation_reports_different_with_exit_one() {
        let mutated = ADD_AU.replace("x + y", "x + y + 1");
        let (line, code) = iso_ocaml_report(ADD_ML, &mutated, None, false).unwrap();
        assert_eq!(code, 1, "{line}");
        assert!(line.starts_with("false\t"), "{line}");
    }

    /// N13.4: a call site that swaps two arguments is caught even though the
    /// callee and the parameter names are byte-identical.
    #[test]
    fn a_swapped_argument_call_site_is_caught() {
        let ml = "let h (p0: int) (p1: int) : int = p0 - p1\n\
                  let combine (p0: int) (p1: int) : int = h p0 p1";
        let in_order = "module body Pair is\n\
            function h(p0: Int64, p1: Int64): Int64 is return (p0 - p1); end;\n\
            function combine(p0: Int64, p1: Int64): Int64 is return h(p0, p1); end;\n\
            end module body.";
        let swapped = in_order.replace("h(p0, p1)", "h(p1, p0)");
        assert_eq!(
            iso_ocaml_report(ml, in_order, Some("combine"), false)
                .unwrap()
                .1,
            0
        );
        assert_eq!(
            iso_ocaml_report(ml, &swapped, Some("combine"), false)
                .unwrap()
                .1,
            1
        );
    }

    /// A port-sort disagreement is a type error — exit 2, and never a claim
    /// that the two functions compute different things.
    #[test]
    fn incompatible_ports_could_not_compare() {
        let au = "function add(x: Bool): Bool is return x; end;";
        let (msg, code) = iso_ocaml_report(ADD_ML, au, None, true).unwrap_err();
        assert_eq!(code, 2);
        assert!(msg.contains("incompatible ports"), "{msg}");
    }

    /// A construct outside the fragment is refused by name at exit 2, so a
    /// caller can tell "did not run" from "ran and disagreed".
    #[test]
    fn an_out_of_fragment_source_is_exit_two() {
        for (ml, needle) in [
            ("let f (x: int) : int = match x with _ -> 1", "match"),
            ("let rec f (x: int) : int = f x", "recursion"),
        ] {
            let au = "function f(x: Int64): Int64 is return x; end;";
            let (msg, code) = iso_ocaml_report(ml, au, None, true).unwrap_err();
            assert_eq!(code, 2, "{msg}");
            assert!(msg.contains("ocaml2coreir"), "{msg}");
            assert!(msg.contains(needle), "{msg}");
        }
    }

    #[test]
    fn a_manifest_runs_its_pairs_and_its_declared_mismatch() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/ocaml_iso");
        let (line, code) = iso_ocaml_manifest(&format!("{dir}/pairs.json"), false).unwrap();
        assert_eq!(code, 0, "{line}");
        assert!(
            line.starts_with("24 pair(s): 14 equivalent, 10 different, 0 error(s)"),
            "{line}"
        );
        assert!(
            line.contains("sub-swapped\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("authorize-gate-anchor\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("authorize-gate-verdict\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("authorize-gate-or\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("tag-gate-projection\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("tag-gate-variant\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("npu-dma-ok\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("npu-dma-verdict\tequivalent\tequivalent\tok"),
            "{line}"
        );
        // Both declared mismatches are *differences* (exit 1), not "could not
        // compare": the record field and the literal are load-bearing.
        assert!(
            line.contains("npu-dma-ok-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("npu-dma-verdict-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("crt-rounding-ok\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("crt-verdict\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("crt-rounding-ok-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("crt-verdict-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("tent2m-mehler\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("tent2m-mehler-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("gram-decide\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("gram-decide-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("pcnl-simplex\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("pcnl-pinsker\tequivalent\tequivalent\tok"),
            "{line}"
        );
        assert!(
            line.contains("pcnl-simplex-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        assert!(
            line.contains("pcnl-pinsker-mutant\tdifferent\tdifferent\tok"),
            "{line}"
        );
        let (json, code) = iso_ocaml_manifest(&format!("{dir}/pairs.json"), true).unwrap();
        assert_eq!(code, 0);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["expectations_met"], true);
        assert_eq!(v["pairs"].as_array().unwrap().len(), 24);
    }

    /// The UL7b.4 anchor: the real pinned extraction (`authorize_gate.ml`,
    /// two `let rec` functions over `int list` plus a conditional) against the
    /// AustralVM module that spells the same folds and the same branch. Nothing
    /// in it is now outside the fragment, so `not_lowered` must be empty — and
    /// the branch is compared through the `Ite` agent, not dropped.
    #[test]
    fn the_authorize_gate_anchor_compares_through_the_conditional_agent() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/ocaml_iso");
        let ml = std::fs::read_to_string(format!("{dir}/authorize_gate.ml")).unwrap();
        let au = std::fs::read_to_string(format!("{dir}/AuthorizeGate.aum")).unwrap();
        let (line, code) = iso_ocaml_report(&ml, &au, Some("authorize"), false).unwrap();
        assert_eq!(code, 0, "{line}");
        assert!(line.ends_with("\t-"), "nothing is skipped any more: {line}");
        let (json, _) = iso_ocaml_report(&ml, &au, Some("authorize"), true).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["equivalent"], true, "{json}");
        assert_eq!(v["verified"], true, "{json}");
        assert_eq!(v["not_lowered"], serde_json::json!([]), "{json}");
        assert_eq!(
            v["ports"],
            serde_json::json!(["p0:[Int64]", "p1:[Int64]", "result:Bool"]),
            "{json}"
        );

        // The conditional entry: `if authorize grants required then 0 else 1`,
        // with the folds inlined on both sides.
        let (json, code) = iso_ocaml_report(&ml, &au, Some("gate_verdict"), true).unwrap();
        assert_eq!(code, 0, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["equivalent"], true, "{json}");
        assert_eq!(v["verified"], true, "{json}");
        assert_eq!(
            v["ports"],
            serde_json::json!(["p0:[Int64]", "p1:[Int64]", "result:Int64"]),
            "{json}"
        );

        // The same extraction against an `or` step (a gate that admits a
        // missing grant) is *different*, not "could not compare".
        let wrong = std::fs::read_to_string(format!("{dir}/AuthorizeGateOr.aum")).unwrap();
        let (line, code) = iso_ocaml_report(&ml, &wrong, Some("gate_verdict"), false).unwrap();
        assert_eq!(code, 1, "{line}");
        assert!(line.starts_with("false\t"), "{line}");
        let (line, code) = iso_ocaml_report(&ml, &wrong, Some("authorize"), false).unwrap();
        assert_eq!(code, 1, "{line}");
    }

    /// The `npu_dma_gate` anchor: the second pinned extraction, which reads a
    /// module-level constant and projects the same record field twice. Both
    /// used to be refusals; now the constant is inlined and the repeated read
    /// is the same `Clone` agent the Austral side spells `clone`, so the two
    /// modules reduce to one UNF and the mutants stay *differences*.
    #[test]
    fn the_npu_dma_gate_anchor_compares_through_projection_and_sharing() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/ocaml_iso");
        let ml = std::fs::read_to_string(format!("{dir}/npu_dma_gate.ml")).unwrap();
        let au = std::fs::read_to_string(format!("{dir}/NpuDmaGate.aum")).unwrap();
        for (entry, ports) in [
            (
                "dma_ok",
                serde_json::json!(["p0:npu_buffer", "p1:Int64", "result:Bool"]),
            ),
            (
                "dma_verdict",
                serde_json::json!(["p0:Int64", "p1:Int64", "result:Int64"]),
            ),
        ] {
            let (json, code) = iso_ocaml_report(&ml, &au, Some(entry), true).unwrap();
            assert_eq!(code, 0, "{entry}: {json}");
            let v: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(v["equivalent"], true, "{entry}: {json}");
            assert_eq!(v["verified"], true, "{entry}: {json}");
            assert_eq!(v["not_lowered"], serde_json::json!([]), "{entry}: {json}");
            assert_eq!(v["ports"], ports, "{entry}: {json}");
        }

        // A mutant that swaps the projected field, and one that shifts the
        // constant by one: both differ (exit 1) rather than failing to
        // compare (exit 2).
        let mutant = std::fs::read_to_string(format!("{dir}/NpuDmaGateMutant.aum")).unwrap();
        for entry in ["dma_ok", "dma_verdict"] {
            let (line, code) = iso_ocaml_report(&ml, &mutant, Some(entry), false).unwrap();
            assert_eq!(code, 1, "{entry}: {line}");
            assert!(line.starts_with("false\t"), "{entry}: {line}");
        }
    }

    /// A definition the front end cannot lower is *reported* by name (with the
    /// construct), and naming it as the entry is a refusal with that reason —
    /// never a silently dropped function that a call could then reach.
    #[test]
    fn a_definition_outside_the_fragment_is_reported_not_dropped() {
        let ml = "let ok (x: int) : int = x + 1\n\
                  let uses_exn (x: int) : int = try x with Failure _ -> 0";
        let au = "function ok(x: Int64): Int64 is return (x + 1); end;";
        let (json, code) = iso_ocaml_report(ml, au, Some("ok"), true).unwrap();
        assert_eq!(code, 0, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(v["not_lowered"][0]["reason"].as_str().is_some(), "{json}");
        assert!(
            v["not_lowered"][0]["reason"]
                .as_str()
                .unwrap()
                .contains("`try`"),
            "{json}"
        );
        let (msg, code) = iso_ocaml_report(ml, au, Some("uses_exn"), false).unwrap_err();
        assert_eq!(code, 2, "{msg}");
        assert!(msg.contains("outside the OCaml-DN fragment"), "{msg}");
    }
}

fn tree_to_string(tree: &crate::ccg::DerivationTree) -> String {
    match tree {
        crate::ccg::DerivationTree::Leaf { word, category } => {
            format!("{}:{}", word, category)
        }
        crate::ccg::DerivationTree::Application {
            left,
            right,
            result_category,
            ..
        } => {
            format!(
                "({} {}):{}",
                tree_to_string(left),
                tree_to_string(right),
                result_category
            )
        }
        crate::ccg::DerivationTree::Composition {
            left,
            right,
            result_category,
            ..
        } => {
            format!(
                "({} >B {}):{}",
                tree_to_string(left),
                tree_to_string(right),
                result_category
            )
        }
    }
}

#[cfg(test)]
mod unf_tests {
    use super::unf_report;
    use crate::formalize::formalizer::base_lexicon;

    fn lex() -> crate::lexicon::Lexicon {
        base_lexicon()
    }

    /// The line an external plugin parses, so its shape is a contract.
    #[test]
    fn the_plain_line_is_tab_separated() {
        let (line, code) = unf_report("John loves Mary", &lex(), false).unwrap();
        assert_eq!(code, 0);
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 3, "{line}");
        // `result` contains spaces, which is exactly why the separator is a tab.
        assert_eq!(fields[0], "Love(john, mary)");
        assert_eq!(fields[1].len(), 64, "a hex sha256: {}", fields[1]);
        assert_eq!(fields[2], "true");
    }

    /// `--json` matches the kernel's `LogosReport`, so one parser serves both the
    /// in-process op and this subprocess.
    #[test]
    fn the_json_line_is_a_logos_report() {
        let (line, code) = unf_report("John loves Mary", &lex(), true).unwrap();
        assert_eq!(code, 0);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["result"], "Love(john, mary)");
        assert_eq!(v["verified"], true);
        assert_eq!(v["sentence"], "John loves Mary");
        assert_eq!(v["unf_hash"].as_str().unwrap().len(), 64);
    }

    /// A failed reduction is code 1 with the reason on stderr — never a 0 with an
    /// empty body, which a caller would read as "no result but no problem".
    #[test]
    fn a_failed_reduction_is_exit_one_with_a_reason() {
        let (msg, code) = unf_report("Euler proves congruences", &lex(), true).unwrap_err();
        assert_eq!(code, 1);
        assert!(msg.starts_with("error:"), "{msg}");
        assert!(
            msg.contains("Euler"),
            "the offending words are named: {msg}"
        );
    }

    #[test]
    fn an_empty_sentence_is_rejected() {
        assert!(unf_report("", &lex(), false).is_err());
    }
}
