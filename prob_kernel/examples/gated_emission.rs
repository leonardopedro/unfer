//! UL4b: emit one module through `HardwareBoundsGate` and leave the certificate
//! on disk next to it.
//!
//! ```sh
//! cargo run -p prob_kernel --example gated_emission -- <outdir> [sirk|pcnl|standalone]
//! ```
//!
//! The files are the build artifact: `<module>.<lane>.austral` is the emitted
//! source, `<module>.<lane>.cnf` + `.lrat` are the proof the admission rests on.
//! `lrat_check` re-checks the pair from the files alone, which is what CI does —
//! a certificate that only exists in this process is not an artifact.

use std::path::Path;

use logos::core_ir::{CoreIR, Literal, PrimOp};
use prob_kernel::buildgate::HardwareBoundsGate;
use prob_kernel::hwprofile::{H100_PROFILE_JSON, HOST_PROFILE_JSON};

/// `function step(h: Int64, a: Int64): Int64 is return (h - a); end;
///  fold(step, 0, Tag100)`
fn step_term() -> CoreIR {
    CoreIR::Fold(
        Box::new(CoreIR::Lam(
            "h".into(),
            Box::new(CoreIR::Lam(
                "a".into(),
                Box::new(CoreIR::Prim(
                    PrimOp::Sub64,
                    vec![CoreIR::Var("h".into()), CoreIR::Var("a".into())],
                )),
            )),
        )),
        Box::new(CoreIR::Lit(Literal::Int64(0))),
        Box::new(CoreIR::Con(100, vec![])),
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(outdir) = args.next() else {
        eprintln!("usage: gated_emission <outdir> [sirk|pcnl|standalone]");
        std::process::exit(2);
    };
    let lane = match args.next().as_deref().unwrap_or("sirk") {
        "sirk" => logos::austral_codegen::hardware::Lane::Sirk,
        "pcnl" => logos::austral_codegen::hardware::Lane::Pcnl,
        "standalone" => logos::austral_codegen::hardware::Lane::Standalone,
        other => {
            eprintln!("unknown lane `{other}`: expected sirk, pcnl or standalone");
            std::process::exit(2);
        }
    };

    let gate = match HardwareBoundsGate::from_json(H100_PROFILE_JSON, HOST_PROFILE_JSON) {
        Ok(gate) => gate,
        Err(e) => {
            eprintln!("profile: {e}");
            std::process::exit(1);
        }
    };
    let emitted = match gate.emit_for(&step_term(), lane) {
        Ok(emitted) => emitted,
        Err(verdict) => {
            eprintln!("{}", verdict.summary());
            std::process::exit(1);
        }
    };
    let files = match emitted.write(Path::new(&outdir)) {
        Ok(files) => files,
        Err(e) => {
            eprintln!("writing the artifacts failed: {e}");
            std::process::exit(1);
        }
    };
    println!("source={}", files.source.display());
    match (files.dimacs, files.lrat) {
        (Some(dimacs), Some(lrat)) => {
            println!("dimacs={}", dimacs.display());
            println!("lrat={}", lrat.display());
        }
        _ => println!("dimacs=none"),
    }
    println!("sha256={}", files.sha256.unwrap_or_else(|| "none".into()));
}
