//! Re-check a written DIMACS + LRAT pair, reading nothing else.
//!
//! ```sh
//! cargo run -p prob_kernel --example lrat_check -- <cnf> <lrat>
//! ```
//!
//! This is the independent-consumer half of UL4b: it takes the two files the
//! build left on disk (no goal, no plan, no certificate struct) and exits
//! non-zero unless the RUP derivation reaches the empty clause. CI runs it over
//! `gated_emission`'s artifacts, and over a tampered copy that must fail.

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(cnf), Some(lrat)) = (args.next(), args.next()) else {
        eprintln!("usage: lrat_check <cnf> <lrat>");
        std::process::exit(2);
    };
    let (dimacs, proof) = match (
        std::fs::read_to_string(&cnf),
        std::fs::read_to_string(&lrat),
    ) {
        (Ok(dimacs), Ok(proof)) => (dimacs, proof),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("reading the certificate failed: {e}");
            std::process::exit(2);
        }
    };
    match prob_kernel::lrat::verify_text(&dimacs, &proof) {
        Ok(checked) => {
            println!(
                "verified: empty clause {} after {} clauses and {} additions",
                checked.empty_clause_id, checked.clauses, checked.additions
            );
        }
        Err(e) => {
            eprintln!("refused: {e}");
            std::process::exit(1);
        }
    }
}
