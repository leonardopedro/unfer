#!/usr/bin/env python3
"""Check that the phi4 docs' stated test counts match the actual `#[test]` counts.

The replay instructions name counts ("19 tests", "`14 passed`") next to commands
whose meaning is exactly that number.  A count that drifts is a silent lie: the
command still succeeds, but a reader cannot tell whether the documented suite
actually ran.  This gate recomputes the counts from the test sources and requires
every documented claim to agree.

Counted, not inferred:
  * `nested_fock_algebra/src/phi4_momentum.rs`  — the source of every test the
    `nested_fock_algebra phi4_momentum` filter runs (the unit-test module is the
    only place they are defined; the crate's other targets report 0 for it).
  * `fock_sirk/tests/phi4_momentum_sirk.rs`     — the P12 suite binary.

Whitespace in the docs is normalised before matching, so a rewrapped paragraph
does not fail the gate.  A claim that disappears entirely is a failure too: the
gate would otherwise silently stop covering a statement it was written for.

Usage: scripts/check-phi4-doc-counts.py [--docs-root DIR]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = next(
    (pathlib.Path(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--docs-root=")),
    ROOT / "docs",
)

SOURCES = {
    "nested": ROOT / "nested_fock_algebra/src/phi4_momentum.rs",
    "sirk": ROOT / "fock_sirk/tests/phi4_momentum_sirk.rs",
}

# (document, regex over whitespace-normalised text, which source count it must equal)
CLAIMS = [
    (
        "VERIFY_PHI4_MOMENTUM.md",
        r"cargo test -p nested_fock_algebra phi4_momentum # (\d+) tests",
        "nested",
    ),
    (
        "VERIFY_PHI4_MOMENTUM.md",
        r"cargo test -p fock_sirk --test phi4_momentum_sirk # (\d+) tests",
        "sirk",
    ),
    (
        "VERIFY_PHI4_MOMENTUM.md",
        r"cargo test -p fock_sirk --release --test phi4_momentum_sirk # (\d+) tests",
        "sirk",
    ),
    ("VERIFY_PHI4_MOMENTUM.md", r"the suite is (\d+) tests", "sirk"),
    ("VERIFY_PHI4_MOMENTUM.md", r"phi4_momentum` is `(\d+) passed`", "nested"),
    ("VERIFY_PHI4_MOMENTUM.md", r"nested_fock_algebra` `(\d+) passed`", "nested"),
    ("VERIFY_PHI4_MOMENTUM.md", r"phi4_momentum_sirk` binary `(\d+) tests`", "sirk"),
    ("PHI4_NUMERICAL_PLAN.md", r"The (\d+)-test integration suite", "sirk"),
    ("VERIFY_PHI4_MOMENTUM.md", r"frozen comparisons, (\d+) unit tests", "nested"),
]

TEST_ATTR = re.compile(r"^\s*#\[test\]\s*$", re.M)


def count_tests(path):
    try:
        text = path.read_text()
    except FileNotFoundError:
        sys.exit(f"phi4-doc-counts: missing test source {path}")
    return len(TEST_ATTR.findall(text))


def main():
    actual = {name: count_tests(path) for name, path in SOURCES.items()}
    failures = []
    checked = 0
    texts = {}

    for doc_name, pattern, which in CLAIMS:
        if doc_name not in texts:
            text = (DOCS / doc_name).read_text()
            texts[doc_name] = re.sub(r"\s+", " ", text)
        matches = re.findall(pattern, texts[doc_name])
        checked += 1
        if not matches:
            failures.append(
                f"{doc_name}: claim {pattern!r} not found "
                "(update scripts/check-phi4-doc-counts.py if the wording changed)"
            )
            continue
        wrong = sorted({m for m in matches if int(m) != actual[which]})
        if wrong:
            failures.append(
                f"{doc_name}: {pattern!r} says {', '.join(wrong)} but "
                f"{SOURCES[which].relative_to(ROOT)} defines {actual[which]}"
            )

    if failures:
        print("FAIL phi4-doc-counts:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(
        "ok phi4-doc-counts: nested_fock_algebra "
        f"{actual['nested']} and fock_sirk {actual['sirk']} tests, "
        f"and all {checked} documented claims agree"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
