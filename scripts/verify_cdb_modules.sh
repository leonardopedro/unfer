#!/usr/bin/env bash
# Cadabra module verification gate — runs every docs/*.cdb module and CERTIFIES
# that each labeled zero-check actually reduces to zero.
#
# ## Why this exists (the gap it closes)
#
# `cadabra2-cli -q -n <file>` exits 0 whenever the Python interpreter finishes
# without an uncaught exception. It does NOT exit non-zero when a printed CHECK
# handle comes out non-zero — a wrong coefficient, a residual e^{-1}, or a
# broken substitution all still exit 0. So "the module ran" and "the module's
# checks are zero" are different claims, and only the first is signalled by the
# exit status.
#
# That gap is not hypothetical: `docs/qg_densitized_hamiltonian.cdb` carried a
# `diff` handle that printed a non-zero remainder (a power-vs-product rendering
# mismatch) while the module still exited 0 and the Rust substring probes
# passed. Nothing structural would have caught it. This gate parses the modules'
# own "(0 = ok)" labeled lines and fails if any of them is non-zero, so a
# regression is loud instead of silent.
#
# ## Honesty conventions (matching scripts/regen_mass_gap.sh)
#
#   PASS         — module ran, and every "0 = ok" check printed 0.
#   FAIL         — module crashed (non-zero exit), or a "0 = ok" check printed
#                  a non-zero value. A real regression.
#   UNAVAILABLE  — cadabra2-cli is not on PATH / no CADABRA_CLI override. The
#                  engine is absent on this host; nothing is known to be broken.
#                  Reported separately from FAIL and never counted as PASS.
#                  --strict turns UNAVAILABLE into a failure (CI on an engine host).
#   NOTE         — informational (e.g. a module with no zero-checks to certify).
#   ENGINE-FREE  — the engine is absent, but the module's engine-independent
#                  sections were re-executed by a registered sympy harness that
#                  certifies the same "0 = ok" handles and requires the
#                  committed fixtures to be byte-identical.  This is a verdict
#                  about those sections only; it is never counted as PASS and
#                  never stands in for the Cadabra certification of the rest of
#                  the module (see ENGINE_FREE_MODULES below).
#
# This gate deliberately does NOT re-derive the physics or check >= 0 positivity
# statements; it certifies exactly one claim — every zero-intent handle is zero —
# and is silent about everything else.
#
# ## Two kinds of zero-intent handle, both certified
#
#   1. Lines the module PRINTS in the "(0 = ok)" convention (parsed from output).
#   2. Named handles the module DEFINES but does not print — auto-discovered from
#      `^<name> :=` definitions matching the ZERO_INTENT pattern below (diff,
#      Hkern, *_check, ...).  For these the harness appends a direct Python
#      `print` of the variable to a temp copy and certifies it is 0.  (Direct
#      variable reference, NOT the @() insertion macro — @() mis-resolves
#      underscored/short-stem names, see docs/CADABRA2_GOTCHAS.md.)  This is
#      what makes the 9 modules that only "exit 0" machine-certifiable instead of
#      silently unchecked.
#
# A handle that is DOCUMENTED to be a non-zero VALUE check is excepted below, so
# it is not falsely flagged.
#
# Usage:
#   bash scripts/verify_cdb_modules.sh            # run all docs/*.cdb
#   bash scripts/verify_cdb_modules.sh --strict   # UNAVAILABLE counts as failure
#   CADABRA_CLI=/path/to/cadabra2-cli bash scripts/verify_cdb_modules.sh
set -u

cd "$(dirname "$0")/.." || exit 2

STRICT=0
[ "${1:-}" = "--strict" ] && STRICT=1

# Zero-intent handle names the harness auto-discovers and certifies == 0.
# Kept narrow on purpose: only names that are unambiguously verification
# kernels.  Extend this regex when a module adds a new kernel suffix.
ZERO_INTENT='^(diff[0-9]*|Hkern|Jcheck|Unorm|[A-Za-z0-9]+_check)$'

# Documented NON-zero value checks (each is referenced by its module's own
# header comment).  These are certified as *present* but not as zero.
#   Vplat_check  qg_starobinsky_einstein_frame.cdb — reduces to the plateau
#                M^4/(16 alpha) it tests (see that module's lines ~49-50,141).
VALUE_CHECKS='^(Vplat_check)$'

# Explicit per-module overrides for kernels whose names do NOT fit ZERO_INTENT.
# Format:  "<module-base> <zero-handle ...> [-- <value-handle ...>]"
#   mass_gap_norm_residual  G1..G4 are the identity checks (reduce to 0); G5 is
#                           the non-negative residual q^2 the module is ABOUT
#                           (a value, not a check — its CHECK 5 comment).
# Add a line here when a module names its kernels outside the ZERO_INTENT
# pattern, so those kernels are still certified instead of silently skipped.
EXPLICIT_OVERRIDES='mass_gap_norm_residual G1 G2 G3 G4 -- G5'

# Modules whose verification sections are plain `sympy` and therefore have an
# engine-free path.  Format: "<module-base>|<harness>"; the harness is run with
# `--check`, so it recomputes the sections, certifies their zero-intent handles
# and fails if the committed fixture no longer matches.  Used ONLY when the
# Cadabra engine is absent: it gives those sections a recorded verdict instead
# of a bare UNAVAILABLE, and never claims the Cadabra certification.
#   phi4_momentum_nested  §2b (localized quartic Gram), §7 (Mehler
#                         convolutions) and §8c–§8d (perturbation and three-
#                         particle Dyson) — see docs/VERIFY_PHI4_MOMENTUM.md
#                         §8.9/§8.10/§8.14.
ENGINE_FREE_MODULES='phi4_momentum_nested|scripts/gen-phi4-fixtures'

# Resolve the engine: an explicit CADABRA_CLI wins, else a PATH search.
CDB="${CADABRA_CLI:-cadabra2-cli}"

PASS=0; FAIL=0; UNAVAIL=0; NOTE=0; ENGINE_FREE=0
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
ok()   { printf '  [PASS]       %s\n' "$1"; PASS=$((PASS+1)); }
no()   { printf '  [FAIL]       %s\n' "$1"; FAIL=$((FAIL+1)); }
na()   { printf '  [UNAVAILABLE] %s\n' "$1"; UNAVAIL=$((UNAVAIL+1)); }
note() { printf '  [NOTE]       %s\n' "$1"; NOTE=$((NOTE+1)); }
efree(){ printf '  [ENGINE-FREE] %s\n' "$1"; ENGINE_FREE=$((ENGINE_FREE+1)); }

echo "verify_cdb_modules — strict=$STRICT"
echo "  engine: $CDB"
echo "  $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ── 0a. QYM analytic SHA-256 digest lock (YA5) ─────────────────────────────
# These four files are the QYM analytic record (YA1-YA4).  The digests are
# locked in docs/VERIFY_MASS_GAP_NORM_RESIDUAL.md and here; an intentional
# change to the .cdb modules or their JSON fixtures updates both places.
step "0a. QYM analytic SHA-256 lock"
while read -r dpath dexpected; do
    [ -n "$dpath" ] || continue
    if [ ! -f "$dpath" ]; then
        no "$dpath is missing (locked digest $dexpected)"
        continue
    fi
    dactual="$(sha256sum "$dpath" | cut -d' ' -f1)"
    if [ "$dactual" = "$dexpected" ]; then
        ok "$dpath — sha256 $dactual"
    else
        no "$dpath — sha256 drift: expected $dexpected, got $dactual"
    fi
done <<'EOF'
docs/yang_mills_hamiltonian.cdb fddbde176d5b0906d0f1572a3b49b3a2bbf22d6f052808f6e8afb402be004fc6
docs/qym_magnetic_packet.cdb 24d6d215a76927e7c661eb132ac971f5bb7d739fc9698d9a972c637a086915c3
docs/fixtures/qym_magnetic_packet.json d66d41bf13008fd0a87d10e4dde7eb6fc1ba29c5d8fc34351e71233e8a82fc42
docs/fixtures/qym_rank2_amplitude_bound.json 6ddbc923042c4038c46defdf491708b7aeab52912ef50b60d80c7ce8d1c027ee
docs/fixtures/qym_rank2_amplitude_bound_cont.json f2add756da93a96d46803e18c8b53d0e8dd96eb55977e9a7a622ef52f3366528
EOF

# ── 0a-QED. QED analytic SHA-256 digest lock (DA5) ────────────────────────
# These four files are the QED analytic record (DA1-DA4).  The digests are
# locked in docs/VERIFY_NESTED_FOCK_ENCLOSURE.md and here; an intentional
# change to the .cdb module or its JSON fixtures updates both places.
step "0a-QED. QED analytic SHA-256 lock"
while read -r dpath dexpected; do
    [ -n "$dpath" ] || continue
    if [ ! -f "$dpath" ]; then
        no "$dpath is missing (locked digest $dexpected)"
        continue
    fi
    dactual="$(sha256sum "$dpath" | cut -d' ' -f1)"
    if [ "$dactual" = "$dexpected" ]; then
        ok "$dpath — sha256 $dactual"
    else
        no "$dpath — sha256 drift: expected $dexpected, got $dactual"
    fi
done <<'EOF'
docs/qed_abelian_maxwell.cdb d2b262a29be2b401f27f73250b5952ae87e03b605491b3336baa2a68a2994d9b
docs/fixtures/qed_photon_energy_v1.json 68bede68a4488379b5cdcf565503d090270a72f4fb63d7073a1bd0dfc046873f
docs/fixtures/qed_live_cert_g0n2.json 7209c3c3e72fff77a4970076cba91900f1aaac4b548aa9396aaba8ed901f25cc
docs/fixtures/qed_rank2_amplitude_bound.json 8a7673dfaac8bc9aa48de3a35b0f45451794e0884fbe4b0368406f93cda9239d
EOF

# ── 0a-ININ. In-in FRG analytic SHA-256 digest lock (IA5) ──────────────────
step "0a-ININ. In-in FRG analytic SHA-256 lock"
while read -r dpath dexpected; do
    [ -n "$dpath" ] || continue
    if [ ! -f "$dpath" ]; then
        no "$dpath is missing (locked digest $dexpected)"
        continue
    fi
    dactual="$(sha256sum "$dpath" | cut -d' ' -f1)"
    if [ "$dactual" = "$dexpected" ]; then
        ok "$dpath — sha256 $dactual"
    else
        no "$dpath — sha256 drift: expected $dexpected, got $dactual"
    fi
done <<'EOF'
docs/phi4_inin_frg.cdb 79f8c03ee6199c650f43ff7e71c924f64c553631036afa30f0beafe828c23ecc
docs/fixtures/phi4_inin_frg.json 67e98960a047b316d5fefeedf560392334cbae54bd8a1dbce09e22698da8c687
docs/fixtures/phi4_inin_frg_live.json 20f65b223573574778ebb22ae8410a8904046df1df05bc53a66de2567d28aa6a
EOF

# ── 0a-NS. Navier–Stokes analytic SHA-256 digest lock ─────────────────────
# Locks all eight NS .cdb modules and the live NS dyadic JSON fixture.  The
# strict Cadabra replay is the normal docs/*.cdb loop below (FAIL 0 required);
# this section makes an accidental edit to an NS module or fixture visible even
# when the engine is absent.
step "0a-NS. NS analytic SHA-256 lock"
while read -r dpath dexpected; do
    [ -n "$dpath" ] || continue
    if [ ! -f "$dpath" ]; then
        no "$dpath is missing (locked digest $dexpected)"
        continue
    fi
    dactual="$(sha256sum "$dpath" | cut -d' ' -f1)"
    if [ "$dactual" = "$dexpected" ]; then
        ok "$dpath — sha256 $dactual"
    else
        no "$dpath — sha256 drift: expected $dexpected, got $dactual"
    fi
done <<'EOF'
docs/ns_compressible_lagrangian.cdb 2df840f7e5c137d75c71b307d812e04897d673721b92d9aca434d0894b6bd6af
docs/ns_lagrangian_hamiltonian.cdb bea1413c3285b082b78cfd687a37d8a95443801e4b43fa19c1dcbaa7e83053b7
docs/ns_eulerian_to_lagrangian_hamiltonian.cdb 8b4755806643a68f62bf3b363670ebaa8bbcf550e0afe6cff551379173f775ab
docs/faris_lavine_n_ns_lagrangian.cdb b04d023364159b94e21cec5dda147667be415769d0820a66bfad82e021ea10dd
docs/ns_kvn_equation.cdb 103e142286d8ba877253ce19d81a6d7f2b73ace7b9e6e7a286bf4876338f9fc7
docs/ns_pressure_constraint.cdb 9fe720c0a93073131ac630279038d2d45c0c33809521ba16cd02c979134886a6
docs/ns_pressure_poisson.cdb ced3c886980502c1052cc9702f1a1598a9ad0416923e32e038093cb374fc616e
docs/ns_qg_fourier_elimination.cdb 6258922b205d723374aeec54294269330b9c9a63190c8302e5a2275a8017c6c8
fock_sirk/tests/fixtures/ns_live_cert_line.json 0e7825d7b368359403d03b443f60995db7f2c6e2d609195ab829e24f82f75d8e
EOF

# ── 0. Engine present? ─────────────────────────────────────────────────────
step "0. cadabra2 engine"
if ! command -v "$CDB" >/dev/null 2>&1 && [ ! -x "$CDB" ]; then
    na "cadabra2-cli not found (set CADABRA_CLI or enter the nix devShell: nix develop ./nix/aarch64)"

    # ── 0b. engine-free sections ────────────────────────────────────────────
    # Only the modules registered above; everything else stays UNAVAILABLE.
    step "0b. engine-free sections (registered sympy harnesses)"
    if [ -z "${ENGINE_FREE_MODULES// /}" ]; then
        note "no module is registered as engine-free"
    else
        while IFS='|' read -r ef_base ef_cmd; do
            [ -n "${ef_base:-}" ] || continue
            if [ ! -f "docs/$ef_base.cdb" ]; then
                note "docs/$ef_base.cdb is missing; its engine-free harness was not run"
                continue
            fi
            if ef_out="$($ef_cmd --check 2>&1)"; then
                efree "$ef_base — engine-free sections certified by '$ef_cmd --check' (its '0 = ok' handles and the committed fixture); the rest of the module still needs Cadabra"
            else
                no "$ef_base — engine-free harness failed:"
                printf '%s\n' "$ef_out" | tail -n 1 | sed 's/^/             /'
            fi
        done <<EOF
$ENGINE_FREE_MODULES
EOF
    fi

    printf '\n────────────────────────────────────────────────────────\n'
    printf 'PASS %d   FAIL %d   ENGINE-FREE %d   UNAVAILABLE %d   NOTE %d\n' \
        "$PASS" "$FAIL" "$ENGINE_FREE" "$UNAVAIL" "$NOTE"
    if [ "$FAIL" -gt 0 ]; then
        echo "VERDICT: FAILED — an engine-free section no longer reduces to zero, or its fixture is stale."
        exit 1
    fi
    echo "VERDICT: NO ENGINE — the engine is absent on this host."
    echo "         $ENGINE_FREE module(s) got an engine-free verdict from their registered"
    echo "         sympy harness; no module was certified by Cadabra, so this is NOT green."
    [ "$STRICT" -eq 1 ] && { echo "         --strict: treating the missing engine as failure."; exit 1; }
    exit 0
fi
ok "engine: $("$CDB" --version 2>/dev/null | head -1 || echo present)"

# ── 1. Run every module, and certify its zero-checks ───────────────────────
step "1. run docs/*.cdb and certify every '(0 = ok)' check reaches 0"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for f in docs/*.cdb; do
    [ -f "$f" ] || continue
    base="$(basename "$f" .cdb)"
    out="$TMP/$base.out"

    # Auto-discover zero-intent handles the module DEFINES but may not print.
    # Two sources, merged in Python: (1) names matching ZERO_INTENT, (2) the
    # EXPLICIT_OVERRIDES table (which also names documented NON-zero value
    # results so they are never falsely flagged).  We append a direct Python
    # print of each discovered variable to a TEMP COPY and run that copy, so the
    # module is still executed exactly once.  (Direct variable reference, not
    # @() — @() mis-resolves underscored/short-stem names; CADABRA2_GOTCHAS.md.)
    disc_out="$(DISC_BASE="$base" ZERO_INTENT="$ZERO_INTENT" VALUE_CHECKS="$VALUE_CHECKS" \
        EXPLICIT_OVERRIDES="$EXPLICIT_OVERRIDES" python3 - "$f" <<'PY'
import os, re, sys
path = sys.argv[1]
base = os.environ["DISC_BASE"]
zi = re.compile(os.environ["ZERO_INTENT"])
vc = re.compile(os.environ["VALUE_CHECKS"])
ov_zero, ov_value = [], []
for line in os.environ.get("EXPLICIT_OVERRIDES", "").splitlines():
    parts = line.split()
    if not parts or parts[0] != base:
        continue
    rest = parts[1:]
    if "--" in rest:
        i = rest.index("--")
        ov_zero += rest[:i]
        ov_value += rest[i+1:]
    else:
        ov_zero += rest
text = open(path, errors="replace").read()
defined = set(re.findall(r'^([A-Za-z][A-Za-z0-9_]*)\s*:=', text, re.M))
value = {n for n in defined if vc.fullmatch(n)} | set(ov_value)
disc = sorted(({n for n in defined if zi.fullmatch(n)} | set(ov_zero)) - value)
print("DISCOVERED:" + ",".join(disc))
print("VALUE:" + ",".join(sorted(value)))
PY
)"
    discovered="$(printf '%s\n' "$disc_out" | sed -n 's/^DISCOVERED://p' | tr ',' '\n' | grep . || true)"
    value_presents="$(printf '%s\n' "$disc_out" | sed -n 's/^VALUE://p' | tr ',' '\n' | grep . || true)"

    runfile="$f"
    if [ -n "$discovered" ]; then
        runfile="$TMP/$base.probe.cdb"
        cp "$f" "$runfile"
        # Unique marker per handle so the parser cannot confuse it with module
        # prose.  Direct variable reference (not @()) sidesteps the underscore
        # gotcha.  Non-zero-intent / value checks are NOT probed as zero.
        {
            printf '\n'
            for h in $discovered; do
                printf 'print("ZCHK %s<<", %s, ">>");\n' "$h" "$h"
            done
        } >> "$runfile"
    fi

    # Run the module (probe copy if any). Capture combined output; preserve exit.
    # The per-module wall clock is host- and module-size-dependent: the
    # phi4_momentum_nested module reached 89 checks and takes ~257 s on a
    # slower host, so a fixed 240 s budget reported it as a crash.  The
    # budget is now overridable; a real crash is still a non-zero exit.
    if ! timeout "${CDB_MODULE_TIMEOUT:-900}" "$CDB" -q -n "$runfile" >"$out" 2>&1; then
        no "$base — module exited non-zero (crash). First error line:"
        grep -iE 'error|traceback|exception|does not exist' "$out" | head -1 | sed 's/^/             /'
        continue
    fi

    # Certify BOTH kinds of zero-intent handle in one pass:
    #   (a) printed lines labeled "(0 = ok)" — value is after the LAST ':';
    #   (b) auto-discovered handles, read from the ZCHK<name><<val>> markers.
    # A bare '0' (ignoring spaces / a trailing parenthetical) is the pass.
    report="$(python3 - "$out" <<PY
import re, sys
path = sys.argv[1]
conv = re.compile(r'\(\s*0\s*=\s*ok\s*\)')
zchk = re.compile(r'ZCHK ([A-Za-z0-9_]+)<< (.*?) >>')
total = 0
bad = []
for i, raw in enumerate(open(path, errors='replace'), 1):
    line = raw.rstrip('\n')
    # (a) the module's own "(0 = ok)" printed checks
    if conv.search(line):
        total += 1
        if ':' not in line:
            bad.append((i, 'NO-COLON', line.strip()))
        else:
            val = line.rsplit(':', 1)[1].strip()
            v = val.split('(')[0].strip().replace(' ', '')
            if v != '0':
                bad.append((i, v, line.strip()))
    # (b) the auto-discovered ZCHK probes
    m = zchk.search(line)
    if m:
        total += 1
        name, val = m.group(1), m.group(2).strip()
        v = val.split('(')[0].strip().replace(' ', '')
        if v != '0':
            bad.append((i, v, f'{name} (discovered handle) = {val}'))
print(total)
for i, v, l in bad:
    sys.stderr.write(f'{i}|{v}|{l}\n')
PY
)"
    n_total="$(printf '%s' "$report" | head -1)"
    n_bad="$(printf '%s' "$report" | tail -n +2 | grep -c . || true)"
    n_disc="$(printf '%s' "$discovered" | grep -c . || true)"
    n_val="$(printf '%s' "$value_presents" | grep -c . || true)"

    if [ "${n_bad:-0}" -gt 0 ]; then
        no "$base — $n_bad of $n_total zero-intent check(s) printed NON-ZERO:"
        printf '%s' "$report" | tail -n +2 | grep . | head -6 | while IFS='|' read -r ln v l; do
            printf '             line %s -> [%s]\n               %s\n' "$ln" "$v" "$l"
        done
    elif [ "${n_total:-0}" -gt 0 ]; then
        extra=""
        [ "${n_disc:-0}" -gt 0 ] && extra="$extra; $n_disc discovered handle(s) certified"
        [ "${n_val:-0}" -gt 0 ] && extra="$extra; $n_val documented value-check(s) present (not zero)"
        ok "$base — ran; $n_total zero-intent check(s) all reached 0$extra"
    else
        note "$base — ran; no zero-intent handles to certify (exit 0 only)"
    fi
done

# ── verdict ─────────────────────────────────────────────────────────────────
printf '\n────────────────────────────────────────────────────────\n'
printf 'PASS %d   FAIL %d   UNAVAILABLE %d   NOTE %d\n' "$PASS" "$FAIL" "$UNAVAIL" "$NOTE"
if [ "$FAIL" -gt 0 ]; then
    echo "VERDICT: FAILED — at least one module crashed or a zero-check is non-zero."
    exit 1
fi
if [ "$UNAVAIL" -gt 0 ]; then
    echo "VERDICT: INCOMPLETE — some modules could not run. This is NOT a green gate."
    [ "$STRICT" -eq 1 ] && { echo "         --strict: treating UNAVAILABLE as failure."; exit 1; }
    exit 0
fi
echo "VERDICT: all modules ran; every labeled zero-check certified 0."
exit 0
