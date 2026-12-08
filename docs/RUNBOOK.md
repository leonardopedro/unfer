# unfer servers — runbook

Operational surface for the two long-running processes in this repo: the
`unfer_edge` gateway (Pingora) and the `unfer_agent` NDJSON agent. Covers start,
verify, configuration precedence, rotate, and backup.

`dynamic-arctic` has a sibling runbook at `../dynamic-arctic/docs/RUNBOOK.md` and
the two are deliberately the same shape: same precedence ladder, same
"startup prints where each value came from" rule, same division between "there is
nothing to back up" and "keep the configuration". One dialect, two servers.

---

## Start

### `unfer_edge` — the gateway

```sh
cargo run -p unfer_edge                                   # 127.0.0.1:3000 → 127.0.0.1:3001 (loopback: A9)
cargo run -p unfer_edge -- init                           # write ./unfer_edge.json
cargo run -p unfer_edge -- init --config /etc/unfer/edge.json
cargo run -p unfer_edge -- --config /etc/unfer/edge.json --listen 127.0.0.1:8080
```

`init` writes a **strictly valid JSON** starter file with the documentation
carried in `"//"` keys. Redirect it wherever you keep deployment config. The
output is deterministic — the same answers always produce the same bytes — so it
can be diffed in review rather than eyeballed.

It is JSON and not JSON-with-comment-lines on purpose: a `// comment` on its own
line is not valid JSON, so a wizard that emitted one would write a file the
server cannot read, and report success while doing it.

### `unfer_agent` — the NDJSON agent

```sh
unfer_agent < requests.ndjson > responses.ndjson
```

`unfer_agent` is a **pipe protocol**, not a server: it reads one JSON request per
line on stdin and writes one JSON response per line on stdout. That is the
degenerate single-capability mode the S28 design requires, and it needs **no
configuration and no flags** — the binary has no argument parser at all. An agent
that needs a socket puts one in front of it; that front door is `unfer_edge`.

```sh
# drive it by hand: one request per line
echo '{"id":"1","op":"version"}' | unfer_agent
```

So the two-process arrangement in this repo is: `unfer_agent` on a pipe, and
`unfer_edge` in front of it speaking HTTP. `unfer_edge`'s `backend` setting points
at whatever HTTP wrapper is hosting the agent — it is **not** a flag on
`unfer_agent` itself, and there is no `unfer_agent --listen`.

---

## Endpoints

`unfer_edge`:

| endpoint | method | purpose |
|---|---|---|
| `/healthz` | GET | Liveness. Answers `{"status":"ok"}`. |
| `/version` | GET | Build identity **and the effective configuration with the layer each key came from**. |
| `/metrics` | GET | Counters; add `?format=prometheus` for the text exposition. |
| `/api/cap/*` | POST | Capability RPC (requires a minted capability). |
| everything else | — | Forwarded upstream to `unfer_agent`. |

`unfer_agent` (via `unfer_edge` or directly):

| endpoint | method | purpose |
|---|---|---|
| `/healthz` | GET | Liveness. |
| `/version` | GET | Build identity. |

### `/healthz`

```sh
curl -sf http://localhost:3000/healthz     # {"status":"ok"}
```

Reads no backend state. A probe that depends on the thing it is probing stops
answering exactly when it is most needed, so `/healthz` stays useful while the
backend is down or misconfigured. Use `/version` for readiness.

### `/version`

```sh
curl -s http://localhost:3000/version
```

```json
{
  "service": "unfer_edge",
  "version": "0.1.0",
  "config": {
    "listen": "0.0.0.0:8080",
    "backend": "127.0.0.1:3001",
    "layers": { "listen": "file", "backend": "env" }
  }
}
```

The `layers` map is the point. `/healthz` says the process is alive and `version`
says which build it is; neither says **which of four configuration layers
actually won**, which is the question an operator has when a port is not what they
expected. Reading it here turns a precedence order from something you have to
trust into something you can see.

`/healthz` and `/version` are GET-only. A known self-service path reached with
the wrong method answers **405** with an `Allow: GET` header rather than being
forwarded upstream — forwarding `POST /healthz` would return a confusing upstream
404 instead of a client error.

---

## Configuration

`unfer_edge` precedence, lowest to highest:

1. built-in defaults
2. configuration file (`--config`)
3. environment
4. command-line flags

| key | env | default |
|---|---|---|
| `listen` | `UNFER_LISTEN` | `127.0.0.1:3000` |
| `backend` | `UNFER_BACKEND` | `127.0.0.1:3001` |

Values are read once at startup; there is no hot reload.

```sh
unfer_edge --config /etc/unfer/edge.json
unfer_edge --config ./edge.json --listen 127.0.0.1:8080
unfer_edge --listen=127.0.0.1:8080
unfer_edge init
unfer_edge --help
```

Both `--flag value` and `--flag=value` are accepted, because an operator who types
one of them should not get an error from the other.

**A malformed value falls through to the layer below instead of aborting startup,
and `GET /version` shows that it did.** A typo in an env var should not take the
gateway down; and a value that was silently discarded is worse than one that was
never offered, because it looks like it took effect. A `--config` path that does
not exist, or is not valid JSON, *does* abort startup with a message naming the
file — a config layer that is silently ignored is worse than one that is absent.

Addresses are validated as `host:port` before Pingora sees them. A value that
passes validation and then fails inside `add_tcp` produces a startup panic about
the listener rather than about the setting, and the operator has no way to tell
which layer produced the bad address.

### Runtime admin config is a different thing

The S22 admin console (`--features audit`, `UNFER_ADMIN_PRINCIPAL`) mutates
**runtime** state over the loopback. `grants`, `auth`, `storage` and `backend` are
**hard keys**: never patchable, and a refusal leaves the soft config
byte-identical. The startup config above is a separate surface and must not widen
that refuse list — `unfer_edge`'s config module keeps `HARD_PATCH_KEYS` as data so
adding a startup key forces the question to be asked.

---

## Model specs (local models)

A model is named by one string. The prefix decides which backend and where it
lives; nothing else is configured.

| spec | backend | endpoint | local? |
|---|---|---|---|
| `gpt-4o-mini` | OpenAI-compatible | `OPENAI_BASE_URL`, else `https://api.openai.com/v1` | no |
| `openai-compatible:http://localhost:8000/v1` | OpenAI-compatible | exactly that | yes |
| `vllm/meta-llama/Llama-3.1-8B` | vLLM | `VLLM_BASE_URL`, else `http://localhost:8000/v1` | yes |
| `hf/Qwen/Qwen2.5-Coder-32B` | HuggingFace **hosted** | `https://router.huggingface.co/v1` | **no** |
| `hf-local/Qwen/Qwen2.5-Coder-32B` | HuggingFace, local server | `HF_LOCAL_BASE_URL`, else `http://localhost:8000/v1` | yes |
| `kernel` | none | the kernel's solver answers | yes |

**Why `hf/` and `hf-local/` are separate.** A HuggingFace repo id is not a
location. The same `Qwen/Qwen2.5-7B` can be served by a hosted router or by a vLLM
process on the next machine over, and the difference is whether your prompt leaves
the host. A prefix that guessed would decide that silently, so it does not:
`hf/` is hosted, `hf-local/` is local, and `ModelSpec::is_local()` is computed from
the URL rather than declared, so a remote endpoint cannot be labelled local to
satisfy a policy check.

**Workers can use a different model.** Set `WORKER_MODEL_NAME` and workers resolve
to it; leave it unset and they use the primary. It is an override, not a
requirement — nothing changes for an operator who never sets it.

### Smoke test

One agent op against a local OpenAI-compatible endpoint, over a real socket:

```sh
cargo test -p logos --features llm-http c7_smoke
```

That starts a loopback server, resolves an `openai-compatible:` spec through the
shared resolver, runs a real `chat` through `HttpTransport`, and asserts on both
the request that arrived and the reply that came back. It proves prefix
resolution, URL construction, request shape and reply parsing — everything this
project owns. It does not prove a model produces good output; that needs weights.

Against a real endpoint you have:

```sh
UNFER_SMOKE_BASE_URL=http://localhost:8000/v1 \
UNFER_SMOKE_MODEL=Qwen/Qwen2.5-7B \
  cargo test -p logos --features llm-http -- --ignored real_endpoint_smoke
```

It is `#[ignore]`d and skipped when `UNFER_SMOKE_BASE_URL` is unset. A smoke test
that needs a GPU is a smoke test nobody runs.

## Rotate and revoke

**Secrets do not live in configuration.** They go through `uk_secret_put` /
`uk_secret_get` / `uk_secret_revoke` (the S27 credential vault): opaque,
grant-gated, encrypted at rest under the S15 `KeyRing`, and never serialized into
a `SessionBlob` snapshot or a `.cell` blueprint. A secret in an env var or a JSON
config file is a secret in a process listing and in a backup.

Revoking a capability is immediate and does not require a restart: `uk_gate_approve`
re-checks a returned stub against the original caller, and revoked ids are refused.
Sensitive observations latch (S26) until an operator clears them through the S22
admin seam — that one *is* a deliberate operator action, not an automatic
timeout.

The admin principal is minted **once** at startup from `UNFER_ADMIN_PRINCIPAL`
(default `operator`). Changing it is a restart.

---

## Backup

**Nothing runtime needs backing up.** `unfer_edge` holds no durable state; it is a
proxy. A backup procedure for it would be a sign that something had acquired state
it should not have — the same reasoning `dynamic-arctic`'s runbook gives for its
authority.

What *is* worth keeping:

| artefact | why |
|---|---|
| the config file | deployment configuration: listen address, backend address |
| `unfer_data::release` manifests | byte→sha256 map of deployable artefacts (S24) |
| `qfm_text_runs/*/metrics.ndjson` | pinned experimental evidence cited by tests — deliberately tracked, unlike other build output |
| `logs/heavy_tests_*.log` | the cited all-green evidence log — whitelisted in `.gitignore` on purpose |

Run `scripts/tree-size` to see what is deliberately kept versus what is build
detritus. It fails if a build directory is tracked, and it refuses to report
"clean" when it inspected zero repositories — a gate that finds nothing must not
read as a repo with nothing wrong.

### Retention policy (`qfm_text_runs/` and `logs/`)

The two directories that sit on the build-output/keep boundary have explicit
rules, because "it's tracked, so it must matter" and "it's small, so who cares"
are both ways evidence rots:

| path | tracked? | retention |
|---|---|---|
| `qfm_text_runs/*/{metrics.ndjson,train.log,train.toml}` | **yes** (~184 KB, 31 files) | Kept indefinitely: provenance for the measured numbers in `docs/QFM_TEXT_STATUS.md` and `docs/IMPLEMENTATION_PLAN.md`. Remove one only together with the doc line that cites it — an orphaned log is clutter, an uncited number is an unsourced claim. |
| `qfm_text_runs/*/*.qfm` | no (gitignored) | Regenerable checkpoints, ~177 MB each and historically ~3.9 GB in total — over GitHub's 100 MB per-file limit, so they *cannot* be tracked. Prune any time with `tools/clean_qfm_text_runs.sh` (dry-run by default; `--force` deletes); all of them are currently pruned. The two `#[ignore]`d tests and one example that consume one (`oxieml_fit_real_w`, `print_c0`, `examples/diag_outer_vacuum`) name it by absolute path and stay skipped until someone re-trains, re-runs the training step, and updates that path — they do not regenerate the file themselves. |
| `logs/*` | no (gitignored) | Ephemeral: a heavy-suite log documents one run, and the run it documents is superseded by the next. `.gitignore` whitelists exactly one file — `logs/heavy_tests_20260823_201105.log`, the all-green run `PROJECT_PLAN.md` cites. To cite a *new* all-green log: add the whitelist exception, update the citation, and drop the old exception in the same commit, so the repo never cites two "the" logs. |

The general rule: **a tracked artifact stays only while something citable
points at it.** `scripts/tree-size` enforces the other half — nothing that is
generated may become tracked — but it cannot see an orphan, so the citation is
the retention decision.

---

## Verify

```sh
cargo test -p unfer_edge                                  # config + routing table
cargo test --workspace --exclude fock_sirk                # the kernel surface
bash scripts/verify-invariants                            # H1 maintenance gate
bash scripts/tree-size ; bash scripts/check-book-sync ; bash scripts/check-status
```

The routing table (`route`) and the config resolver are pure functions, so the
decision logic — which path, which method, which status, which layer wins — is
tested without binding a port or constructing a Pingora `Session`. That matters:
`request_filter` takes a `Session`, which cannot be built without a real
connection, so testing the handler directly would mean testing nothing.

`scripts/check-book-sync` needs `timepiece` checked out as a sibling; both repos'
CI run it, because `timepiece` is the source of record for `book.tex`/`ODE.tex` and
`unfer` carries a synced copy.

### Re-timing the Phi4 sweep cells

`docs/fixtures/phi4_momentum_sirk_sweep.json` is the record the `Q8` fixture test
binds, so a re-timed cell must reproduce its physics exactly. The timings are
host-bound, which is why a re-measure follows a fixed protocol:

1. **Idle gate.** Start only when no `r14_*` job of the other session is running
   (`pgrep -f 'release/examples/r14_'` empty) *and* `/proc/loadavg`'s 1-minute
   load has stayed below `1.0` for two consecutive minutes. Both conditions, not
   just the load: a single-core campaign job keeps load near `1.0` while still
   stealing a core. Sample the load every 15 s during the run into a log so the
   measurement carries its own provenance. The driver enforces its *own* gate and
   will refuse cells that ours would allow (`PHI4_IDLE_MAX=2.5`, ten 30 s idle
   samples; in-cell it abandons at `PHI4_BURST_MAX=6.0` for three samples or at a
   *sustained* `PHI4_SUSTAIN_MAX=3.0` for four, i.e. a minute of second-job load).
   The sustained gate is the one that decides a rank-4 cell: `C = 44` takes half an
   hour, its own sampler reads `1.5–1.8`, and a background job holding load at
   `3–6` moves the clock without ever tripping the burst gate, which is how the
   `2026-12-07` refreshes drifted `8–9 %` above the quiet-host cells. A manual run
   is therefore stricter at the start and, unless it samples in-cell, looser
   afterwards: state which gate a given timing was taken under.
2. **Cells only above the ceiling.** `C = 26…44` needs
   `PHI4_EXTENDED_CUTOFFS=1`; without it those cells are merged and report `0`.
   `PHI4_CELLS=<ids>` does **not** restrict the run — it forces those cells to be
   re-measured even though they are already in the record, while every *pending*
   cell still runs (`scripts/sweep-phi4-cells`, `--help`). To time a subset, stop
   the run after the wanted cells and merge with `PHI4_MERGE=<record>`, which
   keeps the sections that were not re-timed; `PHI4_OUT=<file>` writes the merged
   result.
3. **Install `runtime_ms` only.** Assert every non-timing field of every
   re-measured cell is byte-identical to the record *before* substituting, then
   patch the numbers textually (a JSON round-trip reformats floats and produces
   noise). Two exceptions since the `momentum_support` block was added: it is
   computed from the seed density rather than measured, and it must therefore be
   re-baselined with the source before the sweep is compared — a rebuild moves its
   `ball_weight_fraction` in the last printed digit (`9.999841228128614e-4` from the
   current build against `9.999841228128525e-4` from an earlier one, run-repeatable
   but build-dependent), so
   compare that field at `1e-9` (the fixture test's tolerance) instead of
   byte-for-byte, and keep it out of the `runtime_ms` interval (each cell records
   it before its clock starts, since it costs ~6 ms and the `C = 4` cells run in
   28–39 ms). Leave the root `runtime_ms` alone: it is the full-sweep total, and a
   `PHI4_CELLS` run reports `0` for the merged sections.
4. **Re-bind the fixture.** `cargo test -p fock_sirk --release --test
   phi4_momentum_sirk` (about 40 s) must stay green, and the docs' timing
   paragraph (`VERIFY_PHI4_MOMENTUM.md` §8.3) gets the new load profile and
   per-cell ratio band.

Two mechanical notes: a `pkill -f <name>` pattern that also appears in the
invoking shell's own command line kills that shell — match on an absolute
`release/examples/...` path instead, or kill by PID. And `/tmp` is not durable
on this host (a `systemd-tmpfiles` sweep removed a queued runner overnight); keep
the runner script and its logs under the gitignored `target/` and launch it with
`setsid` so it survives the tool call that started it.

---

## Related

- [`../deploy/DEPLOY.md`](../deploy/DEPLOY.md) — **booting `unfer_edge` +
  `arctic` together on a fresh machine**: systemd units, the full env-var
  reference with defaults, secret handling, the container, and 24/7 operation.
  Start here for a deployment; this file for one process.
- `docs/PROTOCOL.md` — the NDJSON agent protocol and the op registry.
- `docs/DEPLOYMENTS.md` — how the layers stack (gateway, VM, Nix packaging).
- `docs/ARCHITECTURE.md` — the crate map.
- `../dynamic-arctic/docs/RUNBOOK.md` — the sibling server, same structure.