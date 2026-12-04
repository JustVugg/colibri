# C30e E1 — reproducible diagnostic harnesses and evidence layout

Scope: diagnostic-only CPU/Metal divergence investigation. **Not E1 qualification.**
No E2 or C31. No registration-policy, paging-strategy, arithmetic, acceptance-
tolerance or speculation-safety-gate change is authorized by this document.

## Evidence layout (outside Git, durable)

Default root: `<repo-parent>/c30e-e1-evidence` — on this machine
`/Users/creemac/colibri/c30e-e1-evidence`. It was copied from the earlier
`/private/var/folders/.../T/opencode/` working directories so that the raw data
no longer depends on a scratch location. Every tool takes `--evidence-dir` so a
reviewer can relocate it. Git holds only scripts, fixtures and this record.

| Path | Contents |
|---|---|
| `first-divergence/` | private instrumented binaries `qwen36-trace-v2..v16`, logs, `prefix36.json`, build/continuation manifests |
| `probe-20261204/` | inference probe criteria, request/response, resource samples, cleanup, corrected and original results |
| `probe-20261204/comparison/` | matched-prefix arm logs/traces, `*.memory.jsonl` for monitored runs, and `comparison-result.json` |
| `resource-phases/<run-id>/` | resource-phase fixture result JSON, raw `fixture.log` and `memory.jsonl` for monitored runs |
| `numeric-fixtures/<run-id>/` | hash/numeric traces and validation result JSON |

Key provenance (SHA-256, re-verify before any use):

| Artifact | SHA-256 |
|---|---|
| `first-divergence/qwen36-trace-v16` | `157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d` |
| `first-divergence/prefix36.json` | `6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d` |
| frozen `c/qwen36` (probe) | `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` |

The historical private `qwen36-trace-v2..v16` binaries predate the numeric
capture described below; setting `C30E_STATE_NUMERIC` against them is inert.
The later isolated `gated-kv-profile-20261204-v1/qwen36-trace` was built from
the gated current source and used in the four-arm diagnostic recorded in the
master. Do not infer authorization for another run from that record.

## Admission and stop conditions (defined before execution)

- **Full-target** comparison (unchanged): admit only if system free >= 40%, swap
  used <= 2600 MiB and no experimental process exists. Stop any arm if free <
  20%, absolute swap usage > 2900 MiB or runtime > 120 s; terminate only that
  arm's dedicated process group and abort remaining arms. The swap stop is an
  absolute usage threshold, not growth. No retry while the admission gate fails.
- **Bounded fixture** (distinct, explicitly narrower): allocations are capped
  far below 150 MiB and no model is mapped; admit with free >= 40% and swap <=
  3400 MiB. Stop if free < 20%, swap rises > 256 MiB during the run, or the
  runtime exceeds the `--timeout`. No broad `pkill`/`killall`; Ollama untouched.

At the original resource validation runs below swap was ~3050 MiB, so the
full-target gate was **closed** and only the bounded fixtures ran. The master
records later check-only admission and the separately authorized historical run.

The [current first-prefill procedure](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md#e1-review-handoff-routing-capture-and-memory)
uses `--first-prefill-capture` in a new gated binary. It requires the
eight-token frozen prompt, ordinary arms and `--batch 1`. It writes an
exclusive `*.prefill-op` file and samples memory every 500 ms by default.
`--fast-loading-memory` opts into 250 ms only during loading, registration
and prefill; its overhead was bounded using a no-model fixture.

## Harnesses (all in `c/tools/`)

```sh
# Seven-criterion inference probe (loads the frozen model; only when authorized)
python3 c/tools/c30e_e1_probe.py --evidence-dir /path/evidence/probe-20261204 \
  --port 8123 --model ... --engine c/qwen36 --expected-engine-sha be461e0d...

# Admission/provenance only: never launches the engine
# A fresh --run-id is required: an existing run directory is refused, never overwritten.
python3 c/tools/c30e_e1_compare.py --check-only --evidence-dir /path/evidence/probe-20261204/comparison \
  --run-id <unique-id> \
  --binary /path/evidence/first-divergence/qwen36-trace-v16 \
  --prefix /path/evidence/first-divergence/prefix36.json \
  --arms cpu-ordinary,metal-ordinary --timeout 120 --batch 1
# Default is also check-only. Model execution additionally requires --execute
# and separate authorization; use a fresh run-id and current gated rebuild.
# add --numeric-trace only with a gated rebuild that emits C30E_STATE_NUMERIC
# --batch is always set explicitly and recorded; 1 selects the batched IQ2 kernel.
# Without a backend log confirmation a Metal arm is backend_unverified, not completed.

# Bounded harness contract tests (no model; stub engine only)
python3 -m unittest c.tests.c30e_e1_compare_harness_test -v

# Bounded production logging-contract fixture (no model; real q36_e1_iq2_report)
python3 c/tools/c30e_e1_report_fixture_runner.py --run-id <unique-id>

# Bounded resource-phase fixture (no model)
python3 c/tools/c30e_e1_resource_runner.py --run-id <id> \
  --evidence-dir /path/evidence/resource-phases \
  --cpu-mib 4 --map-mib 8 --elems 262144 --iters 4 --touch 0

# Numeric instrumentation fixture (no model)
python3 c/tools/c30e_e1_numeric_fixture_runner.py --run-id <id> \
  --evidence-dir /path/evidence/numeric-fixtures --n 8 --layers 0,1

# Reporting-only comparison of two numeric traces, with explicit coverage
python3 c/tools/c30e_e1_state_compare.py --cpu a.numeric --other b.numeric \
  --tolerance 0 --expect-coverage expected-coverage.json --out report.json
```

`c/tools/c30e_e1_probe.py` preserves the original seven criteria but corrects
the C7 `ollama ps` parser (the original treated the header row as a loaded
model; see `probe-result-v1.json` in the evidence). No inference was re-run to
produce the corrected result.

## Numeric state trace format (gated by `C30E_FIRST_DIVERGENCE`)

- `C30E_STATE_TRACE` — unchanged 64-bit hash trace (integrity record).
- `C30E_STATE_NUMERIC` — separate bounded file:
  - header: `<event> pos=<p> rows=<S> kv_len=<n> prefix_len=<n> ncap=<N>`
  - rows: `<event> pos=<p> layer=<i> kind=<rec|conv|kvK|kvV> n=<k> v0 ... v(k-1)`
- `C30E_STATE_NUMERIC_N` — values per layer/kind, clamped to 64.
- `C30E_STATE_LAYERS` — optional comma-separated layer indices (default all).
- DeltaNet `rec`/`conv` are raw float32 cells. `kvK`/`kvV` are the last consumed
  token of KV head 0, converted from float16 when `Q36_KV=f16`. No whole-state
  copy or unrestricted dump is performed; emitted at the existing checkpoints
  `forward`, `before_settle_first_row_kv`, `controlled_accept`,
  `controlled_reject`, `accept`, `reject`.

`c30e_e1_state_compare.py` reports exact/within-tolerance differences per
(event, pos, layer, kind) and explicitly reports missing records, duplicate
records, malformed/non-finite values, value-count errors, missing/duplicate
headers, differing `rows`/`kv_len`/`prefix_len`, and speculative rollback checks
(`before_settle_first_row_kv` vs `controlled_reject` lengths, and the one-row
advance of `controlled_accept`). It changes no tolerance and produces no E1
qualification verdict; exit 0 means structurally clean, logically equivalent and
numerically identical traces.

The numeric fixture runner asserts exact deterministic samples and exercises
nine negative/positive controls: changed value, missing record, duplicate record,
non-finite value, malformed value, header mismatch, checkpoint mismatch, and
both passing and failing rollback state controls. The resource fixture writes
synthetic IQ2_XXS weights to the file *before* mapping, registers the mapping,
and reads those bytes through the existing `coli_metal_iq2_xxs_gemv` kernel with
a NULL tensor handle; a repeat dispatch separates sustained dispatch cost from
first-access/scratch cost. The 132-byte read establishes execution-path
feasibility only, not large-scale physical residency.

`--expect-coverage` adds a per-file contract: required checkpoints and positions,
exact record identities and lengths when specified, and forbidden events. Because
each file is checked independently, two identically incomplete traces cannot be
accepted as complete. `numeric-controls-v3` exercised 11 controls including both
traces omitting the same checkpoint and the same records.

`c/tests/c30e_e1_report_fixture.c` / `c30e_e1_report_fixture_runner.py` exercise
the production `q36_e1_iq2_report()` under the real `COLI_METAL` /
`C30E_FIRST_DIVERGENCE` gates with deterministic counters and feed its genuine
output to the same parser used by the harness. This qualifies the logging
contract under a bounded fixture; it is **not** full-model runtime evidence.
`report-contract-v3` passed `ordinary`, `reject`, `bad` (discarded work) and
`bad-accounting` (invalid operations) modes. The next
full-target procedure, explicitly **not executed**, is in
`C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md` under "Next full-target diagnostic".
