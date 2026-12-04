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
| `probe-20261204/comparison/` | matched-prefix arm logs/traces and `comparison-result.json` |
| `resource-phases/<run-id>/` | resource-phase fixture result JSON and raw `fixture.log` |
| `numeric-fixtures/<run-id>/` | hash/numeric traces and validation result JSON |

Key provenance (SHA-256, re-verify before any use):

| Artifact | SHA-256 |
|---|---|
| `first-divergence/qwen36-trace-v16` | `157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d` |
| `first-divergence/prefix36.json` | `6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d` |
| frozen `c/qwen36` (probe) | `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` |

The private binaries predate the numeric capture described below; setting
`C30E_STATE_NUMERIC` against them is inert. A numeric comparison requires a new
`C30E_FIRST_DIVERGENCE` build from current `c/qwen36.c`.

## Admission and stop conditions (defined before execution)

- **Full-target** comparison (unchanged): admit only if system free >= 40%, swap
  used <= 2600 MiB and no experimental process exists. Stop any arm if free <
  20%, swap > 2900 MiB or runtime > 120 s; terminate only that arm's recorded
  PID and abort remaining arms. No retry while the admission gate fails.
- **Bounded fixture** (distinct, explicitly narrower): allocations are capped
  far below 150 MiB and no model is mapped; admit with free >= 40% and swap <=
  3400 MiB. Stop if free < 20%, swap rises > 256 MiB during the run, or the
  runtime exceeds the `--timeout`. No broad `pkill`/`killall`; Ollama untouched.

At the validation runs below swap was ~3050 MiB, so the full-target gate was
**closed** and no model was loaded; only the bounded fixtures ran.

## Harnesses (all in `c/tools/`)

```sh
# Seven-criterion inference probe (loads the frozen model; only when authorized)
python3 c/tools/c30e_e1_probe.py --evidence-dir /path/evidence/probe-20261204 \
  --port 8123 --model ... --engine c/qwen36 --expected-engine-sha be461e0d...

# Matched-prefix comparison (loads the private instrumented model; only when authorized)
python3 c/tools/c30e_e1_compare.py --evidence-dir /path/evidence/probe-20261204/comparison \
  --binary /path/evidence/first-divergence/qwen36-trace-v16 \
  --prefix /path/evidence/first-divergence/prefix36.json \
  --arms cpu-ordinary,metal-ordinary --timeout 120
# add --numeric-trace only with a gated rebuild that emits C30E_STATE_NUMERIC

# Bounded resource-phase fixture (no model)
python3 c/tools/c30e_e1_resource_runner.py --run-id <id> \
  --evidence-dir /path/evidence/resource-phases \
  --cpu-mib 4 --map-mib 8 --elems 262144 --iters 4 --touch 0

# Numeric instrumentation fixture (no model)
python3 c/tools/c30e_e1_numeric_fixture_runner.py --run-id <id> \
  --evidence-dir /path/evidence/numeric-fixtures --n 8 --layers 0,1

# Reporting-only comparison of two numeric traces
python3 c/tools/c30e_e1_state_compare.py --cpu a.numeric --other b.numeric \
  --tolerance 0 --out report.json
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
(event, pos, layer, kind) or explicitly reports a missing pair. It changes no
tolerance and produces no pass/fail qualification verdict.
