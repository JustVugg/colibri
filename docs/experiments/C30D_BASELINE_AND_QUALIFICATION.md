# C30d — baseline, instrumentation and qualification ledger

> **2026-12-02 correction:** `canonical.sh` is a convenience launcher, not the
> authority for this experiment or a restoration mechanism.  Do not correct or
> extend it for C30d.  The supervised procedure below preserves the actual
> service configuration, including its binary, environment and observer; the
> archived running engine had `Q36_EXEC_PROFILE=1`.  The supervised r2 run
> below executed the shutdown/restart itself and restored the original service
> afterwards; `canonical.sh` was not used and was left untouched.

Status: **instrumentation implemented, offline-qualified and runtime-qualified
(2026-12-02 r2).** No scheduling, worker-allocation, kernel or numerical
change. The live gateway/engine was restored after the supervised run.

This file keeps pre-change and post-change evidence explicitly separate. Do
not pool rows across the boundary.

## 1. Pre-change baseline (frozen before any edit)

Archive: `researchLogs/logs/c30d-baseline-20261201T065800Z/`

| artifact | contents |
|---|---|
| `qwen36.baseline` | running engine binary, sha256 `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` |
| `git-state.txt` | HEAD `4d8416f4`, branch `feature-IQ2_XXS`, dirty-file list |
| `hashes.txt` / `identity.txt` | source hashes, sizes, timestamps |
| `runtime-env.txt` | engine/gateway environment (`OMP_NUM_THREADS=6`, `KV_SLOTS=1`, `Q36_EXEC_PROFILE=1`, `Q36_MTP=0`, `COLI_TIMERS=1`, `SERVE=1`, `PILOT` unset) |
| `timings-requests.baseline.jsonl` | 1,858 requests; 132 carry `exec_*`; 484,804 completion tokens |
| `serve-agent.baseline.log` | engine stderr, 132 turns, `[timers]` windows |
| `observer-c30b-live/` | passive observer run for the same period |
| `instrumentation-state.txt` | pre-change include block and header hook sites |

Pre-change `exec_*` regions (sum over the 132 instrumented requests; body is
summed worker time, so it can exceed wall):

| region | requests | calls | wall s | body s |
|---|---:|---:|---:|---:|
| `pre_attn` | 132 | 162,350 | 3,423.562 | 18,027.070 |
| `dec_attn` | 132 | 241,600 | 1,291.272 | 6,047.410 |
| `pre_dn_conv` | 0 | 0 | 0 | 0 |
| `pre_dn_rec` | 0 | 0 | 0 | 0 |
| `dec_dn_rec` | 132 | 2,274,210 | 316.879 | 864.426 |
| `pre_moe` | 0 | 0 | 0 | 0 |
| `dec_moe_gu` | 132 | 966,400 | 899.565 | 3,309.673 |
| `dec_moe_down` | 132 | 966,400 | 496.651 | 2,078.161 |
| `dec_moe_matmul` | 0 | 0 | 0 | 0 |

So before C30d: verify/prefill MoE, DeltaNet prefill sub-phases and the decode
generic MoE fallback were invisible.

## 2. Root-cause correction

C30c attributed the missing `XPRE_MOE` region to include order alone. The
complete cause is architectural:

- `GQ_F8_ON` is defined only under `__AVX2__ && __FMA__ && __F16C__`
  (`c/ggml_quants.h:2817`). On this arm64 host that branch — and therefore the
  hook at `:3292` — is not compiled at all.
- Include order was a second, latent defect: `st.h` (and its
  `st_gguf.h → gguf.h → ggml_quants.h` chain) was reached before the hook
  declarations and `#define Q36_EXEC_MOE_HOOKS`. It is now fixed by moving both
  above `#include "st.h"`.

## 3. Post-change instrumentation

Source hashes at r2 qualification:

- `c/qwen36.c` `d16224b3d8f7c0c846c7993f67450ed400a3314c4ddb653adf514d330b462370`
- `c/ggml_quants.h` `0359b3380af82a823e0995f57f24941df9c10d3956276c1df4b08abe87ce0097`
- scratch engine `c/qwen36.c30d` `f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`
  (side binary; the running `c/qwen36` was never overwritten)
- previous r1 scratch engine `ad5550a200d54da9b8037229546d93efb1aff53c72c3cb4eb00e981908698e07`
  is preserved at `researchLogs/logs/c30d-runtime-20261202/capture/qwen36.c30d.r1`

Changes:

1. Hook declarations + define precede `st.h`.
2. `q36_exec_moe_enter(region)` selects the ledger region from the MoE caller
   (default `-1`). `q36_exec_moe_active()` requires profiling armed **and** a
   selected region, so dense `gq_matmul` (`qwen36.c:2548`) is never booked as
   MoE.
3. The architecture-independent row loops in `gq_matmul_act` (`o < O`) and
   `gq_matmul2_act` (`r < 2O`) now report per-thread body time. The row kernels
   and the static partition are identical to the plain loops.
4. Envelopes and expert-load subsets:

| region | role | owner |
|---|---|---|
| `verify_moe_whole` | speculative-verification MoE envelope (parent) | `moe_gq_run` |
| `verify_moe` | verify gate/up + down matmul loops (subset) | `gq_matmul*` |
| `verify_moe_hold` | verify expert hold/load (subset) | `moe_gq_run` |
| `pre_moe_whole` | prompt-prefill MoE envelope (parent) | `moe_gq_run` |
| `pre_moe` | prefill gate/up + down matmul loops (subset) | `gq_matmul*` |
| `pre_moe_hold` | prefill expert hold/load (subset) | `moe_gq_run` |
| `dec_moe_whole` | S==1 decode MoE envelope (parent) | `moe_gq_run` (single owner) |
| `dec_moe_gu`, `dec_moe_down` | decode matmul loops (subsets) | `moe_gq_decode` |
| `dec_moe_hold` | decode expert hold (subset) | `moe_gq_decode` |
| `dec_moe_matmul` | S==1 generic fallback when decode declines | `moe_gq_run` |

5. C15 SGEMM prompt-prefill attention is booked as `pre_attn_sgemm`. The
   engine owns only the call boundary, not Accelerate's internal thread pool,
   so the region records the engine-side wall with `team=1`, `workers=0`,
   `body=0` and `capacity=wall`. It does not invent a worker topology.
6. Attention now has one region per phase: `pre_attn` for prompt-prefill
   parallel/scalar paths, `pre_attn_sgemm` for prompt-prefill SGEMM,
   `verify_attn` for speculative-verification rows and `dec_attn` for S==1.
   The prompt/verify split uses `q36_prefill_active()`, the same exact signal
   as the MoE envelope selector, not a width heuristic.
7. DeltaNet recurrence now separates `dec_dn_rec` (S==1 rows) from
   `verify_dn_rec` (speculative-verify rows). A prompt block uses the batched
   path and books no per-row recurrence. Each ledger call is one DeltaNet
   layer processing one applicable row.
8. The region table grew from 16 to 19 entries; the enum, emit names and gate
   were updated together.

Attention and DeltaNet regions:

| region | role | owner |
|---|---|---|
| `pre_attn` | prompt-prefill attention, engine-parallel paths | `attention()` |
| `pre_attn_sgemm` | prompt-prefill attention, Accelerate SGEMM; serial ledger | `attention()` |
| `verify_attn` | speculative-verification attention | `attention()` |
| `dec_attn` | S==1 decode attention | `attention()` |
| `dec_dn_rec` | DeltaNet recurrence, decode rows (30 layers x rows) | `deltanet()` |
| `verify_dn_rec` | DeltaNet recurrence, verify rows (30 layers x rows) | `deltanet()` |

Verify is separated from prefill by the engine's own `g_q36_prefill_timing`
signal, which is set only around the prompt forward (`qwen36.c:10103-10109`),
not by a width heuristic. Only envelopes may enter a top-level wall sum;
parent + child must never be added.

## 4. Qualification

Offline gate: `researchLogs/logs/colibri-c12-workloads/c30d_preflight.py`

Result: **PASS, 42 offline checks** (2026-12-02 r2). It asserts, among others:

- define/declarations precede `st.h`;
- 19-region enum and emit-name order agree;
- three source hook sites (one x86 f8, two generic) and exactly two in
  arm64-preprocessed code, owned by `gq_matmul_act` / `gq_matmul2_act`;
- envelopes have a single owner and the S==1 fallback stays in the decode
  ledger;
- SGEMM prefill attention closes `pre_attn_sgemm` as a serial region;
- attention and DeltaNet select prefill, decode and verify regions from the
  engine's exact prefill signal;
- hooked and plain loops call the same row kernel (textually identical);
- a scratch build succeeds (only pre-existing `cblas_sgemm` deprecation
  warnings); `ggml_quants.h` also compiles without the hook define;
- model invariants hold: IQ2_XXS, 40 layers, 30 linear-attention (DeltaNet)
  layers, 10 full-attention layers, 256 experts, topk 8, moe_intermediate 512.

The runtime gate (`--jsonl`) is strict: a row that lacks prompt prefill,
ordinary decode, speculative verification, a mandatory region or key,
multi-thread worker accounting, the parent/subset ordering, the 4x
MoE/attention call relation (including SGEMM prefill), the DeltaNet 30-layer
relation, `exec_profile=1` or the decode ledger is a failure. It does not skip
an assertion because another mode is absent, and a partial run cannot pass.

### 4.1 Runtime qualification (2026-12-02 r2)

Evidence: `researchLogs/logs/c30d-runtime-r2-20261202/` (the earlier r1 run
remains archived at `researchLogs/logs/c30d-runtime-20261202/`). The supervised
driver used for r2 is archived beside the evidence as `run.sh`.

Smoke (single probe, side engine, `Q36_EXEC_PROFILE=1`):

- `exec_pre_attn_sgemm_calls=10`, `workers=0`, `team_min=team_max=1`,
  `capacity=wall`: prompt prefill attention is booked without claiming
  Accelerate's pool.
- `exec_verify_attn_calls=10` (1 verify forward), `exec_dec_attn_calls=50`
  (5 decode forwards).
- `exec_dec_dn_rec_calls=150` = 30 x 5 decode forwards;
  `exec_verify_dn_rec_calls=60` = 30 x 2 verify rows.
- MoE forward-layer calls 80, attention forward-layer calls 20, 4x relation
  true.

Full six-request workload, OFF then ON, independent empty prompt caches:

- gate: **PASS (57 total checks: 42 offline + 15 runtime, 0 failures)**;
  6 rows, 6 instrumented,
  5 complete requests (prefill 6 / decode 6 / verify 5), worst over-account
  0.0.
- comparison: **6 requests, outputs IDENTICAL**.
- every row satisfies `MoE = 4 x (pre_attn + pre_attn_sgemm + verify_attn)`.
- every decode row satisfies `dec_dn_rec_calls = 30 x decode forwards`;
  every verify row has `verify_dn_rec_calls` a multiple of 30.
- overhead is a single-sample A/B, not a confidence interval. This run was
  noisier than r1 (pattern decode tps 12.290 -> 10.384, natural 10.598 ->
  10.894); the instrumentation adds only per-call clock reads and the
  per-attention-layer SGEMM boundary.

The accounting report now keeps the phases separate:

- prompt `prefill_moe_s` is the engine's prompt-forward timer. It excludes the
  speculative verify, which accumulates after the prompt snapshot. Adding the
  verify envelope to a prompt ratio is a phase-boundary error and produced the
  spurious ~188% in r1.
- prompt MoE envelope is compared only with `prefill_moe_s`; verify attention,
  DeltaNet recurrence and MoE envelope are reported as absolute verify times.
- decode coverage uses `dec_attn + dec_dn_rec + dec_moe_whole`; it no longer
  includes verify rows in `dec_dn_rec`.

Correctness argument (no mathematical change):

- the hooked branch executes the same `gq_row_all` calls per row, in the same
  order; each output row depends only on its own row, so thread assignment
  cannot change bits;
- the new code only reads clocks and sets a region selector;
- no kernel, type, accumulation order or buffer layout changed.

## 5. Supervised manual qualification (procedure; executed 2026-12-02 r2)

This procedure was executed by the supervised r2 run; it is kept as the
reproduction recipe.  Start the service the usual way and set only these two
overrides in its environment; keep the rest of the configuration
(`OMP_NUM_THREADS=6`, `Q36_MTP=0`, `COLI_TIMERS=1`, `KV_SLOTS=1`,
`SERVE=1`, `SERVE_BATCH=1`, `NGEN=80000`, `SNAP=…`, prompt/pcache logs) as it
is.  Do not modify `canonical.sh` for this.

1. **Offline gate (no restart).**
   `python3 researchLogs/logs/colibri-c12-workloads/c30d_preflight.py`
   must print `PASS (42 checks)`.

2. **OFF phase.**  Stop the service normally.  Start it with the side engine
   and profiling off, writing a fresh timings file:
   `COLI_ENGINE="$PWD/c/qwen36.c30d"`, `Q36_EXEC_PROFILE=0`,
   `COLI_LOG_TIMINGS=<off>.jsonl`.  Then run the deterministic workload:
   `python3 researchLogs/logs/colibri-c12-workloads/c30d_workload.py
   --phase=off --out-dir=<off-dir> --api-key="$API_KEY"`.

3. **ON phase.**  Stop the gateway/engine.  Start again with the same
   configuration, `Q36_EXEC_PROFILE=1` and a fresh
   `COLI_LOG_TIMINGS=<on>.jsonl`.  Run the same workload with
   `--phase=on --out-dir=<on-dir>`.

4. **Strict runtime qualification.**
   `python3 researchLogs/logs/colibri-c12-workloads/c30d_preflight.py
   --jsonl <on>.jsonl` must print `PASS`.  It fails unless one request shows
   prompt prefill, ordinary decode and speculative verification, every
   mandatory region and telemetry key is present, the parallel worker
   accounting is multi-threaded, the hold/inner walls nest inside their
   envelopes, the 4x aggregate MoE/attention relation holds across the three
   attention phases, the DeltaNet 30-layer relation holds, and the decode
   ledger is complete.

5. **OFF/ON correctness and overhead.**
   `python3 researchLogs/logs/colibri-c12-workloads/c30d_compare.py
   --off <off-dir> --on <on-dir> --off-timings <off>.jsonl
   --on-timings <on>.jsonl --out <report>.json` must report `outputs
   identical`.  The overhead section is the measured A/B; keep these rows
   separate from the pre-change baseline.  Static estimate (INFERRED): the
   hooks are inert when `Q36_EXEC_PROFILE` is off, and when on the clock reads
   are per matmul call and per thread, not per row.

6. **Restore.**  Stop the side engine and restart the original service
   normally (`c/qwen36`, `Q36_EXEC_PROFILE=1`, original observer).  Archive
   `<off-dir>`, `<on-dir>`, both timings files and the report together, with
   the side binary sha and source hashes.

## 6. Related deliverable

`C30D_INDEPENDENT_TASK_CATALOGUE.md` extracts 70 mathematically independent
tasks currently executed sequentially, with prerequisites, earliest vs current
execution point, sequencing reason, concurrency potential, shared-resource
constraints and source/runtime evidence. It is a catalogue, not a redesign
proposal; no partitioning decision follows from the runtime qualification
passing.

## 7. C30e E1 candidate applicability review

C30d r2 remains accepted for its recorded side-engine scope; it is not an
E1-target qualification. The r2 source hash was
`d16224b3d8f7c0c846c7993f67450ed400a3314c4ddb653adf514d330b462370`, while the
v5 E1 candidate source is
`9f1bc003071cae1d2b29b6e018f2897a6bc95f1c4d849e9647cd012bc327f63d`. The r2
runtime used the side binary `c/qwen36.c30d` (SHA-256
`f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`) and
baseline executable `c/qwen36` (`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`), not the v5 gated CPU/Metal target binaries.

The reported 57 checks are **42 offline plus 15 runtime assertions**, not 57
runtime checks. The model-free E1 closeout control replays only the 15 runtime
assertions and the ON/OFF envelope reconciliation against the six retained
r2 rows; it does not rerun the offline checks, which include a scratch build.
The 19-region r2 ledger remains useful accounting evidence for that historical
side engine, but no current v5 target run emitted and reconciled that C30d
ledger. Applying it to the v5 binaries therefore remains pending.

The r2 side-engine shutdown and original-service restoration were verified
(`stopped=yes`, port free, `RESTORE_OK`); no cleanup failure is identified for
that run. The separate privacy obligation is failed/unqualified: the bounded
privacy control covers synthetic records only, retained request artifacts
contain raw prompt/completion data, and a process-verification artifact
contains a credential-bearing command line. Preserve the private originals
unchanged, do not reproduce the credential or request content, and rotate the
credential if it is still valid. No production emitted-value filter or
sanitized process-evidence path is established. No C30d rerun, rebuild, or
service start is authorized by this applicability review.

**Function/accounting applicability to the actual candidate.** Candidate
binding is function-level, not inferred solely from whole-source hash:

- the candidate source/build must contain the 19-region enum/name table,
  distinct prefill/decode/verify owners and no-double-count envelopes;
- the 42 offline checks may be rerun offline against candidate source and a
  scratch build, but source/build PASS alone is not runtime evidence;
- candidate-specific runtime requires positive prefill/decode/verify coverage,
  complete 19-region telemetry, worker accounting, 4x MoE/attention relations,
  30-layer DeltaNet relations and target stop/restore evidence;
- r2 output identity and overhead remain historical observations, not
  candidate qualification.

**Narrow privacy remedy for independent review.** Preserve every historical
private original unchanged. Future process evidence shall record canonical
argv fields and binary hashes without credential values or raw command strings.
Future request/completion evidence shall omit or irreversibly redact content;
synthetic credentials and synthetic prompt/completion text shall be used for
privacy controls. Acceptance requires proof that evidence contains no raw
secrets or request/completion content, private directories are owner-only,
and cleanup is verified. This is proposed only; no tooling or service startup
is authorized.
