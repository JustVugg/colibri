# C30e E1 — ordinary target execution preparation (no target authorized)

**Status:** preparation and bounded model-free qualification only. The
[master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) remains the decision authority.
The accepted model-free qualification capture fixture PASS at `72ea960d` is
recorded in the master and [archived](#1-accepted-fixture-evidence). The
[ordinary handoff](C30E_E1_ORDINARY_READINESS.md) governs the initial scope:
pinned ordinary CPU and Metal-requested execution, independently qualified.
Controlled Metal speculation and dynamic backend alternation remain **deferred,
not qualified**; the normal speculation safety gate is preserved. **E1 remains
unqualified. No model load, inference-service start, E2 or C31 is authorized
here.** All 12 proposed specs in §4 pass non-launching validation. The initial
campaign does not cover the remaining E1 obligations in §5.

## 1. Accepted fixture evidence

Independent review accepted the bounded fixture PASS at
`72ea960de01acd0bc1fd00de901f1968a8c4142f`, scope-limited to the model-free
writer and offline validator. Complete evidence is preserved outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1/`
(`result.json`, `reconciliation.json`, `hashes.txt`, original stdout/memory logs,
both captures). Reconciliation passed all checks: 18 records / 580 bytes,
capture digest `6dba8fa72e54b41c038287c46e33971be3a2f114dc138d7d34867012f4488b6d`,
altered payload `6a8e3c5a9b3a26aa32cffffed03d3ab477b4b58405600cba43fb6f4880bcc2c5`,
admission 86% free / 0.00 MiB swap, no signals or survivors. The one-off
reproduction scripts are versioned in
[`c/tools/C30E_E1_PREP_HELPERS.md`](../../c/tools/C30E_E1_PREP_HELPERS.md).

## 2. Supervised runner — campaign protection and effective-execution binding

**Campaign.** `c/tools/c30e_e1_supervised_runner.py` acquires exclusive
`active.lock` before any ledger read or decision. The ledger binds the explicit
campaign ID, canonical directory and mode; target specs also bind the
canonical campaign directory. An unresolved `started` or
interrupted row, failed row, duplicate run ID, or reused evidence directory
refuses a later arm. The runner persists `started` before admission or launch
and atomically replaces and syncs the JSON ledger and verdict files. It records
the terminal verdict digest before releasing the lock. Unexpected exceptions
preserve the lock for independent reconciliation; clearing the lock alone
cannot advance an unresolved ledger. A normal failed arm records a terminal
abort and blocks all later arms.

**Execution evidence.** The runner directly launches the hash-pinned binary
under the exact environment and retains its exclusive combined process log
and memory trace in the fresh private arm directory. It enables the existing
`C30E_MEMORY_PHASES=1` markers and checks their PID and phase order against
the monitor's owned PID and phase observations. `c30e_e1_execution.py`
derives `execution.json` there after execution, binding the raw log and
trace digests, binary, snapshot, prefix, environment, campaign/run, PID and
capture digest. Target specs cannot supply an execution-evidence file.
Structural capture validity and effective execution are separate verdicts.

- The Metal path reconciles mapped registration, process-cumulative legacy IQ2
  and v2 accounting, and the typed expert-path counters. It requires positive
  IQ2 output consumption in each executed phase. Per phase,
  submitted = completed = published = consumed = legacy GPU row-dots; CPU
  totals, operation totals and eligible-matrix totals must also reconcile.
  Pending, unknown, discarded, injected or failed dispatches and eligible
  CPU fallback are disqualifying. The existing counters expose guard reasons
  such as type-ineligible and down-type; they do not independently attribute
  every command to a specific kernel or capture checkpoint.
- The CPU-only binary's existing log establishes CPU-only availability and
  f16 KV allocation; the runner checks its actual report schema, which has
  no v2 GPU trace. Prohibited paths are checked using the pinned build and
  exact environment, phase exclusions, and observable runtime markers.
  A device/queue error from the owned log requests a monitor stop and aborts
  the campaign; terminal v2 errors also fail the arm and campaign.

**Controls.** Retained model-free runner evidence:
`/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2/`
(15/15) and `campaign-controls-20261208-v1/` (8/8). Final unit evidence is at
`/Users/creemac/colibri/c30e-e1-evidence/focused-final-unit-btfcu716/`:
13/13 controls under the fixture gate (84% minimum free, 0 MiB swap
growth), including lock-before-read, identity mismatch, campaign-directory
substitution, atomic write failure, interruption, and parser rejection of
malformed or synthetic declarations. Live model-free control evidence is at
`/Users/creemac/colibri/c30e-e1-evidence/focused-controls-gzp2wjb0/`:
the retained capture fixture passed with its existing digest; the failing
control persisted an invalid verdict, and the later arm was refused. The
synthetic device-error log stopped its owned child with SIGTERM and no survivors.

## 3. Compile-gated diagnostic engine — reconciled provenance

Reused the valid retained build evidence at
`/Users/creemac/colibri/c30e-e1-evidence/gated-diagnostic-binding-20261208-v2/`;
**no rebuild was performed**. The earlier document quoted the pre-instrumentation
`92734fa5` digest for `c/qwen36.c`; the actual source hash bound into the
retained build (`result.json:source_sha256`) and the current checkout is
`9f1bc003071cae1d2b29b6e018f2897a6bc95f1c4d849e9647cd012bc327f63d`. The
documented value `2e70a50e…` was wrong and is corrected here.

The Metal build links `qwen36_qpack.o` and `qpack.o` with `-DQWEN36_QPACK`;
retained `nm -g` shows `_coli_qpack_open`, `_coli_qpack_affine_view`,
`_coli_metal_matmul_affine`, `_coli_metal_iq2_xxs_gemv` and
`_coli_metal_iq2_xxs_multi`. Therefore the Metal profile declares
`build_features.qpack=true` **with** `qpack_dispatch_prohibited=true` (linked,
not entered). The CPU gated build links no qpack object and declares
`qpack=false`. Generated specs now match the retained build, not an assumption.

| Artifact | SHA-256 |
|---|---|
| `c/qwen36.c` | `9f1bc003071cae1d2b29b6e018f2897a6bc95f1c4d849e9647cd012bc327f63d` |
| `c/c30e_e1_qual_capture.h` | `6b9e112d56c47f0e0631f2917b2e7829213955af007aa78cf0944014695a79d3` |
| `backend.o` | `87dc24af3fce8109dd05d2749cc2672d281e9e8309d1eae63deda5e4826c1101` |
| `qwen36_qpack.o` | `f9d450f16775bdac57933b935f05f06242da485709d0dc6a5c6284dc64fb6af9` |
| `qpack.o` | `523e9d436f6ca8088058f96f9e01bccc55cb0479b86c10c77609d3ff93e3b0c5` |
| `qwen36-gated-metal` | `c35d9ec07b2cac36aebd60ca8a2c28df84fdeb1981b397e3ac927efd07daefb5` |
| `qwen36-gated-cpu` | `301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281` |
| `qwen36-ordinary-check` | `cd7633534fd141f788019a71d701c2d141b57a6d1604445290b85efb7c6421d6` |

Frozen `c/qwen36` (`be461e0d…`) and `c/qwen36.c30d` (`f98b16a1…`) remain
unchanged; the non-gated binary ignored `C30E_QUAL_*` and created no capture.

## 4. Bounded initial ordinary campaign (12 proposed, zero authorized)

**Bindings.** Snapshot:
`/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri`,
directory digest `8f9589d91d7b4f41f912d758436205b537055227a8c4ff38b8a2ee8c06774d18`,
`config.json` `264950fd…3016096`, `gguf.json` `f15935ce…36b327e0`. Prefix:
`/Users/creemac/colibri/c30e-e1-evidence/first-divergence/prefix36.json` (8
prompt ids, 38 full ids), SHA-256
`6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`. Shape:
40 layers; attention layers `[3,7,11,15,19,23,27,31,35,39]`; routed layers
`0..39`; `kv_heads=2`, `head_dim=256`, `kv_bytes=2`, `rec_cells=524288`,
`conv_cells=24576`, `vocab=248320`, `experts=256`, `topk=8`, `logit_rows=1`.
Layer 39 uses CPU IQ2_S gate/up and still emits ordered route IDs and weights:
see `moe_ex()` in `c/qwen36.c` and the retained `cpu-ordinary.routes` in
`probe-20261204/comparison/` (1,480 rows across all 40 layers). The spec now
counts those records as required by the existing all-routed-layer contract.

**Exact configuration per arm.** `OMP_NUM_THREADS=1`, `PPL=1`, `Q36_KV=f16`,
`COLI_LOOKUP=0`, `Q36_MTP=0`, `Q36_EXP_I8=0`, `COLI_METAL_IQ2_FUSE_GU=0`,
`COLI_PROMPT_CACHE=0`, `Q36_E1_ACCOUNTING=1`, `Q36_IQ2_VERBOSE=1`,
`COLI_METAL_RESSET=0`, `COLI_METAL_UNTRACKED=0`, `HOME=/nonexistent`,
`PATH=/usr/bin:/bin:/usr/sbin:/sbin`. CPU adds the four Metal IQ2 keys at `0`;
Metal sets them to `1`. `SNAP` is the bound snapshot. The runner adds
`C30E_QUAL_CAPTURE`, `C30E_QUAL_END` and `C30E_MEMORY_PHASES=1`. Engine argv is exactly
`[<hash-bound-binary>, 16, 4, <prefix.json>]`. No force/verify/override hook.

| Cell | End | S / rows | Records / bytes | Arms × repeats | Launches |
|---|---:|---:|---:|---:|---:|
| Cold prefill | 8 | 8 / 8 | 1024 / 67,065,920 | CPU + Metal × 2 | 4 |
| First ordinary decode | 9 | 1 / 1 | 504 / 67,055,972 | CPU + Metal × 2 | 4 |
| Later ordinary decode | 37 | 1 / 1 | 1624 / 67,656,292 | CPU + Metal × 2 | 4 |
| **Initial campaign proposal** | | | | | **12 proposed; 12 reachable** |

The 12 specs and `index.json` are outside Git under
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v4/`.
End 37 replaces end 38 using the original frozen prefix: `tf_nll()` consumes
37 input IDs and scores the 38th as a label. Each capture selects one end
while the same teacher-forced process completes the full scoring run.
Effective execution evidence covers that run and its phases.
`validation.json` binds the 12 spec hashes and confirms the unchanged prefix,
profiles, repeat wiring and expected shapes. Validation passed without
launching any spec (2.95 s, minimum free 84%, zero swap growth; observation
and result files alongside it). Launch form, pending separate authorization:

```sh
python3 c/tools/c30e_e1_supervised_runner.py \
  --spec /Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v4/specs/<spec>.json \
  --evidence-dir <fresh-private-dir-outside-checkout> \
  --campaign /Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v4/campaign \
  --mode target --target-authorized
```

Target gate: free ≥40%, **absolute** swap ≤2600 MiB, no stale process, one model
at a time; stop free <20%, absolute swap >2900 MiB, runtime >120 s, missing
readings, device/queue error, coverage/correctness mismatch or uncertain
restoration. Any failed arm or device error aborts the shared campaign.

## 5. Coverage gaps — the 12 launches are not complete E1 coverage

| Gap | Required before an E1 coverage claim |
|---|---|
| Parallel prefill (`S>=64`) | Separate reviewed prefix/cell and capture shape; the initial matrix only has `S=8` prefill and `S=1` decode. Gathered D3 positive evidence must be bound there |
| Second independently selected prefix | Clear/near-margin prefix frozen by the verifier, not inferred from a trial Metal run |
| Matched logical reuse | `COLI_PROMPT_CACHE=0`/`PPL=1` reset state each process; a separately approved reuse procedure and cold/reuse pair is required |
| Upper-context checkpoint | Pre-declared context/prefix; for `end=192`, `rows=1` the size is 7,822 / 70,979,380 bytes (22,720 / 71,814,432 for a 192-row prefill), but no prefix supplies it |
| C30d obligations | Reuse of the 42 offline and 57 runtime r2 checks and the 19-region phase/envelope/no-double-count ledger is **subject to independent source/identity binding** on the actual candidate; actual emitted-value privacy, effective launch and cleanup still need review. A diagnostic replay is not a target pass |
| Controlled Metal verify | Already deferred; do not reopen here. Normal speculation refusal remains in force |

These are gaps, not passes. E1 remains unqualified until they are either covered
under separate authorization or explicitly dispositioned by independent review.

## 6. Exact remaining approval decisions

1. Appoint the independent verifier and bind every fixture, runner, campaign and
   build row to the final candidate, including the corrected `qwen36.c` and
   qpack linkage.
2. Approve the two pinned effective profiles and each proposed exclusion without
   waiving reachable shared safety.
3. Freeze or explicitly mark uncovered: parallel prefill `S>=64`, second prefix,
   reuse procedure, upper-context cell and the C30d evidence obligations.
4. Review the [completed upstream CPU reference collection](C30E_E1_MODEL_REFERENCE_POLICY.md#8-completed-llamacpp-reference-collection)
   and its [end-8 investigation](C30E_E1_MODEL_REFERENCE_POLICY.md#9-offline-investigation-of-the-end-8-disagreement).
   Reference repeatability is measured and byte-exact (`D_ref = 0`), but the
   aligned live-state export is still absent and no full-graph budget or
   numerical policy is signed. Sign those before any target result.
   Review the [proposed final native acceptance matrix](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md).
5. Separately authorize the 12-launch v4 list, shared campaign ledger and
   supervised restoration with before/after hashes.
6. Decide controlled Metal verify disposition only when separately raised; the
   normal gate stays intact.

**Disposition: focused corrections, model-free controls and the two-replay
reference collection are complete; the final native acceptance matrix is
proposed, not approved. E1 is unqualified and target execution remains
unauthorized. Stop for independent architectural review.**
