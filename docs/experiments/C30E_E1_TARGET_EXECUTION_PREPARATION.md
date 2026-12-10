# C30e E1 — ordinary target preparation and v4/v5 campaign record

**Current ledger (2026-12-10):** V5 and the bounded P2 matrix are accepted in
their stated scopes; P2 execution is closed with no repetition authorized.
See the [consolidated ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md) and
[finite remaining proposal](C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md).
The records and procedures below remain historical, not renewed authority.
E1 remains unqualified.

**Historical v4/v5 status:** the original v4 campaign remains stopped after its **first attempted
arm failed monitoring; 11 were not launched**. Its unresolved ledger, lock and
partial evidence remain preserved and must never be resumed. By direct user
authorization, the fresh v5 campaign subsequently completed all 12 sequential
target launches with valid supervised verdicts and exact within-backend
repeatability. The v5 authorization is spent; no further launch is authorized.
The
[master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) remains the decision authority.
The accepted model-free qualification capture fixture PASS at `72ea960d` is
recorded in the master and [archived](#1-accepted-fixture-evidence). The
[ordinary handoff](C30E_E1_ORDINARY_READINESS.md) governs the initial scope:
pinned ordinary CPU and Metal-requested execution, independently qualified.
Controlled Metal speculation and dynamic backend alternation remain **deferred,
not qualified**; the normal speculation safety gate is preserved. **E1 remains
unqualified. No inference-service start, E2 or C31 is authorized.** All v5
specs passed non-launching validation; read-only binding and the v4 incident
are recorded below. Native evidence collection does not require cross-engine
numerical bounds, rank equality or aligned independent state; these remain
unresolved research, not passed. Native mathematical, structural and
continuation correctness and every safety gate remain mandatory.
The [consolidated acceptance ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md)
supersedes the generic remaining-procedure description below; it does not
authorize another launch.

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

## 4. Bounded initial ordinary campaign (12 authorized, stopped after first attempt)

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
| **Original finite campaign** | | | | | **12 authorized; 1 attempted, 0 valid, 11 not launched** |

The 12 specs and `index.json` are outside Git under
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v4/`.
End 37 replaces end 38 using the original frozen prefix: `tf_nll()` consumes
37 input IDs and scores the 38th as a label. Each capture selects one end
while the same teacher-forced process completes the full scoring run.
Effective execution evidence covers that run and its phases.
`validation.json` binds the 12 spec hashes and confirms the unchanged prefix,
profiles, repeat wiring and expected shapes. Validation passed without
launching any spec (2.95 s, minimum free 84%, zero swap growth; observation
and result files alongside it). Original launch form, **not reusable**:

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
restoration. Any failed arm or device error aborts the shared campaign. The
first CPU prefill attempt failed the monitor before a verdict (§7).

## 5. Coverage gaps — the 8 cold target launches and reuse procedure are not complete E1 coverage

| Gap | Required before an E1 coverage claim |
|---|---|
| Parallel prefill (`S>=64`) | Separate P2/cell/capture; 4 bounded arms (CPU/Metal ×2). Gathered D3 positive evidence must be bound there |
| Second independently selected prefix | One deterministic P2 of 193 IDs frozen by an independent verifier, with exact digest and no model-output selection. No clear/near-margin label is asserted |
| Matched logical reuse | Separate cold/warm supervisor/profile adaptation, 64/64 restore accounting and ownership evidence; not part of the cold end-192 cell |
| Upper-context checkpoint | Pre-declared P2/context; current validator shape for `end=192`, `rows=1`, `logit_rows=1` is 7,824 records / 70,979,492 bytes. It is bounded end-192 coverage, not maximum context. The proposed cold 4-arm cell uses no cache. |
| C30d obligations | The r2 gate comprises 42 offline plus 15 runtime assertions (57 total), with a retained 19-region phase/envelope/no-double-count ledger. Those results are bound to the historical source/side-engine, not the v5 candidate; production privacy remains unqualified. See the candidate applicability review in the final acceptance proposal |
| Controlled Metal verify | Already deferred; do not reopen here. Normal speculation refusal remains in force |

These are gaps, not passes. E1 remains unqualified until they are either covered
under separate authorization or explicitly dispositioned by independent review.

**2026-12-09 disposition.** The eight-cell gap is now separately authorized by
independent review and statically prepared (P2 bound, eight specs validated,
isolated D3 candidate built). This changes authority to prepare, not evidence:
no arm has launched, and final review of the actual target binaries is required
before any launch. The end-192 group additionally requires all four prefill
arms to settle valid first. The table above is historical v5 identity; the
candidate built from `8ae111e2` binds:

| Candidate (`target-candidate-20261209-d3-v1`) | SHA-256 |
|---|---:|
| `qwen36-gated-metal` | `329e2275ad5cccc3e16e9369757007de33bb6d2582ee44b4efc3fd2caae6e643` |
| `qwen36-gated-cpu` | `301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281` |

## 6. Exact remaining approval decisions

1. Appoint the independent verifier and bind every fixture, runner, campaign and
   build row to the final candidate, including the corrected `qwen36.c` and
   qpack linkage.
2. Approve the two pinned effective profiles and each proposed exclusion without
   waiving reachable shared safety.
3. Freeze P2 and independently authorize, if approved, four S=64 prefill arms
   and four cache-disabled cold end-192 arms. Keep cache reuse separate.
   Freeze or mark uncovered the C30d and privacy evidence obligations.
4. Review the [completed upstream CPU reference collection](C30E_E1_MODEL_REFERENCE_POLICY.md#8-completed-llamacpp-reference-collection)
    and its [end-8 investigation](C30E_E1_MODEL_REFERENCE_POLICY.md#9-offline-investigation-of-the-end-8-disagreement).
    Reference repeatability is exact (`D_ref = 0`); no full-graph bound or
    aligned independent state export is signed. These are **not** native
    launch prerequisites, strict same-ID is not an alternative gate and
    equivalence does not pass. See the [native matrix](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md).
5. Independently review the §7 interpreter/monitor failure and retained
    failed campaign lock. Any more target work requires **new** authorization,
    a compatible interpreter and fresh campaign/evidence paths. Supervised
    restoration with before/after hashes remains mandatory.
6. Decide controlled Metal verify disposition only when separately raised; the
   normal gate stays intact.

## 7. Read-only applicability and first-arm safety incident

Before launch, read-only binding passed **112 checks** on the v4 specs,
source/build manifest and transitive headers, retained binaries and objects,
execution parser and capture validator, snapshot/prefix, repeat wiring,
free storage (≥62.41 GiB), fresh output paths and admission (81% free, 0 MiB
swap). The capture directory was restricted to owner access. The source-backed
exclusion ledger and hashes are preserved outside Git in
`target-matrix-20261208-v4/offline-candidate-binding.json` (SHA-256
`ab73c4b846387189046614b0a6930468b9ffb7d73ab5ae2adfac2b0d6f34510f`).
Qpack/affine is linked but disabled by absent `QWEN36_QPACK`; layer-wide
fusion, GPU KV/down, spinner/residency/untracked, cache/int8, CUDA/Vulkan,
generic async, controlled verify and alternation are not claimed. **Shared**
backend init, queue, mapping/owner, admission, metadata, counter, retirement
and drain remain applicable. Gathered D3 and ordinary IQ2 remain required;
normal speculation refusal stays intact.

The one-off launcher selected Apple Python **3.9.6** by invoking `python3`
with only system directories on `PATH`. Its `os` lacks `waitid`. The runner
spawned the CPU end-8 child, then `c30e_e1_memory.py` raised `AttributeError`
before periodic observations or verified cleanup. The ledger retained one
unresolved `started` arm and `active.lock`; **no later arm ran**. Private
`incident-review.json` (SHA-256
`d0716dd2bdbd87298f2ea1b35df0134a5704e4729a1bc310e659ca2f5ed7f337`)
binds the process log, sparse memory trace, 0600 capture and later
process/host readings. Offline validation found the capture structurally
complete (1,024 records / 67,065,920 bytes), and the child later exited
without a current survivor. **Neither fact retroactively proves continuous
resource safety, verified cleanup or effective execution.** There is no
runner verdict or valid arm. Do not clear the lock, reuse the capture or
resume the campaign. No service or binary/config/observer replacement
occurred; any future restoration still needs supervision.

**Disposition: the reference is closed; candidate binding passed offline,
but the first target arm failed the mandatory monitoring/cleanup evidence
gate. E1 is unqualified. Stop for independent architectural review.**

## 8. Focused supervision repair and v5 prelaunch readiness (historical)

**2026-12-08; prelaunch record, superseded by §9.** Independent review accepted the
preceding incident disposition and requested a supervision-only repair.
Root cause: the v4 one-off launcher resolved `python3` through a restricted
`PATH` to Apple Python 3.9.6, which lacks `os.waitid`. The first model child
was already spawned when the monitor raised; the same unavailable API also
prevented its emergency cleanup path from running. The structurally complete
v4 capture cannot qualify. Its `started` row, `active.lock` and partial
private evidence remain untouched and must not be reused or cleared.

`c30e_e1_supervised_runner.py` now requires the **resolved** executable
`/opt/homebrew/Cellar/python@3.14/3.14.8_1/Frameworks/Python.framework/Versions/3.14/bin/python3.14`,
Python **3.14.8**, executable SHA-256
`1860df605473e659fb393abbec47ef75a187b07777c0acf4322b9a1a1f057a08`.
Target mode refuses a different executable/version/digest or missing Darwin
`waitid`, `P_PID`, `WEXITED`, `WNOHANG`, `WNOWAIT` before the engine can start.
A short **model-free** child proves two non-reaping `WNOWAIT` observations
of its exit followed by successful reaping; its still-owned group is killed
and reaped on probe failure. The monitor independently guards those
capabilities before spawn and directs unexpected post-spawn exceptions,
including a failing `waitid`, through owned-process-group TERM/KILL,
non-reaping leader checks, survivor inspection while the PID remains
anchored, and fail-closed reporting. Unverified cleanup leaves the campaign
locked/blocked. No PID/name-based broad cleanup, threshold change,
inference change, rebuild, reference replay or service startup was made.

Focused **model-free** qualification ran using that exact interpreter and
the CPU target-style non-inherited environment (fixture-only capture path)
under the existing fixture admission/stop gates. **21/21 tests passed**:
wrong interpreter and missing `waitid`/`WNOWAIT` refuse before spawning;
normal phases/samples/recovery work; low free, high swap, timeout, missing
measurement and unexpected sampler/`waitid` exceptions contain small owned
fixture processes. Existing ledger ownership, interruption, failed-arm
refusal, repeat comparison, accounting and campaign controls passed without
rerunning the broader previously accepted controls. The outer monitor
recorded exit 0, no stop or signal, 27 samples, minimum 79% free, zero
remaining owned children; an independent later group query found no
survivor (80% free, 0 MiB swap). Private result SHA-256:
`27a72e41b2af3f9b78945c6bea11f5a594aa1716cadc24f6e16be7d432b07b65`;
cleanup verification SHA-256:
`ff55d0b3dd57cf21ceeccd5511148dda530bc978c92e0d4ca04895932cffd0fb`
under `safety/supervision-interpreter-20261208-v3/`. This proves the
focused model-free paths, **not** native inference qualification or a
real-driver error.

Fresh private `target-matrix-20261208-v5/` contains **12 unlaunched**
specs (CPU/Metal × ends 8/9/37 × two repeats) and private empty capture/
arm directories. Its `campaign/` ledger/lock directory does **not** exist:
no v5 arm has been launched or authorized. Reused the accepted v4 112-check
candidate/binary/source/prefix binding; revalidated only changed supervision
source and interpreter behavior and the fresh spec identity, path,
storage and repeat wiring: **60/60 checks pass**. Original diagnostic
binaries, model, prefix, effective inference profiles, checkpoints and
capture shapes are unchanged. The preliminary offline report recorded and
corrected a comparison-script artifact (`compare` is absent, not `null`,
on first repeats); no spec or model was launched as a result. Final private
`readiness.json` SHA-256:
`d7175229774c95f2ea78691d453e60bc30d05b64592e12bddd275cca1ec6e89c`.
The old v4 ledger/lock/partial evidence hashes match their pre-repair
record. Any future launch requires **separate independent review and fresh
target authorization**, the exact absolute interpreter, unchanged target
gates and one-model-at-a-time fail-closed campaign procedure. At that prelaunch
point, any launch required separate review and fresh authorization. The direct
authorization and completed v5 result are recorded in §9; no further launch is
authorized. **E1 remains unqualified.**

## 9. Authorized v5 target campaign — complete, not final qualification

**Authorization and result (2026-12-08).** Following the focused supervision
correction at `efc6ed0070d3dfcf2b9248a0ca99e560d6658e17`, direct user
authorization covered the 12 fresh v5 targets: CPU and Metal at checkpoint
ends 8, 9 and 37, with two independent repeats per configuration. They ran
sequentially, one model process at a time, using the pinned Python 3.14.8
executable and hash, the corrected supervised runner, retained diagnostic
binaries, frozen model/prefix and unchanged inference profiles. No rebuild,
reference replay, service start, inference change or additional workload cell
was made.

All **12/12 arms are valid** in the shared v5 campaign ledger; none failed or
was interrupted. Every capture has complete canonical coverage: end 8,
1,024 records / 67,065,920 bytes; end 9, 504 / 67,055,972; end 37, 1,624 /
67,656,292. All six within-backend repeat pairs are whole-file SHA-256 exact,
including logical f16 K/V, every DeltaNet recurrent and convolution cell,
ordered routing IDs/weights, committed IDs, metadata and raw logits. Capture
hashes, arm verdicts, effective-execution reports and all per-arm resource and
cleanup measurements are reconciled in
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v5/campaign-reconciliation.json`
(SHA-256 `505e85fc2bf1003629b7c071ea14d546f912619767fdf3dab908b7f2ee574c4d`).
That report and the complete arm evidence remain outside Git.

Fresh pre-campaign admission was 81% free with 0 MiB swap and no stale
experimental process. Per-arm monitoring recorded minimum free memory of 23%
(above the 20% stop threshold), maximum absolute swap of 263.8125 MiB (below
the 2,900 MiB stop threshold), no timeout, missing measurement, device/queue
error or campaign stop. All 12 owned process groups exited cleanly without
signals or survivors; final host admission recovered to 71% free and 13.25 MiB
swap. The old v4 ledger, lock and six partial-evidence artifacts still match
their recorded hashes.

Metal execution is demonstrated for these cells, not inferred from a request
flag: all six arms report mapped registration, positive eligible dispatch and
per-phase submitted = completed = published = consumed counts, with no pending,
discarded, injected, errored or eligible CPU-fallback work. CPU-only execution
and f16 KV allocation are likewise recorded. CPU and Metal top-1 IDs match at
the three observed checkpoints (16, 471 and 198); full-logit, route and state
differences are retained as **diagnostic cross-engine observations only**,
not qualification failures or evidence of equivalence.

**Disposition and smallest remaining procedure.** This is a successful,
bounded initial native campaign, not final E1 qualification. The captures
establish structure and exact within-backend repeatability, but do not by
themselves establish mathematical state correctness, valid state continuation
or reuse, or complete E1 coverage. Stop for independent review. The offline
review and finite conditional matrix in §10 refine the remaining procedure:

1. Reconcile the retained v5 captures against the existing selected-operation
   oracle and perform native mathematical, structural and continuation checks
   over the captured logical state; do not rerun these 12 arms.
2. Separately review and authorize only the additional cells needed for
   parallel prefill (`S>=64`, with positive gathered D3 evidence), a second
   independently selected prefix, matched cold/reuse state continuation, and
   an upper-context checkpoint. These are uncovered, not implicit passes.
3. Bind the existing C30d r2 evidence (42 offline checks, 15 runtime
   assertions; 57 total gate checks; and the 19-region
   phase/envelope/no-double-count ledger) to the actual
   candidate; review applicable emitted-value privacy, effective launch and
   cleanup. Reuse accepted checks unless identity binding shows a concrete
   gap; do not broaden this into a new tooling or workload campaign.
4. Have the independent reviewer disposition every remaining applicable and
   uncovered row before issuing an E1 verdict. No E2, C31, service startup,
   controlled Metal verify or alternation is authorized by this result.

## 10. Offline review and conditional closure matrix

The v5 evidence was revalidated offline against its arm manifests and the
accepted reconciliation: 12/12 captures are structurally complete, all six
same-backend repeat pairs are exact, and each backend's first eight logical
K/V positions match byte-for-byte across ends 8, 9 and 37. The matched K/V
prefix proves cross-checkpoint consistency only; it does not prove correct
K/V values or DeltaNet recurrence mathematics. The retained operation oracle
is limited to its actual layer-0 IQ2 input frames, not all v5 logits or full
live state.

The C30d r2 gate's 57 total checks are 42 offline plus 15 runtime assertions.
The retained 19-region ledger, six-request ON/OFF accounting, and verified
historical stop/restore remain reusable for that side-engine run only. Its
recorded `c/qwen36.c` hash is
`d16224b3d8f7c0c846c7993f67450ed400a3314c4ddb653adf514d330b462370`; the v5
candidate source is
`9f1bc003071cae1d2b29b6e018f2897a6bc95f1c4d849e9647cd012bc327f63d`. The
offline review identified no new target failure, but C30d applicability,
production privacy and the independent prefix remain open. See §6 of the
[consolidated acceptance ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md)
for the complete obligation matrix, the proposed 8 cold target launches and
separate cache-reuse procedure. P2 remains unfrozen and no launch is
authorized. No model launch, reference replay, service start,
rebuild, or tooling change was made; v4 evidence remains untouched.
