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
here.** The 12-launch matrix in §4 is a **bounded initial campaign**, not
complete E1 coverage (§5).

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

`c/tools/c30e_e1_supervised_runner.py` (SHA-256
`020608d94eab2a34c94164f2bacde4c2bb29af39c7d73e0bfc4ad495c78cfc8b`)
reuses `c30e_e1_memory.py` and `c30e_e1_observation_profile.py`. It takes an
exact non-inherited environment, binds identity, runs one fresh private capture
with immediate storage preflight, monitors one owned process group and uses a
shared **campaign ledger** outside Git:

- `--campaign <private-dir>` is required. `campaign.json` records every arm's
  `run_id`, fresh evidence directory and status; `active.lock` is exclusive
  (`O_CREAT|O_EXCL`) so exactly one arm owns the campaign at a time.
- A duplicate run ID, reused evidence directory, active lock, or any prior
  `invalid`/`device_error` arm refuses before launch. A failed arm sets
  `aborted=true`, `failed_arm` and a reason, blocking **every** subsequent arm
  regardless of which fresh evidence directory it uses.
- Structural capture validity (`structural_capture_valid`) is reported
  **separately** from effective execution qualification
  (`effective_execution_qualified`). The capture validator still checks exact
  size, canonical order, duplicates, truncation, finiteness, distinct-file
  comparison and whole-file digest; it does not authenticate a backend.
- For `--mode target`, a fresh `execution_evidence` JSON must bind
  `binary_sha256`, `snapshot_sha256`, `run_id` and `capture_sha256`; it must pass
  `check_effective()` (registration, required dispatch paths, no prohibited
  paths), carry typed `completed`, `published`, `consumed`, `refusals` and
  `prohibited_paths`, `silent_fallback=false` and `device_errors=0`. A silent
  CPU fallback or absent completion/publication/consumer **cannot** qualify a
  positive Metal arm. A device error aborts the entire campaign even if the
  capture is structurally valid.

**Controls.** Model-free runner evidence:
`/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2/`
(15/15 checks), and campaign controls:
`/Users/creemac/colibri/c30e-e1-evidence/campaign-controls-20261208-v1/`
(8/8 checks: r1 valid, lock-holder refusal, r2 valid in a *different* fresh
directory, failing arm invalid with retained evidence, later arm refused,
digest unchanged, no survivors). Policy unit tests
`c/tests/test_c30e_e1_supervised_runner.py` (SHA-256
`b1f6d3b9…891c`) now have **6 tests OK**, including campaign abort, single-arm
ownership, silent-fallback/device-error rejection and the `margin > 2*B_logit`
rank rule. No target, model or service process was started.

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

## 4. Bounded initial ordinary campaign (12 launches, zero authorized)

**Bindings.** Snapshot:
`/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri`,
directory digest `8f9589d91d7b4f41f912d758436205b537055227a8c4ff38b8a2ee8c06774d18`,
`config.json` `264950fd…3016096`, `gguf.json` `f15935ce…36b327e0`. Prefix:
`/Users/creemac/colibri/c30e-e1-evidence/first-divergence/prefix36.json` (8
prompt ids, 38 full ids), SHA-256
`6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`. Shape:
40 layers; attention layers `[3,7,11,15,19,23,27,31,35,39]`; routed layers
`0..38`; `kv_heads=2`, `head_dim=256`, `kv_bytes=2`, `rec_cells=524288`,
`conv_cells=24576`, `vocab=248320`, `experts=256`, `topk=8`, `logit_rows=1`.

**Exact configuration per arm.** `OMP_NUM_THREADS=1`, `PPL=1`, `Q36_KV=f16`,
`COLI_LOOKUP=0`, `Q36_MTP=0`, `Q36_EXP_I8=0`, `COLI_METAL_IQ2_FUSE_GU=0`,
`COLI_PROMPT_CACHE=0`, `Q36_E1_ACCOUNTING=1`, `Q36_IQ2_VERBOSE=1`,
`COLI_METAL_RESSET=0`, `COLI_METAL_UNTRACKED=0`, `HOME=/nonexistent`,
`PATH=/usr/bin:/bin:/usr/sbin:/sbin`. CPU adds the four Metal IQ2 keys at `0`;
Metal sets them to `1`. `SNAP` is the bound snapshot; the only added keys are
`C30E_QUAL_CAPTURE` and `C30E_QUAL_END`. Engine argv is exactly
`[<hash-bound-binary>, 16, 4, <prefix.json>]`. No force/verify/override hook.

| Cell | End | S / rows | Records / bytes | Arms × repeats | Launches |
|---|---:|---:|---:|---:|---:|
| Cold prefill | 8 | 8 / 8 | 1008 / 67,065,024 | CPU + Metal × 2 | 4 |
| First ordinary decode | 9 | 1 / 1 | 502 / 67,055,860 | CPU + Metal × 2 | 4 |
| Later ordinary decode | 38 | 1 / 1 | 1662 / 67,677,620 | CPU + Metal × 2 | 4 |
| **Initial campaign total** | | | | | **12 model launches** |

The 12 corrected specs are outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v2/specs/`
(`index.json`, distinct fresh captures, second repeat wired to `--compare`,
fresh `execution/…json` destinations, `campaign_id`, Metal `qpack=true`). All
12 passed non-launching `validate_spec(..., "target")`. Each launch is only:

```sh
python3 c/tools/c30e_e1_supervised_runner.py \
  --spec /Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v2/specs/<spec>.json \
  --evidence-dir <fresh-private-dir-outside-checkout> \
  --campaign /Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v2/campaign \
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
4. Approve the [model-reference policy](C30E_E1_MODEL_REFERENCE_POLICY.md) and
   signed bounds (`margin > 2*B_logit`) before any target result.
5. Separately authorize the 12 bounded launches, the shared campaign ledger and
   supervised restoration with before/after hashes.
6. Decide controlled Metal verify disposition only when separately raised; the
   normal gate stays intact.

**Disposition: focused corrections and model-free controls complete; 12-launch
initial campaign only; E1 unqualified; no target load, service start, E2 or
C31. Stop for independent architectural review.**
