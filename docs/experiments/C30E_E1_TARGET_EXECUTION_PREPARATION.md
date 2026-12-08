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
here.**

## 1. Accepted fixture evidence

Independent review accepted the bounded fixture PASS at
`72ea960de01acd0bc1fd00de901f1968a8c4142f`, scope-limited to the model-free
writer and offline validator. Complete evidence is preserved outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1/`
(`result.json`, `reconciliation.json`, `hashes.txt`, original stdout/memory logs,
both captures). Reconciliation of the reconstructed manifest against the
original logs and file hashes passed all checks: 18 records / 580 bytes,
capture digest `6dba8fa72e54b41c038287c46e33971be3a2f114dc138d7d34867012f4488b6d`,
altered payload `6a8e3c5a9b3a26aa32cffffed03d3ab477b4b58405600cba43fb6f4880bcc2c5`,
admission 86% free / 0.00 MiB swap, 16/16 checks true, no signals or survivors.
The one-off scripts used to produce and reconcile these private records are
retained in [`c/tools/C30E_E1_PREP_HELPERS.md`](../../c/tools/C30E_E1_PREP_HELPERS.md)
so they are versioned with the rest of the E1 preparation.

## 2. Supervised clean-environment runner — qualified with model-free controls

`c/tools/c30e_e1_supervised_runner.py` (SHA-256
`ba1e31a8969ee5d9ea71659b29cccef6f797f4bca43a2e13620adc0e35913e9f`) was added. It reuses
`c/tools/c30e_e1_memory.py` and `c/tools/c30e_e1_observation_profile.py`, takes an
exact non-inherited environment, binds binary/snapshot/prefix/capture identities,
runs a fresh private capture with immediate storage preflight, monitors one owned
process group, and writes `abort.json` on any failure so no later arm can start
in that evidence directory. Target mode requires a separate
`--target-authorized` decision; control mode is model-free.

Bounded controls (evidence:
`/Users/creemac/colibri/c30e-e1-evidence/runner-qualification-20261208-v2/`):

| Control | Result |
|---|---|
| Pure policy unit tests (`c/tests/test_c30e_e1_supervised_runner.py`) | 3 tests `OK`: exact fixture/target admission and stop boundaries; missing readings fail closed; no threshold relaxed |
| Positive model-free arm | exit 0, stop `None`, 18/580-byte capture, digest identical to accepted fixture, preflight `storage_admissible`, exact 21-key env, no signals/children/stale process |
| Pre-existing capture path | refused before launch (`capture path must be fresh`); no arm log or monitored process |
| Failing model-free command | exit 1, capture missing → `abort.json`; subsequent arm in same directory refused; owned group cleanup verified |
| `--mode target` without authorization | argparse refusal before directory creation or launch |

All 15 runner qualification checks passed. No target, model or service process
was started.

## 3. Compile-gated diagnostic engine — built and bound

Built with the preserved master build flags under fixture admission (86% free,
0.00 MiB swap, no stale process) and the existing 180 s build-step threshold;
the 30 s fixture-run threshold was **not** relaxed. Each build step was executed
through `run_monitored` (0.5 s samples, 256 MiB growth stop). Evidence:
`/Users/creemac/colibri/c30e-e1-evidence/gated-diagnostic-binding-20261208-v2/`
(`result.json` with full commands, compiler versions, dep files, source hashes,
object/binary hashes, `otool -L` and symbol tables). A first attempt
(`...-v1`) failed at link because of a wrong object filename and was retained
unchanged; `...-v2` is the valid build.

| Artifact | SHA-256 |
|---|---|
| `c/qwen36.c` | `2e70a50e6d6a2fb9a1b651b9e03fd68e234b8727bb1a0c3e981886a94fd0f49e` |
| `c/c30e_e1_qual_capture.h` | `6b9e112d56c47f0e0631f2917b2e7829213955af007aa78cf0944014695a79d3` |
| `backend.o` | `87dc24af3fce8109dd05d2749cc2672d281e9e8309d1eae63deda5e4826c1101` |
| `qwen36_qpack.o` | `f9d450f16775bdac57933b935f05f06242da485709d0dc6a5c6284dc64fb6af9` |
| `qpack.o` | `523e9d436f6ca8088058f96f9e01bccc55cb0479b86c10c77609d3ff93e3b0c5` |
| `qwen36-gated-metal` | `c35d9ec07b2cac36aebd60ca8a2c28df84fdeb1981b397e3ac927efd07daefb5` |
| `qwen36-gated-cpu` | `301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281` |
| `qwen36-ordinary-check` | `cd7633534fd141f788019a71d701c2d141b57a6d1604445290b85efb7c6421d6` |

Checks passed: all six steps exit 0 / no stop, ≤180 s and swap growth 0 MiB;
source hashes unchanged; frozen `c/qwen36` remains
`be461e0d…` and `c/qwen36.c30d` remains `f98b16a1…`; Metal gated binary has
`_coli_metal_iq2_xxs_gemv` and `_coli_metal_iq2_xxs_multi`, CPU gated binary has
no Metal IQ2 symbols; a model-free launch of the **non-gated** ordinary binary
with `C30E_QUAL_*` set printed only launcher help, created no capture and
produced no `C30E_FIRST_DIVERGENCE` trace. No model was loaded.

## 4. Finite ordinary target matrix (proposed, zero launches authorized)

**Bindings.** Snapshot:
`/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri`,
directory digest `8f9589d91d7b4f41f912d758436205b537055227a8c4ff38b8a2ee8c06774d18`,
`config.json` `264950fd…3016096`, `gguf.json` `f15935ce…36b327e0`. Prefix:
`/Users/creemac/colibri/c30e-e1-evidence/first-divergence/prefix36.json` (8
prompt ids, 38 full ids), SHA-256
`6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`. Shape: 40 layers; attention layers
`[3,7,11,15,19,23,27,31,35,39]`; routed layers `0..38`; `kv_heads=2`,
`head_dim=256`, `kv_bytes=2`, `rec_cells=524288`, `conv_cells=24576`,
`vocab=248320`, `experts=256`, `topk=8`, `logit_rows=1`.

**Exact configuration per arm.** `OMP_NUM_THREADS=1`, `PPL=1`, `Q36_KV=f16`,
`COLI_LOOKUP=0`, `Q36_MTP=0`, `Q36_EXP_I8=0`, `COLI_METAL_IQ2_FUSE_GU=0`,
`COLI_PROMPT_CACHE=0`, `Q36_E1_ACCOUNTING=1`, `Q36_IQ2_VERBOSE=1`,
`COLI_METAL_RESSET=0`, `COLI_METAL_UNTRACKED=0`, `HOME=/nonexistent`,
`PATH=/usr/bin:/bin:/usr/sbin:/sbin`. CPU arm adds
`COLI_METAL_IQ2_XXS=0`, `COLI_METAL_IQ2_ZC_REG=0`, `Q36_GQ_ZC=0`,
`COLI_METAL_IQ2_XXS_BATCH=0`; Metal arm sets all four to `1`. `SNAP` is the
bound snapshot; the only added keys are `C30E_QUAL_CAPTURE` (fresh absolute
private path) and `C30E_QUAL_END` (checkpoint). Engine argv is exactly
`[<hash-bound-binary>, 16, 4, <prefix.json>]`. No force/verify/override hook.

| Cell | End (exclusive) | Forward S / rows | Record / byte expectation | Arms × repeats | Launches |
|---|---:|---:|---:|---:|---:|
| Cold prefill | 8 | 8 / 8 | 1008 / 67,065,024 | CPU + Metal × 2 | 4 |
| First ordinary decode | 9 | 1 / 1 | 502 / 67,055,860 | CPU + Metal × 2 | 4 |
| Later ordinary decode | 38 | 1 / 1 | 1662 / 67,677,620 | CPU + Metal × 2 | 4 |
| **Total defined** | | | | | **12 model launches** |

The 12 fully filled specs are generated outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v1/specs/`
with `index.json`, distinct fresh capture paths under `captures/` and the
second repeat wired to `--compare` the first. Each is executed only as:

```sh
python3 c/tools/c30e_e1_supervised_runner.py \
  --spec /Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v1/specs/<spec>.json \
  --evidence-dir <fresh-private-dir-outside-checkout> \
  --mode target --target-authorized
```

All 12 specs passed non-launching `validate_spec(..., "target")`. Storage
preflight is repeated immediately before each arm (capture bytes + 256 MiB).
Target resource gate: admission free ≥40%, **absolute** swap ≤2600 MiB, no stale
process, one model at a time; stop free <20%, absolute swap >2900 MiB, runtime
>120 s, missing readings, device/queue error, coverage/correctness mismatch or
uncertain restoration. Abort blocks all remaining arms; partial evidence is
retained but never called a pass. No current launch is authorized.

**Uncovered cells (zero launches, require separate decisions).** (a) A second
independently chosen prefix (clear/near-margin) is not frozen; adding it would
add 12 launches. (b) Matched logical-reuse continuation cannot run under
`COLI_PROMPT_CACHE=0`/`PPL=1`, which resets state each process; it needs a
separately approved reuse procedure. (c) Upper-context checkpoint is not frozen;
for `end=192`, `rows=1` the expectation is 7,822 records / 70,979,380 bytes (or
22,720 / 71,814,432 for a 192-row prefill), but no prefix supplies it. These
are gaps, not passes.

## 5. Exact remaining approval decisions

1. Appoint the independent verifier/evidence authority and bind every row of the
   fixture, runner and gated-build evidence to the final candidate.
2. Approve the two pinned effective profiles and each proposed exclusion
   (layer-wide fusion, D5 down, GPU KV, qpack/affine, generic async/GLM,
   variants), without waiving shared safety.
3. Freeze the second prefix, reuse procedure and upper-context cell, or
   explicitly record them uncovered.
4. Approve the [independent model-reference and numerical acceptance
   policy](C30E_E1_MODEL_REFERENCE_POLICY.md) **before** any target result;
   no nonzero model tolerance exists yet.
5. Separately authorize the 12 finite launches and the supervised restoration
   procedure, with before/after identity hashes.
6. Decide controlled Metal verify disposition; normal speculation refusal stays
   in force and is not bypassed by this preparation.

**Disposition: preparation complete for the bounded controls; E1 unqualified;
no target load, service start, E2 or C31. Stop for independent architectural
review.**
