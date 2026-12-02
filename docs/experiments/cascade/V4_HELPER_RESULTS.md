# Private V4 helper qualification: scoped pass

**12,967 deterministic CPU checks pass. Private prototype only; G5 HOLD.**

The private copy packages the two verbatim original functions in a shared
LAYER_RESIDENT-or-LAYER_GPU_HELPERS region. It does not edit the working
runtime, original failed cache, generated-labelled unit list, public/internal
headers, production target list, installed artifacts, weights or selectors.
Reviewable proposal: `V4-helper-private-candidate.patch` (including the actual
compiled fixture). It has **not** been applied to repository native source.

## Actual evidence

- Candidate resident preprocessing preserves the original external export set
  and both accessor token streams, including literal contents.
- Actual helper object `nm -g -P`:

  ```text
  __mingw_snprintf U
  coli_v4_layer_gpu T
  coli_v4_layer_gpu_set T
  strcmp U
  ```

  Exactly two project definitions, no project undefined symbol or five
  conflicting layer exports.
- One native helper harness: **12,967 checks**, original-body reference
  comparison plus independent precedence/first-match assertions. Nulls,
  missing/bare/weight names, duplicate tensors, first/middle/last positions,
  layer formatting, empty lists, NULL handles, pointer identity and complete
  GPU-array/non-target state are checked. No model/RNG/backend calls.
- Child Make stand-in compiler counts **[1,1,2,3]** across initial/no-change/
  header-change/flag-change commands. Fixture timestamps affect **only fake
  dependency-test files**, never the failed cache or real object admission.
  Parent request/link membership is checked statically once each; the parent
  link and resident object/engine build were not executed.
- All18 retained objects still match their original seals. Across original
  native inputs, only the intended private `.c` and two Makefiles differ.
  Private harness PE validates as x86-64.

## Preserved checker failure and bounded continuation

Original qualification stops after two successful preprocessing commands:
the line-only source checker calls `coli_load_fail` an extra external.
The header actually declares it `static inline` with attributes on the prior
line. Original `complete=false`, assertion and command/log hashes remain in
`V4-helper-qualification-results.json`; no result is overwritten.

`CASCADE-V4-HELPER-CONTINUE-002` is a separately frozen unused-stage
continuation: declaration-prefix classification excludes that actual static
definition (not a name whitelist), then **actual object nm** independently
qualifies exports. It reuses saved preprocessing with identity checks:
**zero preprocessing reruns** and no repeated native command.

Total commands across both receipts: two preprocess, three compile, one
helper-harness link/run, four stand-in Make invocations. Initial executor
1.42s plus continuation4.53s = **5.94s nonoverlapping executor wall**,
not calendar/development time; nested command durations are not added again.
These are correctness/engineering costs, not inference throughput gains.

## Scope and next decision

This is not native regression inventory execution credit, actual-model
correctness, full-link closure, G3 completion or G5. Nine original undefined
names remain separately listed in `V4-helper-summary.json`; the old failed
link/full configured regression and Python negatives are not waived.

Next: review the private two-accessor diff, then source-partition the nine
remaining dependencies before any new bounded test. No whole resident
addition, stubs, LTO/GC switch, backend disabling, full-suite retry or
actual-recipient API/tools/cancellation/default/rollback release.

Raw/negative receipt, continuation plan/result, summary, private patch and
`test_v4_helper_execution.py` retain the complete evidence boundary.

Successor [review/partition](V4_REVIEW_PARTITION.md) holds integration on
fixture/scratch-target wiring and resident-codegen gaps while retaining this
private helper proof. It freezes an unchanged-unit HEAD_CACHE object test;
it does not repeat this qualification or apply the patch.
