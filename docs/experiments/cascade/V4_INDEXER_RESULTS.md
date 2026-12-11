# INDEXER trial stopped: export-prediction HOLD preserved

**Compilation and nm exit0; frozen export oracle fails. COMPRESSOR not admitted.
No closed-union, link, integration or G5 credit.**

`CASCADE-V4-INDEXER-CLOSURE-001` ran exactly one unchanged INDEXER compilation
and one nm inspection in a new sealed copy:

- Compiler exit0, timeout=false,0.80s; nm exit0, timeout=false,0.03s.
- Executor wall2.75s including input/copy/admission work; nested durations
  are not added again. No command was retried.
- Actual **11 strong project exports**, including the required public
  `coli_v4_indexer_compressed_values`; the frozen prediction expected12.
- The sole missing prediction is `coli_v4_indexer_set_count`. It is inside
  the **same `COLI_VULKAN` block as reserve** (`deepseek_v4.c:5285–5304`).
  The plan excluded reserve but overlooked set_count. Original flags contain
  no Vulkan define, so its absence is consistent with the actual source.

The raw `complete=false`, assertion and exact commands/logs/object/depfile
hashes remain unchanged in `V4-indexer-closure-results.json`. This is a
prediction/gate failure, not an observed compiler or runtime failure.

## Read-only post-stop evaluation

`V4-indexer-closure-evaluation.json` checks saved nm/source/object bytes only.
It performs **zero further compiler/nm commands** and records:

- Both Vulkan-only definitions in their full source guard span.
- No retained/helper project export collision.
- Six measured INDEXER dependencies still uncovered by the sealed objects:
  compressor advance, bind_weights, create_with_options, destroy, reset, step.
- Those names fit the frozen COMPRESSOR source-export whitelist—but **S1
  failed before S2**, so this is not companion admission. No COMPRESSOR object
  exists and no companion compilation occurred.
- All copied original inputs and18 original object seals remain unchanged.

The previously qualified original union still has the indexer accessor alone.
The **unqualified candidate partial union** has the six compressor names.
Neither is an empty or successful full-link result; do not confuse these
different admission/symbol scopes.

## Stop and next decision

Stop honored:1 compile/1 nm,0 preprocess/link/native/GPU/full-regression,
no integration, layout/header/source repair, backend change or automatic
continuation. Prior negative evidence and snapshot/layout boundaries remain.

Next: use the recorded full guard span to review a corrected export oracle
and freeze a distinct cache-only/unused-stage continuation. Reuse this sealed
INDEXER object if identity gates match; **do not rebuild it or rerun nm** merely
to replace the failed receipt. No continuation is released by this evaluation.

All earlier helper wiring/resident-codegen/native-regression/Python/G3/model/
recipient gaps remain. G5 HOLD.

Successor [guard-corrected continuation](V4_INDEXER_CONTINUATION_RESULTS.md)
has a distinct frozen admission, reuses this INDEXER object/nm without replay,
and qualifies only the unused COMPRESSOR stage. This failed receipt and its
frozen twelve-export prediction remain unchanged.
