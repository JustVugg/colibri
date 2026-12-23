# V4 symbol closure: measured boundary and frozen link test

**G5 HOLD. No repair, compilation, link, native test or GPU job executed.**

`CASCADE-V4-SYMBOL-CLOSURE-001` reads all18 original link objects using
the pinned MinGW `nm -g -P`. Their definition/undefined sets, object hashes,
tool identity and source seals are in `V4-symbol-closure-analysis.json`.
The union leaves exactly the same11 project names as the stopped build.
System/library undefined names are retained separately, not assumed resolved.
The analysis takes0.64s; it is not an inference measurement or gain.

## Transitive frontier is not compiled closure

The corrected five direct providers are only the first source-reference round:

1. BLOCK_HYBRID, HEAD_CACHE, INDEXER, LAYER_RESIDENT, RUNTIME.
2. ATTENTION, ATTENTION_BATCH, COMPRESSOR, expert_store_registry.
3. EXPERT_STORE_AUTO.

This is a **conservative lexical source frontier**, not preprocessed code or
the missing objects' actual symbol tables. There are57 unmapped/header-local/
inactive identifiers. The source scan also finds potential duplicate exports
with retained `COLI_V4_UNIT_LAYER.o`: `coli_v4_layer_data`,
`coli_v4_layer_plan`, `coli_v4_layer_validate` in LAYER_RESIDENT.
Thus neither “add five units” nor “compile every frontier unit” is admitted.
No transitive closure or successful repair is claimed.

The original and corrected manual audits remain intact. Tests reject
indented-call false definitions, preserve unresolved identifiers across graph
rounds, detect ambiguous providers, and independently recompute the source
frontier and cached-object union.

## Frozen conditional matched test

`V4-matched-link-plan.json` (`CASCADE-V4-MATCHED-LINK-001`) pins the analysis,
original compiler/command,18 existing objects and native source/header inputs.
It is **FROZEN_CONDITIONAL_NOT_EXECUTED**, with source admission HOLD:

1. Preprocess only the10 frozen frontier units using exact original flags and
   macros. Resolve inactive branches, header-local references and duplicate
   variant providers before any compilation. Ambiguity stops admission.
2. In a new private directory, compile the test source once for both arms;
   compile only an admitted subset of the frozen providers. Require exact
   `nm` project-symbol closure and no duplicate strong definitions.
   Dependencies outside the frozen list, failure, timeout or drift mean HOLD,
   not automatic augmentation/retry.
3. A: original objects and identical test object must reproduce the same11
   project undefined names. B: only admitted provider objects are added;
   require successful link, valid x86-64 PE and owned-job retirement.
   Keep compiler/precision/LTO=0/link flags identical; output paths differ.

Caps: one compiler at a time,10 preprocessing commands/60s total,
at most11 compilations/600s total, two links/60s each,810s overall,
zero retries/native executions/GPU jobs. These are caps, not consumed costs.
Original failed cache, installed artifacts, models and Dory stay untouched.

NO_CHANGE currently wins over a blind additive repair. LTO/GC changes,
backend disabling, stubs and full-regression retries are rejected alternatives.
Only a matched A failure/B successful link could support a narrow dependency
repair proposal; it would still not establish runtime correctness or G5.

## Live alignment and next decision

Live Dory procedure, queue and evidence-interface documents were read/sealed.
Reuse `ADAPTIVE_TRANSFER_DOE` and G0–G5; no external CALR/AST compliance,
assurance streak or performance credit. Dory roadmap remains paused/no queued
experimental work; this Cascade CPU evidence does not release Dory discovery.

Next cheapest discriminator: exact-configuration preprocessing of the
potentially conflicting LAYER_RESIDENT provider. If the duplicate exports
survive, stop the frozen additive test before compilation and propose a
separately scoped helper-unit/link-wiring design instead of paying for10 units.
Original Python Make/Vulkan negatives, native execution and actual-recipient
HTTP/tools/cancellation/default/rollback remain open.

Successor discriminator completed: [resident-provider preprocessing](V4_RESIDENT_PREPROCESS.md).
Five layer conflicts survive, not the three lexical candidates. The strict
expectation HOLD remains recorded. Frozen additive plan stops before any
compilation/link; only a narrow two-accessor helper design is scoped.
