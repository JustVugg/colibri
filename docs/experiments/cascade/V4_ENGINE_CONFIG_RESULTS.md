# Private engine-config accessor: ownership and CPU qualification pass

**718 CPU checks pass; seven original names remain in the symbol union.
No integration/full-regression result; G5 HOLD.**

The frozen trial ran once in private sealed baseline/candidate copies.
Only the candidate `deepseek_v4.c` changed: its complete original
`coli_v4_engine_config` definition moved to a shared RUNTIME-or-helper region.
Headers, actual engine layout, unit metadata, all Makefiles, production lists
and selectors remain unchanged. Proposal:
`V4-engine-config-private-candidate.patch`—not applied to working native code.
The harness/reference stay in the private qualification directory.

## Actual qualification

- Original/candidate RUNTIME preprocessing preserves the external export set
  and accessor literal-bearing tokens. Helper preprocessing emits only the
  intended function, with full declaration-prefix static classification.
- **Both actual RUNTIME objects compile.** Project symbol names/kinds match;
  full defined-name sets and **all25 undefined names** also match.
  Each owner strongly defines the getter once. These control objects are
  inspected separately, never linked together or into the helper harness.
- Actual helper `nm -g -P`:

  ```text
  coli_v4_engine_config T 0
  ```

  No undefined symbols. No collision with retained, layer-helper or head-cache
  symbols; no backend dependency.
- One harness links helper + original-body reference + fixture only:
  **718 checks pass**. NULL returns NULL; distinct real engine structs return
  their exact config addresses, repeated calls preserve identity, mutation
  through the owning engine remains visible at that address, and complete
  engine-byte snapshots prove non-mutation around each candidate/reference
  call. Reference results also match independent pointer oracles.
- Actual engine size1,646,848 bytes; fixture heap4,940,544 bytes, below64MiB cap.
  No engine open/destroy, model, RNG or backend invocation.
- HEAD_CACHE/layer-helper artifacts were seal-checked and reused, not rebuilt
  or rerun. Original18 object seals and all other copied native inputs match.

Three preprocessing commands, five compilations, three nm inspections,
one private helper link/run; **10.49s executor wall** including admission/copy
work. All exits0, no timeout, owned jobs closed. No retry/continuation.
Nested command times are not added again; this is qualification cost, not
an inference throughput measurement.

## Remaining union and integration boundary

The union of original retained symbols plus qualified **helper/head objects**
(not the RUNTIME controls) now leaves:

```text
coli_v4_gpu_resident_first
coli_v4_hot_split_on
coli_v4_hybrid_enabled
coli_v4_indexer_compressed_values
g_v4_hyb_cpu_n
g_v4_hyb_gpu_n
g_v4_hyb_upload_n
```

This is measured symbol-union evidence, **not a full-link success**.
Six hybrid cached-selector/shared-counter names and the opaque indexer
accessor remain separate. Next: scope real shared hybrid state ownership,
feature branches and process-cache semantics before another bounded trial;
do not duplicate static state or guess indexer layout.

Layer-helper fixture/oracle-gate, shared scratch-target prerequisites and
layer-resident owner-codegen blockers remain open. This trial qualifies
RUNTIME accessor ownership only, not those earlier component gaps.
No repository-native integration, installation, full link/regression retry,
GPU work or native-regression inventory execution credit. Prior Python
negatives, partial G3, cross-model uncertainty and disabled actual-recipient
API/tools/cancellation/default/rollback remain. G5 HOLD.

Evidence: raw `V4-engine-config-qualification-results.json`, independently
sealed `V4-engine-config-summary.json`, source-only proposal and
`test_v4_engine_execution.py`.

Successor [hybrid selector/storage scope](V4_HYBRID_STATE_QUALIFICATION.md)
freezes a complete ownership/caching/branch trial without executing it.
This seven-name measured union remains current; earlier qualified artifacts
are to be reused, not rebuilt for the next phase.
