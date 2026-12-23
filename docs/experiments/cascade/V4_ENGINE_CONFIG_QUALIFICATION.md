# Engine-config accessor: scoped, frozen, not executed

**Eight original symbols still remain in the measured union. G5 HOLD.**

`CASCADE-V4-ENGINE-CONFIG-SCOPE-001` pins the actual original definition:

```c
const ColiDeepSeekV4Config *coli_v4_engine_config(const ColiV4Engine *engine) {
    return engine ? &engine->config : NULL;
}
```

RUNTIME owns this export. The complete `ColiV4Engine` layout and real config
field are in the unchanged `c/deepseek_v4_internal.h`; no duplicated layout,
stub, inline public API replacement or configuration copy is allowed.

## Frozen private trial

`CASCADE-V4-ENGINE-CONFIG-QUALIFICATION-001` is linked to the scope, original
closure, successful HEAD_CACHE object, qualified layer-helper evidence and
captured child-Make flag plan. No native source was edited and no native
command was executed in this freezing step.

Candidate only: move the **verbatim complete definition** into a shared
RUNTIME-or-ENGINE_CONFIG_HELPER region in a new private original-source copy.
RUNTIME must retain exactly one definition; helper mode emits only that
accessor. All headers, layouts, Makefiles, generated-labelled unit metadata,
production lists and selectors remain unchanged. The fixture/reference stay
under a private `qualification/` directory, not a new unregistered suite gate.
Do not compose or integrate the prior layer-helper patch.

Required qualification:

1. Allowed-source-diff/body and unchanged-input gates.
2. Original RUNTIME, candidate RUNTIME and candidate helper preprocessing,
   with declaration-prefix-aware static-header classification. Owner exports
   and literal-preserving accessor tokens must match.
3. **Actual original/candidate RUNTIME objects**: strong getter definition
   exactly once each; project definition names/kinds and undefined sets equal.
   This addresses the owner-codegen boundary rather than treating source
   inspection as an object result. Never co-link these control objects.
4. Helper object: exactly one strong project export, no undefined symbols,
   no collision with retained/layer-helper/head symbols.
5. Original-body reference namespace and one CPU-only harness. Use real
   heap-owned engine structs (64MiB cap), no engine open/destroy/model/backend.
   Check NULL, exact `&engine->config` pointer identity, distinct engines,
   repeated calls, visible config mutation and complete-engine byte
   non-mutation after every call. Link helper+reference, **not RUNTIME**.

Caps: one compiler at a time, three preprocessing commands, five compilation
commands (two owner controls, helper, reference, harness), three nm inspections,
one helper link/run;180s total, no automatic retry or continuation. Reuse
sealed HEAD_CACHE/layer-helper evidence instead of rebuilding those objects.
Any mismatch, process failure, timeout or drift stops with its negative receipt.

## Separate groups and review boundaries

Six hybrid-state names remain separate:
`coli_v4_hybrid_enabled`, `coli_v4_hot_split_on`, `coli_v4_gpu_resident_first`,
`g_v4_hyb_cpu_n`, `g_v4_hyb_gpu_n`, `g_v4_hyb_upload_n`.
Their cached environment decisions, auto setter, feature branches and unique
counter storage cannot be replaced by copied statics or dummy functions.

`coli_v4_indexer_compressed_values` remains a separate private-layout and
snapshot-alias problem; do not guess or expose the opaque layout for this
accessor trial. **Seven remaining names is conditional on future success**,
not a new measured result or actual full-link success.

Prior helper fixture/scratch wiring and resident-codegen blockers are not
repaired here. No Make integration, original failing link, full regression,
HEAD_CACHE I/O, model/G3/performance, API/tools/cancellation/default/rollback
or installation credit follows. Runtime/defaults stay NO_CHANGE; G5 HOLD.

Successor [private engine-config results](V4_ENGINE_CONFIG_RESULTS.md) passes
the frozen trial, including actual owner objects. The original plan remains
immutable; working native code and all Make integration remain untouched.
