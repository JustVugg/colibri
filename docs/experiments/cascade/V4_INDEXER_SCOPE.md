# Real indexer layouts and bounded unchanged-unit closure plan

**One original project symbol remains measured unresolved. No native command
or integration in this step. G5 HOLD.**

## Actual source, not guessed layout

`COLI_V4_UNIT_INDEXER` defines a private ten-field
`struct ColiDeepSeekV4Indexer` at `c/deepseek_v4.c:4448`.
The snapshot unit defines a **seven-field** version at8603.
Its common prefix ends at `float *compressed`; only the live definition adds:

```c
void *scratch_buf;
size_t scratch_cap;
char in_use;
```

Both return bodies read `state->compressed`, but snapshot defines
`coli_v4_indexer_compressed_values` as `snapshot_copy_indexer_values` until its
later `#undef`. Eight snapshot aliases and both complete definitions are
pinned in `V4-indexer-scope.json`.

**Common prefix is not a C-type/ABI equivalence proof.** No sizes, alignment,
offsets, runtime failure or live/snapshot interoperability were measured.
Do not merge the layouts, expose a guessed struct, repurpose the snapshot
symbol or make a dummy accessor to satisfy a link. Existing snapshot/layout
behavior is outside this closure probe and must not be silently “repaired.”

## Selected smallest safe discriminator

Prefer an **unchanged INDEXER object** over another accessor/layout split.
Source tracing finds six calls whose real providers are in COMPRESSOR:
advance, bind_weights, create_with_options, destroy, reset and step.
Other lexical calls have inline/disabled-Vulkan context; source calls are
not claimed as actual object undefineds.

Whole unchanged COMPRESSOR has eight source exports with no collision against
recorded retained/helper symbols. This supports one conditional companion,
not an open-ended provider sweep. NO_CHANGE retains the incumbent; a new
shared-layout accessor would cost additional alias/layout/owner/behavior proof.

## Frozen test — not executed

`CASCADE-V4-INDEXER-CLOSURE-001`:

1. New sealed original-source/header copy. Verify compiler/nm, retained and
   all qualified helper/head/engine/hybrid artifacts. No source/Make/header/
   layout change or prototype composition.
2. Compile unchanged INDEXER with captured Windows/LTO=0 child-Make flags,
   then inspect once with nm. Require current-flag project exports, the public
   accessor exactly once and no collision. Vulkan-only reserve is not expected.
3. Compute measured uncovered project dependencies. If none, **skip** the
   companion. If nonempty and entirely within the frozen COMPRESSOR export
   whitelist, admit exactly one unchanged COMPRESSOR compile/nm.
   Any other name stops at HOLD.
4. Recompute the complete retained + qualified + new object project-symbol
   union. Empty remainder is the **prediction**, not the present result.
   Any new dependency/collision/failure/timeout stops; no provider augmentation,
   relaxed oracle or retry.

Maximum two compiler commands and two nm inspections, serial,80s total.
Zero preprocessing, links, native tests, GPU work or full-regression attempts.
Reuse existing artifacts instead of repeating earlier qualification.

Even an empty union would not establish an actual link, CRT resolution,
indexer/compressor numerics/cache behavior, snapshot ABI, native regression,
model transfer, G3, recipient APIs or G5. Earlier helper integration blockers
and all negative receipts remain. No promotion or installation.

Successor [stopped INDEXER trial](V4_INDEXER_RESULTS.md) records successful
compile/nm but a strict export-prediction mismatch. The original frozen plan
is retained; COMPRESSOR was not admitted or compiled.
