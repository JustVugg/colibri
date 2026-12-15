# Targeted prefix-fixture and Make/Vulkan discrimination

**G5 remains HOLD; no original failed test or admission is relabelled.**

## Prefix-store geometry and routing

Unchanged, integration-base-identical prefix-store test:6/6 pass using a
separately generated320-token fixture; process block 10.80s.
The same pinned CPU host is reused; no package/host rebuild, runtime or
cache-policy change. Existing cold-read byte/logit assertions stay intact.
This is generated-fixture correctness, not a full-vector or recipient-speed claim.

Dedicated `QWEN36_PREFIX_STORE_TINY` routing:9/9 pass in 1.52s,
including metadata/precedence tests with the global setting still pointing
to128 and a fail-closed320-vocabulary check before native startup.
The original128 fixture hashes are preserved. No tests are skipped.

## Focused Make/Vulkan observations

The focused OLMOE target command is found and colibri VK=1 preprocessing
succeeds in both sanitized and explicit-native OS/shell environments.
The inspected test files, OLMOE rule and colibri.c match integration base.
**This is focused non-reproduction, not a pass for the original all-target/
flavour/full-suite checks and not a runtime Vulkan/GPU test.**

## C-cache admission (not execution)

666 native sources and 135 sealed binary/depfile entries verified.
The original admission correctly rejects one planned cached refresh.
A read-only Make debug trace explains `.build-config` invalidating
`tests/segment_runtime_nocuda.o`, then the OLMOE lifecycle test.
V2 allows only that refresh with pre-refresh byte preservation; the other
134 sealed binaries must remain unchanged. No forced timestamp or -B rebuild.
Raw inventory:295 entries; 291 unique binary paths. Duplicate aliases
remain recorded but are not extra executions, tests or independent replicates.
Current compiler bytes are sealed; historical compiler bytes are not invented.

## Remaining

- Evaluate separately frozen C continuation; admission is not execution/pass
- Original full-suite Make/Vulkan inspection negatives remain unresolved despite focused non-reproduction
- Fresh configured Python regression must bind prefix320 separately from mandatory128 fixture
- Actual-recipient HTTP/tool/cancel/default/rollback audit remains disabled pending evaluation/release
- Partial G3, other-model transfer, unknown CUDA binary source revision and reviewed integration remain open
