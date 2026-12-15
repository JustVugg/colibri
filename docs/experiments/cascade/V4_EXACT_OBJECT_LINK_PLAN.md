# Exact-object matched private links — frozen, not executed

`CASCADE-V4-EXACT-OBJECT-LINK-002` replaces the old broad frontier proposal
with an exact **18 original + six qualified provider** input list. It does
not overwrite that proposal or any failed receipt. No native command ran
while freezing this plan.

## Smallest discriminating test

1. Verify evidence, compiler/cc1/collect2/ld/nm, selected runtime archives,
   616 original input seals and all24 object seals. Copy unchanged inputs
   and objects into a new private directory; never write the failed cache.
2. Compile unchanged `tests/test_deepseek_v4.c` **once** using its captured
   final-host flags, not the different per-unit child-Make flags. Save one
   `common-test.o`, depfile and one nm inspection.
3. Gate on exact project ownership/no new missing names, and strong-symbol
   collision checks. If the test object changes the expected missing set,
   stop rather than adjust the oracle.
4. **A-original:** common test object + original18 objects, original link
   flags/libraries. Predict nonzero exit and exactly the original11 distinct
   project undefined names, without timeout. Any mismatch stops B.
5. **B-provider:** identical A inputs, environment, flags and libraries plus
   only six sealed providers; output filename differs. Predict exit0 and a
   valid x86-64 PE, inspected as bytes and **never executed**.

Selected providers: private layer GPU accessors, engine-config accessor,
T1D1 hybrid state, unchanged HEAD_CACHE, corrected-admission INDEXER and
unchanged COMPRESSOR. No runtime/owner/reference/fixture control object,
source proposal composition, backend toggle, stub, LTO/GC or provider rebuild.
Both arms must use the same test-object hash before and after linking.

## Budget and negative preservation

One test compilation (45s), one nm inspection (5s), at most two serial links
(30s each), **125s total** including identity/copy work. Zero preprocessing,
provider rebuilds, native execution, GPU, full-regression or automatic retries.
Any drift, timeout, unexpected symbol/collision, A mismatch or B failure stops
at HOLD; preserve full logs, hashes, environment and owned-job completion.

The original INDEXER12-versus11 export prediction remains failed and immutable.
Its corrected unused-stage admission and empty project union are reusable
only under their seals. NO_CHANGE retains actual-link uncertainty at zero
cost; this exact-object A/B is preferred over rebuilding the old frontier
or attempting a full regression.

## Interpretation

**Current state: FROZEN_NOT_EXECUTED.** Both link outcomes are predictions,
not measurements. Even matched A failure/B success would establish only
private test-link dependency closure—not runtime numerics/cache/snapshot ABI,
repository-native integration, performance, native inventory execution or G5.

Existing helper fixture Make gate, scratch prerequisite, resident-owner
codegen, Python negatives, partial G3, cross-model transfer and actual-recipient
API/tools/cancellation/default/rollback audits remain open. Parent retains
integration/GPU ownership; no install/default changes. **G5 HOLD.**

Exact commands, paths, object/tool/library/evidence hashes and admission gates:
`V4-exact-object-link-plan.json`. Tests: `test_v4_exact_link_plan.py`.

### Evidence-test negative retained

First discovery ran118 tests with one new test failure: it incorrectly
compared the sealed LF test-source hash with the CRLF worktree hash.
Sealed132856 bytes/hash `0ef73ea38ffa1f98c1a4e22f1478b07f7337f588c0888d1d9a221f58919173df`;
worktree135861 bytes/hash `e0dd7442690bf939489b9c898d1d1e8ea4a62953afdc9ef7e6f4d1ed4624a820`,
3005 CRLF sequences. LF-normalized text matches. Corrected the evidence test
to check the recorded original source seal, not the worktree representation.
The frozen plan is unchanged and still requires exact original bytes:
this does not permit normalized-byte admission in the future executor.

Successor [matched private link results](V4_EXACT_OBJECT_LINK_RESULTS.md)
executes this frozen plan once. The plan's original status/predictions remain
unchanged; measured outcomes are recorded in separate result/summary receipts.
