# Resident-provider discriminator: stop before compilation

**Blind resident-unit addition rejected. G5 remains HOLD.**

Frozen probe `CASCADE-V4-RESIDENT-PREPROCESS-001` executes one private
`gcc -E` command using the actual failed-build **child-Make unit flags**.
These differ from the final test-host flags: `-include pthread.h`,
`COLI_V4_GPU_TIER` and the original unit tuning defines are preserved.
Only unit selection LAYER→LAYER_RESIDENT, `-c`→`-E` and private output/depfile
paths change. The define selects host preprocessing; no backend is compiled.
Compiler, native inputs and18 retained objects pass identity checks.

## Actual result and preserved negative

- Preprocessor exit0, timeout=false, owned job closed; command wall0.24s.
- Whole probe wall2.26s, including private copy and admission checks.
- **Five definitions** also exist in the retained LAYER object's symbol table:
  `coli_v4_layer_data`, `coli_v4_layer_free`, `coli_v4_layer_load`,
  `coli_v4_layer_plan`, `coli_v4_layer_validate`.
- The frozen prediction named three. The driver therefore stops with an
  `AssertionError`, `complete=false`; this raw negative is **not rewritten**.
- Read-only `CASCADE-V4-RESIDENT-EVALUATION-001` evaluates the saved `.i`,
  records full balanced function definitions, output/depfile/input hashes,
  and confirms the five definitions. No preprocessor retry.

The source-only alias filter suppressed `load/free` across the entire unit;
the actual preprocessing applies `#undef` before the resident wrappers and
restores their public names. This explains the prediction miss, not a runtime
failure. The output hashes are sealed during post-failure evaluation, not
retroactively attributed to the failed driver.

**Stop:** zero object compilations, links, matched arms, native tests or GPU
jobs. No `.o` produced; all18 original objects still match. No original-cache,
runtime, model, weight or selector changes. The saved preprocessor definitions
are source evidence, not an observed multiple-definition link failure.

## Minimal helper/link-wiring scope — proposal only

Do not link the whole resident provider into the unit test. The two required
accessors `coli_v4_layer_gpu` and `coli_v4_layer_gpu_set` are real name-based
get/set implementations, not dummy backend substitutes.

Proposed narrow split:

1. Place their **unchanged bodies and signatures** in a common source region
   selected by either LAYER_RESIDENT or a new LAYER_GPU_HELPERS unit, with the
   required existing headers. Production resident object retains ownership
   and target list; a test helper object exports only these two functions.
2. Add only that helper object to the relevant test prerequisites/link list,
   with original unit flags/header dependency generation. Never add resident
   cache/load/free implementation or duplicate five layer names to that link.
3. Before implementation, identify the authoritative source-generation route:
   `Makefile.deepseek-v4.units` names `_amalgamate_v4.py`, but that generator
   is absent from the current `c` tree. Do not silently overwrite generated
   ownership or claim generated consistency.
4. A separately frozen qualification must check verbatim bodies/signatures,
   exact two-symbol helper exports, no conflicting layer definitions, actual
   null/missing/bare-name/weight-name set/get behavior, and unchanged resident
   ownership. No stub, disabled backend, LTO/GC change or full rebuild shortcut.

This scopes **two of the11** original unresolved symbols only. Nine remain,
explicitly listed in `V4-resident-preprocess-evaluation.json`; no full-link
repair or transitive closure is established. NO_CHANGE stays selected for
runtime code until the source-authority/helper design and separate admission
are evaluated. No full-regression retry or recipient release follows.

## Evidence

- `V4-resident-preprocess-plan.json`: frozen actual-command delta and caps.
- `V4-resident-preprocess-results.json`: successful preprocessing plus strict
  expectation-check HOLD, preserved as recorded.
- `V4-resident-preprocess-evaluation.json`: saved-output interpretation,
  complete definition snippets, hashes and unimplemented repair scope.
- `c/tools/cascade/test_v4_closure.py`: independent command-delta, parser,
  negative-preservation and stop/scope checks.

Successor: [source route and frozen helper qualification](V4_HELPER_QUALIFICATION.md)
resolves the repository-local direct-edit route without recovering a generator
or changing generated-labelled metadata. No helper has yet been implemented.
