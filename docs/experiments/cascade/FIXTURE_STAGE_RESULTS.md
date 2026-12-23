# G5 fixture and test-infrastructure progress

**G5 remains HOLD. No previous negative is waived; no default promotion or install.**

## Strict targeted repairs

Frozen source `50c7698be4031f740a799bff19220e40f3ff5010`: **28/28 pass, no skips/errors/failures**, 29.24s.
- The physical-core-default test owns its environment, as its hybrid/default siblings already do.
- The missing-tokenizer assertion now requires the complete native path; SystemExit and success checks remain.
- The stand-in server fixture captures owned Popen objects and waits for termination before directory cleanup.
- Tests still run under OMP_NUM_THREADS=2 and COLI_NO_OMP_TUNE=1.
- No production sampler/launcher code or numeric/byte/protocol threshold changed.

## Independent generated fixture provisioning

- `CASCADE-Q36-G5-GENERATE-001`: complete=False; 5.60s; {'type': 'RuntimeError', 'message': 'resolve-binary-dependencies failed; preserve log, no automatic retry'}.
- `CASCADE-Q36-G5-GENERATE-002`: complete=False; 22.60s; {'type': 'UnicodeDecodeError', 'message': "'charmap' codec can't decode byte 0x81 in position 35830: character maps to <undefined>"}.
- `CASCADE-Q36-G5-GENERATE-003`: complete=True; 116.31s; no error.

The first plan selected cp313 rather than the actual CPython3.14.6 ABI.
The ABI-corrected plan resolved wheels, then stopped on Windows cp1252
decoding of UTF-8 pip metadata. Both failures precede installation.
The third plan explicitly resumes the hashed successful resolution with
UTF-8 decoding: no duplicate venv/resolution or hidden version sweep.

Pinned 39 binary packages: 163477370 wheel bytes; private environment 819371998 bytes.
Existing full-layer Torch generator and ebits8 converter complete; 21 teacher-forcing reference positions.
Generated tensors, reference, dependency URLs/hashes and costs are pinned in the receipt.
No user checkpoint or installed Python environment was changed.

## Mandatory generated-Qwen/native/API block

Complete=False; error={'type': 'AssertionError', 'message': 'No missing-fixture/skipped gate credit'}; wall 47.01s.

| Selector | testsRun | Status counts |
|---|---:|---|
| unset | 79 | {'pass': 78, 'skip': 1, 'failure': 0, 'error': 0, 'subtest_failure': 0} |

These are generated CPU fixtures and existing local API/tool regressions,
not a real user-model agent benchmark, a whole-vector equivalence claim
or cross-model speed confirmation. Mandatory skips are not credited.

## Exact enabled-method continuation

Complete=True; 78 tests; {'pass': 78, 'skip': 0, 'failure': 0, 'error': 0, 'subtest_failure': 0}; wall 7.01s.

The strict first block remains HOLD after one inherited capability
skip: arbitrary midway-prefix restoration is guarded by the existing
RESUMES_MIDWAY=False contract. Contract and Qwen fixture files were
verified byte-identical to integration-base blobs.
A separately frozen continuation uses exactly the78 default-arm
methods that actually ran, with their sorted ID-list hash pinned.
It reuses the host/fixtures without rebuilding or rerunning default.
The capability skip is neither a passed test nor a new supported feature.
No missing fixture, unexpected skip or changed assertion is accepted.

## Remaining scope

- full configured regression with required fixtures and explicit skip ledger
- actual recipient-model HTTP/tool/cancellation/default/rollback artifact audit
- partial G3 and cross-model transfer coverage
- unknown retained CUDA backend source revision and reviewed integration
