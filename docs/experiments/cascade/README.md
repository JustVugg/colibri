# Colibri optimisation Cascade

Bounded transfer proposal on `feat/colibri-optimisation-cascade`, based on
`upstream/dev` `ab98f29f`, not on unmerged Dory code.

- [Measured Qwen native-serving result](SERVING_RESULTS.md): four exact-output G2 pairs after explicit user approval; not G3–G5, integration or deployment.
- [Held-out confirmation and candidate-on profile](HELDOUT_RESULTS.md): 263-token/seed73 confirmation; 2083-token block cancelled at fixed capacity. Partial G3 scope only.
- [Results and limitations](RESULTS.md)
- [Frozen qualifying plan](PLAN.md)
- [Recipient landscape and dependencies](LANDSCAPE.md)
- [Existing transfer registry, extended under `cascade`](../dory-native/TRANSFER_REGISTRY.json)
- [Raw synthetic CPU observations](sample-screen.json)
- [Same-build paired contrasts](contrasts.json)
- [Complete-rank/edge/fallback checks](sample-edges.json)
- [Dory feedback and parent admission request](DORY_FEEDBACK.md)
- [Concrete Q36 serving admission request](SERVING_REQUEST.md)
- [Verified recipient inventory](recipient-inventory.json) and [other local Qwen candidates](local-model-candidates.json)

Draft PR: https://github.com/JustVugg/colibri/pull/3161 (human review pending).

Dory owns source discoveries; Cascade owns these trials/proposals. Parent
(Dory coordinating session) remains the **single shared-code integration owner**.
The user explicitly authorized the private local GPU trial, which Cascade ran
serially. No edits to Dory's working tree and no installed change.
Parent has not adopted this interface extension yet: it is a reviewable
proposal, not a claim of two running producers sharing a deployed database.

The existing Dory registry's original top-level values remain structurally
identical to the frozen Git object. IDs are preserved. The additive `cascade`
section links donor mechanisms, target compatibility, predictions, bounded
measurements, negatives, gate statuses, costs and next actions. Do not maintain
a second registry. Referenced donor artifacts remain at their immutable Git
commit; original relative links belong to that donor snapshot, not this base.

## Reproduce

Python >=3.10, C11 GCC, and the immutable donor Git object are needed for the
CPU screen. No model, GPU or Python dependency install is needed.
Fetch the donor explicitly if it is not already in the local object database:

```sh
git fetch https://github.com/g-damilano/colibri.git feature/dory-native
python c/tools/cascade/run_screen.py --cc gcc --output docs/experiments/cascade/sample-screen.json
python c/tools/cascade/check_edges.py --cc gcc
python c/tools/cascade/summarize.py
python c/tools/cascade/publish_registry.py
python c/tools/cascade/test_registry.py -v
```

`run_screen.py` pins donor `f84e14b1`, not FETCH_HEAD. Build failures print
diagnostics and abort. Put the compiler runtime DLL directory on PATH on
Windows. This run used GCC 16.2.0 from the existing Dory tools directory and
`C:/ProgramData/anaconda3/python.exe`; TEMP/TMP pointed at the approved
`C:/Users/giaco/AppData/Local/Temp/opencode` directory.
The screen source commit and executable/header hashes are in the raw result.
The later helper refactor yields the same generated-header hash, checked by
the edge runner. To reproduce the originally timed runner byte-for-byte, use
the `source_revision` recorded in `sample-screen.json`.

Evidence-only CI needs neither donor Git history nor compiler:

```sh
python c/tools/cascade/test_registry.py -v
```

The user subsequently explicitly approved autonomous development; see
`autonomous-approval.json`. The version2 `serving-admission.json` records that
authority, the corrected native CUDA enable flag, frozen token counts and
the single preserved setup-replacement start. Model observations are in
`serving-diagnostic.json` and `serving-screen.json`; source/artifact/runtime
identities are in `serving-build.json`. The fresh CUDA build lacked a toolkit
header, so the private trial reused the identical retained reference DLL in
both arms, with unknown binary source revision explicitly disclosed.
This receipt is not permission for other users/hosts or automatic further jobs.
The original pending request remains preserved as historical planning.

`run_serving.py` refuses to overwrite a result or exceed the persistent start
ledger. It cleans up only its owned engine. `audit_serving_logs.py` verifies
preserved private stderr identities and full-chain activation without publishing
machine paths. `serving-preservation.json` verifies post-run original full-weight,
configuration/tokenizer and installed-reference hashes. No installed change.
The bounded native gains are model/regime/hardware-specific; no whole-G3/G4/G5,
canonical CALR/AST compliance, 10/10/5 streak, deployment, aggregate model gain
or global convergence is claimed.

## Held-out successor and capacity preflight

`heldout-plan.json` froze two new prompts, seed73, AB/BA orders and a separate
10-start budget before execution. The263-token block completed two pairs and
one candidate-on profile with identical trajectories. The other prompt had2083
native tokens, exceeding the unchanged2048 capacity; its remaining work was
cancelled, not shortened/retried. `heldout-continuation.json` permits profiling
only the completed block. Six starts were used; the original11-start ledger
and all earlier observations remain untouched.

`token_budget.c` reuses Colibri's existing native tokenizer without loading a
model or building CUDA. `token-budget-qualification.json` verifies all four
observed counts (51/1437/263/2083). The CPU-only guard rejects the2083-token
prompt with exit4 and zero model/GPU starts; see `heldout-token-preflight.json`.
It was added **after** the recorded capacity failure, not retroactively claimed
to have protected the original run. Future `run_holdout.py` launches require
that qualified guard and matching source/tokenizer/executable identities.

To qualify/use this guard on this approved Windows setup:

```sh
python c/tools/cascade/qualify_token_budget.py --output NEW_QUALIFICATION.json
python c/tools/cascade/token_preflight.py --qualification NEW_QUALIFICATION.json --prompts docs/experiments/cascade/heldout-prompts.json --tokenizer PATH_TO_REGISTERED_TOKENIZER_JSON --output NEW_RECEIPT.json
```

Expected exit4 means capacity denied, not model inference failure. Only the
registered JSON/raw-native-prompt route is qualified; do not substitute it for
HTTP chat-template or unrelated tokenizer contracts. No experiment-hours
saving is quantified. Runtime plan byte hashes preserve their original
LF/CRLF form; CI permits only that exact newline transport equivalence.

## Feedback to Dory / rollback

`cascade.feedback` is the machine-readable inbox: sort-heavy Q36 opportunity,
no useful peaked-nucleus gain, private-sampler contract exclusions and the
unresolved historical external-source locator. Preserve those failures.
Review this isolated PR; parent can selectively apply the additive registry
section and test-only tools. Do not merge upstream history into Dory merely
to copy evidence. Rollback is reverting isolated Cascade commits; no runtime
rollback is needed because no runtime was changed.
