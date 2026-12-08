# C30e E1 ordinary pinned execution — readiness and reviewer handoff

**Decision:** architect approved ordinary pinned CPU and Metal-requested E1
observation, independently qualified. This supersedes the speculative-verify
gate **only for the initial observation scope** in the earlier
[preparation](C30E_E1_FINAL_QUALIFICATION_PREPARATION.md). CCTV placement is
frozen. E1 is **not qualified**; target authorization and numerical/resource
approval have **not** been given. No target load, service, E2, C31 or Hy4.

## Candidate-to-evidence binding (read-only, not a fresh PASS)

At `92734fa5`, the latest retained bounded profile
`/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-profile-corrections-20261204-v17/`
reports valid, no target model/service, admission free 43%/swap 1133.12 MiB.
Its `result.json` SHA-256 is
`efcca408dc4ed8124ab3dc1a6ea81785b87aa5884146c2be74dcd4e3dd800f84`;
all **nine** listed build artifacts match their retained SHA-256. Its
`closeout/reconciliation.json` binds the focus corrections to the
`11fb75b5` source and the v12 baseline; its ten listed same-link controls
include S=1 two-command decode, gathered multi, first-completed/second-
pre-submit fallback, stale scratch exclusion, CPU KV and refused GPU KV.
The reported `c/qwen36.c` SHA-256 at that checkpoint is
`2e70a50e6d6a2fb9a1b651b9e03fd68e234b8727bb1a0c3e981886a94fd0f49e`,
**exactly** `92734fa5:c/qwen36.c`. `backend_metal.mm` and
`backend_metal.h` match the v17 input hashes
`2a9b0f9bb6be7354de7b6730d9048984afdae93435c587803dbaeb03be9655bb`
and `dd745fb41a1f99e3cf9e8dedc6da196e49c5fdf40533286ad95bbc465ee22f01`.
Result/header/fixture source hashes match, but this continuation changes
**only compile-gated diagnostic** parts of `qwen36.c`; independently inspect
that delta and bind the resulting *new* binary before target work.

Earlier `iq2-terminal-outcome-20261204-v8/result.json` (SHA-256
`a078257bc7a32b3b8ea5dc34d5fcf76c3af445b8bc2cc0a8b3bc5cacf11be7cc`),
`iq2-pre-submit-outcome-20261204-v3` (`70f4b128bd7bb0555e073484cf307516d5e56e7893624133f9677f4c13d6a580`)
and `iq2-dense-refusal-outcome-20261204-v2`
(`919d1c7dd6c0eea6b8dc12d30e669732f2291546e72c3d4eafa61fb94e20396e`)
each report valid with all six listed build artifact digests matching.
Their older transitive source hashes **do not** all match the current
candidate: later backend, accounting, fixture and Qwen changes require
the v17 closeout / later focused controls as bridges, not an assertion of
byte-identical executables. The real submitted command in v8 reached
`Completed` with an **injected effective Error**; no actual Metal driver
`Error` was observed or will be deliberately provoked. First/second GEMV
and later-chunk CPU fallback, publication exclusion and owner retirement
apply only to the tested interleavings. The owner fixtures, metadata
generation/snapshot and V2 slice/consumer accounting recorded in master
§§3966–4150, 4427–4668, 4782–5009 remain reusable **subject to** the
reviewer's per-row source/linked-object/owner applicability ledger.
`c/c30e_e1_iq2_accounting.h` at the base is
`4267ebf676b1183a3432cdd2819d877aaab8691033a65dfe7148ed5e94cdb8df`;
it is unchanged in this continuation. No safety row, in particular
async-orphan, raw-pointer ownership or linked shared init/drain, is waived
by an effective-dispatch exclusion. Record per-row `pass`, `inapplicable
with approved reason`, `fail` or `incomplete`; an unobserved real device
failure is `untested / fail closed on observed error`, **not** PASS.

## Qualification-only complete selected checkpoint capture

`c/c30e_e1_qual_capture.h` is included solely under
`C30E_FIRST_DIVERGENCE`. Without that build define the new calls do not
exist in the engine. It does not alter arithmetic, backend, scheduling,
sampling, speculation admission or release. A fresh *absolute private*
`C30E_QUAL_CAPTURE` path and decimal `C30E_QUAL_END` (exclusive semantic
forward end) select **one** checkpoint per process. There is no default
capture. The writer exclusively creates mode-0600 output, stores binary
little-endian records and aborts on a write error; its final DONE record
is emitted only after post-`q36_logits_out` full logits. Capture records:

- Exact input IDs and forward S/length/dimensions; every routed layer and
  row's ordered selected expert IDs and post-normalization float32 weights,
  including the parallel prefill selection path.
- Every attention layer's **logical live** K and V row, in time/head order
  (native f16 in the pinned profile), and every DeltaNet layer's entire
  float32 recurrence and conv arrays, not allocated KV capacity or a hash.
  The intended Qwen target has no sliding-window ring; a different model
  needs a separate logical-live-state/ring review, not this claim.
- Every returned post-transform float32 logit for the requested predictor
  rows, at the forward boundary; no sparse slice. The checker rejects
  non-finite logits, duplicates, missing layers/rows, wrong sizes, truncated
  files, trailing records and inconsistent prefix/forward metadata.

`python3 c/tools/c30e_e1_qual_capture.py --capture <private.bin> --spec
<independently-reviewed-shape.json> [--compare <same-profile-repeat.bin>]`
is **offline only**. Shape fields: `end,layers,attention_layers,routed_layers,
rows,logit_rows,topk,kv_heads,head_dim,kv_bytes,rec_cells,conv_cells,vocab,
experts`.
Before any capture, use
`python3 c/tools/c30e_e1_qual_capture.py --spec <reviewed-shape.json>
--preflight-output <fresh-absolute-private-file>` for a deterministic complete
record/byte count and available-volume check. It requires the estimated
capture bytes **plus 256 MiB of free storage**, a fresh path and an existing
directory; this is a storage check, **not** the memory/swap admission gate.
The supervised launcher must repeat the storage preflight immediately before
each arm, preserve its result and refuse a changed/insufficient destination.
Capture validation checks the exact expected size and canonical record order
in a single streaming pass, with bounded 1 MiB payload chunks and constant
record-coverage bookkeeping; terminal DONE is enforced by the expected
sequence, not a search through prior records. `--compare` requires **two
distinct independently validated files** and compares whole-file SHA-256
digests, including every header and payload, not only logits. The checker
does **not** independently authenticate the
snapshot, effective backend, sampling/continuation or model accuracy; it
prints only digests/counts. A reviewer must bind effective process environment,
binary/object hash, target snapshot/format, CPU/METAL command terminal and
consumer/accounting logs, fresh file, selected checkpoint and output privacy.
The sample trace and check-only profile gate cannot substitute for those.
Raw captures contain sensitive tokens/state: keep outside Git, restrict
access, and never paste them in a public report.

**Isolated control:** `python3 -m unittest c.tests.test_c30e_e1_qual_capture -v`
compiles a tiny model-free C writer and checks exact roundtrip, exclusive
creation, duplicate and missing records, truncation, trailing garbage,
wrong dimensions and two **distinct** same-profile files, including a
finite altered-logit mismatch. It must run only with fixture admission free≥40%,
swap≤3400 MiB, no stale experiment, stop free<20%, swap growth>256 MiB,
missing readings or 30 seconds. On this handoff admission is **closed**:
`memory_pressure -Q` reported 63% free but `sysctl vm.swapusage` reported
3971.44 MiB used (above the 3400 MiB fixture ceiling). The isolated C
control has **not** been run. Static
`python3 -m py_compile` of checker/test completed; that is not a substitute
for the roundtrip or for an independently reviewed diagnostic build.
Before any target request, reviewer must also check the diagnostic build's
syntax/link, both serial and parallel routing hook coverage and a model-free
fixture at safe admission. Missing coverage => fail closed.

## Exact ordinary-only target matrix and proposed numerical policy

**Pre-authorization:** approve reference, selection, execution and resource
envelope below, secure the private evidence directory, independently hash
the diagnostic binary and target snapshot, and approve a clean effective
environment. At most **one** target model/process at a time. The existing
`c30e_e1_compare.py` can check admission and run ordinary diagnostics, but
inherits ambient environment and cannot carry `C30E_QUAL_*`; it is **not**
the qualified runner. A fresh supervised harness must use a non-inherited
allowlist (`c30e_e1_observation_profile.py` CPU/Metal fixed entries plus
only the two capture keys), monitor/terminate only its own process group,
record actual launch and cleanup, and independently verify the execution
path. No current target command closes this row just by exiting zero.

Pre-register the **smallest finite** selections rather than explore until
passing: two tokenizer-frozen prompts, one high-margin and one near-margin
(margin determined by a **pre-existing independent reference**, not by a
trial Metal run), each with cold prefill, selected first/later ordinary
decode and first continuation after a logically equivalent prefix reuse.
One separately selected upper-context checkpoint is needed if the approved
resource envelope admits it; otherwise mark upper-context **uncovered**.
For each selected checkpoint run pinned CPU twice and Metal-requested twice
under identical inputs/seed/build/threads/shape. Each binary capture is
**one selected end per process**, so do not reuse capture paths; minimization
may use existing retained target positive dispatch and C30d rows where
their exact context/identity applies. Expect ordinary lookup/MTP off, no
verify, no force hooks, CPU KV, gathered positive D3 where S>1 and eligible,
actual completed/published/consumed Metal IQ2 (not merely a requested flag),
and per-matrix fallback/refusal classified, not silently treated as Metal.
The CPU and Metal-requested arms may be distinct hash-bound builds; each
must satisfy its own declared compile features and exact environment.
The offline profile checker expects `metal=false` for the CPU build and
`metal=true` for the Metal build. Do not label a Metal-linked CPU-flag
run as the checker-approved CPU-only profile.

**Proposed independent model reference:** run the same frozen ordinary
CPU profile against a separately reviewed CPU reference implementation
and/or independently reconstructed high-precision selected operations;
bind tokenizer, weight identities, semantic checkpoint, exact input IDs,
seed, context, thread/FMA settings and mode. Do not designate the *test
binary's* CPU result as its own independent oracle. Both CPU and Metal must
pass independently, against the **same reference decisions and declared
state semantics**, without requiring their tokens to be byte-identical
to each other. Approve **before execution** exact token/routing/position
and commit-order criteria; finite full-logit reference comparison with
pre-registered per-logit/aggregate bound and rank-margin rule, specified
reference precision/error propagation; state value bounds for all live
K/V and DN cells by layer/position, and cold/reuse continuation agreement.
No model-level numerical bound or reference has yet been approved: all
numeric-accuracy verdicts are **blocked** until the independent reviewer
supplies and signs these values. Do not infer model tolerance from the
existing IQ2 operation thresholds. Existing integer max-normalized
`≤1e-5`, f32 `≤0.01`, batch-one byte identity and sole 256×1 exception
remain unchanged. Within each pinned arm, byte equality of full capture
and committed tokens across the two repeats is the proposed strict
reproducibility criterion; a mismatch is a failure of that claim, not
permission to invent a tolerance.

**Commands requiring separate target authorization** (private placeholders
are fixed *before* approval; the shown diagnostic component is not sufficient
to qualify):

```sh
# Read-only profile input check; no weights opened or process launched.
python3 c/tools/c30e_e1_observation_profile.py --check-only --spec <cpu-or-metal-reviewed-spec.json>

# Read-only admission/provenance of existing diagnostic tool; do not add
# --execute to claim E1 qualification or use its verify/reject arms.
python3 c/tools/c30e_e1_compare.py --check-only --evidence-dir <private-root> \
  --run-id <fresh-ordinary-id> --binary <new-gated-metal-binary-outside-checkout> \
  --binary-sha <reviewed-sha> --prefix <pre-registered-prefix.json> \
  --prefix-sha <reviewed-sha> --snap <approved-snapshot> \
  --arms metal-ordinary --batch 1 --timeout 120
# A separate check-only invocation with --arms cpu-ordinary and the reviewed
# CPU-only binary, using a different fresh run-id, is also required.

# After *separate* build/launch, numerical and resource approvals only:
# supervised clean-env monitored execution of exactly one arm/checkpoint,
# with C30E_QUAL_CAPTURE=<fresh-absolute-private-file>,
# C30E_QUAL_END=<pre-registered-forward-end>, SNAP=<approved-snapshot>,
# binary argv: <new-gated-binary> 16 4 <pre-registered-prefix.json>.
# Repeat each arm/checkpoint in new processes; no C30E_VERIFY_AT or force hook.
python3 c/tools/c30e_e1_qual_capture.py --spec <reviewed-shape.json> \
  --preflight-output <fresh-absolute-private-file>
python3 c/tools/c30e_e1_qual_capture.py --capture <private-file> \
  --spec <reviewed-shape.json> --compare <same-arm-repeat-private-file>
```

**Full-target gate:** free≥40%, **absolute** swap≤2600 MiB, no stale
experimental process, one large model; abort owned process and subsequent
arms if free<20%, absolute swap>2900 MiB, >120 s, missing readings,
GPU/queue Error, incomplete coverage, correctness mismatch or uncertain
restoration. Restore original service/binary/config under approved supervision
and compare before/after hashes. Current swap exceeds this gate too. The
decision row remains `blocked` until a supervised runner is reviewed,
numeric policy and resource gate are explicitly approved, and an independent
verifier confirms identities, full coverage, actual runtime values, privacy
and all applicable shared safety.

**Deferred, not qualified:** controlled Metal speculative execution,
dynamic alternation, layer-wide fusion (gathered D3 remains retained),
GPU down/KV, other tiers/adapters and optional generic paths. Normal
speculation safety refusal remains. Investigative CCTV questions and
eventual C31 orchestration are **not** E1 capabilities. Independent E1
approval is still required before requesting E2. Stop for review.
