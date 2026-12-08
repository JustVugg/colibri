# C30e E1 — independent reference evidence and unresolved equivalence policy

**Status: reference experiment accepted and closed.** Independent review
accepted both upstream llama.cpp CPU `b10809` replays (§8) and the retained
end-8 investigation (§9) within their observed scope. Reference repeatability
is exact, but cross-engine numerical equivalence, rank equivalence and aligned
independent live-state export remain **unresolved research obligations**, not
prerequisites to *collecting native target evidence*. No cross-engine
numerical, discrete or state-equivalence verdict is passed. Native logical
state correctness requires structural, mathematical and continuation evidence;
within-backend repeatability alone does not prove it. No automatic strict
cross-engine token-identity gate or fitted tolerance is permitted. This policy
does not qualify a target arm or relax existing operation/safety gates. The
[master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) governs safety and authority;
the [ordinary handoff](C30E_E1_ORDINARY_READINESS.md) defines the scope.

## 1. Reference and pre-registration contract

Two distinct reference artifacts must not be conflated:

- A **selected-operation mathematical oracle** reconstructs actual packed IQ2
  codes/scales and high-precision references for named operations. It validates
  operation-level arithmetic only and supports the mathematical row of §2. It
  is **not** a full-model reference and cannot supply full logits, routing,
  live state or token decisions.
- The **full-model independent reference `R`** is a separately reviewed CPU
  implementation with a hash-bound source/object/report identity, distinct from
  the test binary's own CPU result. It supports comparative observations, not
  mathematical authority or mandatory native campaign admission.

Before a **native target launch**, bind tokenizer, weight and snapshot
identities, exact input IDs, effective settings, f16 logical-KV semantics,
checkpoints (`end = 8, 9, 37`), capture shape and safety/execution procedure.
The §3 bound report is required only **before claiming bounded cross-engine
equivalence**, not before native evidence collection. Retrofitting a bound to
observed differences cannot pass the equivalence row.

## 2. Five separate verdicts

| Class | Question | Pass condition | Failure / blocked condition |
|---|---|---|---|
| **Mathematical correctness** | Is each named arithmetic operation correct on the recorded packed inputs? | Selected-operation integer/high-precision double oracle on actual codes/scales; existing per-case IQ2 integer `max_norm ≤ 1e-5`, f32 `≤ 0.01`, byte-identical batch-one, and the sole approved 256×1 exception unchanged; each backend judged separately. This row does **not** substitute for the full-model reference | Any new kernel tolerance, transfer of IQ2 limits to other operations, missing selected-operation oracle, or unexplained full-model divergence |
| **Pinned repeatability** | Does one pinned arm repeat byte-exactly? | Two same-build/config/shape executions per arm and checkpoint with **zero** mismatches in full capture (all headers/payloads) and committed tokens; runner `--compare` enforces whole-file SHA-256 equality of two distinct captures | Any mismatch fails the advertised byte-reproducibility claim; never converted into a tolerance |
| **Independent numerical observation** | What differs from `R` at matched checkpoints? | Preserve finite full logits and report raw per-logit and aggregate differences without a pass claim; §3 applies only to a separately claimed bounded cross-engine equivalence | Missing/non-finite rows invalidate the observation; unsigned or fitted bounds cannot establish equivalence but do not prohibit native collection |
| **Native discrete/transaction integrity** | Are routing, committed tokens, positions and state transitions valid? | Validate ordered IDs/weights, native sequence, accepted order and metadata under the pinned native contract; preserve cross-engine differences as observations | Native invalid IDs/order, corrupted positions/transactions or unexplained within-backend instability fail; a different `R` token alone does not |
| **Native live-state integrity** | Is all logical state present and correct? | Complete logical K/V (f16) and every DeltaNet rec/conv cell, exact shape/count, within-arm repeatability **and** mathematical/structural/continuation validation; no capacity/hash/sparse substitute | Missing/non-finite/truncated state, invalid continuation or proven defect fail; no aligned reference export is **not** evidence of a native defect |

## 3. Logit bound derivation — no invented slack

**Conditional research method, not native campaign admission.** For each
frozen checkpoint, run `R` twice under its own pinned settings and
measure `D_ref = max_v |R1[v] − R2[v]|` over the full vocabulary. Independently
reconstruct the selected packed operations in high precision and obtain a
reviewer-signed propagation bound `Q` for the same codes, scales, reduction
order and f16 KV semantics. Pre-register:

- per-logit bound `B_logit = max(2·D_ref, Q)`; if `R` is bit-deterministic
  (`D_ref = 0`), use `Q` plus the documented reference float32 accumulation
  rounding bound, with no free margin;
- normalized bound `B_norm = B_logit / (max_v |R[v]| + 1e-12)`;
- aggregate check on mean and maximum normalized error, derived from the same
  `B_logit`, not a separate fitted constant;
- rank-margin rule: because each of the two logits is bounded independently by
  `B_logit`, their difference is bounded by `2·B_logit`; a decision row is a
  sufficient pass only if `R`'s top-1 margin is **greater than `2·B_logit`**.
  A margin equal to or below `2·B_logit` is `unresolved` and needs a reviewer
  disposition, not a fitted tolerance.

The historical 2/30 cross-backend top-choice disagreement is evidence against
an unqualified strict interchangeability claim. It is recorded, **not** used to
raise `B_logit`. Any later cross-engine equivalence claim needs a justified,
independently signed budget and decision rules; absent that, **equivalence**
stays unresolved. Native collection and native defect criteria do not wait.

## 4. State bound derivation

**Conditional cross-engine state research only.** Apply the §3 method
cell-by-cell to live K/V and DeltaNet rec/conv arrays:
`B_state = max(2·D_ref_state, Q_state)` from two reference runs and the signed
high-precision reconstruction of the same state cells, per layer/position.
Compare CPU-to-`R` and Metal-to-`R` independently. Cross-backend state
differences are reported as E1 evidence; byte identity across CPU and Metal is
**not** a pass criterion. Cold/reuse continuation agreement is judged against
`R` only if a separately approved reuse procedure exists (currently
uncovered).

## 5. Cross-backend scope

Pinned CPU and Metal-requested arms must each satisfy applicable **native**
mathematical, repeatability, state, execution and safety rows. Compare with `R`
offline as diagnostic research; do not impose byte, rank or top-token equality
as native gates or dismiss a demonstrated native defect. Cross-engine
equivalence and aligned independent state remain unresolved, not passed.
Dynamic CPU↔Metal alternation remains deferred; the normal speculation safety
gate is unconditional. A `METAL=0` binary, flag-only arm, silent CPU fallback,
missing terminal/consumer or excluded entry cannot pass the Metal arm.

## 6. Decisions separated by authority

1. Before a native launch: bind the candidate, selected-operation oracle's
   exact tested scope, frozen prefix/shape, pinned profiles/exclusions,
   mandatory safety, runner and restoration. No cross-engine full-graph
   budget, rank or aligned reference state is required to **collect** data.
2. For native closure: establish applicable operation math, within-backend
   repeatability, complete logical state integrity through mathematical,
   structural and continuation evidence, actual dispatch/consumer, ownership,
   C30d/privacy, accounting and resource safety. No repeatability-only or
   cross-engine agreement shortcut.
3. For a later **cross-engine equivalence claim only**: appoint a verifier,
   sign `Q`, `B_logit`, `B_norm`, aggregate/margin policy and, if state is
   claimed, aligned cells and `Q_state`/`B_state`. No strict same-ID default
   or fitted tolerance; retain the 2/30 and end-8 observations.
4. Controlled Metal verify and dynamic alternation remain deferred; preserve
   normal Metal lookup/MTP refusal.

## 7. Reference assessment for the exact GGUF

**Preferred independent candidate: the installed upstream llama.cpp CPU
runtime.** `/opt/homebrew/Cellar/llama.cpp/0.4.0/` identifies itself as
build `b10809`, commit `5266f24da75dc449bd56cbed7addb9c8e4a6a73e`. Its
[Qwen35 MoE graph](https://github.com/ggml-org/llama.cpp/blob/5266f24da75dc449bd56cbed7addb9c8e4a6a73e/src/models/qwen35moe.cpp)
handles the 40-layer 35B-A3B trunk, DeltaNet, full attention and MoE,
and separates NextN/MTP execution. The
[GGML CPU type table](https://github.com/ggml-org/llama.cpp/blob/5266f24da75dc449bd56cbed7addb9c8e4a6a73e/ggml/src/ggml-cpu/ggml-cpu.c)
has a native IQ2_XXS dot path. This is an independent graph, tokenizer
implementation and evaluator relative to `qwen36.c`, with shared GGUF
semantics and quantization tables. It is a cross-implementation reference,
not a high-precision oracle. The inspected `libllama.0.4.0.dylib` SHA-256 is
`f89287623f9e23b259c8dc330d2ca026e3053292401c712d1a1e3bcb78266f23`; the
installed GGML 0.23.0 `libggml-cpu-apple_m4.so` is
`15b099fb0091042e2d10c4df4660abb9743bee8d9c1d4c062271d771fdc212e8`.
Pin the actual executable, loaded libraries/backend and export path before
use; this inspection did not load the model or verify effective CPU dispatch.

The required input is the **single original GGUF**, 11,819,399,456 bytes,
SHA-256 `627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`
(retained preflight). The Colibri snapshot is link-mode; its separate
`tokenizer.json` has SHA-256
`aef33b834eb88f4b341793dea22e04777dad152cc02a144ffb238d15e4d14e10`.
Verify the embedded GGUF vocabulary and token-ID mapping against the snapshot
and feed the frozen IDs directly. The preset label `UD-IQ2_XXS` does not mean
all tensors are IQ2_XXS: the trunk includes other quantizations and the
ordinary path includes layer 39's IQ2_S routing. Colibri also has default
dense-weight requantization and activation/reduction choices that can differ
from GGML on the same input file. Those differences belong in the numerical
justification; neither implementation should be retuned to make the comparison pass.

| Option | Existing evidence and proper use |
|---|---|
| **Upstream llama.cpp CPU, `b10809`** | Best candidate for same-file matched-input inference. Its installed API accepts explicit token IDs via `llama_batch`/`llama_decode` and exposes FP32 predictor rows via `llama_get_logits_ith`, graph callbacks for routing tensors, and sequence serialization for hybrid attention/recurrent state. No retained exact-file, exact-prefix data set covering all three checkpoints was found. Callback availability and a serialized state blob do not establish an aligned full-state export. |
| **Unsloth llama.cpp, `b11985-mix-c116c32`, source `6f4cc4d72556554a7c137de536e2fbd93fd7f907`** | Installed build with source/package manifest and Qwen35 MoE support. A fallback if the upstream build cannot interpret this exact file, subject to verifying CPU placement and an equivalent offline export. The installed bundle is Metal-profiled; the retained unrelated GLM parity example and presence of `llama-server` do not establish this comparison. LM Studio's llama.cpp backends are the same implementation family and add neither a second independent reference nor matched state evidence. |
| **Historical Colibri CPU (`qwen36-trace-v16`)** | Strongest local regression comparator on the exact GGUF and frozen prefix. Retained `probe-20261204/comparison/cpu-ordinary.*` shows CPU-only f16, fixed-ID ordinary scoring, 30 scored tokens, 0.578731 nats/token, route records and sampled state; the older `first-divergence/cpu-*.logits` files are individually one 248,320-value row, not a checkpoint series. Same engine ancestry and shared loader/graph/state code mean agreement cannot establish independent full-model correctness. The historical 2/30 CPU/Metal top-choice disagreement remains negative evidence. |
| **Selected-operation oracle; original Qwen HF/MLX** | `probe-20261204/comparison/first-prefill-authorized-20261204-v1/analysis/oracle.txt` and the [master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) retain independent integer/double checks on real gathered gate/up inputs (nine rows and 4,608 lanes per matrix), plus weighted-sum checks. Use these for the named operations only. Original Qwen BF16 or alternate MLX quantizations can corroborate architecture/tokenizer semantics; their weights and numerical paths differ from this packed GGUF. |

**Practical feasibility.** This Mac has an Apple M4 and 16 GiB of unified
memory. The GGUF alone is 11.01 GiB on disk; mmap and sparse expert access make
a short sequential CPU replay plausible, but file size is neither resident
memory nor a prediction of peak footprint, page-in rate or duration. A
read-only host snapshot was 84% free and 0 MiB swap. The historical Colibri
CPU run reported 4.45 GB peak RSS and 9.0 s for scoring in the cited log;
Colibri's streamed expert path does not predict llama.cpp's envelope. For any
separately approved reference collection, use one process/model at a time,
CPU-only mmap without `mlock`, a short pinned context, f16 K/V, pinned CPU
and batch threads, no warmup, offload, prompt reuse, sampling or speculation.
Require the existing target admission (free ≥40%, absolute swap ≤2600 MiB)
and stop gates (free <20%, absolute swap >2900 MiB, >120 s, missing readings,
device/queue error, mismatch or uncertain restoration). If the reference cannot
meet them, leave the local reference blocked; evidence from a higher-memory host
would require separate approval and a pinned CPU arithmetic configuration.

**Historical assessment before the accepted collection (not an authorization
or prerequisite to native evidence):**

1. The verifier binds the exact GGUF, vocabulary, prefix, reference source and
   runtime hashes. Confirm an existing offline export can return every required
   raw row and map state/layout semantics. Stock `llama-debug --save-logits`
   can provide a useful end-8 logit cross-check if its printed prompt IDs
   match exactly; it tokenizes text and decodes a single batch, so a
   9- or 37-token debug prompt does not reproduce 8-then-1 prefill/decode
   boundaries. `llama-perplexity --save-all-logits` writes quantized
   log-probabilities in its PPL chunk schedule, not the raw FP32 predictor
   rows. Interactive text, API top-logprobs, and opaque state hashes are
   insufficient. If no existing approved export can provide a row, mark it
   blocked; this assessment adds no exporter or engine.
2. If the export and envelope are approved, collect **two separately authorized
   reference replays**, each covering all three ends in one history. Feed the
   eight prompt IDs as one batch, then the original continuation IDs one at a
   time through ID index 36; ID index 37 is the final scoring label. Compare
   the predictor after each selected end (`end−1` index), ordered routes and
   weights for the relevant forward rows across all 40 trunk layers, and
   logical f16 K/V plus DeltaNet recurrence and conv state at ends 8, 9 and 37.
   Align K/V axis, position and rounding semantics, and recurrent layout/head
   order before evaluating any difference. A raw native-state byte comparison
   across implementations has no acceptance meaning.
3. Use the two references to estimate reference repeatability and reuse the
   existing selected-operation oracle. The verifier must sign a justified
    full-model numerical/state budget and margin policy **before any
    cross-engine equivalence claim**, not before native collection. Reference
    repeatability does not measure reference bias,
   and the selected gate/up oracle does not by itself justify a full-graph
   `Q` or `Q_state`. If a defensible bound or an aligned export is unavailable,
    keep **cross-engine equivalence** unresolved; native state integrity still
    needs its own mathematical, structural and continuation evidence.
4. Only with separate target authorization, apply the pre-approved checks to
    the two pinned arms independently for diagnostic comparison. Keep within-arm
    exact-repeat evidence separate from reference agreement, report failures
    and unresolved margins, and retain wider native coverage gaps.

## 8. Completed llama.cpp reference collection

**Two CPU-only replays completed under identical pinned conditions.** The
collection used the existing upstream `b10809` libraries and the minimal
[`c/tools/c30e_e1_llama_reference.c`](../../c/tools/c30e_e1_llama_reference.c)
offline client. Independent review approved requested context 64 with the
documented effective padded capacity of 256; no other configuration was
changed. Before launch, every bound file was re-verified by content hash and
file identity, including the original GGUF, the frozen prefix, tokenizer,
client binary and M4 CPU backend. The read-only GGUF digest matched §7. A
metadata-only preflight skipped all tensor loads and matched all 248,320
vocabulary entries by token ID. The client recorded the exact 38 frozen IDs,
fed positions 0–7 as one batch and positions 8–36 one at a time, and used ID
37 only as the final predictor's scoring label.

The sole registered backend was the installed M4 GGML CPU module. Loaded
images matched the bound objects before and after each replay. Each replay
used mmap without mlock, one CPU thread for batch and decode, f16 K/V, and no
GPU offload, speculation or warmup. The monitor enforced free ≥40% and
absolute swap ≤2600 MiB at admission, and would stop below 20% free, above
2900 MiB swap, beyond 120 s, on missing readings, or on uncertain cleanup.
Both replays ran one process/model at a time with no competing inference.

| Replay | Admission | Minimum free | Peak swap | Active / total | Exit | Survivors |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 84% / 0 MiB | 79% | 0 MiB | 17.35 s / 18.37 s | 0 | none |
| 2 | 80% / 0 MiB | 79% | 0 MiB | 17.17 s / 18.18 s | 0 | none |

The first replay's original post-run verifier required the requested 64 slots
to equal the effective allocation. Upstream pads capacity to 256 in
[`llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/5266f24da75dc449bd56cbed7addb9c8e4a6a73e/src/llama-context.cpp#L288).
That verifier error is now resolved by the approved 64/256 configuration; the
first replay's clean execution and outputs were already retained offline, and
the second replay reused the unchanged binding. The historical
`collection-aborted.json` and one-replay `comparison.json` are retained as
evidence of that sequence, not deleted.

**Capture results (identical in both replays).**

| Capture end | Predictor position | Finite FP32 logits | Top two token IDs | Top-two gap | Scored ID / NLL (nats) |
|---:|---:|---:|---|---:|---|
| 8 | 7 | 248,320 | 34, 68610 | 0.151528 | 16 / 2.915681 |
| 9 | 8 | 248,320 | 471, 13 | 0.321520 | 471 / 1.404072 |
| 37 | 36 | 248,320 | 198, 81 | 4.431424 | 41 / 7.148032 |

Each raw row is 993,280 bytes. Graph callbacks also exported ordered top-eight
expert IDs and normalized weights for all 400 applicable layer/forward-row
pairs (320, 40 and 40 at the respective ends; 800 records). Offline validation
found every expected record with finite weights and valid distinct IDs. No
aligned logical live K/V or DeltaNet recurrence/conv values were exported, so
live-state comparison remains blocked.

**Exact repeatability.** Offline comparison of every captured value found all
three 248,320-value logit rows byte-exact (zero differing values; maximum and
aggregate absolute differences 0), all 400 ordered-ID records exact (zero
differing ID cells), all 3,200 normalized-weight cells byte-exact, and the two
routing files byte-exact. Therefore `D_ref = 0` for logits and routing weights
under this pinned reference. This measures within-implementation repeatability
only; it does **not** measure reference bias or Colibri correctness, and it
does not supply the signed full-graph `Q`, `B_logit`, `B_norm`, `B_state` or
rank-margin policy required by §§3–4.

The retained matched-prefix historical Colibri CPU and Metal traces both
chose ID **16** at end 8, where this reference chose **34**. Both historical
arms matched the reference top choice at ends 9 and 37. §9 records the
offline investigation using existing evidence only. This is a
cross-implementation discrepancy, not a v4 target verdict or an error bound.

Evidence is outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/reference-b10809-20261208-v1/`:
`final-binding.json` (SHA-256 `ceccef6213912a12bc5fb0faf9a9359b37bf2086411711ea419277451a3506e5`),
`replay-1/`, `replay-2/`, `replay-2-collection.py`, `reconcile-final.py`,
`comparison-final.json` (SHA-256
`d1c6da582e53228d8fa08a70aec155a7ff61598a9d1637b9492486633e53203a`) and
`collection-complete.json`. The earlier `collection-aborted.json` and
`comparison.json` (SHA-256
`0840c43cc5161246d585f47fc77cd9386f4e2f8cb2270743ad280a18ba2db8ce`) are
retained. No Colibri target arm is authorized by this collection.

## 9. Offline investigation of the end-8 disagreement

**Method.** No inference engine was launched or modified for this
investigation. The analysis uses the two identical reference end-8 rows and
the retained `first-divergence` checkpoint files. llama.cpp ranks tokens by
logit with lower token ID breaking ties, and reports probabilities from a
numerically stable full-vocabulary softmax.

**llama.cpp at end 8.** Token **34** is rank 1 with logit `12.776443` and
probability `0.064548` (NLL `2.740344`). Token **16** is rank 3 with logit
`12.601105` and probability `0.054167` (NLL `2.915681`). The full top five is
`34, 68610, 16, 760, 40`, with probabilities `0.064548, 0.055472, 0.054167,
0.039124, 0.035886`; the 34−16 gap is `0.175338` and the 34−68610 gap is
`0.151528`. **Only the leading candidates are relatively close.** These are
unfiltered full-vocabulary softmax probabilities, **not** qualified native
sampling probabilities; they do not establish a nearly flat distribution
over the entire vocabulary.

**Historical Colibri checkpoint files at end 8.** The retained CPU file ranks
token 16 first (logit `14.806510`) and token 68610 second (`13.973948`), margin
`0.832562`; the Metal file ranks token 16 first (`14.874200`) and token 68610
second (`13.751745`), margin `1.122455`. No full Colibri end-8 logit row was
retained: the four full 248,320-value Colibri rows are at **end 9**, and the
forced-token-34 probe differs from the ordinary Metal trace only at ends
35–37. Token 34's rank, logit and probability in Colibri at end 8 are
therefore **not recoverable** from retained evidence.

**Full-row cross-engine comparison at end 9** (the only checkpoint with exact
rows on all three implementations): all three rank token 471 first.
Reference versus Colibri CPU: mean absolute logit difference `0.558728`,
maximum `3.658196`, RMS `0.701937`, symmetric KL `0.305438` nats. Reference
versus Colibri Metal: mean `0.592577`, maximum `4.024085`, RMS `0.746979`,
symmetric KL `0.197874` nats. Colibri CPU versus Metal differs less (mean
`0.272028`, maximum `1.562194`). A least-squares global scale/offset fitted
from Colibri to the reference leaves maximum residuals of `3.538`/`3.995`
logits and RMS `0.655`/`0.732`; a pure output rescale is **not established**.

**Established facts:** both reference rows are byte-exact; the reference ranks
34 first and 16 third while both retained Colibri end-8 files rank 16 first;
the end-8 reference choice is a near tie; all implementations agree at ends 9
and 37; both read the same hash-bound GGUF and frozen token IDs; the two
Colibri backends agree more closely with each other than with the reference
at end 9.

**Unverified hypotheses:** different accumulation order and packed-IQ2 versus
dense requantization paths can reorder near-tied logits without an arithmetic
defect; a token-dependent final-logit difference (rather than a global scale)
contributes; a subtle prefill-boundary semantic difference could contribute,
although agreement at ends 9 and 37 argues against a gross positional error.
None of these is established and none supplies a numerical tolerance. A
proven arithmetic defect, invalid state transition, unexplained within-backend
instability or unsafe execution would remain disqualifying.

**Disposition:** retain the disagreement as independent research evidence.
Do not infer a bound from the observed gap, historical disagreement or affine
residual; do not claim equivalence or a native defect from this disagreement
alone. The reference collection is closed and must not be repeated. Native
target collection has a separate safety/candidate gate in the
[preparation record](C30E_E1_TARGET_EXECUTION_PREPARATION.md); E1 remains
unqualified.
