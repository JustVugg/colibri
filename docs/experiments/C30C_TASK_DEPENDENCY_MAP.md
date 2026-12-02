# C30c — Task catalogue and dependency map (IQ2_XXS real-agent serving)

**Status:** Investigation only. No code, scheduler, worker-allocation, execution
strategy, environment or serving state was changed.
**Date:** 2026-12-01
**Scope:** the canonical IQ2_XXS `.colibri` GGUF-link container served by
`c/qwen36` on the Apple M4 host, `OMP_NUM_THREADS=6`, `--ctx 80000`,
`Q36_MTP=0`, prompt cache on, `COLI_TIMERS=1`, `KV_SLOTS=1`,
`Q36_EXEC_PROFILE=1` (observation only).
**Evidence:** source in `c/qwen36.c`, `c/ggml_quants.h`, `c/kv_prefix.h`,
`c/spec_draft.h`; live per-request timings in
`researchLogs/logs/colibri-c12-workloads/timings-requests.jsonl`; passive
observer run `researchLogs/logs/real-agent/c30b-live-2026-11-30T171845Z`
(gateway 22313, engine 22323, observer 23153 at the time of writing).

Every claim below is labelled **[F]** established fact (source or measurement),
**[H]** hypothesis, or **[U]** unexplored.

---

## 0. Corrections and new facts from this pass

### 0.1 The `dec_dn_rec` discrepancy is resolved — decode is not always S=1

The checkpoint recorded 3870 `dec_dn_rec` calls against 121 "decode tokens".
That was not a leak. Prompt-lookup speculative decoding is **on by default**:

- `q36_spec_begin` sets `sp->lookup = !(COLI_LOOKUP=0)` and
  `lookup_max = COLI_LOOKUP_DRAFTS ? … : 5` (`c/qwen36.c`).
- `q36_spec_step` drafts an n-gram continuation; when it has drafts it calls
  `step_ex(m, ids, S, pos, S)` with `S = k+1`, `m->snap_rows = k`,
  `g_q36_rowwise = 1`; otherwise it calls `step(m,&tok,1,pos)`.
- `dec_attn` is emitted only for `S == 1`; verify attention is counted under
  `pre_attn` (`q36_exec_worker(S == 1 ? XDEC_ATTN : XPRE_ATTN, …)`).
- The DeltaNet decode recurrence region is entered once per **row**, because
  the batched block path is skipped when `m->snap_rows > 0`.

Therefore `exec_dec_dn_rec_calls / 30 = ordinary rows + verify rows`,
`exec_dec_attn_calls / 10 = ordinary forwards`, and
`exec_pre_attn_calls / 10 = verify forwards`. All three hold exactly in every
instrumented request. The first ten of 111 consecutive instrumented turns, with
the engine's own `[qwen36 lookup]` line as the source of the forward counts:

| ts | prompt | gen | ordinary fwd | verify fwd | verify rows | tokens/fwd | acceptance | gate declined | decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22:47:53 | 4 640 | 125 | 121 | 4 | 8 | 1.00 | 0 % (0/4) | 23 | 11.44 |
| 02:54:04 | 4 810 | 297 | 180 | 51 | 139 | 1.29 | 75 % (66/88) | 75 | 8.30 |
| 02:55:11 | 5 422 | 281 | 92 | 76 | 242 | 1.67 | 68 % (113/166) | 46 | 6.40 |
| 02:56:04 | 6 616 | 150 | 57 | 39 | 115 | 1.56 | 71 % (54/76) | 37 | 6.17 |
| 03:00:03 | 13 756 | 142 | 127 | 9 | 18 | 1.04 | 67 % (6/9) | 87 | 5.64 |
| 03:02:59 | 15 440 | 606 | 461 | 91 | 220 | 1.10 | 42 % (54/129) | 251 | 5.17 |
| 03:06:46 | 20 581 | 234 | 153 | 44 | 115 | 1.19 | 52 % (37/71) | 72 | 4.76 |
| 03:07:44 | 20 876 | 246 | 225 | 14 | 28 | 1.03 | 50 % (7/14) | 173 | 4.80 |
| 03:08:58 | 21 183 | 169 | 16 | 68 | 231 | 2.01 | 52 % (85/163) | 4 | 2.53 |
| 03:13:09 | 25 388 | 402 | 245 | 96 | 212 | 1.18 | 53 % (100/190) | 100 | 4.52 |

`wasted draft rows = verify_rows − accepted − verify_steps` (rows fed and
rolled back). **[F]**

Across all 111 instrumented turns (58,547 generated tokens): tokens/forward
1.00–4.07 (median 1.49), acceptance 0–90 % (median 68.5 %), verify share of
the decode wall 1–99 % (median 62 %). The correlation between the
verify-forward share and the unexplained wall share is **0.965**, so the gap
is verify work, not output backpressure. In aggregate, 44,674 verify rows and
22,704 ordinary rows produce 58,547 tokens (1.15 rows/token) in 36,700
forwards (1.60 tokens/forward): speculation feeds 15 % extra rows but cuts
forward steps by 37 %. A verify row costs a median 207 ms against 249 ms for
an ordinary forward, so per-row work is ~17 % cheaper; the net win then
depends on the fixed per-forward overhead. **[F]**

Consequence for the dependency graph: **the decode unit is not a token, it is
a forward of width 1..6 rows**, with per-row state snapshots and an O(1)
rollback. Token-level parallelism inside one forward is already exploited.

#### 0.1.1 What the per-request `decode_*` fields actually measure

`tm_add(S, idx, ms)` adds to `g_tm_dec` only when `S == 1`; a forward of
`S > 1` goes to the prefill accumulators `g_tm_pre` (`c/qwen36.c:1662`). The
per-request `decode_*_s` fields are deltas of `g_tm_dec`, and
`decode_engine_tokens` counts only S==1 forwards. **So every `decode_*` field
in the `DONE` line describes the ordinary forwards alone; verify-forward time
is in none of them.** It appears only as the difference between the gateway's
decode wall (`completion_tokens / decode_tokens_per_sec`) and the six phase
timers.

This is why a phase-sum rate and the observed rate disagree. Turn 03:00 has
20.85 s of ordinary-forward phase time over 142 tokens (147 ms/token, 6.8
tok/s implied) but a 25.20 s decode wall (177 ms/token, 5.64 tok/s): 4.34 s of
verify work is excluded from the phases. Turn 03:08 is the extreme: 8.45 s of
ordinary-forward phase time over 169 tokens (50 ms/token) against a 66.70 s
wall (395 ms/token), because 58.25 s is verify work. **[F]**

`decode_step_s` is always `0.000000` in serving: `g_tm_step` is accumulated
only around the `tf_nll` loop (`c/qwen36.c:9513`), not around
`q36_spec_step` in `serve_one_turn`. **[F]**

### 0.2 Expert "loading" is zero-copy mmap, not a blocking read

IQ2_XXS has no interleaved-by-16 held form (`gq_r16_of` covers Q2_0, Q4_K,
Q5_K, Q6_K, Q3_K, IQ4_XS, Q8_0, Q4_0, IQ4_NL only), so
`gguf_expert_ilv()` is false and `Q36_GQ_ZC` (default on) keeps slots as
pointers into a read-only mmap of the shard. **[F]**

`load_expert_merged` then only:
1. clears the slot's stale derived copies,
2. computes three pointers into the mapping,
3. issues `posix_fadvise(DONTNEED)` for the evicted range and
   `WILLNEED` for the new range (on macOS `F_RDADVISE`, asynchronous).

The actual bytes are faulted in **inside the expert matmul**, on whichever
worker first touches the page. **[F]** (source), **[H]** (share of the stall).

The expert cache is `cap = 8` per layer — exactly `topk = 8`
(`[qwen36] RAM plan: 0 expert cache slots/layer … starting at 8`). There is no
spare slot, so a token that routes to a different set touches new pages every
layer. **[F]**

### 0.3 Cold long-prompt prefill is the dominant real-agent cost

From the timings JSONL, cold prompts of 34–39 K tokens:

| prompt | prefill_s | DeltaNet | attention | MoE | shared | router | lm_head |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 33 944 | 1198 | 306.6 s | 306.2 s | 573.3 s | 39.5 s | 25.5 s | 0.04 s |
| 35 297 | 1395 | 350.3 s | 381.7 s | 647.2 s | 44.0 s | 31.0 s | 0.39 s |
| 36 375 | 1399 | 366.9 s | 374.7 s | 642.9 s | 42.3 s | 30.1 s | 0.39 s |
| 38 723 | 1113 | 285.8 s | 296.2 s | 522.5 s | 36.6 s | 24.5 s | 0.00 s |

≈ 30–41 ms per prompt token; MoE ≈ 45 %, attention ≈ 25 %, DeltaNet ≈ 25 %.
`prefill_chunk_count = 1` in every row: the CPU prefill is **one S-row
forward**, not chunked (chunking exists only for device chains). **[F]**

Observer evidence over the last 200 real requests: 72 % `live_state` reuse,
9.5 % `disk_snapshot`, 18.5 % cold; 120/200 prompts exceed 20 K tokens;
`snapshot_store_s` averages 1.12 s/request (2.2–2.4 s at 64 K). **[F]**

### 0.4 The verify forward is the dominant decode task, and it has no timer

`moe_gq_decode` (the S==1 path) carries the `dec_moe_gu` and `dec_moe_down`
hooks. `moe_gq_run` (the S>1 path used by every verify forward and by the
whole prefill) carries **no** `exec_*` hook at all (`c/qwen36.c:6591`).
Consequently

`exec_dec_moe_gu_calls / 40 = ordinary forwards`

exactly (40 MoE layers), and no exec region describes verify MoE. In turn
03:08 (68 verify forwards, 231 verify rows) the five live regions account for
22.29 s of a 66.70 s decode wall (33 % coverage); the six `decode_*` timers
account for 8.45 s; the remaining ~44 s is dominated by verify MoE, dense
projections, norms and serial glue, none of which has a per-task timer.
**[F]** (call counts, walls), **[H]** (the split inside the residual).

The same is true of prefill MoE: `moe_gq_run` is the prefill path too, so the
"MoE ≈ 45 %" of cold prefill in §0.3 is inferred from `prefill_moe_s`, not
from a region timer.

### 0.5 Why `XPRE_MOE` never fires: an include-order accident

The prefill/verify MoE hook lives in `gq_matmul_act` behind
`#ifdef Q36_EXEC_MOE_HOOKS` (`c/ggml_quants.h:3292`). `c/qwen36.c` defines the
macro at line 130, but `ggml_quants.h` is first reached earlier:
`qwen36.c:113` includes `st.h`, which includes `st_gguf.h` (line 1559), which
includes `gguf.h` (line 22), which includes `ggml_quants.h` (line 31). The
include guard then makes any later include a no-op, and the four hook
declarations sit at lines 126–129 — also after line 113. The hook block is
therefore compiled out. This is **not** IQ2-specific: it disables `XPRE_MOE`
for every format and every caller of `gq_matmul_act`. **[F]**

A one-line fix (move the hook declarations and the `#define` above the `st.h`
include, or move `st.h` below line 130) would restore prefill and verify MoE
accounting. It is not applied here because C30c is investigation only.

---

## 1. Runtime evidence used below

### 1.1 Per-region accounting, latest instrumented request

Request `2026-12-01T03:00:03`, prompt 13 756, 127 ordinary steps, 9 verify
steps / 18 verify rows.

| region | calls | wall s | capacity s | body s | worker min | worker max | team | body/(wall×team) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_attn` (verify attention) | 90 | 0.561 | 3.367 | 2.638 | 0.381 | 0.544 | 6 | 78.4 % |
| `dec_attn` (S=1 attention) | 1270 | 6.929 | 41.574 | 27.499 | 3.184 | 5.762 | 6 | 66.1 % |
| `dec_dn_rec` (DeltaNet recurrence) | 4350 | 0.464 | 2.786 | 1.192 | 0.165 | 0.257 | 6 | 42.8 % |
| `dec_moe_gu` | 5080 | 4.282 | 25.693 | 14.630 | 1.719 | 3.321 | 6 | 56.9 % |
| `dec_moe_down` | 5080 | 2.074 | 12.446 | 8.223 | 1.213 | 1.615 | 6 | 66.1 % |

Sum of instrumented walls 14.31 s; sum of the six phase timers 20.85 s. The
~6.5 s difference is other OMP regions (dense projections, lm_head, shared
expert, router) plus serial glue. "Capacity − body" is **unassigned
capacity** (barriers, scheduling, imbalance, memory stalls), not proven
waiting. **[F]** (numbers), **[H]** (causes).

Coverage is not constant. Turn 03:08 (68 verify forwards, 231 verify rows) has
the same five regions but they total only 22.29 s against a 66.70 s wall
(33 %); `dec_moe_gu` fires 640 times = 40 × 16 ordinary forwards, so verify
MoE — the dominant term — is outside every region. Turn 03:00 (9 verify
forwards) covers 57 %. **[F]**

### 1.2 Phase cost: per ordinary forward vs per generated token

The six `decode_*` timers are per **S==1 forward** (`tm_add` drops `S>1`).
Table A divides them by the ordinary-forward count: it is the clean
per-forward cost, not the per-token cost.

**Table A — ms per ordinary (S==1) forward.**

| ts | prompt | dn | attn | moe | shared | router | head | sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 22:47 | 4 640 | 20 | 13 | 44 | 4 | 2 | 5 | 87 |
| 02:54 | 4 810 | 21 | 14 | 66 | 8 | 2 | 10 | 120 |
| 02:55 | 5 422 | 28 | 18 | 81 | 13 | 2 | 14 | 156 |
| 02:56 | 6 616 | 52 | 19 | 79 | 4 | 2 | 6 | 162 |
| 03:00 | 13 756 | 25 | 60 | 66 | 5 | 2 | 6 | 164 |
| 03:02 | 15 440 | 39 | 53 | 77 | 7 | 2 | 6 | 183 |
| 03:06 | 20 581 | 44 | 77 | 76 | 5 | 2 | 6 | 210 |
| 03:07 | 20 876 | 38 | 77 | 72 | 6 | 3 | 7 | 202 |
| 03:08 | 21 183 | 93 | 215 | 182 | 13 | 7 | 19 | 528 |
| 03:13 | 25 388 | 32 | 92 | 78 | 5 | 2 | 6 | 215 |

**Table B — per generated token, and the verify share.**

| ts | prompt | gen | ord fwd | vfy fwd | vfy rows | wall ms/tok | ord phase ms/tok | vfy+other ms/tok | vfy share | ms/vfy row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22:47 | 4 640 | 125 | 121 | 4 | 8 | 86 | 85 | 1 | 1 % | 17 |
| 02:54 | 4 810 | 297 | 180 | 51 | 139 | 123 | 73 | 50 | 40 % | 106 |
| 02:55 | 5 422 | 281 | 92 | 76 | 242 | 157 | 51 | 106 | 67 % | 123 |
| 02:56 | 6 616 | 150 | 57 | 39 | 115 | 158 | 62 | 96 | 61 % | 125 |
| 03:00 | 13 756 | 142 | 127 | 9 | 18 | 177 | 147 | 31 | 17 % | 241 |
| 03:02 | 15 440 | 606 | 461 | 91 | 220 | 193 | 139 | 54 | 28 % | 149 |
| 03:06 | 20 581 | 234 | 153 | 44 | 115 | 210 | 137 | 73 | 35 % | 148 |
| 03:07 | 20 876 | 246 | 225 | 14 | 28 | 208 | 185 | 24 | 11 % | 208 |
| 03:08 | 21 183 | 169 | 16 | 68 | 231 | 395 | 50 | 345 | 87 % | 252 |
| 03:13 | 25 388 | 402 | 245 | 96 | 212 | 221 | 131 | 90 | 41 % | 171 |

Reading: in these ten turns the ordinary forward costs 87–528 ms (the 111-turn
median is 249 ms). The per-generated-token wall is 86–395 ms, and the verify
share swings from 1 % to 87 % here (111-turn range 1–99 %, median 62 %).
Attention grows with context (13 ms at 4.6 K → 77 ms at 20.6–20.9 K on the
ordinary forward), as the KV traversal predicts. **[F]**

The `vfy+other` column is `wall − ordinary phase time`; it includes sampling,
drafting, the control poll and emit, so `ms/vfy row` is an upper bound on the
per-row verify cost.

The 03:08 outlier: 16 ordinary forwards at 528 ms each, 2.6× the 202 ms of the
adjacent 03:07 turn at the same 21 K context, and higher across *every* phase
(dn 93 vs 38, attn 215 vs 77, moe 182 vs 72). The sample is only 16 forwards
and the turn is verify-heavy; a plausible cause is page-cache pressure from
231 verify rows touching many more expert pages than 28 rows do, but it is
unmeasured. Over the full 111 turns the per-forward cost is very wide
(87–860 ms), so one adjacent pair cannot isolate the cause. **[H]**

Speculation does not make a row cheaper in aggregate: 231 verify rows produce
153 tokens in turn 03:08 (1.51 rows/token) and 28 rows produce 21 tokens in
turn 03:07 (1.33 rows/token), so it trades extra row-work for fewer forward
*steps*. Whether that trade wins depends on how much of the per-forward cost
is fixed overhead rather than per-row work. **[F]** (row/token arithmetic),
**[H]** (the crossover).

---

## 2. Task catalogue

Legend — **Class** uses the five requested classes:
`M` mathematically mandatory · `D` data availability · `R` shared resource ·
`I` implementation-imposed sequencing · `B` synchronisation/barrier.
**Gran.** is the natural independent unit.

### 2.1 Request and admission (gateway, `c/openai_server.py`)

| id | task | in → out | shared state | prerequisite | completion | class | gran. |
|---|---|---|---|---|---|---|---|
| R1 | accept + parse HTTP/JSON | bytes → request object | none | socket | parsed | I | request |
| R2 | auth + schema validation | request → validated | none | R1 | valid | I | request |
| R3 | chat-template render | messages → prompt text | tokenizer config | R2 | text | I | request |
| R4 | admission queue | request → slot | queue, `capacity=1` | R3 | slot granted | R | request |
| R5 | engine submit + frame write | request → stdin frame | engine pipe | R4 | frame flushed | I | request |
| R6 | SSE relay + UTF-8 drain | DATA frames → client bytes | per-request queue | first token | stream closed | I | token |

`capacity=1`: a second request waits for the first to finish (or park). This
is a shared-resource serialisation, not a mathematical one. **[F]**

### 2.2 Prompt preparation (engine, `q36_serve_start`)

| id | task | in → out | shared state | prerequisite | completion | class | gran. | measured |
|---|---|---|---|---|---|---|---|---|
| P1 | `encode_text` | text → ids | tokenizer tables | R5 | all ids | I | request | 0.13–0.25 s @64 K **[F]** |
| P2 | live prefix match | ids, `kvp.fed` → reuse | `kv_prefix` | P1 | `memcmp` | D | request | ~0.1 ms **[F]** |
| P3 | pin-snapshot restore | snapshot → DN state + logits | DN state, KV | P1 | memcpy done | D | request | 0–2.3 s **[F]** |
| P4 | disk prompt-cache restore | file → state + logits | DN state, KV, `pc_logit` | P1, no P3 | pread done | D | request | in P3 column |
| P5 | park/unpark + `reset_recurrent` | slot → zeroed state | DN conv/rec | no reuse | memset done | M | request | not timed **[U]** |
| P6 | `ensure_kv` | max_t → buffers | KV rows, stride | slot chosen | alloc + row copy | M | request | not timed **[U]** |
| P7 | per-request reset | — → `seen`, momentum | `seen`, `momentum_logits` | P5 | zeroed | I | request | small **[F]** |

P3/P4 are whole-state copies (DN state is 30 layers × 32 heads × 128 × 128
float = 63 MiB, plus KV rows). They are data-availability edges: prefill
cannot start until the state describes position `reuse`. **[F]** (source),
**[H]** (the 63 MiB figure is from config arithmetic, not a direct read).

### 2.3 Prefill — one S-row forward (`step_ex_control`)

`S = np − reuse` (up to ~65 K in the observed workload), `nlogits = 1`.

| id | task | in → out | shared state | prerequisite | completion | class | gran. | measured |
|---|---|---|---|---|---|---|---|---|
| F1 | embedding rows | ids → x[S,D] | `embed`/`vis_rows` | P5/P6 | rows written | M | row (OMP if S≥16) | 0.03–0.74 s **[F]** |
| F2 | `tier_rebuild_evicted` | evicted list → slots | expert slots | qt off | returns | — | — | no-op **[F]** |
| F3 | in-layer norm | x → nrm[S,D] | scratch | F1 / prior layer | rows written | M | row (currently serial) | inside layer **[H]** |
| F4a | full-attention prefill | nrm → tmp | KV cache | F3 | ctx written | M | cblas (serial) | 306–382 s total **[F]** |
| F4b | DeltaNet prefill | nrm → tmp | ring, rec | F3 | tmp written | M | channel / value head | 286–367 s total **[F]** |
| F5 | post-branch norm + residual | tmp, x → x | x | F4 | x updated | M | row/element (serial) | inside layer **[H]** |
| F6 | pre-MoE norm | x → nrm | scratch | F5 | rows written | M | row (serial) | inside layer **[H]** |
| F7 | router matmul | nrm → logits[S,256] | none | F6 | logits | M | output row (OMP) | 24–31 s total **[F]** |
| F8 | softmax + group top-k + renorm | logits → idx,val[S,8] | `seen`, `freq`, `rt_hist` | F7 | per row | M (per row) | row (`par_route` if S≥64) | inside router **[F]** |
| F9 | group pairs by expert | idx,val → per-expert lists | none | F8 | lists built | I | expert | inside MoE **[F]** |
| F10 | expert hold + readahead | expert id → slot | slot table, `g_pilot_mx`, page cache | F9 | slot held | D + R | expert | not separated **[U]** |
| F11 | gate/up matmul | rows, weights → G,U | slot bytes | F10 | rows written | M | 8-row group (OMP) | inside MoE **[F]** |
| F12 | silu(g)·u | G,U → H | scratch | F11 | H written | M | element | inside MoE **[F]** |
| F13 | down matmul | H, weights → Y | slot bytes | F12 | Y written | M | 8-row group (OMP) | inside MoE **[F]** |
| F14 | accumulate + release | Y, val → out | out, slot table | F13 | out updated, slot released | I (order) | expert | inside MoE **[F]** |
| F15 | shared expert (batched) | x → out | none | F6 | out updated | M | row block (OMP) | 36–44 s total **[F]** |
| F16 | post-MoE norm + residual | tmp, x → x | x | F14/F15 | x updated | M | row/element (serial) | inside layer **[H]** |
| F17 | final norm + lm_head | last row → logits | lm_head | last layer | logits | M | vocab (OMP) | 0.00–0.39 s **[F]** |
| F18 | `kv_prefix_record` | ids → fed[] | `kvp` | F4 | memcpy | D | request | ~µs **[F]** |
| F19 | prompt-cache store | state, logits → file | DN state, KV | F4 | write done | D | request | 1.1 s mean, 2.4 s @64 K **[F]** |
| F20 | pin save (if `pin=1`) | state, logits → snapshot | DN state, KV | F4 | write done | D | request | not measured **[U]** |

Notes:
- F3/F5/F6/F16 are plain `for (s…)` loops with no `#pragma omp`; at S≈38 K
  they are serial over rows even though each row is independent. **[F]**
- F4a is `cblas_sgemm` inside one call, so the OMP team is idle while
  Accelerate's own pool runs. **[F]**
- F10–F14 run **one expert at a time** over 256 experts per layer: the
  readahead for expert `e+1` is issued only when `e+1` is held, i.e. after
  `e`'s compute has finished. **[F]**

### 2.4 Decode — one forward of width S ∈ {1..6} (`q36_spec_step` → `step_ex`)

| id | task | in → out | shared state | prerequisite | completion | class | gran. | measured |
|---|---|---|---|---|---|---|---|---|
| D1 | sample token | logits → id | RNG, sampler | prior forward | id | M | vocab (serial) | ~1 ms **[H]** |
| D2 | lookup draft | history → k drafts | `sp->hist` | D1 | drafts | D | CPU only | cheap **[F]** |
| D3 | choose S=1 or verify | drafts, gate → S | gate stats | D2 | S | I | step | **[F]** |
| D4 | embedding | ids → x[S,D] | embed | D3 | rows | M | row | small |
| D5 | in-layer norm | x → nrm | scratch | D4 / prior layer | rows | M | row (serial) | inside layer |
| D6 | q/k/v projections | nrm → q,k,v | none | D5 | matrices | M | output row (3 OMP regions) | inside attn |
| D7 | qk-norm + RoPE | q,k → rotated | none | D6 | per head | M | head (serial per row) | inside attn |
| D8 | KV put | k,v → cache[t] | KV cache | D7 | rows written | M | head | small |
| D9 | score → softmax → context | q, KV[0..t] → ctx | scratch scores | D8 | ctx | M (ordered per head) | head × row-block (OMP) | 6.9 s (127 tok) **[F]** |
| D10 | o_proj + gate | ctx → tmp | none | D9 | tmp | M | output row (OMP) | inside attn |
| D11 | DeltaNet projections | nrm → qkv,z,b,a | none | D5 | matrices | M | output row (4 OMP regions) | 1.86 s **[F]** |
| D12 | causal conv | qkv, ring → conv | ring | D11 | conv, ring advanced | M | channel (serial on decode) | 0.16 s **[F]** |
| D13 | l2norm + recurrence | conv, state → outv, state′ | DN state | D12 | per head | M | 32 value heads (OMP) | 0.46 s wall **[F]** |
| D14 | gated norm + silu | outv, z → outr | none | D13 | per head | M | head (OMP) | in D13 bucket |
| D15 | out_proj | outr → tmp | none | D14 | tmp | M | output row (OMP) | 0.71 s with norm **[F]** |
| D16 | verify snapshot | state → snap[row] | snapshot buffers | D13 | memcpy | I (rollback support) | row × layer | not timed **[H]** |
| D17 | post-branch norm + residual | tmp, x → x | x | D10/D15 | x | M | row/element (serial) | inside layer |
| D18 | router matmul | nrm → logits | none | D17 | logits | M | output row (OMP) | 0.28 s **[F]** |
| D19 | top-k + renorm | logits → idx,val | `seen`,`freq` | D18 | per row | M | row (serial) | inside router |
| D20 | hold 8 experts | idx → slots | `g_pilot_mx`, page cache | D19 | slots held | D + R | expert (serial) | not separated **[U]** |
| D21 | gate/up | x, weights → G,U | slot bytes | D20 | rows | M | 8-row group (OMP) | 4.28 s wall **[F]** |
| D22 | silu(g)·u | G,U → H | scratch | D21 | elements | M | element (serial) | inside MoE **[H]** |
| D23 | down | H, weights → Y | slot bytes | D22 | rows | M | 8-row group (OMP) | 2.07 s wall **[F]** |
| D24 | ordered accumulate | Y,val → out | out | D23 | out | I (expert-id order) | expert (serial) | inside MoE **[H]** |
| D25 | shared expert | x → out | none | D17 | out | M | output row (3 OMP regions) | 0.62 s **[F]** |
| D26 | post-MoE norm + residual | tmp, x → x | x | D24/D25 | x | M | row/element (serial) | inside layer |
| D27 | final norm + lm_head | last row → logits | lm_head | last layer | logits | M | vocab (OMP) | 0.76 s **[F]** |
| D28 | logits post-process | logits → logits | none | D27 | — | M | vocab | no-op (non-muse) **[F]** |
| D29 | sample next | logits → id | RNG | D27 | id | M | vocab (serial) | in D1 |
| D30 | settle / rollback | acceptance → state | DN state, KV, snapshot | D29 | state at last kept row | I | verify | O(1) pointers **[F]** |
| D31 | control poll | stdin → STOP/CANCEL | pipe | per token | none | B | token | `select` ~0 **[F]** |
| D32 | SSE emit | token → bytes | UTF-8 buffer | D29 | bytes queued | I | token | small |
| D33 | verify forward (S=k+1) | drafts, x → logits[k+1] | snapshots, KV | D2 | k+1 rows done | M | forward (1..6 rows) | wall − ordinary phase time; 17–252 ms/row **[F]** |

D6–D15 are the 10 `full_attention` layers; D11–D15 are the 30
`linear_attention` layers. The two branches are mutually exclusive per layer.

**Verify forwards (D33) are the same D4–D27 tasks with S>1, but three things
change.** (i) The MoE dispatch leaves `moe_gq_decode` for `moe_gq_run`; the
gate/up and down matmuls leave the fused S==1 kernels for the 8-row
`gq_rows_f8` path once `S > GQ_FUSED_ROWS` (4). (ii) Attention is emitted as
`pre_attn`, not `dec_attn`. (iii) **No `exec_*` region describes verify MoE**
(§0.4), and the `decode_*` timers exclude it (§0.1.1), so the dominant cost of
a verify-heavy turn is invisible to the per-request fields. The DeltaNet
recurrence still runs once per row and each row snapshots the state before the
next row advances it (D16).

### 2.5 State maintenance and background

| id | task | in → out | shared state | class | measured |
|---|---|---|---|---|---|
| M1 | slot LRU bookkeeping | lookup/publish | `g_pilot_mx`, slot table | R | inside MoE |
| M2 | zero-copy fadvise | slot ranges | page cache | R | not separated |
| M3 | `pin_hot_experts` | freq → pins | slot table | I | off (`HOT=0`) **[F]** |
| M4 | `apply_resident` | seen → pins | slot table | I | off (`COLIBRI_RESIDENT` unset) **[F]** |
| M5 | `tier_rebuild_evicted` | evicted list | slots | — | no-op (no CUDA) **[F]** |
| M6 | KV growth copy | rows → new buffers | KV, stride | M | rare **[F]** |
| M7 | snapshot store | state → file | DN state, KV | D | 1.1 s mean **[F]** |
| M8 | prefix record | ids → fed[] | `kvp` | D | µs **[F]** |
| B1 | PILOT prefetch thread | predicted next-layer experts | slots | — | off (`g_pilot=0`) **[F]** |
| B2 | observer sampling | `ps`/`lsof` every 5 s | none | — | on **[F]** |

---

## 3. Dependency graphs

### 3.1 Request level

```text
HTTP ─► parse ─► auth ─► template ─► [queue: capacity 1] ─► slot ─► frame
                                                                    │
                     ┌──────────────────────────────────────────────┘
                     ▼
              tokenize ─► prefix/pin/disk match ─► (reuse) ─► prefill S rows
                                                                    │
                                              ┌─────────────────────┤
                                              ▼                     ▼
                                       pcache store          final norm + lm_head
                                                                    │
                                                                    ▼
                                                     decode loop (S=1 or verify)
                                                                    │
                                                          sample ─► SSE ─► client
```

### 3.2 Layer level (identical for prefill and decode; only S and the branch differ)

```text
x ──► in_LN ──► branch ──► +residual ──► post_LN ──► MoE ──► +residual ──► x'
       F3/D5    F4/D6-15    F5/D17       F6/D17      F7-15/    F16/D26
                                                     D18-25
```

The residual chain is the only edge between layers and it is mathematically
mandatory: layer `i+1` cannot start until layer `i`'s second residual is
complete. No layer pipelining is possible without changing the model. **[F]**

### 3.3 Attention branch (full-attention layers)

```text
        ┌─► q_proj ─► qk_norm ─► RoPE ─┐
nrm ────┼─► k_proj ─► qk_norm ─► RoPE ─┼─► KV put ─► score(q·K[0..t])
        └─► v_proj ───────────────────┘                │
                                                       ▼
                                                  softmax(row)
                                                       │
                                                       ▼
                                          ctx = Σ_t p[t]·V[t]   (ascending t)
                                                       │
                                                       ▼
                                            o_proj ─► ×sigmoid(gate)
```

- q/k/v projections are mutually independent (same `nrm`).
- `score` needs the current row in the KV cache; the engine writes it before
  the score loop (`q36_kv_put` precedes the traversal).
- `ctx` accumulation is chronologically ordered per head for bit-exactness.

### 3.4 DeltaNet branch (linear-attention layers)

```text
        ┌─► qkv_proj ─┐
        ├─► z_proj  ──┼─► conv(ring[t-3..t-1]) ─► l2norm ─► recurrence(S)
nrm ────┤             │                                        │
        ├─► b_proj  ──┤                                        ▼
        └─► a_proj  ──┘                              gated norm × silu(z)
                                                                 │
                                                                 ▼
                                                             out_proj
```

- The four projections are mutually independent.
- `conv` needs the carried ring; `recurrence` needs the carried matrix state
  and advances it in place — strict token order.
- A verify row snapshots the state before the next row advances it.

### 3.5 MoE block

```text
nrm ─► router matmul ─► softmax ─► group top-k ─► renormalise ─► idx[8],val[8]
                                                                      │
                                            ┌─────────────────────────┤
                                            ▼                         ▼
                                   hold e1..e8 (serial)        shared expert
                                            │                  (independent of
                                            ▼                   routing)
                                   gu(e)  [OMP over 8-row groups]
                                            │
                                            ▼
                                   silu(g)·u  (serial)
                                            │
                                            ▼
                                   down(e) [OMP over 8-row groups]
                                            │
                                            ▼
                                   accumulate in expert-id order (serial)
                                            │
                                            ▼
                                          out
```

### 3.6 Decode step with speculation

```text
logits(t-1) ─► sample t ─► lookup drafts d1..dk ─► verify S=k+1 rows
                                                        │
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                              accepted a drafts                  rejected k−a
                              keep rows 0..a                     rollback to a
                                       │                                 │
                                       └────────────► next step ◄─────────┘
```

Rollback swaps DeltaNet state pointers (O(1)) and rewinds `kv_len`; rejected
KV rows stay in the buffer and are overwritten by the next verify. **[F]**

---

## 4. Edge classification

| edge | from → to | class | why |
|---|---|---|---|
| E1 | layer i residual → layer i+1 | M | model definition |
| E2 | in_LN → branch | M | norm feeds both branches |
| E3 | branch → residual add | M | residual is a sum |
| E4 | x → q/k/v, dn qkv/z/b/a, shared expert | D | all read the same available `x` |
| E5 | k,v → KV put → score | M + I | score needs the current row; the write is placed before the loop |
| E6 | score → softmax → ctx | M | softmax over the row, ordered accumulation |
| E7 | ctx → o_proj | M | projection |
| E8 | ring → conv → recurrence | M | recurrent state |
| E9 | expert id → expert bytes | D | page-cache availability |
| E10 | gu → silu → down | M | elementwise then projection |
| E11 | experts → accumulate | I | expert-id order chosen for bit-identical sums |
| E12 | shared expert ← x only | none (independent) | does not read routing |
| E13 | post_LN → router → top-k | M | routing needs the layer input |
| E14 | top-k → expert hold | M | selection precedes fetch |
| E15 | OMP region end → next region start | B | `#pragma omp` fork/join |
| E16 | slot lookup/publish | R | `g_pilot_mx` mutex |
| E17 | request → engine | R | one KV slot, `capacity=1` |
| E18 | recurrence → snapshot memcpy | D + I | rollback support |
| E19 | final LN → lm_head → sample | M | logits |
| E20 | history → draft → verify width | D | speculation |
| E21 | acceptance → rollback | I | rejected rows undone |
| E22 | post-prefill state → pcache store | D | snapshot must match the state |
| E23 | fed ids → prefix reuse | D | state-validity contract |
| E24 | layer boundary → control poll | B | cancellation latency |

---

## 5. Independent-but-sequential tasks and early-available inputs

### 5.1 Genuinely independent, currently sequential

1. **Shared expert vs routed experts.** Both read the layer input `x`; the
   shared expert's three matmuls (D25) run *after* `moe_gq_run` returns. The
   CUDA path already overlaps them, the CPU path does not. **[F]**
2. **q, k, v projections.** Three separate OMP regions from the same `nrm`;
   they could share one region. **[F]**
3. **DeltaNet qkv, z, b, a projections.** Four separate OMP regions from the
   same `nrm`; the CUDA path fuses qkv+z, the CPU path does not. **[F]**
4. **Per-row norms and residuals (prefill).** `rmsnorm_row` and
   `q36_residual` are serial over `S`; each row is independent. At S≈38 K this
   is a serial tail of the layer. **[F]** (structure), **[H]** (share).
5. **lm_head for the verify rows.** `step_ex_control` loops `nlogits` rows and
   calls `matmul_d` per row; the rows are independent and could be one
   batched call. **[F]**
6. **Prefill expert readahead.** Expert `e+1`'s `WILLNEED` is issued only when
   `e+1` is held, i.e. after `e` has been computed. A one-expert-ahead hint
   would overlap readahead with compute. **[F]** (ordering), **[H]** (gain).
7. **pcache store vs first decode steps.** The store runs after prefill and
   before decode; it is a 1–2.4 s serial write. If the state were copied to a
   buffer first, the disk write could overlap decode. **[F]** (ordering),
   **[U]** (copy cost).
8. **Verify snapshot memcpy vs later rows.** Row `r`'s snapshot is copied
   immediately after row `r`'s recurrence, on the master, before row `r+1`.
   ~63 MiB per verify row (2 MiB × 30 layers). **[H]** (size from config),
   **[F]** (placement).

### 5.2 Inputs available before their consumer runs

| input | available at | consumed at | gap |
|---|---|---|---|
| `x` (layer input) | layer start | q/k/v, dn projections, shared expert | several regions |
| router logits | post-LN | top-k | immediate |
| top-k ids | top-k | expert hold | immediate |
| expert bytes | mmap (any time) | first page touch in gu | could be pre-faulted a layer early |
| last row's hidden | last layer's residual | final norm + lm_head | immediate |
| sampled token | sample | draft lookup | immediate |
| token ids | tokenize | prefix record | after prefill (invariant) |
| post-prefill state | last prefill layer | pcache store | before decode |
| next token's draft | sample + history | verify width | before the next forward |

---

## 6. Overlap assessment

### 6.1 Master serial duties

| duty | location | current cost | could overlap with | blocker |
|---|---|---|---|---|
| router top-k | D19 | E×K scan, small | nothing (barrier anyway) | result needed before hold |
| hold 8 experts | D20 | 8 mutex + fadvise | shared expert (independent) | code order |
| silu(g)·u | D22 | n×I elements | the gu region's tail | separate pass |
| ordered accumulate | D24 | n×D | nothing exact | bit-identical order |
| per-row norms/residuals | F3/F5/F6/F16 | serial over S | each other (independent rows) | no OMP |
| DeltaNet conv (decode) | D12 | 8192 channels serial | recurrence of the previous head? | recurrence needs full conv |
| sampling | D1/D29 | 248 K scan | — | needs logits |
| draft lookup | D2 | n-gram scan | — | needs token |
| pcache store | F19 | 1–2.4 s | decode | state must be snapshotted first |

### 6.2 Expert loading

- Decode: all 8 experts are held before the gu region, so 8 `WILLNEED`s are
  issued together; the faults happen inside gu/down. Lead time is one region.
- Prefill: experts are held and computed **one at a time**; lead time is
  effectively zero for the expert being computed.
- The OS page cache is shared with everything else; memory pressure can evict
  pages between the hint and the touch. **[H]**
- PILOT (off) is the existing mechanism for predicting the *next layer*'s
  experts from the current residual; it is approximate and therefore cannot
  be used where bit-exactness depends on residency (the code disables lookup
  speculation under a partial CUDA tier for this reason). **[F]**

### 6.3 Memory preparation

- `reset_recurrent` (memset 63 MiB) on a cold start must precede prefill; it
  cannot overlap the first layer.
- `ensure_kv` growth copies rows per head; it must precede prefill.
- Verify snapshot memcpy must follow the row's recurrence and precede the
  next row; it cannot overlap the recurrence that produces it, but it could
  overlap the *next* row's projections if the state were double-buffered.
- `tier_rebuild_evicted` is a no-op without a CUDA tier.

### 6.4 Cache operations

- Live prefix match is a `memcmp` over `len` ints — negligible.
- Disk prompt-cache restore/store are the only large I/O; restore is on the
  critical path to prefill, store is not on the critical path to the first
  token but delays the next turn if the client waits.
- KV prefix record is a memcpy of `S` ints.
- Slot bookkeeping under `g_pilot_mx` is a shared resource; measured
  `dec_moe_gu` utilisation of 57 % (lowest of the regions) is consistent with
  serialisation or imbalance around the hold loop. **[H]**

---

## 7. Granularity limits

| unit | currently exploited? | natural independent work | limit |
|---|---|---|---|
| token | yes, via verify S=1..6 | rows of a verify; separate requests | one KV slot; no cross-request batch |
| layer | no | none | residual chain is mandatory |
| expert | yes | 8 per token, 256 per layer | one expert's matmul per OMP region in prefill |
| head | yes | 16 q / 2 kv; 32 dn value heads | per-head reductions are ordered |
| matrix | partly | q/k/v; dn qkv/z/b/a; gate/up | each is its own OMP region |
| row-block | yes | 8 rows (`gq_rows_f8`), 16-row groups | `GQ_FUSED_ROWS = 4` switches kernel regime at S>4 |
| smaller | no | per-row dot, per-element silu | barrier cost dominates |

`GQ_FUSED_ROWS = 4` is a hard implementation boundary: a verify of 5–6 rows
leaves the fused decode kernels for the prompt-row kernels on **every** dense
matrix, not only the experts. Whether that makes S=5–6 disproportionately
expensive is a measurable hypothesis, not yet measured. **[F]** (constant),
**[H]** (cost).

---

## 8. Established facts, hypotheses, unexplored

### 8.1 Established facts

- Decode is a sequence of forwards of width 1..6, not always 1; prompt-lookup
  speculation is on by default. The `dec_dn_rec` count is
  `30 × (ordinary + verify rows)`.
- The per-request `decode_*` fields cover only the S==1 forwards: `tm_add`
  routes `S>1` to `g_tm_pre`, so verify-forward time is in no per-request
  decode field. `decode_engine_tokens` is the S==1 forward count.
- Verify attention is accounted under `pre_attn`; verify MoE has **no**
  `exec_*` region at all. `exec_dec_moe_gu_calls / 40` equals the ordinary
  forward count exactly.
- `XPRE_MOE` is compiled out for every format: `ggml_quants.h` is reached
  through `st.h → st_gguf.h → gguf.h` at `qwen36.c:113`, before the hook
  declarations (126–129) and the `#define` (130). This is the root cause of the
  "prefill MoE hook did not fire" gap, not an IQ2 property.
- Over 111 instrumented real-agent turns, speculation ran at 1.00–4.07
  tokens/forward (median 1.49) with 0–90 % acceptance (median 68.5 %) and
  3–2150 gate declines; verify work was 1–99 % of the decode wall (median
  62 %), and the verify-share/wall-gap correlation is 0.965.
- Experts are zero-copy mmap; `cap = 8 = topk`; the "load" is pointer +
  fadvise, and page faults occur inside the matmul.
- Prefill is one S-row forward; cold long prompts cost 30–41 ms/token, with
  MoE ≈ 45 %.
- Decode attention is linear in context on the ordinary forward (13 ms at
  4.6 K → 77 ms at 20.6 K).
- Instrumented decode regions use 57–66 % of the 6-thread team on the two
  MoE regions and attention; the DeltaNet recurrence uses 43 %.
- `rmsnorm_row`, `q36_residual` and the decode conv are serial loops with no
  OMP.
- `q/k/v` and `dn qkv/z/b/a` are separate OMP regions; the shared expert runs
  after the routed experts on the CPU.
- `pcache store` is a serial 1–2.4 s write after prefill.
- `decode_step_s` is always 0 in serving: `g_tm_step` is not wrapped around
  `q36_spec_step` in `serve_one_turn`.
- PILOT, HOT pinning, resident pinning, CUDA/Vulkan tiers and Metal IQ2 are
  all off in the canonical configuration.

### 8.2 Hypotheses (need measurement)

- The ~500 OMP fork/join regions per decode token (≈13 per linear-attention
  layer: `dn_qkv`, `dn_z`, `dn_b`, `dn_a`, recurrence, gated norm, `dn_out`,
  router, gu, down, shared ×3; ≈11 per full-attention layer: q, k, v,
  score/context, o, router, gu, down, shared ×3; plus lm_head) cost a
  measurable fraction of the 34–43 % unassigned capacity.
- Verify snapshot memcpy is a material share of DeltaNet decode time
  (~63 MiB per verify row). The arithmetic bounds it: 231 rows × 63 MiB ≈
  14.5 GB, so even at 10 GB/s it is ≤2.5 % of turn 03:08's 58 s verify time;
  it is more likely minor than dominant. **[H]**
- Verify widths 5–6 pay a kernel-regime penalty from `GQ_FUSED_ROWS = 4`.
- The 03:08 turn's 2.6× per-forward slowdown at the same 21 K context as 03:07
  is page-cache pressure from 231 verify rows touching many more expert pages,
  or thermal/other system load. It is not explained by width alone. **[H]**
- Speculation's net benefit depends on the fixed per-forward overhead: a verify
  row costs roughly the same as an ordinary row's per-row work, so it wins only
  when the saved steps' overhead exceeds the rejected rows' work. The crossover
  is not located. **[H]**
- Overlapping the shared expert with the routed experts would remove a
  measurable serial tail: the CUDA path already places it between `qt_issue`
  and `qt_take` so it hides behind the expert group, and the source records
  3.7–4.0 ms/token for it on the CPU at 35B. The CPU-only path has no such
  overlap, so the tail is present here. **[F]** (structure and CPU cost),
  **[H]** (recoverable share on this host).
- A one-expert-ahead readahead in prefill MoE would reduce page-fault stalls.
- Serial per-row norms/residuals are a visible share of long-prompt prefill.
- `g_pilot_mx` contention or expert imbalance explains the lower `dec_moe_gu`
  utilisation.

### 8.3 Unexplored

- Cross-request batching (`KV_SLOTS>1`, `serve_mux`) — exists but off; would
  turn the queue serialisation into independent rows.
- PILOT prefetch on this host, with a measured useful-overlap fraction.
- Row-level expert prefetch inside the prefill MoE expert loop.
- Double-buffered DeltaNet state to overlap snapshot copies.
- Overlapping pcache store with decode via a staging buffer.
- Instrumenting `moe_gq_run` — the prefill and verify MoE path — by fixing the
  include order and adding an `XPRE_MOE` hook. This is the first measurement
  this map calls for, but it is a code change and needs an authorised
  maintenance window.
- Locating the speculation crossover by measuring fixed per-forward overhead
  (sampling, draft, barrier) against per-row work.
- P-core/E-core residency and its effect on barrier pacing (needs a
  privileged profiler).
- Hardware counters to separate compute from memory stalls inside the
  regions.
- Any change to the numerical order (E11, E6) — deliberately out of scope.

---

## 9. Observability gaps

1. Verify-step MoE (`moe_gq_run` with S>1) emits no `exec_*` region, and the
   `XPRE_MOE` hook that would cover it is compiled out: `ggml_quants.h` is
   reached at `qwen36.c:113` through `st.h → st_gguf.h → gguf.h`, before the
   hook declarations (126–129) and `#define Q36_EXEC_MOE_HOOKS 1` (130). On a
   verify-heavy turn this is the dominant unmeasured term (~44 s of the 66.7 s
   wall in turn 03:08).
2. The per-request `decode_*_s` timers cover only the S==1 forwards; verify
   work is routed to `g_tm_pre` and never reported per request.
3. `decode_step_s` is always 0 in serving: `g_tm_step` is wrapped only around
   `tf_nll`, not around `q36_spec_step` in `serve_one_turn`.
4. The GGUF decode path does not separate expert load from compute;
   `decode_expert_fetch_s` and `decode_expert_compute_s` are 0 because they
   are only wired to `moe_xf_run`.
5. Serial glue (norms, residuals, silu, accumulate, sampling, snapshot
   memcpy) has no per-task timer.
6. Barrier time is not directly measurable; `capacity − body` is an upper
   bound that also includes stalls and imbalance.
7. Page-fault time inside a matmul is invisible to the phase timers.
8. `reset_recurrent`, `ensure_kv` growth and pin save are untimed.
9. P/E core residency is not exposed by public `ps` on macOS.

The existing per-request fields can still be used as a *lower bound* on
decode work: `decode_engine_tokens` and the six `decode_*_s` fields are exact
for the S==1 path, and the five live exec regions are exact for their own
loops. The gap to the gateway wall is verify-forward work plus overhead.

---

## 10. Guardrails honoured

- The live server was not interrupted, killed or restarted.
- `canonical.sh` was not run against it.
- No scheduler, worker-allocation, execution-strategy or optimisation change
  was made.
- IQ2_XXS, MTP off, prompt cache on and the correctness gates are unchanged.
- The only repository change from this pass is this document.
