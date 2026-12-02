# C30d — Catalogue of mathematically independent tasks executed sequentially

**Status:** Investigation only. No code, scheduler, worker allocation, execution
strategy, environment or serving state was changed. No process was started,
stopped or restarted; `canonical.sh` was not run.
**Date:** 2026-12-01
**Parent map:** `docs/experiments/C30C_TASK_DEPENDENCY_MAP.md` (C30c).
**Scope:** the canonical IQ2_XXS `.colibri` GGUF-link container served by
`c/qwen36` on the Apple M4 host, `OMP_NUM_THREADS=6`, `--ctx 80000`,
`Q36_MTP=0`, prompt cache on, `COLI_TIMERS=1`, `KV_SLOTS=1`,
`Q36_EXEC_PROFILE=1` (observation only).

**Purpose.** Enumerate every task that is mathematically independent of the
tasks around it but is executed sequentially today, with the evidence needed by
a *later* partitioning/execution redesign. This is a catalogue, not a design
proposal: it contains no scheduling recommendation and no code change.

---

## 0. How to read this catalogue

Every entry records exactly the ten requested fields. Two conventions:

- **Why it is currently sequential** begins with the C30c five-class letter:
  `M` mathematically mandatory · `D` data availability · `R` shared resource ·
  `I` implementation-imposed sequencing/ordering · `B` synchronisation/barrier.
  The phrase after the letter is the *actual* reason found in the source, not a
  restatement of the dependency.
- **Evidence** names the source line(s) actually read and marks the claim
  `MEASURED` (a C30c measurement) or `INFERRED` (source structure or arithmetic
  reasoning). "Earliest valid execution point" is always analytic from source;
  it is not a measurement.

A task is listed when the work it does is mathematically independent of some
other work that could already have run, but the source runs it later. Tasks
whose ordering is the model definition itself (layer `i+1` needs layer `i`'s
residual; recurrence row `t+1` needs row `t`'s state) are listed only where they
*also* contain independent sub-work (rows, heads, matrices, experts).

### 0.1 Configuration facts used below

From C30c §0–§7 unless a source line is given:

| fact | value | source |
|---|---|---|
| layers with MoE | 40 | C30c §0.4 (`exec_dec_moe_gu_calls / 40`) |
| full-attention layers | 10 | C30c §2.4 notes |
| DeltaNet (linear-attention) layers | 30 | C30c §2.4 notes |
| routed experts per layer | 256 | C30c §5.1, §7 |
| top-k / expert cache slots per layer | 8 / 8 | C30c §0.2 |
| OMP team | 6 | C30c scope |
| prefill forward | one S-row forward, `S = np − reuse` | C30c §2.3 |
| decode forward | width `S ∈ {1..6}`, `GQ_FUSED_ROWS = 4` | C30c §2.4, §7 |
| `GQ_FUSED_ROWS` | 4 | `c/ggml_quants.h:1409` |
| q heads / kv heads | 16 / 2 | C30c §7 |
| DeltaNet value heads | 32 | C30c §2.4 (D13) |
| per-forward hidden rows | `S` rows of `D` | `step_ex` |

`tm_add` routes `S == 1` to the decode accumulators and `S > 1` to the prefill
accumulators (`c/qwen36.c:1662`), which is why every decode cost in C30c is a
per-ordinary-forward cost and verify cost appears only as the wall gap.

---

## 1. Phase 0 — request preparation (request-scoped, layer-independent)

All of Phase 0 is independent of the model's layer graph and, except for the
state-restore tasks, independent of each other. It runs on the engine's master
thread before the first forward.

### T-PREP-01 — Tokenize the prompt
- **Responsibility / computes:** prompt text → token ids (`encode_text`).
- **Prerequisites:** request payload accepted (C30c R1–R5).
- **Earliest valid execution point:** as soon as the payload bytes exist.
- **Current execution point:** `q36_serve_start`, request phase, `c/qwen36.c:9886`.
- **Why sequential:** `I` — single call on the master thread; nothing else is
  running in the engine for this request yet.
- **Concurrency potential:** across requests only (a second request is refused
  admission while one is active); not across layers/tokens.
- **Shared-resource constraints:** tokenizer tables (read-only); `capacity=1`
  admission queue (C30c R4).
- **Cost/scale:** 0.13–0.25 s at 64 K prompt tokens (C30c P1).
- **Evidence:** `c/qwen36.c:9886`, `encode_text` at `:632`; `tokenize_s` field in
  the `DONE` line (`:10222`). **MEASURED**.

### T-PREP-02 — Park / unpark a conversation
- **Responsibility / computes:** copies the parked conversation's KV rows and
  DeltaNet state aside so a short interleaved request can run, then restores it.
- **Prerequisites:** the conversation's state exists and its token record is
  valid; the new request is shorter than the parked one.
- **Earliest valid execution point:** after the prompt is tokenized (`T-PREP-01`)
  and before the reuse decision.
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:10021`; helper
  `q36_park` at `:8416`.
- **Why sequential:** `R` — it moves the single mutable model state the engine
  owns; `KV_SLOTS=1`.
- **Concurrency potential:** none within a slot; would become cross-request
  independence only under `KV_SLOTS>1` (C30c §8.3).
- **Shared-resource constraints:** `m->K/V`, `m->DN_rec`, `m->DN_conv`,
  `m->kvp`, `m->ring_pos`; the single KV/park arena.
- **Cost/scale:** not timed (C30c P5, `[U]`); scales with parked rows × layers.
- **Evidence:** `c/qwen36.c:10021`, `:8416`, `:8408`. **INFERRED** (share).

### T-PREP-03 — Size / grow the KV cache
- **Responsibility / computes:** `ensure_kv` — allocates `max_t` rows per head
  and, on growth, copies existing rows per head and grows the prefix record.
- **Prerequisites:** `np + max_tok` known from `T-PREP-01`.
- **Earliest valid execution point:** immediately after prompt length is known;
  before any row is written or matched.
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:9922`; definition
  `:8945-9063`; per-head copy loop `:9045-9051`; `kv_prefix_alloc` `:9060`.
- **Why sequential:** `M` — the buffers must exist and their stride must be
  fixed before attention or the prefix record can address rows.
- **Concurrency potential:** the per-head copy is independent across heads and
  could be row/head-parallel; the allocation itself is not.
- **Shared-resource constraints:** `m->K[]`, `m->V[]`, `m->max_t` (row stride),
  `m->kvp`, `m->ring_pos`.
- **Cost/scale:** rare (growth only); the copy is `heads × rows × kdim`; C30c M6
  marks it "rare" and untimed.
- **Evidence:** `c/qwen36.c:8945-9063`, `:9045-9051`, `:9060`. **INFERRED**
  (cost), **MEASURED** (rarity, C30c M6).

### T-PREP-04 — Live prefix match
- **Responsibility / computes:** `kv_prefix_reuse` — `memcmp` of the recorded
  fed ids against the new prompt, returning the reusable length or 0.
- **Prerequisites:** `m->kvp.fed[0..len)` describes the current state; ids known.
- **Earliest valid execution point:** after tokenize and after `ensure_kv`
  (which may clear the record).
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:9932`; definition
  `c/kv_prefix.h:124-129`.
- **Why sequential:** `D` — the state-validity contract: reuse is all-or-nothing
  and cannot rewind (C30c E23).
- **Concurrency potential:** none meaningful; it is a single `memcmp` over
  `len` ints. It is *independent of* the snapshot restores below, which run
  after it only because the live check is tried first.
- **Shared-resource constraints:** `kv_prefix` record only.
- **Cost/scale:** ~0.1 ms (C30c P2); O(len).
- **Evidence:** `c/kv_prefix.h:124`, `c/qwen36.c:9932`; `prefix_match_s`
  (`:10222`). **MEASURED**.

### T-PREP-05 — Pin-snapshot restore
- **Responsibility / computes:** `pin_restore` — restores DeltaNet state and the
  saved logits row from a pinned snapshot.
- **Prerequisites:** a pin exists for a prefix of these ids; `ensure_kv` has not
  discarded the rows (`kv_prefix_holds`).
- **Earliest valid execution point:** after `T-PREP-03`; logically independent
  of `T-PREP-04` (it is tried *always*, per the comment at `:9966`).
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:9974`; definition
  `:8315`; `kv_prefix_holds` at `c/kv_prefix.h:144`.
- **Why sequential:** `I` — the code order tries live reuse, then pin, then
  disk; the pin attempt needs its own state copies and overwrites the same
  buffers.
- **Concurrency potential:** independent of the disk-cache lookup below
  (different sources, same destination buffers ⇒ last writer wins); not parallel
  in practice without two state copies.
- **Shared-resource constraints:** `m->DN_rec/DN_conv` (30 × 32 × 128 × 128
  float ≈ 63 MiB per state), KV rows, `g_pin_logit`.
- **Cost/scale:** 0–2.3 s (C30c P3); `snapshot_restore_s` at `:10019`.
- **Evidence:** `c/qwen36.c:9974`, `:8315`; `c/kv_prefix.h:144`. **MEASURED**.

### T-PREP-06 — Disk prompt-cache restore
- **Responsibility / computes:** `q36_pcache_restore` — reads a state snapshot
  file and, on full-length match, its logits row.
- **Prerequisites:** no live reuse and no pin took the request; prompt cache
  enabled and untranslated ids; `ensure_kv` done.
- **Earliest valid execution point:** after `T-PREP-03`; independent of
  `T-PREP-05`'s *decision* but writes the same state buffers.
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:10004`; definition
  `:8782`.
- **Why sequential:** `I` + `R` — a fallback chain in code order; the restore
  overwrites the single host state.
- **Concurrency potential:** the file `pread` is independent of CPU work and
  could overlap the live/pin decisions; not overlapped today.
- **Shared-resource constraints:** `m->DN_rec/DN_conv`, KV rows, `pc_logit`.
- **Cost/scale:** included in the 0–2.3 s restore column (C30c P4); 9.5 % of 200
  observed requests came from disk (C30c §0.3).
- **Evidence:** `c/qwen36.c:10004`, `:8782`; `snapshot_restore_s` (`:10019`).
  **MEASURED** (outcome share), **INFERRED** (per-file cost).

### T-PREP-07 — Reset recurrent state and per-request counters
- **Responsibility / computes:** `reset_recurrent` zeroes the 30 DeltaNet
  recurrence matrices and conv rings and clears the prefix record; then `seen`,
  `momentum_logits`, `first_step` are zeroed per request.
- **Prerequisites:** no reuse took the request (`reuse == 0`).
- **Earliest valid execution point:** after the reuse decision; before layer 0.
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:10022` and
  `:10028-10032`; definition `:8344-8363`.
- **Why sequential:** `M` — every later row reads or advances this state; a
  non-zero state is a wrong answer.
- **Concurrency potential:** the memset is independent across the 30 layers and
  across `m->seen`/`momentum_logits`; it is one serial memset loop today.
- **Shared-resource constraints:** `m->DN_rec[]`, `m->DN_conv[]`, `m->kvp`,
  `m->ring_pos`, `m->seen`, `m->momentum_logits`; GPU mirrors invalidated
  (`dn_gpu_invalidate`, `:8362`).
- **Cost/scale:** ~63 MiB of memset on a cold start (C30c §6.3); not timed
  (C30c P5).
- **Evidence:** `c/qwen36.c:8344-8363`, `:10022`, `:10029-10032`. **INFERRED**
  (size/share from config arithmetic).

---

## 2. Phase 1 — prefill (one S-row forward)

`step_ex_control` → `layers_forward_control` (`c/qwen36.c:7558`) over
`layer_begin..layer_end`. `S = np − reuse`, `nlogits = 1`.

### 2.1 Row-parallel work before the layer chain

#### T-PREF-01 — Embedding gather
- **Responsibility / computes:** token id → `x[s, D]` hidden row (`q36_embed_row`).
- **Prerequisites:** ids (`T-PREP-01`) and a usable slot/state (`T-PREP-03/07`).
- **Earliest valid execution point:** as soon as ids are known; rows are
  independent of each other and of all model layers.
- **Current execution point:** `step_ex_control`, prefill, before layer 0,
  `c/qwen36.c:7802-7803`; row decoder `:7715-7731`.
- **Why sequential:** `I` — one `omp parallel for` guarded by `if (S >= 16)`;
  below 16 rows it is serial by scheduling choice, and one call covers all rows.
- **Concurrency potential:** across prompt rows (already parallel at `S ≥ 16`);
  across requests; not across layers (there are none yet).
- **Shared-resource constraints:** read-only `embed_h`/`embed_gq`/`embed`
  tables; `vis_rows` for image placeholders; output `x[S,D]`.
- **Cost/scale:** 0.03–0.74 s on cold 34–39 K prompts (C30c F1);
  `prefill_embedding_s` (`:10223`).
- **Evidence:** `c/qwen36.c:7802-7803`, `:7715`; `prefill_embedding_s`.
  **MEASURED**.

### 2.2 Layer-ordered: attention branch (10 full-attention layers)

Each entry runs per layer `i`, inside `layers_forward_control`; layer `i+1`
cannot begin until `T-PREF-25` completes (C30c E1).

#### T-PREF-02 — In-layer RMSNorm
- **Responsibility / computes:** `nrm[s,:] = rmsnorm(x[s,:], in_ln)` for every row.
- **Prerequisites:** layer input `x` complete (`T-PREF-01` or prior layer's
  second residual).
- **Earliest valid execution point:** the moment `x[S,D]` is written; every row
  is independent.
- **Current execution point:** `layers_forward_control`, each layer, first
  statement, `c/qwen36.c:7567`; `rmsnorm_row` `:2679-2687`.
- **Why sequential:** `I` — plain `for (s…)` with no `#pragma omp`
  (C30c §2.3 note, `[F]` structure).
- **Concurrency potential:** across all `S` rows, fully independent; across
  layers no. Also independent of the branch it feeds only in the sense that both
  branches read the same finished `nrm`.
- **Shared-resource constraints:** `nrm[S,D]` scratch (one buffer per forward).
- **Cost/scale:** inside the layer; C30c marks the share `[H]`. At S ≈ 38 K this
  is a serial tail over rows (C30c §5.1 item 4).
- **Evidence:** `c/qwen36.c:7567`, `:2679`; no `omp` on the loop. **INFERRED**
  (share), **MEASURED** (structure).

#### T-PREF-03 — q / k / v projections
- **Responsibility / computes:** three independent matmuls from the same `nrm`:
  `q[nrm·Wq]`, `k[nrm·Wk]`, `v[nrm·Wv]`.
- **Prerequisites:** `T-PREF-02`.
- **Earliest valid execution point:** immediately after the norm; all three read
  only `nrm` and their own weights.
- **Current execution point:** `attention`, per full-attention layer,
  `c/qwen36.c:5601-5603` (three `matmul_d` calls; each opens its own OMP region).
- **Why sequential:** `I` — three separate calls/regions; nothing requires order
  (C30c §5.1 item 2, E4).
- **Concurrency potential:** across the three matrices (and across output rows
  within each); not across layers.
- **Shared-resource constraints:** `q/k/vv` output buffers; OMP team (each
  `matmul_d` forks/joins).
- **Cost/scale:** part of prefill attention's 296–382 s (C30c F4a); the q/k/v
  split is not separately timed (C30c §9.5).
- **Evidence:** `c/qwen36.c:5601-5603`; C30c §5.1 item 2. **MEASURED** (phase
  total), **INFERRED** (per-projection).

#### T-PREF-04 — q split into query and gate
- **Responsibility / computes:** per head, copies the first `hd` lanes to
  `query` and the next `gate_dim` lanes to `gate`.
- **Prerequisites:** `T-PREF-03` (q written).
- **Earliest valid execution point:** after q is written; per (row, head).
- **Current execution point:** `attention`, `c/qwen36.c:5607-5613`.
- **Why sequential:** `I` — serial `for (s…) for (hh…) memcpy`; per-row/per-head
  independent.
- **Concurrency potential:** across rows × heads; a pure copy with no reduction.
- **Shared-resource constraints:** `query[S·H·hd]`, `gate[S·H·gate_dim]`.
- **Cost/scale:** `S × H` small memcpys; not timed.
- **Evidence:** `c/qwen36.c:5607-5613`. **INFERRED**.

#### T-PREF-05 — qk-norm and RoPE
- **Responsibility / computes:** per-head RMSNorm on q and k, then rotary
  embedding at each row's position (partial/mrope/zt variants).
- **Prerequisites:** `T-PREF-04` and `T-PREF-03` (k); position = `pos_base + s`.
- **Earliest valid execution point:** per (row, head) as soon as that head's q/k
  are written.
- **Current execution point:** `attention`, `c/qwen36.c:5620-5643`.
- **Why sequential:** `I` — serial loops over rows and heads; each head is
  independent (C30c D7).
- **Concurrency potential:** across heads and rows; a head's norm+rotate touches
  only its own `hd`/`kvd` lanes.
- **Shared-resource constraints:** `query`, `k` in place; rotation tables.
- **Cost/scale:** inside attention; not separately timed.
- **Evidence:** `c/qwen36.c:5620-5643`. **INFERRED**.

#### T-PREF-06 — KV put
- **Responsibility / computes:** writes the step's k/v rows into the KV cache at
  `pos_base + s` for each kv head.
- **Prerequisites:** `T-PREF-05` (rotated k) and v from `T-PREF-03`.
- **Earliest valid execution point:** per (row, kv head) once that row's k/v are
  rotated; the score of row `s` needs rows `0..s`.
- **Current execution point:** `attention`, `c/qwen36.c:5654-5659`; ring variant
  `:5846-5856`; `q36_kv_put` `:1722`.
- **Why sequential:** `M` + `I` — the write must precede the read of the current
  row (C30c E5); the code writes **all** S rows before the score traversal,
  which is an ordering choice: row `s` only needs rows `≤ s`.
- **Concurrency potential:** across rows and kv heads; the per-row write is
  independent of later rows' computations.
- **Shared-resource constraints:** `m->K[layer]`, `m->V[layer]` (row-indexed,
  head-major); optional fp16 rounding `kv16_round` at `:5646`.
- **Cost/scale:** `S × KV heads × kvd` writes; small vs attention; not timed.
- **Evidence:** `c/qwen36.c:5654-5659`, `:5646`, `:1722`; C30c §3.3, E5.
  **INFERRED** (cost), **MEASURED** (structure).

#### T-PREF-07 — Score → softmax → context
- **Responsibility / computes:** for each query head, `score[t] = q·K[t]·scale`,
  row softmax, then `ctx = Σ_t p[t]·V[t]` ascending in `t`.
- **Prerequisites:** the KV rows for the positions read (`T-PREF-06`); q from
  `T-PREF-05`.
- **Earliest valid execution point:** row `s` once K/V rows `0..s` exist — i.e.
  it could begin before the last prompt row's KV put.
- **Current execution point:** `attention`: Accelerate `q36_attn_prefill_sgemm`
  at `:5671-5677` (serial, cblas pool), else row-block path `:5678-5748`
  (`XPRE_ATTN`), else generic `:5789-5845`.
- **Why sequential:** `I` — the block path forks once over
  `(head, row-block)` after all puts; the sgemm path is one serial call whose
  thread pool is Accelerate's, leaving the OMP team idle (C30c §2.3 note).
- **Concurrency potential:** across `(head, row-block)` (already OMP in the
  row-block path); across rows within the score pass; not across the
  chronological `t` accumulation of one row (bit-exactness, C30c E6).
- **Shared-resource constraints:** per-thread score scratch
  `rbn × nth × kv_cap` (`:5695`); `m->K/V`.
- **Cost/scale:** 296–382 s on cold 34–39 K prompts (C30c F4a); `pre_attn`
  measured 0.561 s / 90 calls in the verify turn, 78.4 % body utilisation
  (C30c §1.1).
- **Evidence:** `c/qwen36.c:5671-5748`, `:5789-5845`; C30c §1.1, §2.3.
  **MEASURED**.

#### T-PREF-08 — o_proj and output gate
- **Responsibility / computes:** `attn_out = W_o · (ctx · sigmoid(gate))`.
- **Prerequisites:** `T-PREF-07` (ctx) and the gate from `T-PREF-04`.
- **Earliest valid execution point:** per row once its ctx is complete.
- **Current execution point:** gate apply `c/qwen36.c:5878-5881` (serial), then
  `matmul_d(out, ag, &l->o, S, H*hd, D)` `:5882`.
- **Why sequential:** `M` for gate→project; `I` for the serial gate loop over
  `S × H × hd`.
- **Concurrency potential:** across rows; the gate multiply is elementwise
  independent.
- **Shared-resource constraints:** `ag[S·H·hd]`, `out[S,D]`.
- **Cost/scale:** inside attention; not separately timed.
- **Evidence:** `c/qwen36.c:5878-5882`. **INFERRED**.

### 2.3 Layer-ordered: DeltaNet branch (30 linear-attention layers)

`deltanet` at `c/qwen36.c:7076`.

#### T-PREF-09 — DeltaNet qkv and z projections
- **Responsibility / computes:** `qkvb = x·W_qkv`, `zb = x·W_z`.
- **Prerequisites:** `T-PREF-02` (same `nrm`).
- **Earliest valid execution point:** immediately after the norm; the two
  matmuls are independent of each other.
- **Current execution point:** `deltanet`, `c/qwen36.c:7158-7159` (two
  `matmul_d` calls, hence two OMP regions).
- **Why sequential:** `I` — separate calls; the CUDA path already fuses qkv+z
  into one interleaved block (C30c §5.1 item 3).
- **Concurrency potential:** across the two matrices and across rows.
- **Shared-resource constraints:** `qkvb[B·conv_dim]`, `zb[B·value_dim]`, OMP
  team.
- **Cost/scale:** DeltaNet prefill total 286–367 s (C30c F4b).
- **Evidence:** `c/qwen36.c:7158-7159`; C30c §5.1 item 3. **MEASURED** (phase),
  **INFERRED** (split).

#### T-PREF-10 — DeltaNet b and a projections
- **Responsibility / computes:** `bb = x·W_b`, `ab = x·W_a` (per value head).
- **Prerequisites:** `T-PREF-02`.
- **Earliest valid execution point:** immediately after the norm; independent of
  `T-PREF-09`.
- **Current execution point:** `deltanet`, `c/qwen36.c:7161-7162`.
- **Why sequential:** `I` — two more serial calls; small width (`vh`).
- **Concurrency potential:** across the two matrices and rows; each is only
  `H → vh` wide.
- **Shared-resource constraints:** `bb[B·vh]`, `ab[B·vh]`.
- **Cost/scale:** four projections are C30c D11; b/a are the smallest.
- **Evidence:** `c/qwen36.c:7161-7162`. **INFERRED**.

#### T-PREF-11 — Causal conv over the block
- **Responsibility / computes:** depthwise conv1d over `conv_dim` channels with
  the carried ring, then SiLU.
- **Prerequisites:** `T-PREF-09` (qkv) and the carried ring of the previous
  block/token.
- **Earliest valid execution point:** per channel, once its qkv block exists;
  per row in ascending order (the ring is carried).
- **Current execution point:** `deltanet` block path, `c/qwen36.c:7171-7187`
  (`omp parallel for` over channels, rows inner and ordered).
- **Why sequential:** `M` — the ring advances per row; row `r+1` reads what row
  `r` appended (C30c E8).
- **Concurrency potential:** across channels (already OMP) and across rows of
  *different heads* only in the sense that the ring is per channel; rows are
  strictly ordered.
- **Shared-resource constraints:** `ring[conv_dim × (convk-1)]`, `conv_all` row
  block.
- **Cost/scale:** decode conv measured 0.16 s (C30c D12); prefill conv inside
  `prefill_dn_conv_s` (`:10247`).
- **Evidence:** `c/qwen36.c:7171-7187`; C30c D12. **MEASURED** (decode share),
  **INFERRED** (prefill share).

#### T-PREF-12 — DeltaNet recurrence over the block
- **Responsibility / computes:** gated delta rule per value head over every row:
  decay `S`, `kv = kᵀS`, `delta = (v−kv)·β`, `S += k·deltaᵀ`, `out = qᵀS`.
- **Prerequisites:** `T-PREF-11` (conv output) and the carried `rec` state.
- **Earliest valid execution point:** per value head, once that head's conv rows
  exist; row order within a head is mandatory.
- **Current execution point:** `deltanet` block path, `c/qwen36.c:7188-7229`
  (`omp parallel for` over value heads, rows inner and ordered).
- **Why sequential:** `M` — state is read and advanced in place; row `r+1` needs
  row `r`'s updated matrix (C30c E8).
- **Concurrency potential:** across the 32 value heads (already OMP, static
  schedule); not across rows, not across layers.
- **Shared-resource constraints:** `rec[30 layers][32 heads × 128 × 128]`,
  per-head `qh/kh/kvl/dl/ov` stack buffers, `conv_all`.
- **Cost/scale:** inside 286–367 s DeltaNet; decode recurrence measured 0.46 s
  wall / 4350 calls, 42.8 % body utilisation — the lowest of the five regions
  (C30c §1.1).
- **Evidence:** `c/qwen36.c:7188-7229`, `:7286-7329`; C30c §1.1. **MEASURED**
  (decode), **INFERRED** (prefill).

#### T-PREF-13 — DeltaNet out_proj
- **Responsibility / computes:** `out = outrb · W_dn_out` over the block's rows.
- **Prerequisites:** `T-PREF-12` and the per-head gated norm inside it (`:7219-7227`).
- **Earliest valid execution point:** per row once its gated-norm output exists.
- **Current execution point:** `deltanet`, `c/qwen36.c:7362-7364`
  (`matmul_d(ob, outrb, &l->dn_out, rows, value_dim, H)`).
- **Why sequential:** `M` for norm→projection; `I` for one call over all rows.
- **Concurrency potential:** across rows and output rows; already row-batched.
- **Shared-resource constraints:** `outrb[B·value_dim]`, `out[S,H]`.
- **Cost/scale:** `prefill_dn_out_proj_s` (`:10248`); decode norm+out 0.71 s
  (C30c D15).
- **Evidence:** `c/qwen36.c:7362-7364`; C30c D15. **MEASURED** (decode),
  **INFERRED** (prefill).

### 2.4 Layer-ordered: residual and MoE block (all 40 MoE layers)

#### T-PREF-14 — Post-branch norm and residual (first residual)
- **Responsibility / computes:** `x += ra_a·branch + ra_b·x` (`q36_residual`).
- **Prerequisites:** branch output (`T-PREF-08` or `T-PREF-13`).
- **Earliest valid execution point:** per row once that row's branch output is
  written.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7582`;
  definition `:2699-2707`.
- **Why sequential:** `I` — plain serial loop over `S × D`; rows independent.
- **Concurrency potential:** across rows and elements; no reduction.
- **Shared-resource constraints:** `x[S,D]` (read+write), `tmp[S,D]`.
- **Cost/scale:** serial over S at S ≈ 38 K (C30c §5.1 item 4); share `[H]`.
- **Evidence:** `c/qwen36.c:7582`, `:2699`. **INFERRED**.

#### T-PREF-15 — Pre-MoE RMSNorm
- **Responsibility / computes:** `nrm = rmsnorm(x, post_ln)`.
- **Prerequisites:** `T-PREF-14`.
- **Earliest valid execution point:** per row once `x` is updated.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7586`.
- **Why sequential:** `I` — serial `for (s…)`, no OMP.
- **Concurrency potential:** across rows; feeds router and shared expert.
- **Shared-resource constraints:** `nrm[S,D]` scratch reused from the branch.
- **Cost/scale:** serial over S; `[H]`.
- **Evidence:** `c/qwen36.c:7586`. **INFERRED**.

#### T-PREF-16 — Router matmul
- **Responsibility / computes:** `logits[S,E] = nrm · W_gate`.
- **Prerequisites:** `T-PREF-15`.
- **Earliest valid execution point:** immediately after the norm, per row.
- **Current execution point:** `moe_ex`, `c/qwen36.c:6692`; timed `tm_add(S,4)`
  at `:6693`; Muse variant `:6978`.
- **Why sequential:** `M` — routing needs the layer input (E13); but the matmul
  is one batched call whose output rows are independent.
- **Concurrency potential:** across output rows (already OMP inside
  `matmul_d`); across rows `s`.
- **Shared-resource constraints:** `logits[S·E]`, OMP team.
- **Cost/scale:** 24–31 s prefill (C30c F7); decode 2–7 ms/forward (Table A).
- **Evidence:** `c/qwen36.c:6692-6693`; C30c F7. **MEASURED**.

#### T-PREF-17 — Router softmax, group top-k, renormalise
- **Responsibility / computes:** per row: softmax, group-limited top-k
  selection, renormalise weights.
- **Prerequisites:** `T-PREF-16`.
- **Earliest valid execution point:** per row once its logits row exists; rows
  are independent (except momentum EMA and history, see below).
- **Current execution point:** `moe_ex`: parallel path `c/qwen36.c:6745-6782`
  when `par_route` (`S ≥ 64`, `:6733`), else serial `:6804-6885`.
- **Why sequential:** `I` — below `S = 64` the rows are processed one at a time
  by scheduling choice; the momentum EMA crosses tokens but does not feed the
  routing (`:6726-6731`).
- **Concurrency potential:** across rows (already exploited at `S ≥ 64`);
  across layers no.
- **Shared-resource constraints:** `m->momentum_logits`, `m->seen`, `m->freq`,
  `rt_hist`; these are why `par_route` is gated off under `CACHE_ROUTE`/agree
  meter.
- **Cost/scale:** "about 4 ms a layer on one core" at 1011 tokens (source
  comment `:6732`); prefill router 24–31 s total (C30c F7/F8).
- **Evidence:** `c/qwen36.c:6733-6782`, `:6804-6885`. **MEASURED** (source
  comment and C30c total), **INFERRED** (remaining serial share).

#### T-PREF-18 — Group (row, expert) pairs by expert
- **Responsibility / computes:** counts, prefix-sums and fills per-expert lists
  of `(token, weight)`.
- **Prerequisites:** top-k ids/weights for **all** rows (`T-PREF-17`).
- **Earliest valid execution point:** none earlier — the grouping is over the
  whole S×K routing table; it is inherently cross-row.
- **Current execution point:** `moe_gq_run`, `c/qwen36.c:6598-6604`.
- **Why sequential:** `D` — per-expert lists must exist before any expert runs.
- **Concurrency potential:** the count/scan phases are parallelisable but the
  task is a small O(S·K) pass; the dependency on all rows is real.
- **Shared-resource constraints:** `cnt[E+1]`, `tok[S·K]`, `wt[S·K]`, `fill[E]`.
- **Cost/scale:** O(S·K) with S up to ~65 K, K = 8.
- **Evidence:** `c/qwen36.c:6598-6604`. **INFERRED**.

#### T-PREF-19 — Expert hold, readahead and zero-copy "load"
- **Responsibility / computes:** `expert_hold` → `expert_fetch` → slot
  allocation/eviction → `load_expert_merged`; for IQ2_XXS this only clears stale
  derived copies, computes three mmap pointers, and issues
  `DONTNEED`/`WILLNEED`.
- **Prerequisites:** `T-PREF-18` (expert id for the current group).
- **Earliest valid execution point:** as soon as an expert id is known; the
  bytes are mmap-resident and could be hinted a layer or an expert earlier.
- **Current execution point:** `moe_gq_run` per-expert loop, `c/qwen36.c:6614`;
  `expert_fetch` `:5222-5285`; `load_expert_merged` `:4901-4947`.
- **Why sequential:** `R` + `I` — one expert at a time over 256 per layer; the
  readahead for `e+1` is issued only when `e+1` is held, i.e. after `e` has been
  computed (C30c §2.3 note, §5.1 item 6).
- **Concurrency potential:** across experts (different slots), across layers
  (next layer's experts are predictable only approximately — PILOT, off).
- **Shared-resource constraints:** `g_pilot_mx` mutex, `LCache` slots
  (`cap = 8 = topk`), page cache, `g_zc_base` mapping.
- **Cost/scale:** `prefill_moe_hold_s`, `prefill_moe_bytes`,
  `prefill_moe_experts` (`:10082-10088`); `cap = 8` means no spare slot
  (C30c §0.2). Hold is not separated from compute in the GGUF path
  (C30c §9.4).
- **Evidence:** `c/qwen36.c:6614`, `:5222`, `:4901-4947`; C30c §0.2, §6.2.
  **MEASURED** (hold counter exists), **INFERRED** (page-fault share).

#### T-PREF-20 — Per-expert gate/up matmul
- **Responsibility / computes:** for the rows routed to expert `e`,
  `G = X·Wg`, `U = X·Wu`.
- **Prerequisites:** `T-PREF-19` (slot held), `T-PREF-18` (row list).
- **Earliest valid execution point:** as soon as expert `e`'s slot is held; it
  is independent of every other expert's matmul.
- **Current execution point:** `moe_gq_run`, `c/qwen36.c:6633-6643`:
  `gq_matmul2_act` at `:6637` (gate+up in one region), two `gq_matmul` at
  `:6641-6642` on the fallback.
- **Why sequential:** `R` — one expert's weights are held in one slot and the
  loop is per expert; also `I` — nothing overlaps expert `e` with `e+1`.
- **Concurrency potential:** across experts (8+ per row, 256 per layer) and
  across gate/up output rows; not across the `silu` that consumes both.
- **Shared-resource constraints:** slot bytes (`gq_slot_W`), `X[nmax·D]`,
  `G/U[nmax·I]`, OMP team; `GQ_FUSED_ROWS = 4` switches kernels at `S > 4`
  (`c/ggml_quants.h:3290`).
- **Cost/scale:** inside prefill MoE 522–647 s (C30c §0.3). Before C30d no
  `XPRE_MOE` region fired on this host: the hook sat in the x86-only
  `GQ_F8_ON` branch, and the include order also suppressed it (see §5). C30d
  adds the arm64-generic hook and the `pre_moe_whole` envelope.
- **Evidence:** `c/qwen36.c:6633-6643`, `c/ggml_quants.h:3290`, `:3318-3331`;
  C30c §0.5. **MEASURED** (phase total), **INFERRED** (split).

#### T-PREF-21 — SiLU(g)·u
- **Responsibility / computes:** `G[q] = silu(G[q]) * U[q]` elementwise.
- **Prerequisites:** `T-PREF-20`.
- **Earliest valid execution point:** per element as soon as both `G` and `U`
  lanes exist — i.e. it could run inside the tail of the gu region.
- **Current execution point:** `moe_gq_run`, `c/qwen36.c:6648` (serial loop over
  `n·I`); decode variant `:6524-6529`.
- **Why sequential:** `I` — a separate serial pass after the gu barrier
  (C30c E10, §6.1 "separate pass").
- **Concurrency potential:** across all `n·I` elements; embarrassingly
  parallel, no reduction.
- **Shared-resource constraints:** `G`, `U` in place; expert scale arrays
  `gx->sg/su` applied first (`:6644-6645`).
- **Cost/scale:** `n × I` per expert; timed as `g_mp_act` (`:6649`).
- **Evidence:** `c/qwen36.c:6648-6649`, `:6524-6529`; C30c §6.1.
  **MEASURED** (counter exists), **INFERRED** (share).

#### T-PREF-22 — Per-expert down matmul
- **Responsibility / computes:** `Y = H·Wd` for the same rows.
- **Prerequisites:** `T-PREF-21`.
- **Earliest valid execution point:** per expert once its `H` exists; independent
  of other experts.
- **Current execution point:** `moe_gq_run`, `c/qwen36.c:6656`.
- **Why sequential:** `M` for `H → Y`; `R`/`I` for the per-expert loop.
- **Concurrency potential:** across experts and output rows.
- **Shared-resource constraints:** slot bytes, `H[nmax·I]`, `Y[nmax·D]`, OMP
  team.
- **Cost/scale:** inside 522–647 s prefill MoE (C30c §0.3).
- **Evidence:** `c/qwen36.c:6656`. **MEASURED** (phase), **INFERRED** (split).

#### T-PREF-23 — Accumulate expert outputs
- **Responsibility / computes:** `out[token] += w · Y[token]`, one expert's rows
  at a time.
- **Prerequisites:** `T-PREF-22`.
- **Earliest valid execution point:** per expert once its `Y` exists; a given
  token's sum could be reduced in any order, but bit-exactness fixes the order.
- **Current execution point:** `moe_gq_run`, `c/qwen36.c:6660-6663` inside the
  `e = 0..E` loop (expert-id ascending).
- **Why sequential:** `I` — expert order chosen for bit-identical sums
  (C30c E11, §6.1 "nothing exact").
- **Concurrency potential:** across tokens (different `out` rows) — independent;
  not across experts for one token without changing the summation order.
- **Shared-resource constraints:** `out[S·D]`; `Y` buffers reused per expert.
- **Cost/scale:** `n × D` per expert; inside MoE total.
- **Evidence:** `c/qwen36.c:6660-6663`; C30c E11. **INFERRED**.

#### T-PREF-24 — Shared expert
- **Responsibility / computes:** `out += sigmoid(sh_gate·x) · (silu(x·Wg)·(x·Wu))·Wd`.
- **Prerequisites:** `T-PREF-15` (`x` only). **Does not read routing** (C30c E12).
- **Earliest valid execution point:** the same moment as `T-PREF-16` — it
  depends only on the normed layer input.
- **Current execution point:** `moe_ex`, after the routed experts return,
  `c/qwen36.c:6968` → `qwen_shared_experts_cpu` `:5907-5945`; batched path
  `:5925-5943`.
- **Why sequential:** `I` — code order; the CUDA path already places it between
  `qt_issue` and `qt_take` so it hides behind the expert group (`:6913-6933`),
  the CPU path has no such overlap (C30c §5.1 item 1, §8.2).
- **Concurrency potential:** across rows (already batched in chunks) and fully
  independent of the routed-expert group — the strongest independent pair in the
  layer.
- **Shared-resource constraints:** `sh`, `shu`, `shd` scratch; `out[S·D]`
  (accumulated, so the addition order with routed experts matters for bits);
  OMP team.
- **Cost/scale:** 36–44 s prefill (C30c F15); 3.7–4.0 ms/token CPU at 35B
  (source `:7413`); decode 4–13 ms/forward (Table A).
- **Evidence:** `c/qwen36.c:6968`, `:5907-5945`, `:6913-6933`, `:7413`;
  C30c §5.1 item 1. **MEASURED**.

#### T-PREF-25 — Post-MoE norm and residual (second residual)
- **Responsibility / computes:** `x += rf_a·moe + rf_b·x`.
- **Prerequisites:** **both** `T-PREF-23` and `T-PREF-24` (both write `out`).
- **Earliest valid execution point:** after the last writer of `tmp`/`out`.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7592`;
  `q36_residual` `:2699`.
- **Why sequential:** `M` — it closes the layer; the next layer's `T-PREF-02`
  reads `x` (C30c E1/E3).
- **Concurrency potential:** across rows/elements only; not across layers.
- **Shared-resource constraints:** `x[S,D]`, `tmp[S,D]`.
- **Cost/scale:** serial over S; layer boundary (C30c §3.2).
- **Evidence:** `c/qwen36.c:7592`, `:2699`; C30c E1. **INFERRED**.

### 2.5 Request-scoped work after the prefill forward

#### T-PREF-26 — Final norm and lm_head
- **Responsibility / computes:** `rmsnorm(last row)` then `logits = last·W_lm`.
- **Prerequisites:** last layer's residual (`T-PREF-25` for layer 39).
- **Earliest valid execution point:** once the final residual row exists.
- **Current execution point:** `step_ex_control`, `c/qwen36.c:7939-7944`
  (`nlogits` loop; prefill `nlogits = 1`), `tm_add(S,5)` `:7946`; final norm
  `:7941`.
- **Why sequential:** `M` for norm→matmul; `I` for a per-row loop over `nlogits`
  (one row in prefill).
- **Concurrency potential:** across output rows of the head (already OMP) and,
  in a verify, across the `nlogits` rows (C30c §5.1 item 5).
- **Shared-resource constraints:** `m->lm_head` dense weights, `last[D]`,
  `logit[nlogits·V]`, OMP team.
- **Cost/scale:** 0.00–0.39 s prefill (C30c F17); 5–19 ms/ordinary forward
  (Table A).
- **Evidence:** `c/qwen36.c:7939-7946`; C30c F17. **MEASURED**.

#### T-PREF-27 — KV prefix record
- **Responsibility / computes:** `memcpy(fed + pos0, ids, n)` and advance `len`.
- **Prerequisites:** all layers advanced, so the state covers `0..pos0+n`.
- **Earliest valid execution point:** the ids are known at tokenize; the record
  may be written only once the state is built (invariant: fed ids describe the
  state).
- **Current execution point:** `step_ex_control`, after the layer loop,
  `c/qwen36.c:7893`; definition `c/kv_prefix.h:104-110`.
- **Why sequential:** `D` — state-validity contract (C30c E23).
- **Concurrency potential:** the `memcpy` is independent of the logits work that
  follows it, but must follow the state.
- **Shared-resource constraints:** `m->kvp.fed[]`, `m->kvp.len`.
- **Cost/scale:** ~µs (C30c F18); `S` ints.
- **Evidence:** `c/qwen36.c:7893`, `c/kv_prefix.h:104`. **MEASURED**.

#### T-PREF-28 — Disk prompt-cache store
- **Responsibility / computes:** serialises DeltaNet state + KV + final logits to
  a snapshot file.
- **Prerequisites:** the post-prefill state (`T-PREF-27`) and its logits row.
- **Earliest valid execution point:** after the state is final and before the
  first decode step; it does not gate the first token.
- **Current execution point:** `q36_serve_start`, after prefill and before
  `serve_one_turn`'s decode loop, `c/qwen36.c:10108-10113`; definition `:8692`.
- **Why sequential:** `I` — runs inline on the master thread; the state must be
  snapshotted before it is mutated, but the *write* need not block decode
  (C30c §5.1 item 7, §6.4).
- **Concurrency potential:** the disk write is independent of decode; the copy
  that would make that safe is `[U]` in C30c.
- **Shared-resource constraints:** `m->DN_rec/DN_conv`, KV rows, `pc_logit`;
  filesystem.
- **Cost/scale:** 1.1 s mean, 2.2–2.4 s at 64 K (C30c §0.3, F19);
  `snapshot_store_s` (`:10222`).
- **Evidence:** `c/qwen36.c:10108-10113`, `:8692`; C30c F19. **MEASURED**.

#### T-PREF-29 — Pin save
- **Responsibility / computes:** writes a pinned state photograph plus logits row
  (`pin_save`).
- **Prerequisites:** post-prefill state and logits; `pin=1` on the request.
- **Earliest valid execution point:** same as `T-PREF-28`.
- **Current execution point:** `q36_serve_start`, `c/qwen36.c:10102`; definition
  `:8273`.
- **Why sequential:** `I` — inline master-thread write; not on the critical path
  to the first token.
- **Concurrency potential:** independent of decode and of `T-PREF-28` (different
  destination) but both read the same live state.
- **Shared-resource constraints:** state buffers, snapshot arena, `g_pin_*`.
- **Cost/scale:** not measured (C30c F20/P20 `[U]`).
- **Evidence:** `c/qwen36.c:10102`, `:8273`; C30c F20. **INFERRED**.

#### T-PREF-30 — Per-layer control poll
- **Responsibility / computes:** `serve_control_pending` — non-blocking stdin
  check for STOP/CANCEL between layers.
- **Prerequisites:** none; it is a poll.
- **Earliest valid execution point:** any time; it is placed at a layer boundary
  for cancellation latency.
- **Current execution point:** `layers_forward_control`, top of each layer,
  `c/qwen36.c:7565`; also after the last layer `:7600`.
- **Why sequential:** `B` — cancellation latency is bounded by the layer
  duration; the poll is a `select` with zero timeout (C30c D31, E24).
- **Concurrency potential:** none needed; it is already ~free.
- **Shared-resource constraints:** the engine's stdin pipe; single-slot serve
  only (`:10042-10046`).
- **Cost/scale:** `select` ≈ 0 (C30c D31).
- **Evidence:** `c/qwen36.c:7565`, `:7600`, `:10042-10046`. **MEASURED**
  (negligible).

---

## 3. Phase 2 — decode (forwards of width 1..6)

`q36_spec_step` (`c/qwen36.c:9274`) decides plain step vs verify; both enter
`step_ex` → `layers_forward_control`. A plain forward is `S = 1` and uses
`moe_gq_decode`; a verify is `S = k+1` (2..6) and uses `moe_gq_run`
(C30c §2.4).

### 3.1 Token-serial work (one instance per generated token)

#### T-DEC-01 — Sample the next token
- **Responsibility / computes:** temperature/top-p sampling over `V` logits
  (`serve_sample`), including the greedy `argmax_first` path.
- **Prerequisites:** logits of the previous forward (`T-DEC-32`).
- **Earliest valid execution point:** immediately when a logits row is complete.
- **Current execution point:** `serve_one_turn`, per generated token,
  `c/qwen36.c:10148`; definition `c/qwen36_sample.h:43-71`; called again in the
  NLL loop `:10727`.
- **Why sequential:** `M` — a token must be chosen before it can be embedded;
  sampling is a single vocabulary scan/sort.
- **Concurrency potential:** across requests only; within a verify the `k+1`
  logits rows are independent and could each be sampled, but only the accepted
  ones are used.
- **Shared-resource constraints:** `rand()` state (single global RNG, `:39`,
  `:68`); `V = 248 320` logits; sampler scratch.
- **Cost/scale:** ~1 ms `[H]` (C30c D1); 24 ms/token on M1 in the sorted path
  (source comment `:12`); `first_sample_s` (`:10273`).
- **Evidence:** `c/qwen36.c:10148`, `c/qwen36_sample.h:43-71`; C30c D1.
  **MEASURED** (first sample field), **INFERRED** (steady-state).

#### T-DEC-02 — Prompt-lookup draft
- **Responsibility / computes:** `spec_lookup` — longest n-gram suffix match in
  the token history, up to `k` following tokens proposed.
- **Prerequisites:** the sampled token and the growing history (`sp->hist`).
- **Earliest valid execution point:** immediately after `T-DEC-01`.
- **Current execution point:** `q36_spec_step`, `c/qwen36.c:9301`; definition
  `c/spec_draft.h:276-289`.
- **Why sequential:** `D` — the draft consumes the token that was just sampled;
  it is CPU-only and runs before the forward.
- **Concurrency potential:** none with the current forward (it produces that
  forward's input); could overlap the previous forward's tail in principle, but
  it needs the previous forward's sampled token.
- **Shared-resource constraints:** `sp->hist` (grows by realloc, `:9238-9248`);
  no engine state.
- **Cost/scale:** "cheap" (C30c D2); O(len × n-gram length).
- **Evidence:** `c/qwen36.c:9297-9302`, `c/spec_draft.h:276-289`; C30c D2.
  **INFERRED** (cost), **MEASURED** (n-gram scan exists).

#### T-DEC-03 — Gate: plain step vs verify width
- **Responsibility / computes:** `spec_gate_pick` chooses `k` drafts from measured
  acceptance and `T(n)`; `k = 0` means a plain step.
- **Prerequisites:** `T-DEC-02` (drafts) and the gate's running statistics.
- **Earliest valid execution point:** after drafts exist.
- **Current execution point:** `q36_spec_step`, `c/qwen36.c:9302` (lookup),
  `:9306`/`:9309` (MTP), `:9343` (`spec_gate_pick_p`); definition
  `c/spec_draft.h:231-251`.
- **Why sequential:** `I` — the gate's choice determines `S` and therefore the
  next call's shape; it is a scalar decision on the master.
- **Concurrency potential:** none within a step; it is a control decision.
- **Shared-resource constraints:** `SpecGate` (acceptance per position, `T(n)`,
  `rho`, per-source draft cost) — shared across tokens of the request.
- **Cost/scale:** small arithmetic over ≤ 8 draft positions
  (`c/spec_draft.h:170-177`).
- **Evidence:** `c/qwen36.c:9297-9309`, `c/spec_draft.h:231`; C30c D3.
  **MEASURED** (decision is logged), **INFERRED** (cost).

#### T-DEC-04 — Settle / rollback
- **Responsibility / computes:** compares the next sampled token with the pending
  draft; on mismatch, swaps DeltaNet state pointers back to the snapshot and
  rewinds `kv_len`/`kvp.len`.
- **Prerequisites:** an in-flight verify (`sp->ahead_n > 0`) and the next pick.
- **Earliest valid execution point:** at the first mismatching pick, or at
  generation end (`q36_spec_end`).
- **Current execution point:** `q36_spec_step`, `c/qwen36.c:9280-9291`;
  `q36_spec_settle` `:9220-9226`; `q36_spec_rollback` `:9203-9218`;
  end-of-generation `:9394-9396`.
- **Why sequential:** `I` — rollback support: rejected rows must be undone before
  the state can advance (C30c E21).
- **Concurrency potential:** the pointer swaps are O(1) per DeltaNet layer and
  independent across layers; they are done in one serial loop.
- **Shared-resource constraints:** `m->snap_rec[slot][layer]`,
  `m->snap_conv[slot][layer]`, `m->DN_rec[]`, `m->DN_conv[]`, `m->kv_len`,
  `m->kvp.len`.
- **Cost/scale:** O(1) pointers per layer (C30c D30); 30 pointer swaps.
- **Evidence:** `c/qwen36.c:9203-9226`, `:9280-9291`; C30c D30.
  **MEASURED** (O(1) from source), **INFERRED** (negligible share).

#### T-DEC-05 — Per-token control poll
- **Responsibility / computes:** `serve_control_pending` between generated tokens.
- **Prerequisites:** none.
- **Earliest valid execution point:** any time between tokens.
- **Current execution point:** `serve_one_turn`, `c/qwen36.c:10172`.
- **Why sequential:** `B` — bounds cancellation latency to one token.
- **Concurrency potential:** none needed.
- **Shared-resource constraints:** stdin pipe.
- **Cost/scale:** `select` with zero timeout, ~0 (C30c D31).
- **Evidence:** `c/qwen36.c:10172`; C30c D31. **MEASURED**.

#### T-DEC-06 — SSE emit / UTF-8 drain
- **Responsibility / computes:** token bytes → `utf8_drain` → `serve_data`
  frame to the gateway.
- **Prerequisites:** the sampled token (`T-DEC-01`).
- **Earliest valid execution point:** immediately after sampling, in parallel
  with the next forward.
- **Current execution point:** `serve_one_turn`, `c/qwen36.c:10156-10167`;
  `utf8_drain` `:912`.
- **Why sequential:** `I` — done inline on the master between sampling and the
  next `q36_spec_step`.
- **Concurrency potential:** fully independent of the next forward; it writes a
  per-request queue only.
- **Shared-resource constraints:** per-request UTF-8 buffer `sbuf`, gateway pipe;
  `capacity=1`.
- **Cost/scale:** small (C30c D32/R6).
- **Evidence:** `c/qwen36.c:10156-10167`, `:912`; C30c R6/D32. **INFERRED**.

#### T-DEC-07 — Verify forward (aggregate)
- **Responsibility / computes:** one forward of `S = k+1` rows: the sampled token
  plus `k` drafts, every row computed as a decode step computes it.
- **Prerequisites:** `T-DEC-02`/`T-DEC-03`, and `q36_spec_alloc` for snapshots.
- **Earliest valid execution point:** after the drafts are chosen.
- **Current execution point:** `q36_spec_step`, `c/qwen36.c:9368-9378`:
  `m->snap_rows = k`, `g_q36_rowwise = 1`, `step_ex(m, ids, S, pos, S)`.
- **Why sequential:** `M` — the verify must run before its rows' logits can be
  settled; but its rows are mutually independent *except* through the DeltaNet
  state snapshot chain (see `T-DEC-19`).
- **Concurrency potential:** across the `k+1` rows (already exploited: the whole
  point of the wide forward), across heads/experts within each row.
- **Shared-resource constraints:** snapshot slots (`m->snap_rec/conv`), KV rows
  for `k+1` positions, `g_q36_rowwise`.
- **Cost/scale:** 1–99 % of the decode wall over 111 turns, median 62 %;
  17–252 ms per verify row (C30c §0.1, Table B).
- **Evidence:** `c/qwen36.c:9368-9378`; C30c §0.1. **MEASURED**.

### 3.2 Layer-ordered: attention branch (decode, 10 layers)

#### T-DEC-08 — Embedding (S = 1)
- **Responsibility / computes:** one token id → `x[0,D]`.
- **Prerequisites:** `T-DEC-01` (token) and an advanced state.
- **Earliest valid execution point:** as soon as the token is known.
- **Current execution point:** `step_ex_control`, `c/qwen36.c:7802` with
  `S = 1`; `if (S >= 16)` false, so the `omp parallel for` runs serially.
- **Why sequential:** `I` — the OMP guard is a prompt-row choice; S=1 has nothing
  to parallelise across.
- **Concurrency potential:** none within a token; across requests only.
- **Shared-resource constraints:** embedding tables (read-only), `x[D]`.
- **Cost/scale:** "small" (C30c D4).
- **Evidence:** `c/qwen36.c:7802-7803`, `:7715`; C30c D4. **INFERRED**.

#### T-DEC-09 — In-layer RMSNorm (decode)
- **Responsibility / computes:** one row of `rmsnorm(x, in_ln)`.
- **Prerequisites:** `T-DEC-08` or the prior layer's second residual.
- **Earliest valid execution point:** when the layer input row exists.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7567`.
- **Why sequential:** `M` — feeds both branches; `I` — serial one-row loop.
- **Concurrency potential:** none within a row; the norm's elementwise work is
  small relative to the matmuls.
- **Shared-resource constraints:** `nrm[D]` scratch.
- **Cost/scale:** inside the layer; no separate timer (C30c §9.5).
- **Evidence:** `c/qwen36.c:7567`, `:2679`. **INFERRED**.

#### T-DEC-10 — q / k / v projections (decode)
- **Responsibility / computes:** three GEMVs from the same `nrm`.
- **Prerequisites:** `T-DEC-09`.
- **Earliest valid execution point:** immediately after the norm; all three are
  independent.
- **Current execution point:** `attention`, `c/qwen36.c:5601-5603` (three calls,
  three OMP regions).
- **Why sequential:** `I` — separate regions; nothing requires order (C30c §5.1
  item 2, E4).
- **Concurrency potential:** across the three matrices; within each, across
  output rows.
- **Shared-resource constraints:** `q/k/vv` buffers; OMP team — three
  fork/joins per layer.
- **Cost/scale:** inside attention's 13–215 ms/forward (Table A); ~11 OMP
  regions per full-attention layer (C30c §8.2).
- **Evidence:** `c/qwen36.c:5601-5603`; C30c §5.1 item 2, §8.2.
  **MEASURED** (phase total), **INFERRED** (per-projection).

#### T-DEC-11 — qk-norm and RoPE (decode)
- **Responsibility / computes:** per-head RMSNorm and rotation on q and k.
- **Prerequisites:** `T-DEC-10`.
- **Earliest valid execution point:** per head once q/k are written.
- **Current execution point:** `attention`, `c/qwen36.c:5620-5643`.
- **Why sequential:** `I` — serial over 16 q heads and 2 kv heads; heads are
  independent (C30c D7).
- **Concurrency potential:** across heads; 18 independent small tasks.
- **Shared-resource constraints:** `query`, `k` in place.
- **Cost/scale:** inside attention; not separately timed.
- **Evidence:** `c/qwen36.c:5620-5643`. **INFERRED**.

#### T-DEC-12 — KV put (decode)
- **Responsibility / computes:** writes the current row's k/v at position `t`
  (and, for sliding layers, into the ring after the scores).
- **Prerequisites:** `T-DEC-11`.
- **Earliest valid execution point:** once k/v are rotated; before the score of
  the current row.
- **Current execution point:** `attention`, `c/qwen36.c:5654-5659`; ring write
  after the score loop `:5846-5856`.
- **Why sequential:** `M` + `I` — the row must be visible to the score (C30c E5);
  the ring write is deliberately after the scores so it does not overwrite rows
  the current step reads (`:5649-5651`).
- **Concurrency potential:** across 2 kv heads; small.
- **Shared-resource constraints:** `m->K/V[layer]` row `t`; `m->ring_pos`.
- **Cost/scale:** `2 × kv heads × kvd` writes; small.
- **Evidence:** `c/qwen36.c:5649-5659`, `:5846-5856`; C30c E5.
  **MEASURED** (structure), **INFERRED** (cost).

#### T-DEC-13 — Score → softmax → context (decode)
- **Responsibility / computes:** `q·K[0..t]` per head, softmax over `t+1`, then
  `Σ p[t]·V[t]` ascending in `t`.
- **Prerequisites:** `T-DEC-12` (current row in cache).
- **Earliest valid execution point:** once the current row is written.
- **Current execution point:** `attention`: GQA-tile path `c/qwen36.c:5749-5788`
  (2 KV heads × 4 tiles = 8 tasks), generic path `:5789-5845` with
  `XDEC_ATTN` at `:5841`.
- **Why sequential:** `I` — one OMP region; per-head reductions are ordered
  chronologically for bit-exactness (C30c E6).
- **Concurrency potential:** across (kv head × head tile) — 8 tasks for 6
  threads as the source comment states (`:5751-5754`); across requests.
- **Shared-resource constraints:** `m->attn_sc[tid × gt × kv_cap]` per-worker
  score rows (must not alias), `m->K/V[layer]`.
- **Cost/scale:** `dec_attn` 6.929 s / 1270 calls in turn 03:00, body
  utilisation 66.1 % (C30c §1.1); 13 ms at 4.6 K → 215 ms at 21 K context
  (Table A).
- **Evidence:** `c/qwen36.c:5749-5845`; C30c §1.1, §2.4. **MEASURED**.

#### T-DEC-14 — o_proj and output gate (decode)
- **Responsibility / computes:** gate apply then `W_o · ctx`.
- **Prerequisites:** `T-DEC-13` and the gate from `T-DEC-10`.
- **Earliest valid execution point:** once ctx is complete.
- **Current execution point:** `c/qwen36.c:5878-5882`.
- **Why sequential:** `M` for gate→project; `I` for the serial 16-head gate
  loop.
- **Concurrency potential:** across heads (the gate loop) and output rows.
- **Shared-resource constraints:** `ag[H·hd]`, `out[D]`.
- **Cost/scale:** inside attention; not separately timed.
- **Evidence:** `c/qwen36.c:5878-5882`. **INFERRED**.

### 3.3 Layer-ordered: DeltaNet branch (decode, 30 layers)

#### T-DEC-15 — DeltaNet qkv and z projections (decode)
- **Responsibility / computes:** `qkvb = x·W_qkv`, `zb = x·W_z`.
- **Prerequisites:** `T-DEC-09`.
- **Earliest valid execution point:** immediately after the norm; independent of
  each other.
- **Current execution point:** `deltanet`, `c/qwen36.c:7158-7159`.
- **Why sequential:** `I` — two calls/regions; the CUDA path fuses them (C30c
  §5.1 item 3).
- **Concurrency potential:** across the two matrices and output rows.
- **Shared-resource constraints:** `qkvb`, `zb`; OMP team.
- **Cost/scale:** 1.86 s decode DeltaNet projections (C30c D11); 16.86 ms/
  forward in turn 03:00 (`g_dn_sub[0]`).
- **Evidence:** `c/qwen36.c:7158-7159`; C30c D11. **MEASURED**.

#### T-DEC-16 — DeltaNet b and a projections (decode)
- **Responsibility / computes:** `bb = x·W_b`, `ab = x·W_a`.
- **Prerequisites:** `T-DEC-09`.
- **Earliest valid execution point:** immediately after the norm.
- **Current execution point:** `deltanet`, `c/qwen36.c:7161-7162`.
- **Why sequential:** `I` — two small `matmul` calls.
- **Concurrency potential:** across the two outputs and rows; independent of
  `T-DEC-15`.
- **Shared-resource constraints:** `bb[vh]`, `ab[vh]`.
- **Cost/scale:** part of `decode_dn_proj_s` (C30c D11).
- **Evidence:** `c/qwen36.c:7161-7162`. **MEASURED** (bucket), **INFERRED**
  (split).

#### T-DEC-17 — Causal conv (decode)
- **Responsibility / computes:** 8192-channel depthwise conv1d over the carried
  ring + SiLU, then ring advance.
- **Prerequisites:** `T-DEC-15` (qkv) and the ring.
- **Earliest valid execution point:** per channel once qkv exists; rows are one
  (S=1), so all channels are independent.
- **Current execution point:** `deltanet`, `c/qwen36.c:7245-7258` (comment:
  "serial: ~33k FLOP, an OpenMP fork/join would cost more").
- **Why sequential:** `I` — deliberate scheduling choice: the serial loop is
  cheaper than a fork/join at this size (source comment `:7243-7244`).
- **Concurrency potential:** across ~8192 channels; per-channel work is ~4
  FMAs, so granularity is at the barrier-cost limit (C30c §7 "smaller: no").
- **Shared-resource constraints:** `ring[conv_dim × (convk-1)]` per layer;
  `conv_out[conv_dim]`.
- **Cost/scale:** 0.16 s over the instrumented request (C30c D12);
  3.3 ms/token on the ds reference (source `:7391`).
- **Evidence:** `c/qwen36.c:7243-7258`, `:7391`; C30c D12. **MEASURED**.

#### T-DEC-18 — DeltaNet recurrence (decode)
- **Responsibility / computes:** gated delta rule over 32 value heads.
- **Prerequisites:** `T-DEC-17` (conv) and the carried `rec`.
- **Earliest valid execution point:** per head once conv exists; heads are
  independent (source `:7284-7285`).
- **Current execution point:** `deltanet`, `c/qwen36.c:7286-7329`
  (`omp for` over `vh`, `XDEC_DN_REC` `:7326`).
- **Why sequential:** `M` — the state advances in place; this token must precede
  the next token's recurrence. Not a missed parallelisation: heads are already
  parallel.
- **Concurrency potential:** across 32 value heads; across layers no.
- **Shared-resource constraints:** `rec[32 × 128 × 128]` per layer; thread-local
  `kvl`, `dl`.
- **Cost/scale:** `dec_dn_rec` 0.464 s / 4350 calls, body utilisation 42.8 % —
  the lowest measured region (C30c §1.1); 2.4 ms/token on ds (source `:7392`).
- **Evidence:** `c/qwen36.c:7286-7329`; C30c §1.1. **MEASURED**.

#### T-DEC-19 — Verify snapshot memcpy
- **Responsibility / computes:** copies the DeltaNet state and conv ring a verify
  row leaves, into `snap_rec[row][layer]` / `snap_conv[row][layer]`.
- **Prerequisites:** row `r`'s recurrence (`T-DEC-18`) has completed.
- **Earliest valid execution point:** immediately after row `r`'s recurrence;
  must precede row `r+1`, which mutates the state.
- **Current execution point:** `deltanet`, `c/qwen36.c:7333-7336`, guarded by
  `base + r < m->snap_rows`; runs on the master after the region.
- **Why sequential:** `I` — rollback support (C30c E18); the copy is on the
  master while the team is between regions.
- **Concurrency potential:** the copy of layer `L` is independent of layer
  `L+1`'s recurrence; with double buffering it could overlap the next row's
  projections (C30c §6.3, §8.3).
- **Shared-resource constraints:** `m->snap_rec[slot][layer]`,
  `m->snap_conv[slot][layer]`, live `rec`/`ring`.
- **Cost/scale:** ~63 MiB per verify row (2 MiB × 30 layers, from config
  arithmetic); 231 rows × 63 MiB ≈ 14.5 GB in turn 03:08, bounded at ≤ 2.5 % of
  the 58 s verify time (C30c §8.2).
- **Evidence:** `c/qwen36.c:7333-7336`; `q36_spec_alloc` `:9185-9200`;
  C30c §8.2. **MEASURED** (placement), **INFERRED** (size/share).

#### T-DEC-20 — Gated RMSNorm and SiLU(z)
- **Responsibility / computes:** per head, `out = (o·r)·w · silu(z)`.
- **Prerequisites:** `T-DEC-18`.
- **Earliest valid execution point:** per head once the recurrence wrote `outv`.
- **Current execution point:** `deltanet`, `c/qwen36.c:7341-7352`
  (`omp parallel for` over `vh`).
- **Why sequential:** `M` — norm consumes the recurrence output; already
  head-parallel.
- **Concurrency potential:** across 32 heads (already exploited).
- **Shared-resource constraints:** `outv`, `z`, `outr`.
- **Cost/scale:** counted in the recurrence bucket (C30c D14).
- **Evidence:** `c/qwen36.c:7341-7352`; C30c D14. **MEASURED** (bucket).

#### T-DEC-21 — DeltaNet out_proj (decode)
- **Responsibility / computes:** `out = outr · W_dn_out`.
- **Prerequisites:** `T-DEC-20`.
- **Earliest valid execution point:** once `outr` exists.
- **Current execution point:** `deltanet`, `c/qwen36.c:7362-7364`.
- **Why sequential:** `M`; one GEMV/batched call.
- **Concurrency potential:** across output rows.
- **Shared-resource constraints:** `outr`, `out`.
- **Cost/scale:** 0.71 s with the norm (C30c D15).
- **Evidence:** `c/qwen36.c:7362-7364`; C30c D15. **MEASURED**.

### 3.4 Layer-ordered: residual and MoE block (decode)

#### T-DEC-22 — Post-branch residual (decode)
- **Responsibility / computes:** `x += ra_a·branch + ra_b·x`.
- **Prerequisites:** `T-DEC-14` or `T-DEC-21`.
- **Earliest valid execution point:** once the branch output row exists.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7582`.
- **Why sequential:** `M` — closes the residual; `I` — serial elementwise loop.
- **Concurrency potential:** across `D` elements only; too small for a region.
- **Shared-resource constraints:** `x[D]`, `tmp[D]`.
- **Cost/scale:** not separately timed (C30c §9.5).
- **Evidence:** `c/qwen36.c:7582`, `:2699`. **INFERRED**.

#### T-DEC-23 — Router matmul (decode)
- **Responsibility / computes:** `logits[E] = nrm · W_gate`.
- **Prerequisites:** `T-DEC-15`-adjacent post-MoE norm at `:7586`.
- **Earliest valid execution point:** immediately after the pre-MoE norm.
- **Current execution point:** `moe_ex`, `c/qwen36.c:6692`; `tm_add(S,4)`
  `:6693`.
- **Why sequential:** `M` — routing needs the layer input (C30c E13).
- **Concurrency potential:** across 256 output rows (already OMP inside
  `matmul_d`).
- **Shared-resource constraints:** `logits[E]`; OMP team.
- **Cost/scale:** 0.28 s over the instrumented request (C30c D18); 2–7 ms/
  forward (Table A).
- **Evidence:** `c/qwen36.c:6692-6693`; C30c D18. **MEASURED**.

#### T-DEC-24 — Top-k selection and renormalise (decode)
- **Responsibility / computes:** softmax, group-limited top-8, renormalise.
- **Prerequisites:** `T-DEC-23`.
- **Earliest valid execution point:** after the logits row exists.
- **Current execution point:** `moe_ex`, serial path `c/qwen36.c:6804-6885`
  (S=1 never reaches `par_route`, which needs `S ≥ 64`, `:6733`).
- **Why sequential:** `I` — one row, so the parallel path is inapplicable; the
  scan is a single master operation (C30c §6.1).
- **Concurrency potential:** across the 256-expert scan (a reduction); across
  requests only.
- **Shared-resource constraints:** `m->seen`, `m->freq`, `m->route`, `rt_hist`.
- **Cost/scale:** E×K scan, small (C30c §6.1); inside router's 0.28 s.
- **Evidence:** `c/qwen36.c:6733`, `:6804-6885`; C30c §6.1. **MEASURED**
  (router bucket), **INFERRED** (split).

#### T-DEC-25 — Hold the 8 routed experts
- **Responsibility / computes:** `expert_hold` for all `n` routed experts before
  the gu region, then an identity re-check that the slot still holds the id.
- **Prerequisites:** `T-DEC-24`.
- **Earliest valid execution point:** as soon as ids are known; the bytes could
  be hinted earlier (next layer is only approximately predictable).
- **Current execution point:** `moe_gq_decode`, `c/qwen36.c:6454-6460`
  (all holds before the gu region); `expert_hold` `:5289`, `expert_fetch`
  `:5222`.
- **Why sequential:** `R` — 8 slots, `cap = 8`, one mutex-protected cache; the
  holds are serial on the master (C30c §6.1).
- **Concurrency potential:** across the 8 experts (distinct slots), and against
  the shared expert, which does not read routing (C30c §6.1 "could overlap with
  shared expert").
- **Shared-resource constraints:** `g_pilot_mx`, `LCache` slots, page cache,
  `fadvise` ranges.
- **Cost/scale:** 8 mutex + `fadvise`; "not separated" (C30c D20 `[U]`);
  `dec_moe_gu` utilisation 56.9 % is consistent with serialisation or imbalance
  around the hold loop (C30c §6.4).
- **Evidence:** `c/qwen36.c:6454-6460`, `:5222`, `:5289`; C30c §0.2, §6.1,
  §6.4. **MEASURED** (utilisation), **INFERRED** (hold share).

#### T-DEC-26 — Gate/up matmul (decode, fused)
- **Responsibility / computes:** all held experts' gate and up rows in one
  parallel region.
- **Prerequisites:** `T-DEC-25`.
- **Earliest valid execution point:** once slots are held.
- **Current execution point:** `moe_gq_decode`, `c/qwen36.c:6506-6521`
  (`XDEC_MOE_GU` at `:6518`).
- **Why sequential:** `R` — one OMP region over `n·2·gI` row groups; the region
  is a barrier around all 8 experts' gu work.
- **Concurrency potential:** across experts × output row groups (already OMP
  inside the region); across the shared expert outside it; across requests.
- **Shared-resource constraints:** `GU[H]`, slot bytes, OMP team; `gq_rows_u`
  dispatches `gq_rows_f8` / `gq_r16` (`c/qwen36.c:6418-6425`).
- **Cost/scale:** `dec_moe_gu` 4.282 s / 5080 calls, 56.9 % body utilisation
  (C30c §1.1); 44–182 ms/forward MoE total (Table A).
- **Evidence:** `c/qwen36.c:6506-6521`; C30c §1.1. **MEASURED**.

#### T-DEC-27 — SiLU(g)·u (decode)
- **Responsibility / computes:** elementwise `silu(g)·u` for every (expert, row,
  intermediate) triple.
- **Prerequisites:** `T-DEC-26`.
- **Earliest valid execution point:** per element as soon as both lanes exist —
  it could run in the gu region's tail.
- **Current execution point:** `moe_gq_decode`, `c/qwen36.c:6524-6529` (serial
  over `n` experts and `I` lanes).
- **Why sequential:** `I` — separate serial pass after the gu barrier (C30c E10,
  §6.1 "separate pass").
- **Concurrency potential:** across all `n·I` elements; embarrassingly parallel.
- **Shared-resource constraints:** `G`, `U` in place; expert scales
  `gx->sg/su` (`:6526-6527`).
- **Cost/scale:** `n × I` elements, `n ≤ 8`; no timer (C30c §9.5).
- **Evidence:** `c/qwen36.c:6524-6529`; C30c §6.1. **INFERRED**.

#### T-DEC-28 — Down matmul (decode)
- **Responsibility / computes:** all held experts' down rows in one parallel
  region.
- **Prerequisites:** `T-DEC-27`.
- **Earliest valid execution point:** once `H` exists.
- **Current execution point:** `moe_gq_decode`, `c/qwen36.c:6559-6575`
  (`XDEC_MOE_DOWN` at `:6572`).
- **Why sequential:** `R`/`B` — one OMP region, a barrier around all experts'
  down work.
- **Concurrency potential:** across experts × output row groups.
- **Shared-resource constraints:** `Y[H]`, slot bytes, OMP team.
- **Cost/scale:** `dec_moe_down` 2.074 s / 5080 calls, 66.1 % body utilisation
  (C30c §1.1).
- **Evidence:** `c/qwen36.c:6559-6575`; C30c §1.1. **MEASURED**.

#### T-DEC-29 — Ordered accumulate (decode)
- **Responsibility / computes:** sorts the 8 experts by id (insertion sort) and
  adds `w·Y` into `out` in that order.
- **Prerequisites:** `T-DEC-28`.
- **Earliest valid execution point:** per expert once its `Y` exists; the order
  is fixed for bit-identical sums.
- **Current execution point:** `moe_gq_decode`, `c/qwen36.c:6578-6586`.
- **Why sequential:** `I` — expert-id order chosen for bit-identical sums
  (C30c E11, §6.1 "nothing exact").
- **Concurrency potential:** per-token `D` elements are independent; the order
  across experts is not.
- **Shared-resource constraints:** `out[D]`; `ys` post-scale/post-norm
  (`:6583-6584`).
- **Cost/scale:** `n × D` adds + a 64-element sort; no timer.
- **Evidence:** `c/qwen36.c:6578-6586`; C30c E11. **INFERRED**.

#### T-DEC-30 — Shared expert (decode)
- **Responsibility / computes:** `out += sigmoid(sh_gate·x)·(silu(x·Wg)·(x·Wu))·Wd`.
- **Prerequisites:** the pre-MoE normed `x` only; **not** the routing.
- **Earliest valid execution point:** the same moment as `T-DEC-23`.
- **Current execution point:** `moe_ex`, after the routed experts,
  `c/qwen36.c:6968` → `qwen_shared_experts_cpu` B == 1 path `:5913-5924`
  (three `matmul_d` calls per row).
- **Why sequential:** `I` — code order; the CUDA path overlaps it with the
  expert group (`:6913-6933`), the CPU path does not (C30c §5.1 item 1).
- **Concurrency potential:** fully independent of the routed group — the
  clearest independent pair in decode; across heads/rows within its own three
  matmuls.
- **Shared-resource constraints:** `g`, `u`, `hh` scratch; `out[D]`
  (accumulation order with routed experts affects bits); OMP team — three
  regions per token.
- **Cost/scale:** 0.62 s over the instrumented request (C30c D25); 4–13 ms/
  forward (Table A); 3.7–4.0 ms/token CPU at 35B (source `:7413`).
- **Evidence:** `c/qwen36.c:6968`, `:5913-5924`, `:6913-6933`, `:7413`;
  C30c §5.1 item 1. **MEASURED**.

#### T-DEC-31 — Post-MoE residual (decode)
- **Responsibility / computes:** `x += rf_a·moe + rf_b·x`.
- **Prerequisites:** `T-DEC-29` **and** `T-DEC-30`.
- **Earliest valid execution point:** after both writers of `tmp`.
- **Current execution point:** `layers_forward_control`, `c/qwen36.c:7592`.
- **Why sequential:** `M` — closes the layer (C30c E1/E3).
- **Concurrency potential:** across elements only.
- **Shared-resource constraints:** `x[D]`, `tmp[D]`.
- **Cost/scale:** not separately timed.
- **Evidence:** `c/qwen36.c:7592`; C30c E1. **INFERRED**.

### 3.5 Head (decode)

#### T-DEC-32 — Final norm and lm_head (decode)
- **Responsibility / computes:** `rmsnorm(last)` then `logits = last·W_lm`.
- **Prerequisites:** last layer's second residual.
- **Earliest valid execution point:** once the final residual row exists.
- **Current execution point:** `step_ex_control`, `c/qwen36.c:7939-7944` with
  `nlogits = 1`; `tm_add(S,5)` `:7946`.
- **Why sequential:** `M` for norm→matmul; `I` for the `nlogits` loop.
- **Concurrency potential:** across vocabulary output rows (already OMP); in a
  verify, across `nlogits` rows — C30c §5.1 item 5 notes this is a serial loop of
  independent rows today.
- **Shared-resource constraints:** `m->lm_head`, `last[D]`, `logit[V]`.
- **Cost/scale:** 0.76 s over the instrumented request (C30c D27); 5–19 ms/
  forward (Table A).
- **Evidence:** `c/qwen36.c:7939-7946`; C30c D27, §5.1 item 5. **MEASURED**.

#### T-DEC-33 — Logits post-process
- **Responsibility / computes:** `q36_logits_out` — softcap/tanh for muse-class
  models; no-op otherwise.
- **Prerequisites:** `T-DEC-32`.
- **Earliest valid execution point:** immediately after the head.
- **Current execution point:** `step_ex_control`, `c/qwen36.c:7945`; definition
  `:2708-2712`.
- **Why sequential:** `M` — it modifies the logits the sampler reads.
- **Concurrency potential:** across vocabulary entries; also across the verify's
  rows (it is called once over `nlogits·V`, `:7945`).
- **Shared-resource constraints:** `logit[nlogits·V]`.
- **Cost/scale:** no-op for the canonical non-muse model (C30c D28).
- **Evidence:** `c/qwen36.c:7945`, `:2708`; C30c D28. **MEASURED** (no-op).

---

## 4. Summary index

`Axis` = what the task is independent across; `Why` = why it still runs
sequentially (C30c class); `Evid.` = strongest evidence level.

| id | task | axis | why | evid. |
|---|---|---|---|---|
| T-PREP-01 | tokenize | requests | I | M |
| T-PREP-02 | park/unpark | requests (KV_SLOTS>1) | R | I |
| T-PREP-03 | ensure_kv | heads/rows | M | I |
| T-PREP-04 | live prefix match | — | D | M |
| T-PREP-05 | pin restore | disk lookup | I | M |
| T-PREP-06 | disk restore | live/pin decision | I,R | M |
| T-PREP-07 | reset recurrent | layers | M | I |
| T-PREF-01 | embedding | rows | I | M |
| T-PREF-02 | in-layer norm | rows | I | I |
| T-PREF-03 | q/k/v | matrices, rows | I | M |
| T-PREF-04 | q split | rows × heads | I | I |
| T-PREF-05 | qk-norm + RoPE | rows × heads | I | I |
| T-PREF-06 | KV put | rows, kv heads | M,I | I |
| T-PREF-07 | prefill attention | head × row-block | I | M |
| T-PREF-08 | o_proj + gate | rows | M,I | I |
| T-PREF-09 | dn qkv/z | matrices, rows | I | M |
| T-PREF-10 | dn b/a | matrices, rows | I | I |
| T-PREF-11 | dn conv (block) | channels | M | M |
| T-PREF-12 | dn recurrence (block) | value heads | M | M |
| T-PREF-13 | dn out_proj | rows | M,I | M |
| T-PREF-14 | post-branch residual | rows | I | I |
| T-PREF-15 | pre-MoE norm | rows | I | I |
| T-PREF-16 | router matmul | output rows | M | M |
| T-PREF-17 | router top-k | rows (S≥64) | I | M |
| T-PREF-18 | group by expert | — (cross-row) | D | I |
| T-PREF-19 | expert hold/load | experts, layers | R,I | M |
| T-PREF-20 | expert gate/up | experts, rows | R,I | M |
| T-PREF-21 | silu(g)·u | elements | I | I |
| T-PREF-22 | expert down | experts, rows | M,R | M |
| T-PREF-23 | accumulate | tokens | I | I |
| T-PREF-24 | shared expert | routed group | I | M |
| T-PREF-25 | post-MoE residual | rows | M | I |
| T-PREF-26 | final norm + lm_head | vocab rows | M,I | M |
| T-PREF-27 | kv prefix record | — | D | M |
| T-PREF-28 | pcache store | decode | I | M |
| T-PREF-29 | pin save | decode | I | I |
| T-PREF-30 | control poll | — | B | M |
| T-DEC-01 | sample | requests | M | M |
| T-DEC-02 | lookup draft | — | D | M |
| T-DEC-03 | gate pick | — | I | M |
| T-DEC-04 | settle/rollback | layers | I | M |
| T-DEC-05 | control poll | — | B | M |
| T-DEC-06 | SSE emit | next forward | I | I |
| T-DEC-07 | verify forward | rows | M | M |
| T-DEC-08 | embedding | requests | I | I |
| T-DEC-09 | in-layer norm | — | M | I |
| T-DEC-10 | q/k/v | matrices | I | M |
| T-DEC-11 | qk-norm + RoPE | heads | I | I |
| T-DEC-12 | KV put | kv heads | M,I | I |
| T-DEC-13 | decode attention | head tiles | I | M |
| T-DEC-14 | o_proj + gate | heads | M,I | I |
| T-DEC-15 | dn qkv/z | matrices | I | M |
| T-DEC-16 | dn b/a | matrices | I | M |
| T-DEC-17 | dn conv | channels | I | M |
| T-DEC-18 | dn recurrence | value heads | M | M |
| T-DEC-19 | verify snapshot | layers | I | M |
| T-DEC-20 | gated norm | value heads | M | M |
| T-DEC-21 | dn out_proj | output rows | M | M |
| T-DEC-22 | post-branch residual | elements | M,I | I |
| T-DEC-23 | router matmul | output rows | M | M |
| T-DEC-24 | top-k | requests | I | M |
| T-DEC-25 | hold 8 experts | experts, shared expert | R | M |
| T-DEC-26 | expert gate/up | experts × rows | R | M |
| T-DEC-27 | silu(g)·u | elements | I | I |
| T-DEC-28 | expert down | experts × rows | R | M |
| T-DEC-29 | ordered accumulate | elements | I | I |
| T-DEC-30 | shared expert | routed group | I | M |
| T-DEC-31 | post-MoE residual | elements | M | I |
| T-DEC-32 | final norm + lm_head | vocab rows, verify rows | M,I | M |
| T-DEC-33 | logits post-process | vocab rows | M | M |

**Entry count: 70** (7 Phase 0 + 30 prefill + 33 decode).

---

## 5. Gaps in evidence

What C30c does **not** establish, and therefore what this catalogue cannot
quantify. Each gap is a place where the "current versus earliest" difference is
structurally visible but its cost is unknown.

1. **No MoE region for prefill or verify (pre-C30d).** `moe_gq_run`
   (`c/qwen36.c:6591`) carried no `exec_*` hook, and the `XPRE_MOE` hook in
   `gq_matmul_act` lived only inside the x86-only `GQ_F8_ON` branch
   (`c/ggml_quants.h:3290`). On this arm64 host that branch is not compiled at
   all, so the include order (`st.h` before the define) was a second, latent
   defect rather than the only cause. C30d fixes the include order, adds a
   caller-selected region, hooks the architecture-independent row loops in
   `gq_matmul_act`/`gq_matmul2_act`, and adds separate `verify_moe*` and `pre_moe*` envelopes/holds.
   The hold/gate-up/silu/down/accumulate split of `T-PREF-19`–`T-PREF-23` and
   the verify path of `T-DEC-25`–`T-DEC-29` stays **inferred** until a
   post-activation run passes the C30d qualification gate.
2. **No timer for serial glue.** Norms, residuals, `silu`, ordered accumulate,
   sampling, verify snapshot memcpy and slot bookkeeping have no per-task timer
   (C30c §9.5). Their shares in `T-PREF-02/14/15/21/25`, `T-DEC-22/27/29/31`
   are unknown.
3. **Expert "load" is not separated from compute.** `decode_expert_fetch_s` and
   `decode_expert_compute_s` are 0 in GGUF serving (wired only to `moe_xf_run`,
   C30c §9.4). Page-fault time lands inside the expert matmul (C30c §0.2), so
   `T-PREF-19`/`T-DEC-25` hold versus fault cost is unknown.
4. **Barrier/unassigned capacity is not attributable.** "Capacity − body" is
   measured per region (C30c §1.1) but contains barriers, scheduling, imbalance
   and memory stalls together. The ~500 OMP fork/join regions per decode token
   are a **hypothesis** (C30c §8.2), not a measurement.
5. **Verify snapshot cost is bounded, not measured.** The ~63 MiB/row figure is
   config arithmetic (`[H]`, C30c §8.2); the copy is placed correctly (`[F]`) but
   its share of decode is not measured.
6. **Prefill per-row norm/residual share is a hypothesis** (C30c §5.1 item 4,
   `[H]`).
7. **Shared-expert overlap gain on this host is unmeasured.** Structure is `[F]`
   (CUDA overlaps, CPU does not); the recoverable share is `[H]` (C30c §8.2).
8. **The `GQ_FUSED_ROWS = 4` regime penalty is unmeasured.** That verify widths
   5–6 leave the fused kernels on every dense matrix is `[F]`; whether that is
   disproportionately expensive is `[H]` (C30c §7).
9. **Cross-request independence is unmeasured.** `KV_SLOTS>1`/`serve_mux` exist
   but are off (C30c §8.3); no batching measurement exists.
10. **P/E core residency is not observable** with public macOS tooling
    (C30c §9.9), so per-worker imbalance cannot be attributed to topology.
11. **Some tasks share one region already.** `gate/up` is fused
    (`gq_matmul2_act`), so "sequential" for `T-PREF-20`/`T-DEC-26` applies at the
    expert boundary, not between gate and up; no sub-region timer exists.
12. **The earliest valid point of KV put/score is analytic.** That row `s`'s
    score needs only rows `≤ s` follows from the score loop bound (`:5719`,
    `:5818`), but the cost of starting scores before all puts is not measured.

---

## 6. Explicitly out of scope

- **This is not a design proposal.** It contains no scheduling policy, no
  partitioning scheme, no worker-allocation change and no code change. No
  recommendation is made about which task should be overlapped, fused, batched
  or moved.
- **C30d instrumentation must complete before any partitioning change.** The
  first measurement C30c calls for — instrumenting `moe_gq_run` so prefill and
  verify MoE are now instrumented by C30d (envelope + hold + generic row-loop
  hooks), though the split inside the envelope stays inferred until a
  post-activation run qualifies it — and is a
  code change and needs an authorised maintenance window. It has not been made
  here. Until it, the serial-glue timers and the expert fetch/compute split
  exist, the entries marked `INFERRED` cannot be sized, and any partitioning
  change would be justified by structure rather than by measured critical-path
  work.
- **Numerical order is out of scope.** `T-PREF-23`, `T-DEC-29` and the
  chronological context accumulation in `T-PREF-07`/`T-DEC-13` are ordered for
  bit-exactness; this catalogue records that they are ordered, not whether the
  order could change.
- **Cross-request batching** is recorded as unexploited independence (C30c
  §8.3), not evaluated.

## 7. Guardrails honoured

- No file outside `docs/experiments/` was modified.
- No code, scheduler, worker allocation, execution strategy or environment
  change.
- The live server was not interrupted, killed or restarted; `canonical.sh` was
  not run.
- Every line number above was read from the working tree; none is inferred.
- Every cost figure is attributed to C30c or to a source comment, and marked
  `MEASURED` or `INFERRED`.
