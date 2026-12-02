# C30d — Functional summary of the task catalogue

Distillation of `C30D_INDEPENDENT_TASK_CATALOGUE.md` (70 entries) with
`C30C_TASK_DEPENDENCY_MAP.md` as context. Catalogue only: no execution
architecture, scheduling policy or implementation change is proposed.

## 1. Categories of work

Equivalent tasks merged across prefill, speculative verify and ordinary decode; the same functional unit recurs with a different `S`.

| Category | What it does | Entries |
|---|---|---|
| Admission and tokenize | request bytes → token ids | T-PREP-01 |
| State reuse and restore | live prefix match, pin restore, disk snapshot restore, park/unpark | T-PREP-02, -04, -05, -06 |
| Cache sizing and reset | KV growth; zero DeltaNet state and per-request counters | T-PREP-03, -07 |
| Embedding | token ids → hidden rows | T-PREF-01, T-DEC-08 |
| Normalisation | in-layer, pre-MoE and final RMSNorm over rows | T-PREF-02, -15, T-DEC-09; final norm in T-PREF-26 / T-DEC-32 |
| Attention projections | q/k/v; q split into query+gate; qk-norm+RoPE; o_proj×sigmoid(gate) | T-PREF-03, -04, -05, -08; T-DEC-10, -11, -14 |
| KV write | current k/v rows into the cache (ring variant on sliding layers) | T-PREF-06, T-DEC-12 |
| Attention traversal | score → row softmax → context summed in position order | T-PREF-07, T-DEC-13; verify rows inside T-DEC-07 |
| DeltaNet projections | qkv, z, b, a matmuls | T-PREF-09, -10; T-DEC-15, -16 |
| DeltaNet recurrence chain | causal conv + ring carry, gated delta rule, gated norm, out_proj | T-PREF-11, -12, -13; T-DEC-17, -18, -20, -21 |
| Residual stream | first and second residual adds of a layer | T-PREF-14, -25; T-DEC-22, -31 |
| Routing | router matmul, softmax/group top-k/renorm, group pairs by expert | T-PREF-16, -17, -18; T-DEC-23, -24 |
| Expert residency | hold, slot alloc/evict, mmap pointer + fadvise hint | T-PREF-19, T-DEC-25 |
| Expert compute | gate/up, silu(g)·u, down, ordered accumulate | T-PREF-20–23, T-DEC-26–29 |
| Shared expert | routing-independent FFN added into `out` | T-PREF-24, T-DEC-30 |
| Head, sampling, speculation | lm_head, logits post-process, sample, draft, width gate, verify forward, snapshot, settle/rollback | T-PREF-26; T-DEC-32, -33, -01, -02, -03, -07, -19, -04 |
| Persistence and plumbing | KV prefix record, pcache store, pin save, control polls, SSE emit | T-PREF-27, -28, -29, -30; T-DEC-05, -06 |

## 2. Must execute sequentially for correctness

- **Layer chain:** T-PREF-25 (second residual) closes layer *i*, and the next layer's T-PREF-02 reads the result (E1); every in-layer entry inherits this.
- **DeltaNet conv ring:** T-PREF-11 / T-DEC-17 carry the ring in row order; row *r+1* reads what row *r* appended (E8).
- **DeltaNet recurrence:** T-PREF-12 / T-DEC-18 read and advance the same matrix in place, so token order is mandatory (E8).
- **KV put before score:** T-PREF-06 / T-DEC-12 (E5); a row must be visible before it is read, and ring writes deliberately follow the score loop.
- **Gate then projection:** T-PREF-08 / T-DEC-14; the output gate multiplies `ctx` before `W_o`.
- **Routing chain:** T-PREF-16 → -17 → -18 → -19 (E13/E14); a token cannot be dispatched before its experts are chosen and grouped.
- **gu → silu → down:** T-PREF-20 → -21 → -22, T-DEC-26 → -27 → -28 (E10).
- **Fixed summation order:** T-PREF-23 / T-DEC-29 add experts in ascending id (E11) and T-PREF-07 / T-DEC-13 sum context in ascending position (E6); these are bit-exactness contracts rather than arithmetic necessities, but the catalogue treats them as binding.
- **Sample then consume:** T-DEC-01 produces the token that T-DEC-08 embeds and T-DEC-02 drafts from; a verify (T-DEC-07) must finish before T-DEC-04 settles or rolls back.
- **State preparation:** T-PREP-03/05/06/07 precede layer 0; T-PREF-27 may record ids only once the state exists (E23); T-PREF-28/29 photograph the final post-prefill state.
- **Verify snapshot placement:** T-DEC-19 copies state between row *r*'s recurrence and row *r+1*'s.

## 3. Mathematically independent but currently sequential

- q, k and v are three separate OMP regions over the same `nrm` (T-PREF-03, T-DEC-10); q-split (T-PREF-04) and per-head qk-norm/RoPE (T-PREF-05, T-DEC-11) are row × head independent.
- DeltaNet qkv vs z (T-PREF-09, T-DEC-15) and b vs a (T-PREF-10, T-DEC-16) are four independent matmuls from one norm.
- Prefill norms and residuals are plain `for (s…)` loops over independent rows: T-PREF-02, -14, -15, -25; likewise the per-layer memset in T-PREP-07 and the per-head KV copy in T-PREP-03.
- Conv channels are independent (T-PREF-11 is already OMP); T-DEC-17 stays serial by explicit choice because per-channel work is smaller than a fork/join.
- Router top-k rows are independent and already parallel at `S ≥ 64` (T-PREF-17); at `S = 1` there is one row, so T-DEC-24 has nothing to split.
- silu(g)·u is elementwise over `n·I` (T-PREF-21, T-DEC-27) and waits only on the gu barrier.
- Accumulation across *tokens* is independent even though the expert order within a token is fixed (T-PREF-23, T-DEC-29).
- lm_head loops independent logits rows (T-PREF-26, T-DEC-32), visible in a verify with `nlogits > 1`.
- The shared expert (T-PREF-24, T-DEC-30) depends only on the normed input, not on routing or any routed-expert result.
- Writes that do not feed the next forward are independent of it: pcache store and pin save (T-PREF-28/29), KV prefix record (T-PREF-27), SSE emit (T-DEC-06).
- Restore alternatives (T-PREP-04/05/06) are independent decisions that write the same buffers; rollback pointer swaps (T-DEC-04) are per-layer independent.
- Across requests everything is independent, but `KV_SLOTS=1` and `capacity=1` admission (C30c R4) forbid exploiting it.

## 4. Independent but constrained by shared resources

- **Expert slots:** `cap = 8 = topk` behind one `g_pilot_mx`-protected cache; prefill holds and computes one expert at a time, and *e+1*'s hold and hint are issued only after *e* has been computed (T-PREF-19/20/22, T-DEC-25/26/28).
- **mmap page faults:** bytes fault inside the expert matmul on whichever worker touches the page first, not during the hold or the `WILLNEED` hint (T-PREF-19, T-DEC-25); the page cache is shared with all other work.
- **OMP team:** every `matmul_d`/`gq_*` region forks and joins (T-PREF-03/09/10, T-DEC-10/15/16); the prefill sgemm attention path (T-PREF-07) runs on Accelerate's pool and leaves the OMP team idle meanwhile.
- **Per-worker scratch:** score rows must not alias across workers (T-PREF-07, T-DEC-13).
- **`out[]` accumulation buffer:** routed accumulate (T-PREF-23, T-DEC-29) and shared expert (T-PREF-24, T-DEC-30) write the same destination, so addition order affects bits.
- **One live model state:** pin and disk restore overwrite the same `DN_rec`/`DN_conv` (T-PREP-05/06), stores read it (T-PREF-28/29), T-DEC-19 copies from it.
- **KV arena and stride:** T-PREF-03 fixes the row stride before T-PREF-06/07 can address rows; park/unpark moves the same arena (T-PREP-02).
- **Process plumbing:** control polls and SSE share one stdin/stdout path with single-slot serving (T-PREF-30, T-DEC-05/06); sampling uses one global RNG (T-DEC-01).

## 5. Where overlap is structurally possible

- **Shared expert with the routed group** (T-PREF-24 / T-DEC-30): the clearest pair, both read the normed input. Caveat: the shared `out[]` addition order fixes bits.
- **silu(g)·u in the gu region's tail** (T-PREF-21, T-DEC-27). Caveat: none mathematical; only the existing barrier separates them.
- **Expert `e+1` readahead with expert `e` compute** (T-PREF-19). Caveat: slot availability (cap = topk) and page-cache eviction; residency must not change results, which is why speculative prefetch is disabled where bits depend on it.
- **pcache store (T-PREF-28) and pin save (T-PREF-29) with the first decode steps.** Caveat: the state must be photographed before mutation, and the staging-copy cost is unmeasured.
- **Disk restore `pread` with the live/pin decisions** (T-PREP-06). Caveat: all three write the same buffers, so last writer wins.
- **SSE emit with the next forward** (T-DEC-06). Caveat: frame order per request.
- **KV prefix record memcpy with logits work** (T-PREF-27). Caveat: it must follow the state it describes.
- **Layer *L*'s verify snapshot with layer *L+1*'s recurrence** (T-DEC-19). Caveat: needs a second state copy; row *r+1* must not mutate before the copy.
- Control polls (T-PREF-30, T-DEC-05) are already ~free and need no overlap.

## 6. Independence still uncertain

- **Inside the MoE envelope:** C30d now separates prefill, verify and decode MoE (`pre_moe_whole`, `verify_moe_whole`, `dec_moe_whole`) and hooks the arm64-generic row loops, so the envelopes are instrumented; the hold / gate-up / silu / down / accumulate split inside them stays inferred until a post-activation qualification run. Covers T-PREF-19–23 and T-DEC-25–29.
- **Serial glue has no timer:** norms, residuals, silu, ordered accumulate, sampling and the verify snapshot memcpy — T-PREF-02/14/15/21/25, T-DEC-22/27/29/31.
- **Expert "load" is not separated from fault:** fetch/compute timers are zero on the GGUF path and page-fault time lands inside the matmul (T-PREF-19, T-DEC-25), so hold cost versus fault cost is unknown.
- **Barrier versus stall:** "capacity − body" mixes barriers, imbalance and memory stalls; the ~500 OMP regions per decode token remains a hypothesis (T-PREF-03/09/10, T-DEC-10/15/16).
- **Verify snapshot size:** ~63 MiB per row is config arithmetic, placement is known, share of decode time is not (T-DEC-19).
- **Width regime:** `GQ_FUSED_ROWS = 4` is a hard kernel boundary, but whether widths 5–6 are disproportionately expensive is unmeasured (T-DEC-07 with T-PREF-20/22, T-DEC-26/28).
- **Cross-request independence:** `KV_SLOTS > 1` / `serve_mux` exist but are off; no batching measurement exists (T-PREP-01/02 and the whole catalogue).
- **Earliest valid KV-put point:** that row *s* needs only rows ≤ *s* is analytic from the loop bound; the cost of starting scores early is not measured (T-PREF-06/07).
- **Per-worker topology:** P/E-core residency is not observable with public macOS tooling, so imbalance cannot be attributed (all parallel entries).
- **Gate/up is already fused** (`gq_matmul2_act`): "sequential" for T-PREF-20 / T-DEC-26 means at the expert boundary, not between gate and up.
