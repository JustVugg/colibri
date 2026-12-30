/* qwen36_tier.h -- optional CUDA VRAM expert tier for the qwen36 engine.
 *
 * Applies colibri's placement concept ("route -> place -> overlap -> learn")
 * one level up from the GLM disk tier: experts live in RAM, the *hot* ones
 * are promoted into DEVICE_LOCAL VRAM across one or more GPUs and computed
 * there via the existing CUDA backend (backend_cuda.cu, expert-group API).
 *
 *  - Every expert has one home device (eid % n_gpus), no duplicates.
 *  - Routing heat decides who earns VRAM (LFRU semantics from tier.h, with
 *    hysteresis); a warmstart pre-fills the budget before the first token,
 *    ordered by a persisted heat table (HEAT_FILE) when available.
 *  - Uploads run on a background thread through staging copies; decode never
 *    blocks on placement. A VRAM miss falls back to the CPU int8 path and
 *    overlaps with the in-flight GPU groups.
 *
 * Enable with COLI_CUDA=1 [COLI_GPUS=0,1] [CUDA_EXPERT_GB=<G>|auto]
 * [HEAT_FILE=<path>] [QT_NO_WARMSTART=1]. Compiled only when the build sets
 * -DCOLI_CUDA (CUDA=1); otherwise the inline stubs below keep the engine
 * CPU-only with zero overhead. */
#ifndef QWEN36_TIER_H
#define QWEN36_TIER_H
#include <stdint.h>
#ifdef COLI_SYCL
#include "qwen36_expert_upload.h"
#endif
#define QT_VIS_MATS 12   /* qt_vision_blocks: a tower block's arrays */

/* The tier's running counters (qt_counters): hits = routed experts computed on the card, miss =
 * routed experts the CPU computed instead. A request's share is the difference of two reads. */
typedef struct { uint64_t hits, miss, uploads, swaps, q_full_skips; } QtCounters;

/* A block-format matrix's rows read as they upload, a range at a time through one bounded
 * buffer (qwen36 reads a GGUF's straight from the file): read(ctx, row0, n, buf) puts rows
 * [row0, row0 + n) in buf, n a multiple of align but for the last range, n * row_bytes <= cap.
 * Handed to the qt_*_init_fmt calls instead of their w (NULL); the backend must take a range
 * (coli_cuda_tensor_upload_rows). */
typedef struct { int (*read)(void *ctx, int row0, int n, void *buf); void *ctx, *buf; size_t cap, row_bytes; int align; } QtRows;

#ifdef COLI_CUDA

/* Init after model load. Returns 1 when the tier is active.
 * cap_experts_per_layer >= n_experts (full RAM residency): the tier keeps raw
 * pointers into the expert slots, which are never evicted. Any smaller cap:
 * copy mode, as for fp8 below -- the slots are recycled, so the tier copies an
 * expert while the engine holds it (qt_note) and keeps no pointer
 * (qt_streaming() says which). */
/* expert_is_int4: 1 = pesi int4 impacchettati (fmt=4), 0 = int8 (fmt=1), -1 =
 * no expert format the tier takes (the mixed layout): the devices hold the
 * dense trunk only. Il chiamante lo determina dalla TAGLIA SU DISCO, non da
 * meta.ebits, che su qualche container mente (cfr. il rilevamento in qwen36.c).
 * The tier is also trunk-only for int8 experts with grouped scales and for
 * COLI_PLACE experts=cpu; qt_experts_on() is 0 then. */
/* Before qt_init: the int4 bytes qt_note hands over are expert_ffn.h's planar
 * blocks (the engine's RAM layout when its shared kernel runs the CPU's
 * experts), not the container's signed pairs; staging converts them. */
void qt_source_planar(int on);
/* Before qt_init: the bytes qt_note hands over live only for the call (RAM slots that get
 * recycled, a conversion buffer), so the tier copies each expert as it passes even when RAM
 * holds every expert (cap >= the experts a layer). */
void qt_note_copies(int on);
/* R4 role split: park the dense-i8 lm_head on its own CUDA device
 * (COLI_LMHEAD_GPU=<dev>). One GEMV per token, at token end — outside the
 * per-layer latency chain — so a slower second card can host it without
 * pacing the expert stream. qt_init places no experts on that device. */
int  qt_lmhead_init(const int8_t *q, const float *sc, int I, int O);
int  qt_lmhead_matmul(float *y, const float *x, int I, int O);

/* ---- placement table (R4) ------------------------------------------------
 * Every movable piece of the forward pass can be pinned to the CPU or to a
 * specific CUDA device, so configurations can be A/B'd instead of argued
 * about. One variable, not one per component:
 *
 *   COLI_PLACE="experts=0,lmhead=0,dnproj=1,dnout=1,attnproj=cpu"
 *
 * Target is `cpu` or a CUDA ordinal. A component may also be split across
 * cards by layer count, joined with '+' so it cannot be confused with the
 * component separator:
 *
 *   COLI_PLACE="dnproj=0:15+1:15"   first 15 DeltaNet layers on dev 0, rest on 1
 *
 * Unnamed components keep their default (CPU; experts keep following
 * COLI_GPUS). Splitting matters because the DeltaNet projections hang
 * serially in the layer chain anyway -- a slower card delays only its own
 * layers, never the whole stream, which is what sank asymmetric EXPERT
 * placement. `layer` is the model layer index; pass 0 for whole-model
 * components like lmhead. */
#define QT_PLACE_CPU (-1)
int  qt_place_of(const char *component, int layer);
/* Automatic placement (COLI_PLACE unset or "auto"; "off" disables). The
 * engine offers each trunk component with its byte size BEFORE qt_init --
 * "lmhead" once (layer 0), "dnproj" per DeltaNet layer -- and qt_init decides
 * by bytes saved per token per byte of VRAM, pricing displaced experts by
 * heat. The decision is what qt_place_of() then returns, and the placed
 * bytes come out of that device's expert budget. Sizes only; the tensors
 * follow through qt_lmhead_init / qt_dnproj_init as before. */
void qt_trunk_offer(const char *component, int layer, size_t bytes);
/* The same, for a component whose size the engine can lower: where `bytes` are more than the offers before it left of
 * the device, the placer asks fit(room) for the bytes to take there instead (0: none fit) and says so when none do.
 * Without it such an offer is passed over without a word, and what it was to keep free goes to the experts.
 * fit(0) is the placer taking its question back: the size fit gave was not placed after all (the experts it would
 * displace are worth more), so whatever the engine lowered to reach that size goes back to what it was. */
void qt_trunk_offer_fit(const char *component, int layer, size_t bytes, size_t (*fit)(size_t room));
void qt_trunk_offer_plan(size_t (*plan)(size_t room));   /* the last offer's size once its device's room is known */
/* The automatic placement is a prediction; the engine measures it at startup
 * (one GEMV both ways, qwen36.c trunk_probe_gpu_wins) and withdraws the whole
 * trunk when the GPU loses, giving the bytes back to the expert budget. Only
 * the automatic placement can be withdrawn; a COLI_PLACE list stands. */
int  qt_place_is_auto(void);
void qt_trunk_withdraw(const char *why);
/* The experts back to the CPU as well (the same probe; #2211), when the allowance is
 * automatic (CUDA_EXPERT_GB unset or auto). Before the warm start: nothing resident yet. */
void qt_experts_withdraw(const char *why);
/* Bytes the engine will put on the device after the tier sizes itself (the CUDA chain's own
 * router, b|a and gate rows), kept out of the automatic allowance. Call before qt_init. */
void qt_reserve(size_t bytes);
size_t qt_headroom(size_t total);   /* what the allowance leaves free of a card of `total` bytes */
/* The chain's KV mirrors at the whole context (full) and at their least (least), kept out of the automatic allowance
 * as qt_reserve's bytes; where the card would hold every expert of a GGUF with less of that room, the tier takes what
 * it lacks from it (down to least) and qt_mirror_room says what is left, the positions the chain plans its mirror for
 * (it grows past them by taking experts back, qt_chain_give_back); (size_t)-1 where it took nothing. Call before
 * qt_init. */
void qt_reserve_mirror(size_t full, size_t least);
size_t qt_mirror_room(void);
/* more to keep out of the first device's expert budget, sized from the room the trunk leaves there (fn(room,
 * experts): bytes; experts 0 when no expert goes to the card): the planned places of several conversations
 * (qwen36's q36_places_plan), whose count depends on that room. Never out of the trunk's room. */
void qt_reserve_fn(size_t (*fn)(size_t room, int experts));
void qt_reserve_short(size_t bytes, size_t experts);   /* out of the expert budget only when fewer than `experts` fit */
/* a chain's prompt staging past the `base` bytes of its reserve, toward `full` (qwen36_tier.c's
 * rule); qt_stage_extra: the bytes the budget gave it. Call before qt_init_gguf. */
void   qt_reserve_stage(size_t base, size_t full);
size_t qt_stage_extra(void);
/* A GGUF's arena slots at each layer's own size (one device; a chain takes them over through
 * qt_chain_arena_exact, not qt_chain_arena). Call before qt_init_gguf. */
void qt_gguf_exact_slots(int on);

/* DeltaNet input projections, qkv ++ z fused into one resident tensor per
 * layer: one GEMV instead of two, and the engine's qkv/z buffers are laid out
 * contiguously so the result needs no split copy. */
int  qt_dnproj_init(int layer, const int8_t *q, const float *sc,
                    int I, int O, int device);
int  qt_dnproj_matmul(int layer, float *y, const float *x, int I, int O);
int  qt_dnproj_ready(int layer);
int  qt_dnproj_matmul_batch(int layer, float *y, const float *x, int S, int I, int O);

/* The whole DeltaNet layer on the device (backend coli_cuda_dn_*): after the
 * input projection (qt_dnproj_init) and the out_proj (a qt_dense handle) have
 * both landed on the same device, qt_dn_gpu_init puts the layer's conv ring,
 * recurrent state and norm/conv weights there too; qt_dn_gpu_step then runs a
 * decode token end to end on the card, host in, host out. The host copy of
 * the state stays the engine's, moved with qt_dn_gpu_set/get_state whenever
 * the CPU path (prefill, snapshot, reset) needs it. A failing step turns the
 * layer off, like every other GPU path here, and the engine continues on the
 * CPU from the state it can still get back. */
int  qt_dn_gpu_init(int layer, int vh, int vk, int kdim, int vdim, int conv_dim, int convk, int hidden,
                    const float *conv_w, const float *norm_w, float eps, int dnout_handle_plus1);
int  qt_dn_gpu_ready(int layer);
/* the same from three dense handles (in_proj qkv, in_proj z, out_proj), all on one
 * device -- qwen38's trunk items; gate_sigmoid: the gated norm's gate (1 = sigmoid(z)) */
int  qt_dn_gpu_init_dense(int layer, int vh, int vk, int kdim, int vdim, int conv_dim, int convk, int hidden,
                          const float *conv_w, const float *norm_w, float eps, int gate_sigmoid,
                          int proj_handle_plus1, int projz_handle_plus1, int dnout_handle_plus1);
int  qt_dn_gpu_set_state(int layer, const float *ring, const float *rec);   /* NULL = zero */
int  qt_dn_gpu_get_state(int layer, float *ring, float *rec);
int  qt_dn_gpu_step(int layer, const float *x, float *out, const float *egh, const float *beta);
/* Generic resident dense matrix (int8 per-row, one GEMV per call), addressed
 * by a handle: the Qwen3.8 trunk uses this for every matrix it places. Offer
 * the size with qt_trunk_offer(name, layer, bytes) before qt_init, ask
 * qt_place_of(name, layer) after it, then hand the quantized bytes here.
 * Returns the handle (>= 0) or -1 (stays on the CPU). */
int  qt_dense_init(const int8_t *q, const float *sc, int I, int O, int device);
/* The same three with the tensor's format: 1 int8 rows (scales sc), 100 + ggml type a GGUF's
 * blocks as the file has them (sc NULL: the backend's block formats, coli_cuda_block_elems);
 * a block format's rows from rows instead of w where rows is not NULL. */
int  qt_dense_init_fmt(const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O, int device);
int  qt_lmhead_init_fmt(const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O);
int  qt_dnproj_init_fmt(int layer, const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O, int device);
/* A GGUF whose qkv and z rows have different ggml types (unsloth's dynamic mixes, in about
 * half of a Qwen3.8-27B's DeltaNet layers): qt_dnproj_init_fmt takes qkv's rows alone and this
 * z's, each in its own type, on the same device; qt_dnproj_matmul_batch still answers qkv ++ z.
 * A failure takes the layer's qkv off the device too: one without the other is no projection. */
int  qt_dnproj_z_init_fmt(int layer, const void *w, const QtRows *rows, int fmt, int I, int O, int device);
int  qt_dense_matmul(int handle, float *y, const float *x, int I, int O);
/* Row-major x[S,I] -> y[S,O], using the same resident int8 tensor. */
int  qt_dense_matmul_batch(int handle, float *y, const float *x, int S, int I, int O);
/* Qwen3.8's Q38_TRUNK_GPU_I8: a resident int8 matrix times activations quantized as the CPU path does -- its bits */
int  qt_dense_matmul_i8act(int handle, float *y, const signed char *xq, const float *sx, int S, int I, int O);
int  qt_dense_count(void);
/* The resident tensors behind the handles, for the dense chain (qwen36_cuda_chain.h):
 * the backend's object and the CUDA ordinal it lives on; NULL when nothing is placed. */
struct ColiCudaTensor *qt_dense_tensor(int handle, int *dev);
struct ColiCudaTensor *qt_dnproj_tensor(int layer, int *dev);
/* z's tensor of a layer whose in_proj is two (qt_dnproj_z_init_fmt); NULL when it is one */
struct ColiCudaTensor *qt_dnproj_z_tensor(int layer, int *dev);
struct ColiCudaTensor *qt_lmhead_tensor(int *dev);
#ifdef COLI_SYCL
/* rows [row0, row0 + n) of the int8 lm_head (O rows of I; q, sc: every row, the engine's) on device dev too, a
 * tensor of their own the tier frees: a chain splitting the head by vocabulary; NULL where not so placed */
struct ColiCudaTensor *qt_lmhead_part(const int8_t *q, const float *sc, int I, int O, int row0, int n, int dev);
#endif

/* fp8 streaming mode (Qwen3.8): experts arrive as e4m3 bytes with 128x128
 * block scales and do NOT all fit in RAM. cap may be smaller than n_experts;
 * the tier copies what it uploads inside the qt_note call and keeps no
 * pointer into the engine's slot. e4m3_lut is quant.h's E4M3_LUT, published
 * to the backend so fmt=8 uploads are accepted. */
/* Init returns 0 without changing an active tier. Shut down before reinit;
 * callers must serialize init/shutdown with new work. */
int  qt_init_fp8(int n_layers, int n_experts, int hidden, int inter,
                 int cap_experts_per_layer, int topk, const float *e4m3_lut);
int  qt_init(int n_layers, int n_experts, int hidden, int inter,
             int cap_experts_per_layer, int topk, int expert_gs,
             int expert_is_int4);
/* A GGUF's experts as the file has them (fmt 100 + ggml type: the backend's block formats,
 * coli_cuda_block_elems): gate and up of type tg[l], down of td[l] in layer l, one gate (or
 * up) matrix gu_bytes[l] bytes and one down d_bytes[l]; qt_note hands over the file's rows
 * (g4, u4, d4; no scales); copy 1: those rows live only for the call (copy mode, as below
 * full residency). The residents compute in the dense chain's frame (qt_chain_layer_format)
 * and in the tier's expert groups. */
int  qt_init_gguf(int n_layers, int n_experts, int hidden, int inter,
                  int cap_experts_per_layer, int topk, const int *tg, const int *td,
                  const size_t *gu_bytes, const size_t *d_bytes, int copy);
int  qt_ready(void);
/* y[rows, out] = x @ w^T in float32 on the tier's first card, w uploaded for the call and freed after
 * it (the Qwen vision tower's matrices): 1 when the card computed it, 0 and y untouched otherwise */
int  qt_vision_matmul(float *y, const float *x, const float *w, int rows, int in, int out);
/* the tower's attention on the same card (coli_cuda_vision_attention): 1 when the card did it */
int  qt_vision_attention(float *out, const float *qkv, int n, int heads, int D, float scale);
/* x [n][heads * D] through `count` of the tower's blocks on the same card (coli_cuda_vision_blocks);
 * mats: QT_VIS_MATS host arrays a block, norm1 w b, norm2 w b, qkv w b, proj w b, fc1 w b, fc2 w b.
 * 1 when the card did them all (x their output), 0 and x untouched otherwise */
int  qt_vision_blocks(float *x, int n, int heads, int D, int inter, float eps, const float *cos_t, const float *sin_t,
                      const float *const *mats, int count);
int  qt_streaming(void);   /* copy mode: no pointer into the engine's slots is kept */
int  qt_experts_on(void);  /* some device has room for experts (not trunk-only) */
int  qt_is_resident(int layer, int eid);
void qt_shutdown(void);

/* Call for each routed expert the CPU computes (pointers to the RAM slot:
 * packed int4, planar int4 after qt_source_planar(1), or, on an int8
 * container, the live int8 weights -- tier fmt=1 is accepted since #1334; see
 * also #1391 for the decode-path offer). Counts its heat (qt_issue counts the
 * hits') and may enqueue a background upload; in copy mode the bytes are
 * copied before this returns. */
void qt_note(int layer, int eid,
             const uint8_t *g4, const uint8_t *u4, const uint8_t *d4,
             const float *gs, const float *us, const float *ds);

/* Launch the GPU groups for the resident subset of the K selected experts
 * (async, all devices in parallel). Returns a bitmask of the k handled by
 * the GPU. Compute the misses on the CPU, then call qt_take(). */
uint32_t qt_issue(int layer, const int *eids, int K, const float *x);
uint32_t qt_issue_mode(int layer, const int *eids, int K, const float *x, int skip_full_scan);
/* qt_issue with an input row of its own for each k (xk[k]): the slots of several rows in one group */
uint32_t qt_issue_rows(int layer, const int *eids, int K, const float *const *xk);

/* Collect all GPU results and accumulate val[k]*y_k into out[hidden].
 * Returns 0 on collection failure, leaving out unchanged. The caller must
 * stop inference: experts selected by qt_issue were not computed on CPU. */
int qt_take(uint32_t mask, const float *val, int K, float *out);
/* qt_take with Muse Spark's norm on every expert's row first: out += w * row*s / rms(row*s),
 * eps inside the root (the CPU path's products, in its order) */
int qt_take_scaled(uint32_t mask, const float *val, int K, float *out, const float *s, float eps);
/* Collect raw expert outputs into caller-owned rows[k*stride + 0..hidden).
 * Copy only GPU ranks; CPU rows/padding remain untouched. Drain every issued
 * device and validate the complete rank mask before publishing any row. Return
 * 0 on failure with rows unchanged. Always release the issue, including mask0.
 * The caller supplies K rows, stride in floats >= hidden, disjoint from the
 * backend's borrowed result buffers. No borrowed pointer escapes this call. */
int qt_take_rows(uint32_t mask, int K, float *rows, size_t stride);

/* Warmstart: plan the full fill set (heat order, budget reserved), then any
 * number of loader threads may call qt_note_planned per planned expert. */
int  qt_plan_fill(int *layers, int *eids, int max);
/* A layer that routes nothing (Flint's dense layers): qt_plan_fill skips it. */
void qt_layer_off(int layer);
void qt_note_planned(int layer, int eid,
             const uint8_t *g4, const uint8_t *u4, const uint8_t *d4,
             const float *gs, const float *us, const float *ds);
int  qt_fill_next(int *layer, int *eid);
void qt_note_block(int layer, int eid,
             const uint8_t *g4, const uint8_t *u4, const uint8_t *d4,
             const float *gs, const float *us, const float *ds);
void qt_fill_wait(void);   /* blocks until every enqueued upload is resident (not merely dequeued) */

/* Re-plan the resident set from the prompt's own routing. counts[] are this
 * prompt's routing counts per expert: for layer >= 0 one layer's ne counts
 * (the engine calls this after each prefill layer's routing, so the swaps of
 * layer L upload while layers L+1.. still compute), for layer < 0 the whole
 * nl*ne table. Residents the prompt never routed to are swapped, budget-
 * neutral, for the prompt's most-routed non-residents of the same layer (or
 * device, for the whole-table form), through the victim-first swap the LFRU
 * tick uses, while the newcomer's count strictly exceeds the victim's. As
 * many swaps as the upload queue takes start at once, the rest are pending
 * and drain on later calls and, a few per token, on the decode ticks: nothing
 * blocks. Returns the pairs planned by this call. */
int  qt_replan(int layer, const uint32_t *counts, int max_swaps);
/* Experts the tier evicted since the last call (LFRU and re-plan swaps), as
 * (layer, eid) pairs, oldest first; the engine rebuilds their CPU copies ahead
 * of the miss path. Bounded ring: what overflows is simply not reported, the
 * miss path rebuilds lazily as before. Returns the count written. */
int  qt_evicted_take(int *layers, int *eids, int max);
/* Snapshot the hit/miss counters; qt_stats then also reports the hit rate
 * from this point on (the engine marks the prefill/decode boundary). */
void qt_stats_mark(void);
/* The counters now; 0 (all zero) when the tier is off. */
int  qt_counters(QtCounters *out);

/* One telemetry block on stderr: residency, hits/misses, uploads per device. */
void qt_stats(void);

/* The dense chain's routed experts (the engines' *_cuda_chain.h: cc_route, cc_moe): the
 * chain computes the residents on its device by address and the host the rest.
 *   qt_chain_epoch     moves with every change of residency: the chain's table is stale
 *   qt_chain_resident  expert eid of layer, resident on CUDA ordinal device: its tensors
 *   qt_chain_hold      1 before a forward that reads the table, 0 after: no swap writes
 *                      into a resident while one is held (an eviction clears the flag at
 *                      once and moves the epoch, its buffers wait)
 *   qt_chain_count     the books qt_issue keeps for K routed ids of one row (-1 skipped):
 *                      the heat of the residents, hits and misses, the LFRU tick at layer 0
 *   qt_chain_format    the residents' format as the backend holds them (1 int8, 2 int4,
 *                      4 int4 per gs inputs, 8 fp8-e4m3, 100 a GGUF's types by layer) and gs
 *   qt_chain_layer_format  layer's gate/up and down formats (100 + ggml type for a GGUF)
 *   qt_chain_devices   the tier's device count
 *   qt_chain_history   1 when the warm start's set came from a history (HEAT_FILE, or an
 *                      engine's qt_heat_order); 0: the experts in index order */
unsigned qt_chain_epoch(void);
int  qt_chain_resident(int layer, int eid, int device, struct ColiCudaTensor **g, struct ColiCudaTensor **u, struct ColiCudaTensor **d);
void qt_chain_hold(int on);
void qt_chain_count(int layer, const int *eids, int K);
/* One lock for consecutive rows of the same layer, with the same per-row accounting. */
void qt_chain_count_rows(int layer, const int *eids, int rows, int K);
int  qt_chain_format(int *fmt, int *gs);
int  qt_chain_layer_format(int layer, int *fmt, int *fmt_d);
/* a GGUF's arena for a chain that moves the experts itself (qwen36_tier.c's comment) */
int  qt_chain_arena(void **base, size_t *slot, size_t *off_u, size_t *off_d, int *nslots);
/* the exact arena (qt_gguf_exact_slots) for such a chain: one allocation of `bytes`, `bump` of them
 * carved into the residents' slots and the freed ones (qt_chain_slot: a resident's offset in
 * 256-byte units); each layer's slot bytes, gate/up/down offsets in it and size class, a class's
 * freed slots (byte offsets). 0: not that arena */
typedef struct {
    void *base; size_t bytes, bump; int nl, ncls;
    const size_t *lsl, *lou, *lod; const int *lcls;
    const size_t *const *cfree; const int *cnfree;
} QtChainArena;
int  qt_chain_arena_exact(QtChainArena *a);
int  qt_chain_slot(int layer, int eid);
void qt_chain_own(void);
/* copy mode: 1 when a qt_note of the expert now would copy it (convert the bytes only then);
 * qt_note_heat counts a pass of one the engine does not hand over */
/* the warm start's order from an engine's expert history (counts[l][e], nl x ne) */
void qt_heat_order(uint32_t *const *counts, int nl, int ne);
int  qt_note_wanted(int layer, int eid);
/* copy mode: recompute the coldest resident a device (qt_note_wanted's bar) without a tick, for an engine
 * that notes experts where no tick runs (a prompt pass) */
void qt_cold_refresh(void);
void qt_note_heat(int layer, int eid);
void qt_note_heat_pass(int layer, int eid);   /* a prompt pass's: none with a trunk-only tier or the chain's */
/* a prompt chunk's resident experts on the card (Q38_PREFILL_GPU): the device an expert is resident on now (-1: none,
 * a hint), and a synchronous group of up to 64 resident experts of one device, rows[i] rows each, x and y expert by
 * expert; 0: not computed (an expert not resident, a decode group open, the backend refused) */
int  qt_resident_home(int layer, int eid);
int  qt_prefill_group(int layer, const int *eids, const int *rows, int n, const float *x, float *y);
/* qt_prefill_group for a chain's step with more than one card: the same group on a card other than the one the chain
 * runs on (qt_chain_card), taken while the chain holds the tier; 0 for a group on the chain's card, or before
 * qt_chain_card names it */
int  qt_peer_group(int layer, const int *eids, const int *rows, int n, const float *x, float *y);
void qt_chain_card(int device);
/* before qt_init: every trunk offer on one card, the one with the most room (an engine whose device chain runs its
 * layers on one card); a layer placement (QT_HOME=layer) keeps its own */
void qt_trunk_together(int on);
#ifdef COLI_SYCL
/* Qwen38 offers the open-context check for one GGUF initialization only.
 * 0 means the ordinary tier, 1 alternating experts, 2 first device first. */
void qt_q38_split_offer(int (*pair)(int, int));
int qt_q38_split_mode(void);
/* Synchronous grouped gs64 INT4 prompt pass. Only the chain owner can call
 * during a hold, after the routing readback and with no device wait on the
 * host. Up to 64 experts from one home, x and y packed by expert. allow_stage
 * also permits one nonresident from the fully cached warm start. Returns
 * 1 on success, 0 to use the CPU, -1 on backend failure (abort the pass). */
#define QT_SYCL_BATCH_ROWS 4096
int  qt_sycl_batch(int layer, const int *eids, const int *rows, int n, const float *x, float *y, int allow_stage);
/* before qt_init: 1 asks for one device context for the tier's two cards where the backend has the
 * choice (SYCL: COLI_SYCL_PEER_CONTEXT, when unset), so that a chain's kernels store card to card */
void qt_peer_context_want(int on);
#endif
int  qt_chain_devices(void);
/* the tier's k-th card (its device ordinal), -1 past the last */
int  qt_chain_device(int k);
int  qt_chain_history(void);
/* The chain's promotions (qwen36_tier.c's comment): after a decode-sized step, up to max of its
 * misses into the buffers of the coldest residents by this conversation's routes -- the pairs,
 * the newcomer's RAM bytes and the victim's tensors, for the chain to copy; qt_chain_promote_done
 * once a pair's copy landed (ok 1) or failed (0: nothing in flight, the slot is free again; -1: a late
 * copy may still land, the slot stays out of use); the changes of residency since the chain last asked
 * (slot indices; *overflow: read every entry again); how many promotions landed so far */
typedef struct {
    int ci, vi;                                   /* newcomer and victim: layer * ne + eid */
    const uint8_t *g, *u, *d; const float *gs, *us, *ds;   /* the newcomer's RAM copy */
    struct ColiCudaTensor *tg, *tu, *td;          /* the victim's device tensors */
    size_t mb, sb_gu, sb_d;                       /* a matrix's bytes; the gate/up and down scales' bytes */
#ifdef COLI_SYCL
    Q36UploadSlot upload;
#endif
} QtPromo;
int  qt_chain_promote(int max, QtPromo *out);
void qt_chain_promote_stage(void *dst, const QtPromo *p);
void qt_chain_promote_done(int ci, int vi, int ok);
int  qt_chain_changes(int *idx, int max, int *overflow);
uint64_t qt_chain_promoted(void);
size_t qt_chain_give_back(size_t bytes, int (*addr)(const struct ColiCudaTensor *t, uintptr_t *at));   /* device memory back for the chain's KV mirrors (residents out, by page with addr) */
/* The host pool (qwen36_tier.c): qt_note_host page-locks an expert's RAM copy (its planar
 * blocks or its int4 pairs, and scales, as the engine's slot holds them; a non-resident's, and
 * a resident's when the card holds fewer than every expert) for the device to copy a prompt
 * chunk's experts from; qt_chain_host the copy's two blocks, the three matrices and the three
 * scale arrays (1 when registered); qt_chain_host_count how many;
 * qt_chain_host_planar whether the int4 is in planar blocks; qt_chain_host_off why the pool is
 * off (NULL when on); qt_chain_host_follow makes the pool the non-residents again after
 * experts moved (1 when it changed); qt_chain_host_all, once the warm start has pooled the
 * non-residents, page-locks the residents' copies too (1 when every expert is then in the pool, and the follow
 * keeps them all; else the follow works as before). */
void qt_note_host(int layer, int eid, const uint8_t *g4, const uint8_t *u4, const uint8_t *d4,
                  const float *gs, const float *us, const float *ds);
int  qt_chain_host(int layer, int eid, const void **w, size_t *wb, const float **sc, size_t *sb);
int  qt_chain_host_count(void);
int  qt_chain_host_planar(void);
const char *qt_chain_host_off(void);
int  qt_chain_host_follow(int *joined, int *left);
int  qt_chain_host_all(void);

#else /* !COLI_CUDA: inline stubs, engine stays CPU-only */

static inline int  qt_init(int a,int b,int c,int d,int e,int f,int g,int h){(void)h;(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;return 0;}
static inline int  qt_init_fp8(int a,int b,int c,int d,int e,int f,const float*g){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;return 0;}
static inline int  qt_init_gguf(int a,int b,int c,int d,int e,int f,const int*g,const int*h,const size_t*i,const size_t*j,int k){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k;return 0;}
static inline int  qt_lmhead_init(const int8_t*a,const float*b,int c,int d){(void)a;(void)b;(void)c;(void)d;return 0;}
static inline int  qt_lmhead_matmul(float*a,const float*b,int c,int d){(void)a;(void)b;(void)c;(void)d;return 0;}
#define QT_PLACE_CPU (-1)
static inline int  qt_place_of(const char*a,int b){(void)a;(void)b;return QT_PLACE_CPU;}
static inline void qt_trunk_offer(const char*a,int b,size_t c){(void)a;(void)b;(void)c;}
static inline void qt_trunk_offer_fit(const char*a,int b,size_t c,size_t(*f)(size_t)){(void)a;(void)b;(void)c;(void)f;}
static inline void qt_trunk_offer_plan(size_t(*f)(size_t)){(void)f;}
static inline int  qt_place_is_auto(void){return 0;}
static inline void qt_trunk_withdraw(const char*a){(void)a;}
static inline void qt_experts_withdraw(const char*a){(void)a;}
static inline void qt_reserve(size_t b){(void)b;}
static inline size_t qt_headroom(size_t t){(void)t;return (size_t)1<<30;}
static inline void qt_reserve_mirror(size_t a,size_t b){(void)a;(void)b;}
static inline size_t qt_mirror_room(void){return (size_t)-1;}
static inline void qt_reserve_fn(size_t (*f)(size_t,int)){(void)f;}
static inline void qt_reserve_short(size_t b,size_t e){(void)b;(void)e;}
static inline void qt_reserve_stage(size_t a,size_t b){(void)a;(void)b;}
static inline size_t qt_stage_extra(void){return 0;}
static inline void qt_gguf_exact_slots(int on){(void)on;}
static inline int  qt_dnproj_init(int a,const int8_t*b,const float*c,int d,int e,int f){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline int  qt_dnproj_matmul(int a,float*b,const float*c,int d,int e){(void)a;(void)b;(void)c;(void)d;(void)e;return 0;}
static inline int  qt_dnproj_ready(int a){(void)a;return 0;}
static inline int  qt_dnproj_matmul_batch(int a,float*b,const float*c,int d,int e,int f){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline int  qt_dn_gpu_init(int a,int b,int c,int d,int e,int f,int g,int i,const float*j,const float*k,float l,int m){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)i;(void)j;(void)k;(void)l;(void)m;return 0;}
static inline int  qt_dn_gpu_ready(int a){(void)a;return 0;}
static inline int  qt_dn_gpu_init_dense(int a,int b,int c,int d,int e,int f,int g,int i,const float*j,const float*k,float l,int m,int n,int o,int p){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)i;(void)j;(void)k;(void)l;(void)m;(void)n;(void)o;(void)p;return 0;}
static inline int  qt_dn_gpu_set_state(int a,const float*b,const float*c){(void)a;(void)b;(void)c;return 0;}
static inline int  qt_dn_gpu_get_state(int a,float*b,float*c){(void)a;(void)b;(void)c;return 0;}
static inline int  qt_dn_gpu_step(int a,const float*b,float*c,const float*d,const float*e){(void)a;(void)b;(void)c;(void)d;(void)e;return 0;}
static inline int  qt_dense_init(const int8_t*a,const float*b,int c,int d,int e){(void)a;(void)b;(void)c;(void)d;(void)e;return -1;}
static inline int  qt_dense_init_fmt(const void*a,const QtRows*r,const float*b,int c,int d,int e,int f){(void)a;(void)r;(void)b;(void)c;(void)d;(void)e;(void)f;return -1;}
static inline int  qt_lmhead_init_fmt(const void*a,const QtRows*r,const float*b,int c,int d,int e){(void)a;(void)r;(void)b;(void)c;(void)d;(void)e;return 0;}
static inline int  qt_dnproj_init_fmt(int a,const void*b,const QtRows*r,const float*c,int d,int e,int f,int g){(void)a;(void)b;(void)r;(void)c;(void)d;(void)e;(void)f;(void)g;return 0;}
static inline int  qt_dnproj_z_init_fmt(int a,const void*b,const QtRows*r,int c,int d,int e,int f){(void)a;(void)b;(void)r;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline int  qt_dense_matmul(int a,float*b,const float*c,int d,int e){(void)a;(void)b;(void)c;(void)d;(void)e;return 0;}
static inline int  qt_dense_matmul_batch(int a,float*b,const float*c,int d,int e,int f){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline int  qt_dense_matmul_i8act(int a,float*b,const signed char*c,const float*d,int e,int f,int g){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;return 0;}
static inline int  qt_dense_count(void){return 0;}
static inline void *qt_dense_tensor(int a,int*b){(void)a;(void)b;return NULL;}
static inline void *qt_dnproj_tensor(int a,int*b){(void)a;(void)b;return NULL;}
static inline void *qt_dnproj_z_tensor(int a,int*b){(void)a;(void)b;return NULL;}
static inline void *qt_lmhead_tensor(int*b){(void)b;return NULL;}
static inline int  qt_ready(void){return 0;}
static inline int  qt_vision_matmul(float *y,const float *x,const float *w,int r,int i,int o){(void)y;(void)x;(void)w;(void)r;(void)i;(void)o;return 0;}
static inline int  qt_vision_attention(float *o,const float *q,int n,int h,int d,float s){(void)o;(void)q;(void)n;(void)h;(void)d;(void)s;return 0;}
static inline int  qt_vision_blocks(float *x,int n,int h,int d,int i,float e,const float *c,const float *s,const float *const *m,int k){(void)x;(void)n;(void)h;(void)d;(void)i;(void)e;(void)c;(void)s;(void)m;(void)k;return 0;}
static inline unsigned qt_chain_epoch(void){return 0;}
struct ColiCudaTensor;
static inline int  qt_chain_resident(int a,int b,int c,struct ColiCudaTensor**g,struct ColiCudaTensor**u,struct ColiCudaTensor**d){(void)a;(void)b;(void)c;(void)g;(void)u;(void)d;return 0;}
static inline void qt_chain_hold(int a){(void)a;}
static inline void qt_chain_count(int a,const int*b,int c){(void)a;(void)b;(void)c;}
static inline void qt_chain_count_rows(int a,const int*b,int r,int k){(void)a;(void)b;(void)r;(void)k;}
static inline int  qt_chain_format(int*a,int*b){(void)a;(void)b;return 0;}
static inline int  qt_chain_layer_format(int a,int*b,int*c){(void)a;(void)b;(void)c;return 0;}
static inline int  qt_chain_arena(void**a,size_t*b,size_t*c,size_t*d,int*e){(void)a;(void)b;(void)c;(void)d;(void)e;return 0;}
typedef struct { void *base; size_t bytes, bump; int nl, ncls; const size_t *lsl, *lou, *lod; const int *lcls;
                 const size_t *const *cfree; const int *cnfree; } QtChainArena;
static inline int  qt_chain_arena_exact(QtChainArena*a){(void)a;return 0;}
static inline int  qt_chain_slot(int a,int b){(void)a;(void)b;return -1;}
static inline void qt_chain_own(void){}
static inline void qt_heat_order(uint32_t*const*a,int b,int c){(void)a;(void)b;(void)c;}
static inline int  qt_note_wanted(int a,int b){(void)a;(void)b;return 0;}
static inline void qt_cold_refresh(void){}
static inline void qt_note_heat(int a,int b){(void)a;(void)b;}
static inline void qt_note_heat_pass(int a,int b){(void)a;(void)b;}
static inline int  qt_resident_home(int a,int b){(void)a;(void)b;return -1;}
static inline int  qt_prefill_group(int a,const int *b,const int *c,int d,const float *e,float *f){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline int  qt_peer_group(int a,const int *b,const int *c,int d,const float *e,float *f){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
static inline void qt_chain_card(int a){(void)a;}
static inline void qt_trunk_together(int a){(void)a;}
static inline int  qt_chain_devices(void){return 0;}
static inline int  qt_chain_device(int k){(void)k;return -1;}
static inline int  qt_chain_history(void){return 0;}
typedef struct { int ci, vi; const uint8_t *g, *u, *d; const float *gs, *us, *ds; struct ColiCudaTensor *tg, *tu, *td; size_t mb, sb_gu, sb_d; } QtPromo;
static inline int  qt_chain_promote(int a,QtPromo*b){(void)a;(void)b;return 0;}
static inline void qt_chain_promote_stage(void*a,const QtPromo*b){(void)a;(void)b;}
static inline void qt_chain_promote_done(int a,int b,int c){(void)a;(void)b;(void)c;}
static inline int  qt_chain_changes(int*a,int b,int*c){(void)a;(void)b;*c=0;return 0;}
static inline uint64_t qt_chain_promoted(void){return 0;}
static inline size_t qt_chain_give_back(size_t b,int (*a)(const struct ColiCudaTensor*,uintptr_t*)){(void)b;(void)a;return 0;}
static inline void qt_note_host(int l,int e,const uint8_t*g,const uint8_t*u,const uint8_t*d,const float*a,const float*b,const float*c){(void)l;(void)e;(void)g;(void)u;(void)d;(void)a;(void)b;(void)c;}
static inline int  qt_chain_host(int l,int e,const void**w,size_t*wb,const float**sc,size_t*sb){(void)l;(void)e;(void)w;(void)wb;(void)sc;(void)sb;return 0;}
static inline int  qt_chain_host_count(void){return 0;}
static inline int  qt_chain_host_planar(void){return 0;}
static inline const char *qt_chain_host_off(void){return NULL;}
static inline int  qt_chain_host_follow(int*j,int*l){*j=*l=0;return 0;}
static inline int  qt_chain_host_all(void){return 0;}
static inline int  qt_streaming(void){return 0;}
static inline int  qt_experts_on(void){return 0;}
static inline void qt_source_planar(int a){(void)a;}
static inline void qt_note_copies(int a){(void)a;}
static inline int  qt_is_resident(int a,int b){(void)a;(void)b;return 0;}
static inline void qt_shutdown(void){}
static inline void qt_note(int a,int b,const uint8_t*c,const uint8_t*d,const uint8_t*e,const float*f,const float*g,const float*h){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;}
static inline uint32_t qt_issue(int a,const int*b,int c,const float*d){(void)a;(void)b;(void)c;(void)d;return 0;}
static inline uint32_t qt_issue_mode(int a,const int*b,int c,const float*d,int e){(void)e;return qt_issue(a,b,c,d);}
static inline uint32_t qt_issue_rows(int a,const int*b,int c,const float*const*d){(void)a;(void)b;(void)c;(void)d;return 0;}
static inline int qt_take(uint32_t a,const float*b,int c,float*d){(void)b;(void)c;(void)d;return a==0;}
static inline int qt_take_scaled(uint32_t a,const float*b,int c,float*d,const float*s,float e){(void)b;(void)c;(void)d;(void)s;(void)e;return a==0;}
static inline int qt_take_rows(uint32_t a,int b,float*c,size_t d){(void)b;(void)c;(void)d;return a==0;}
static inline int  qt_plan_fill(int*a,int*b,int c){(void)a;(void)b;(void)c;return 0;}
static inline void qt_layer_off(int a){(void)a;}
static inline void qt_note_planned(int a,int b,const uint8_t*c,const uint8_t*d,const uint8_t*e,const float*f,const float*g,const float*h){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;}
static inline int  qt_fill_next(int*a,int*b){(void)a;(void)b;return 0;}
static inline void qt_note_block(int a,int b,const uint8_t*c,const uint8_t*d,const uint8_t*e,const float*f,const float*g,const float*h){(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;}
static inline void qt_fill_wait(void){}
static inline int  qt_replan(int l,const uint32_t*a,int b){(void)l;(void)a;(void)b;return 0;}
static inline int  qt_evicted_take(int*a,int*b,int c){(void)a;(void)b;(void)c;return 0;}
static inline void qt_stats_mark(void){}
static inline int  qt_counters(QtCounters *out){QtCounters z={0,0,0,0,0};*out=z;return 0;}
static inline void qt_stats(void){}

#endif /* COLI_CUDA */
#endif /* QWEN36_TIER_H */
