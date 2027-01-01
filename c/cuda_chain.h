/* cuda_chain.h -- a layer's dense chain on a CUDA device, issued on one stream.
 *
 * The CUDA twin of vk_chain.h. With the dense trunk in VRAM one coli_cuda_matmul at a
 * time, every matrix is a host round trip (the input up, the kernel, the output down,
 * a synchronization): on Qwen3.6-35B about seventy per decode token, the attention
 * core, the norms, the router and the shared expert still on the CPU between them.
 * Here an engine issues a whole layer -- norms, projections, RoPE, attention over a
 * KV cache that lives on the device, the Gated DeltaNet recurrence with its state on
 * the device, gates, the router logits, the shared expert, the residual add -- on one
 * stream, and the residual stream stays on the device from one layer to the next.
 * Only what the CPU needs crosses: the rows the CPU's routed experts read and the
 * router logits, then the routed sum coming back.
 *
 * The pieces, shaped as vk_chain.h's so an engine wires both chains the same way:
 *   - buffers (CcBuf): CC_DEV the device's own (state, scratch); CC_UP written by the
 *     host and read by the device; CC_DOWN written by the device and read by the host.
 *     UP and DOWN are page-locked host memory mapped into the device's address space:
 *     the host writes or reads them in place (cc_ptr), the device reads or writes them
 *     over the bus, as the Vulkan chain's host-visible buffers.
 *   - recording: cc_begin opens a frame; every op goes to the device's stream in order
 *     (a stream is the barrier Vulkan records by hand); cc_submit(wait) ends it with an
 *     event, waited for or not. Frames run in order on the one stream.
 *   - ops: cc_matmul over the resident tensors the engines already upload
 *     (coli_cuda_tensor_upload: the backend's GEMV / GEMM kernel on the chain's
 *     stream), and the chain's kernels, each the arithmetic of the shader of the same
 *     name in shaders/chain_*.comp: cc_norm, cc_rope, cc_attn, cc_dnconv, cc_dnrec,
 *     cc_ew. Offsets and strides are in floats; the parameter structs are field for
 *     field the Vkc ones.
 *
 * The backend exports the ops as one table (coli_cuda_chain_ops): one symbol for the
 * Windows loader, versioned by its size, so a DLL that predates the chain simply has
 * none and the engine stays on the per-matrix path. The cc_* calls below go through
 * the table.
 *
 * Threading: the engine thread only. The expert tier's groups run on the backend's own
 * stream of the device and overlap the chain's frames. A CUDA error inside a frame
 * marks the device lost (cc_lost() says so, every later call returns 0): the engine
 * then rebuilds its state on the CPU, as with the Vulkan chain.
 *
 * tests/test_cuda_chain.cu checks every op against a CPU reference on a real device;
 * tests/qwen36_fake_cuda.h carries a host-side table of the same ops for the engine
 * tests. */
#ifndef COLI_CUDA_CHAIN_H
#define COLI_CUDA_CHAIN_H
#include "backend_names.h"   /* COLI_GPU_TAG and the other words a message uses for the device */
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "backend_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CcBuf CcBuf;
/* One decode row. IDs always return for heat accounting. The backend may
 * suppress the ordered expert call on an all-device route, in which case
 * it must supply a fresh zero contribution before the sum. */
typedef struct {
    CcBuf *tab, *ids, *w, *x, *ids_host, *w_host, *x_host, *out_host, *flag;
    int layer, E, K, D;
} CcHostRoute;
#define CC_DEV  0
#define CC_UP   1
#define CC_DOWN 2

/* chain_norm.comp */
typedef struct { int nseg, D, per_row, x_off, x_row, x_seg, y_off, y_row, y_seg, w_off, w_mod, flags; float eps, post; } CcNorm;
/* addnorm: per row of D, x += (flags & 1 ? norm(t) with the weights at wp_off : t), then y = norm(x) with
 * the weights at w_off; RMSNorms with (1 + w) weights (CC_NORM_ADD1), cc_norm's arithmetic, so the same
 * bits as the norm, the add and the norm apart (cc_addnorm_ready) */
typedef struct { int rows, D, x_off, t_off, y_off, wp_off, w_off, flags; float eps; } CcAddNorm;
#define CC_NORM_ADD1 1
#define CC_NORM_NOW  2
#define CC_NORM_L2   4
#define CC_NORM_PRESCALE 8   /* scale by w, then normalise (Muse Spark; cc_muse_ready) */
#define CC_NORM_R 16         /* norm_r (cuda_chain.cu): each segment's factor at y[segment], the outputs in f16 alone */
/* chain_rope.comp */
typedef struct { int nseg, per_row, x_off, x_row, x_seg, half_, cs_off, cs_row; } CcRope;
/* chain_attn.comp (k_off/v_off: where the layer's cache starts in kc/vc; the cache
 * head-major, K[(kvh*cap + t)*hd + d]; sel_row > 0: a selection list per row) */
typedef struct { int S, H, KVH, hd, pos_base, cap, q_off, q_row, q_seg, g_off, g_row, g_seg, has_gate,
                 o_off, o_row, sel_off, sel_row; float scale; int k_off, v_off; } CcAttn;
/* kvq: a K/V cache in 4 bits, each head's row of D (256) rotated by the orthonormal Walsh-Hadamard matrix first
 * (the scores and the weighted sums are the same in the rotated basis: the query goes in rotated, the output comes
 * back through it), then q4_0 blocks of 32 (a float16 scale d, the codes q in 0..15, x = (q - 8) d), or for the keys
 * with kbits 8 q8_0 blocks (x = q d, q in -127..127). A cache of cap positions: KVH * cap rows of D * bits / 8 bytes of
 * codes (row h * cap + t; 4 bits: byte j of a block element j low, j + 16 high), then from cc_kvq_scales_at(KVH, cap,
 * D, bits) their KVH * cap * D / 32 float16 scales.
 * mode 0 (put): S rows of a (K) and b (V), head h of row s at s * q_row + h * q_seg floats, into ka and va at positions
 *   pos_base + s.
 * mode 1 (gather): S rows' selection lists in sel (sel_off, sel_row; -1: positions 0..pos_base + s) read from ka, va
 *   into kh, vh (float16, a cache of S * lmax positions, row s's entry j at s * lmax + j), the lists in sel2 pointing
 *   there; lmax at least the longest list.
 * mode 2 (range): positions pos_base .. pos_base + S - 1 of ka, va into kh, vh at the same positions, a float16 cache
 *   of lmax positions.
 * mode 3 (query): S rows' QH heads of a rotated in place, head h of row s at s * q_row + h * q_seg.
 * mode 4 (output): S rows' QH heads of a (row s * o_row, head h * D) rotated back, then times sigmoid of the gate,
 *   b's s * q_row + h * q_seg + g_off. */
typedef struct { int mode, D, KVH, cap, S, QH, pos_base, sel_off, sel_row, lmax, q_row, q_seg, g_off, o_row, kbits, vbits; } CcKvq;
/* kvqp: a 4-bit cache in pages (CcKvq's modes 0-2 and two more). The whole cache, cap positions, in host memory the device
 * reads and writes (hk, hv: CC_DOWN buffers in kvq's layout); on the device a pool of `slots` pages of `pg` positions (ka,
 * va: kvq's layout at slots * pg positions, a page's rows at slot * pg) and pt, the page table (cc_kvpg_ints ints: each
 * page's slot, -1 none; each slot's page; each slot's last use; 4 control ints; 2 * slots of a resolve's fills).
 * mode 0 (put): into the host's cache, and the pool's where the page is there;
 * modes 1, 2 (gather, range): each position from the pool where its page is there, else from the host's;
 * mode 5 (resolve): the pages S rows' lists select (sel, as mode 1's) into the pool, each in a slot no list of this call
 *   uses, the oldest first, its rows copied from the host's; pages past the free slots stay the host's;
 * mode 6 (reset): an empty pool (no page in it). */
typedef struct { int pg, slots, pages; } CcKvPg;
static inline size_t cc_kvpg_ints(const CcKvPg *g) { return (size_t)g->pages + 4 * (size_t)g->slots + 4; }
static inline size_t cc_kvq_scales_at(int KVH, int cap, int D, int bits) { return ((size_t)KVH * cap * D * bits / 8 + 255) / 256 * 256; }
static inline size_t cc_kvq_bytes(int KVH, int cap, int D, int bits) {
    return cc_kvq_scales_at(KVH, cap, D, bits) + ((size_t)KVH * cap * (D / 32) * 2 + 255) / 256 * 256;
}
/* The same with Flint's two (vk_chain.h VkcAttnW's win and sink): a sliding window of win
 * positions (row s sees max(0, pos - win + 1)..pos; 0 = all), and with sink a logit per head
 * at snk[sink_off + h] that joins the softmax's denominator only. No selection list. */
typedef struct { CcAttn a; int win, sink, sink_off; } CcAttnW;
/* chain_dnconv.comp */
/* order 0, 1: Gated DeltaNet's (the sum's two orders); 2: LFM3's gated convolution, input rows B | C | x
 * of CD channels, out = C * conv(B * x), no activation (cc_lfm3_ready) */
/* snap_n > 0 (a verify's rows in one dispatch): the ring after each row s < snap_n into the buffer at the device
 * address snap holds at float snap_off + 2 s (a table of snap_n addresses, cc_dev_addr's; snap_row -1) */
typedef struct { int S, CD, CK, in_off, in_row, out_off, out_row, snap_row, order, w_off, ring_off, snap_off; int snap_n; } CcDnConv;
/* chain_dnrec.comp (KD a template parameter: 4, 8, 16, 32, 64, 128 or 256; VD <= 128). flags: 1 the gated
 * norm's gate a sigmoid (Qwen3.8), 2 the parameter A itself (a GGUF's, -exp(A_log)), 4 the value
 * heads tiled (a GGUF's: value head h reads key head h % KH) */
/* snap_n > 0: the state after each row s < snap_n into the buffer at the device address snap holds at float
 * snap_off + 2 s (CcDnConv's table; snap_row -1): a verify's copies in one dispatch, the state read and written
 * once instead of once a row */
typedef struct { int S, VH, KH, VD, Ktot, cv_off, cv_row, b_off, b_row, a_off, a_row, z_off, z_row,
                 y_off, y_row, snap_row, flags; float eps, qscale; int st_off, snap_off, prm_off; int snap_n; } CcDnRec;
/* chain_ew.comp */
#define CC_EW_ADD      0
#define CC_EW_COMBINE  1
#define CC_EW_SWIGLU   2
#define CC_EW_HC_LOW   3
#define CC_EW_HC_MIX   4
#define CC_EW_HC_INJ   5
#define CC_EW_HC_APPLY 6
#define CC_EW_SCALE    7
#define CC_EW_GATE_ADD 8
#define CC_EW_SIGMUL   9    /* y = a * sigmoid(b) (cc_muse_ready) */
#define CC_EW_RESGATE  10   /* y = e[col] * a + c[col] * b (cc_muse_ready) */
#define CC_EW_F16      11   /* y = a clamped to +-65504, rounded to the nearest float16, as kv16.h (cc_kv16_ready) */
#define CC_EW_HEADGATE 12   /* y = a * sigmoid(b[b_off + i / D]): a gate per head of D values, LFM3's (cc_lfm3_ready) */
#define CC_EW_LOOPGATE 13   /* y = (1 - tanh(a)) * c + tanh(b) * e: Inkling-2-Mini's loop gate (cc_ink2_caps' CC_INK2_LOOPGATE) */
#define CC_EW_COMBINE_HC_APPLY 14   /* fused CC_EW_COMBINE + CC_EW_HC_APPLY: y += a[r*C+k] * (b + sig(e)*c) */
#define CC_EW_RELU2    15   /* y = relu(a)^2, Ergo's MLPs (cc_ergo_ready) */
typedef struct { int op, n, D, C, flags, e_row, y_off, a_off, b_off, c_off, e_off; float fc; } CcEw;
/* chain_qsa.comp (mode 0: nb block keys from b0; mode 1: S rows' selections) */
typedef struct { int mode, ID, R, b0, half_, S, pos_base, budget, IQ, q_off, q_row, nbmax, sel_row; float eps;
                 int src_off, w_off, pk_off, nb;
                 int sel_out; int cs_off; } CcQsa;   /* sel_out (mode 1): the first row's selection at sel[sel_out] (a chunk's rows in turns);
                                                      * cs_off (mode 0): the first block's angles at cs[cs_off] (a module with kvq) */
/* chain_ple.comp (mode 0: the gate over S*C (row, stream) pairs; mode 1: the convolution) */
typedef struct { int mode, S, C, H, CK, NG, keys_off, hyp_off, val_off, snap_row, snap_off; float eps;
                 int prm_off, conv_off, ring_off; } CcPle;
/* chain_route.comp (vk_chain.h's VkcRoute, field for field): every MoE engine's routing
 * for S rows of E logits (l_off + s*l_row): kind 0 softmax, 1 sigmoid, 2 sqrt(softplus)
 * of logit / temp; the bias (b_off) added for the pick only with has_bias 1, to the
 * logit with 2; with n_group > 1 the topk_group best groups' experts only; the K best
 * picks, the lower expert on a tie, in rank order into ids (i_off + s*i_row, -1 for a
 * slot no finite pick fills), their scores into w (w_off + s*w_row), divided by their
 * sum plus norm_eps with norm 1 (when that is above 0) or norm 2 (from K > 1 only),
 * times scale. ids holds ints. n_group -1 (CC_ROUTE_GIVEN): the picks are given, K ints a row in bias at
 * b_off + s*K (has_bias 0), only their weights computed. */
/* the bytes of a row of I inputs in the backend's quantized form (cuda_bd.cuh's bd_x_bytes(I, 1): int8 codes, a scale per
 * 32, code sums per 16), I a multiple of 128: cc_router_route's xq, a row after another */
static inline size_t cc_xq_row_bytes(int I) { return (size_t)(I / 16 + I / 128 + 1) * 16 + (size_t)(I / 32) * 4 + (size_t)(I / 16) * 4; }
#define CC_ROUTE_EMAX 1024
#define CC_ROUTE_KMAX 32
typedef struct {
    int S, E, K, kind;
    int l_off, l_row, b_off, has_bias;
    int i_off, i_row, w_off, w_row;
    int n_group, topk_group, norm;
    float temp, scale, norm_eps;
} CcRoute;
/* A routed expert as a device holds it (the CUDA tier's resident tensors: their weights
 * and scales, coli_cuda_tensor_dev); g NULL: not on the device (the host computes it).
 * planar 1: int4 per 64 as the engine keeps it in RAM (expert_ffn.h's planar blocks: in each
 * 64 weights' 32 bytes, byte k holds weight k in its low nibble and k + 32 in its high one,
 * both v + 8), as a prompt chunk stages it from the tier's RAM cache (cc_fetch; its GEMMs
 * only); 0: the backend's own layout (signed nibbles, weight 2j low and 2j + 1 high).
 * host 1: the matrices are in page-locked host memory the device reads over the bus (an
 * engine's host pool, a GGUF's experts: g, u and d in one span from g); a decode step
 * copies its such experts into the staging cc_moe_stage gave first, where there is one. */
typedef struct { const void *g, *u, *d; const float *gs, *us, *ds; int planar, host; } CcExpert;
#define CC_MOE_STAGE_MAP 256   /* the staging's map of a step's slots to its places, bytes before them */
/* A layer's routed experts on the device for S rows (cc_moe): x (x_off + s*x_row, D
 * floats) routed to ids and w as cc_route writes them (i_off + s*i_row, w_off + s*w_row,
 * K each); expert e is entry t_off + e of the table (E of them), its matrices of format fmt (1 int8
 * rows, 2 int4 rows, 4 int4 with a scale per gs inputs, 8 fp8-e4m3 with a scale per
 * 128 x 128 block: the tier's formats; 100 + t a GGUF's ggml type t, fmt_d down's, the types
 * with cuda_bd.cuh's integer step), D and I multiples of 32 up to CC_MOE_DIM_MAX. hid holds S*K rows of
 * I floats (act 0 silu(gate) * up; act 1 SiTU-GLU, act_a * tanh(g / act_a) * sigmoid(g) *
 * act_b * tanh(u / act_b), Inkling-2's, a decode step's rows only; act 2 silu(min(g, act_a)) * clamp(u, -act_a, act_a),
 * GLM-5.3's, with CC_MOE_CLAMP) and then S*K rows of D (down's
 * output). parts 1: the experts the table holds; parts 2: y (y_off + s*y_row) = the
 * host's row (hy at h_off + s*D, h_off >= 0; else 0) plus each slot the table holds,
 * w * down's output, in rank order (the CPU tier's order: its misses, then the device's
 * results); 3 both. A slot whose id is -1 or whose entry is not on the device adds
 * nothing. */
#define CC_MOE_DIM_MAX 12032   /* D and I: an input row and the fp8 table in 48 KiB of shared memory */
typedef struct {
    int S, K, D, I, fmt, gs, act, parts;
    int t_off, x_off, x_row, i_off, i_row, w_off, w_row, y_off, y_row, h_off;
    int E;   /* the layer's experts: a step of more than CC_MOE_FRAME_ROWS rows sorts its slots by expert */
    int planar;   /* the table may hold CcExpert.planar entries: refused where the GEMMs cannot read them */
    int fmt_d;    /* fmt >= 100 (a GGUF's blocks, ggml type fmt - 100 for gate and up): down's,
                     0 = fmt's; a matrix's rows as the file has them, padded to words */
    int lay_S, lay_s0;   /* parts 2 only: hid as a parts 1 of lay_S rows left it (0: S), this call's
                            S rows its rows lay_s0.. (a prompt chunk's lanes sum their own rows) */
    /* cc_ink2_caps' CC_INK2_MOE, a decode step's rows (S up to CC_MOE_FRAME_ROWS), with CC_INK2_MOE_ROWS a prompt
     * chunk's of a GGUF's experts too:
     * esc_off > 0, each expert's scales outside its matrices, float pairs (gate's and up's one
     * number, then down's) at byte esc_off of the table's buffer, entry t_off + e's pair at
     * t_off + e (Inkling-2's NVFP4 layers from a GGUF: the gate's and up's outputs times the
     * first before the activation, down's times the second in the sum); act_a, act_b act 1's
     * caps. The table's entries may then be the CUDA tier's (cu_xb.cu): CcExpert.planar 2, int4
     * rows as the tier keeps them (each nibble v + 8, weight 2j the low one). */
    int esc_off;
    float act_a, act_b;
} CcMoe;
/* the ggml types cc_moe takes for a GGUF's experts (CcMoe.fmt >= 100: cuda_bd.cuh's integer step) */
static inline int cc_moe_block_type(int t) {
    return t == 6 || t == 7 || t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 19 || t == 20 ||
           t == 21 || t == 22 || t == 23 || t == 29 || t == 39 || t == 41 || t == 42;
}
/* More rows than this (a prompt chunk): the slots sorted by expert and each expert's rows
 * through the tensor cores' GEMM where the device has it (gate and up, then down); hid
 * then also holds the sort's integers, cc_moe_hid_floats in all. */
#define CC_MOE_FRAME_ROWS 8
/* The original device layout sorts 64 routes per tile. An engine using an earlier
 * operation table can pass a buffer of this size to moe or moe_cols. */
static inline size_t cc_moe_hid_floats(int S, int K, int D, int I, int E) {
    size_t A = (size_t)S * K, n = A * (size_t)(I + D);
    if (S > CC_MOE_FRAME_ROWS) n += 3 * (size_t)E + 2 + 2 * ((A + 63) / 64 + (size_t)(E < (int)A ? E : (int)A)) + 2 * A;
    return n;
}
static inline size_t cc_moe_sort_floats(int S, int K, int E) {
    if (S <= CC_MOE_FRAME_ROWS) return 0;
    size_t A = (size_t)S * K;
    size_t n = 3 * (size_t)E + 2 + 2 * ((A + 15) / 16 + (size_t)(E < (int)A ? E : (int)A)) + 2 * A;
    return (n + 3) & ~(size_t)3;
}
static inline size_t cc_moe_tiled_hid_floats(int S, int K, int D, int I, int E) {
    size_t A = (size_t)S * K;
    return A * (size_t)(I + D) + cc_moe_sort_floats(S, K, E);
}
/* Tile selection uses the full layout even when this call only sums a slice of it. */
static inline int cc_moe_tiled_layout(int rows, const CcMoe *p, const float *x) {
    return rows > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 &&
           (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0;
}
static inline int cc_moe_tiled_hid_fits(int rows, const CcMoe *p, size_t floats) {
    /* The sort indexes route slots as ints. Bound the geometry before multiplying the full layout. */
    return rows > 0 && p->K > 0 && rows <= INT_MAX / p->K &&
           p->D >= 32 && p->D <= CC_MOE_DIM_MAX && p->I >= 32 && p->I <= CC_MOE_DIM_MAX &&
           floats >= cc_moe_tiled_hid_floats(rows, p->K, p->D, p->I, p->E);
}
/* one copy over n regions (a KV row per head, say); offsets and counts in floats */
typedef struct { size_t dst, src, n; } CcRegion;
/* a fetch's region: bytes of page-locked host memory at src into a DEV buffer at byte dst */
typedef struct { const void *src; size_t dst, bytes; } CcFetch;
/* a peer store's segment (peer_put): n words of src from soff into dst from doff (offsets and counts in
 * 4-byte words, copied as bits); src on the calling card, dst on any card that shares its context */
typedef struct { CcBuf *dst; size_t doff; CcBuf *src; size_t soff, n; } CcPeerSeg;
#define CC_PEER_SEGS 4   /* a peer_put's segments at most */
/* chain_enc.comp: the decision engines' encoders (decide_cuda.h), every row of a request at
 * once with no cache and no state. Field for field vk_chain.h's VkcEnc* (its comment has each
 * op's arithmetic): enc_norm a LayerNorm (+ b with CC_ENC_ADD, the sum written back to a with
 * CC_ENC_SUM; D <= 4096), enc_bias y = act(y + bias) in place, enc_geglu act(u + bu) * (g + bg),
 * enc_rope rotate-half RoPE on the query and key heads from a table row pos[r], enc_addrow a
 * table row per row, enc_attn each row over its range of rows with DeBERTa's two relative
 * terms (hd <= 128), enc_rel those terms' products. rng, ridx, pos and idx: int32 buffers. */
#define CC_ENC_ADD 1
#define CC_ENC_SUM 2
#define CC_ENC_ACT_NONE      0
#define CC_ENC_ACT_GELU      1   /* erf */
#define CC_ENC_ACT_GELU_TANH 2
#define CC_ENC_ACT_RELU      3
#define CC_ENC_C2P 1
#define CC_ENC_P2C 2
typedef struct { int mode, rows, D, a_off, a_row, b_off, b_row, y_off, y_row, w_off, bias_off, flags; float eps; } CcEncNorm;
typedef struct { int mode, n, O, y_off, y_row, b_off, act; } CcEncBias;
typedef struct { int mode, n, I, a_off, a_row, y_off, y_row, b_off, act; } CcEncGeglu;
typedef struct { int mode, n, H, hd, x_off, x_row, part_off, cos_off, sin_off; } CcEncRope;
typedef struct { int mode, n, D, y_off, y_row, t_off; } CcEncAddRow;
typedef struct { int mode, S, H, hd, q_off, k_off, v_off, kv_row, o_off, o_row, flags, c_off, p_off, nr, rc;
                 float scale; int r0; } CcEncAttn;
typedef struct { int mode, S, H, hd, x_off, x_row, p_off, p_row, y_off, nr, r0; } CcEncRel;
/* counters, for the engines' [chain] lines */
typedef struct {
    unsigned long long frames, waits, ops, matmuls, bytes_up, bytes_down;
    double wait_ms;      /* host time blocked in event waits */
    size_t dev_bytes;    /* live chain buffers on the device */
} CcStats;

/* The table the backend exports. `size` is the backend's sizeof: a field past it is
 * not there (an older DLL), and the engine must not call it. */
/* DeepSeek V4.1's (and V4's) layer ops (cuda_dsv4c.cuh), the Vulkan chain's vkc_mhc and
 * vkc_dsv4_* with the same fields in the same order (vk_chain.h has their contracts):
 *   mhc        CC_MHC_SPLIT (the mix's pre, post and Sinkhorn comb), CC_MHC_COLLAPSE,
 *              CC_MHC_POST (write back), CC_MHC_MEAN, CC_SWIGLU_CLAMP;
 *   ds_attn    sparse attention with a sink over a per-row list (a prompt chunk's rows from
 *              8 in three passes, COLI_CUDA_DSV4_PA=0: a block a head and row);
 *   ds_rope, ds_compress, ds_score, ds_cand, ds_topk, ds_engram. */
#define CC_MHC_SPLIT    0
#define CC_MHC_COLLAPSE 1
#define CC_MHC_POST     2
#define CC_MHC_MEAN     3
#define CC_SWIGLU_CLAMP 4
typedef struct { int S, H, D, iters, x_off, x_row, m_off, m_row, hp_off, hp_row, y_off, y_row, prm_off, n;
                 float eps, hc_eps, lim; } CcMhc;
typedef struct { int S, H, hd, cnt, l_off, l_row, nwin, w_off, c_off, q_off, q_row, o_off, o_row, sink_off, flags;
                 float scale; } CcDsAttn;
typedef struct { int nseg, per_row, rd, x_off, x_row, x_seg, cs_off, cs_row, inverse, flags; } CcDsRope;
typedef struct { int S, pos_base, ratio, P, D, overlap, kv_off, kv_row, sc_off, sc_row, ape_off, out_off, out_row,
                 ring_off; } CcDsComp;
typedef struct { int S, pos_base, ratio, IH, ID, width, q_off, q_row, w_off, w_row, k_off, k_row, mask_row, sc_row;
                 float wscale; int sc_off, mask_off; } CcDsScore;
typedef struct { int S, pos_base, ratio, width, block, topb, sc_row, mask_row, mask_off; } CcDsCand;   /* the mask a byte an entry */
typedef struct { int S, width, topk, sc_row, l_off, l_row, base, order; } CcDsTopk;
typedef struct { int S, H, D, kv_off, kv_row, x_off, x_row, qw_off, kw_off; float eps; } CcDsEngram;
/* DeepSeek V4's roundings and SwiGLU (cuda_dsv4c.cuh; vk_chain.h's vkc_dsv4_round and vkc_dsv4_swiglu, the
 * same fields in the same order) */
#define CC_DS_BF16     0
#define CC_DS_E4M3     1
#define CC_DS_E2M1     2
#define CC_DS_HADAMARD 3
typedef struct { int kind, nseg, per_row, len, block, flags, x_off, x_row, x_seg, y_off, y_row, y_seg; float hscale; } CcDsRound;
typedef struct { int n, a_off, b_off, y_off; float lim; } CcDsSwiglu;
/* GLM-5.3's (and Kimi K3's) linear attention (cuda_glm53c.cuh), the Vulkan chain's vkc_kda_conv
 * and vkc_kda_rec_flags with the same fields in the same order (vk_chain.h has their contract):
 * the short convolution's window and the recurrence's state on the device across calls; from
 * CC_KDA_ROWS rows the recurrence takes a block of rows at a time with the same bits. KD 16, 32,
 * 64 or 128, VD <= 128; flags as VKC_KDA_EXP_A (1) and VKC_KDA_K3 (2). */
#define CC_KDA_ROWS 8
typedef struct { int S, C, K, P, in_off, in_row, in_part, out_off, out_row, w_off, win_off; } CcKdaConv;
typedef struct { int S, H, VD, P, m_off, m_row, f_off, f_row, b_off, b_row, g_off, g_row, y_off, y_row, st_off, prm_off;
                 float lb, neps, eps; } CcKdaRec;
/* GLM-5.3's multi-head latent attention and k-pooled indexer (cuda_glm53c.cuh), the Vulkan chain's
 * vkc_mla_core, vkc_mla_rope, vkc_mla_lnorm, vkc_dsa_pool_keys and vkc_dsa_pool_select with the same
 * fields in the same order (vk_chain.h), and vkc_mla_hgemv on a float matrix: w's rows of I floats
 * from float w_off (a GGUF's k_b and v_b go to the chain as floats). */
typedef struct { int S, H, K, R, pos_base, kv_start, qa_off, qa_row, qa_seg, qr_off, qr_row, qr_seg,
                 lat_off, lat_row, rope_off, rope_row, sel_off, sel_row, o_off, o_row, o_seg; float scale; } CcMlaCore;
typedef struct { int nseg, per_row, rd, seg_len, style, x_off, x_row, x_seg, y_off, y_row, y_seg,
                 cs_off, cs_row, w_off, b_off, has_b; float eps; } CcMlaRow;
typedef struct { int trans, S, H, n, hstride, hoff, x_off, x_row, x_seg, y_off, y_row, y_seg, g_off, g_row, has_gate, I, w_off; } CcHgemv;
typedef struct { int np, pool, p0, ID, g_off, g_row, ape_off, pk_off, k_off, k_row; } CcDsaPool;
typedef struct { int S, pos_base, IH, ID, topk, pool, q_off, q_row, w_off, w_row, pk_off, tail, sc_row, sel_row;
                 float wdiv, scale; } CcDsaPick;
/* GLM-5.2 and GLM-5.3's indexer, not pooled (cuda_glm53c.cuh): every row's top keys over the index
 * key cache (k_off, ID floats a position) in position order, colibri.c's selection; sel's row is a
 * count then the positions, -1 for a row whose context is not past topk (force: always a list) */
typedef struct { int S, pos_base, IH, ID, topk, force, q_off, q_row, w_off, w_row, k_off, sc_row, sel_row; float rs, wsc; } CcDsaSel;
/* Kimi K3's residual mix and activation (cuda_k3c.cuh), the Vulkan chain's vkc_ares_mix and
 * vkc_situ with the same fields in the same order (vk_chain.h has their contract; the mix's dot
 * and squares in double, as kimi_k3.c's res_mix). nb <= 15, y apart from x and blk. */
typedef struct { int S, D, nb, x_off, x_row, b_off, b_row, w_off, y_off, y_row; float eps; } CcAres;
/* Inkling's and Inkling-2's ops (cuda_inkc.cuh), the Vulkan chain's vkc_sconv, vkc_relattn and
 * vkc_ink2_* with the same fields in the same order (vk_chain.h has their contracts) */
typedef struct { int mode, S, C, CK, x_off, x_row, w_off, ring_off, n; float fc; } CcSconv;
typedef struct { int S, H, KVH, hd, pos_base, cap, window, ext, d_rel;
                 int q_off, q_row, o_off, o_row, k_off, v_off, ks_off, vs_off, kv_row;
                 int r_off, r_row, relp_off, tau_off; float scale;
                 int has_sink, sink_off; } CcRelAttn;
/* ink2_attn_ep's epilogue: gate (rows as the output's) and oh (halves) for the join, kd (floats, K at kd_k, V at kd_v)
 * for the rings' writer; a NULL one is not taken */
typedef struct { CcBuf *gate, *oh, *kd; size_t kd_k, kd_v; } CcInk2Ep;
typedef struct { int S, D, nb, x_off, x_row, b_off, b_row, w_off, y_off, y_row; float eps, scale; } CcInk2Mix;
typedef struct { int nseg, n, per_row, x_off, x_row, has_w, w_off; float thr; } CcInk2Clip;
typedef struct { int S, C, K, hd, x_off, x_row, d_off, d_row, st_off, ring_off; float fc; } CcInk2Dconv;
/* ink2_post: a decode step's one row after Inkling-2's attention projections in one launch (the reference engine's
 * k_ink_post_qkv_fused): q's and r's heads scaled by their weights and L2-clipped, K and V (kvs from 0 and vs) through
 * their short convolution (local: static taps cw at c CK + k, (acc + cur) / fc; global: static taps at lag C + c plus the
 * row's dynamic taps in dyn from dk and dv, (acc + cur) / fc) and its ring (ring_k, ring_v), then K L2-clipped and V
 * RMS-normalised without weight. hd 128 */
typedef struct { int H, KV, hd, dr, vs, K, local, qw_off, rw_off, cw_k, cw_v, ring_k, ring_v, dk, dv; float qk_clip, rel_clip, fc, eps; } CcInk2Post;
/* ink2_sconv_add: one row's short convolution of x (C channels from x_off; taps at w_off, c CK + k; its ring at
 * ring_off) divided by fc, written to y at y_off plus, with add, a's row at a_off (x itself is left as it was): the
 * reference engine's sconv4_seq with add_to_out, sconv's mode 0 and mode 2 and ew's add in one launch, the same bits */
typedef struct { int C, CK, x_off, w_off, ring_off, a_off, y_off, add; float fc; } CcSconvAdd;
typedef struct { int n, g_off, u_off, y_off; float b1, b2; } CcSitu;
/* DFlash2's two-tap dynamic depthwise convolution (cuda_dflash.cuh): y[r][c] = k0 x[r][c] + k1 x[r-1][c] over
 * blocks of B rows (x[r-1] 0 at a block's first row), k_t = prm[b_off + t C + c] plus (flags 2: times 1 plus)
 * kp[kp_off + r kp_row + t kp_tap + g kp_g], g = c / gs (flags 1: c % (C / gs)); y apart from x */
typedef struct { int n, C, B, gs, x_off, x_row, kp_off, kp_row, kp_tap, kp_g, y_off, y_row, b_off, flags; } CcDfConv;
/* vae: Qwen-Image's VAE decoder's two steps of its convolutions that are not a GEMM (vk_chain.h's VkcVae, field for
 * field: chain_vae.comp's arithmetic): mode 0 a band's 3x3 taps [kx][ky][c] a pixel (up 1: x nearest-upsampled 2x),
 * mode 1 the DupUp3D shortcut added; maps channel-last, offsets in floats, tab int32 [Co][4] */
typedef struct { int mode, C, H, W, up, Ho, Wo, y0, n, x_off, o_off, Co, dupC; } CcVae;
/* attn_full: every query row of a head over every key of T, no causal limit (vk_chain.h's VkcAttnFull, field for
 * field): q[q_off + i*q_row + h*hd + d], k and v at k_off and v_off + t*kv_row + h*hd + d, the output at
 * o_off + i*o_row + h*hd + d, the softmax's scale; offsets and rows in floats, multiples of 4; hd 64 or 128 */
typedef struct { int S, T, H, hd, q_off, q_row, k_off, v_off, kv_row, o_off, o_row; float scale; } CcAttnFull;
/* hadamard: prism.hadamard's activation rotation (cuda_hadamard.cuh). n packed rows of I floats from x_off into y from
 * y_off: with rep > 1 the value heads go from tiled (k + nk r) to grouped (r + rep k) first, each I / (rep nk) wide;
 * then times the signs at sg[s_off ..], and each block of B (a power of two, at most 8192) a Sylvester Walsh-Hadamard
 * transform times k (1 / sqrt(B), the host's float). y must not be x when rep > 1. */
typedef struct { int n, I, B, rep, nk, x_off, y_off, s_off; float k; } CcHadamard;
/* Hy4-Flash's layer ops (cuda_hy4c.cuh; its comment has each one's arithmetic). The step buffer st holds ints: the
 * first row's slot, the indexer groups to pool (from P0, NP of them), and row s's three RoPE positions and Engram mask
 * at CC_HY4_ST_ROW + 4 s; the ops read them on the device, so a frame recorded once replays at any position. rb: the
 * first of the step's rows a call takes. hc: mode 0 the attention's or FFN's mix (the post weights into w at w_off +
 * s H), 1 the final head's; nw_off >= 0 normalizes the collapse with those weights (neps). kv: a latent row into slot
 * pos (pos % cap with a ring) of kv, a device address, and down's row s at d_off + s d_row when down. attn: win > 0
 * a window of win positions, < 0 every position up to the row's, 0 the row's list (list[r l_row] its count, its
 * positions after it); its scratch cc_hy4_attn_floats floats for G rows at a time. hc's part: cc_hy4_hc_floats. */
#define CC_HY4_ST_POS0 0
#define CC_HY4_ST_P0   2
#define CC_HY4_ST_NP   3
#define CC_HY4_ST_ROW  8
typedef struct { int S, H, D, mode, x_off, x_row, fn_off, sc_off, b_off, y_off, y_row, w_off, nw_off; float eps, hc_eps, mag, neps; } CcHy4Hc;
typedef struct { int S, H, D, rb, kv_off, kv_row, x_off, x_row, b_off, g_off, hs_off, pg_off; float eps; } CcHy4Engram;
typedef struct { int S, nseg, rb, x_off, x_row, x_seg, r_off, R, f_off, sec1, sec2; } CcHy4Rope;
typedef struct { int S, K, R, rb, x_off, x_row, nw_off, f_off, sec1, sec2, cap, d_off, d_row; float eps; } CcHy4Kv;
typedef struct { int S, W, rb, x_off, x_row, y_off, y_row, cap; } CcHy4Put;
typedef struct { int maxg, ID, kpool, R, vg_row, ape_off, nw_off, f_off, sec1, sec2; float eps; } CcHy4Pool;
typedef struct { int S, IH, ID, kpool, keep, tail, rb, q_off, q_row, w_off, w_row, gmax, sc_row, l_row; float wscale; } CcHy4Sel;
typedef struct { int S, G, H, Q, R, V, K, win, cap, lcap, l_row, q_off, q_row, o_off, o_row; float scale; } CcHy4Attn;
static inline size_t cc_hy4_hc_floats(int S, int H, int D) { (void)D; return (size_t)S * 32 * (size_t)(2 * H + 1); }
static inline size_t cc_hy4_attn_floats(const CcHy4Attn *p) {
    const size_t gh = (size_t)p->G * p->H, nz = (size_t)(p->lcap + 255) / 256;
    return gh * ((size_t)(p->K + p->R) + (size_t)p->lcap + (size_t)p->K + nz * (size_t)p->K);
}
/* the top K (<= 32) of R rows of V scores, best first, ties to the lower column: values at out[o_off + r o_row + j],
 * their columns as ints at out[o_off + r o_row + K + j]; splits (1 to 256) slices of a row in the first pass, its
 * candidates in sc (R splits 2K floats) (cuda_dflash.cuh) */
typedef struct { int R, V, K, x_off, x_row, o_off, o_row, splits; } CcDfTopk;
/* a target layer's rows as the drafter's context: y[y_off + r y_row + c] = sum over b < C of x[x_off + r x_row + b D + c] */
typedef struct { int n, D, C, x_off, x_row, y_off, y_row; } CcDfTap;

typedef struct ColiCudaChainOps {
    size_t size;
    /* after coli_cuda_init, for a configured device; 1 = the chain is up on it. Each
     * device has a context of its own; cc_device makes one current (returns the
     * previous), cc_device_now says which. shutdown closes every context. */
    int  (*init)(int device);
    int  (*ready)(void);
    int  (*lost)(void);
    void (*shutdown)(void);
    int  (*device)(int d);
    int  (*device_now)(void);
    CcBuf *(*buf)(size_t bytes, int kind);                 /* zero-filled; NULL when out of memory */
    void   (*free)(CcBuf *b);                              /* waits for the frames that may read it */
    int    (*reserve)(CcBuf **b, size_t bytes, int kind);  /* at least `bytes`; growing drops the contents */
    void  *(*ptr)(const CcBuf *b);                         /* host mapping (CC_UP, CC_DOWN) */
    size_t (*bytes)(const CcBuf *b);
    int  (*begin)(void);
    int  (*submit)(int wait);
    int  (*finish)(void);                                  /* wait for every submitted frame */
    int  (*copy)(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n);
    int  (*zero)(CcBuf *dst, size_t off, size_t n);
    int  (*copy_regions)(CcBuf *dst, CcBuf *src, const CcRegion *r, int n);
    int  (*write)(CcBuf *dst, size_t off, const void *src, size_t bytes);   /* into the open frame */
    int  (*read)(CcBuf *src, size_t off, void *dst, size_t bytes);          /* synchronous */
    /* y[S][O] = x[S][I] @ W^T for a resident tensor (its fmt, I, O); x and y at float offsets */
    int  (*matmul)(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S);
    int  (*norm)(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p);
    int  (*rope)(CcBuf *x, CcBuf *cs, const CcRope *p);
    int  (*attn)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p);
    int  (*dnconv)(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p);
    int  (*dnrec)(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p);
    int  (*ew)(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *p);
    void (*stats)(CcStats *st);
    /* Qwen3.8's two: the QSA indexer's block keys and selections, the PLE gate and convolution */
    int  (*qsa)(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, const CcQsa *p);
    int  (*ple)(CcBuf *keys, CcBuf *hyp, CcBuf *val, CcBuf *prm, CcBuf *gated, CcBuf *normv, CcBuf *conv, CcBuf *ring, const CcPle *p);
    /* The routed experts in the frame (optional: a table that ends before them has none).
     * tab: CcExpert entries (written with write, offsets in floats as ever: an entry is
     * sizeof(CcExpert) / 4 of them). signal: once the frame's earlier ops are done, word
     * `word` of a DOWN buffer holds v (the host polls it); wait_host: the frame's later
     * ops wait until word `word` of an UP buffer is at least v (the host writes it), for
     * COLI_CUDA_HOST_WAIT_S seconds at most on CUDA: past them word `word` + 1 holds v and
     * the frame is lost (the buffer takes two words). A hybrid step: route, signal, the
     * device's experts, wait_host, the sum with the host's rows; the host computes its
     * experts between the two. */
    int  (*route)(CcBuf *logits, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p);
    int  (*moe)(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p);
    int  (*signal)(CcBuf *flag, size_t word, unsigned v);
    int  (*wait_host)(CcBuf *flag, size_t word, unsigned v);
    /* a resident tensor's device copy, for a CcExpert: its weights, scales and the scales'
     * group size (fmt 4); 0 for none */
    int  (*tensor_dev)(const ColiCudaTensor *t, const void **w, const float **sc, int *gs);
    /* Staging (optional): a DEV buffer filled from page-locked host memory on the device's
     * copy stream, beside the frame's ops (a prompt chunk's experts from the tier's RAM
     * cache). fetch: n regions into dst, once the frame's ops recorded before the last
     * fetch_done are done (the buffer's last reader); fetch_wait: the frame's later ops wait
     * for the last fetch's copies; fetch_done: the buffer is free again once the frame's
     * earlier ops are done. dev_addr: a buffer's device address, for a CcExpert (an UP or DOWN
     * buffer's: where the device reads the host's pages over the bus; NULL from a backend
     * before the host pool). */
    int  (*fetch)(CcBuf *dst, const CcFetch *r, int n);
    int  (*fetch_wait)(void);
    int  (*fetch_done)(void);
    const void *(*dev_addr)(const CcBuf *b);
    /* moe_stage: a DEV buffer the context's cc_moe copies a decode step's host experts
     * (CcExpert.host) into before its kernels read them, slots of slot_bytes after a
     * 256-byte map; NULL: none (they read the host's memory where it is). A GGUF's experts
     * (fmt >= 100) only. */
    int  (*moe_stage)(CcBuf *b, size_t slot_bytes, int slots);
    /* host_up: bytes of page-locked host memory at src to the device address dst on the copy
     * stream, once the frame's ops recorded so far are done; *ticket marks it. host_up_done:
     * 1 once the copies up to ticket landed (an engine's experts moved into its slots) */
    int  (*host_up)(void *dst, const void *src, size_t bytes, unsigned *ticket);
    int  (*host_up_done)(unsigned ticket);
    /* attn_w: cc_attn with a sliding window and sinks (CcAttnW) */
    int  (*attn_w)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p);
    /* muse: 1 when the norm takes CC_NORM_PRESCALE and ew CC_EW_SIGMUL and CC_EW_RESGATE (an
     * older backend's kernels would skip them without a word) */
    int  (*muse)(void);
    /* attn_wr: attn_w over a cache that is a ring of `ring` rows (position t in row t % ring,
     * p->a.cap == ring): a sliding layer's (qwen36 Flint, Muse Spark), whose rows must hold
     * the step's rows and their windows (ring >= win + S - 1); 0: attn_w */
    int  (*attn_wr)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p, int ring);
    /* kv16: 1 when ew takes CC_EW_F16 (an older backend's kernel would skip it without a word) */
    int  (*kv16)(void);
    /* rope_f16: rope on x, then each of a segment's seg values of x, and of v at x's offsets,
     * rounded to float16 as ew's CC_EW_F16 rounds them: a float16 KV cache's new K and V rows
     * in one launch, the bits of rope and two ew (qwen36_cuda_chain.h); absent: those three */
    int  (*rope_f16)(CcBuf *x, CcBuf *v, CcBuf *cs, const CcRope *p, int seg);
    /* pick: the argmax (lowest index on a tie) of n logits in `logits` into word 0 of `out`
     * (an int) and its softmax probability (terms within 20 of the maximum) into word 1 (a
     * float): an MTP head's draft token and confidence without copying the vocabulary down */
    int  (*pick)(CcBuf *logits, CcBuf *out, int n);
    /* matmul_rows: y[0..n) = the rows ids[0..n) of a resident tensor (fmt 0 or 1, one input
     * row x[I]); an MTP head's adaptive draft vocabulary scored from the model's lm_head */
    int  (*matmul_rows)(ColiCudaTensor *t, CcBuf *ids, CcBuf *x, CcBuf *y, int n);
    /* A float16 KV cache (half the memory and half the reads of a float32 one): kvh 1 when
     * the next three take one (0 on HIP); attn_h and attn_wh are attn and attn_wr over caches
     * of halves (kc, vc and their offsets in halves); copy_regions_h copies float32 regions of
     * src (offsets in floats) into such a cache (offsets in halves), each value rounded to the
     * nearest float16 */
    int  (*kvh)(void);
    int  (*attn_h)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p);
    int  (*attn_wh)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p, int ring);
    int  (*copy_regions_h)(CcBuf *dst, CcBuf *src, const CcRegion *r, int n);
    /* the decision engines' encoders (CcEnc* above) */
    int  (*enc_norm)(CcBuf *a, CcBuf *b, CcBuf *prm, CcBuf *y, const CcEncNorm *p);
    int  (*enc_bias)(CcBuf *y, CcBuf *prm, const CcEncBias *p);
    int  (*enc_geglu)(CcBuf *a, CcBuf *prm, CcBuf *y, const CcEncGeglu *p);
    int  (*enc_rope)(CcBuf *x, CcBuf *tab, CcBuf *pos, const CcEncRope *p);
    int  (*enc_addrow)(CcBuf *y, CcBuf *tab, CcBuf *idx, const CcEncAddRow *p);
    int  (*enc_attn)(CcBuf *qkv, CcBuf *c2p, CcBuf *p2c, CcBuf *o, CcBuf *rng, CcBuf *ridx, CcBuf *pos, const CcEncAttn *p);
    int  (*enc_rel)(CcBuf *x, CcBuf *pt, CcBuf *y, const CcEncRel *p);
    /* lfm3: 1 when dnconv takes order 2 and ew CC_EW_HEADGATE (LFM3's convolution and head gate:
     * an older backend's kernels would skip them without a word) */
    int  (*lfm3)(void);
    /* matmul_glu: y[S, O] = silu(x Wg^T) * (x Wu^T) in one pass for two tensors of one GGUF block
     * type and shape (a prompt chunk's rows of a SwiGLU MLP); 1 done, -1 not taken (another type,
     * few rows: the caller's two matmuls and CC_EW_SWIGLU), 0 a failure */
    int  (*matmul_glu)(ColiCudaTensor *wg, ColiCudaTensor *wu, CcBuf *x, CcBuf *y, int S);
    int  (*addnorm)(CcBuf *x, CcBuf *t, CcBuf *w, CcBuf *y, const CcAddNorm *p);
    /* pick_rows: pick's argmax and probability for each of `rows` rows of n logits from float
     * off of `logits`, row r's into words 2r and 2r + 1 of `out`: a greedy decode step's or
     * verify's tokens without the vocabulary's logits down */
    int  (*pick_rows)(CcBuf *logits, size_t off, CcBuf *out, int n, int rows);
    /* host_up_n: n copies as host_up's (dst[i] <- src[i], bytes[i]), once the frame's ops recorded
     * so far are done, in one call (cudaMemcpyBatchAsync where the runtime has it) with one ticket
     * for them all: a frame's promotions, where host_up took five calls of the runtime a copy */
    int  (*host_up_n)(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket);
    /* preload: the chain's and the backend's kernels loaded on the chain's device (the runtime
     * loads a module at the first launch of one of its kernels otherwise); 1 done */
    int  (*preload)(void);
    /* moe_cols: moe's parts 3 for a prompt's rows (more than CC_MOE_FRAME_ROWS) with down and the
     * rows' sums a slice of cols outputs at a time (cols a multiple of 128), hid of
     * cc_moe_hid_floats(S, K, cols, I, E) floats: a layer's rows in one call where a chunk's hid
     * would not hold them. A GGUF's types the f16 tiles take, no host rows (h_off < 0); each row of
     * y the bits moe gives it. 1 done, -1 not taken (the caller's chunks), 0 a failure */
    int  (*moe_cols)(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p, int cols);
    /* matmul_hcmix: a hyper-connection read's up projection of n rows of x (from float x_off) and its
     * mix in one pass: y (n rows of H) = sum over the C (4) streams b of sigmoid((x t^T)[b H + d]) times
     * hn's row at b H + d, over fc; matmul then ew's CC_EW_HC_MIX with the same bits, the product never
     * written. 1 done, -1 not taken (the caller's two ops), 0 a failure */
    int  (*matmul_hcmix)(ColiCudaTensor *t, CcBuf *x, size_t x_off, CcBuf *hn, CcBuf *y, int n, int H, int C, float fc);
    /* DeepSeek V4.1's layer ops (cuda_dsv4c.cuh) */
    int  (*mhc)(int mode, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, CcBuf *y, const CcMhc *p);
    int  (*ds_attn)(CcBuf *q, CcBuf *win, CcBuf *cmp, CcBuf *list, CcBuf *prm, CcBuf *out, const CcDsAttn *p);
    int  (*ds_rope)(CcBuf *x, CcBuf *cs, const CcDsRope *p);
    int  (*ds_compress)(CcBuf *kv, CcBuf *sc, CcBuf *ring, CcBuf *prm, CcBuf *out, const CcDsComp *p);
    int  (*ds_score)(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *mask, CcBuf *sc, const CcDsScore *p);
    int  (*ds_cand)(CcBuf *sc, CcBuf *mask, const CcDsCand *p);
    int  (*ds_topk)(CcBuf *sc, CcBuf *list, const CcDsTopk *p);
    int  (*ds_engram)(CcBuf *kv, CcBuf *prm, CcBuf *x, const CcDsEngram *p);
    /* GLM-5.3's layer ops (cuda_glm53c.cuh) */
    int  (*kda_conv)(CcBuf *in, CcBuf *w, CcBuf *win, CcBuf *out, const CcKdaConv *p);
    int  (*kda_rec)(int KD, CcBuf *m, CcBuf *f, CcBuf *b, CcBuf *g, CcBuf *prm, CcBuf *st, CcBuf *y, const CcKdaRec *p, int flags);
    int  (*mla_core)(CcBuf *qabs, CcBuf *qr, CcBuf *lat, CcBuf *rope, CcBuf *sel, CcBuf *clat, const CcMlaCore *p);
    int  (*mla_rope)(CcBuf *x, CcBuf *cs, CcBuf *y, const CcMlaRow *p);
    int  (*mla_lnorm)(CcBuf *x, CcBuf *prm, CcBuf *y, const CcMlaRow *p);
    int  (*mla_hgemv)(CcBuf *w, CcBuf *x, CcBuf *y, CcBuf *gate, const CcHgemv *p);
    int  (*dsa_pool_keys)(CcBuf *keys, CcBuf *gates, CcBuf *prm, CcBuf *pk, const CcDsaPool *p);
    int  (*dsa_pool_select)(CcBuf *iq, CcBuf *hw, CcBuf *pk, CcBuf *sc, CcBuf *sel, const CcDsaPick *p);
    /* GLM-5.2 and GLM-5.3's indexer (cuda_glm53c.cuh) */
    int  (*dsa_select)(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *sc, CcBuf *sel, const CcDsaSel *p);
    /* mla_hgemv's rows on a GGUF's Q8_0 rows as the file has them, w_off in bytes */
    int  (*mla_hgemv_q8)(CcBuf *w, CcBuf *x, CcBuf *y, const CcHgemv *p);
    /* Kimi K3's (cuda_k3c.cuh) */
    int  (*ares_mix)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcAres *p);
    int  (*situ)(CcBuf *g, CcBuf *u, CcBuf *y, const CcSitu *p);
    /* DFlash2's drafter (cuda_dflash.cuh): dflash() 1 when the module has its ops */
    int  (*dflash)(void);
    int  (*dfconv)(CcBuf *x, CcBuf *kp, CcBuf *prm, CcBuf *y, const CcDfConv *p);
    int  (*dftopk)(CcBuf *x, CcBuf *sc, CcBuf *out, const CcDfTopk *p);
    int  (*dftap)(CcBuf *x, CcBuf *y, const CcDfTap *p);
    /* wait_host_if: wait_host for a hybrid step whose host may have no slots this time. The device
     * looks up the step's nk routes (ids from int i_off; an id outside 0..E-1 is the device's) in
     * the table (CcExpert entries from entry t_off): where none is the host's (g NULL), it writes
     * zeros into the first hn floats of hy (the rows the sum takes as the host's) and goes on
     * without the host's word; else it waits for the word as wait_host does */
    int  (*wait_host_if)(CcBuf *flag, size_t word, unsigned v, CcBuf *tab, size_t t_off, CcBuf *ids, size_t i_off,
                         int nk, int E, CcBuf *hy, size_t hn);
    /* Inkling's and Inkling-2's (cuda_inkc.cuh) */
    int  (*sconv)(CcBuf *x, CcBuf *w, CcBuf *ring, const CcSconv *p);
    int  (*relattn)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p);
    int  (*ink2_mix)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *p);
    int  (*ink2_clip)(CcBuf *x, CcBuf *prm, const CcInk2Clip *p);
    int  (*ink2_dconv)(CcBuf *x, CcBuf *dyn, CcBuf *prm, CcBuf *ring, const CcInk2Dconv *p);
    /* fetch_at, fetch_wait_at, fetch_done_at: fetch, fetch_wait and fetch_done for the bank
     * numbered `bank` (0 or 1), each bank with its own pair of events: a second staging bank
     * is filled while the first is read. fetch, fetch_wait and fetch_done are bank 0's. */
    int  (*fetch_at)(CcBuf *dst, const CcFetch *r, int n, int bank);
    int  (*fetch_wait_at)(int bank);
    int  (*fetch_done_at)(int bank);
    /* ink2_caps: what the backend takes of Inkling-2-Mini's chain (CC_INK2_*) */
    int  (*ink2_caps)(void);
    /* Add or combine the residual into y and normalize each row in one launch.
     * The float path writes yn in the ordinary reduction order. A packed INT8
     * result can use a different reduction and omit yn when the caller allows it. */
    int  (*ew_norm)(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *pn);
    /* matmul_swiglu: gate (tg) and up (tu) on S rows of x at xo, then silu(g) * u into y at yo
     * with the kernel selected for the weight format and activation precision. Returns 1 on
     * success, -1 when the format needs those three operations, 0 on invalid input or failure. */
    int  (*matmul_swiglu)(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S);
    /* Select the certified Qwen3.6 path if the current model and device qualify.
     * Chain initialization and shutdown clear the selection. Returns the active profile ID, or zero. */
    int  (*select_qwen36_profile)(int enable);
    void (*set_kernel_mask)(unsigned mask);
    /* As matmul_swiglu at offset zero, with packed decoding of the native INT8 weights. */
    int (*swiglu_pair_codes)(ColiCudaTensor *g, ColiCudaTensor *u, CcBuf *x, CcBuf *y, int S);
    /* Report the current device's profile without enabling it. */
    int (*probe_qwen36_profile)(void);
    /* graphs: graph_begin starts capturing the chain's stream (relaxed mode); graph_end ends and
     * instantiates; graph_launch replays on the stream; graph_free destroys; graph_scratch returns
     * the GGUF block-matmul scratch address (or NULL). NULL entries on HIP. */
    int  (*graph_begin)(void);
    void *(*graph_end)(int *broke);
    int  (*graph_launch)(void *g);
    void (*graph_free)(void *g);
    const void *(*graph_scratch)(void);
    /* graph-safe Inkling-2 dynamic attention + KV scatter reading pos_base from a device int buffer */
    int  (*relattn_pb)(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                       CcBuf *pb, CcBuf *part, int nc, const CcRelAttn *p);
    int  (*ink2_kv_put)(CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *pb, int S, int KV, int hd, int cap, int vs_off);
    /* relattn, relattn_pb and ink2_kv_put over rings (kc, vc) of float16, offsets in halves, for the calls after
     * (on 1) or of float32 (0); returns the one before, on < 0 asks */
    int  (*relattn_kv16)(int on);
    /* a decode step's rows each of its own conversation (inkling2_cuchain.h's places): their state at the device
     * addresses tab holds from entry tab_off, row s at pos[s] (cuda_inkc.cuh) */
    int  (*sconv_rows)(CcBuf *x, CcBuf *w, CcBuf *tab, int tab_off, int rows, const CcSconv *p);
    int  (*ink2_dconv_rows)(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *tab, int tab_off, int rows, const CcInk2Dconv *p);
    int  (*relattn_rows)(CcBuf *q, CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                         CcBuf *pos, CcBuf *part, int nc, int whole1, const CcRelAttn *p);
    int  (*ink2_kv_put_rows)(CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *kvs, CcBuf *pos, int rows, int KV, int hd, int cap, int vs_off);
    /* mla_lat16: the latent and rope caches mla_core reads in float16 (offsets in halves) for the calls after; returns
     * the one before (on < 0: asks) */
    int  (*mla_lat16)(int on);
    /* prism.hadamard's activation rotation (CcHadamard) */
    int  (*hadamard)(CcBuf *x, CcBuf *sg, CcBuf *y, const CcHadamard *p);
    /* full attention over every key (vk_chain.h's VkcAttnFull, Qwen-Image's diffusion transformer): f16 mma */
    int  (*attn_full)(CcBuf *qkv, CcBuf *o, const CcAttnFull *p);
    /* Qwen-Image's VAE decoder's taps and DupUp3D shortcut (CcVae) */
    int  (*vae)(CcBuf *x, CcBuf *o, CcBuf *tab, const CcVae *p);
    /* DeepSeek V4's roundings and its shared expert's SwiGLU (CcDsRound, CcDsSwiglu; cc_dsv4r_ready) */
    int  (*ds_round)(CcBuf *x, CcBuf *y, const CcDsRound *p);
    int  (*ds_swiglu)(CcBuf *a, CcBuf *b, CcBuf *y, const CcDsSwiglu *p);
    /* Hy4-Flash's layer ops (CcHy4*; cc_hy4_ready): kv, w, kvc and sinks device addresses (the engine's
     * coli_cuda_pipe_alloc buffers) */
    int  (*hy4_hc)(CcBuf *x, CcBuf *prm, CcBuf *y, CcBuf *w, CcBuf *part, const CcHy4Hc *p);
    int  (*hy4_engram)(CcBuf *kv, CcBuf *prm, CcBuf *st, CcBuf *x, const CcHy4Engram *p);
    int  (*hy4_rope)(CcBuf *x, CcBuf *prm, CcBuf *st, const CcHy4Rope *p);
    int  (*hy4_kv)(CcBuf *x, CcBuf *prm, CcBuf *st, void *kv, CcBuf *down, const CcHy4Kv *p);
    int  (*hy4_put)(CcBuf *x, CcBuf *st, CcBuf *y, const CcHy4Put *p);
    int  (*hy4_pool)(CcBuf *vg, CcBuf *prm, CcBuf *st, CcBuf *rp, CcBuf *pk, const CcHy4Pool *p);
    int  (*hy4_sel)(CcBuf *q, CcBuf *w, CcBuf *pk, CcBuf *st, CcBuf *sc, CcBuf *list, const CcHy4Sel *p);
    int  (*hy4_attn)(CcBuf *q, const void *w, const void *kvc, const void *sinks, CcBuf *st, CcBuf *list, CcBuf *scr, CcBuf *o,
                     const CcHy4Attn *p);
    /* ergo: 1 when ew takes CC_EW_RELU2 (an older backend's switch refuses it) */
    int  (*ergo)(void);
    /* mark k (0 or 1) on the frames' stream: wait 0 records it after the frames submitted so far, wait 1 waits on the
     * host until the frames before its last record ran (a frame kept in flight while the host records the next) */
    int  (*mark)(int k, int wait);
    /* matmul_multi: y[k] at yo[k] = x W[k]^T for n tensors (2 to 6) of one type and width that read the same S rows of
     * x at xo, in one launch, each output the bits of its own matmul (a decode step's or a verify's rows); 1 done, -1
     * not taken (the caller's matmuls), 0 a failure */
    int  (*matmul_multi)(ColiCudaTensor *const *t, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S,
                         const CcEw *const *ew);   /* ew[k]: an in-place HC_LOW or HC_INJ over matrix k's outputs, or NULL */
    /* buf_view: a device buffer over bytes at dev (256-aligned) the caller owns on the chain's device, zeroed; cc_free
     * leaves the memory (a carved part of the expert tier's arena: qwen38's K/V mirrors as the context grows) */
    CcBuf *(*buf_view)(void *dev, size_t bytes);
    /* side_begin .. side_end: the ops recorded in between run beside the frame's (a stream forked off it), reading
     * what came before side_begin and writing buffers nothing touches until side_join, when the frame's ops wait for
     * them (a frame's submit and finish join too). The same kernels, the same bits. side_begin 0: not taken, the ops
     * stay in line; side_end and side_join 0: a failure */
    int (*side_begin)(void);
    int (*side_end)(void);
    int (*side_join)(void);
    /* route_dup: route's picks into ids and w and, at the same offsets, into ids2 and w2 (CC_DOWN: the host's copy of a
     * decode step's routes, in the route's own kernel); with xd (S rows up to 8) the rows of nx floats of x into xd and
     * then, with flag, the word v at its word (copy and signal after the route, in the same kernel). 1 done, -1 not
     * taken (the caller's route, copies and signal), 0 a failure */
    int (*route_dup)(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *x, CcBuf *xd, int nx,
                     CcBuf *flag, size_t word, unsigned v, const CcRoute *p);
    /* moe_sum_wait: wait_host_if(flag, word, v, tab, p->t_off, ids, p->i_off, S K, E, hy, S D) then moe's parts 2 with hy (h_off
     * 0), one kernel: no zeros written to hy when the host has no slot; 1 done, -1 not taken (the caller's two calls) */
    int (*moe_sum_wait)(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, CcBuf *flag, size_t word, unsigned v,
                        const CcMoe *p);
    /* norm_half: norm, and y's f16 copy for the backend's next f16 GEMM of it (y whole from its start: nseg / per_row rows
     * of y_row floats), when the next call is a matmul of y; 1 done, -1 not taken (norm then), 0 a failure */
    int (*norm_half)(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p);
    /* norm_q: norm (a decode step's rows, up to 8) and y's quantization for the multi launch that follows it at once (y whole
     * from its start, as norm_half's); 1 done, -1 not taken (norm then), 0 a failure */
    int (*norm_q)(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p);
    /* write_rep: `rows` rows of src (src_pitch floats apart, the first `len` of each) into dst (a DEV buffer) at off, rows
     * pitch floats apart, each into its `reps` places len floats apart (the first from the host, the others copied on the
     * device): a prompt's embeddings as its rows' hyper-connection streams, a quarter of the bytes over the bus; 1 done,
     * -1 not taken (the caller writes the rows whole), 0 a failure */
    int (*write_rep)(CcBuf *dst, size_t off, size_t pitch, const float *src, size_t src_pitch, size_t len, int rows, int reps);
    /* apply_norm_q: ew(y, a, b, cb, e, pe) (CC_EW_HC_APPLY, CC_EW_COMBINE_HC_APPLY) then norm_q of y's streams (p: x is y, a
     * segment a stream) into yn, one launch, the same bits; 1 done, -1 not taken (the caller's ew then its norm), 0 a failure */
    int (*apply_norm_q)(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *p);
    /* norm_rope: norm of x into y, then rope of y (pr's segments the norm's), then with f16 each value of y's segments rounded to
     * float16 (CC_EW_F16), one launch with the same bits; 1 done, -1 not taken (the caller's calls), 0 a failure */
    int (*norm_rope)(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p, CcBuf *cs, const CcRope *pr, int f16);
    /* kv_store: an attention step's new rows where they go, one launch: k's and v's regions rg (nr each) into the caches kc and
     * vc (float16 with half, else floats), k and v whole (nkv floats) into kvd at ko and vo, ip's regions ri (ni) into kvd; with
     * r16 v's values rounded to float16 first (CC_EW_F16, v too), k's already so. The same values as cc_ew's rounding,
     * cc_copy_regions(_h) and cc_copy; 1 done, -1 not taken (the caller's calls), 0 a failure */
    int (*kv_store)(CcBuf *k, CcBuf *v, CcBuf *kc, CcBuf *vc, int half, const CcRegion *rg, int nr, CcBuf *kvd, size_t ko, size_t vo,
                    size_t nkv, CcBuf *ip, const CcRegion *ri, int ni, int r16);
    /* router_route: matmul(t, x, 0, l, 0, S) of a router t (f32, 256 rows) then route_dup(l, NULL, ids, w, ids2, w2, x, xd, nx, flag,
     * word, v, p) (ids2 and w2 or neither, xd or none, flag or none), one launch with the same bits; with xq (S rows of the
     * backend's quantized form of x's rows, cc_moe_xq's) x's rows quantized there too. 1 done, -1 not taken (the caller's
     * calls), 0 a failure */
    int (*router_route)(ColiCudaTensor *t, CcBuf *x, CcBuf *l, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *xd, int nx,
                        CcBuf *flag, size_t word, unsigned v, CcBuf *xq, const CcRoute *p);
    /* moe_xq: moe with x's rows quantized already in xq (router_route's, x's rows packed from its start), the same bits; an xq
     * it cannot read (too small, another layout) left aside. 1 done, 0 a failure */
    int (*moe_xq)(CcBuf *tab, CcBuf *x, CcBuf *xq, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p);
    /* moe_scratch_trim: the backend's scratch of the routed experts and the mixes back to the card, the streams' kernels
     * done first (it grows again as a call needs); the bytes freed */
    size_t (*moe_scratch_trim)(void);
    /* host_down_n: host_up_n from the device into page-locked host memory (dst[i] the host's, src[i] the
     * device's), host_up_done's tickets */
    int  (*host_down_n)(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket);
    /* kvq: a 4-bit K/V cache's ops (CcKvq) */
    int  (*kvq)(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *kh, CcBuf *vh, CcBuf *sel, CcBuf *sel2, const CcKvq *p);
    /* moe_scratch_lend: device memory (p, bytes) as the backend's routed experts' scratch on the chain's stream; p NULL ends it */
    int  (*moe_scratch_lend)(void *p, size_t bytes);
    /* kvqp: a 4-bit K/V cache in pages (CcKvPg) */
    int  (*kvqp)(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *hk, CcBuf *hv, CcBuf *pt, CcBuf *kh, CcBuf *vh, CcBuf *sel,
                 CcBuf *sel2, const CcKvq *p, const CcKvPg *g);
    /* attn_q: a prompt chunk's rows with selection lists (CcAttn, cap the cache's) over a kvq cache's codes ka, va of
     * kbits, vbits as they are; 1 launched, 0 failed, -1 not taken (the caller's float16 copies then) */
    int  (*attn_q)(CcBuf *q, CcBuf *ka, CcBuf *va, CcBuf *o, CcBuf *sel, const CcAttn *p, int kbits, int vbits);
    /* norm_r: norm_half without y's floats: each segment's factor r at y[segment] (its outputs x w r post) and y's f16 copy
     * published for matmul_pub; matmul_pub: a prompt chunk's rows from x's published copy alone; matmul_hcmix_r: the up
     * projection and mix from the residual R (rows R_row floats from R_off) and norm_r's factors in r, the norm's weights at
     * w[w_off] (add1: 1 + w). Each: 1 done, 0 failed, -1 not taken (nothing launched) */
    int  (*norm_r)(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p);
    int  (*matmul_pub)(ColiCudaTensor *t, CcBuf *x, CcBuf *y, size_t yo, int n);
    int  (*matmul_hcmix_r)(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                           int add1, CcBuf *y, int n, int H, int C, float fc);
    /* copy_down: a device buffer's floats into a mapped one on a stream of the readbacks' own, beside the next kernels (the
     * next submit, signal or mark joins it); for a source the frame does not write again. 1 done, 0 failed, -1 not taken */
    int  (*copy_down)(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n);
    /* apply_norm_r: a prompt chunk's hyper-connection apply (pe: CC_EW_HC_APPLY or CC_EW_COMBINE_HC_APPLY) and norm_r over the
     * rows it writes, in one pass: the factors into r from r_off, the outputs' f16 into xh (halves) from xh_off, the same
     * bits as the apply then norm_r; matmul_h: a prompt chunk's rows from such f16 rows (xh from xh_off). 1 done, 0 failed,
     * -1 not taken (nothing launched) */
    int  (*apply_norm_r)(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p,
                         CcBuf *r, size_t r_off, CcBuf *xh, size_t xh_off);
    int  (*matmul_h)(ColiCudaTensor *t, CcBuf *xh, size_t xh_off, CcBuf *y, size_t yo, int n);
    /* ink2_mix_n: nq (up to 4) of Inkling-2's residual mixes of the same states in one launch, query j's weights at
     * p->w_off + j qs into y[j] (from p->y_off), each the bits of its own ink2_mix; cat (or NULL): each output's RMS norm
     * (no weight, cat_eps) into half cat_half (0, 1) of slot cat_z0 + j of the loop gates' rows ([slot][S][2 D]).
     * ink2_ctrl: G (up to 4) loop gates of a decode step at once, t their [down, forget, gain] f32 matrices (rank 64) in
     * a row, gate c's input cat's slot z0 + c, out[c] = (1 - tanh(forget)) cur[c] + tanh(gain) msg[c] (gate: G S 64
     * floats of scratch). 1 done, 0 failed, -1 not taken */
    int  (*ink2_mix_n)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, CcBuf *cat, int cat_z0, int cat_half,
                       float cat_eps, const CcInk2Mix *p);
    int  (*ink2_ctrl)(ColiCudaTensor *const *t, int G, CcBuf *cat, int z0, CcBuf *gate, CcBuf *const *cur, CcBuf *const *msg,
                      CcBuf *const *out, int S, int D);
    /* ink2_post: CcInk2Post's ops on q, r, kvs (dyn: a global layer's dynamic taps; prm: the weights; rings: the
     * convolutions' states), one launch. 1 done, 0 failed, -1 not taken */
    int  (*ink2_post)(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *dyn, CcBuf *prm, CcBuf *rings, const CcInk2Post *p);
    /* ink2_sconv_add: CcSconvAdd's op (a may be NULL without add). 1 done, 0 failed */
    int  (*ink2_sconv_add)(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *a, CcBuf *y, const CcSconvAdd *p);
    /* matmul_multi_x: y[k] at yo[k] = x[k] W[k]^T for one row, n tensors (2 to 6) of one type and width, each its own x
     * (at xo[k]), in one launch, each output the bits of its own matmul. 1 done, 0 failed, -1 not taken */
    int  (*matmul_multi_x)(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo);
    /* ink2_mix_nw: ink2_mix_n's nq mixes (no cat), each output RMS-normalised with its weight (prm at nw_off[j], eps) in
     * place of the mix, one launch. 1 done, 0 failed, -1 not taken */
    int  (*ink2_mix_nw)(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, const int *nw_off, float eps, const CcInk2Mix *p);
    /* ink2_norm_n: nn (1 to 3) RMS norms of S rows of D, y[k] = x[k] normalised with its weight (w at w_off[k]), one
     * launch. 1 done, 0 failed, -1 not taken */
    int  (*ink2_norm_n)(CcBuf *const *x, CcBuf *const *y, CcBuf *w, const int *w_off, int nn, int S, int D, float eps);
    /* ink2_moe_join: one row's cc_moe parts 2 (p: S 1, h_off -1, hid as its parts 1 left it) and ink2_sconv_add of that sum (q, its x_off unused) in one launch, the reference engine's
     * k_ink_moe_reduce8_sconv_m1: the same bits as the two. 1 done, 0 failed, -1 not taken */
    int  (*ink2_moe_join)(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *cw, CcBuf *ring, CcBuf *a, CcBuf *y, const CcMoe *p,
                          const CcSconvAdd *q);
    /* ink2_mix_pre: ink2_mix_n of a (nqa queries qsa apart, their norms to cat's slots 0.. half 1) and of b (nqb up to nqa,
     * half 0) in one launch, a block a (row, query), the reference engine's k_ink_attn_res_3x_cat_rms: the same bits as
     * the two. 1 done, 0 failed, -1 not taken */
    int  (*ink2_mix_pre)(CcBuf *xa, CcBuf *ba, CcBuf *const *ya, int nqa, int qsa, const CcInk2Mix *pa, CcBuf *xb, CcBuf *bb,
                         CcBuf *const *yb, int nqb, int qsb, const CcInk2Mix *pb, CcBuf *prm, CcBuf *cat, float cat_eps);
    /* ink2_softcap: x's n floats from off = tanh(x / cap) * cap in place (Inkling-2's logits on the card). 1 done, 0 failed */
    int  (*ink2_softcap)(CcBuf *x, size_t off, long n, float cap);
    /* ink2_topk: the exact top 128 of x's n floats, the larger first (of two equal the lower index), into out: int n_out,
     * int over (1: more than 4096 at the threshold, nothing written), then n_out (float, int index) pairs, as the
     * reference engine's head hands its sampler candidates. scr: (8196 + 2 x 4096) ints of device memory, zero at first.
     * 1 done, 0 failed */
    int  (*ink2_topk)(CcBuf *x, long n, CcBuf *scr, CcBuf *out);
    /* ink2_f8mv: y[i] (+yo[i]) = x[i] (+xo[i]) W[i]^T for one row through n (1 to 5) fmt 8 tensors of one scale each and
     * one input width, in one launch (the reference engine's k_ink_gemv_multi_fp8_m1_l1). 1 done, 0 failed, -1 not
     * these tensors (nothing launched). xh: room for three inputs as halves (3 x I x 2 bytes, device memory) */
    int  (*ink2_f8mv)(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo, CcBuf *xh);
    /* ink2_f8mm: y[i] (+yo[i], rows of O, written to S padded to 32) = x[i] (+xo[i], S rows of I) W[i]^T through fp8
     * tensors of one scale each by cuBLASLt's FP8 GEMM, the rows to e4m3 with one scale over them, as the reference
     * engine's prefill. n 0: load cuBLASLt alone (before any frame). scr: 256 + 32-padded S x I bytes of device memory;
     * ws: the library's workspace. 1 done, 0 failed, -1 not taken (no cuBLASLt, other tensors: nothing launched) */
    int  (*ink2_f8mm)(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, int S, CcBuf *const *y, const size_t *yo,
                      CcBuf *scr, CcBuf *ws);
    /* relattn_kv8: Inkling's rings in fp8 for the calls after (relattn, relattn_pb, relattn_rows, ink2_kv_put,
     * ink2_kv_put_rows; heads of 128): a (KV head, position) row 144 bytes, its 128 e4m3 codes of val / sc and the float
     * sc = amax / 448 at byte 128, the reference engine's default K/V. Returns the setting before (on < 0: asks) */
    int  (*relattn_kv8)(int on);
    /* ink2_kv8_put: rows s0..S-1 of kvs (row s at s * KV * hd, V vs_off on) into fp8 rings at slots (pb + s) % cap */
    int  (*ink2_kv8_put)(CcBuf *kc, CcBuf *vc, CcBuf *kvs, int pb, int s0, int S, int KV, int hd, int cap, int vs_off);
    /* ink2_attn_ep: a lone decode row's attention epilogue for the next relattn_pb and ink2_kv_put, as the reference
     * engine's k_ink_flash_gqa_merge_h2: e given, the split's join multiplies its output by sigmoid(gate) (ew's
     * CC_EW_SIGMUL, the same bits) and writes it also as halves to oh (the next ink2_f8mv on that output then reads them
     * without converting), and the fp8 rings' writer copies K and V rows (row s at s * kvo) to kd at kd_k and kd_v as
     * well. e NULL: returns what the calls since took (1 the gate and the halves, 2 the K/V copy) and clears it */
    int  (*ink2_attn_ep)(const CcInk2Ep *e);
    /* attn_q_rows: 1 where attn_q takes a prompt chunk's rows over the codes, 0 where only a decode step's (HIP's, a card
     * before sm_80): the float16 room a prompt's attention needs then */
    int  (*attn_q_rows)(void);
    /* mhc_mix_split: a decode step's hyper-connection mix (fn: f32, (2 + H) H x H D, as matmul into m) and its split (as
     * mhc CC_MHC_SPLIT into hp) in one launch, the same bits; -1 where not taken (more than 8 rows, other shapes) */
    int  (*mhc_mix_split)(ColiCudaTensor *fn, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, const CcMhc *p);
    /* h16w: an int8 tensor (fmt 1, a scale a row) as O x I halves into wh from half off on (each code x its row's
     * scale), loading cuBLASLt (outside a frame). h16gemm: y (+yo, S rows of O) = alpha rows W^T by cuBLASLt's f16 GEMM
     * over the O x I halves in wh, f32 sums (the reference engine's dit_gemm): the rows x (+xo, S rows of I) rounded to halves
     * into xh first, or (x NULL) the halves xh holds; ws: the library's workspace. qi_resln: a row at a time, x += prm[g_off
     * + c] * h (h given, written back), then LayerNorm(x) * prm[s_off + c] as halves into xh (ew's GATE_ADD and enc_norm's
     * mode 0, the same floats). qi_swiglu: gu's rows [gate M | up M] to silu(gate) * up as halves into xh. All: 1 done,
     * 0 failed, -1 not taken (no cuBLASLt, HIP, another format: nothing launched) */
    int  (*h16w)(ColiCudaTensor *t, CcBuf *wh, size_t off);
    int  (*h16gemm)(CcBuf *wh, int O, int I, CcBuf *x, size_t xo, int S, CcBuf *y, size_t yo, CcBuf *xh, CcBuf *ws, float alpha);
    int  (*qi_resln)(CcBuf *x, CcBuf *h, CcBuf *prm, int g_off, int s_off, CcBuf *xh, int S, int D, float eps);
    int  (*qi_swiglu)(CcBuf *gu, CcBuf *xh, int S, int M);
    /* the image transformer's attention as the reference engine runs it (CUDA sm_80 and later, hd 128). qi_qkvpost: an image
     * token's q and k rows of qkv3 (+qo, rows of 3D) RMS-normed by prm's weights (q's at w_off, k's at w_off + 128) and turned
     * by cs's pairs, its v, and a prompt token's k and v from pk and pv (rows of D), as halves head by head in qkvh: Q
     * [H][N][128], K and V [H][L+N][128]. qi_attn: every query over every key of qkvh, the outputs as halves in xh's rows of
     * H*128. Both: 1 done, 0 failed, -1 not taken (nothing queued). */
    int  (*qi_qkvpost)(CcBuf *qkv3, size_t qo, CcBuf *pk, CcBuf *pv, CcBuf *prm, int w_off, CcBuf *cs, CcBuf *qkvh, int N, int L, int H, float eps);
    int  (*qi_attn)(CcBuf *qkvh, CcBuf *xh, int N, int L, int H);
    /* Match the current device's complete runtime name, including the edition. */
    int (*device_named)(const char *name);
    /* Append the SYCL operations here to preserve the offsets of existing backends. */
    /* dnconv_mx, dnrec_mx: the decode row of each of n conversations (2..CC_MX_N) in one launch. p is
     * conversation 0's: S 1, no snapshot; conversation j's input and output are j rows on (in_off + j
     * in_row, ..., y_off + j y_row), its ring or state its own buffer ring[j], st[j] (all different).
     * The arithmetic is dnconv's and dnrec's for one row, so n calls' bits. 1 done, -1 not taken (the
     * caller's n calls), 0 a failure */
    int  (*dnconv_mx)(CcBuf *in, CcBuf *w, CcBuf *const *ring, int n, CcBuf *out, const CcDnConv *p);
    int  (*dnrec_mx)(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *const *st, int n, CcBuf *prm, CcBuf *y, const CcDnRec *p);
    /* attn_h_mx: attn_h's decode row of each of n conversations (2..CC_MX_ATTN_N) in one call, where attn_h
     * splits a row over its positions (its default: two launches, the blocks and the join). p is
     * conversation 0's: S 1, no selection list, pos_base and cap not read; conversation j's query, gate
     * and output rows are j rows on (q_off + j q_row, g_off + j g_row, o_off + j o_row), its float16
     * caches its own kc[j] and vc[j] of cap[j] rows a KV head, its row at position pos[j] (it attends to
     * 0..pos[j], in the caches already). A row's arithmetic is attn_h's for that row alone, so n calls'
     * bits. copy_regions_h_mx: copy_regions_h's regions r[j per .. j per + per) into dst[j], for each of
     * n float16 caches (2..CC_MX_N, all different) in one launch, where a conversation's regions are one
     * grid (a decode row: a region a KV head) of the same shape for all. 1 done, -1 not taken (the
     * caller's n calls), 0 a failure */
    int  (*attn_h_mx)(CcBuf *q, CcBuf *const *kc, CcBuf *const *vc, const int *pos, const int *cap, int n, CcBuf *o, CcBuf *gate, const CcAttn *p);
    int  (*copy_regions_h_mx)(CcBuf *const *dst, int n, CcBuf *src, const CcRegion *r, int per);
    /* Two cards, a join on the devices (2026-12-19): cards that share one context (COLI_SYCL_PEER_CONTEXT) store into
     * each other's memory from a kernel. peer_ok: 1 when the current context's card and card `other` share one, so that
     * a DEV buffer of either may be the destination of peer_put and moe_put. peer_put: n segments (CC_PEER_SEGS at
     * most), then word `word` of the DEV buffer flag (on any card of the context) := v, the segments' stores visible
     * there before it (a release at system scope; the reader's acquire in peer_wait); one launch. peer_wait: the
     * frame's later ops wait until word `word` of the DEV buffer flag (on this card) is at least v (acquire); a wait
     * that runs out (about half a second of spinning) adds 1 to word 0 of err (a DOWN buffer) and lets the frame go on,
     * so the caller reads err after the frame and drops its results. moe_put: p's slots (cc_moe's layout, parts 1
     * done on this card with tab) whose expert this card's tab holds: their rows of down's output in hid into dst at
     * the same places (another card's hid of the same layout), then flag as peer_put; one launch. A prompt chunk's
     * rows (S > CC_MOE_FRAME_ROWS, which cc_moe may have sorted by expert): into dst in slot order instead, slot j's
     * at float j*D (S*K rows of D), for moe_join. 1 done, 0 a failure. Monotonic values: a flag is never reset. */
    int  (*peer_ok)(int other);
    int  (*peer_put)(const CcPeerSeg *seg, int n, CcBuf *flag, size_t word, unsigned v);
    int  (*peer_wait)(CcBuf *flag, size_t word, unsigned v, CcBuf *err);
    int  (*moe_put)(CcBuf *tab, CcBuf *ids, CcBuf *hid, CcBuf *dst, const CcMoe *p, CcBuf *flag, size_t word, unsigned v);
    /* moe_join (2026-12-19): parts 2's sum (y = each slot's w * down's output in rank order; no host rows, h_off < 0)
     * where this card's parts 1 ran with tab and the other card's rows came by moe_put in slot order into rem (a
     * prompt chunk's: rem of S*K rows of D): a slot whose expert tab holds is read from hid, one tab lacks and tabs
     * (both cards' experts) holds from rem, others add nothing. One card's sum of the same rows: its bits. 1 done, 0 a
     * failure (nothing launched). */
    int  (*moe_join)(CcBuf *tab, CcBuf *tabs, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *rem, CcBuf *y, const CcMoe *p);
    /* Optional ordered CPU work. Run after prior commands complete and before
     * later commands execute. The callback must not reenter the chain or use
     * the GPU runtime. Keep ctx and its data live until completion or until
     * cancellation has drained any running callback. 1 queued, 0 otherwise. */
    int  (*host_eval)(void (*run)(void *, int), void *ctx, int layer);
    /* Optional tail. Same lifetime and cancellation contract as host_eval. */
    int (*eval_misses)(const CcHostRoute *, void (*)(void *, int), void *, unsigned long long *skipped);
    /* Qwen3.8 and Qwen4 prompt ops for AMD gfx11 (2026-12-21/22), after every entry the released backends know */
    /* apply_norm_rq: apply_norm_r a block a row (its C segments), the outputs' f16 values not written but taken as dw's int8
     * tiles at byte xt_off of xt (matmul_q8t's input: the int8 products matmul_h makes of those f16 rows, the same bits) and,
     * iw given (a Q8_0 matrix of up to 8 outputs), its sums into iy from float iy_off (matmul_h's few-output sums, the same order); matmul_q8t:
     * dw's product of those tiles into y. 1 done, 0 failed, -1 not taken (nothing launched) */
    int  (*apply_norm_rq)(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p, CcBuf *r,
                          size_t r_off, ColiCudaTensor *dw, CcBuf *xt, size_t xt_off, ColiCudaTensor *iw, CcBuf *iy, size_t iy_off);
    int  (*matmul_q8t)(ColiCudaTensor *t, CcBuf *xt, size_t xt_off, CcBuf *y, int n);
    /* dnconv_rec: dnconv (cp) then dnrec (p) of a prompt chunk's rows, the convolved rows not written (each value convolved
     * where the recurrence's preparation and rows read it, from in, the ring after them): the same bits. 1 done, 0 failed,
     * -1 not taken (nothing launched) */
    int  (*dnconv_rec)(int KD, CcBuf *in, CcBuf *ring, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, const CcDnConv *cp,
                       const CcDnRec *p);
    /* buf_half: b's values BF16 bits (on) or floats (0): only the ops that read them as such take it (apply_norm_rq,
     * apply_norm_r, matmul_hcmix_r, copy_h16), any other stops the chain; copy_h16: n values from src at soff into dst at
     * doff, floats into BF16 (to_half: rounded to nearest even) or BF16 into floats. 1 done, 0 failed */
    int  (*buf_half)(CcBuf *b, int on);
    int  (*copy_h16)(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n, int to_half);
    /* matmul_hcmix_lo: matmul_hcmix_r with x the down projection's rows before their HC_LOW (CcEw op 3 at fc): the backend
     * applies it as it rounds x for the up projection, the same bits as the ew then matmul_hcmix_r. -1 not taken (nothing
     * launched: the ew and matmul_hcmix_r then) */
    int  (*matmul_hcmix_lo)(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                            int add1, CcBuf *y, int n, int H, int C, float fc);
    /* moe_merge (CUDA, 2026-12-29): a decode step's layout (S up to CC_MOE_FRAME_ROWS, no lay_S): each slot whose
     * expert tab holds takes its row of down's output from rem (slot j's at float j*D: another card's parts 1, copied
     * here by peer_put) into hid at the slot's place, where this card's parts 2 then reads it with a table that holds
     * both cards' experts: one card's sum of the same rows, so its bits. 1 done, 0 a failure (nothing launched). */
    int  (*moe_merge)(CcBuf *tab, CcBuf *ids, CcBuf *rem, CcBuf *hid, const CcMoe *p);
    /* A prompt chunk's (S > CC_MOE_FRAME_ROWS, the slots sorted by expert; not the tiled int4 path) on more than one card,
     * CUDA's (2026-12-29). moe_rows_out: this card's slots' rows of down's output, as parts 1 left them in hid, into out in
     * slot order (slot j's at float j*D), for peer_put to the card that sums them. moe_join_peers: that card's parts 2
     * with the other cards' rows: y[s] = the host's row (h_off >= 0, hy) or 0, then every slot in rank order, w * its row:
     * this card's from hid, else from rem[q] of the first of the np other cards whose table tabp[q] (its entries as
     * flags, on this card) holds the slot's expert; one card's sum of the same rows, so its bits. 1 done, 0 a failure. */
    int  (*moe_rows_out)(CcBuf *hid, CcBuf *out, const CcMoe *p);
    int  (*moe_join_peers)(CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *const *tabp, CcBuf *const *rem, int np, CcBuf *y, CcBuf *hy, const CcMoe *p);
    /* 2026-12-31. host_put: bytes of page-locked host memory at src into a DEV buffer at byte off, on the copy stream
     * and waiting for none of the frame's ops (the caller knows none reads or writes those bytes meanwhile: Hy4's share
     * of a decode step's missed experts, copied while the frame waits for the host's plan); host_put_wait: until the
     * copies put so far are done, *ms (when not NULL) the time they took on the device from the first. 1 done, 0 a failure. */
    int  (*host_put)(CcBuf *dst, size_t off, const void *src, size_t bytes);
    int  (*host_put_wait)(float *ms);
    /* host_put_word: word `word` of an UP buffer set to v once the copies put so far are in (on their stream: the frame,
     * waiting for it with wait_host, starts on them while the host goes on). 1 done, 0 a failure. */
    int  (*host_put_word)(CcBuf *flag, size_t word, unsigned v);
    /* Hy4-Flash's attention over a Q8_0 latent KV cache (cuda_hy4mla.cuh): hy4_kvq a latent row into its slot of kq
     * (rows of 512 int8 and 16 f16 scales, 544 bytes) and kpe (64 f16 a slot), its position into kpos (int a slot, a
     * window layer's ring; NULL else), the host's fp32 copy into down; hy4_attq cc_hy4_attn's attention with wk_b and
     * wv_b as Q8_0 in wq8 ([H][K] rows of Q, then [H][V] rows of K, each row Q8_0 blocks of 34 bytes: f16 scale, 32 int8), its scratch
     * cc_hy4_attq_floats floats. Device addresses. 1 done, 0 a failure. */
    int  (*hy4_kvq)(CcBuf *x, CcBuf *prm, CcBuf *st, void *kq, void *kpe, void *kpos, CcBuf *down, const CcHy4Kv *p);
    int  (*hy4_attq)(CcBuf *q, const void *wq8, const void *kq, const void *kpe, const void *kpos, const void *sinks, CcBuf *st,
                     CcBuf *list, CcBuf *scr, CcBuf *o, const CcHy4Attn *p);
} ColiCudaChainOps;
#define CC_INK2_MOE      1   /* cc_moe's act 1, esc_off, planar 2 entries and NVFP4 (fmt 140) in a decode step's rows */
#define CC_INK2_LOOPGATE 2   /* cc_ew's CC_EW_LOOPGATE */
#define CC_INK2_MOE_ROWS 4   /* CC_INK2_MOE's in a prompt chunk's rows too, a GGUF's experts (the f16 tiles' SiTU-GLU and scales) */
#define CC_INK2_MOE_ROWS_I4 8   /* and the tier's int4 experts (any group a multiple of 16; nibbles v + 8 read as the GEMV's) */
#define CC_MOE_CLAMP 16   /* cc_moe's act 2, the clamped SwiGLU (GLM-5.3's), in a decode step's rows and a GGUF's prompt rows */
#define CC_ROUTE_GIVEN 32   /* cc_route with n_group -1: the picks given (ints in bias at b_off + s*K), the weights computed: a hash-routed layer's */
#define CC_MX_N 16   /* conversations a dnconv_mx / dnrec_mx launch takes (KV_SLOTS' limit) */
#define CC_MX_ATTN_N 8   /* conversations an attn_h_mx call takes: a decode step's rows in the backend's attention */
/* the table's size without the optional ops: a backend at least this big has the chain */
#define CC_OPS_BASE_SIZE (offsetof(ColiCudaChainOps, route))

/* The backend's table; NULL from a backend without the chain. Optional in the DLL
 * loader, like every entry point added after the first release. */
COLI_CUDA_DLLEXPORT const ColiCudaChainOps *coli_cuda_chain_ops(void);

/* ---- the engine's calls, through the table ----------------------------------- */
#ifndef COLI_CUDA_CHAIN_NO_WRAPPERS
static inline const ColiCudaChainOps *cc_ops(void) {
    static const ColiCudaChainOps *t; static int asked;
    if (!asked) { asked = 1; t = coli_cuda_chain_ops(); if (t && t->size < CC_OPS_BASE_SIZE) t = NULL; }
    return t;
}
static inline int cc_available(void) { return cc_ops() != NULL; }
static inline int  cc_init(int device) { const ColiCudaChainOps *t = cc_ops(); return t ? t->init(device) : 0; }
static inline int  cc_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t ? t->ready() : 0; }
static inline int  cc_lost(void) { const ColiCudaChainOps *t = cc_ops(); return t ? t->lost() : 1; }
static inline void cc_shutdown(void) { const ColiCudaChainOps *t = cc_ops(); if (t) t->shutdown(); }
static inline int  cc_device(int d) { const ColiCudaChainOps *t = cc_ops(); return t ? t->device(d) : -1; }
static inline int  cc_device_now(void) { const ColiCudaChainOps *t = cc_ops(); return t ? t->device_now() : -1; }
static inline CcBuf *cc_buf(size_t bytes, int kind) { const ColiCudaChainOps *t = cc_ops(); return t ? t->buf(bytes, kind) : NULL; }
static inline void   cc_free(CcBuf *b) { const ColiCudaChainOps *t = cc_ops(); if (t && b) t->free(b); }
static inline int    cc_reserve(CcBuf **b, size_t bytes, int kind) { const ColiCudaChainOps *t = cc_ops(); return t ? t->reserve(b, bytes, kind) : 0; }
static inline void  *cc_ptr(const CcBuf *b) { const ColiCudaChainOps *t = cc_ops(); return t && b ? t->ptr(b) : NULL; }
static inline size_t cc_bytes(const CcBuf *b) { const ColiCudaChainOps *t = cc_ops(); return t && b ? t->bytes(b) : 0; }
static inline int cc_begin(void) { const ColiCudaChainOps *t = cc_ops(); return t ? t->begin() : 0; }
static inline int cc_submit(int wait) { const ColiCudaChainOps *t = cc_ops(); return t ? t->submit(wait) : 0; }
static inline int cc_finish(void) { const ColiCudaChainOps *t = cc_ops(); return t ? t->finish() : 0; }
static inline int cc_mark_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, mark) + sizeof t->mark && t->mark; }
static inline int cc_mark(int k, int wait) { const ColiCudaChainOps *t = cc_ops(); return cc_mark_ready() ? t->mark(k, wait) : 0; }
static inline int cc_copy(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n) { const ColiCudaChainOps *t = cc_ops(); return t ? t->copy(dst, doff, src, soff, n) : 0; }
static inline int cc_zero(CcBuf *dst, size_t off, size_t n) { const ColiCudaChainOps *t = cc_ops(); return t ? t->zero(dst, off, n) : 0; }
static inline int cc_copy_regions(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) { const ColiCudaChainOps *t = cc_ops(); return t ? t->copy_regions(dst, src, r, n) : 0; }
static inline int cc_write(CcBuf *dst, size_t off, const void *src, size_t bytes) { const ColiCudaChainOps *t = cc_ops(); return t ? t->write(dst, off, src, bytes) : 0; }
static inline int cc_read(CcBuf *src, size_t off, void *dst, size_t bytes) { const ColiCudaChainOps *t = cc_ops(); return t ? t->read(src, off, dst, bytes) : 0; }
static inline CcBuf *cc_buf_view(void *dev, size_t bytes) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, buf_view) + sizeof o->buf_view && o->buf_view ? o->buf_view(dev, bytes) : NULL;
}
static inline int cc_side_ready(void) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, side_join) + sizeof o->side_join && o->side_begin && o->side_end && o->side_join;
}
static inline int cc_route_dup(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *x, CcBuf *xd, int nx,
                               CcBuf *flag, size_t word, unsigned v, const CcRoute *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, route_dup) + sizeof o->route_dup && o->route_dup ?
           o->route_dup(l, bias, ids, w, ids2, w2, x, xd, nx, flag, word, v, p) : -1;
}
static inline int cc_moe_sum_wait(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, CcBuf *flag, size_t word,
                                  unsigned v, const CcMoe *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, moe_sum_wait) + sizeof o->moe_sum_wait && o->moe_sum_wait ?
           o->moe_sum_wait(tab, ids, w, hid, y, hy, flag, word, v, p) : -1;
}
static inline int cc_norm_r(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, norm_r) + sizeof o->norm_r && o->norm_r ? o->norm_r(x, w, y, p) : -1;
}
static inline int cc_buf_half(CcBuf *b, int on) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, buf_half) + sizeof o->buf_half && o->buf_half ? o->buf_half(b, on) : 0;
}
static inline int cc_copy_h16(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n, int to_half) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, copy_h16) + sizeof o->copy_h16 && o->copy_h16 ? o->copy_h16(dst, doff, src, soff, n, to_half) : 0;
}
static inline int cc_matmul_pub(ColiCudaTensor *t, CcBuf *x, CcBuf *y, size_t yo, int n) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_pub) + sizeof o->matmul_pub && o->matmul_pub ? o->matmul_pub(t, x, y, yo, n) : -1;
}
static inline int cc_matmul_hcmix_lo(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off,
                                     float post, int add1, CcBuf *y, int n, int H, int C, float fc) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_hcmix_lo) + sizeof o->matmul_hcmix_lo && o->matmul_hcmix_lo
           ? o->matmul_hcmix_lo(t, x, R, R_off, R_row, r, w, w_off, post, add1, y, n, H, C, fc) : -1;
}
static inline int cc_matmul_hcmix_r(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off,
                                    float post, int add1, CcBuf *y, int n, int H, int C, float fc) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_hcmix_r) + sizeof o->matmul_hcmix_r && o->matmul_hcmix_r
           ? o->matmul_hcmix_r(t, x, R, R_off, R_row, r, w, w_off, post, add1, y, n, H, C, fc) : -1;
}
static inline int cc_apply_norm_r(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p,
                                  CcBuf *r, size_t r_off, CcBuf *xh, size_t xh_off) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, apply_norm_r) + sizeof o->apply_norm_r && o->apply_norm_r
           ? o->apply_norm_r(y, a, b, cb, e, pe, w, p, r, r_off, xh, xh_off) : -1;
}
static inline int cc_apply_norm_rq(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p,
                                   CcBuf *r, size_t r_off, ColiCudaTensor *dw, CcBuf *xt, size_t xt_off, ColiCudaTensor *iw, CcBuf *iy,
                                   size_t iy_off) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, apply_norm_rq) + sizeof o->apply_norm_rq && o->apply_norm_rq
           ? o->apply_norm_rq(y, a, b, cb, e, pe, w, p, r, r_off, dw, xt, xt_off, iw, iy, iy_off) : -1;
}
static inline int cc_dnconv_rec(int KD, CcBuf *in, CcBuf *ring, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y,
                                const CcDnConv *cp, const CcDnRec *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, dnconv_rec) + sizeof o->dnconv_rec && o->dnconv_rec
           ? o->dnconv_rec(KD, in, ring, ab, z, st, prm, y, cp, p) : -1;
}
static inline int cc_matmul_q8t(ColiCudaTensor *t, CcBuf *xt, size_t xt_off, CcBuf *y, int n) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_q8t) + sizeof o->matmul_q8t && o->matmul_q8t ? o->matmul_q8t(t, xt, xt_off, y, n) : -1;
}
static inline int cc_matmul_h(ColiCudaTensor *t, CcBuf *xh, size_t xh_off, CcBuf *y, size_t yo, int n) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_h) + sizeof o->matmul_h && o->matmul_h ? o->matmul_h(t, xh, xh_off, y, yo, n) : -1;
}
static inline int cc_copy_down(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, copy_down) + sizeof o->copy_down && o->copy_down ? o->copy_down(dst, doff, src, soff, n) : -1;
}
static inline int cc_norm_half(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, norm_half) + sizeof o->norm_half && o->norm_half ? o->norm_half(x, w, y, p) : -1;
}
static inline int cc_norm_q(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, norm_q) + sizeof o->norm_q && o->norm_q ? o->norm_q(x, w, y, p) : -1;
}
static inline int cc_write_rep(CcBuf *dst, size_t off, size_t pitch, const float *src, size_t src_pitch, size_t len, int rows, int reps) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, write_rep) + sizeof o->write_rep && o->write_rep ?
           o->write_rep(dst, off, pitch, src, src_pitch, len, rows, reps) : -1;
}
static inline int cc_apply_norm_q(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, apply_norm_q) + sizeof o->apply_norm_q && o->apply_norm_q ?
           o->apply_norm_q(y, a, b, cb, e, pe, w, yn, p) : -1;
}
static inline int cc_norm_rope(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p, CcBuf *cs, const CcRope *pr, int f16) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, norm_rope) + sizeof o->norm_rope && o->norm_rope ? o->norm_rope(x, w, y, p, cs, pr, f16) : -1;
}
static inline int cc_kv_store(CcBuf *k, CcBuf *v, CcBuf *kc, CcBuf *vc, int half, const CcRegion *rg, int nr, CcBuf *kvd, size_t ko,
                              size_t vo, size_t nkv, CcBuf *ip, const CcRegion *ri, int ni, int r16) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, kv_store) + sizeof o->kv_store && o->kv_store ?
           o->kv_store(k, v, kc, vc, half, rg, nr, kvd, ko, vo, nkv, ip, ri, ni, r16) : -1;
}
static inline int cc_router_route(ColiCudaTensor *t, CcBuf *x, CcBuf *l, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *xd,
                                  int nx, CcBuf *flag, size_t word, unsigned v, CcBuf *xq, const CcRoute *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, router_route) + sizeof o->router_route && o->router_route ?
           o->router_route(t, x, l, ids, w, ids2, w2, xd, nx, flag, word, v, xq, p) : -1;
}
static inline int cc_side_begin(void) { return cc_side_ready() ? cc_ops()->side_begin() : 0; }
static inline int cc_side_end(void) { return cc_side_ready() ? cc_ops()->side_end() : 1; }
static inline int cc_side_join(void) { return cc_side_ready() ? cc_ops()->side_join() : 1; }
static inline int cc_matmul(ColiCudaTensor *w, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) { const ColiCudaChainOps *t = cc_ops(); return t ? t->matmul(w, x, xo, y, yo, S) : 0; }
/* n matmuls of the same x in one launch where the backend takes them (cc's matmul_multi), else one by one: the same
 * bits either way */
static inline int cc_matmul_n_ew(ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S,
                                 const CcEw *const *ew) {
    const ColiCudaChainOps *o = cc_ops();
    if (!o) return 0;
    int any = 0;
    for (int k = 0; ew && k < n; k++) any |= ew[k] != NULL;
    if ((n > 1 || any) && o->size >= offsetof(ColiCudaChainOps, matmul_multi) + sizeof o->matmul_multi && o->matmul_multi) {
        const int r = o->matmul_multi(w, n, x, xo, y, yo, S, ew);
        if (r >= 0) return r;
    }
    for (int k = 0; k < n; k++) if (!o->matmul(w[k], x, xo, y[k], yo[k], S)) return 0;
    for (int k = 0; ew && k < n; k++) if (ew[k] && !o->ew(y[k], y[k], NULL, NULL, NULL, ew[k])) return 0;
    return 1;
}
/* one row's n matmuls, each of its own x, in one launch where the backend takes them, else one by one: the same bits */
static inline int cc_matmul_nx(ColiCudaTensor *const *w, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo) {
    const ColiCudaChainOps *o = cc_ops();
    if (!o) return 0;
    if (n > 1 && o->size >= offsetof(ColiCudaChainOps, matmul_multi_x) + sizeof o->matmul_multi_x && o->matmul_multi_x) {
        const int r = o->matmul_multi_x(w, n, x, xo, y, yo);
        if (r >= 0) return r;
    }
    for (int k = 0; k < n; k++) if (!o->matmul(w[k], x[k], xo[k], y[k], yo[k], 1)) return 0;
    return 1;
}
/* n matmuls of the same x in one launch where the backend takes them, else one by one: the same bits either way */
static inline int cc_matmul_n(ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S) {
    return cc_matmul_n_ew(w, n, x, xo, y, yo, S, NULL);
}
static inline int cc_norm(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->norm(x, w, y, p) : 0; }
static inline int cc_rope(CcBuf *x, CcBuf *cs, const CcRope *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->rope(x, cs, p) : 0; }
static inline int cc_attn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->attn(q, kc, vc, o, gate, sel, p) : 0; }
static inline int cc_dnconv(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->dnconv(in, w, ring, out, snap, p) : 0; }
static inline int cc_dnrec(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->dnrec(KD, cv, ab, z, st, prm, y, snap, p) : 0; }
static inline int cc_ew(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->ew(y, a, b, c, e, p) : 0; }
static inline void cc_stats(CcStats *st) { const ColiCudaChainOps *t = cc_ops(); if (t) t->stats(st); else memset(st, 0, sizeof *st); }
static inline int cc_qsa(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, const CcQsa *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->qsa(src, w, pk, cs, sc, sel, p) : 0; }
static inline int cc_ple(CcBuf *keys, CcBuf *hyp, CcBuf *val, CcBuf *prm, CcBuf *gated, CcBuf *normv, CcBuf *conv, CcBuf *ring, const CcPle *p) { const ColiCudaChainOps *t = cc_ops(); return t ? t->ple(keys, hyp, val, prm, gated, normv, conv, ring, p) : 0; }
/* the routed experts in the frame: a backend whose table has them */
static inline int cc_moe_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, tensor_dev) + sizeof t->tensor_dev; }
static inline int cc_route(CcBuf *l, CcBuf *b, CcBuf *ids, CcBuf *w, const CcRoute *p) { return cc_moe_ready() ? cc_ops()->route(l, b, ids, w, p) : 0; }
static inline int cc_moe(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) { return cc_moe_ready() ? cc_ops()->moe(tab, x, ids, w, hid, y, hy, p) : 0; }
/* cc_moe reading x's rows quantized already (xq) where the backend has it, else cc_moe: the same bits either way */
static inline int cc_moe_xq(CcBuf *tab, CcBuf *x, CcBuf *xq, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    const ColiCudaChainOps *o = cc_ops();
    if (xq && o && o->size >= offsetof(ColiCudaChainOps, moe_xq) + sizeof o->moe_xq && o->moe_xq) return o->moe_xq(tab, x, xq, ids, w, hid, y, hy, p);
    return cc_moe(tab, x, ids, w, hid, y, hy, p);
}
static inline size_t cc_moe_scratch_trim(void) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, moe_scratch_trim) + sizeof o->moe_scratch_trim && o->moe_scratch_trim
           ? o->moe_scratch_trim() : 0;
}
static inline int cc_signal(CcBuf *flag, size_t word, unsigned v) { return cc_moe_ready() ? cc_ops()->signal(flag, word, v) : 0; }
static inline int cc_wait_host(CcBuf *flag, size_t word, unsigned v) { return cc_moe_ready() ? cc_ops()->wait_host(flag, word, v) : 0; }
static inline int cc_eval_misses_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, eval_misses) + sizeof t->eval_misses && t->eval_misses;
}
static inline int cc_eval_misses(const CcHostRoute *p, void (*run)(void *, int), void *ctx, unsigned long long *skipped) {
    return p && run && ctx && skipped && cc_eval_misses_ready() ? cc_ops()->eval_misses(p, run, ctx, skipped) : 0;
}
static inline int cc_host_eval_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, host_eval) + sizeof t->host_eval && t->host_eval;
}
static inline int cc_host_eval(void (*run)(void *, int), void *ctx, int layer) {
    return run && ctx && layer >= 0 && cc_host_eval_ready() ? cc_ops()->host_eval(run, ctx, layer) : 0;
}
/* A hybrid step's wait (cc_wait_host on word 0) has a bound: the device that stopped waiting
 * wrote the step into word 1. A frame zeroes it before it records (cc_host_wait_arm) and,
 * done, is lost when it is set (cc_host_wait_gave_up: the device went on without the host's
 * rows, #2696). COLI_CUDA_HOST_WAIT_FAULT=n (tests): the n-th hybrid step's word is not
 * written (cc_host_word_skip). */
static inline void cc_host_wait_arm(CcBuf *flag) { ((volatile unsigned *)cc_ptr(flag))[1] = 0; }
static inline int cc_host_wait_gave_up(CcBuf *flag, const char *engine) {
    const unsigned step = ((volatile unsigned *)cc_ptr(flag))[1];
    if (!step) return 0;
    const char *ws = getenv("COLI_CUDA_HOST_WAIT_S");
    fprintf(stderr, "[chain] %s: the device waited %s s for the host's share of hybrid step %u and went on without it: "
                    "the chain stops and the CPU computes from here (" COLI_GPU_SW "_HOST_WAIT_S sets the wait; "
                    COLI_GPU_SW "_CHAIN_MOE=0 runs those layers on the host's step instead)\n",
            engine, ws && *ws ? ws : "30", step);
    return 1;
}
static inline int cc_host_word_skip(unsigned long long step, const char *engine) {
    static long fault = -1;
    if (fault < 0) { const char *e = getenv("COLI_CUDA_HOST_WAIT_FAULT"); fault = e && *e ? atol(e) : 0; }
    if (fault <= 0 || step != (unsigned long long)fault) return 0;
    fprintf(stderr, "[chain] %s: " COLI_GPU_SW "_HOST_WAIT_FAULT: hybrid step %ld's word not written\n", engine, fault);
    return 1;
}
static inline int cc_tensor_dev(const ColiCudaTensor *w, const void **p, const float **sc, int *gs) { return cc_moe_ready() ? cc_ops()->tensor_dev(w, p, sc, gs) : 0; }
static inline int cc_fetch_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, dev_addr) + sizeof t->dev_addr; }
static inline int cc_fetch(CcBuf *dst, const CcFetch *r, int n) { return cc_fetch_ready() ? cc_ops()->fetch(dst, r, n) : 0; }
static inline int cc_fetch_wait(void) { return cc_fetch_ready() ? cc_ops()->fetch_wait() : 0; }
static inline int cc_fetch_done(void) { return cc_fetch_ready() ? cc_ops()->fetch_done() : 0; }
static inline const void *cc_dev_addr(const CcBuf *b) { return cc_fetch_ready() && cc_ops()->dev_addr ? cc_ops()->dev_addr(b) : NULL; }
static inline int cc_dev_addr_ready(void) { return cc_fetch_ready() && cc_ops()->dev_addr != NULL; }
static inline int cc_host_up_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, host_up_done) + sizeof t->host_up_done; }
static inline int cc_host_up(void *dst, const void *src, size_t bytes, unsigned *ticket) { return cc_host_up_ready() ? cc_ops()->host_up(dst, src, bytes, ticket) : 0; }
static inline int cc_host_up_done(unsigned ticket) { return cc_host_up_ready() ? cc_ops()->host_up_done(ticket) : 0; }
/* n host_up copies, one ticket for them all: host_up_n where the backend has it, else one host_up a
 * copy (the last one's ticket covers the others: they land in order). 0: refused, maybe after some */
static inline int cc_host_up_many(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket) {
    const ColiCudaChainOps *t = cc_ops();
    if (n < 1) return 0;
    if (t && t->size >= offsetof(ColiCudaChainOps, host_up_n) + sizeof t->host_up_n && t->host_up_n) return t->host_up_n(dst, src, bytes, n, ticket);
    for (int i = 0; i < n; i++) if (!cc_host_up(dst[i], src[i], bytes[i], ticket)) return 0;
    return 1;
}
static inline int cc_host_down_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_host_up_ready() && t->size >= offsetof(ColiCudaChainOps, host_down_n) + sizeof t->host_down_n && t->host_down_n;
}
static inline int cc_host_down_many(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket) {
    return n > 0 && cc_host_down_ready() ? cc_ops()->host_down_n(dst, src, bytes, n, ticket) : 0;
}
static inline int cc_moe_cols_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, moe_cols) + sizeof t->moe_cols && t->moe_cols;
}
static inline int cc_moe_cols(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p, int cols) {
    return cc_moe_cols_ready() ? cc_ops()->moe_cols(tab, x, ids, w, hid, y, p, cols) : -1;
}
static inline int cc_matmul_hcmix(ColiCudaTensor *t, CcBuf *x, size_t x_off, CcBuf *hn, CcBuf *y, int n, int H, int C, float fc) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, matmul_hcmix) + sizeof o->matmul_hcmix && o->matmul_hcmix
           ? o->matmul_hcmix(t, x, x_off, hn, y, n, H, C, fc) : -1;
}
/* DeepSeek V4.1's layer ops: the module has them (an older one does not) */
static inline int cc_dsv4_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ds_engram) + sizeof t->ds_engram && t->ds_engram;
}
static inline int cc_mhc(int mode, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, CcBuf *y, const CcMhc *p) {
    return cc_dsv4_ready() ? cc_ops()->mhc(mode, x, m, hp, prm, y, p) : 0;
}
static inline int cc_ds_attn(CcBuf *q, CcBuf *win, CcBuf *cmp, CcBuf *list, CcBuf *prm, CcBuf *out, const CcDsAttn *p) {
    return cc_dsv4_ready() ? cc_ops()->ds_attn(q, win, cmp, list, prm, out, p) : 0;
}
static inline int cc_ds_rope(CcBuf *x, CcBuf *cs, const CcDsRope *p) { return cc_dsv4_ready() ? cc_ops()->ds_rope(x, cs, p) : 0; }
static inline int cc_ds_compress(CcBuf *kv, CcBuf *sc, CcBuf *ring, CcBuf *prm, CcBuf *out, const CcDsComp *p) {
    return cc_dsv4_ready() ? cc_ops()->ds_compress(kv, sc, ring, prm, out, p) : 0;
}
static inline int cc_ds_score(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *mask, CcBuf *sc, const CcDsScore *p) {
    return cc_dsv4_ready() ? cc_ops()->ds_score(iq, hw, keys, mask, sc, p) : 0;
}
static inline int cc_ds_cand(CcBuf *sc, CcBuf *mask, const CcDsCand *p) { return cc_dsv4_ready() ? cc_ops()->ds_cand(sc, mask, p) : 0; }
static inline int cc_ds_topk(CcBuf *sc, CcBuf *list, const CcDsTopk *p) { return cc_dsv4_ready() ? cc_ops()->ds_topk(sc, list, p) : 0; }
static inline int cc_ds_engram(CcBuf *kv, CcBuf *prm, CcBuf *x, const CcDsEngram *p) {
    return cc_dsv4_ready() ? cc_ops()->ds_engram(kv, prm, x, p) : 0;
}
static inline int cc_dsv4r_ready(void) {   /* DeepSeek V4's roundings: a backend that has them */
    const ColiCudaChainOps *t = cc_ops();
    return cc_dsv4_ready() && t->size >= offsetof(ColiCudaChainOps, ds_swiglu) + sizeof t->ds_swiglu && t->ds_round && t->ds_swiglu;
}
static inline int cc_ds_round(CcBuf *x, CcBuf *y, const CcDsRound *p) { return cc_dsv4r_ready() ? cc_ops()->ds_round(x, y, p) : 0; }
static inline int cc_ds_swiglu(CcBuf *a, CcBuf *b, CcBuf *y, const CcDsSwiglu *p) { return cc_dsv4r_ready() ? cc_ops()->ds_swiglu(a, b, y, p) : 0; }
/* Hy4-Flash's layer ops: a backend that has them */
static inline int cc_hy4_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, hy4_attn) + sizeof t->hy4_attn && t->hy4_attn;
}
static inline int cc_hy4_hc(CcBuf *x, CcBuf *prm, CcBuf *y, CcBuf *w, CcBuf *part, const CcHy4Hc *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_hc(x, prm, y, w, part, p) : 0;
}
static inline int cc_hy4_engram(CcBuf *kv, CcBuf *prm, CcBuf *st, CcBuf *x, const CcHy4Engram *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_engram(kv, prm, st, x, p) : 0;
}
static inline int cc_hy4_rope(CcBuf *x, CcBuf *prm, CcBuf *st, const CcHy4Rope *p) { return cc_hy4_ready() ? cc_ops()->hy4_rope(x, prm, st, p) : 0; }
static inline int cc_hy4_kv(CcBuf *x, CcBuf *prm, CcBuf *st, void *kv, CcBuf *down, const CcHy4Kv *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_kv(x, prm, st, kv, down, p) : 0;
}
static inline int cc_hy4_put(CcBuf *x, CcBuf *st, CcBuf *y, const CcHy4Put *p) { return cc_hy4_ready() ? cc_ops()->hy4_put(x, st, y, p) : 0; }
static inline int cc_hy4_pool(CcBuf *vg, CcBuf *prm, CcBuf *st, CcBuf *rp, CcBuf *pk, const CcHy4Pool *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_pool(vg, prm, st, rp, pk, p) : 0;
}
static inline int cc_hy4_sel(CcBuf *q, CcBuf *w, CcBuf *pk, CcBuf *st, CcBuf *sc, CcBuf *list, const CcHy4Sel *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_sel(q, w, pk, st, sc, list, p) : 0;
}
static inline int cc_hy4_attn(CcBuf *q, const void *w, const void *kvc, const void *sinks, CcBuf *st, CcBuf *list, CcBuf *scr, CcBuf *o,
                              const CcHy4Attn *p) {
    return cc_hy4_ready() ? cc_ops()->hy4_attn(q, w, kvc, sinks, st, list, scr, o, p) : 0;
}
/* GLM-5.3's layer ops: the module has them */
static inline int cc_glm53_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, dsa_pool_select) + sizeof t->dsa_pool_select && t->dsa_pool_select;
}
static inline int cc_kda_conv(CcBuf *in, CcBuf *w, CcBuf *win, CcBuf *out, const CcKdaConv *p) {
    return cc_glm53_ready() ? cc_ops()->kda_conv(in, w, win, out, p) : 0;
}
static inline int cc_kda_rec(int KD, CcBuf *m, CcBuf *f, CcBuf *b, CcBuf *g, CcBuf *prm, CcBuf *st, CcBuf *y, const CcKdaRec *p, int flags) {
    return cc_glm53_ready() ? cc_ops()->kda_rec(KD, m, f, b, g, prm, st, y, p, flags) : 0;
}
static inline int cc_mla_core(CcBuf *qabs, CcBuf *qr, CcBuf *lat, CcBuf *rope, CcBuf *sel, CcBuf *clat, const CcMlaCore *p) {
    return cc_glm53_ready() ? cc_ops()->mla_core(qabs, qr, lat, rope, sel, clat, p) : 0;
}
static inline int cc_mla_rope(CcBuf *x, CcBuf *cs, CcBuf *y, const CcMlaRow *p) { return cc_glm53_ready() ? cc_ops()->mla_rope(x, cs, y, p) : 0; }
static inline int cc_mla_lnorm(CcBuf *x, CcBuf *prm, CcBuf *y, const CcMlaRow *p) { return cc_glm53_ready() ? cc_ops()->mla_lnorm(x, prm, y, p) : 0; }
static inline int cc_mla_hgemv(CcBuf *w, CcBuf *x, CcBuf *y, CcBuf *gate, const CcHgemv *p) {
    return cc_glm53_ready() ? cc_ops()->mla_hgemv(w, x, y, gate, p) : 0;
}
static inline int cc_dsa_pool_keys(CcBuf *keys, CcBuf *gates, CcBuf *prm, CcBuf *pk, const CcDsaPool *p) {
    return cc_glm53_ready() ? cc_ops()->dsa_pool_keys(keys, gates, prm, pk, p) : 0;
}
static inline int cc_dsa_pool_select(CcBuf *iq, CcBuf *hw, CcBuf *pk, CcBuf *sc, CcBuf *sel, const CcDsaPick *p) {
    return cc_glm53_ready() ? cc_ops()->dsa_pool_select(iq, hw, pk, sc, sel, p) : 0;
}
/* GLM-5.2 and GLM-5.3's ops: the module has them (and GLM-5.3 Flash's MLA ops, which they run with) */
static inline int cc_glmdsa_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_glm53_ready() && t->size >= offsetof(ColiCudaChainOps, mla_hgemv_q8) + sizeof t->mla_hgemv_q8 && t->dsa_select &&
           t->mla_hgemv_q8;
}
static inline int cc_dsa_select(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *sc, CcBuf *sel, const CcDsaSel *p) {
    return cc_glmdsa_ready() ? cc_ops()->dsa_select(iq, hw, keys, sc, sel, p) : 0;
}
static inline int cc_mla_hgemv_q8(CcBuf *w, CcBuf *x, CcBuf *y, const CcHgemv *p) {
    return cc_glmdsa_ready() ? cc_ops()->mla_hgemv_q8(w, x, y, p) : 0;
}
/* Kimi K3's ops: the module has them (and GLM-5.2's and GLM-5.3's, which its chain runs with) */
static inline int cc_k3_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_glmdsa_ready() && t->size >= offsetof(ColiCudaChainOps, situ) + sizeof t->situ && t->ares_mix && t->situ;
}
static inline int cc_ares_mix(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcAres *p) {
    return cc_k3_ready() ? cc_ops()->ares_mix(x, blk, prm, y, p) : 0;
}
static inline int cc_situ(CcBuf *g, CcBuf *u, CcBuf *y, const CcSitu *p) { return cc_k3_ready() ? cc_ops()->situ(g, u, y, p) : 0; }
/* Inkling's and Inkling-2's ops: 0 from a backend that predates them */
static inline int cc_ink_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ink2_dconv) + sizeof t->ink2_dconv && t->sconv && t->relattn &&
           t->ink2_mix && t->ink2_clip && t->ink2_dconv;
}
static inline int cc_sconv(CcBuf *x, CcBuf *w, CcBuf *ring, const CcSconv *p) { return cc_ink_ready() ? cc_ops()->sconv(x, w, ring, p) : 0; }
static inline int cc_relattn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
    return cc_ink_ready() ? cc_ops()->relattn(q, kc, vc, o, kvs, r, relp, tau, p) : 0;
}
static inline int cc_ink2_mix(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *p) {
    return cc_ink_ready() ? cc_ops()->ink2_mix(x, blk, prm, y, p) : 0;
}
static inline int cc_ink2_mix_n(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, CcBuf *cat, int cat_z0,
                                int cat_half, float cat_eps, const CcInk2Mix *p) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_mix_n) + sizeof o->ink2_mix_n && o->ink2_mix_n
           ? o->ink2_mix_n(x, blk, prm, y, nq, qs, cat, cat_z0, cat_half, cat_eps, p) : -1;
}
static inline int cc_ink2_sconv_add(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *a, CcBuf *y, const CcSconvAdd *p) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_sconv_add) + sizeof o->ink2_sconv_add && o->ink2_sconv_add
           ? o->ink2_sconv_add(x, w, ring, a, y, p) : -1;
}
static inline int cc_ink2_mix_nw(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, const int *nw_off, float eps,
                                 const CcInk2Mix *p) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_mix_nw) + sizeof o->ink2_mix_nw && o->ink2_mix_nw
           ? o->ink2_mix_nw(x, blk, prm, y, nq, qs, nw_off, eps, p) : -1;
}
static inline int cc_ink2_mix_pre(CcBuf *xa, CcBuf *ba, CcBuf *const *ya, int nqa, int qsa, const CcInk2Mix *pa, CcBuf *xb,
                                  CcBuf *bb, CcBuf *const *yb, int nqb, int qsb, const CcInk2Mix *pb, CcBuf *prm, CcBuf *cat,
                                  float cat_eps) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_mix_pre) + sizeof o->ink2_mix_pre && o->ink2_mix_pre
           ? o->ink2_mix_pre(xa, ba, ya, nqa, qsa, pa, xb, bb, yb, nqb, qsb, pb, prm, cat, cat_eps) : -1;
}
static inline int cc_ink2_softcap_ok(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_softcap) + sizeof o->ink2_softcap && o->ink2_softcap;
}
static inline int cc_ink2_softcap(CcBuf *x, size_t off, long n, float cap) {
    return cc_ink2_softcap_ok() ? cc_ops()->ink2_softcap(x, off, n, cap) : 0;
}
static inline int cc_ink2_f8mm(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, int S, CcBuf *const *y,
                               const size_t *yo, CcBuf *scr, CcBuf *ws) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_f8mm) + sizeof o->ink2_f8mm && o->ink2_f8mm
               ? o->ink2_f8mm(t, n, x, xo, S, y, yo, scr, ws) : -1;
}
static inline int cc_relattn_kv8_ready(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_kv8_put) + sizeof o->ink2_kv8_put && o->relattn_kv8 && o->ink2_kv8_put;
}
static inline int cc_relattn_kv8(int on) { return cc_relattn_kv8_ready() ? cc_ops()->relattn_kv8(on) : 0; }
static inline int cc_ink2_kv8_put(CcBuf *kc, CcBuf *vc, CcBuf *kvs, int pb, int s0, int S, int KV, int hd, int cap, int vs_off) {
    return cc_relattn_kv8_ready() ? cc_ops()->ink2_kv8_put(kc, vc, kvs, pb, s0, S, KV, hd, cap, vs_off) : 0;
}
static inline int cc_ink2_attn_ep_ready(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_attn_ep) + sizeof o->ink2_attn_ep && o->ink2_attn_ep;
}
static inline int cc_ink2_attn_ep(const CcInk2Ep *e) { return cc_ink2_attn_ep_ready() ? cc_ops()->ink2_attn_ep(e) : 0; }
static inline int cc_ink2_f8mv_ok(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_f8mv) + sizeof o->ink2_f8mv && o->ink2_f8mv;
}
static inline int cc_ink2_f8mv(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo,
                               CcBuf *xh) {
    return cc_ink2_f8mv_ok() ? cc_ops()->ink2_f8mv(t, n, x, xo, y, yo, xh) : -1;
}
static inline int cc_ink2_topk_ok(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_topk) + sizeof o->ink2_topk && o->ink2_topk;
}
static inline int cc_ink2_topk(CcBuf *x, long n, CcBuf *scr, CcBuf *out) {
    return cc_ink2_topk_ok() ? cc_ops()->ink2_topk(x, n, scr, out) : 0;
}
static inline int cc_ink2_moe_join_ok(void) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_moe_join) + sizeof o->ink2_moe_join && o->ink2_moe_join;
}
static inline int cc_ink2_moe_join(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *cw, CcBuf *ring, CcBuf *a, CcBuf *y,
                                   const CcMoe *p, const CcSconvAdd *q) {
    return cc_ink2_moe_join_ok() ? cc_ops()->ink2_moe_join(tab, ids, w, hid, cw, ring, a, y, p, q) : -1;
}
static inline int cc_ink2_norm_n(CcBuf *const *x, CcBuf *const *y, CcBuf *w, const int *w_off, int nn, int S, int D, float eps) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_norm_n) + sizeof o->ink2_norm_n && o->ink2_norm_n
           ? o->ink2_norm_n(x, y, w, w_off, nn, S, D, eps) : -1;
}
static inline int cc_ink2_post(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *dyn, CcBuf *prm, CcBuf *rings, const CcInk2Post *p) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_post) + sizeof o->ink2_post && o->ink2_post
           ? o->ink2_post(q, r, kvs, dyn, prm, rings, p) : -1;
}
static inline int cc_ink2_ctrl(ColiCudaTensor *const *t, int G, CcBuf *cat, int z0, CcBuf *gate, CcBuf *const *cur, CcBuf *const *msg,
                               CcBuf *const *out, int S, int D) {
    const ColiCudaChainOps *o = cc_ops();
    return cc_ink_ready() && o->size >= offsetof(ColiCudaChainOps, ink2_ctrl) + sizeof o->ink2_ctrl && o->ink2_ctrl
           ? o->ink2_ctrl(t, G, cat, z0, gate, cur, msg, out, S, D) : -1;
}
static inline int cc_ink2_clip(CcBuf *x, CcBuf *prm, const CcInk2Clip *p) { return cc_ink_ready() ? cc_ops()->ink2_clip(x, prm, p) : 0; }
static inline int cc_ink2_dconv(CcBuf *x, CcBuf *dyn, CcBuf *prm, CcBuf *ring, const CcInk2Dconv *p) {
    return cc_ink_ready() ? cc_ops()->ink2_dconv(x, dyn, prm, ring, p) : 0;
}
/* DFlash2's drafter's op: the module has it */
static inline int cc_dflash_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, dftap) + sizeof t->dftap && t->dflash && t->dfconv && t->dftopk && t->dftap && t->dflash();
}
static inline int cc_dftap(CcBuf *x, CcBuf *y, const CcDfTap *p) { return cc_dflash_ready() ? cc_ops()->dftap(x, y, p) : 0; }
static inline int cc_dftopk(CcBuf *x, CcBuf *sc, CcBuf *out, const CcDfTopk *p) { return cc_dflash_ready() ? cc_ops()->dftopk(x, sc, out, p) : 0; }
static inline int cc_dfconv(CcBuf *x, CcBuf *kp, CcBuf *prm, CcBuf *y, const CcDfConv *p) {
    return cc_dflash_ready() ? cc_ops()->dfconv(x, kp, prm, y, p) : 0;
}
static inline int cc_dnconv_mx(CcBuf *in, CcBuf *w, CcBuf *const *ring, int n, CcBuf *out, const CcDnConv *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, dnconv_mx) + sizeof o->dnconv_mx && o->dnconv_mx
           ? o->dnconv_mx(in, w, ring, n, out, p) : -1;
}
static inline int cc_dnrec_mx(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *const *st, int n, CcBuf *prm, CcBuf *y, const CcDnRec *p) {
    const ColiCudaChainOps *o = cc_ops();
    return o && o->size >= offsetof(ColiCudaChainOps, dnrec_mx) + sizeof o->dnrec_mx && o->dnrec_mx
           ? o->dnrec_mx(KD, cv, ab, z, st, n, prm, y, p) : -1;
}
static inline int cc_attn_h_mx(CcBuf *q, CcBuf *const *kc, CcBuf *const *vc, const int *pos, const int *cap, int n, CcBuf *o, CcBuf *gate, const CcAttn *p) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, attn_h_mx) + sizeof t->attn_h_mx && t->attn_h_mx
           ? t->attn_h_mx(q, kc, vc, pos, cap, n, o, gate, p) : -1;
}
static inline int cc_copy_regions_h_mx(CcBuf *const *dst, int n, CcBuf *src, const CcRegion *r, int per) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, copy_regions_h_mx) + sizeof t->copy_regions_h_mx && t->copy_regions_h_mx
           ? t->copy_regions_h_mx(dst, n, src, r, per) : -1;
}
/* two cards' join on the devices (peer_ok .. moe_put): 0 from a backend without it (CUDA, HIP, an older DLL) */
static inline int cc_peer_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, moe_put) + sizeof t->moe_put && t->peer_ok && t->peer_put &&
           t->peer_wait && t->moe_put && cc_moe_ready();
}
static inline int cc_peer_ok(int other) { return cc_peer_ready() ? cc_ops()->peer_ok(other) : 0; }
static inline int cc_peer_put(const CcPeerSeg *seg, int n, CcBuf *flag, size_t word, unsigned v) {
    return cc_peer_ready() ? cc_ops()->peer_put(seg, n, flag, word, v) : 0;
}
static inline int cc_peer_wait(CcBuf *flag, size_t word, unsigned v, CcBuf *err) {
    return cc_peer_ready() ? cc_ops()->peer_wait(flag, word, v, err) : 0;
}
static inline int cc_moe_put(CcBuf *tab, CcBuf *ids, CcBuf *hid, CcBuf *dst, const CcMoe *p, CcBuf *flag, size_t word, unsigned v) {
    return cc_peer_ready() ? cc_ops()->moe_put(tab, ids, hid, dst, p, flag, word, v) : 0;
}
/* a card's copies to another card and its waits for them (peer_ok, peer_put, peer_wait) and moe_merge: a decode step's
 * experts on more than one card with the sum on one (CUDA's: copies and events, no stores from a kernel) */
static inline int cc_peer_copy_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, moe_merge) + sizeof t->moe_merge && t->peer_ok && t->peer_put &&
           t->peer_wait && t->moe_merge && cc_moe_ready();
}
static inline int cc_peer_copy_ok(int other) { return cc_peer_copy_ready() ? cc_ops()->peer_ok(other) : 0; }
static inline int cc_peer_copy(const CcPeerSeg *seg, int n, CcBuf *flag, size_t word, unsigned v) {
    return cc_peer_copy_ready() ? cc_ops()->peer_put(seg, n, flag, word, v) : 0;
}
static inline int cc_peer_after(CcBuf *flag, size_t word, unsigned v) {
    return cc_peer_copy_ready() ? cc_ops()->peer_wait(flag, word, v, NULL) : 0;
}
static inline int cc_moe_merge(CcBuf *tab, CcBuf *ids, CcBuf *rem, CcBuf *hid, const CcMoe *p) {
    return cc_peer_copy_ready() ? cc_ops()->moe_merge(tab, ids, rem, hid, p) : 0;
}
/* a prompt chunk's experts on more than one card too (moe_rows_out, moe_join_peers) */
static inline int cc_peer_chunk_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_peer_copy_ready() && t->size >= offsetof(ColiCudaChainOps, moe_join_peers) + sizeof t->moe_join_peers && t->moe_rows_out &&
           t->moe_join_peers;
}
static inline int cc_moe_rows_out(CcBuf *hid, CcBuf *out, const CcMoe *p) { return cc_peer_chunk_ready() ? cc_ops()->moe_rows_out(hid, out, p) : 0; }
static inline int cc_moe_join_peers(CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *const *tabp, CcBuf *const *rem, int np, CcBuf *y, CcBuf *hy,
                                    const CcMoe *p) {
    return cc_peer_chunk_ready() ? cc_ops()->moe_join_peers(ids, w, hid, tabp, rem, np, y, hy, p) : 0;
}
static inline int cc_host_put_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, host_put_word) + sizeof t->host_put_word && t->host_put && t->host_put_wait &&
           t->host_put_word;
}
static inline int cc_host_put(CcBuf *dst, size_t off, const void *src, size_t bytes) { return cc_host_put_ready() ? cc_ops()->host_put(dst, off, src, bytes) : 0; }
static inline int cc_host_put_wait(float *ms) { return cc_host_put_ready() ? cc_ops()->host_put_wait(ms) : 0; }
static inline int cc_host_put_word(CcBuf *flag, size_t word, unsigned v) { return cc_host_put_ready() ? cc_ops()->host_put_word(flag, word, v) : 0; }
#define CC_HY4Q_ROWB 544   /* a Q8_0 latent row of 512: int8, then 16 f16 scales */
static inline int cc_hy4q_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, hy4_attq) + sizeof t->hy4_attq && t->hy4_kvq && t->hy4_attq;
}
static inline size_t cc_hy4_attq_floats(const CcHy4Attn *p) {
    const size_t gh = (size_t)p->G * p->H, ch = gh * 4 > (size_t)p->H * 64 ? gh * 4 : (size_t)p->H * 64;
    return gh * (size_t)(p->K + p->R) + gh * (size_t)p->K + ch * (size_t)(p->K + 2) + 64;
}
static inline int cc_hy4_kvq(CcBuf *x, CcBuf *prm, CcBuf *st, void *kq, void *kpe, void *kpos, CcBuf *down, const CcHy4Kv *p) {
    return cc_hy4q_ready() ? cc_ops()->hy4_kvq(x, prm, st, kq, kpe, kpos, down, p) : 0;
}
static inline int cc_hy4_attq(CcBuf *q, const void *wq8, const void *kq, const void *kpe, const void *kpos, const void *sinks, CcBuf *st,
                              CcBuf *list, CcBuf *scr, CcBuf *o, const CcHy4Attn *p) {
    return cc_hy4q_ready() ? cc_ops()->hy4_attq(q, wq8, kq, kpe, kpos, sinks, st, list, scr, o, p) : 0;
}
/* a prompt chunk's experts split too (moe_put's slot order, moe_join): 0 from a backend without moe_join */
static inline int cc_moe_join_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_peer_ready() && t->size >= offsetof(ColiCudaChainOps, moe_join) + sizeof t->moe_join && t->moe_join;
}
static inline int cc_moe_join(CcBuf *tab, CcBuf *tabs, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *rem, CcBuf *y, const CcMoe *p) {
    return cc_moe_join_ready() ? cc_ops()->moe_join(tab, tabs, ids, w, hid, rem, y, p) : 0;
}
/* the chain's and the backend's kernels loaded now where the backend can (an older one loads them
 * at their first launch) */
static inline int cc_preload(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, preload) + sizeof t->preload && t->preload ? t->preload() : 0;
}
static inline int cc_wait_host_if_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_moe_ready() && t->size >= offsetof(ColiCudaChainOps, wait_host_if) + sizeof t->wait_host_if && t->wait_host_if;
}
static inline int cc_wait_host_if(CcBuf *flag, size_t word, unsigned v, CcBuf *tab, size_t t_off, CcBuf *ids, size_t i_off,
                                  int nk, int E, CcBuf *hy, size_t hn) {
    return cc_wait_host_if_ready() ? cc_ops()->wait_host_if(flag, word, v, tab, t_off, ids, i_off, nk, E, hy, hn) : 0;
}
static inline int cc_moe_stage_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, moe_stage) + sizeof t->moe_stage; }
static inline int cc_moe_stage(CcBuf *b, size_t slot_bytes, int slots) { return cc_moe_stage_ready() ? cc_ops()->moe_stage(b, slot_bytes, slots) : 0; }
static inline int cc_attn_w_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, attn_w) + sizeof t->attn_w; }
static inline int cc_attn_w(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p) {
    return cc_attn_w_ready() ? cc_ops()->attn_w(q, kc, vc, o, gate, snk, p) : 0;
}
static inline int cc_attn_wr_ready(void) { const ColiCudaChainOps *t = cc_ops(); return t && t->size >= offsetof(ColiCudaChainOps, attn_wr) + sizeof t->attn_wr; }
static inline int cc_attn_wr(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p, int ring) {
    return cc_attn_wr_ready() ? cc_ops()->attn_wr(q, kc, vc, o, gate, snk, p, ring) : 0;
}
/* a float16 KV cache's ops (kvh): 0 from an older backend or HIP */
static inline int cc_kvh_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, copy_regions_h) + sizeof t->copy_regions_h && t->kvh && t->kvh();
}
/* a 4-bit K/V cache (CcKvq): 1 when the module has its ops and the float16 attention they read through (kvh) */
static inline int cc_kvq_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, kvq) + sizeof t->kvq && t->kvq && cc_kvh_ready();
}
static inline int cc_kvq(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *kh, CcBuf *vh, CcBuf *sel, CcBuf *sel2, const CcKvq *p) {
    return cc_kvq_ready() ? cc_ops()->kvq(a, b, ka, va, kh, vh, sel, sel2, p) : 0;
}
/* the paged 4-bit cache (CcKvPg): 1 when the module has its op */
static inline int cc_kvqp_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_kvq_ready() && t->size >= offsetof(ColiCudaChainOps, kvqp) + sizeof t->kvqp && t->kvqp;
}
static inline int cc_kvqp(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *hk, CcBuf *hv, CcBuf *pt, CcBuf *kh, CcBuf *vh,
                          CcBuf *sel, CcBuf *sel2, const CcKvq *p, const CcKvPg *g) {
    return cc_kvqp_ready() ? cc_ops()->kvqp(a, b, ka, va, hk, hv, pt, kh, vh, sel, sel2, p, g) : 0;
}
static inline int cc_attn_q_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_kvq_ready() && t->size >= offsetof(ColiCudaChainOps, attn_q) + sizeof t->attn_q && t->attn_q;
}
/* whether cc_attn_q takes a prompt chunk's rows here; a module from before the op answers as it was taken to (1) */
static inline int cc_attn_q_rows(void) {
    const ColiCudaChainOps *t = cc_ops();
    if (!cc_attn_q_ready()) return 0;
    return t->size >= offsetof(ColiCudaChainOps, attn_q_rows) + sizeof t->attn_q_rows && t->attn_q_rows ? t->attn_q_rows() : 1;
}
/* the mix and the split in one launch: 1, 0 (the device lost), -1 not taken (an older module, other shapes) */
static inline int cc_mhc_mix_split(ColiCudaTensor *fn, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, const CcMhc *p) {
    const ColiCudaChainOps *t = cc_ops();
    if (!t || t->size < offsetof(ColiCudaChainOps, mhc_mix_split) + sizeof t->mhc_mix_split || !t->mhc_mix_split) return -1;
    return t->mhc_mix_split(fn, x, m, hp, prm, p);
}
static inline int cc_attn_q(CcBuf *q, CcBuf *ka, CcBuf *va, CcBuf *o, CcBuf *sel, const CcAttn *p, int kbits, int vbits) {
    return cc_attn_q_ready() ? cc_ops()->attn_q(q, ka, va, o, sel, p, kbits, vbits) : -1;
}
/* the backend's routed experts' scratch in the caller's device memory (p, bytes), p NULL: its own again; 0 where the
 * module has no such op */
static inline int cc_moe_scratch_lend(void *p, size_t bytes) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, moe_scratch_lend) + sizeof t->moe_scratch_lend && t->moe_scratch_lend
           ? t->moe_scratch_lend(p, bytes) : 0;
}
static inline int cc_attn_h(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    return cc_kvh_ready() ? cc_ops()->attn_h(q, kc, vc, o, gate, sel, p) : 0;
}
static inline int cc_attn_wh(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *p, int ring) {
    return cc_kvh_ready() ? cc_ops()->attn_wh(q, kc, vc, o, gate, snk, p, ring) : 0;
}
static inline int cc_copy_regions_h(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    return cc_kvh_ready() ? cc_ops()->copy_regions_h(dst, src, r, n) : 0;
}
static inline int cc_kv16_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, kv16) + sizeof t->kv16 && t->kv16 && t->kv16();
}
static inline int cc_rope_f16_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, rope_f16) + sizeof t->rope_f16 && t->rope_f16;
}
static inline int cc_rope_f16(CcBuf *x, CcBuf *v, CcBuf *cs, const CcRope *p, int seg) {
    return cc_rope_f16_ready() ? cc_ops()->rope_f16(x, v, cs, p, seg) : 0;
}
static inline int cc_ergo_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ergo) + sizeof t->ergo && t->ergo && t->ergo();
}
static inline int cc_muse_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, muse) + sizeof t->muse && t->muse && t->muse();
}
static inline int cc_pick_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, pick) + sizeof t->pick && t->pick;
}
static inline int cc_pick(CcBuf *logits, CcBuf *out, int n) {
    return cc_pick_ready() ? cc_ops()->pick(logits, out, n) : 0;
}
static inline int cc_pick_rows_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, pick_rows) + sizeof t->pick_rows && t->pick_rows;
}
static inline int cc_pick_rows(CcBuf *logits, size_t off, CcBuf *out, int n, int rows) {
    return cc_pick_rows_ready() ? cc_ops()->pick_rows(logits, off, out, n, rows) : 0;
}
static inline int cc_matmul_rows_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, matmul_rows) + sizeof t->matmul_rows && t->matmul_rows;
}
static inline int cc_matmul_rows(ColiCudaTensor *w, CcBuf *ids, CcBuf *x, CcBuf *y, int n) {
    return cc_matmul_rows_ready() ? cc_ops()->matmul_rows(w, ids, x, y, n) : 0;
}
static inline int cc_enc_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, enc_rel) + sizeof t->enc_rel && t->enc_rel;
}
static inline int cc_enc_norm(CcBuf *a, CcBuf *b, CcBuf *prm, CcBuf *y, const CcEncNorm *p) {
    return cc_enc_ready() ? cc_ops()->enc_norm(a, b, prm, y, p) : 0;
}
static inline int cc_enc_bias(CcBuf *y, CcBuf *prm, const CcEncBias *p) { return cc_enc_ready() ? cc_ops()->enc_bias(y, prm, p) : 0; }
static inline int cc_enc_geglu(CcBuf *a, CcBuf *prm, CcBuf *y, const CcEncGeglu *p) {
    return cc_enc_ready() ? cc_ops()->enc_geglu(a, prm, y, p) : 0;
}
static inline int cc_enc_rope(CcBuf *x, CcBuf *tab, CcBuf *pos, const CcEncRope *p) {
    return cc_enc_ready() ? cc_ops()->enc_rope(x, tab, pos, p) : 0;
}
static inline int cc_enc_addrow(CcBuf *y, CcBuf *tab, CcBuf *idx, const CcEncAddRow *p) {
    return cc_enc_ready() ? cc_ops()->enc_addrow(y, tab, idx, p) : 0;
}
static inline int cc_enc_attn(CcBuf *qkv, CcBuf *c2p, CcBuf *p2c, CcBuf *o, CcBuf *rng, CcBuf *ridx, CcBuf *pos, const CcEncAttn *p) {
    return cc_enc_ready() ? cc_ops()->enc_attn(qkv, c2p, p2c, o, rng, ridx, pos, p) : 0;
}
static inline int cc_enc_rel(CcBuf *x, CcBuf *pt, CcBuf *y, const CcEncRel *p) { return cc_enc_ready() ? cc_ops()->enc_rel(x, pt, y, p) : 0; }
static inline int cc_lfm3_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, lfm3) + sizeof t->lfm3 && t->lfm3 && t->lfm3();
}
/* 1 done, -1 not in this backend (the caller's norm, add and norm), 0 a failure */
static inline int cc_addnorm(CcBuf *x, CcBuf *t, CcBuf *w, CcBuf *y, const CcAddNorm *p) {
    const ColiCudaChainOps *o = cc_ops();
    if (!(o && o->size >= offsetof(ColiCudaChainOps, addnorm) + sizeof o->addnorm && o->addnorm)) return -1;
    return o->addnorm(x, t, w, y, p);
}
static inline int cc_matmul_glu(ColiCudaTensor *wg, ColiCudaTensor *wu, CcBuf *x, CcBuf *y, int S) {
    const ColiCudaChainOps *t = cc_ops();
    if (!(t && t->size >= offsetof(ColiCudaChainOps, matmul_glu) + sizeof t->matmul_glu && t->matmul_glu)) return -1;
    return t->matmul_glu(wg, wu, x, y, S);
}
static inline int cc_fetch_at_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, fetch_done_at) + sizeof t->fetch_done_at && t->fetch_at && t->fetch_wait_at && t->fetch_done_at;
}
static inline int cc_fetch_at(CcBuf *dst, const CcFetch *r, int n, int bank) { return cc_fetch_at_ready() ? cc_ops()->fetch_at(dst, r, n, bank) : 0; }
/* the backend's CC_INK2_* bits; 0 from one before them */
static inline int cc_ink2_caps(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ink2_caps) + sizeof t->ink2_caps && t->ink2_caps ? t->ink2_caps() : 0;
}
static inline int cc_fetch_wait_at(int bank) { return cc_fetch_at_ready() ? cc_ops()->fetch_wait_at(bank) : 0; }
static inline int cc_fetch_done_at(int bank) { return cc_fetch_at_ready() ? cc_ops()->fetch_done_at(bank) : 0; }
static inline int cc_ew_norm_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ew_norm) + sizeof t->ew_norm && t->ew_norm;
}
static inline int cc_ew_norm(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *pn) {
    return cc_ew_norm_ready() ? cc_ops()->ew_norm(y, a, b, c, e, pe, w, yn, pn) : 0;
}
static inline int cc_matmul_swiglu_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, matmul_swiglu) + sizeof t->matmul_swiglu && t->matmul_swiglu;
}
static inline int cc_matmul_swiglu(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    return cc_matmul_swiglu_ready() ? cc_ops()->matmul_swiglu(tg, tu, x, xo, y, yo, S) : 0;
}
static inline int cc_swiglu_pair_codes(ColiCudaTensor *g, ColiCudaTensor *u, CcBuf *x, CcBuf *y, int S) {
    const ColiCudaChainOps *t = cc_ops();
    if (t && t->size >= offsetof(ColiCudaChainOps, swiglu_pair_codes) + sizeof t->swiglu_pair_codes && t->swiglu_pair_codes)
        return t->swiglu_pair_codes(g, u, x, y, S);
    return cc_matmul_swiglu(g, u, x, 0, y, 0, S);
}
static inline int cc_select_qwen36_profile(int enable) {
    const ColiCudaChainOps *t = cc_ops();
    if (!t || t->size < offsetof(ColiCudaChainOps, set_kernel_mask) + sizeof t->set_kernel_mask ||
        !t->select_qwen36_profile || !t->set_kernel_mask) return 0;
    return t->select_qwen36_profile(enable);
}
static inline int cc_probe_qwen36_profile(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, probe_qwen36_profile) + sizeof t->probe_qwen36_profile
        && t->probe_qwen36_profile ? t->probe_qwen36_profile() : 0;
}
static inline int cc_device_named(const char *name) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, device_named) + sizeof t->device_named &&
           t->device_named && t->device_named(name);
}
static inline void cc_set_kernel_mask(unsigned mask) {
    const ColiCudaChainOps *t = cc_ops();
    if (t && t->size >= offsetof(ColiCudaChainOps, set_kernel_mask) + sizeof t->set_kernel_mask &&
        t->set_kernel_mask) t->set_kernel_mask(mask);
}
static inline int cc_graph_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, graph_free) + sizeof t->graph_free && t->graph_begin && t->graph_end &&
           t->graph_launch && t->graph_free;
}
static inline int cc_graph_begin(void) { return cc_graph_ready() ? cc_ops()->graph_begin() : 0; }
static inline void *cc_graph_end(int *broke) { *broke = 0; return cc_graph_ready() ? cc_ops()->graph_end(broke) : NULL; }
static inline int cc_graph_launch(void *g) { return cc_graph_ready() && g ? cc_ops()->graph_launch(g) : 0; }
static inline void cc_graph_free(void *g) { if (g && cc_graph_ready()) cc_ops()->graph_free(g); }
static inline int cc_graph_scratch_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, graph_scratch) + sizeof t->graph_scratch && t->graph_scratch;
}
static inline const void *cc_graph_scratch(void) { return cc_graph_scratch_ready() ? cc_ops()->graph_scratch() : NULL; }
static inline int cc_ink2_pb_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ink2_kv_put) + sizeof t->ink2_kv_put && t->relattn_pb && t->ink2_kv_put;
}
static inline int cc_relattn_pb(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                                CcBuf *pb, CcBuf *part, int nc, const CcRelAttn *p) {
    return cc_ink2_pb_ready() ? cc_ops()->relattn_pb(q, kc, vc, o, kvs, r, relp, tau, pb, part, nc, p) : 0;
}
static inline int cc_ink2_kv_put(CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *pb, int S, int KV, int hd, int cap, int vs_off) {
    return cc_ink2_pb_ready() ? cc_ops()->ink2_kv_put(kc, vc, kvs, pb, S, KV, hd, cap, vs_off) : 0;
}
/* Inkling's rings in float16 (relattn_kv16): 1 when the module takes them and the float16 copies (kvh) */
static inline int cc_relattn_kv16_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, relattn_kv16) + sizeof t->relattn_kv16 && t->relattn_kv16 && cc_kvh_ready();
}
static inline int cc_relattn_kv16(int on) { return cc_relattn_kv16_ready() ? cc_ops()->relattn_kv16(on) : 0; }
/* the rows ops (sconv_rows .. ink2_kv_put_rows): 1 when the module has them and device addresses (the tables') */
static inline int cc_ink2_rows_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, ink2_kv_put_rows) + sizeof t->ink2_kv_put_rows && t->sconv_rows &&
           t->ink2_dconv_rows && t->relattn_rows && t->ink2_kv_put_rows && cc_dev_addr_ready();
}
static inline int cc_sconv_rows(CcBuf *x, CcBuf *w, CcBuf *tab, int tab_off, int rows, const CcSconv *p) {
    return cc_ink2_rows_ready() ? cc_ops()->sconv_rows(x, w, tab, tab_off, rows, p) : 0;
}
static inline int cc_ink2_dconv_rows(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *tab, int tab_off, int rows, const CcInk2Dconv *p) {
    return cc_ink2_rows_ready() ? cc_ops()->ink2_dconv_rows(x, dyn, st, tab, tab_off, rows, p) : 0;
}
static inline int cc_relattn_rows(CcBuf *q, CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp,
                                  CcBuf *tau, CcBuf *pos, CcBuf *part, int nc, int whole1, const CcRelAttn *p) {
    return cc_ink2_rows_ready() ? cc_ops()->relattn_rows(q, ktab, vtab, tab_off, o, kvs, r, relp, tau, pos, part, nc, whole1, p) : 0;
}
static inline int cc_ink2_kv_put_rows(CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *kvs, CcBuf *pos, int rows, int KV, int hd, int cap,
                                      int vs_off) {
    return cc_ink2_rows_ready() ? cc_ops()->ink2_kv_put_rows(ktab, vtab, tab_off, kvs, pos, rows, KV, hd, cap, vs_off) : 0;
}
/* GLM-5.3's latent mirror in float16 (mla_lat16): 1 when the module takes it and the float16 copies (kvh) */
static inline int cc_mla_lat16_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, mla_lat16) + sizeof t->mla_lat16 && t->mla_lat16 && cc_kvh_ready();
}
static inline int cc_mla_lat16(int on) { return cc_mla_lat16_ready() ? cc_ops()->mla_lat16(on) : 0; }
/* prism.hadamard's rotation: 1 when the module has it (a DLL before it has not: the chain then stays off for such a file) */
static inline int cc_hadamard_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, hadamard) + sizeof t->hadamard && t->hadamard;
}
static inline int cc_hadamard(CcBuf *x, CcBuf *sg, CcBuf *y, const CcHadamard *p) { return cc_hadamard_ready() ? cc_ops()->hadamard(x, sg, y, p) : 0; }
/* full attention (CcAttnFull): 1 when the module has it (a DLL before it has not: Qwen-Image's chain then the encoders') */
static inline int cc_attn_full_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, attn_full) + sizeof t->attn_full && t->attn_full;
}
static inline int cc_attn_full(CcBuf *qkv, CcBuf *o, const CcAttnFull *p) { return cc_attn_full_ready() ? cc_ops()->attn_full(qkv, o, p) : 0; }
/* the f16 GEMM by cuBLASLt and its fused neighbours (h16w, h16gemm, qi_resln, qi_swiglu): -1 where the module has not got them */
static inline int cc_h16_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, qi_swiglu) + sizeof t->qi_swiglu && t->h16w && t->h16gemm && t->qi_resln && t->qi_swiglu;
}
static inline int cc_h16w(ColiCudaTensor *w, CcBuf *wh, size_t off) { return cc_h16_ready() ? cc_ops()->h16w(w, wh, off) : -1; }
static inline int cc_h16gemm(CcBuf *wh, int O, int I, CcBuf *x, size_t xo, int S, CcBuf *y, size_t yo, CcBuf *xh, CcBuf *ws, float alpha) {
    return cc_h16_ready() ? cc_ops()->h16gemm(wh, O, I, x, xo, S, y, yo, xh, ws, alpha) : -1;
}
static inline int cc_qi_resln(CcBuf *x, CcBuf *h, CcBuf *prm, int g_off, int s_off, CcBuf *xh, int S, int D, float eps) {
    return cc_h16_ready() ? cc_ops()->qi_resln(x, h, prm, g_off, s_off, xh, S, D, eps) : -1;
}
static inline int cc_qi_swiglu(CcBuf *gu, CcBuf *xh, int S, int M) { return cc_h16_ready() ? cc_ops()->qi_swiglu(gu, xh, S, M) : -1; }
static inline int cc_qi_attn_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return cc_h16_ready() && t->size >= offsetof(ColiCudaChainOps, qi_attn) + sizeof t->qi_attn && t->qi_qkvpost && t->qi_attn;
}
static inline int cc_qi_qkvpost(CcBuf *qkv3, size_t qo, CcBuf *pk, CcBuf *pv, CcBuf *prm, int w_off, CcBuf *cs, CcBuf *qkvh,
                                int N, int L, int H, float eps) {
    return cc_qi_attn_ready() ? cc_ops()->qi_qkvpost(qkv3, qo, pk, pv, prm, w_off, cs, qkvh, N, L, H, eps) : -1;
}
static inline int cc_qi_attn(CcBuf *qkvh, CcBuf *xh, int N, int L, int H) { return cc_qi_attn_ready() ? cc_ops()->qi_attn(qkvh, xh, N, L, H) : -1; }
/* the VAE decoder's op (CcVae; mode 2: mode 0's taps x 2^-7 as halves, for h16gemm with alpha 128): 1 when the module has it (an older DLL: the CPU decodes) */
static inline int cc_vae_ready(void) {
    const ColiCudaChainOps *t = cc_ops();
    return t && t->size >= offsetof(ColiCudaChainOps, vae) + sizeof t->vae && t->vae;
}
static inline int cc_vae(CcBuf *x, CcBuf *o, CcBuf *tab, const CcVae *p) { return cc_vae_ready() ? cc_ops()->vae(x, o, tab, p) : 0; }
#endif

#ifdef __cplusplus
}
#endif
#endif
