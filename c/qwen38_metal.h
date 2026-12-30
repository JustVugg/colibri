/* qwen38_metal.h -- the qwen38 engine's (Qwen4, Qwen3.8) prompt matrix products on the Apple
 * GPU (qwen38_metal.m, kernels in metal/qwen38.metal). A METAL=1 build of qwen38 (COLI_METAL=0
 * turns it off) sends a prompt chunk's products of GGUF matrices (Q8_0, Q4_K, Q5_K, Q6_K,
 * IQ4_NL, IQ4_XS, and the F32 / F16 / BF16 rows) to the GPU: the dense matrices one product at a time, a layer's routed
 * experts in one command buffer (gate, up with the SwiGLU, down: each one dispatch over all the experts). The weights are read in place
 * (unified memory: no copy), the activations go through shared buffers. Every call returns 0
 * when it did not run (no device, a type it does not read, a GPU error): the caller then
 * computes on the CPU as before. A decode step's layers run there too (q38m_dec_*). */
#ifndef QWEN38_METAL_H
#define QWEN38_METAL_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when the backend is on (not COLI_METAL=0, and a device that builds the kernels). */
int q38m_ready(void);
/* 1 when the kernels read rows of ggml type `type` and `cols` inputs. */
int q38m_type_ok(int type, int cols);
/* y[S][O] = x[S][I] . w[O][I]^T, w rows of ggml type `type`, row_bytes each. */
int q38m_gemm(float *y, const float *x, const void *w, int type, size_t row_bytes, int S, int I, int O);

/* A layer's routed experts. The caller gathers the input rows of every assignment into the
 * buffer q38m_moe_x returns (rows grouped by expert: expert k's rows at first .. first+count-1),
 * then q38m_moe_run computes, for each expert, down . (silu(gate . x) * (up . x)) and writes
 * row r of the result to out + r * H. */
typedef struct {
    const void *w[3];      /* gate, up, down: the slot's rows */
    int type[3];
    size_t rb[3];          /* bytes per row of each */
    int first, count;
} Q38mExpert;
float *q38m_moe_x(size_t rows, int H);
int q38m_moe_run(const Q38mExpert *ex, int n, int H, int I, float *out);
/* q38m_moe_run in two halves: committed, then waited for (its results copied into out). One run pending at
 * a time; until its end its inputs (q38m_moe_x's buffer, sized beforehand for every run that overlaps) and
 * its experts' weights must stay as they are. begin 1: committed; end 1: computed. */
int q38m_moe_begin(const Q38mExpert *ex, int n, int H, int I, float *out);
int q38m_moe_end(void);

/* DeltaNet's delta rule over a prompt chunk (metal/qwen38.metal q38m_dn_rec: the arithmetic of
 * the CPU loop). qk [rows][2][kh][kd] normalized q then k; v of row r, value head h at
 * conv[r * cd + voff + h * vd]; alpha, beta [rows][vh]; state [vh][kd][vd] read and written back;
 * out [rows][vh][vd]. chunked: by chunks of 32 tokens (q38m_dn_chunk), alpha then holds the
 * log of each decay; else token by token (q38m_dn_rec), alpha the decay. */
int q38m_dn(const float *qk, const float *conv, int cd, int voff, const float *alpha, const float *beta,
            float *state, float *out, int rows, int vh, int kh, int kd, int vd, int tiled, int chunked);
/* QSA attention of a prompt chunk over each row's selected positions: q [S][QH][D] normed and
 * roped, qraw [S][QH][2D] (the gate at + D), K and V the caches [KVH][kv_cap][D] of which the
 * first npos rows are read, sel [S][maxsel] and nsel [S] the selections; out [S][QH][D]. */
int q38m_attn(const float *q, const float *qraw, const float *K, const float *V, size_t kv_cap, int npos,
              const int *sel, const int *nsel, int maxsel, int S, int QH, int KVH, int D, float *out);

/* A whole DeltaNet layer of a prompt chunk in one command buffer: x [S][H] in, y [S][H] out, the
 * projections (qkv, z, b, a, out), the conv (ring [cd][ck-1] advanced), q and k normalized, the
 * gates, the recurrence (state [vh][kd][vd]), the gated norm; q38_deltanet's operations. */
/* type Q38M_I8ROW (decode only, q38m_dec_mm): int8 rows, row o scaled by sc[o] (the trunk's q8 rows) */
typedef struct { const void *w; int type; size_t rb; int rows, cols; const float *sc; } Q38mMat;
#define Q38M_I8ROW 200
int q38m_dn_layer(const float *x, int S, int H, const Q38mMat *qkv, const Q38mMat *z, const Q38mMat *b,
                  const Q38mMat *a, const Q38mMat *out, const float *convw, float *ring, const float *alog,
                  const float *dtbias, const float *normw, int adirect, float *state, int VH, int KH, int KD, int VD,
                  int CK, float eps, int tiled, float *y);

/* A dense SwiGLU block (the shared expert) of a prompt chunk in one command buffer: y [S][H] =
 * down . (silu(gate . x) * (up . x)), x [S][H]; 0: not run (few rows, a type it does not read). */
int q38m_ffn(const float *x, int S, int H, int SI, const Q38mMat *gate, const Q38mMat *up, const Q38mMat *down, float *y);

/* The hyper-connections' read of a prompt chunk (q38_gr_read) in one command buffer: hyper [S][C*H]
 * in; each stream RMS-normed by 1 + normw, down, silu(/ C), up, the streams' sigmoid-gated mean
 * into mixed [S][H]; inject (may be NULL): [S][C] = 2 sigmoid(inject . norm / C). */
int q38m_gr_read(const float *hyper, int S, int H, int C, int R, const float *normw, const Q38mMat *down,
                 const Q38mMat *up, const Q38mMat *inject, float eps, float *mixed, float *inj);

/* ---- Decode on the GPU: a decode step's (or a verify's, up to 8 rows) layers in a few command
 * buffers (qwen38_core.h q38_metal_decode). The step's activations live in numbered shared
 * buffers (q38m_dec_buf: the host pointer; sized before the step's first op, not while ops are
 * encoded); each op below encodes into the step's open command buffer and q38m_dec_flush runs
 * it and waits, after which the CPU reads and writes the buffers. Offsets count floats. An op
 * returns 0 when it does not encode (a type the kernels do not read, no view): the caller flushes
 * what was encoded and computes the rest on the CPU. */
#define Q38M_DEC_BUFS 32
int q38m_dec_ready(void);
float *q38m_dec_buf(int id, size_t floats);
/* y[S][w->rows] = x[S][w->cols] . w^T */
int q38m_dec_mm(const Q38mMat *w, int x, size_t xoff, int y, size_t yoff, int S);
/* q38_gr_read: hyper [S][C*H] -> mixed [S][H], inj [S][C] (inject NULL: none) */
int q38m_dec_gr_read(int hyper, int S, int H, int C, int R, const float *normw, const Q38mMat *down, const Q38mMat *up,
                     const Q38mMat *inject, float eps, int mixed, int inj);
/* q38_gr_apply: hyper[s][b] += inj[s][b] * block[s] */
int q38m_dec_gr_apply(int hyper, int block, int inj, int S, int H, int C);
/* y [S][H] = down . (silu(gate . x) * (up . x)) */
int q38m_dec_ffn(int x, int S, int H, int SI, const Q38mMat *gate, const Q38mMat *up, const Q38mMat *down, int y);
/* q38m_dn_layer's DeltaNet layer, its state and conv ring read and written in place, and after each
 * of the first nsnap rows their copies in snap_state[r], snap_ring[r] (an MTP verify's rollback) */
int q38m_dec_dn(int x, int S, int H, const Q38mMat *qkv, const Q38mMat *z, const Q38mMat *b, const Q38mMat *a,
                const Q38mMat *out, const float *convw, float *ring, const float *alog, const float *dtbias,
                const float *normw, int adirect, float *state, float *const *snap_state, float *const *snap_ring,
                int nsnap, int VH, int KH, int KD, int VD, int CK, float eps, int tiled, int y);
/* the routed experts of a step: expert e's assignments first .. first + count - 1 (Q38mExpert),
 * assignment a reads row xrow[a] of x [.][H] and writes row a of eo [.][H] */
int q38m_dec_experts(const Q38mExpert *ex, int n, const int *xrow, int na, int x, int H, int I, int eo);
/* Submit one group of hits. The next flush checks both buffers. The input,
 * output and weight slots must remain valid until that flush. */
int q38m_dec_submit_hits(void);
/* Single-row decode may use the prompt's idle DeltaNet scratch. Return the
 * slots with stride 0 before running another prompt or freeing the model. */
int q38m_dec_lend(size_t stride);
void *q38m_dec_loan(int slot);
/* block[s] = (acc ? block[s] : 0) + sum_z gate[s K + z] eo[pos[s K + z]] (pos < 0: none)
 * + with_shared ? sigmoid(sgl[s]) shared[s] */
int q38m_dec_sum(int eo, int shared, int sgl, int block, const int *pos, const float *gate, int S, int H, int K,
                 int with_shared, int acc);
/* QSA attention of the rows over their selections (q38m_attn's kernel), the caches K, V [KVH][kv_cap][D]
 * read in place; q [S][QH][D] normed and roped, qraw [S][QH][2D] (the gate at + D) -> out [S][QH][D] */
int q38m_dec_attn(int q, int qraw, const float *K, const float *V, size_t kv_cap, const int *sel, const int *nsel,
                  int maxsel, int S, int QH, int KVH, int D, int out);
/* The router on the GPU (Q38_METAL_ROUTE): for a layer whose experts are all in RAM. q38m_dec_etab
 * keeps table `slot` of the E experts' matrices (ex[e], first and count unused); 0: not made (no
 * residency set, a type the kernels do not read). q38m_dec_route then encodes, after the router's
 * logits [S][E] in buffer `logits`: the softmax, the top K (gates over the K's sum when norm, else
 * over all), the grouping by expert, the experts of table `slot` over x [S][H] into eo, and block =
 * their gated sum + sigmoid(sgl) shared (q38m_dec_sum's). The picks [S][K] stay at record rec,
 * read after the flush by q38m_dec_route_idx / _gate. q38m_dec_etab_drop forgets every table. */
int q38m_dec_route_ready(void);
int q38m_dec_etab(int slot, const Q38mExpert *ex, int E, int H, int I);
void q38m_dec_etab_drop(void);
/* the residency set's new views made resident now (not while a step's ops are encoded) */
void q38m_rs_sync(void);
int q38m_dec_route(int slot, int logits, int S, int E, int K, int norm, int x, int H, int I, int eo, int shared, int sgl,
                   int block, int rec);
const int *q38m_dec_route_idx(int rec);
const float *q38m_dec_route_gate(int rec);
/* QSA on the GPU (Q38_METAL_QSA): q38_attn_core's work after a decode step's projections (qp [S][QH][2D],
 * kp, vp [S][KVH][D], ip [S][IQ + 1][ID], in step buffers) in the command buffer: the K, V and index-key
 * rows normed (wk; K and V rounded to float16 when kv16) and turned (base[half]: the CPU's powf, positions
 * pos0 + s) into the caches K, V [KVH][kv_cap][D] and IK [kv_cap][ID] in place, the queries normed (wq)
 * and turned into buffer qn, the index queries (wiq), every block of R index keys pooled (wik) and
 * scored, each row's budget / R best blocks and its tail chosen, then q38m_dec_attn's attention into
 * out. 0: not encoded (a shape it does not take). */
int q38m_dec_qsa(int qp, int kp, int vp, int ip, float *K, float *V, float *IK, size_t kv_cap, const float *wk,
                 const float *wq, const float *wik, const float *wiq, const float *base, int half, int pos0, int S, int QH,
                 int KVH, int D, int IQ, int ID, int R, int budget, int kv16, float eps, int qn, int out);
int q38m_dec_flush(void);
void q38m_dec_count(int layers);

/* The memory at p is about to be freed: forget any GPU view of it. */
void q38m_forget(const void *p);
/* One line: what ran on the GPU. */
void q38m_report(void);

#ifdef __cplusplus
}
#endif
#endif
