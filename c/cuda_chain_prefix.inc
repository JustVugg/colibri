/* cuda_chain_prefix.inc -- the frozen common fields of the public chain and the private Inkling-2 chain. Include inside each
 * table; append new operations only to its own tail. */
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
