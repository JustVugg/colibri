/* vk_metal_stubs.c -- made by tools/vk_metal_stubs.py: the backend's functions vk_metal.c does not run,
 * as a device that cannot (0, NULL, nothing). Do not edit: run the tool again. */
#include <stddef.h>
#include <stdint.h>
#include "backend_vulkan.h"
#include "vk_chain.h"
#include "vk_tier.h"
#pragma clang diagnostic ignored "-Wunused-parameter"

size_t coli_vk_f32_payload(const float *w, int I, int O) { return 0; }
int coli_vk_init_dev2(const char *spv_path, int devidx) { return 0; }
int coli_vk_matmul_f32(ColiVkTensor **tensor, float *y, const float *x, const float *w, int S, int I, int O) { return 0; }
void coli_vk_mem_info_dev(int d, size_t *used_bytes, size_t *tensor_count) {}
int coli_vk_set_vq2_books(const int8_t *a, const int8_t *b) { return 0; }
int vkc_ares_mix(VkcBuf *x, VkcBuf *blk, VkcBuf *prm, VkcBuf *y, const VkcAres *p) { return 0; }
int vkc_ares_ready(void) { return 0; }
int vkc_attn_block_rows(void) { return 0; }
int vkc_attn_flash_rows(void) { return 0; }
int vkc_attn_full(VkcBuf *qkv, VkcBuf *o, const VkcAttnFull *p) { return 0; }
int vkc_attn_full_coop(VkcBuf *qkv, VkcBuf *o, const VkcAttnFull *p) { return 0; }
int vkc_attn_full_coop_ready(int hd) { return 0; }
int vkc_attn_part_chunks(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, const VkcAttnW *p, int blk, int anchor, int st_off, int ch, int nz, int o_z, int st_z) { return 0; }
VkcBuf * vkc_buf_addr(size_t bytes, uint64_t *addr) { return NULL; }
int vkc_chain_retry(const char *engine) { return 0; }
int vkc_chunk_auto(void) { return 0; }
int vkc_dsa_pool_keys(VkcBuf *keys, VkcBuf *gates, VkcBuf *prm, VkcBuf *pk, const VkcDsaPool *p) { return 0; }
int vkc_dsa_pool_select(VkcBuf *iq, VkcBuf *hw, VkcBuf *pk, VkcBuf *sc, VkcBuf *sel, const VkcDsaPick *p) { return 0; }
int vkc_dsa_select(VkcBuf *iq, VkcBuf *hw, VkcBuf *keys, VkcBuf *sc, VkcBuf *sel, const VkcDsa *p) { return 0; }
int vkc_dsv4_attn(VkcBuf *q, VkcBuf *win, VkcBuf *cmp, VkcBuf *list, VkcBuf *prm, VkcBuf *out, const VkcDsAttn *p) { return 0; }
int vkc_dsv4_cand(VkcBuf *sc, VkcBuf *mask, const VkcDsCand *p) { return 0; }
int vkc_dsv4_compress(VkcBuf *kv, VkcBuf *sc, VkcBuf *ring, VkcBuf *prm, VkcBuf *out, const VkcDsComp *p) { return 0; }
int vkc_dsv4_engram(VkcBuf *kv, VkcBuf *prm, VkcBuf *x, const VkcDsEngram *p) { return 0; }
int vkc_dsv4_ready(void) { return 0; }
int vkc_dsv4_rope(VkcBuf *x, VkcBuf *cs, const VkcDsRope *p) { return 0; }
int vkc_dsv4_round(VkcBuf *x, VkcBuf *y, const VkcDsRound *p) { return 0; }
int vkc_dsv4_score(VkcBuf *iq, VkcBuf *hw, VkcBuf *keys, VkcBuf *mask, VkcBuf *sc, const VkcDsScore *p) { return 0; }
int vkc_dsv4_swiglu(VkcBuf *a, VkcBuf *b, VkcBuf *y, const VkcDsSwiglu *p) { return 0; }
int vkc_dsv4_topk(VkcBuf *sc, VkcBuf *list, const VkcDsTopk *p) { return 0; }
int vkc_ev_host_done(uint64_t g) { return 0; }
int vkc_ev_host_set(uint64_t g) { return 0; }
int vkc_ev_ready(void) { return 0; }
int vkc_ev_signal(uint64_t g) { return 0; }
int vkc_ev_wait(uint64_t g) { return 0; }
int vkc_fetch(VkcBuf *reg, int first, int n, uint32_t max_words, VkcBuf *dst) { return 0; }
void vkc_frame_failed(const char *engine, int pos, int rows) {}
int vkc_hy4_attn(VkcBuf *q, VkcBuf *w, VkcBuf *kv, VkcBuf *prm, VkcBuf *st, VkcBuf *list, VkcBuf *scr, VkcBuf *o, const VkcHy4Attn *p) { return 0; }
int vkc_hy4_engram(VkcBuf *kv, VkcBuf *prm, VkcBuf *st, VkcBuf *x, const VkcHy4Engram *p) { return 0; }
int vkc_hy4_hc(VkcBuf *x, VkcBuf *prm, VkcBuf *y, VkcBuf *w, VkcBuf *part, const VkcHy4Hc *p) { return 0; }
int vkc_hy4_kv(VkcBuf *x, VkcBuf *prm, VkcBuf *st, VkcBuf *kv, VkcBuf *down, const VkcHy4Kv *p) { return 0; }
int vkc_hy4_pool(VkcBuf *vg, VkcBuf *prm, VkcBuf *st, VkcBuf *rp, VkcBuf *pk, const VkcHy4Pool *p) { return 0; }
int vkc_hy4_put(VkcBuf *x, VkcBuf *st, VkcBuf *y, const VkcHy4Put *p, int ints) { return 0; }
int vkc_hy4_ready(void) { return 0; }
int vkc_hy4_rope(VkcBuf *x, VkcBuf *prm, VkcBuf *st, const VkcHy4Rope *p) { return 0; }
int vkc_hy4_sel(VkcBuf *q, VkcBuf *w, VkcBuf *pk, VkcBuf *st, VkcBuf *sc, VkcBuf *list, const VkcHy4Sel *p) { return 0; }
int vkc_hybrid_host_signal(uint64_t h) { return 0; }
int vkc_hybrid_host_wait(uint64_t g) { return 0; }
int vkc_hybrid_ready(void) { return 0; }
void vkc_hybrid_set_flush(void (*fn)(void)) {}
int vkc_hybrid_submit(uint64_t g) { return 0; }
void vkc_hybrid_wait_next(uint64_t h) {}
int vkc_kda_conv(VkcBuf *in, VkcBuf *w, VkcBuf *win, VkcBuf *out, const VkcKdaConv *p) { return 0; }
int vkc_kda_ready(void) { return 0; }
int vkc_kda_rec(int KD, VkcBuf *m, VkcBuf *f, VkcBuf *b, VkcBuf *g, VkcBuf *prm, VkcBuf *st, VkcBuf *y, const VkcKdaRec *p) { return 0; }
int vkc_kda_rec_flags(int KD, VkcBuf *m, VkcBuf *f, VkcBuf *b, VkcBuf *g, VkcBuf *prm, VkcBuf *st, VkcBuf *y, const VkcKdaRec *p, int flags) { return 0; }
int vkc_kvs_attn(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *out, VkcBuf *gate, VkcBuf *sel, VkcBuf *snk, VkcBuf *tab, const VkcKvsAttn *p) { return 0; }
int vkc_kvs_ds(VkcBuf *q, VkcBuf *win, VkcBuf *cmp, VkcBuf *out, VkcBuf *prm, VkcBuf *list, VkcBuf *tab, const VkcKvsDs *p) { return 0; }
int vkc_kvs_ds_cold(VkcBuf *q, VkcBuf *win, VkcBuf *cmp, VkcBuf *cold, VkcBuf *out, VkcBuf *prm, VkcBuf *list, VkcBuf *tab, const VkcKvsDs *p) { return 0; }
int vkc_kvs_join(VkcBuf *parts, VkcBuf *out, const VkcKvsJoin *p) { return 0; }
int vkc_kvs_merge(VkcBuf *dev, VkcBuf *cpu, VkcBuf *gate, VkcBuf *out, const VkcKvsMerge *p) { return 0; }
int vkc_kvs_mla(VkcBuf *qa, VkcBuf *qr, VkcBuf *lat, VkcBuf *rope, VkcBuf *sel, VkcBuf *out, VkcBuf *tab, const VkcKvsMla *p) { return 0; }
int vkc_kvs_ready(void) { return 0; }
int vkc_kvs_rel(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *out, VkcBuf *r, VkcBuf *tau, VkcBuf *relp, VkcBuf *tab, const VkcKvsRel *p) { return 0; }
int vkc_mhc(int mode, VkcBuf *x, VkcBuf *m, VkcBuf *hp, VkcBuf *prm, VkcBuf *y, const VkcMhc *p) { return 0; }
int vkc_mhc_ready(void) { return 0; }
int vkc_mla_attn(const VkcMla *m, VkcMlaScratch *s, int S, int pos_base, int kv_start, VkcMlaCache *c, VkcBuf *sel, size_t sel_off, int sel_row, VkcBuf *gate, size_t gate_off, VkcBuf *out, size_t out_off) { return 0; }
int vkc_mla_core(VkcBuf *qabs, VkcBuf *qr, VkcBuf *lat, VkcBuf *rope, VkcBuf *sel, VkcBuf *clat, const VkcMlaCore *p) { return 0; }
int vkc_mla_hgemv(ColiVkTensor *t, VkcBuf *x, VkcBuf *y, VkcBuf *gate, const VkcHgemv *p) { return 0; }
int vkc_mla_lat16_ready(void) { return 0; }
int vkc_mla_lnorm(VkcBuf *x, VkcBuf *prm, VkcBuf *y, const VkcMlaRow *p) { return 0; }
int vkc_mla_qkv(const VkcMla *m, VkcMlaScratch *s, VkcBuf *x, size_t x_off, int S, int pos_base, VkcBuf *cs, VkcMlaCache *c, VkcBuf *down, size_t down_off) { return 0; }
int vkc_mla_ready(void) { return 0; }
int vkc_mla_rope(VkcBuf *x, VkcBuf *cs, VkcBuf *y, const VkcMlaRow *p) { return 0; }
int vkc_mla_scratch(VkcMlaScratch *s, const VkcMla *m, int rows) { return 0; }
void vkc_mla_scratch_free(VkcMlaScratch *s) {}
int vkc_moe(VkcBuf *x, VkcBuf *ids, VkcBuf *w, VkcBuf *table, VkcBuf *hid, VkcBuf *y, const VkcMoe *p) { return 0; }
void vkc_moe_gv_hq(int on) {}
int vkc_moe_idot(void) { return 0; }
int vkc_moe_ready(void) { return 0; }
int vkc_moe_rows(VkcBuf *x, VkcBuf *ids, VkcBuf *w, VkcBuf *table, VkcMoeRows *r, VkcBuf *y, const VkcMoe *p) { return 0; }
void vkc_moe_rows_free(VkcMoeRows *r) {}
int vkc_moe_rows_ready(int gfmt, int dfmt) { return 0; }
void vkc_moe_set_idot(int on) {}
int vkc_prewarm(const VkcPrewarm *w) { return 0; }
void vkc_prof_print(void) {}
void vkc_restart_if_lost(const char *engine) {}
int vkc_route(VkcBuf *logits, VkcBuf *bias, VkcBuf *ids, VkcBuf *w, const VkcRoute *p) { return 0; }
int vkc_route_ready(void) { return 0; }
int vkc_situ(VkcBuf *g, VkcBuf *u, VkcBuf *y, const VkcSitu *p) { return 0; }
int vkc_vae(VkcBuf *x, VkcBuf *o, VkcBuf *tab, const VkcVae *p) { return 0; }
