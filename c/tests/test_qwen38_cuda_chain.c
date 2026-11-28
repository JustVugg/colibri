/* COLI_CUDA_CHAIN=1: Qwen3.8's layers as one chain on the card give the oracle's tokens.
 *
 * The tiny FP8 fixture (make qwen38-tiny-fp8-generate: 4 layers, two of them
 * DeltaNet, the PLE layer, QSA with its indexer, hidden 32) runs the real engine on
 * the fake CUDA tier with the whole dense trunk placed and computed by the fake
 * (fake_dense_compute), the chain's ops answered by the fake's host-side table
 * (tests/qwen36_fake_cuda.h, the kernels' arithmetic): once with the chain on, once
 * with a frame that fails mid-run (the state rebuilt on the CPU, the run finishing
 * there), once without the chain. Every run must stay within the oracle's limits
 * (ref.json), the chain runs must have set up and run every layer on the device.
 * Then a refusal of the card's memory on a chain written by hand (q38cc_forward gives
 * the K/V mirrors back), and the promotions' brake (q38cc_braked) on frames written by
 * hand: the fixture has no GGUF, so no host pool and no promotion runs above. */
#define main qwen38_main_unused
#include "../qwen38.c"
#undef main

#ifdef _WIN32
#undef IN
#undef unsetenv
#define unsetenv(name) _putenv_s(name, "")
#undef IN
#endif

#include "qwen36_fake_cuda.h"

#include "../qwen36_tier.c"

static int t_fails;
static void tk(int ok, const char *what) { if (ok) { printf("  ok   %s\n", what); return; } printf("  FAIL %s\n", what); t_fails++; }
/* rows of ggml type t with random codes, a positive f16 scale at each block's start */
static unsigned t_seed = 7;
static unsigned t_rnd(void) { t_seed = t_seed * 1103515245u + 12345u; return t_seed >> 8; }
static uint16_t t_f16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)(((((u >> 23) & 255) - 112) << 10) | ((u >> 13) & 1023)); }
static void t_fill(int t, uint8_t *w, int rows, int cols) {
    const int bb = GQ_TYPES[t].bytes; const size_t nb = (size_t)rows * (cols / GQ_TYPES[t].blck);
    for (size_t k = 0; k < nb * bb; k++) w[k] = (uint8_t)t_rnd();
    for (size_t k = 0; k < nb; k++) { uint16_t h = t_f16(0.004f + (float)(t_rnd() % 1024) / 1024.f * 0.016f); memcpy(w + k * bb, &h, 2); }
}
/* a frame's books as q38cc_dm_books keeps them: its routes, miss of them read from the pool */
struct SrvCtx { uint8_t *pool; size_t st; int ne; };
static const uint8_t *t_srv_where(void *ctx, int k) { const struct SrvCtx *c = ctx; return c->pool + (size_t)(k % c->ne) * c->st; }
static int brake_frame(Q38CChain *b, unsigned routes, unsigned miss) { b->routes += routes; b->pool_reads += miss; return q38cc_braked(b); }

/* ---- Q38_KV_HOSTBANK=0 serve helpers & tests (no host bank, mirror-only K/V, bank_back, prefix store, park) ---- */
static char *hb_slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); char *b = NULL; long len = 0;
    if (f && !fseek(f, 0, SEEK_END) && (len = ftell(f)) >= 0 && !fseek(f, 0, SEEK_SET) && (b = (char *)malloc((size_t)len + 1)))
        len = (long)fread(b, 1, (size_t)len, f);
    if (f) fclose(f);
    if (b) b[len] = 0;
    *n = b ? (size_t)len : 0;
    return b;
}
static void hb_write_tok(const char *path) {
    FILE *f = fopen(path, "wb");
    fputs("{\"version\":\"1.0\",\"added_tokens\":[{\"id\":1,\"content\":\"<|im_start|>\",\"special\":true}],"
          "\"model\":{\"type\":\"BPE\",\"merges\":[],\"vocab\":{\"<|im_start|>\":1", f);
    for (int b = 0; b < 64; b++) {
        if (b == 1) continue;
        if (b > 32) fprintf(f, b == '"' ? ",\"\\\"\":%d" : ",\"%c\":%d", b, b);
        else fprintf(f, ",\"%c%c\":%d", 0xC4, 0x80 + b, b);
    }
    fputs("}}}", f);
    fclose(f);
}
static int hb_serve(const char *in, const char *out, const char *err) {
    char *argv[] = { (char *)"qwen38", (char *)"4", (char *)"8" };
    coli_ps_clear(&g_q38_ps); g_q38_ps_init = 0; g_q38_kv_defer = 0; g_cuda_chain = 0;
    fflush(stdout); fflush(stderr);
    int so = dup(1), se = dup(2), rc = -1;
    if (freopen(in, "rb", stdin) && freopen(out, "wb", stdout) && freopen(err, "wb", stderr)) rc = qwen38_main_unused(3, argv);
    fflush(stdout); fflush(stderr); dup2(so, 1); dup2(se, 2); close(so); close(se);
    qt_shutdown();
    coli_ps_clear(&g_q38_ps); g_q38_ps_init = 0; g_q38_kv_defer = 0;
    return rc;
}
static void hb_submit(FILE *f, const char *id, const char *p, size_t n, int max_tok) {
    fprintf(f, "SUBMIT %s 0 %zu %d 0 1\n", id, n, max_tok); fwrite(p, 1, n, f); fputc('\n', f);
}
static size_t hb_data(const char *t, size_t n, const char *id, char *o, size_t cap) {
    size_t i = 0, w = 0, idn = strlen(id);
    while (i < n) {
        const char *nl = (const char *)memchr(t + i, '\n', n - i);
        size_t len = nl ? (size_t)(nl - (t + i)) + 1 : n - i;
        int body = 0;
        if (!strncmp(t + i, "DATA ", 5) && !strncmp(t + i + 5, id, idn) && t[i + 5 + idn] == ' ' && sscanf(t + i + 6 + idn, "%d", &body) == 1) {
            if (w + (size_t)body <= cap && i + len + (size_t)body <= n) { memcpy(o + w, t + i + len, (size_t)body); w += (size_t)body; }
            len += (size_t)body + 1;
        } else if (!strncmp(t + i, "DATA ", 5) && sscanf(t + i + 5, "%*s %d", &body) == 1) len += (size_t)body + 1;
        i += len;
    }
    return w;
}
static void hb_logits(const char *e, int k, char *o, size_t cap) {
    int r = -1; size_t w = 0; o[0] = 0;
    for (const char *l = e; l && *l; l = strchr(l, '\n'), l = l ? l + 1 : NULL) {
        if (!strncmp(l, "[PREFIX] reusing", 16) || !strncmp(l, "[PREFIX] no reuse", 17)) r++;
        else if (r == k && !strncmp(l, "[LOGITS]", 8)) {
            const char *end = strchr(l, '\n'); size_t len = end ? (size_t)(end - l) + 1 : strlen(l);
            if (w + len < cap) { memcpy(o + w, l, len); w += len; o[w] = 0; }
        }
    }
}
static int hb_hits(const char *e, int *P, int n) {
    int got = 0;
    for (const char *s = e; (s = strstr(s, "[PREFIX] ")); s++) {
        int a, b, c;
        if (sscanf(s, "[PREFIX] %d of %d prompt tokens from the stor%n", &a, &b, &c) == 2 && got < n) P[got++] = a;
    }
    return got;
}
#define HB_OPEN "<|im_start|>"
static size_t hb_cat(char *o, size_t w, const char *s, size_t n) { memcpy(o + w, s, n); return w + n; }
static size_t hb_chat(char *o, const char *sys, const char *q, const char *ans, size_t na, const char *q2) {
    size_t w = 0;
    w = hb_cat(o, w, HB_OPEN, 12); w = hb_cat(o, w, sys, strlen(sys));
    w = hb_cat(o, w, HB_OPEN, 12); w = hb_cat(o, w, q, strlen(q));
    if (ans) {
        w = hb_cat(o, w, HB_OPEN "=\n", 14); w = hb_cat(o, w, ans, na);
        w = hb_cat(o, w, HB_OPEN, 12); w = hb_cat(o, w, q2, strlen(q2));
    }
    return hb_cat(o, w, HB_OPEN "=\n", 14);
}
static void t_hostbank_chain(void) {
    printf(" Q38_KV_HOSTBANK=0 on the chain: mirror-only K/V, bank_back, prefix store, and park\n");
    const char *SYS = "(12+34=46; 7*8=56; 9-3=6; 5*5=25;)", *OTH = "(40-8=32; 6*6=36; 2+9=11; 8/4=2;)";
    const char *Q1 = " 1+1=2; 2+2=4; 3+3=", *Q2 = " 9*9=81; 8*8=64; 7*7=", *Q3 = " 5-1=4; 6-1=5; 7-1=";
    static char p1[512], pb[512], po[512], p2[1024], a[64], got[4][64], lo[4][8192];
    size_t n1 = hb_chat(p1, SYS, Q1, NULL, 0, NULL), nb = hb_chat(pb, SYS, Q2, NULL, 0, NULL), no = hb_chat(po, OTH, Q2, NULL, 0, NULL);
    hb_write_tok("q38hb_tok.json");
    setenv("SNAP", "./qwen38_tiny_fp8", 1);
    setenv("SERVE", "1", 1); setenv("TOK", "q38hb_tok.json", 1); setenv("Q38_MAXT", "256", 1);
    setenv("COLI_CUDA_CHAIN", "1", 1); setenv("COLI_CUDA_CHAIN_ROWS", "8", 1); setenv("COLI_LOOKUP", "0", 1);
    setenv("COLI_PREFIX_LOG", "1", 1); setenv("COLI_LOGIT_DUMP", "1", 1); setenv("COLI_PREFIX_STORE", "0", 1);
    FILE *f = fopen("q38hb_in.bin", "wb"); hb_submit(f, "a1", p1, n1, 6); fclose(f);
    int rc = hb_serve("q38hb_in.bin", "q38hb_out.bin", "q38hb_err.txt");
    size_t tn, en, na;
    char *t = hb_slurp("q38hb_out.bin", &tn), *e;
    na = t ? hb_data(t, tn, "a1", a, sizeof a) : 0; free(t);
    size_t n2 = hb_chat(p2, SYS, Q1, a, na, Q3), gn[4] = {0, 0, 0, 0};
    /* 0: host bank on, a2 alone; 1: no bank, a1 then a2; 2: no bank, a2 with mid-decode frame failure;
     * 3: no bank, a1 parked for a short request s1 (pulls bank back), then a2 unparks */
    for (int k = 0; k < 4; k++) {
        if (k) setenv("Q38_KV_HOSTBANK", "0", 1); else unsetenv("Q38_KV_HOSTBANK");
        if (k == 3) { setenv("COLI_PARK", "1", 1); setenv("COLI_PARK_MIN", "16", 1); }
        else { unsetenv("COLI_PARK"); unsetenv("COLI_PARK_MIN"); }
        f = fopen("q38hb_in.bin", "wb");
        if (k == 1 || k == 3) hb_submit(f, "a1", p1, n1, 6);
        if (k == 3) hb_submit(f, "s1", " 1+2=", 5, 2);
        hb_submit(f, "a2", p2, n2, 6); fclose(f);
        fake_chain_frames = 0; fake_chain_fail_at = k == 2 ? 30 : 0;
        rc |= hb_serve("q38hb_in.bin", "q38hb_out.bin", "q38hb_err.txt");
        fake_chain_fail_at = 0;
        t = hb_slurp("q38hb_out.bin", &tn); e = hb_slurp("q38hb_err.txt", &en);
        gn[k] = t ? hb_data(t, tn, "a2", got[k], sizeof got[k]) : 0;
        if (e) hb_logits(e, k == 1 ? 1 : k == 3 ? 2 : 0, lo[k], sizeof lo[k]);
        if (k == 1) tk(e && strstr(e, "Q38_KV_HOSTBANK=0: the attention layers' K/V rows on the card only") && !strstr(e, "host bank comes back"),
                       "no bank: attention rows stay on the card only, nothing brings the bank back");
        if (k == 2) tk(e && strstr(e, "host bank comes back") && fake_chain_frames >= 30,
                       "a failed frame brings the bank back from the mirror");
        if (k == 3) tk(e && strstr(e, "host bank comes back") && strstr(e, "parked for a") && strstr(e, "conversation is back"),
                       "park with Q38_KV_HOSTBANK=0 pulls the bank back and unparks cleanly");
        free(t); free(e);
    }
    tk(rc == 0 && na > 0 && gn[0] > 0, "the turns answer");
    tk(gn[1] == gn[0] && !memcmp(got[1], got[0], gn[0]) && lo[0][0] && !strcmp(lo[1], lo[0]),
       "no bank, a2 on a1's live rows: identical bytes and top-five logits");
    tk(gn[2] == gn[0] && !memcmp(got[2], got[0], gn[0]),
       "no bank, a frame failing mid-decode: identical bytes");
    tk(gn[3] == gn[0] && !memcmp(got[3], got[0], gn[0]),
       "no bank, park and unpark: identical bytes");
    /* prefix store with Q38_KV_HOSTBANK=0: reads/writes card mirrors directly without bank_back */
    unsetenv("COLI_PARK"); unsetenv("COLI_PARK_MIN");
    setenv("COLI_PREFIX_STORE", "1", 1); setenv("COLI_PREFIX_STORE_BLOCK", "16", 1); setenv("COLI_PREFIX_STORE_MB", "1", 1);
    static char b1[2][64], a2[2][64], plo[2][2][8192];
    size_t nb1[2] = {0, 0}, na2[2] = {0, 0};
    int P[2][8], nh[2] = {0, 0};
    for (int k = 0; k < 2; k++) {
        if (k) setenv("Q38_KV_HOSTBANK", "0", 1); else unsetenv("Q38_KV_HOSTBANK");
        f = fopen("q38hb_in.bin", "wb");
        hb_submit(f, "a1", p1, n1, 6); hb_submit(f, "b1", pb, nb, 6); hb_submit(f, "o1", po, no, 6); hb_submit(f, "a2", p2, n2, 6);
        fclose(f);
        int prc = hb_serve("q38hb_in.bin", "q38hb_out.bin", "q38hb_err.txt");
        t = hb_slurp("q38hb_out.bin", &tn); e = hb_slurp("q38hb_err.txt", &en);
        nb1[k] = t ? hb_data(t, tn, "b1", b1[k], sizeof b1[k]) : 0;
        na2[k] = t ? hb_data(t, tn, "a2", a2[k], sizeof a2[k]) : 0;
        if (e) { hb_logits(e, 1, plo[k][0], sizeof plo[k][0]); hb_logits(e, 3, plo[k][1], sizeof plo[k][1]); nh[k] = hb_hits(e, P[k], 8); }
        if (k == 1) tk(prc == 0 && e && strstr(e, "the attention layers' K/V rows on the card only") && !strstr(e, "host bank comes back"),
                       "no bank + prefix store: session ran on the card's mirrors alone");
        free(t); free(e);
    }
    tk(nh[0] == 2 && nh[1] == 2 && P[1][0] == P[0][0] && P[1][1] == P[0][1],
       "no bank + prefix store: b1 and a2 took the same checkpoints");
    tk(nb1[1] == nb1[0] && na2[1] == na2[0] && nb1[0] > 0 && !memcmp(b1[1], b1[0], nb1[0]) && !memcmp(a2[1], a2[0], na2[0]) &&
       !strcmp(plo[1][0], plo[0][0]) && !strcmp(plo[1][1], plo[0][1]),
       "no bank + prefix store: identical bytes and top-five logits");
    unsetenv("Q38_KV_HOSTBANK"); unsetenv("COLI_PREFIX_STORE"); unsetenv("COLI_PREFIX_STORE_BLOCK"); unsetenv("COLI_PREFIX_STORE_MB");
    unsetenv("SERVE"); unsetenv("TOK"); unsetenv("Q38_MAXT"); unsetenv("COLI_CUDA_CHAIN_ROWS");
    unsetenv("COLI_LOOKUP"); unsetenv("COLI_PREFIX_LOG"); unsetenv("COLI_LOGIT_DUMP");
    remove("q38hb_tok.json"); remove("q38hb_in.bin"); remove("q38hb_out.bin"); remove("q38hb_err.txt");
}

int main(void) {
    setenv("SNAP", "./qwen38_tiny_fp8", 1);
    setenv("OMP_NUM_THREADS", "2", 1);
    setenv("NOSTREAM", "1", 1);
    setenv("USAGE_SAVE", "0", 1);
    setenv("COLI_CUDA", "1", 1);
    setenv("COLI_GPUS", "0", 1);
    setenv("QT_NO_WARMSTART", "1", 1);
    setenv("QT_UPLOAD_SYNC", "1", 1);
    setenv("HEAT_FILE", "", 1);
    setenv("Q38_TRUNK_GPU", "1", 1);
    setenv("Q38_TRUNK_MIN_KB", "0", 1);          /* every dense matrix of the fixture is offered */
    setenv("COLI_PLACE", "auto", 1);
    setenv("CUDA_EXPERT_GB", "0.5", 1);
    setenv("Q38_MTP", "0", 1);                     /* no draft: the run stays plain */
    fake_dense_compute = 1;
    char *argv[] = { (char *)"qwen38", (char *)"1", (char *)"8", (char *)"./qwen38_tiny_fp8/ref.json" };

    printf(" a prompt chunk's rows\n");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    tk(q38cc_rows_env() == 2048, "2048 rows a chunk unset: a 1628-token prompt's pooled experts over the bus once");
    setenv("COLI_CUDA_CHAIN_ROWS", "512", 1);
    tk(q38cc_rows_env() == 512, "COLI_CUDA_CHAIN_ROWS=512 the rows before");
    setenv("COLI_CUDA_CHAIN_ROWS", "0", 1);
    int lo = q38cc_rows_env();
    setenv("COLI_CUDA_CHAIN_ROWS", "99999", 1);
    tk(lo == 1 && q38cc_rows_env() == 8192, "within 1..8192");
    unsetenv("COLI_CUDA_CHAIN_ROWS");

    printf(" the chain on the fake card\n");
    setenv("COLI_CUDA_CHAIN", "1", 1);
    fake_chain_frames = 0; fake_chain_fail_at = 0;
    int rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "engine with every layer on the chain stays within the oracle's limits");
    tk(fake_chain_frames > 8, "the forwards ran through the chain's frames");
    qt_shutdown();

    printf(" a frame that fails mid-run\n");
    fake_chain_frames = 0; fake_chain_fail_at = 30;   /* past the first forward's frames: a decode token's frame fails */
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "the state rebuilt on the CPU, the run within the oracle's limits");
    tk(fake_chain_frames >= 30, "the fault fired");
    fake_chain_fail_at = 0;
    qt_shutdown();

    printf(" the same without the chain\n");
    setenv("COLI_CUDA_CHAIN", "0", 1);
    fake_chain_frames = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "the per-matrix run stays within the oracle's limits");
    tk(fake_chain_frames == 0, "no frame reached the card");
    qt_shutdown();

    printf(" MTP draft rejection with the chain on the fake card\n");
    setenv("SNAP", "./qwen38_tiny_fp8_mtp", 1);
    setenv("Q38_MTP", "1", 1);
    setenv("Q38_MTP_FORCE", "reject", 1);
    argv[3] = (char *)"./qwen38_tiny_fp8_mtp/ref.json";
    setenv("COLI_CUDA_CHAIN", "1", 1);
    fake_chain_frames = 0; fake_chain_fail_at = 0; fake_dn_snapshots = 0; g_q38cc_mtp_rows = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "rejected MTP drafts roll back and remain within the oracle's limits");
    tk(fake_chain_frames > 8, "rejected MTP verification ran through chain frames");
    tk(fake_dn_snapshots > 0, "MTP verification wrote DeltaNet chain snapshots");
    tk(g_q38cc_mtp_rows > 0, "the MTP head's layer ran on the card");
    qt_shutdown();
    printf(" the MTP head on the CPU beside the chain (Q38_MTP_CHAIN=0)\n");
    setenv("Q38_MTP_CHAIN", "0", 1);
    fake_chain_frames = 0; g_q38cc_mtp_rows = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0 && g_q38cc_mtp_rows == 0, "the head on the CPU, the drafts within the oracle's limits");
    unsetenv("Q38_MTP_CHAIN");
    qt_shutdown();
    printf(" a greedy run's verify rows picked on the card\n");
    const size_t size0 = fake_chain_table.size;
    fake_chain_table.size = sizeof fake_chain_table;   /* pick_rows offered */
    setenv("Q38_MTP_FORCE", "accept", 1);
    fake_chain_frames = 0; fake_pick_rows = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0, "the drafts the card picked stand, within the oracle's limits");
    tk(fake_pick_rows > 1, "a verify's rows picked on the card, no logits down");
    qt_shutdown();
    setenv("COLI_CUDA_CHAIN_GREEDY_CARD", "0", 1);
    fake_pick_rows = 0;
    rc = qwen38_main_unused(4, argv);
    tk(rc == 0 && fake_pick_rows == 0, "COLI_CUDA_CHAIN_GREEDY_CARD=0: the logits down, the same tokens");
    unsetenv("COLI_CUDA_CHAIN_GREEDY_CARD");
    fake_chain_table.size = size0;
    unsetenv("Q38_MTP_FORCE");
    setenv("Q38_MTP", "0", 1);
    qt_shutdown();

    printf(" a refusal of the card's memory gives the K/V mirrors back\n");
    {   /* a chain written by hand: three layers, the middle one DeltaNet, and the MTP head's slot, the
         * mirrors in float16; the card's room (fake_chain_dev_cap) for one attention layer's mirrors and
         * half of the next, then for every mirror but not a row's scratch */
        static Model rm; static Q38CChain rc;
        static uint8_t att[3] = {1, 0, 1};
        static CcBuf *kc[4], *vc[4], *ik[4], *pk[4]; static int kvv[4], pkv[4];
        rm.c.layers = 3; rm.c.is_attn = att; rm.c.kv_heads = 2; rm.c.head_dim = 8; rm.c.idx_dim = 4; rm.c.idx_ratio = 4;
        rm.c.hc_width = 64; rm.kv_cap = 32; rm.cchain = &rc;
        rc.kc = kc; rc.vc = vc; rc.ik = ik; rc.pk = pk; rc.kv_valid = kvv; rc.pk_valid = pkv;
        rc.ok = 1; rc.mtp_on = 1; rc.kvh = 1;
        const size_t lay = 2 * (2 * 8 * 32 * 2) + 4 * 32 * 4 + 4 * (32 / 4 + 1) * 4;   /* kc and vc in halves, ik, pk */
        const int chain0 = g_cuda_chain; g_cuda_chain = 1;
        const size_t b0 = fake_chain_dev_bytes;
        int none = 1;
        fake_chain_dev_cap = b0 + lay + lay / 2;
        int r1 = q38cc_forward(&rm, NULL, 1, 0, 1, NULL, 0, NULL, NULL);
        for (int i = 0; i < 4; i++) none = none && !kc[i] && !vc[i] && !ik[i] && !pk[i];
        tk(r1 == 0 && rc.failed && rc.cap == 0, "the second layer's mirrors refused: the per-matrix path");
        tk(none && fake_chain_dev_bytes == b0, "the first layer's mirrors and the second's half given back");
        rc.failed = 0;
        fake_chain_dev_cap = b0 + 3 * lay + 16;   /* every mirror, not a row's 256-byte streams */
        int r2 = q38cc_forward(&rm, NULL, 1, 0, 1, NULL, 0, NULL, NULL);
        none = 1;
        for (int i = 0; i < 4; i++) none = none && !kc[i] && !vc[i] && !ik[i] && !pk[i];
        tk(r2 == 0 && rc.failed && none && fake_chain_dev_bytes == b0, "the scratch refused: every mirror given back");
        fake_chain_dev_cap = 0;
        tk(q38cc_forward(&rm, NULL, 1, 0, 1, NULL, 0, NULL, NULL) == 0 && fake_chain_dev_bytes == b0,
           "the chain stays off: a later forward takes nothing from the card");
        /* a growth to 64 positions with room for the first layer's new mirrors only: the last
         * layer's old ones, which dev kept, go too */
        const size_t lay64 = 2 * (2 * 8 * 64 * 2) + 4 * 64 * 4 + 4 * (64 / 4 + 1) * 4;
        int placed = q38cc_mirror(&rc, &rm) && rc.cap == 32 && fake_chain_dev_bytes == b0 + 3 * lay;
        rm.kv_cap = 64; fake_chain_dev_cap = b0 + 2 * lay + lay64;
        int r4 = q38cc_mirror(&rc, &rm);
        none = 1;
        for (int i = 0; i < 4; i++) none = none && !kc[i] && !vc[i] && !ik[i] && !pk[i];
        tk(placed && r4 == 0 && rc.cap == 0 && none && fake_chain_dev_bytes == b0, "a refused growth leaves no mirror on the card");
        fake_chain_dev_cap = 0; rm.kv_cap = 32;
        g_cuda_chain = chain0;
    }

    printf(" the promotions' brake\n");
    unsetenv("COLI_CUDA_CHAIN_PROMOTE_HITS");
    tk(q38cc_promote_hits() == Q38CC_PROMO_HITS, "unset: the default threshold");
    setenv("COLI_CUDA_CHAIN_PROMOTE_HITS", "150", 1);
    int h_hi = q38cc_promote_hits();
    setenv("COLI_CUDA_CHAIN_PROMOTE_HITS", "-3", 1);
    tk(h_hi == 100 && q38cc_promote_hits() == 0, "the threshold clamped to 0-100");
    unsetenv("COLI_CUDA_CHAIN_PROMOTE_HITS");
    static Q38CChain b0;
    Q38CChain b = b0; b.promo_hits = 90;
    tk(brake_frame(&b, 0, 0) == 0, "no routes yet: no brake");
    tk(brake_frame(&b, 1000, 100) == 1, "90 % of the routes on the card: the frame promotes nothing");
    tk(brake_frame(&b, 1000, 300) == 0, "the window at 80 %: promotions again");
    tk(brake_frame(&b, 100000, 2000) == 1, "a prompt chunk weighs its rows: 97.6 % over the window");
    tk(b.pr_braked == 2, "the braked frames counted");
    b = b0; b.promo_hits = 90;
    tk(brake_frame(&b, 1000, 101) == 0, "just under the threshold: no brake");
    b = b0; b.promo_hits = 90;
    int held = 0;
    brake_frame(&b, 100000, 100000);   /* a frame that found nothing on the card */
    for (int f = 1; f < Q38CC_PROMO_WIN; f++) held += brake_frame(&b, 1000, 0);
    tk(held == 0, "a frame of misses holds the window while it is in it");
    tk(brake_frame(&b, 1000, 0) == 1, "past the window it is forgotten");
    b = b0; b.promo_hits = 0;
    tk(brake_frame(&b, 1000, 0) == 0 && b.pr_braked == 0, "COLI_CUDA_CHAIN_PROMOTE_HITS=0: never");

    printf(" a prompt chunk's pooled slots on the CPU, by expert\n");
    unsetenv("COLI_CUDA_CHAIN_POOL_CPU_ROWS");
    tk(q38cc_pc_rows() == Q38CC_PC_ROWS, "unset: a prompt of up to Q38CC_PC_ROWS rows computes its pooled experts on the CPU");
    {   /* five experts as the host pool holds them (gate, up, down at 0, PAD(gate), twice that),
         * IQ2_S's eight-row kernel for gate and up, Q2_0's row kernel for down; 23 slots, expert 0
         * with 9 of them (past GQ_FUSED_ROWS: one unpack for all its rows) */
        enum { H = 512, I = 256, NE = 5, NS = 23 };
        const int tg = GQ_IQ2_S, td = GQ_Q2_0;
        const int64_t rg = gq_row_bytes(tg, H), rd = gq_row_bytes(td, I);
        const size_t pg = Q38CC_PAD(rg * I), st = 2 * pg + Q38CC_PAD(rd * H);
        uint8_t *pool = (uint8_t *)calloc(NE, st);
        for (int e = 0; e < NE && pool; e++) {
            t_fill(tg, pool + e * st, I, H); t_fill(tg, pool + e * st + pg, I, H); t_fill(td, pool + e * st + 2 * pg, H, I);
        }
        int ex[NS], cnt[NE + 1] = {0}, o[NE + 1], pos[NS], ng = 0;
        for (int q = 0; q < NS; q++) ex[q] = q < 9 ? 0 : q == 9 ? 1 : 2 + q % 3;
        float *x = falloc(NS * H), *xg = falloc(NS * H), *gu = falloc(NS * 2 * I), *hh = falloc(NS * I);
        float *dn1 = falloc(NS * H), *dn2 = falloc(NS * H);
        for (int k = 0; k < NS * H; k++) x[k] = (float)(t_rnd() % 2001) / 1000.f - 1.f;
        const uint8_t *gp[NS], *gg[NE]; const float *xp[NS];
        for (int q = 0; q < NS; q++) { gp[q] = pool + ex[q] * st; xp[q] = x + (size_t)q * H; cnt[ex[q] + 1]++; }
        int ok1 = pool && q38cc_pool_pairs(gp, xp, NS, H, I, tg, td, gu, hh, dn1);
        for (int e = 0; e < NE; e++) { if (cnt[e + 1]) { o[ng] = cnt[e]; gg[ng++] = pool + e * st; } cnt[e + 1] += cnt[e]; }
        o[ng] = NS;
        for (int q = 0; q < NS; q++) { pos[q] = cnt[ex[q]]++; memcpy(xg + (size_t)pos[q] * H, xp[q], H * sizeof(float)); }
        gq_act ax[NE], ah[NE]; memset(ax, 0, sizeof ax); memset(ah, 0, sizeof ah);
        int ok2 = pool && q38cc_pool_groups(gg, o, ng, xg, H, I, tg, td, gu, hh, dn2, ax, ah);
        int same = 1; double worst = 0;
        for (int q = 0; q < NS; q++) {
            double n2 = 0, d2 = 0;
            for (int d = 0; d < H; d++) {
                const float a = dn1[(size_t)q * H + d], b = dn2[(size_t)pos[q] * H + d];
                n2 += (double)a * a; d2 += (double)(a - b) * (a - b);
                if (ex[q] && a != b) same = 0;
            }
            if (n2 > 0 && sqrt(d2 / n2) > worst) worst = sqrt(d2 / n2);
        }
        tk(ok1 && ok2 && ng == NE, "the grouped kernel ran over every expert");
        tk(same, "an expert of up to four rows: each slot the decode step's bits");
        printf("       the nine-row expert against the decode step's kernel: %.2e of the row's norm\n", worst);
        tk(worst < 1e-3, "an expert of more rows: the unpack's arithmetic, within 1e-3 of the row's norm");
        for (int e = 0; e < NE; e++) { gq_act_free(&ax[e]); gq_act_free(&ah[e]); }
        free(pool); free(x); free(xg); free(gu); free(hh); free(dn1); free(dn2);
    }

    printf(" a decode step's pooled slots on the server's threads\n");
    {   /* six experts as the pool holds them, three of them pooled (res 2 and 3), routes of eight
         * slots a row with a slot off the table (-1); each job's rows against q38cc_dm_serve's: the
         * slots through q38cc_pool_pairs, a row's added in rank order from zero */
        enum { H = 512, I = 256, NE = 6, K = 8, L = 3, R = 5 };
        const int tg = GQ_IQ2_S, td = GQ_Q2_0;
        const int64_t rg = gq_row_bytes(tg, H), rd = gq_row_bytes(td, I);
        const size_t pg = Q38CC_PAD(rg * I), st = 2 * pg + Q38CC_PAD(rd * H);
        uint8_t *pool = (uint8_t *)calloc(NE, st);
        for (int e = 0; e < NE && pool; e++) {
            t_fill(tg, pool + e * st, I, H); t_fill(tg, pool + e * st + pg, I, H); t_fill(td, pool + e * st + 2 * pg, H, I);
        }
        struct SrvCtx sc = {pool, st, NE};
        uint8_t res[L * NE];
        for (int k = 0; k < L * NE; k++) res[k] = (uint8_t)(k % NE < 2 ? 1 : k % NE == 5 ? 3 : 2);
        int ids[L][R * K]; float w[L][R * K];
        float *x = falloc(R * H), *out = falloc(R * H), *want = falloc(R * H);
        for (int k = 0; k < R * H; k++) x[k] = (float)(t_rnd() % 2001) / 1000.f - 1.f;
        for (int i = 0; i < L; i++) for (int a = 0; a < R * K; a++) {
            ids[i][a] = a % 7 == 6 ? -1 : (int)(t_rnd() % NE); w[i][a] = (float)(t_rnd() % 1000) / 1000.f;
        }
        for (int nt = 1; nt <= 4; nt += 3) {
            Q38CCSrv *sv = pool ? q38cc_srv_start(nt, H, I, K, NE, t_srv_where, &sc) : NULL;
            tk(sv && sv->started == nt, nt == 1 ? "the server: one thread up" : "the server: four threads up");
            if (!sv) break;
            volatile unsigned dfl = 0, hfl = 0;
            int same = 1, slots = 0; unsigned v = 0;
            q38cc_srv_open(sv, &dfl, &hfl, x, out);
            for (int rep = 0; rep < 2; rep++) for (int i = 0; i < L; i++) {
                const int n = rep ? R : 1;   /* a decode step's row, a verify's five */
                q38cc_srv_post(sv, i, n, ++v, tg, td, ids[i], w[i], res + i * NE, 0);
                /* q38cc_dm_serve's arithmetic for the same slots */
                const uint8_t *gp[R * K]; const float *xp[R * K]; int pa[R * K], np = 0;
                for (int a = 0; a < n * K; a++) {
                    const int e = ids[i][a];
                    if (e < 0 || res[i * NE + e] < 2) continue;
                    gp[np] = pool + e * st; xp[np] = x + (size_t)(a / K) * H; pa[np++] = a;
                }
                float *gu = falloc(R * K * 2 * I), *hh = falloc(R * K * I), *dn = falloc(R * K * H);
                memset(want, 0, (size_t)R * H * sizeof(float));
                if (!np || q38cc_pool_pairs(gp, xp, np, H, I, tg, td, gu, hh, dn))
                    for (int p = 0; p < np; p++) {
                        float *ys = want + (size_t)(pa[p] / K) * H; const float *o = dn + (size_t)p * H, wv = w[i][pa[p]];
                        for (int d = 0; d < H; d++) ys[d] += wv * o[d];
                    }
                else same = 0;
                free(gu); free(hh); free(dn);
                slots += np;
                dfl = v;   /* the device's routes */
                for (long spin = 0; hfl < v && spin < 2000000000L; spin++) q38cc_relax();
                if (hfl != v || memcmp(out, want, (size_t)n * H * sizeof(float))) {
                    if (same) {
                        double md = 0; int at = -1;
                        for (int k = 0; k < n * H; k++) if (fabs((double)out[k] - want[k]) > md) { md = fabs((double)out[k] - want[k]); at = k; }
                        printf("       layer %d rows %d: %d slots, word %u of %u, |d| %.3g at %d (%g against %g)\n", i, n, np, hfl, v, md, at,
                               at >= 0 ? out[at] : 0.f, at >= 0 ? want[at] : 0.f);
                    }
                    same = 0;
                }
            }
            tk(same, "each job's rows: q38cc_dm_serve's bits, decode and verify rows");
            tk(sv->groups < sv->slots, "a verify's slots of one expert went through its matrices together");
            int cl = q38cc_srv_close(sv, 1, v);
            if (!(cl && sv->jobs == 2 * L && (int)sv->slots == slots)) printf("       closed %d, jobs %llu, slots %llu of %d\n", cl, sv->jobs, sv->slots, slots);
            tk(cl && sv->jobs == 2 * L && (int)sv->slots == slots, "the forward closed, its jobs and slots in the books");
            q38cc_srv_open(sv, &dfl, &hfl, x, out);
            q38cc_srv_post(sv, 0, 1, ++v, tg, td, ids[0], w[0], res + 0 * NE, 0);
            q38cc_srv_post(sv, 1, 1, ++v, tg, td, ids[1], w[1], res + 1 * NE, 0);
            tk(q38cc_srv_close(sv, 0, v) && hfl == v, "a failed frame: the jobs skipped, the host's word past them");
            q38cc_srv_open(sv, &dfl, &hfl, x, out);
            q38cc_srv_post(sv, 2, 1, ++v, tg, td, ids[2], w[2], res + 2 * NE, 0);
            dfl = v;
            for (long spin = 0; hfl < v && spin < 2000000000L; spin++) q38cc_relax();
            tk(q38cc_srv_close(sv, 1, v) && hfl == v, "and the next forward served");
            /* a job the device does not wait for (q38cc_dm_skips): without a pooled slot (experts 0
             * and 1 are the card's, -1 off the table) it writes no rows and no word, a later job's
             * rows may be there; with one it is served as before */
            int idz[K]; float wz[K];
            for (int a = 0; a < K; a++) { idz[a] = a % 3 == 2 ? -1 : a % 2; wz[a] = 0.5f; }
            for (int k = 0; k < R * H; k++) out[k] = 7.f;
            const unsigned long long sk0 = sv->skips, jb0 = sv->jobs; const unsigned h0 = hfl;
            q38cc_srv_open(sv, &dfl, &hfl, x, out);
            q38cc_srv_post(sv, 0, 1, ++v, tg, td, idz, wz, res + 0 * NE, 1);
            dfl = v;
            int cl3 = q38cc_srv_close(sv, 1, v), kept = 1;
            for (int k = 0; k < R * H; k++) if (out[k] != 7.f) kept = 0;
            tk(cl3 && hfl == h0 && kept && sv->skips == sk0 + 1 && sv->jobs == jb0, "a job without a pooled slot the device went on from: no rows, no word");
            int np2 = 0;
            for (int a = 0; a < K; a++) if (ids[2][a] >= 0 && res[2 * NE + ids[2][a]] >= 2) np2++;
            q38cc_srv_open(sv, &dfl, &hfl, x, out);
            q38cc_srv_post(sv, 2, 1, ++v, tg, td, ids[2], w[2], res + 2 * NE, 1);
            dfl = v;
            for (long spin = 0; hfl < v && spin < 2000000000L; spin++) q38cc_relax();
            tk(np2 > 0 && q38cc_srv_close(sv, 1, v) && hfl == v && sv->skips == sk0 + 1 && sv->jobs == jb0 + 1,
               "one with pooled slots: served, its word written");
            q38cc_srv_stop(sv);
        }
        free(pool); free(x); free(out); free(want);
    }

    printf(" a decode step's pooled experts: the CPU's or the bus's, measured (q38cc_pd_*)\n");
    {   /* steps of one row at a time each path takes: the paths by turns in blocks of Q38CC_PD_BLK,
         * the faster once both have Q38CC_PD_N, the bus only past the margin, a new round after
         * Q38CC_PD_EVERY steps; q38cc_pc_step follows the forward's path */
        static const double ms[4][2] = {{10.0, 11.0}, {11.0, 10.0}, {10.0, 9.9}, {10.0, 9.0}};
        static const int want[4] = {0, 1, 0, 1};
        int32_t pof = 0; CcBuf *tabd = (CcBuf *)&pof;
        for (int c = 0; c < 4; c++) {
            Q38CChain *ch = (Q38CChain *)calloc(1, sizeof *ch);
            if (!ch) { tk(0, "the chain's struct"); break; }
            ch->pool_of = &pof; ch->pool_cpu = 1; ch->dm_tabd = tabd;
            int turns = 1, steps = 0, follows = 1;
            while (!ch->pd_dec && steps < 1000) {
                const int k = steps, pd = q38cc_pd_begin(ch, 1);
                if (pd != (k / Q38CC_PD_BLK) % 2) turns = 0;
                if (q38cc_pc_step(ch, 1) != !pd) follows = 0;
                q38cc_pd_end(ch, 1, pd, ms[c][pd] / 1e3);
                steps++;
            }
            tk(turns && follows, "the paths by turns, the decode table only on the CPU's");
            tk(ch->pd_dec && ch->pd_bus == want[c] && steps == 2 * Q38CC_PD_N,   /* Q38CC_PD_N a multiple of Q38CC_PD_BLK: the bus's last at step 2 N */
               c == 0 ? "the CPU faster: the CPU's" : c == 1 ? "the bus faster: the bus's" : c == 2 ? "the bus 1 % faster: still the CPU's" : "the bus 10 % faster: the bus's");
            if (c == 3) {
                int same = 1;
                while (ch->pd_k < ch->pd_next) { const int pd = q38cc_pd_begin(ch, 1); if (pd != 1) same = 0; q38cc_pd_end(ch, 1, pd, 0.01); }
                const int pd = q38cc_pd_begin(ch, 1);
                tk(same && !ch->pd_dec && pd == 0 && ch->pd_n[0][1] == 0, "the decided path until the next round, which measures again");
                q38cc_pd_end(ch, 1, pd, 0.01);
                tk(q38cc_pd_begin(ch, Q38CC_DM_ROWS + 1) < 0 && !ch->pd_now, "a prompt's rows: not measured, the CPU's");
                ch->pd_mode = 1;
                tk(q38cc_pd_begin(ch, 1) < 0, "COLI_CUDA_CHAIN_POOL_READ=0: not measured");
            }
            free(ch);
        }
    }

    printf(" the MTP head's experts in Q2_0 for the card (q38cc_q2_0_block)\n");
    {   /* blocks of weights as gq_blk_q2_0 decodes them back: within the 2-bit grid's error, which
         * on Gaussian weights is about 0.41 of their RMS; zeros stay zeros, a flat block is exact on
         * either sign (the grid's 2 or its -1) */
        float x[64], y[64]; uint8_t b[18];
        double err = 0, mag = 0, worst = 0;
        for (int t = 0; t < 400; t++) {
            const float sc = 0.001f + (float)(t_rnd() % 1000) / 1000.f * 0.05f, skew = (t & 1) ? 1.f : -1.f;
            double e = 0, m = 0;
            for (int j = 0; j < 64; j++) {
                float g = 0.f;
                for (int k = 0; k < 6; k++) g += (float)(t_rnd() % 10000) / 10000.f - 0.5f;
                x[j] = sc * g + (j == t % 64 ? skew * 3.f * sc : 0.f);   /* one weight well out on one side */
            }
            q38cc_q2_0_block(x, b);
            if (gq_dequant_row(GQ_Q2_0, b, y, 64)) { worst = 1e9; break; }
            for (int j = 0; j < 64; j++) { e += (double)(x[j] - y[j]) * (x[j] - y[j]); m += (double)x[j] * x[j]; }
            err += e; mag += m;
            if (e / m > worst) worst = e / m;
        }
        tk(sqrt(err / mag) < 0.45 && sqrt(worst) < 0.6, "random blocks within the grid's error");
        for (int j = 0; j < 64; j++) x[j] = 0.f;
        q38cc_q2_0_block(x, b);
        int zero = !gq_dequant_row(GQ_Q2_0, b, y, 64);
        for (int j = 0; j < 64; j++) zero = zero && y[j] == 0.f;
        tk(zero, "a block of zeros decodes to zeros");
        int flat = 1;
        for (int s = -1; s <= 1; s += 2) {
            for (int j = 0; j < 64; j++) x[j] = s * 0.0123f;
            q38cc_q2_0_block(x, b);
            flat = flat && !gq_dequant_row(GQ_Q2_0, b, y, 64);
            for (int j = 0; j < 64; j++) flat = flat && fabsf(y[j] - x[j]) <= 1e-3f * 0.0123f;
        }
        tk(flat, "a flat block, positive or negative, decodes to itself");
    }

    printf(" a prompt chunk's staging: the layers it runs in the frame\n");
    {   /* four layers of four experts, experts 0 to 2 of each in the host pool, layers 1 and 3 able
         * to miss (dm_part: a chunk takes the host's route there, which waits for no copy and starts
         * none): their pooled experts get no places and no copies, so the copies go from one framed
         * layer to the next (#2764) */
        enum { L = 4, E = 4, H = 64, INTER = 64 };   /* not IN: windef.h defines IN as an empty macro on MinGW */
        const size_t sz0 = fake_chain_table.size;
        fake_chain_table.size = sizeof fake_chain_table;   /* the staging's device addresses */
        fcc_init(0);
        Model mm; memset(&mm, 0, sizeof mm);
        mm.c.layers = L; mm.c.experts = E; mm.c.hidden = H; mm.c.inter = INTER;
        int gtg[L], gtd[L];
        for (int i = 0; i < L; i++) gtg[i] = gtd[i] = GQ_Q8_0;
        const int on0 = G.on, nl0 = G.nl, wf0 = G.wfmt; int *gtg0 = G_gtg, *gtd0 = G_gtd;
        G.on = 1; G.nl = L; G.wfmt = QT_GGUF; G_gtg = gtg; G_gtd = gtd;
        Q38CChain cc; memset(&cc, 0, sizeof cc);
        int64_t gb = 0, db = 0;
        const int typed = q38cc_pool_types(&mm, 0, &gb, &db);
        const size_t st = 2 * Q38CC_PAD(gb) + Q38CC_PAD(db);
        CcBuf *pool_b[1] = {cc_buf((size_t)L * E * st, CC_DOWN)};
        cc.pool_buf = pool_b; cc.pool_nb = 1; cc.pool_per = L * E; cc.pool_stride = st;
        cc.pool_of = (int32_t *)malloc((size_t)L * E * sizeof(int32_t)); cc.dm_host = (CcExpert *)calloc((size_t)L * E, sizeof(CcExpert));
        cc.dm_res = (uint8_t *)calloc((size_t)L * E, 1); cc.dm_part = (int *)calloc(L, sizeof(int));
        for (int j = 0; j < L * E; j++) { const int pooled = j % E < 3; cc.pool_of[j] = pooled ? j : -1; cc.dm_res[j] = pooled ? 2 : 1; }
        cc.dm_part[1] = cc.dm_part[3] = 1;
        cc.dm_stage = cc_buf(3 * st, CC_DEV); cc.dm_stage_size = 3 * st; cc.dm_stage_cap = 3;
        const int ok = typed && pool_b[0] && cc.dm_stage && q38cc_stage_table(&cc, &mm);
        tk(ok && cc.dm_frn[0] > 0 && cc.dm_frn[2] > 0, "the framed layers' pooled experts have their copies");
        tk(ok && cc.dm_frn[1] == 0 && cc.dm_frn[3] == 0, "a layer that can miss: no places, no copies");
        int kept = ok;
        for (int i = 1; i < L && kept; i += 2)
            for (int e = 0; e < E; e++) kept = kept && !memcmp(&cc.dm_hostb[i * E + e], &cc.dm_host[i * E + e], sizeof(CcExpert));
        tk(kept, "its entries in the chunk's table the same as the decode's");
        free(cc.pool_of); free(cc.dm_host); free(cc.dm_res); free(cc.dm_part);
        free(cc.dm_hostb); free(cc.dm_fro); free(cc.dm_frn); free(cc.dm_fr); free(cc.dm_iv);
        cc_free(cc.dm_tabb); cc_free(cc.dm_stage); cc_free(pool_b[0]);
        G.on = on0; G.nl = nl0; G.wfmt = wf0; G_gtg = gtg0; G_gtd = gtd0;
        fake_chain_table.size = sz0;
    }

    t_hostbank_chain();
    printf(" the trunk on the card only (Q38_TRUNK_HOST_KEEP)\n");
    {
        unsetenv("Q38_TRUNK_HOST_KEEP");
        tk(!q38_trunk_host_keep(), "Q38_TRUNK_HOST_KEEP unset: defaults to 0 (card-only)");
        setenv("Q38_TRUNK_HOST_KEEP", "1", 1);
        tk(q38_trunk_host_keep(), "Q38_TRUNK_HOST_KEEP=1: keeps host int8 trunk rows");
        unsetenv("Q38_TRUNK_HOST_KEEP");

        /* Full-model logits: card-only (default) vs host-kept (Q38_TRUNK_HOST_KEEP=1) must be bit-identical */
        setenv("SNAP", "./qwen38_tiny_fp8", 1);
        setenv("COLI_CUDA_CHAIN", "1", 1);
        setenv("Q38_MTP", "0", 1);
        int ids[4] = {1, 3, 4, 5};
        float *lo_keep = NULL, *lo_card = NULL;
        int V = 0;
        for (int k = 0; k < 2; k++) {
            setenv("Q38_TRUNK_HOST_KEEP", k ? "0" : "1", 1);
            Model m; model_init(&m, "./qwen38_tiny_fp8", 8, 8);
            q38_tier_start(&m, 8);
            q38_trunk_cpu_int8(&m);
            int up = q38cc_setup(&m, 1) != NULL;
            g_cuda_chain = up ? 1 : 0;
            if (g_cuda_chain && !q38_trunk_host_keep()) q38_trunk_card_only(&m, 1);
            int placed = 0, gone = 0, kept = 0;
            for (int i = 0; i < g_trunk_n; i++) {
                Q38Weight *w = g_trunk[i].w;
                if (!w->gpu || !w->src) continue;
                placed++;
                if (w->q8_gone && !w->q8 && !w->q8sc) gone++;
                if (!w->q8_gone && w->q8 && w->q8sc) kept++;
            }
            if (!k) tk(up && placed > 0 && kept == placed && gone == 0, "Q38_TRUNK_HOST_KEEP=1: every placed trunk matrix keeps its host int8 rows");
            else    tk(up && placed > 0 && gone == placed && kept == 0, "Q38_TRUNK_HOST_KEEP=0: every placed trunk matrix drops its host int8 rows");
            m.max_t = 16; ensure_kv(&m);
            V = m.c.vocab;
            float *lo = step(&m, ids, 4, 0);
            if (!k) lo_keep = lo; else lo_card = lo;
            g_cuda_chain = 0;
            cc_shutdown();
            qt_shutdown();
            q38_model_free(&m);
        }
        unsetenv("Q38_TRUNK_HOST_KEEP");
        tk(lo_keep && lo_card && !memcmp(lo_keep, lo_card, (size_t)V * sizeof(float)),
           "full-model logits with card-only trunk are bit-identical to host-kept trunk");
        free(lo_keep); free(lo_card);

        /* Direct matrix checks: resident_weight_bytes drop, 64-row batched GEMV, lost-device reload, q38cc_t reload */
        Model m; model_init(&m, "./qwen38_tiny_fp8", 8, 8);
        q38_tier_start(&m, 8);
        q38_trunk_cpu_int8(&m);
        Q38Weight *w = NULL, *w2 = NULL;
        for (int i = 0; i < g_trunk_n; i++) {
            if (g_trunk[i].w->gpu && g_trunk[i].w->q8 && g_trunk[i].w->src) {
                if (!w) w = g_trunk[i].w; else if (!w2) { w2 = g_trunk[i].w; break; }
            }
        }
        if (w && w2) {
            int O = w->rows, I = w->cols;
            int8_t *q0 = (int8_t *)malloc((size_t)O * I);
            float *s0 = falloc(O), *x = falloc(3 * I), *y = falloc(3 * O), *yc = falloc(3 * O);
            float *x130 = falloc(130 * I), *y130 = falloc(130 * O), *yc130 = falloc(130 * O);
            memcpy(q0, w->q8, (size_t)O * I); memcpy(s0, w->q8sc, (size_t)O * sizeof(float));
            for (int k = 0; k < 3 * I; k++) x[k] = sinf(0.37f * k);
            for (int k = 0; k < 130 * I; k++) x130[k] = cosf(0.11f * k);
            q38_weight_matmul(yc, x, w, 3, I, O);
            q38_weight_matmul(yc130, x130, w, 130, I, O);

            size_t held = q38_trunk_card_only(&m, 0);
            uint64_t before = m.resident_weight_bytes;
            size_t freed = q38_trunk_card_only(&m, 1);
            tk(held > 0 && freed == held && !w->q8 && w->q8_gone && m.resident_weight_bytes == before - held,
               "q38_trunk_card_only releases host int8 rows and updates resident_weight_bytes");

            q38_weight_matmul(y, x, w, 3, I, O);
            double err = 0; for (int k = 0; k < 3 * O; k++) err = fmax(err, fabs(y[k] - yc[k]));
            tk(w->q8_gone && err < 0.05, "3 rows on per-matrix path: card batched GEMV, nothing read back");

            fake_matmul_rows = 0;
            q38_weight_matmul(y130, x130, w, 130, I, O);
            err = 0; for (int k = 0; k < 130 * O; k++) err = fmax(err, fabs(y130[k] - yc130[k]));
            tk(w->q8_gone && err < 0.05 && fake_matmul_rows > 0 && fake_matmul_rows <= 64,
               "130 rows: card batched GEMV runs in pieces of at most 64 rows without reloading");

            fake_matmul_fail = 1;
            q38_weight_matmul(y, x, w, 3, I, O);
            fake_matmul_fail = 0;
            tk(w->q8 && !w->q8_gone && !memcmp(w->q8, q0, (size_t)O * I) && !memcmp(w->q8sc, s0, (size_t)O * sizeof(float)) &&
               !memcmp(y, yc, (size_t)3 * O * sizeof(float)),
               "lost device: reloads from checkpoint with bit-identical int8 rows and CPU output");

            /* q38cc_t with tier handle off reloads a q8_gone weight instead of failing */
            Q38CChain dummy; memset(&dummy, 0, sizeof dummy); dummy.dev = 0;
            w2->gpu = 0;
            ColiCudaTensor *ct = q38cc_t(&dummy, w2);
            tk(ct != NULL && w2->q8 && !w2->q8_gone, "q38cc_t reloads a card-only weight when its tier handle is off");
            if (ct) { coli_cuda_tensor_free(ct); w2->cc = NULL; }

            free(q0); free(s0); free(x); free(y); free(yc); free(x130); free(y130); free(yc130);
        } else {
            tk(0, "at least two placed trunk matrices found");
        }
        qt_shutdown();
        q38_model_free(&m);
    }

    if (t_fails) { printf("test_qwen38_cuda_chain: %d failure(s)\n", t_fails); return 1; }
    printf("OK test_qwen38_cuda_chain: Qwen3.8's chain on the card gives the oracle's tokens\n");
    return 0;
}
