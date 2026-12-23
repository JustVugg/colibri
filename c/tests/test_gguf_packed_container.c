/* #3377: the colibri container (colibri.layout expert-packed-v1) is untrusted input like any
 * GGUF. Its expert types must be ones a file holds (not the engine's own interleaved forms,
 * 64.., nor F8_E4M3, 44), its packed tensor I8 with exactly stride * experts bytes, and its sizes
 * must not wrap. Checked on gguf.h's shared helpers, then on whole containers through both
 * readers, st_gguf.h's (st_init_gguf) and qwen36's (gguf_map_experts): the valid container is
 * read, each change of one field is refused. Fixtures are written in the current directory and
 * removed. */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>

/* the readers refuse with exit(1) (coli_load_fail, gguf_map_experts): back to the test instead */
static jmp_buf refused_at;
static int hooked;
__attribute__((noreturn)) void test_exit(int code);
void test_exit(int code) { if (hooked) longjmp(refused_at, 1); exit(code); }
#define exit(code) test_exit(code)
#define ST_GGUF
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#undef exit

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

enum { E = 4, H = 64, I = 32, STRIDE = 8192 };   /* H != I: a matrix's rows and columns cannot swap unseen */
#define DIR_NAME "tmp_gguf_packed_container"
#define GGUF_PATH DIR_NAME "/model.gguf"

static int helpers(void) {
    /* the engine's own ids are never a file's */
    for (int t = GQ_Q2_0_R16; t < GQ_R16_END; t++) CHECK(!gguf_file_type_ok(t));
    CHECK(!gguf_file_type_ok(GQ_F8_E4M3) && !gguf_file_type_ok(GQ_TYPE_MAX) && !gguf_file_type_ok(-1));
    CHECK(gguf_file_type_ok(GQ_Q8_0) && gguf_file_type_ok(GQ_Q4_K) && gguf_file_type_ok(GQ_MXFP8) && gguf_file_type_ok(GQ_I8));
    /* the packed tensor: I8, [stride, experts], stride * experts bytes */
    gguf_tensor t = { .type = GQ_I8, .n_dims = 2, .ne = { STRIDE, E, 1, 1 }, .nbytes = (int64_t)STRIDE * E };
    CHECK(gguf_packed_tensor_ok(&t, STRIDE));
    CHECK(!gguf_packed_tensor_ok(&t, STRIDE / 2));
    t.type = GQ_Q4_0; t.nbytes = STRIDE / 32 * 18 * E;   /* what gguf.h makes of a Q4_0 tensor */
    CHECK(!gguf_packed_tensor_ok(&t, STRIDE));
    t.type = GQ_I8; t.nbytes = (int64_t)STRIDE * E - 1;
    CHECK(!gguf_packed_tensor_ok(&t, STRIDE));
    /* a matrix: Q8_0 rows of 64 are 68 bytes */
    CHECK(gguf_packed_matrix_ok(GQ_Q8_0, H, I, 68 * I, STRIDE));
    CHECK(!gguf_packed_matrix_ok(GQ_Q8_0, H, I, 68 * I, 68 * I - 1));       /* past what the slot has left */
    CHECK(!gguf_packed_matrix_ok(GQ_Q8_0_R16, H, I, 68 * I, STRIDE));       /* same bytes, an engine id */
    CHECK(!gguf_packed_matrix_ok(GQ_F8_E4M3, H, I, 64 * I, STRIDE));
    CHECK(!gguf_packed_matrix_ok(GQ_Q4_K, H, I, (uint64_t)-I, STRIDE));     /* rows of 64 are no Q4_K row */
    CHECK(!gguf_packed_matrix_ok(GQ_Q8_0, H, I + (1ull << 62), 68 * I, STRIDE));   /* 68 * rows wraps to 68 * I */
    CHECK(!gguf_packed_matrix_ok(GQ_Q8_0, H, 0, 0, STRIDE));
    return 0;
}

/* A container of one layer and E experts, gate | up | down Q8_0 in each slot; `bad` changes one field. */
enum { VALID, R16, F8, PACKED_Q4_0, ROWS_WRAP, NEG_BYTES, N_CASES };
static const char *case_name[N_CASES] = { "valid", "R16 expert type", "F8_E4M3 expert type", "Q4_0 packed tensor",
                                          "rows * row bytes wraps", "bytes of no whole row" };

static void put(FILE *f, const void *p, size_t n) { if (fwrite(p, 1, n, f) != n) { perror("fwrite"); abort(); } }
static void put_u32(FILE *f, uint32_t v) { put(f, &v, 4); }
static void put_u64(FILE *f, uint64_t v) { put(f, &v, 8); }
static void put_str(FILE *f, const char *s) { put_u64(f, strlen(s)); put(f, s, strlen(s)); }

static void write_container(int bad) {
    uint32_t types[3] = { GQ_Q8_0, GQ_Q8_0, GQ_Q8_0 }, ptype = GQ_I8;
    uint64_t bytes[3] = { 68 * I, 68 * I, 34 * H }, dims[6] = { H, I, H, I, I, H };
    if (bad == R16) types[0] = GQ_Q8_0_R16;                  /* same row bytes: only the type tells */
    if (bad == F8) { types[0] = GQ_F8_E4M3; bytes[0] = 64 * I; }
    if (bad == PACKED_Q4_0) ptype = GQ_Q4_0;
    if (bad == ROWS_WRAP) dims[1] = I + (1ull << 62);
    if (bad == NEG_BYTES) { types[0] = GQ_Q4_K; bytes[0] = (uint64_t)-I; }
    FILE *f = fopen(GGUF_PATH, "wb"); if (!f) { perror(GGUF_PATH); abort(); }
    put(f, "GGUF", 4); put_u32(f, 3); put_u64(f, 1); put_u64(f, 6);
    put_str(f, "general.architecture"); put_u32(f, GGUF_T_STRING); put_str(f, "olmoe");
    put_str(f, "colibri.layout"); put_u32(f, GGUF_T_STRING); put_str(f, "expert-packed-v1");
    put_str(f, "colibri.expert_types"); put_u32(f, GGUF_T_ARRAY); put_u32(f, GGUF_T_U32); put_u64(f, 3);
    for (int k = 0; k < 3; k++) put_u32(f, types[k]);
    put_str(f, "colibri.expert_bytes"); put_u32(f, GGUF_T_ARRAY); put_u32(f, GGUF_T_U64); put_u64(f, 3);
    for (int k = 0; k < 3; k++) put_u64(f, bytes[k]);
    put_str(f, "colibri.expert_stride"); put_u32(f, GGUF_T_ARRAY); put_u32(f, GGUF_T_U64); put_u64(f, 1); put_u64(f, STRIDE);
    put_str(f, "colibri.expert_dims"); put_u32(f, GGUF_T_ARRAY); put_u32(f, GGUF_T_U64); put_u64(f, 6);
    for (int k = 0; k < 6; k++) put_u64(f, dims[k]);
    put_str(f, "blk.0.ffn_exps_colibri"); put_u32(f, 2); put_u64(f, STRIDE); put_u64(f, E); put_u32(f, ptype); put_u64(f, 0);
    while (ftell(f) % 32) fputc(0, f);
    static uint8_t zero[STRIDE];
    for (int e = 0; e < E; e++) put(f, zero, sizeof zero);
    fclose(f);
}

/* 1 read, 0 refused */
static int st_reads(void) {
    shards S; memset(&S, 0, sizeof S);
    volatile int ok = 0;   /* set between setjmp and a longjmp */
    hooked = 1;
    if (!setjmp(refused_at)) ok = st_init_gguf(&S, DIR_NAME);
    hooked = 0;
    gguf_close(&st_gguf_meta); memset(&st_gguf_meta, 0, sizeof st_gguf_meta);
    for (int i = 0; i < S.nfd; i++) if (S.fds[i] >= 0) close(S.fds[i]);   /* or Windows keeps the file */
    free(S.t);
    return ok;
}
static int q36_reads(void) {
    static Model M;
    free(M.gqx); memset(&M, 0, sizeof M);
    if (gguf_open(&g_gg, GGUF_PATH)) { fprintf(stderr, "open: %s\n", g_gg.err); abort(); }
    g_gguf = 1;
    Cfg *c = &M.c; c->n_layers = 1; c->n_experts = E; c->topk = 2; c->inter = I; c->hidden = H;
    volatile int ok = 0;   /* set between setjmp and a longjmp */
    hooked = 1;
    if (!setjmp(refused_at)) { gguf_map_experts(&M); ok = 1; }
    hooked = 0;
    gguf_close(&g_gg); memset(&g_gg, 0, sizeof g_gg);
    return ok;
}

static void cleanup(void) { remove(GGUF_PATH); remove(DIR_NAME "/gguf.json"); rmdir(DIR_NAME); }

int main(void) {
    if (helpers()) return 1;
    cleanup();
#ifdef _WIN32
    CHECK(mkdir(DIR_NAME) == 0);
#else
    CHECK(mkdir(DIR_NAME, 0777) == 0);
#endif
    FILE *j = fopen(DIR_NAME "/gguf.json", "wb"); CHECK(j);
    fputs("{\"gguf\": \"model.gguf\"}", j); fclose(j);
    int fails = 0;
    for (int bad = 0; bad < N_CASES; bad++) {
        write_container(bad);
        const int st = st_reads(), q36 = q36_reads();
        /* qwen36 takes the matrices' shapes from its config, not colibri.expert_dims */
        const int want_q36 = bad == VALID || bad == ROWS_WRAP;
        fprintf(stderr, "  %-24s st_gguf %s, qwen36 %s\n", case_name[bad], st ? "read" : "refused", q36 ? "read" : "refused");
        if (st != (bad == VALID) || q36 != want_q36) { fprintf(stderr, "    ^ expected otherwise\n"); fails++; }
    }
    cleanup();
    if (fails) return 1;
    puts("test_gguf_packed_container: ok");
    return 0;
}
