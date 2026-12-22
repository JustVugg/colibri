/* test_hy4_flash_guards.c -- hy4_flash.c's input guards:
 *   1. hy4_vision_load_gguf refuses an mmproj whose tensors are not the size its config
 *      gives, instead of reading past them in the matmuls (#3370)
 *   2. hy4_vision_open refuses an mmproj without image_newline: text only (#3370)
 *   3. hy4_place_picture refuses a picture without the newline column before writing
 *      oh x (ow + 1) rope positions past its run (#3370)
 *   4. a SUBMIT refused as EMPTY_PROMPT, CONTEXT_EXCEEDED or BAD_REQUEST drops its
 *      picture instead of leaving it to the next request (#3369)
 *   5. cfg_load refuses num_hidden_layers 300 before its swa_pattern loop writes past
 *      Cfg.swa_pattern[HY4_MAX_LAYERS] (#3367). cfg_load exits, so this runs last and an
 *      atexit handler checks a canary after the Cfg. */
#define main hy4_main_unused
#include "../hy4_flash.c"
#undef main
#ifdef _WIN32
#define rm_dir _rmdir
#else
#define rm_dir rmdir
#endif

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); \
} } while (0)

/* ---- a tiny f32 mmproj: hidden 4, 1 head, inter 8, patch 1, merge 2, out 6 ---- */
typedef struct { const char *name; int nd; uint64_t ne[4]; } TT;

static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void put_str(FILE *f, const char *s) { put_u64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }
static void put_kv(FILE *f, const char *k, uint32_t v) { put_str(f, k); put_u32(f, GGUF_T_U32); put_u32(f, v); }

static void write_mmproj(const char *path, int depth, const TT *t, int n) {
    FILE *f = fopen(path, "wb");
    CHECK(f);
    fwrite("GGUF", 1, 4, f); put_u32(f, 3); put_u64(f, (uint64_t)n); put_u64(f, 8);
    put_kv(f, "general.alignment", 32);
    put_kv(f, "clip.vision.block_count", (uint32_t)depth);
    put_kv(f, "clip.vision.embedding_length", 4);
    put_kv(f, "clip.vision.attention.head_count", 1);
    put_kv(f, "clip.vision.feed_forward_length", 8);
    put_kv(f, "clip.vision.patch_size", 1);
    put_kv(f, "clip.vision.spatial_merge_size", 2);
    put_kv(f, "clip.vision.projection_dim", 6);
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        uint64_t numel = 1;
        put_str(f, t[i].name); put_u32(f, (uint32_t)t[i].nd);
        for (int d = 0; d < t[i].nd; d++) { put_u64(f, t[i].ne[d]); numel *= t[i].ne[d]; }
        put_u32(f, GQ_F32); put_u64(f, off);
        off += (numel * 4 + 31) / 32 * 32;
    }
    for (long pos = ftell(f); pos % 32; pos++) fputc(0, f);
    for (uint64_t i = 0; i < off; i++) fputc(0, f);   /* zero weights: the shapes are what is tested */
    fclose(f);
}

#define PATCH  {"v.patch_embd.weight", 4, {1, 1, 3, 4}}
#define MM0    {"mm.0.weight", 4, {2, 2, 4, 16}}
#define MM2    {"mm.2.weight", 4, {1, 1, 16, 6}}
#define NL     {"mm.image_newline", 1, {6, 1, 1, 1}}
#define BLOCK(up) {"v.blk.0.ln1.weight", 1, {4, 1, 1, 1}}, {"v.blk.0.attn_qkv.weight", 2, {4, 12, 1, 1}}, \
    {"v.blk.0.attn_out.weight", 2, {4, 4, 1, 1}}, {"v.blk.0.ln2.weight", 1, {4, 1, 1, 1}}, \
    {"v.blk.0.ffn_up.weight", 2, {4, (up), 1, 1}}, {"v.blk.0.ffn_down.weight", 2, {8, 4, 1, 1}}

static int load_ok(const char *path, int depth, const TT *t, int n) {
    write_mmproj(path, depth, t, n);
    Hy4VisionTower vt;
    int ok = hy4_vision_load_gguf(&vt, path) == 0;
    if (ok) hy4_vision_free(&vt);
    return ok;
}

static Model g_m;   /* big: static */

static void test_mmproj_shapes(const char *path) {
    const TT good[] = {PATCH, MM0, MM2, NL};
    const TT bad_patch[] = {{"v.patch_embd.weight", 4, {1, 1, 3, 5}}, MM0, MM2, NL};
    const TT bad_mm2[] = {PATCH, MM0, {"mm.2.weight", 4, {1, 1, 15, 6}}, NL};
    const TT bad_nl[] = {PATCH, MM0, MM2, {"mm.image_newline", 1, {5, 1, 1, 1}}};
    const TT block_ok[] = {PATCH, MM0, MM2, NL, BLOCK(8)};
    const TT block_bad[] = {PATCH, MM0, MM2, NL, BLOCK(7)};
    CHECK(load_ok(path, 0, good, 4));
    CHECK(!load_ok(path, 0, bad_patch, 4));
    CHECK(!load_ok(path, 0, bad_mm2, 4));
    CHECK(!load_ok(path, 0, bad_nl, 4));
    CHECK(load_ok(path, 1, block_ok, 10));
    CHECK(!load_ok(path, 1, block_bad, 10));
    fprintf(stderr, "ok 1: mmproj tensors of the wrong size refused at load\n");
}

static void test_newline_required(const char *path) {
    const TT with_nl[] = {PATCH, MM0, MM2, NL};
    const TT without[] = {PATCH, MM0, MM2};
    memset(&g_m, 0, sizeof g_m);
    g_m.c.dim = 6;
    setenv("HY4_MMPROJ", path, 1);
    write_mmproj(path, 0, without, 3);
    hy4_vision_open(&g_m, ".");
    CHECK(g_m.vis == NULL);
    write_mmproj(path, 0, with_nl, 4);
    hy4_vision_open(&g_m, ".");
    CHECK(g_m.vis != NULL && g_m.vis->cfg.append_newline);
    fprintf(stderr, "ok 2: an mmproj without image_newline is refused, one with it loads\n");
}

/* g_m.vis from test 2: a 2x2-patch picture is 1 row of 1 merged column + its newline */
static void test_place_picture(void) {
    Model *m = &g_m;
    m->c.image_token_id = 7;
    m->img_h = m->img_w = 2;
    m->img_pix = (float *)calloc(2 * 2 * 3, sizeof(float));
    int ids[3] = {1, 7, 7};
    m->rpos = (int (*)[3])calloc(3, sizeof *m->rpos);
    CHECK(hy4_place_picture(m, ids, 3) == NULL);
    CHECK(m->img_slot0 == 1 && m->img_n == 2 && m->rnext == 3);
    CHECK(m->rpos[1][0] == 1 && m->rpos[1][1] == 1 && m->rpos[1][2] == 1);
    CHECK(m->rpos[2][0] == 1 && m->rpos[2][1] == 1 && m->rpos[2][2] == 2);
    /* a tower that gives no newline column: one token, which the rope rows would overrun */
    free(m->rpos);
    m->rpos = (int (*)[3])calloc(2, sizeof *m->rpos);
    m->vis->cfg.append_newline = 0;
    CHECK(hy4_place_picture(m, ids, 2) != NULL);
    m->vis->cfg.append_newline = 1;
    free(m->rpos); m->rpos = NULL;
    free(m->img_pix); m->img_pix = NULL;
    free(m->img_emb); m->img_emb = NULL;
    fprintf(stderr, "ok 3: hy4_place_picture lays out oh x (ow + 1) and refuses a picture without the newline column\n");
}

/* run_serve on `frames` after a 1x1 IMAGE; the refusal named `error` must take the picture */
static void serve_case(const char *dir, const char *frames, const char *error) {
    static const char image[] = "IMAGE r 12 1 1\n\0\0\0\0\0\0\0\0\0\0\0\0\n";
    char in[512], out[512];
    snprintf(in, sizeof in, "%s/frames.bin", dir);
    snprintf(out, sizeof out, "%s/out.txt", dir);
    FILE *f = fopen(in, "wb");
    CHECK(f);
    fwrite(image, 1, sizeof image - 1, f);
    fwrite(frames, 1, strlen(frames), f);
    fclose(f);
    Special sp = {"<x>", 3, 5};
    Tok tok;
    memset(&tok, 0, sizeof tok);
    tok.sp = &sp; tok.nsp = 1;
    CHECK(freopen(in, "rb", stdin) && freopen(out, "wb", stdout));
    CHECK(run_serve(&g_m, &tok) == 0);
    fflush(stdout);
    char got[4096] = "";
    f = fopen(out, "rb");
    CHECK(f);
    got[fread(got, 1, sizeof got - 1, f)] = 0;
    fclose(f);
    if (!error) {   /* no SUBMIT: the picture waits for it */
        CHECK(g_m.img_pending && g_m.img_pix);
        g_m.img_pending = 0;
        free(g_m.img_pix); g_m.img_pix = NULL;
        return;
    }
    if (!strstr(got, error)) { fprintf(stderr, "engine wrote:\n%s\n", got); CHECK(strstr(got, error)); }
    CHECK(!g_m.img_pending && !g_m.img_pix);
}

static void test_refused_submit(const char *dir) {
    g_m.c.ctx = 2;
    g_m.c.vocab = 4;
    serve_case(dir, "", NULL);
    serve_case(dir, "SUBMIT a 0 0 8 0 1\n\n", "EMPTY_PROMPT");
    serve_case(dir, "SUBMIT b 0 6 8 0 1\n<x><x>\n", "CONTEXT_EXCEEDED");
    serve_case(dir, "SUBMIT c 0 0 0 0 1\n\n", "BAD_REQUEST");   /* max_tokens 0 without logprobs */
    fprintf(stderr, "ok 4: a refused SUBMIT drops its picture\n");
}

/* ---- cfg_load ---- */
#define CANARY 0x5A5A5A5A
static struct { Cfg c; int canary[512]; } g_box;
static int g_cfg_expect_exit;
static char g_dir[64], g_cfg_path[512];

static void cfg_exit_check(void) {
    if (!g_cfg_expect_exit) return;
    remove(g_cfg_path);
    rm_dir(g_dir);
    for (int i = 0; i < 512; i++)
        if (g_box.canary[i] != CANARY) {
            fprintf(stderr, "FAIL: cfg_load wrote past Cfg.swa_pattern (canary %d)\n", i);
            _Exit(1);
        }
    fprintf(stderr, "ok 5: cfg_load refused 300 layers before its swa_pattern loop\nALL OK\n");
    _Exit(0);
}

static void test_cfg_layers(const char *dir) {
    snprintf(g_dir, sizeof g_dir, "%s", dir);
    snprintf(g_cfg_path, sizeof g_cfg_path, "%s/config.json", dir);
    FILE *f = fopen(g_cfg_path, "wb");
    CHECK(f);
    fprintf(f, "{\"vocab_size\": 16, \"hidden_size\": 8, \"num_hidden_layers\": 300, \"swa_pattern\": [1");
    for (int i = 1; i < 300; i++) fprintf(f, ", 1");
    fprintf(f, "]}\n");
    fclose(f);
    for (int i = 0; i < 512; i++) g_box.canary[i] = CANARY;
    g_cfg_expect_exit = 1;
    atexit(cfg_exit_check);
    cfg_load(&g_box.c, dir);   /* refuses: exit(1) -> cfg_exit_check */
    g_cfg_expect_exit = 0;
    fprintf(stderr, "FAIL: cfg_load accepted num_hidden_layers 300\n");
    exit(1);
}

int main(void) {
    char dir[] = "test_hy4_guards_XXXXXX";
    CHECK(mkdtemp(dir));
    char path[512];
    snprintf(path, sizeof path, "%s/mmproj.gguf", dir);
    test_mmproj_shapes(path);
    test_newline_required(path);
    test_place_picture();
    test_refused_submit(dir);
    fclose(stdin); fclose(stdout);   /* run_serve's files: closed, so they can be removed */
    remove(path);
    char p2[512];
    snprintf(p2, sizeof p2, "%s/frames.bin", dir); remove(p2);
    snprintf(p2, sizeof p2, "%s/out.txt", dir); remove(p2);
    test_cfg_layers(dir);
    return 1;
}
