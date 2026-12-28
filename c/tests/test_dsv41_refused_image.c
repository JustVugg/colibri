/* test_dsv41_refused_image.c -- a SUBMIT that v41_serve_start refuses (EMPTY_PROMPT,
 * CONTEXT_EXCEEDED: serve_budget < 0) frees the IMAGE sent before it, so the next, unrelated
 * request is not read as an image request (#3369). */
#define main dsv41_main_unused
#include "../deepseek_v41.c"
#undef main

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); \
} } while (0)

static Model g_m;   /* big: static */

static void refused(const char *payload, int max_positions) {
    ColiServeCommand cmd;
    memset(&cmd, 0, sizeof cmd);
    cmd.kind = COLI_SERVE_COMMAND_SUBMIT;
    snprintf(cmd.id, sizeof cmd.id, "r1");
    cmd.payload_bytes = strlen(payload);
    cmd.payload = (unsigned char *)malloc(cmd.payload_bytes + 1);
    CHECK(cmd.payload);
    memcpy(cmd.payload, payload, cmd.payload_bytes + 1);
    cmd.max_tokens = 4;
    g_m.c.max_positions = max_positions;
    Special sp = {"<x>", 3, 5};
    Tok tok;
    memset(&tok, 0, sizeof tok);
    tok.sp = &sp; tok.nsp = 1;
    float *image = (float *)calloc(12, sizeof(float));
    int h = 1, w = 1, ids[16];
    float logits[4];
    V41Req rq;
    CHECK(v41_serve_start(&g_m, &tok, &cmd, ids, logits, &image, &h, &w, &rq, 1) == 0);
    CHECK(image == NULL);
}

int main(void) {
    refused("", 8);              /* EMPTY_PROMPT */
    refused("<x><x>", 2);        /* CONTEXT_EXCEEDED: 2 prompt tokens fill a context of 2 */
    fprintf(stderr, "ok: a refused SUBMIT frees its pending IMAGE\n");
    return 0;
}
