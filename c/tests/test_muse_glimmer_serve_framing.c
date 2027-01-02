/* Muse Glimmer serve-framing + prefix-reuse test (micro-slice 6f, MG-7c).
 *
 * The engine shares the gateway's byte-framed SUBMIT/STOP/CANCEL contract
 * through serve_codec.h -- the same codec the qwen36/qwen38/glm53 serve
 * framing tests pin -- and prefix reuse through kv_prefix.h (the in-memory
 * record mg_serve_start consults; there is no disk prefix store on this
 * engine, so COLI_PREFIX_STORE_BLOCK/_MB are family-parity rows only).
 * Framing is pure parsing and the reuse record is pure bookkeeping, so both
 * are exercised here at unit level without loading the model.
 *
 * Include order: muse_glimmer.c first with main renamed (the
 * test_muse_glimmer_engine.c pattern) -- mg_wire, mg_budget and the static
 * serve helpers are right here. */
#define main muse_glimmer_main_unused
#include "../muse_glimmer.c"
#undef main

static int fails;
static void ck(int ok, const char *what) {
    if (ok) {
        printf("  ok   %s\n", what);
        return;
    }
    printf("  FAIL %s\n", what);
    fails++;
}

static FILE *input_with(const char *bytes) {
    FILE *file = tmpfile();
    if (!file) return NULL;
    size_t n = strlen(bytes);
    if (fwrite(bytes, 1, n, file) != n || fseek(file, 0, SEEK_SET)) { fclose(file); return NULL; }
    return file;
}

int main(void) {
    coli_serve_stdio_init();

    /* 1. A SUBMIT frame parses into the command the serve loop dispatches:
     *    id, payload bytes, the max_tokens ceiling. */
    FILE *in = input_with("SUBMIT req 0 5 2 0 1\nHello\n");
    ck(in != NULL, "input fixture written");
    ColiServeCommand cmd;
    memset(&cmd, 0, sizeof cmd);
    ColiServeReadResult r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_OK, "SUBMIT frame reads OK");
    ck(cmd.kind == COLI_SERVE_COMMAND_SUBMIT, "SUBMIT kind");
    ck(!strcmp(cmd.id, "req"), "SUBMIT id");
    ck(cmd.payload_bytes == 5 && cmd.payload && !memcmp(cmd.payload, "Hello", 5), "SUBMIT payload");
    ck(cmd.max_tokens == 2, "SUBMIT max_tokens");
    coli_serve_command_dispose(&cmd);
    fclose(in);

    /* 2. STOP and CANCEL frames, the controls mg_serve_poll honours. */
    in = input_with("STOP req\nCANCEL req\n");
    ck(in != NULL, "control fixture written");
    memset(&cmd, 0, sizeof cmd);
    r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_OK && cmd.kind == COLI_SERVE_COMMAND_STOP && !strcmp(cmd.id, "req"), "STOP frame");
    coli_serve_command_dispose(&cmd);
    memset(&cmd, 0, sizeof cmd);
    r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_OK && cmd.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(cmd.id, "req"), "CANCEL frame");
    coli_serve_command_dispose(&cmd);
    fclose(in);

    /* 3. An unrecognised command word is IGNORED (the codec drops it and
     *    mg_serve's loop continues), while a SUBMIT with a malformed header
     *    is rejected outright; EOF ends the loop. */
    in = input_with("GARBAGE frame\n");
    memset(&cmd, 0, sizeof cmd);
    r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_IGNORED, "unknown command word ignored");
    coli_serve_command_dispose(&cmd);
    fclose(in);
    in = input_with("SUBMIT bad\n");
    memset(&cmd, 0, sizeof cmd);
    r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_BAD_FRAME || r == COLI_SERVE_READ_BAD_REQUEST, "malformed SUBMIT rejected");
    coli_serve_command_dispose(&cmd);
    fclose(in);
    in = input_with("");
    r = coli_serve_read_command(in, &mg_wire, &cmd);
    ck(r == COLI_SERVE_READ_EOF, "empty input is EOF");
    fclose(in);

    /* 4. mg_budget: the SUBMIT's max_tokens is a ceiling, generation needs
     *    at least one free position, and an empty or overlong prompt is
     *    refused before any state is touched. */
    ck(mg_budget(0, 10, 100) == -1, "budget: empty prompt refused");
    ck(mg_budget(150, 10, 100) == -1, "budget: prompt past the context refused");
    ck(mg_budget(100, 10, 100) == -1, "budget: no room for a token refused");
    ck(mg_budget(5, 10, 100) == 10, "budget: requested ceiling honoured");
    ck(mg_budget(5, 0, 100) == 95, "budget: default fills the room");

    /* 5. The prefix record (kv_prefix.h, what COLI_KV_PREFIX gates): a
     *    transcript that begins with the held ids reuses them; a divergent
     *    history starts over; a prompt the state already covers is not
     *    reused (it would need a rewind); a cleared state reuses nothing. */
    kv_prefix p = {0};
    ck(kv_prefix_alloc(&p, 64), "kv_prefix alloc");
    const int turn1[] = {5, 17, 42, 3, 61};
    kv_prefix_record(&p, turn1, 0, 5);
    const int turn2[] = {5, 17, 42, 3, 61, 9, 9};
    ck(kv_prefix_reuse(&p, turn2, 7) == 5, "reuse: extended transcript takes the held prefix");
    const int diverged[] = {5, 17, 99, 3, 61, 9};
    ck(kv_prefix_reuse(&p, diverged, 6) == 0, "reuse: divergent history starts over");
    ck(kv_prefix_reuse(&p, turn1, 5) == 0, "reuse: a prompt the state covers is not reused");
    kv_prefix_clear(&p);
    ck(kv_prefix_reuse(&p, turn2, 7) == 0, "reuse: cleared state reuses nothing");
    kv_prefix_free(&p);

    if (fails) {
        printf("test_muse_glimmer_serve_framing: %d failure(s)\n", fails);
        return 1;
    }
    printf("test_muse_glimmer_serve_framing: all checks passed\n");
    return 0;
}
