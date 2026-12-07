/* The qwen4 pre-tokenizer of a GGUF (tokenizer.ggml.pre "qwen4"), through load_tokenizer_gguf:
 * Qwen3.5's split with tiktoken's whole-piece rule (HF's ignore_merges), not o200k's split.
 * tests/fixtures/qwen4_tok_tiny.gguf is a header-only GGUF of a 429-piece byte-level BPE trained
 * with Qwen4's Split plus whole words its merges cannot build (" giurid", " Привет", "画龙点睛",
 * "สวัสดี", ...); tests/fixtures/qwen4_tok_cases.txt holds texts (hex of the UTF-8, a tab, the ids)
 * whose ids HF's tokenizers gave with ignore_merges, ten of them different without it.
 * The real Qwen4 vocabulary the same way (a GGUF header rebuilt from its tokenizer.json):
 * test_qwen36_tokenizer_qwen4 TOKENIZER.gguf CASES.txt. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

int main(int argc, char **argv) {
    const char *gp = argc > 2 ? argv[1] : "tests/fixtures/qwen4_tok_tiny.gguf";
    const char *cs = argc > 2 ? argv[2] : "tests/fixtures/qwen4_tok_cases.txt";
    gguf_ctx g;
    if (gguf_open(&g, gp)) { printf("FAIL: %s\n", g.err); return 1; }
    if (load_tokenizer_gguf(&g)) { printf("FAIL: tokenizer of %s\n", gp); return 1; }
    if (!g_ignore_merges || g_pretok_o200k || g_pretok_flint || g_pretok_d3) {
        printf("FAIL: qwen4 is Qwen3.5's split with whole pieces first (ignore_merges %d, o200k %d)\n", g_ignore_merges, g_pretok_o200k);
        return 1;
    }
    FILE *f = fopen(cs, "rb");
    if (!f) { printf("FAIL: %s\n", cs); return 1; }
    static char line[1 << 16]; static int want[8192];
    int cases = 0, fails = 0; long toks = 0;
    while (fgets(line, sizeof line, f)) {
        char *tab = strchr(line, '\t'); if (!tab) continue;
        *tab = 0;
        size_t hl = strlen(line); char *text = malloc(hl / 2 + 1);
        for (size_t i = 0; i + 1 < hl; i += 2) { unsigned v; sscanf(line + i, "%2x", &v); text[i / 2] = (char)v; }
        text[hl / 2] = 0;
        int nw = 0; char *p = tab + 1;
        while (*p && *p != '\n' && *p != '\r' && nw < 8192) {
            char *e; long v = strtol(p, &e, 10);
            if (e == p) break;
            want[nw++] = (int)v; p = e; while (*p == ' ') p++;
        }
        int *ids = NULL, n = 0;
        encode_text(text, &ids, &n);
        int ok = n == nw;
        for (int i = 0; ok && i < n; i++) ok = ids[i] == want[i];
        if (!ok && ++fails <= 10) {
            printf("FAIL: case %d (%.60s): got", cases, line);
            for (int i = 0; i < n && i < 24; i++) printf(" %d", ids[i]);
            printf(" want"); for (int i = 0; i < nw && i < 24; i++) printf(" %d", want[i]); printf("\n");
        }
        toks += nw; free(ids); free(text); cases++;
    }
    fclose(f);
    if (fails || cases < 15) { printf("test_qwen36_tokenizer_qwen4: %d of %d failed\n", fails, cases); return 1; }
    printf("OK test_qwen36_tokenizer_qwen4: %d texts (%ld tokens) as HF's tokenizers encodes them with ignore_merges\n", cases, toks);
    return 0;
}
