/* tok_spm_driver -- tools/check_tok_spm.py's window into tok_spm.h: each line of
 * stdin is a JSON string; prints the ids it encodes to, whether decoding them
 * gives the string back, and the decoded bytes in hex, as one JSON line. */
#include "../tok_spm.h"

static int unescape(const char *s, char *out) {   /* the JSON string escapes json.h writes back */
    char *arena = NULL; jval *v = json_parse(s, &arena);
    if (!v || v->t != J_STR) return -1;
    int n = (int)strlen(v->str); memcpy(out, v->str, (size_t)n + 1);
    json_free(v); free(arena);
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s tokenizer.json < lines\n", argv[0]); return 2; }
    SpmTok T;
    if (spm_load(&T, argv[1])) return 1;
    static char line[1 << 20], text[1 << 20], dec[1 << 22];
    static int ids[1 << 19];
    while (fgets(line, sizeof(line), stdin)) {
        int n = unescape(line, text);
        if (n < 0) { printf("null\n"); continue; }
        int k = spm_encode(&T, text, n, ids, (int)(sizeof(ids) / sizeof(ids[0])));
        int d = spm_decode(&T, ids, k, dec, (int)sizeof(dec) - 1);
        printf("{\"ids\":[");
        for (int i = 0; i < k; i++) printf(i ? ",%d" : "%d", ids[i]);
        printf("],\"roundtrip\":%d,\"decoded\":\"", d == n && !memcmp(dec, text, (size_t)n));
        for (int i = 0; i < d; i++) printf("%02x", (unsigned char)dec[i]);
        printf("\"}\n");
    }
    return 0;
}
