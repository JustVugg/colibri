/* SentencePiece-style BPE (Amazon Ergo's tokenizer.json: a Replace normalizer turning spaces
 * into U+2581, no pre_tokenizer, merges over characters, byte_fallback) against
 * HF-tokenizers-generated expectations. tests/tok_spm_tiny.json is a BPE of that shape trained
 * with `tokenizers` on a few multilingual sentences (no model download), with control tokens
 * matched on the raw text (normalized:false) and runs of U+2581, newlines, tabs and HTML tags
 * matched after the normalizer (normalized:true), as Ergo's are; tests/tok_spm_cases.txt holds
 * the ids HF produced for each case; tools/make_spm_tok_fixture.py rebuilds both. Round-trips
 * every case. Measured on Ergo's real tokenizer.json against HF on 79 strings (multilingual,
 * emoji, code, control tokens, space runs, a 2,000-word span): 79/79 identical. */
#define _GNU_SOURCE
#include "../tok.h"

static int hexval(char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

int main(void) {
    Tok T;
    tok_load(&T, "tests/tok_spm_tiny.json");
    if (!T.spm) { fprintf(stderr, "test_tok_spm: SentencePiece-style BPE not detected\n"); return 1; }
    FILE *f = fopen("tests/tok_spm_cases.txt", "rb");
    if (!f) { perror("tests/tok_spm_cases.txt"); return 1; }
    /* fgets, not getline: MinGW's UCRT lacks getline and this must run on the windows job */
    char line[16384];
    int pass = 0, tot = 0, dpass = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t nr = strlen(line);
        while (nr > 0 && (line[nr-1] == '\n' || line[nr-1] == '\r')) line[--nr] = 0;
        char *tab = strchr(line, '\t'); if (!tab) continue;
        *tab = 0;
        const char *text = line, *idstr = tab + 1;
        char tbuf[8192]; int tn = 0;
        for (const char *q = text; *q && tn < 8191; q++) {
            if      (q[0]=='\\' && q[1]=='n')  { tbuf[tn++]='\n'; q++; }
            else if (q[0]=='\\' && q[1]=='t')  { tbuf[tn++]='\t'; q++; }
            else if (q[0]=='\\' && q[1]=='r')  { tbuf[tn++]='\r'; q++; }
            else if (q[0]=='\\' && q[1]=='\\') { tbuf[tn++]='\\'; q++; }
            else if (q[0]=='\\' && q[1]=='x' && hexval(q[2]) >= 0 && hexval(q[3]) >= 0) {
                tbuf[tn++] = (char)(hexval(q[2]) * 16 + hexval(q[3])); q += 3; }
            else tbuf[tn++] = *q;
        }
        tbuf[tn] = 0;
        int exp[2048], ne = 0;
        for (const char *q = idstr; *q && ne < 2048; ) {
            while (*q == ',' || *q == ' ') q++;
            if (!*q) break;
            exp[ne++] = atoi(q);
            while (*q && *q != ',') q++;
        }
        int got[2048]; int ng = tok_encode(&T, tbuf, tn, got, 2048);
        int ok = (ng == ne);
        for (int i = 0; i < ng && ok; i++) ok = (got[i] == exp[i]);
        tot++; if (ok) pass++;
        char dec[16384]; int dn = tok_decode(&T, got, ng, dec, 16383);
        int drt = (dn == tn) && !memcmp(dec, tbuf, tn);
        if (drt) dpass++;
        if (!ok || !drt) {
            fprintf(stderr, "MISMATCH text=%s\n  exp(%d):", text, ne);
            for (int i = 0; i < ne; i++) fprintf(stderr, " %d", exp[i]);
            fprintf(stderr, "\n  got(%d):", ng);
            for (int i = 0; i < ng; i++) fprintf(stderr, " %d", got[i]);
            fprintf(stderr, "\n  decode_ok=%d\n", drt);
        }
    }
    fclose(f);
    printf("test_tok_spm: ENCODE %d/%d  DECODE %d/%d\n", pass, tot, dpass, tot);
    tok_free(&T);
    return (pass == tot && dpass == tot && tot > 0) ? 0 : 2;
}
