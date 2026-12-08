/* tok_spm.h -- the SentencePiece-style BPE of Hugging Face `tokenizers`, as a
 * tokenizer.json describes it, in plain C:
 *
 *   model       BPE over the characters of the text, byte_fallback=true (a
 *               character not in the vocabulary becomes its UTF-8 bytes as
 *               <0xXX> tokens), merges applied lowest rank first
 *   normalizer  Replace " " -> U+2581, nothing else (no pre-tokenizer, no
 *               prepended space: the text is one word)
 *   decoder     U+2581 -> " ", ByteFallback, Fuse
 *   added       added_tokens matched atomically, longest first: the ones marked
 *               "normalized": false in the raw text, then the "normalized": true
 *               ones (Ergo's whitespace runs, "\n\n", ...) in the normalised
 *               text, as AddedVocabulary does
 *
 * This is Amazon Ergo's tokenizer (and Gemma's family). tok_spm_check() names
 * what a tokenizer.json asks for that this does not do, so an engine refuses
 * rather than mis-tokenises; tools/check_tok_spm.py holds it to `tokenizers`.
 *
 * API: spm_load(&T, path) -> 0 ok; spm_encode(&T, text, len, out, max) -> n;
 *      spm_decode(&T, ids, n, buf, max) -> bytes; spm_token_id(&T, "<bos>").
 */
#ifndef TOK_SPM_H
#define TOK_SPM_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "json.h"

typedef struct { const char *k; int klen; int v; } SpmStr;
typedef struct { uint64_t key; int rank, out; } SpmPair;
typedef struct { const char *s; int len, id, normalized; } SpmAdded;   /* s: normalised if normalized */
typedef struct {
    SpmStr *str; uint32_t str_cap;        /* piece -> id */
    SpmPair *pair; uint32_t pair_cap;     /* (left id, right id) -> merge rank, merged id */
    const char **piece; int *piece_len; int n_ids;
    uint8_t *is_added;                    /* decoded literally */
    int byte_id[256];                     /* <0xXX> -> id, -1 if absent */
    int unk;
    SpmAdded *added; int n_added;
    char *text, *arena; jval *root;       /* the parsed file owns every string */
} SpmTok;

static uint64_t spm_fnv(const char *s, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

static uint64_t spm_mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

static void spm_str_put(SpmTok *T, const char *k, int klen, int v) {
    uint32_t h = (uint32_t)spm_fnv(k, klen) & (T->str_cap - 1);
    while (T->str[h].k) {
        if (T->str[h].klen == klen && !memcmp(T->str[h].k, k, (size_t)klen)) { T->str[h].v = v; return; }
        h = (h + 1) & (T->str_cap - 1);
    }
    T->str[h].k = k; T->str[h].klen = klen; T->str[h].v = v;
}

static int spm_str_get(const SpmTok *T, const char *k, int klen) {
    uint32_t h = (uint32_t)spm_fnv(k, klen) & (T->str_cap - 1);
    while (T->str[h].k) {
        if (T->str[h].klen == klen && !memcmp(T->str[h].k, k, (size_t)klen)) return T->str[h].v;
        h = (h + 1) & (T->str_cap - 1);
    }
    return -1;
}

static const SpmPair *spm_pair_get(const SpmTok *T, int a, int b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = (uint32_t)spm_mix(key) & (T->pair_cap - 1);
    while (T->pair[h].rank >= 0) {
        if (T->pair[h].key == key) return &T->pair[h];
        h = (h + 1) & (T->pair_cap - 1);
    }
    return NULL;
}

static void spm_pair_put(SpmTok *T, int a, int b, int rank, int out) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = (uint32_t)spm_mix(key) & (T->pair_cap - 1);
    while (T->pair[h].rank >= 0) {
        if (T->pair[h].key == key) return;   /* the first (lowest-rank) merge of a pair wins */
        h = (h + 1) & (T->pair_cap - 1);
    }
    T->pair[h].key = key; T->pair[h].rank = rank; T->pair[h].out = out;
}

static uint32_t spm_pow2(uint32_t n) { uint32_t c = 1024; while (c < n * 2) c <<= 1; return c; }

static int spm_jbool(jval *o, const char *k, int dflt) {
    jval *v = o ? json_get(o, k) : NULL;
    return v && v->t == J_BOOL ? v->boolean : dflt;
}

/* What this file does not implement, named; NULL when it is all supported. */
static const char *tok_spm_check(jval *root) {
    jval *model = json_get(root, "model");
    if (!model || model->t != J_OBJ) return "no model";
    jval *ty = json_get(model, "type");
    if (!ty || ty->t != J_STR || strcmp(ty->str, "BPE")) return "model.type is not BPE";
    if (!spm_jbool(model, "byte_fallback", 0)) return "model.byte_fallback is not true";
    if (spm_jbool(model, "ignore_merges", 0)) return "model.ignore_merges=true";
    jval *d = json_get(model, "dropout");
    if (d && d->t == J_NUM && d->num != 0) return "BPE dropout";
    jval *pre = json_get(root, "pre_tokenizer");
    if (pre && pre->t != J_NULL) return "a pre_tokenizer";
    jval *nz = json_get(root, "normalizer");
    if (nz && nz->t != J_NULL) {
        jval *nt = json_get(nz, "type");
        jval *pat = json_get(nz, "pattern");
        jval *str = pat ? json_get(pat, "String") : NULL;
        jval *con = json_get(nz, "content");
        if (!nt || nt->t != J_STR || strcmp(nt->str, "Replace") || !str || str->t != J_STR ||
            strcmp(str->str, " ") || !con || con->t != J_STR || strcmp(con->str, "\xe2\x96\x81"))
            return "a normalizer other than Replace(' ' -> U+2581)";
    }
    jval *added = json_get(root, "added_tokens");
    for (int i = 0; added && added->t == J_ARR && i < added->len; i++) {
        jval *a = added->kids[i];
        if (spm_jbool(a, "lstrip", 0) || spm_jbool(a, "rstrip", 0) || spm_jbool(a, "single_word", 0))
            return "an added token with lstrip/rstrip/single_word";
    }
    return NULL;
}

/* everything spm_load allocated, after a failure part of the way through */
static int spm_fail(SpmTok *T) {
    json_free(T->root); free(T->arena); free(T->text);
    free((void *)T->piece); free(T->piece_len); free(T->is_added); free(T->str); free(T->pair); free(T->added);
    memset(T, 0, sizeof(*T));
    return -1;
}

static int spm_load(SpmTok *T, const char *path) {
    memset(T, 0, sizeof(*T));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[tok_spm] cannot open %s\n", path); return spm_fail(T); }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    if (size <= 0 || size > (1L << 30)) { fclose(f); return spm_fail(T); }
    T->text = (char *)malloc((size_t)size + 1);
    if (!T->text || fread(T->text, 1, (size_t)size, f) != (size_t)size) { fclose(f); return spm_fail(T); }
    T->text[size] = 0; fclose(f);
    T->root = json_parse(T->text, &T->arena);
    if (!T->root) { fprintf(stderr, "[tok_spm] %s: not JSON\n", path); return spm_fail(T); }
    const char *why = tok_spm_check(T->root);
    if (why) { fprintf(stderr, "[tok_spm] %s: %s -- not this tokenizer\n", path, why); return spm_fail(T); }
    jval *model = json_get(T->root, "model");
    jval *vocab = json_get(model, "vocab");
    jval *merges = json_get(model, "merges");
    jval *added = json_get(T->root, "added_tokens");
    if (!vocab || vocab->t != J_OBJ || !merges || merges->t != J_ARR) { fprintf(stderr, "[tok_spm] no vocab/merges\n"); return spm_fail(T); }
    int n_ids = 0;
    for (int i = 0; i < vocab->len; i++) { int id = (int)vocab->kids[i]->num; if (id + 1 > n_ids) n_ids = id + 1; }
    for (int i = 0; added && i < added->len; i++) { jval *v = json_get(added->kids[i], "id"); if (v && (int)v->num + 1 > n_ids) n_ids = (int)v->num + 1; }
    T->n_ids = n_ids;
    T->piece = (const char **)calloc((size_t)n_ids, sizeof(char *));
    T->piece_len = (int *)calloc((size_t)n_ids, sizeof(int));
    T->is_added = (uint8_t *)calloc((size_t)n_ids, 1);
    T->str_cap = spm_pow2((uint32_t)(vocab->len + (added ? added->len : 0)));
    T->str = (SpmStr *)calloc(T->str_cap, sizeof(SpmStr));
    T->pair_cap = spm_pow2((uint32_t)merges->len);
    T->pair = (SpmPair *)malloc((size_t)T->pair_cap * sizeof(SpmPair));
    if (!T->piece || !T->piece_len || !T->is_added || !T->str || !T->pair) return spm_fail(T);
    for (uint32_t i = 0; i < T->pair_cap; i++) T->pair[i].rank = -1;
    for (int i = 0; i < vocab->len; i++) {
        int id = (int)vocab->kids[i]->num;
        if (id < 0) continue;
        T->piece[id] = vocab->keys[i]; T->piece_len[id] = (int)strlen(vocab->keys[i]);
        spm_str_put(T, vocab->keys[i], T->piece_len[id], id);
    }
    if (added && added->t == J_ARR) {
        T->added = (SpmAdded *)calloc((size_t)added->len, sizeof(SpmAdded));
        for (int i = 0; i < added->len; i++) {
            jval *c = json_get(added->kids[i], "content"), *v = json_get(added->kids[i], "id");
            if (!c || c->t != J_STR || !v || v->t != J_NUM) continue;
            int id = (int)v->num;
            SpmAdded *ad = &T->added[T->n_added++];
            ad->id = id; ad->normalized = spm_jbool(added->kids[i], "normalized", 1);
            ad->s = c->str; ad->len = (int)strlen(c->str);
            if (ad->normalized && strchr(c->str, ' ')) {   /* matched in normalised text: normalise it too */
                char *ns = (char *)malloc(strlen(c->str) * 3 + 1); int k = 0;
                for (const char *q = c->str; *q; q++) {
                    if (*q == ' ') { ns[k++] = (char)0xe2; ns[k++] = (char)0x96; ns[k++] = (char)0x81; } else ns[k++] = *q;
                }
                ns[k] = 0; ad->s = ns; ad->len = k;
            }
            if (id >= 0 && id < n_ids) { T->piece[id] = c->str; T->piece_len[id] = (int)strlen(c->str); T->is_added[id] = 1; }
        }
    }
    for (int b = 0; b < 256; b++) {
        char name[8]; snprintf(name, sizeof(name), "<0x%02X>", b);
        T->byte_id[b] = spm_str_get(T, name, 6);
    }
    jval *unk = json_get(model, "unk_token");
    T->unk = unk && unk->t == J_STR ? spm_str_get(T, unk->str, (int)strlen(unk->str)) : -1;
    char buf[2048];
    for (int r = 0; r < merges->len; r++) {
        jval *mv = merges->kids[r];
        const char *a, *b; int al, bl;
        if (mv->t == J_STR) {             /* "left right" */
            const char *sp = strchr(mv->str, ' ');
            if (!sp) continue;
            a = mv->str; al = (int)(sp - mv->str); b = sp + 1; bl = (int)strlen(b);
        } else if (mv->t == J_ARR && mv->len == 2 && mv->kids[0]->t == J_STR && mv->kids[1]->t == J_STR) {
            a = mv->kids[0]->str; al = (int)strlen(a); b = mv->kids[1]->str; bl = (int)strlen(b);
        } else continue;
        if (al + bl >= (int)sizeof(buf)) continue;
        int ia = spm_str_get(T, a, al), ib = spm_str_get(T, b, bl);
        memcpy(buf, a, (size_t)al); memcpy(buf + al, b, (size_t)bl);
        int io = spm_str_get(T, buf, al + bl);
        if (ia < 0 || ib < 0 || io < 0) continue;
        spm_pair_put(T, ia, ib, r, io);
    }
    return 0;
}

static int spm_token_id(const SpmTok *T, const char *piece) {
    return spm_str_get(T, piece, (int)strlen(piece));
}

/* ---- BPE over one segment: a binary heap of candidate merges, lazily checked */
typedef struct { int rank, left, a, b; } SpmCand;

static int spm_cand_less(const SpmCand *x, const SpmCand *y) {
    return x->rank != y->rank ? x->rank < y->rank : x->left < y->left;   /* ties: leftmost first */
}

static void spm_heap_push(SpmCand *h, int *n, SpmCand c) {
    int i = (*n)++;
    h[i] = c;
    while (i > 0) { int p = (i - 1) / 2; if (!spm_cand_less(&h[i], &h[p])) break; SpmCand t = h[i]; h[i] = h[p]; h[p] = t; i = p; }
}

static SpmCand spm_heap_pop(SpmCand *h, int *n) {
    SpmCand top = h[0];
    h[0] = h[--(*n)];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, s = i;
        if (l < *n && spm_cand_less(&h[l], &h[s])) s = l;
        if (r < *n && spm_cand_less(&h[r], &h[s])) s = r;
        if (s == i) break;
        SpmCand t = h[i]; h[i] = h[s]; h[s] = t; i = s;
    }
    return top;
}

static int spm_utf8_len(unsigned char c) {
    return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
}

/* the normalised segment s[0..n) -> ids appended at out[*w], up to max */
static void spm_bpe(const SpmTok *T, const char *s, int n, int *out, int *w, int max) {
    if (n <= 0) return;
    int cap = n * 4 + 4;   /* a byte can become one symbol at most */
    int *id = (int *)malloc((size_t)cap * sizeof(int)), *nx = (int *)malloc((size_t)cap * sizeof(int)),
        *pv = (int *)malloc((size_t)cap * sizeof(int));
    SpmCand *heap = (SpmCand *)malloc((size_t)cap * 2 * sizeof(SpmCand));
    if (!id || !nx || !pv || !heap) { fprintf(stderr, "[tok_spm] out of memory\n"); exit(1); }
    int ns = 0;
    for (int i = 0; i < n;) {
        int cl = spm_utf8_len((unsigned char)s[i]);
        if (i + cl > n) cl = n - i;
        int v = spm_str_get(T, s + i, cl);
        if (v >= 0) id[ns++] = v;
        else for (int k = 0; k < cl; k++) { int bv = T->byte_id[(unsigned char)s[i + k]]; id[ns++] = bv >= 0 ? bv : T->unk; }
        i += cl;
    }
    for (int i = 0; i < ns; i++) { nx[i] = i + 1 < ns ? i + 1 : -1; pv[i] = i - 1; }
    int hn = 0;
    for (int i = 0; i + 1 < ns; i++) {
        const SpmPair *p = spm_pair_get(T, id[i], id[i + 1]);
        if (p) spm_heap_push(heap, &hn, (SpmCand){ p->rank, i, id[i], id[i + 1] });
    }
    while (hn > 0) {
        SpmCand c = spm_heap_pop(heap, &hn);
        int r = nx[c.left];
        if (id[c.left] != c.a || r < 0 || id[r] != c.b) continue;   /* stale */
        const SpmPair *p = spm_pair_get(T, c.a, c.b);
        id[c.left] = p->out; id[r] = -2;                            /* r is gone */
        nx[c.left] = nx[r]; if (nx[r] >= 0) pv[nx[r]] = c.left;
        if (pv[c.left] >= 0) {
            const SpmPair *q = spm_pair_get(T, id[pv[c.left]], id[c.left]);
            if (q) spm_heap_push(heap, &hn, (SpmCand){ q->rank, pv[c.left], id[pv[c.left]], id[c.left] });
        }
        if (nx[c.left] >= 0) {
            const SpmPair *q = spm_pair_get(T, id[c.left], id[nx[c.left]]);
            if (q) spm_heap_push(heap, &hn, (SpmCand){ q->rank, c.left, id[c.left], id[nx[c.left]] });
        }
    }
    for (int i = 0; i >= 0 && i < ns; i = nx[i]) {
        if (id[i] < 0) {   /* a byte with no <0xXX> piece and no unk_token: say so, once */
            static int said;
            if (!said) { said = 1; fprintf(stderr, "[tok_spm] a byte of the text has no token and is left out\n"); }
        } else if (*w < max) out[(*w)++] = id[i];
    }
    free(id); free(nx); free(pv); free(heap);
}

/* the longest added token of the given kind at text[i..len), or -1 */
static int spm_added_at(const SpmTok *T, const char *text, int i, int len, int normalized, int *mlen) {
    int best = -1, best_len = 0;
    for (int a = 0; a < T->n_added; a++) {
        if (T->added[a].normalized != normalized) continue;
        int al = T->added[a].len;
        if (al > best_len && al <= len - i && !memcmp(text + i, T->added[a].s, (size_t)al)) { best = a; best_len = al; }
    }
    *mlen = best_len;
    return best;
}

/* a piece of raw text between non-normalised added tokens: normalise it (space ->
 * U+2581), split it on the normalised added tokens, BPE what is left */
static void spm_segment(const SpmTok *T, const char *s, int n, int *out, int *w, int max) {
    int spaces = 0;
    for (int i = 0; i < n; i++) spaces += s[i] == ' ';
    char *buf = (char *)malloc((size_t)n + (size_t)spaces * 2 + 1);
    if (!buf) { fprintf(stderr, "[tok_spm] out of memory\n"); exit(1); }
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (s[i] == ' ') { buf[k++] = (char)0xe2; buf[k++] = (char)0x96; buf[k++] = (char)0x81; }
        else buf[k++] = s[i];
    }
    int start = 0;
    for (int i = 0; i < k;) {
        int ml, a = spm_added_at(T, buf, i, k, 1, &ml);
        if (a < 0) { i++; continue; }
        spm_bpe(T, buf + start, i - start, out, w, max);
        if (*w < max) out[(*w)++] = T->added[a].id;
        i += ml; start = i;
    }
    spm_bpe(T, buf + start, k - start, out, w, max);
    free(buf);
}

static int spm_encode(const SpmTok *T, const char *text, int len, int *out, int max) {
    int w = 0, start = 0;
    for (int i = 0; i < len;) {
        int ml, a = spm_added_at(T, text, i, len, 0, &ml);
        if (a < 0) { i++; continue; }
        spm_segment(T, text + start, i - start, out, &w, max);
        if (w < max) out[w++] = T->added[a].id;
        i += ml; start = i;
    }
    spm_segment(T, text + start, len - start, out, &w, max);
    return w;
}

static int spm_decode(const SpmTok *T, const int *ids, int n, char *buf, int max) {
    int w = 0;
    for (int t = 0; t < n; t++) {
        int id = ids[t];
        if (id < 0 || id >= T->n_ids || !T->piece[id]) continue;
        const char *p = T->piece[id]; int pl = T->piece_len[id];
        if (!T->is_added[id] && pl == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            unsigned v; if (sscanf(p + 3, "%2X", &v) == 1 && w < max) { buf[w++] = (char)v; continue; }
        }
        for (int i = 0; i < pl;) {
            if (i + 3 <= pl && (unsigned char)p[i] == 0xe2 && (unsigned char)p[i + 1] == 0x96 && (unsigned char)p[i + 2] == 0x81) {
                if (w < max) buf[w++] = ' ';
                i += 3;
            } else { if (w < max) buf[w++] = p[i]; i++; }
        }
    }
    if (w < max) buf[w] = 0;
    return w;
}

#endif
