/* qt_chain_host_follow: the host pool follows the card's residents.
 *
 * The warm start page-locks the RAM copy of the experts it leaves off the card (qt_note_host),
 * and the chain copies a prompt chunk's non-resident experts from there. The chain's promotions
 * then swap experts between the card and the RAM: the one that left was never in the pool, and
 * a prompt chunk's layer holding it went to the host's step whole (q36cc_stage_table). Here a
 * warm start as the engine's, three promotions (one copy failed), then the follow: the pool is
 * the non-residents again, nothing else; a page-lock refused, whole or for the scales only,
 * leaves nothing locked; every page-lock undone at the exit. A per-row int4 container's slots
 * (pairs, gate, up and down in one block, a scale a row) join the pool as they are (#2734), a slot
 * whose matrices lie apart does not; why the pool is off is named. Fake CUDA backend (its
 * page-locks counted), no GPU, no toolkit. The tier gives the chain's KV mirrors memory back
 * (qt_chain_give_back): its coldest residents, or with their addresses the residents of its
 * coldest pages, whole. Then a warm start that pools every expert, the residents too
 * (qt_chain_host_all): an expert that leaves the card, by a promotion or a give-back, is in the
 * pool already and the follow keeps them all; the page-locks running out leave the residents
 * out, not the non-residents, and the follow keeps working; a start after it follows again. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../compat.h"   /* setenv: MinGW has none */
#include "qwen36_fake_cuda.h"

#include "../qwen36_tier.c"

static int fails;
static void check(int ok, const char *what) { if (!ok) { printf("  FAIL: %s\n", what); fails++; } }

/* planar int4 per group of 64, as the engine's slots on a Qwen3.6 container */
enum { NL = 2, NE = 8, TOPK = 2, D = 64, IH = 64, MB = D * IH / 2, NSC = 2 * IH * (D / 64) + D * (IH / 64) };
static unsigned char pw[NL][NE][3 * MB];
static float sc[NL][NE][NSC];

static int pooled(int l, int e) { const void *w; const float *s; size_t a, b; return qt_chain_host(l, e, &w, &a, &s, &b); }
static int resident(int l, int e) { int r; pthread_mutex_lock(&G.mx); r = qs(l, e)->resident; pthread_mutex_unlock(&G.mx); return r; }
/* the pool is exactly the non-residents */
static int pool_is_rest(void) {
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) if (pooled(l, e) == resident(l, e)) return 0;
    return 1;
}
/* a synthetic device address for each resident's matrices (gate, up, down of slot i back to back,
 * 512 KiB each: four to a 2 MiB page), as the chain's cc_tensor_dev gives the tier */
static uintptr_t slot_page(int i, int j) { return ((uintptr_t)0x10000000 + ((uintptr_t)i * 3 + (uintptr_t)j) * 0x80000) >> 21; }
static int page_addr(const struct ColiCudaTensor *t, uintptr_t *at) {
    for (int i = 0; i < NL * NE; i++) {
        const QSlot *x = &G.slot[i];
        const struct ColiCudaTensor *m3[3] = {x->tg, x->tu, x->td};
        for (int j = 0; j < 3; j++) if (t && m3[j] == t) { *at = (uintptr_t)0x10000000 + ((uintptr_t)i * 3 + (uintptr_t)j) * 0x80000; return 1; }
    }
    return 0;
}
static void note(int l, int e, int host) {
    const unsigned char *g = pw[l][e];
    if (host) qt_note_host(l, e, g, g + MB, g + 2 * MB, sc[l][e], sc[l][e] + IH, sc[l][e] + 2 * IH);
    else qt_note_block(l, e, g, g + MB, g + 2 * MB, sc[l][e], sc[l][e] + IH, sc[l][e] + 2 * IH);
}
static void step(int layer, int a, int b) {   /* a row's routes, the misses offered as the engine's miss path does */
    int ids[2] = {a, b};
    qt_chain_count(layer, ids, 2);
    for (int k = 0; k < 2; k++) {
        int e = ids[k];
        if (e >= 0 && !qt_is_resident(layer, e))
            qt_note(layer, e, pw[layer][e], pw[layer][e] + MB, pw[layer][e] + 2 * MB, sc[layer][e], sc[layer][e] + IH, sc[layer][e] + 2 * IH);
    }
}
/* a warm start as the engine's (tier_warmstart): every expert in RAM, eight on the card, the rest page-locked;
 * all: and then the residents too, once the non-residents have theirs (its pool_all) */
static void warm(int all) {
    for (int e = 0; e < NE; e++) for (int l = 0; l < NL; l++) note(l, e, 0);
    qt_fill_wait();
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) if (!resident(l, e)) note(l, e, 1);
    if (all) qt_chain_host_all();
}
static int promote_layer0(QtPromo *pr) {   /* layer 0 routes 4 and 5 three times; the promotions, done */
    for (int t = 0; t < 3; t++) step(0, 4, 5);
    int np = qt_chain_promote(8, pr);
    for (int k = 0; k < np; k++) qt_chain_promote_done(pr[k].ci, pr[k].vi, 1);
    return np;
}
static int all_pooled(void) {
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) if (!pooled(l, e)) return 0;
    return 1;
}

/* Every expert pooled by the warm start: a promotion's victim, and an expert the KV mirrors' give-back
 * takes, is in the pool already, the follow releases nothing, and the chain still sees the residents
 * move (the epoch and the change list, which stale its staged table). The page-locks running out
 * leave the residents out, not the non-residents, and then the pool is not whole: the follow stays
 * on, as without the residents' copies. The start after it (the flag cleared at the exit) follows
 * again. */
static void every_expert_pooled(void) {
    QtPromo pr[8];
    int j, l, np, unregs, chg[16], over;
    const unsigned long long eb = 3 * MB + NSC * sizeof(float);
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts again, every expert to be pooled");
    warm(1);
    check(qt_chain_host_count() == NL * NE && fake_host_regs - fake_host_unregs == 2 * NL * NE,
          "every expert pooled: all sixteen page-locked, the eight residents too");
    check(qt_chain_host_count() == NL * NE && all_pooled() && fake_host_regs - fake_host_unregs == 2 * NL * NE &&
          G_host_bytes == NL * NE * eb && G_host_all, "every expert pooled: all sixteen page-locked, the eight residents too, their bytes counted");
    qt_chain_changes(chg, 16, &over);   /* the recording starts */
    unsigned ep = qt_chain_epoch();
    np = promote_layer0(pr);
    check(np >= 1 && !resident(pr[0].vi / NE, pr[0].vi % NE) && pooled(pr[0].vi / NE, pr[0].vi % NE),
          "every expert pooled: a victim off the card is in the pool already");
    check(qt_chain_epoch() != ep && qt_chain_changes(chg, 16, &over) == 2 * np && !over,
          "the chain still sees the promotion: the epoch moved, the change list names the victim and the newcomer");
    unregs = fake_host_unregs;
    check(qt_chain_host_follow(&j, &l) == 0 && j == 0 && l == 0 && qt_chain_host_count() == NL * NE &&
          fake_host_unregs == unregs, "every expert pooled: the follow releases nothing, the newcomers stay in the pool");

    /* the KV mirrors' give-back: the coldest residents leave the card, and are in the pool already */
    int got = 0, el[8], ee[8];
    qt_evicted_take(el, ee, 8);   /* the promotion's victims, taken */
    ep = qt_chain_epoch();
    size_t freed = qt_chain_give_back(2 * G.exp_bytes - 1, NULL);
    got = qt_evicted_take(el, ee, 8);
    check(freed == 2 * G.exp_bytes && got == 2 && !resident(el[0], ee[0]) && !resident(el[1], ee[1]) &&
          pooled(el[0], ee[0]) && pooled(el[1], ee[1]), "the give-back: two residents leave the card, both in the pool already");
    check(G.nres == 6, "the resident count follows the two give-backs after promotion");
    check(qt_chain_epoch() != ep && qt_chain_changes(chg, 16, &over) == 2 && !over,
          "the give-back: the epoch moved and the change list has the two (the chain's staged table is rebuilt from them)");
    unregs = fake_host_unregs;
    check(qt_chain_host_follow(&j, &l) == 0 && qt_chain_host_count() == NL * NE && fake_host_unregs == unregs,
          "the give-back: nothing for the follow to do");
    qt_shutdown();
    check(fake_host_unregs == fake_host_regs, "every expert pooled: the exit releases every page-lock");

    /* the page-locks run out (the driver's limit): the non-residents have theirs, the residents get what is left */
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts again, the page-locks limited");
    fake_host_reg_max = fake_host_regs - fake_host_unregs + 2 * (NE + 2);   /* the eight non-residents and two residents */
    warm(1);
    int nres = 0;
    for (int a = 0; a < NL; a++) for (int e = 0; e < NE; e++) nres += resident(a, e) && pooled(a, e);
    check(qt_chain_host_count() == NE + 2 && nres == 2, "limited: the eight non-residents and two residents page-locked");
    int rest_in = 1;
    for (int a = 0; a < NL; a++) for (int e = 0; e < NE; e++) if (!resident(a, e) && !pooled(a, e)) rest_in = 0;
    check(rest_in, "limited: no non-resident was left out for a resident");
    check(!G_host_all, "limited: the pool is not whole, the follow stays on");
    fake_host_reg_max = 0;
    np = promote_layer0(pr);
    check(np >= 1 && qt_chain_host_follow(&j, &l) == 1 && pool_is_rest(),
          "limited: the follow works as without the residents' copies: the victims join, the residents leave, the pool is the non-residents");
    qt_shutdown();
    check(fake_host_unregs == fake_host_regs, "limited: the exit releases every page-lock");

    /* the next start, the experts off the card pooled only, follows again: the flag did not outlive the tier */
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts again, the experts off the card pooled");
    warm(0);
    np = promote_layer0(pr);
    check(np >= 1 && qt_chain_host_follow(&j, &l) == 1 && j == np && l == np && pool_is_rest(),
          "the next start follows again: the victims join, the newcomers leave");
    qt_source_planar(0);
    qt_shutdown();
}

/* A GGUF's experts (qt_init_gguf, exact slots as qwen36 asks for them): the pool takes each expert's rows
 * as the file has them, gate, up and down back to back at their own layer's sizes, no scales. Every expert
 * pooled: the residents' rows too, whole, and one that leaves the card is in the pool already. */
enum { GL = 3, GE = 4, GD = 256, GI = 256 };
static const int g_tg[GL] = {16, 16, 16}, g_td[GL] = {22, 22, 21};
static const size_t g_gb[GL] = {(size_t)GI * 66, (size_t)GI * 66, (size_t)GI * 66}, g_db[GL] = {(size_t)GD * 82, (size_t)GD * 82, (size_t)GD * 110};
static void gguf_every_expert_pooled(void) {
    static unsigned char rows[GL][GE][2 * (size_t)GI * 66 + (size_t)GD * 110];
    int j, l;
    for (int a = 0; a < GL; a++) for (int e = 0; e < GE; e++) memset(rows[a][e], 0x30 + a * GE + e, sizeof rows[a][e]);
    fake_block_elems = 256;
    qt_gguf_exact_slots(1);
    /* room on the card for six of the twelve experts (two sizes of slot: the biggest's, to be sure) */
    size_t one = 2 * qt_pad256((g_gb[2] + 3 * (size_t)GI) / 4 * 4) + qt_pad256((g_db[2] + 3 * (size_t)GD) / 4 * 4);
    char gb[64]; snprintf(gb, sizeof gb, "%.15f", (double)(6 * one + one / 2) / 1073741824.0);
    setenv("CUDA_EXPERT_GB", gb, 1);
    int ok = qt_init_gguf(GL, GE, GD, GI, GE, TOPK, g_tg, g_td, g_gb, g_db, 0);
    check(ok && G.wfmt == QT_GGUF && G_exact, "GGUF: the tier starts with exact slots");
    if (!ok) { qt_gguf_exact_slots(0); return; }
    int layers[GL * GE], eids[GL * GE];
    int planned = qt_plan_fill(layers, eids, GL * GE);
    check(planned > 0 && planned < GL * GE, "GGUF: the card holds some of the experts, not all");
    for (int i = 0; i < planned; i++) {
        unsigned char *b = rows[layers[i]][eids[i]];
        qt_note_planned(layers[i], eids[i], b, b + g_gb[layers[i]], b + 2 * g_gb[layers[i]], NULL, NULL, NULL);
    }
    qt_fill_wait();
    int regs = fake_host_regs;
    for (int a = 0; a < GL; a++) for (int e = 0; e < GE; e++) if (!qt_is_resident(a, e)) {
        unsigned char *b = rows[a][e];
        qt_note_host(a, e, b, b + g_gb[a], b + 2 * g_gb[a], NULL, NULL, NULL);
    }
    check(qt_chain_host_count() == GL * GE - planned && fake_host_regs == regs + GL * GE - planned,
          "GGUF: the experts off the card page-locked, one range each (no scales)");
    qt_chain_host_all();
    int whole = 1;
    for (int a = 0; a < GL; a++) for (int e = 0; e < GE; e++) {
        const void *w; const float *sc; size_t wb, sb;
        whole = whole && qt_chain_host(a, e, &w, &wb, &sc, &sb) && w == rows[a][e] && wb == 2 * g_gb[a] + g_db[a] && sb == 0;
    }
    check(qt_chain_host_count() == GL * GE && whole, "GGUF, every expert pooled: each one's rows whole, at its own layer's size");
    int out = layers[0], oe = eids[0];
    pthread_mutex_lock(&G.mx); res_set(qs(out, oe), 0); pthread_mutex_unlock(&G.mx);   /* an expert leaves the card */
    const void *w; const float *sc; size_t wb, sb;
    check(qt_chain_host(out, oe, &w, &wb, &sc, &sb) && qt_chain_host_follow(&j, &l) == 0 && qt_chain_host_count() == GL * GE,
          "GGUF, every expert pooled: an expert that left the card is in the pool, and the follow keeps them");
    qt_shutdown();
    qt_gguf_exact_slots(0);
    fake_block_elems = 0;
}

/* qt_note_copies: the engine's bytes live for the call only (Qwen3.8's int4-g64 sidecar: an LRU whose slots
 * get recycled, an interleaved slot unpacked into a buffer of the thread's). With every expert in RAM the
 * tier still copies each one inside qt_note, so the buffer written over right after the call leaves the
 * card's copy as it was; the host pool, which would page-lock those slots, is off and says why; a start
 * after qt_shutdown keeps pointers again. */
static void note_copies(void) {
    static unsigned char buf[3 * MB]; static float bsc[NSC];
    unsigned char ref[sizeof captured]; size_t ref_len;
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1) && !qt_streaming(), "copies: every expert in RAM, the tier keeps pointers");
    fake_uploads = 0;
    qt_note(1, 3, pw[1][3], pw[1][3] + MB, pw[1][3] + 2 * MB, sc[1][3], sc[1][3] + IH, sc[1][3] + 2 * IH);
    qt_fill_wait();
    ref_len = captured_len; memcpy(ref, captured, ref_len);
    check(fake_uploads > 0 && ref_len > 0, "copies: the reference expert uploaded");
    qt_shutdown();
    qt_source_planar(1); qt_note_copies(1);   /* qt_shutdown forgets both */
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1) && qt_streaming(), "copies: every expert in RAM, the tier copies as they pass");
    check(qt_chain_host_off() && !strcmp(qt_chain_host_off(), "the engine's expert bytes live for a call only"),
          "copies: the host pool is off, by name");
    fake_uploads = 0;
    memcpy(buf, pw[1][3], sizeof buf); memcpy(bsc, sc[1][3], sizeof bsc);
    qt_note(1, 3, buf, buf + MB, buf + 2 * MB, bsc, bsc + IH, bsc + 2 * IH);
    memset(buf, 0x5a, sizeof buf); for (int i = 0; i < NSC; i++) bsc[i] = -1.f;   /* the slot recycled */
    qt_fill_wait();
    check(resident(1, 3) && captured_len == ref_len && !memcmp(captured, ref, ref_len),
          "copies: the card holds the bytes as they were at the call");
    qt_shutdown();
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1) && !qt_streaming(), "copies: qt_shutdown forgets the setting");
    qt_shutdown();
    qt_source_planar(0);
}

int main(void) {
    setenv("COLI_CUDA", "1", 1); setenv("COLI_GPUS", "0", 1);
    setenv("QT_NO_WARMSTART", "1", 1); setenv("HEAT_FILE", "", 1); setenv("COLI_PLACE", "off", 1);
    setenv("QT_UPLOAD_SYNC", "", 1);
    fake_ndev = 1; fake_host_reg_ok = 1; fake_planar_rows = 1;
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) {
        for (size_t i = 0; i < sizeof pw[l][e]; i++) pw[l][e][i] = (unsigned char)((i * 37u + (unsigned)l * 13u + (unsigned)e * 7u) & 0xFFu);
        for (int i = 0; i < NSC; i++) sc[l][e][i] = 0.25f * (float)(i + e + 1);
    }
    const unsigned long long eb = 3 * MB + NSC * sizeof(float);   /* an expert's page-locked bytes */
    size_t exp_bytes = 3 * dev_alloc_footprint(MB) + 3 * dev_alloc_footprint((NSC / 3) * sizeof(float));
    char gb[64]; snprintf(gb, sizeof gb, "%.15f", (double)(8 * exp_bytes + exp_bytes / 2) / 1073741824.0);
    setenv("CUDA_EXPERT_GB", gb, 1);

    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts (int4 gs=64, planar source)");
    warm(0);
    int chg[16], over, j, l;
    check(qt_chain_host_count() == 8 && fake_host_regs == 16 && G_host_bytes == 8 * eb,
          "warm start: the eight experts off the card page-locked (weights and scales), 16 registrations");
    check(pool_is_rest(), "warm start: the pool is the non-residents");
    check(qt_chain_host_follow(&j, &l) == 0 && j == 0 && l == 0 && fake_host_regs == 16, "nothing moved: the follow changes nothing");
    qt_chain_changes(chg, 16, &over);   /* the recording starts */

    /* the conversation: layer 0 routes 4 and 5, layer 1 routes 0 and 5, three times */
    for (int t = 0; t < 3; t++) { step(0, 4, 5); step(1, 0, 5); }
    QtPromo pr[8];
    int np = qt_chain_promote(8, pr);
    check(np == 3, "three promotions: layer 0's 4 and 5, layer 1's 5");
    if (np != 3) { printf("test_qwen36_tier_host_pool: %d failure(s)\n", fails); return 1; }
    qt_chain_promote_done(pr[0].ci, pr[0].vi, 1);
    qt_chain_promote_done(pr[1].ci, pr[1].vi, 1);
    qt_chain_promote_done(pr[2].ci, pr[2].vi, 0);   /* a copy that failed: the victim's buffers hold neither */
    check(G.nres == 7, "a failed promotion lowers the resident count by one");
    int vl[3], ve[3];
    for (int k = 0; k < 3; k++) vl[k] = pr[k].vi / NE, ve[k] = pr[k].vi % NE;
    check(!resident(vl[0], ve[0]) && !resident(vl[1], ve[1]) && !resident(vl[2], ve[2]) &&
          !pooled(vl[0], ve[0]) && !pooled(vl[1], ve[1]) && !pooled(vl[2], ve[2]),
          "before the follow: the three victims are off the card and not in the pool (a prompt chunk's layer would go to the host)");
    check(resident(pr[0].ci / NE, pr[0].ci % NE) && pooled(pr[0].ci / NE, pr[0].ci % NE),
          "before the follow: a newcomer on the card keeps its RAM page-locked");
    qt_chain_changes(chg, 16, &over);   /* the promotions' changes, read */

    int regs = fake_host_regs, unregs = fake_host_unregs;
    check(qt_chain_host_follow(&j, &l) == 1 && j == 3 && l == 2, "the follow: three victims join the pool, the two newcomers on the card leave it");
    check(pool_is_rest(), "after the follow: the pool is the non-residents (the failed pair's newcomer stays in it)");
    check(qt_chain_host_count() == 9 && G_host_bytes == 9 * eb, "nine in the pool (8 - 2 + 3), its bytes counted");
    check(fake_host_regs == regs + 6 && fake_host_unregs == unregs + 4, "six registrations (three experts) and four releases (two)");
    check(qt_chain_changes(chg, 16, &over) == 0 && over == 0, "the follow moves no resident: no change for the chain's table");
    check(qt_chain_host_follow(&j, &l) == 0 && j == 0 && l == 0 && fake_host_regs == regs + 6, "a second follow changes nothing");

    /* the page-lock refused: nothing joins, nothing is left locked */
    for (int t = 0; t < 3; t++) step(0, 6, 7);
    np = qt_chain_promote(8, pr);
    check(np >= 1, "another promotion");
    for (int k = 0; k < np; k++) qt_chain_promote_done(pr[k].ci, pr[k].vi, 1);
    fake_host_reg_ok = 0;
    regs = fake_host_regs; unregs = fake_host_unregs;
    qt_chain_host_follow(&j, &l);
    check(j == 0 && l == np && fake_host_regs == regs && fake_host_unregs == unregs + 2 * np,
          "the page-lock refused: no victim joins, the newcomers still leave");
    check(!pooled(pr[0].vi / NE, pr[0].vi % NE) && qt_chain_host_count() == 9 - np, "the victim stays out, the count says so");
    fake_host_reg_ok = 1;
    check(qt_chain_host_follow(&j, &l) == 1 && j == np && l == 0 && pool_is_rest(), "the next follow takes them");

    /* the weights locked, the scales refused: the weights are released, two page-locks an expert in the pool */
    for (int t = 0; t < 3; t++) step(1, 6, 7);
    np = qt_chain_promote(8, pr);
    check(np >= 1, "a promotion in the other layer");
    for (int k = 0; k < np; k++) qt_chain_promote_done(pr[k].ci, pr[k].vi, 1);
    fake_host_reg_bytes = 3 * MB;
    qt_chain_host_follow(&j, &l);
    check(j == 0 && l == np && !pooled(pr[0].vi / NE, pr[0].vi % NE), "the scales refused: no victim joins, the newcomers leave");
    check(fake_host_regs - fake_host_unregs == 2 * qt_chain_host_count(), "the scales refused: no weights left page-locked");
    fake_host_reg_bytes = 0;
    check(qt_chain_host_follow(&j, &l) == 1 && j == np && l == 0 && pool_is_rest() &&
          fake_host_regs - fake_host_unregs == 2 * qt_chain_host_count(), "the next follow takes them");

    qt_shutdown();
    check(fake_host_unregs == fake_host_regs, "the exit releases every page-lock the pool took");

    /* COLI_CUDA_HOST_POOL=0: no pool, and the follow leaves it so */
    setenv("COLI_CUDA_HOST_POOL", "0", 1);
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts again, the pool off");
    regs = fake_host_regs;
    warm(1);   /* asked to pool every expert too: nothing, the pool being off */
    for (int t = 0; t < 3; t++) step(0, 4, 5);
    np = qt_chain_promote(8, pr);
    for (int k = 0; k < np; k++) qt_chain_promote_done(pr[k].ci, pr[k].vi, 1);
    check(qt_chain_host_follow(&j, &l) == 0 && j == 0 && l == 0 && qt_chain_host_count() == 0 && fake_host_regs == regs,
          "COLI_CUDA_HOST_POOL=0: nothing page-locked, before or after");
    check(qt_chain_host_off() && !strcmp(qt_chain_host_off(), "COLI_CUDA_HOST_POOL=0"), "COLI_CUDA_HOST_POOL=0: the startup names it");
    qt_source_planar(0);
    qt_shutdown();
    setenv("COLI_CUDA_HOST_POOL", "", 1);

    /* a per-row int4 container (#2734): the slot's pairs as the residents' tensors hold them, gate, up and
     * down in one block, a scale a row (IH, IH, D); the pool takes them as they are, not planar */
    check(qt_init(NL, NE, D, IH, NE, TOPK, 0, 1), "tier starts (int4 per row, pairs)");
    for (int e = 0; e < NE; e++) for (int l = 0; l < NL; l++) note(l, e, 0);
    qt_fill_wait();
    regs = fake_host_regs;
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++)
        if (!resident(l, e)) { const unsigned char *g = pw[l][e]; qt_note_host(l, e, g, g + MB, g + 2 * MB, sc[l][e], sc[l][e] + IH, sc[l][e] + 2 * IH); }
    {
        const void *w; const float *s; size_t a = 0, b = 0; int lo = -1, eo = -1;
        for (int l = 0; l < NL && lo < 0; l++) for (int e = 0; e < NE; e++) if (!resident(l, e)) { lo = l; eo = e; break; }
        check(qt_chain_host_count() == 8 && fake_host_regs == regs + 16 && pool_is_rest(),
              "per row: the eight experts off the card page-locked, the pool the non-residents");
        check(lo >= 0 && qt_chain_host(lo, eo, &w, &a, &s, &b) && w == pw[lo][eo] && a == 3 * MB && s == sc[lo][eo] &&
              b == (2 * IH + D) * sizeof(float), "per row: an expert's block and its row scales (2 IH + D), as the slot holds them");
        check(!qt_chain_host_planar() && !qt_chain_host_off(), "per row: the pool is on, its int4 in pairs");
        /* every expert pooled: a resident's copy goes in as the slot holds it, pairs and row scales */
        qt_chain_host_all();
        int ro = -1, rr = -1;
        for (int l = 0; l < NL && ro < 0; l++) for (int e = 0; e < NE; e++) if (resident(l, e)) { ro = l; rr = e; break; }
        check(qt_chain_host_count() == NL * NE && all_pooled() && ro >= 0 && qt_chain_host(ro, rr, &w, &a, &s, &b) &&
              w == pw[ro][rr] && a == 3 * MB && s == sc[ro][rr] && b == (2 * IH + D) * sizeof(float),
              "per row, every expert pooled: a resident's block and its row scales, as the slot holds them");
    }
    qt_shutdown();
    check(fake_host_unregs == fake_host_regs, "per row: the exit releases every page-lock");

    /* the three matrices apart (the slot's old layout): each such expert is refused */
    check(qt_init(NL, NE, D, IH, NE, TOPK, 0, 1), "tier starts again (per row)");
    for (int e = 0; e < NE; e++) for (int l = 0; l < NL; l++) note(l, e, 0);
    qt_fill_wait();
    regs = fake_host_regs;
    static unsigned char apart[3][MB];   /* up after down: not the block the pool copies */
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++)
        if (!resident(l, e)) qt_note_host(l, e, apart[0], apart[2], apart[1], sc[l][e], sc[l][e] + IH, sc[l][e] + 2 * IH);
    check(qt_chain_host_count() == 0 && fake_host_regs == regs, "gate, up and down in three allocations: nothing page-locked");
    qt_shutdown();

    /* memory back for the chain's KV mirrors (qt_chain_give_back, #2734): the coldest residents
     * leave the card, their tensors freed, the budget down by as much; the CPU's rebuild list has
     * them, the chain sees the move, and the next follow takes them into the pool */
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts (planar), for the give-back");
    warm(0);
    {
        int hot[2], nh = 0;
        for (int e = 0; e < NE && nh < 2; e++) if (resident(0, e)) hot[nh++] = e;
        for (int t = 0; t < 4; t++) step(0, hot[0], hot[1]);   /* this conversation's routes */
        int frees = fake_tensor_frees, res0 = 0, res1 = 0;
        unsigned ep = qt_chain_epoch();
        size_t bud = G.budget[0], used = G.used[0], eb = G.exp_bytes;
        for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) res0 += resident(l, e);
        size_t got = qt_chain_give_back(2 * eb - 1, NULL);
        for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) res1 += resident(l, e);
        check(got == 2 * eb && res1 == res0 - 2 && fake_tensor_frees == frees + 6,
              "give back two experts' bytes less one: two residents leave, their three tensors freed");
        check(resident(0, hot[0]) && resident(0, hot[1]), "the conversation's experts stay on the card");
        check(G.used[0] == used - 2 * eb && G.budget[0] == bud - 2 * eb, "used and budget down by what left");
        check(qt_chain_epoch() != ep, "the chain sees the residents moved");
        int el[8], ee[8];
        check(qt_evicted_take(el, ee, 8) == 2 && !resident(el[0], ee[0]) && !resident(el[1], ee[1]),
              "the CPU's rebuild list has the two");
        check(!pooled(el[0], ee[0]) && qt_chain_host_follow(&j, &l) == 1 && j == 2 && pool_is_rest(),
              "the next follow takes them into the host pool");
        check(qt_chain_give_back(0, NULL) == 0 && fake_tensor_frees == frees + 6, "nothing asked, nothing back");
    }
    qt_shutdown();

    /* by page (an address for each matrix): the driver packs the 512 KiB matrices four to a 2 MiB
     * page and releases a page only when it is empty, so the residents go by page: every resident
     * with a matrix in the picked page, and no other; the conversation's experts stay */
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts (planar), for the give-back by page");
    warm(0);
    {
        int hot[2], nh = 0;
        for (int e = 0; e < NE && nh < 2; e++) if (resident(1, e)) hot[nh++] = e;
        for (int t = 0; t < 4; t++) step(1, hot[0], hot[1]);
        int frees = fake_tensor_frees, res0 = 0, res1 = 0;
        for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) res0 += resident(l, e);
        uint8_t was[NL * NE];
        for (int i = 0; i < NL * NE; i++) was[i] = (uint8_t)resident(i / NE, i % NE);
        size_t got = qt_chain_give_back(1, page_addr);
        for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) res1 += resident(l, e);
        int out = res0 - res1;
        uintptr_t pgs[3 * NL * NE]; int npg = 0, ok_page = out > 0;
        for (int i = 0; i < NL * NE; i++) if (was[i] && !resident(i / NE, i % NE))
            for (int j = 0; j < 3; j++) pgs[npg++] = slot_page(i, j);
        /* one page every resident that left has a matrix in */
        uintptr_t common = 0; int found = 0;
        for (int a = 0; a < npg && !found; a++) {
            int all = 1;
            for (int i = 0; i < NL * NE && all; i++) if (was[i] && !resident(i / NE, i % NE))
                all = slot_page(i, 0) == pgs[a] || slot_page(i, 1) == pgs[a] || slot_page(i, 2) == pgs[a];
            if (all) { common = pgs[a]; found = 1; }
        }
        ok_page = ok_page && found;
        for (int i = 0; i < NL * NE && ok_page; i++)   /* nothing left on the card with a matrix there */
            if (resident(i / NE, i % NE)) for (int j = 0; j < 3; j++) ok_page = ok_page && slot_page(i, j) != common;
        check(ok_page && got == (size_t)out * G.exp_bytes && fake_tensor_frees == frees + 3 * out,
              "by page: the residents of one page leave, all of them and no other, their tensors freed");
        check(resident(1, hot[0]) && resident(1, hot[1]), "by page: the conversation's experts stay on the card");
    }
    qt_shutdown();
    qt_source_planar(0);

    /* a planar container's pool says so; the RAM short of every expert turns it off, by name */
    qt_source_planar(1);
    check(qt_init(NL, NE, D, IH, NE, TOPK, 64, 1), "tier starts (planar)");
    warm(0);
    check(qt_chain_host_count() == 8 && qt_chain_host_planar() && !qt_chain_host_off(), "planar: the pool is on, its int4 planar");
    qt_shutdown();
    check(qt_init(NL, NE, D, IH, NE / 2, TOPK, 64, 1), "tier starts with the RAM holding half of a layer's experts");
    check(qt_chain_host_off() && !strcmp(qt_chain_host_off(), "the RAM holds fewer than every expert"), "the RAM short: the startup names it");
    qt_source_planar(0);
    qt_shutdown();

    every_expert_pooled();
    gguf_every_expert_pooled();
    note_copies();

    if (fails) { printf("test_qwen36_tier_host_pool: %d failure(s)\n", fails); return 1; }
    printf("OK test_qwen36_tier_host_pool: after promotions the host pool is the non-residents again, every page-lock released at the exit; a per-row container's pairs join it; memory back from the coldest residents, or by page; every expert pooled, the residents too, when the warm start says so; an engine's bytes for the call only copied as they pass\n");
    return 0;
}
