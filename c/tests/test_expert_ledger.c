/* test_expert_ledger: the interest ledger's plan and its measured precision (expert_ledger.h) */
#include <stdio.h>
#include "../expert_ledger.h"

static int fails;
static void ck(int ok, const char *what) { if (!ok) { fprintf(stderr, "FAIL %s\n", what); fails++; } }
static int have_odd(void *ctx, int eid) { (void)ctx; return eid % 2; }

int main(void) {
    ExpertLedger el;
    ck(el_init(&el, 4, 6, 64, 0.3f), "init");
    /* the prior: every source and rank at one half, the first plan reads in the router's order */
    int pred[6] = {10, 12, 14, 16, 18, 20}, out[8];
    int n = el_plan(&el, 1, pred, 6, NULL, NULL, out, 8);
    ck(n == 6 && out[0] == 10 && out[5] == 20, "prior: the router's order, every rank read");
    /* the layer routes {10, 12, 30, 31, 32, 33}: ranks 0 and 1 right, 2..5 wrong, many times over */
    int chosen[6] = {10, 12, 30, 31, 32, 33};
    for (int t = 0; t < 200; t++) {
        el_plan(&el, 1, pred, 6, NULL, NULL, out, 8);
        el_resolve(&el, 1, chosen, 6);
    }
    ck(el_p(&el, EL_ROUTER, 0) > 0.9f && el_p(&el, EL_ROUTER, 1) > 0.9f, "ranks always chosen near 1");
    ck(el_p(&el, EL_ROUTER, 2) < 0.1f && el_p(&el, EL_ROUTER, 5) < 0.1f, "ranks never chosen near 0");
    n = el_plan(&el, 1, pred, 6, NULL, NULL, out, 8);
    /* the router's 10 and 12, and the token before's 30..33 (repeat ranks 2..5 were always chosen) */
    int got10 = 0, got14 = 0, got30 = 0;
    for (int i = 0; i < n; i++) { got10 |= out[i] == 10; got14 |= out[i] == 14; got30 |= out[i] == 30; }
    ck(got10 && got30 && !got14, "the floor leaves the ranks that miss; the repeat source adds the token before's");
    ck(n >= 2 && (out[0] == 10 || out[0] == 12 || out[0] == 30 || out[0] == 31), "likeliest first");
    /* resident experts are scored but not read */
    int pred2[6] = {11, 12, 13, 14, 15, 16};
    n = el_plan(&el, 2, pred2, 6, have_odd, NULL, out, 8);
    int odd = 0; for (int i = 0; i < n; i++) odd |= out[i] % 2;
    ck(!odd, "resident (odd) experts not read");
    ck(el.p_n >= 6, "every candidate scored, resident or not");
    /* at most max */
    ExpertLedger e2; el_init(&e2, 2, 6, 64, 0.0f);
    n = el_plan(&e2, 0, pred, 6, NULL, NULL, out, 3);
    ck(n == 3, "at most max reads");
    /* two sources naming one expert combine: more likely than either */
    ExpertLedger e3; el_init(&e3, 2, 2, 64, 0.0f);
    int c3[2] = {7, 8};
    el_resolve(&e3, 0, c3, 2);   /* the token before chose 7, 8 at layer 0 */
    int p3[2] = {7, 9};
    n = el_plan(&e3, 0, p3, 2, NULL, NULL, out, 4);
    ck(n == 3 && out[0] == 7, "an expert two sources name comes first");
    el_free(&el); el_free(&e2); el_free(&e3);
    if (fails) { fprintf(stderr, "test_expert_ledger: %d failure(s)\n", fails); return 1; }
    puts("test_expert_ledger: ok");
    return 0;
}
