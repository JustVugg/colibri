/* spec_draft.h on its own: what prompt lookup proposes, and what the gate decides.
 *
 *   lookup  the longest suffix wins over a shorter one, the most recent occurrence
 *           over an older one, the proposal stops at the history's end (a
 *           continuation that runs into the suffix itself is fine), k caps it,
 *           min_n and max_n bound the n-gram, and nothing is proposed without an
 *           earlier occurrence or a token after it;
 *   gate    the expected tokens E(k) and the value of a depth follow the formula
 *           in the header; acceptance moves toward what was judged (and only the
 *           judged positions move); a measured forward cost replaces the fitted
 *           line; drafting stops when the measured cost outweighs the acceptance,
 *           comes back through the probe (sooner while the deeper verify's cost is
 *           unmeasured), and a plain step is forced after SPEC_REFRESH forwards
 *           without one; off drafts every proposal in full.
 *
 * cc -O2 tests/test_spec_draft.c -o tests/test_spec_draft -lm && ./tests/test_spec_draft */
#include <math.h>
#include <stdio.h>
#include "../spec_draft.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int same(const int *a, const int *b, int n) { for (int i = 0; i < n; i++) if (a[i] != b[i]) return 0; return 1; }

static void test_lookup(void) {
    int out[8] = {0};
    /* the suffix "3 4" occurred at 2..3 and is followed by 5 6 7 */
    int h1[] = {1, 2, 3, 4, 5, 6, 7, 9, 3, 4};
    int n = spec_lookup(h1, 10, 2, 4, 5, out);
    int w1[] = {5, 6, 7, 9, 3};
    CHECK(n == 5 && same(out, w1, 5), "bigram continuation: n=%d", n);
    n = spec_lookup(h1, 10, 2, 4, 2, out);
    CHECK(n == 2 && out[0] == 5 && out[1] == 6, "k caps the proposal: n=%d", n);
    /* the most recent earlier occurrence wins: "8 9" at 0 (then 1) and at 3 (then 2) */
    int h2[] = {8, 9, 1, 8, 9, 2, 0, 8, 9};
    n = spec_lookup(h2, 9, 2, 4, 3, out);
    CHECK(n == 3 && out[0] == 2 && out[1] == 0 && out[2] == 8, "most recent occurrence: n=%d first %d", n, out[0]);
    /* the longest suffix wins: "7 8 9" occurs once (then 5), "8 9" more recently (then 6) */
    int h3[] = {7, 8, 9, 5, 1, 8, 9, 6, 2, 7, 8, 9};
    n = spec_lookup(h3, 12, 2, 4, 1, out);
    CHECK(n == 1 && out[0] == 5, "longest suffix: n=%d got %d", n, out[0]);
    n = spec_lookup(h3, 12, 2, 2, 1, out);
    CHECK(n == 1 && out[0] == 6, "max_n 2 takes the bigram: n=%d got %d", n, out[0]);
    /* a periodic history: the continuation runs up to the end of the history */
    int h4[] = {1, 2, 1, 2, 1, 2};
    n = spec_lookup(h4, 6, 2, 4, 5, out);
    CHECK(n >= 1 && out[0] == 1, "periodic: n=%d first %d", n, out[0]);
    for (int i = 0; i < n; i++) CHECK(out[i] == (i % 2 ? 2 : 1), "periodic token %d = %d", i, out[i]);
    /* nothing to find: no earlier occurrence, a history too short, min_n above what matches */
    int h5[] = {1, 2, 3, 4, 5};
    CHECK(spec_lookup(h5, 5, 2, 4, 5, out) == 0, "no repeat, no proposal");
    CHECK(spec_lookup(h5, 1, 1, 4, 5, out) == 0, "one token, no proposal");
    int h6[] = {4, 1, 2, 4};   /* unigram 4 repeats, no bigram does */
    CHECK(spec_lookup(h6, 4, 2, 4, 5, out) == 0, "min_n 2: a unigram match is not enough");
    n = spec_lookup(h6, 4, 1, 4, 5, out);
    CHECK(n == 3 && out[0] == 1 && out[1] == 2 && out[2] == 4, "min_n 1: the unigram's continuation, n=%d", n);
    CHECK(spec_lookup(h1, 10, 2, 4, 0, out) == 0, "k 0");
}

static void test_gate(void) {
    SpecGate g;
    spec_gate_init(&g, 0);
    double e;
    /* the priors: MTP 0.8, 0.6, 0.5; no forward measured, rho = SPEC_RHO0 */
    double v1 = spec_gate_value(&g, SPEC_SRC_MTP, 1, &e);
    CHECK(fabs(e - 1.8) < 1e-12 && fabs(v1 - 1.8 / (1.0 + SPEC_RHO0)) < 1e-12, "E(1) %g value %g", e, v1);
    double v3 = spec_gate_value(&g, SPEC_SRC_MTP, 3, &e);
    CHECK(fabs(e - (1 + 0.8 + 0.48 + 0.24)) < 1e-12 && fabs(v3 - e / (1.0 + 3 * SPEC_RHO0)) < 1e-12, "E(3) %g value %g", e, v3);
    CHECK(spec_gate_value(&g, SPEC_SRC_MTP, 0, NULL) == 1.0, "a plain step is worth 1");
    /* acceptance moves toward what was judged, and only the judged positions move */
    double a0 = g.acc[SPEC_SRC_LOOKUP][0], a2 = g.acc[SPEC_SRC_LOOKUP][2];
    spec_gate_result(&g, SPEC_SRC_LOOKUP, 2, 1);   /* draft 1 stood, draft 2 did not, 3+ unseen */
    CHECK(g.acc[SPEC_SRC_LOOKUP][0] > a0 && g.acc[SPEC_SRC_LOOKUP][1] < 0.5 && g.acc[SPEC_SRC_LOOKUP][2] == a2,
          "judged positions: %g %g %g", g.acc[SPEC_SRC_LOOKUP][0], g.acc[SPEC_SRC_LOOKUP][1], g.acc[SPEC_SRC_LOOKUP][2]);
    CHECK(g.prop[SPEC_SRC_LOOKUP][0] == 1 && g.hit[SPEC_SRC_LOOKUP][0] == 1 && g.prop[SPEC_SRC_LOOKUP][1] == 1 &&
          g.hit[SPEC_SRC_LOOKUP][1] == 0 && g.prop[SPEC_SRC_LOOKUP][2] == 0, "counts");
    /* measured costs: a row that costs nothing extra makes every depth pay */
    spec_gate_init(&g, 0);
    for (int i = 0; i < 4; i++) { spec_gate_forward(&g, 1, 0.100); spec_gate_forward(&g, 4, 0.100); }
    CHECK(fabs(spec_gate_rows_cost(&g, 4) - 1.0) < 1e-9 && g.rho < 0.1 + 1e-9, "free rows: cost %g rho %g",
          spec_gate_rows_cost(&g, 4), g.rho);
    double v;
    CHECK(spec_gate_pick(&g, SPEC_SRC_MTP, 3, &v) == 3 && v > 2.0, "free rows: the deepest verify (value %g)", v);
    /* rows that cost a full forward each, with 50% acceptance, never pay */
    spec_gate_init(&g, 0);
    for (int i = 0; i < 8; i++) {
        spec_gate_forward(&g, 1, 0.1);
        for (int r = 2; r <= 6; r++) spec_gate_forward(&g, r, 0.1 * r);
        spec_gate_result(&g, SPEC_SRC_LOOKUP, 1, 0);
        spec_gate_result(&g, SPEC_SRC_LOOKUP, 2, 1);
    }
    int picked = 0, probes = 0;
    for (int i = 0; i < SPEC_PROBE * 3; i++) {
        int k = spec_gate_pick(&g, SPEC_SRC_LOOKUP, 5, &v);
        if (k) { picked++; CHECK(k == 1, "a probe drafts one deeper than the best (0), got %d", k); }
        spec_gate_forward(&g, 1, 0.1);   /* the plain steps keep T(1) fresh */
    }
    probes = (int)g.probes[SPEC_SRC_LOOKUP];
    CHECK(picked == 3 && probes == 3, "costly rows: only the probes draft (%d picked, %d probes)", picked, probes);
    /* a deeper verify whose cost is barely measured is probed every SPEC_PROBE_NEW picks */
    spec_gate_init(&g, 0);
    for (int i = 0; i < 8; i++) { spec_gate_forward(&g, 1, 0.1); spec_gate_forward(&g, 2, 0.13); spec_gate_result(&g, SPEC_SRC_MTP, 2, 1); }
    int deeper = 0;
    for (int i = 0; i < 16; i++) {
        int k = spec_gate_pick(&g, SPEC_SRC_MTP, 3, NULL);
        if (k == 2) deeper++;
        CHECK(k == 1 || k == 2, "best 1 or its probe, got %d", k);
    }
    CHECK(deeper == 16 / SPEC_PROBE_NEW, "an unmeasured depth probed every %d picks: %d probes in 16", SPEC_PROBE_NEW, deeper);
    /* T(1) is kept measured: SPEC_REFRESH forwards without a plain step force one */
    spec_gate_init(&g, 0);
    spec_gate_forward(&g, 1, 0.1);
    for (int i = 0; i < SPEC_REFRESH; i++) spec_gate_forward(&g, 3, 0.11);
    CHECK(spec_gate_pick(&g, SPEC_SRC_MTP, 3, NULL) == 0, "a plain step after %d verifies", SPEC_REFRESH);
    spec_gate_forward(&g, 1, 0.1);
    CHECK(spec_gate_pick(&g, SPEC_SRC_MTP, 3, NULL) > 0, "drafting again once T(1) is fresh");
    /* the extra cost of a source's deeper drafts counts */
    spec_gate_init(&g, 0);
    spec_gate_forward(&g, 1, 0.1); spec_gate_forward(&g, 3, 0.1);
    double before = spec_gate_value(&g, SPEC_SRC_MTP, 2, NULL);
    spec_gate_draft_cost(&g, SPEC_SRC_MTP, 0.05);
    double after = spec_gate_value(&g, SPEC_SRC_MTP, 2, NULL);
    CHECK(after < before && fabs(before / after - 1.5) < 1e-9, "draft cost: %g -> %g", before, after);
    /* off: every proposal in full */
    spec_gate_init(&g, 1);
    for (int i = 0; i < 4; i++) spec_gate_forward(&g, 6, 10.0);
    CHECK(spec_gate_pick(&g, SPEC_SRC_LOOKUP, 5, NULL) == 5, "gate off drafts the whole proposal");
}

/* spec_gate_pick_p: the depth from this step's own estimates, through the bins */
static void test_gate_p(void) {
    SpecGate g; spec_gate_init(&g, 0);
    /* a row costs a third of a plain step */
    spec_gate_forward(&g, 1, 1.0);
    for (int n = 2; n <= 6; n++) for (int i = 0; i < 4; i++) spec_gate_forward(&g, n, 1.0 + (n - 1) / 3.0);
    const float sure[5] = {0.97f, 0.96f, 0.95f, 0.95f, 0.94f}, doubt[5] = {0.05f, 0.04f, 0.03f, 0.02f, 0.02f};
    const float mixed[5] = {0.95f, 0.92f, 0.05f, 0.9f, 0.9f};
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 5, sure, NULL) == 5, "sure drafts: every one verified");
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 5, doubt, NULL) == 0, "doubtful drafts: a plain step");
    int k = spec_gate_pick_p(&g, SPEC_SRC_MTP, 5, mixed, NULL);
    CHECK(k == 2, "the third draft is doubtful: the first two only, got %d", k);
    /* while drafting: the newest draft worth its row or not, and whether a next draft can pass */
    CHECK(spec_gate_deeper_p(&g, SPEC_SRC_MTP, 1, mixed), "a likely first: write a second");
    CHECK(!spec_gate_deeper_p(&g, SPEC_SRC_MTP, 1, doubt), "a doubtful first: no second can pass");
    CHECK(spec_gate_deeper_p(&g, SPEC_SRC_MTP, 2, mixed), "two likely drafts: write a third");
    CHECK(!spec_gate_deeper_p(&g, SPEC_SRC_MTP, 3, mixed), "a doubtful third: no fourth");
    /* draft cost is already spent when spec_gate_pick_p judges the drafts in hand */
    spec_gate_draft_cost(&g, SPEC_SRC_MTP, 0.5);
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 5, mixed, NULL) == 2, "spent draft cost does not shrink pick_p");
    /* the next draft, as likely as the best bin, must beat both n drafts and a plain step */
    const float edge[1] = {0.35f}, mid[1] = {0.55f}, low[1] = {0.45f};
    CHECK(!spec_gate_deeper_p(&g, SPEC_SRC_MTP, 1, edge), "a second draft beats a plain step, not one draft: none");
    CHECK(spec_gate_deeper_p(&g, SPEC_SRC_MTP, 1, mid), "a middling first: a second from the best bin can pass");
    SpecGate h; spec_gate_init(&h, 0);   /* two rows cost almost what three do */
    spec_gate_forward(&h, 1, 1.0);
    for (int i = 0; i < 4; i++) { spec_gate_forward(&h, 2, 1.9); spec_gate_forward(&h, 3, 2.0); }
    CHECK(!spec_gate_deeper_p(&h, SPEC_SRC_MTP, 1, low), "a second draft beats one draft, not a plain step: none");
    const float unknown[3] = {0.9f, -1.0f, 0.9f};
    CHECK(spec_gate_deeper_p(&g, SPEC_SRC_MTP, 3, unknown), "an estimate missing: keep drafting");
    /* the bins learn: drafts the source calls sure that fail drag their bin down */
    int b = spec_gate_pbin(0.95f);
    double r0 = g.pb[SPEC_SRC_MTP][b];
    for (int i = 0; i < 40; i++) spec_gate_result_p(&g, SPEC_SRC_MTP, 1, 0, sure);
    CHECK(g.pb[SPEC_SRC_MTP][b] < 0.2 && g.pb[SPEC_SRC_MTP][b] < r0, "a bin that keeps failing: %g -> %g", r0, g.pb[SPEC_SRC_MTP][b]);
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 5, sure, NULL) == 0 || g.probes[SPEC_SRC_MTP] > 0,
          "a calibrated bin of failures: no verify (but the probe)");
    CHECK(g.prop[SPEC_SRC_MTP][0] == 40 && g.hit[SPEC_SRC_MTP][0] == 0, "the position counts follow too");
    CHECK(spec_gate_pbin(-1.0f) == 0 && spec_gate_pbin(2.0f) == SPEC_PBINS - 1 && spec_gate_pbin(0.0f / 0.0f) == 0,
          "estimates outside [0, 1] and NaN clamp to the ends");
    /* a source's cost before any draft (a drafter's block): none told, the value as before; told, every
     * depth dearer by it, so drafts that paid without it can lose to a plain step */
    {
        SpecGate a, b; spec_gate_init(&a, 0); spec_gate_init(&b, 0);
        spec_gate_forward(&a, 1, 1.0); spec_gate_forward(&b, 1, 1.0);
        spec_gate_forward(&a, 2, 1.1); spec_gate_forward(&b, 2, 1.1);
        double e = 0, v0 = spec_gate_value(&a, SPEC_SRC_MTP, 1, &e);
        CHECK(v0 == e / 1.1 && v0 > 1.0, "no block told: value %g", v0);
        spec_gate_pre_cost(&b, SPEC_SRC_MTP, 3.0);
        double v1 = spec_gate_value(&b, SPEC_SRC_MTP, 1, NULL);
        CHECK(v1 == e / (1.1 + 3.0) && v1 < 1.0, "a block of three steps: value %g", v1);
        CHECK(spec_gate_value(&b, SPEC_SRC_LOOKUP, 1, NULL) == spec_gate_value(&a, SPEC_SRC_LOOKUP, 1, NULL), "the other source's value is its own");
        CHECK(spec_gate_pick(&a, SPEC_SRC_MTP, 1, NULL) == 1 && spec_gate_pick(&b, SPEC_SRC_MTP, 1, NULL) == 0, "the pick follows");
    }
    /* a gate carried into the next generation: the acceptance, rho and the costs stay; T(1) is asked
     * again by a plain step first, the report counts start over */
    {
        SpecGate a, b; spec_gate_init(&a, 0); spec_gate_init(&b, 0);
        spec_gate_forward(&a, 1, 1.0);
        for (int i = 0; i < 20; i++) { spec_gate_forward(&a, 3, 1.1); spec_gate_result(&a, SPEC_SRC_MTP, 2, 2); }
        spec_gate_draft_cost(&a, SPEC_SRC_MTP, 0.01); spec_gate_pre_cost(&a, SPEC_SRC_MTP, 0.02);
        spec_gate_carry(&b, &a);
        CHECK(b.acc[SPEC_SRC_MTP][0] == a.acc[SPEC_SRC_MTP][0] && b.acc[SPEC_SRC_MTP][0] > 0.9 && b.rho == a.rho && b.rho < 0.1 &&
              b.d[SPEC_SRC_MTP] == 0.01 && b.pre[SPEC_SRC_MTP] == 0.02, "carry: acceptance, rho and costs kept");
        CHECK(b.verifies[SPEC_SRC_MTP] == 0 && b.prop[SPEC_SRC_MTP][0] == 0 && b.hit[SPEC_SRC_MTP][0] == 0, "carry: the counts start over");
        CHECK(b.t_w[1] == 0.0 && b.t_w[3] == 1.0 && b.t[3] == a.t[3], "carry: T(1) to measure again, T(3) one old measurement");
        CHECK(spec_gate_rows_cost(&b, 3) == 1.0 + 2 * b.rho, "carry: rows priced by the kept rho until T(1) is back");
        CHECK(spec_gate_pick(&b, SPEC_SRC_MTP, 2, NULL) == 0, "carry: the first pick is the plain step");
        spec_gate_forward(&b, 1, 2.0);
        CHECK(spec_gate_pick(&b, SPEC_SRC_MTP, 2, NULL) == 2, "carry: then the drafts, without relearning");
        spec_gate_forward(&b, 3, 2.4);
        CHECK(b.t[3] > 1.7499 && b.t[3] < 1.7501, "carry: a new T(3) weighs as much as all the old ones");
        SpecGate o; spec_gate_init(&o, 1); spec_gate_carry(&o, &a);
        CHECK(o.off == 1, "carry: the gate's own off stays");
    }
    /* off, or no estimates: every draft */
    spec_gate_init(&g, 1);
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 4, doubt, NULL) == 4, "gate off: every draft");
    CHECK(spec_gate_deeper_p(&g, SPEC_SRC_MTP, 3, doubt), "gate off: every draft written");
    spec_gate_init(&g, 0);
    CHECK(spec_gate_pick_p(&g, SPEC_SRC_MTP, 4, NULL, NULL) == 4, "no estimates: every draft");
}

static void test_suffix_graph(void) {
    /* Incremental suffix-graph drafting: repeated 6-token motif followed by 100,101,102 */
    int h[64];
    int pat[9] = {11, 22, 33, 44, 55, 66, 100, 101, 102};
    int len = 0;
    for (int r = 0; r < 3; r++)
        for (int i = 0; i < 9; i++) h[len++] = pat[i];
    /* Append the 6-token suffix and check incremental suffix-graph draft */
    for (int i = 0; i < 6; i++) h[len++] = pat[i];
    int out[8] = {0};
    int n = spec_lookup_graph(h, len, 2, 4, 4, out);
    CHECK(n >= 3 && out[0] == 100 && out[1] == 101 && out[2] == 102,
          "suffix graph drafts motif continuation (got n=%d: %d,%d,%d)", n, out[0], out[1], out[2]);
    /* Incremental +1 append keeps matching without full reset */
    h[len++] = 100;
    n = spec_lookup_graph(h, len, 2, 4, 3, out);
    CHECK(n >= 2 && out[0] == 101 && out[1] == 102,
          "suffix graph incremental +1 step (got n=%d: %d,%d)", n, out[0], out[1]);
}

int main(void) {
    test_lookup();
    test_suffix_graph();
    test_gate();
    test_gate_p();
    if (fails) { printf("test_spec_draft: %d failure(s)\n", fails); return 1; }
    printf("test_spec_draft: prompt lookup and the gate behave as spec_draft.h says\n");
    return 0;
}
