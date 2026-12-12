/* The CUDA tier with int4 experts and group scales (an int4-g64 sidecar: qt_init's expert_gs), on the fake backend:
 *   - with the arena (the default where the backend has coli_cuda_tensor_upload_g_at): one device allocation, a slot an
 *     expert of its bytes (each matrix's weights, then its scales, at 256-byte boundaries), every expert uploaded into a
 *     slot, a victim's slot taken by the newcomer;
 *   - without it (an older backend, QT_INT4_ARENA=0, or the allocation refused): an expert costs what six device
 *     allocations take, the allocator's rounding included (3.33 MB against 2.64 for Qwen3.8-Flash-Next's experts). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../compat.h"
#include "qwen36_fake_cuda.h"

#include "../qwen36_tier.c"

static int fails;
static void check(int ok, const char *what) {
    if (!ok) { printf("  FAIL: %s\n", what); fails++; }
}
static void drain(int want) {
    for (int i = 0; i < 1000 && fake_uploads < want; i++) {
        struct timespec ts = {0, 2000000};
        nanosleep(&ts, NULL);
    }
}

enum { NL = 2, NE = 4, D = 2560, IH = 640, GS = 64, TOPK = 2 };

static void run(int arena, int absent, int refused) {
    printf("%s\n", arena ? "the int4 arena:" : absent ? "an older backend:" : refused ? "the arena refused:" : "QT_INT4_ARENA=0:");
    fake_g_at_absent = absent; fake_alloc_fail = refused;
    if (!arena && !absent && !refused) setenv("QT_INT4_ARENA", "0", 1); else unsetenv("QT_INT4_ARENA");
    if (!qt_init(NL, NE, D, IH, NE, TOPK, GS, 1)) { printf("  FAIL: the tier refused int4 experts\n"); fails++; return; }
    check(G.wfmt == 4 && G.egs == GS, "int4 experts with group scales");
    const size_t sgu = (size_t)IH * (D / GS) * sizeof(float), sd = (size_t)D * (IH / GS) * sizeof(float);
    const size_t slot = 2 * (qt_pad256((size_t)IH * D / 2) + qt_pad256(sgu)) + qt_pad256((size_t)D * IH / 2) + qt_pad256(sd);
    check(G_arena_on == arena && G_int4_arena == arena, arena ? "the arena is up" : "no arena");
    if (arena) check(G.exp_bytes == slot, "an expert costs its slot: three matrices and their scales, no rounding");
    else check(G.exp_bytes == 3 * dev_alloc_footprint((size_t)D * IH / 2) + 2 * dev_alloc_footprint(sgu) + dev_alloc_footprint(sd),
               "an expert costs six allocations' rounding");
    const size_t mb = (size_t)D * IH / 2;
    unsigned char *w = malloc(3 * mb); float *sc = calloc(2 * (sgu + sd), 1);
    memset(w, 0x5a, 3 * mb);
    int layers[NL * NE], eids[NL * NE];
    int planned = qt_plan_fill(layers, eids, NL * NE);
    check(planned == NL * NE, "every expert fits the fake device");
    int before = fake_uploads, at0 = fake_upload_g_at;
    for (int i = 0; i < planned; i++) qt_note_planned(layers[i], eids[i], w, w + mb, w + 2 * mb, sc, sc, sc);
    drain(before + 3 * planned);
    qt_fill_wait();
    check(fake_uploads == before + 3 * planned, "three matrices an expert went up");
    check(arena ? fake_upload_g_at == at0 + 3 * planned : fake_upload_g_at == at0, arena ? "into the arena's slots" : "as tensors of their own");
    if (arena) {
        int distinct = 1, used = 0;
        for (int i = 0; i < NL * NE; i++) { if (G.slot[i].aslot) used++; for (int j = 0; j < i; j++) if (G.slot[i].aslot && G.slot[i].aslot == G.slot[j].aslot) distinct = 0; }
        check(used == NL * NE && distinct, "each resident holds a slot of its own");
    }
    qt_shutdown();
    check(!G_arena[0] && !G_arena_on && !G_int4_arena, "the arena goes with the tier");
    free(w); free(sc);
}

int main(void) {
    setenv("COLI_CUDA", "1", 1);
    run(1, 0, 0);
    run(0, 1, 0);
    run(0, 0, 1);
    run(0, 0, 0);
    printf(fails ? "FAILED (%d)\n" : "all passed\n", fails);
    return fails != 0;
}
