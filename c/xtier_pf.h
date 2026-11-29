/* xtier_pf.h -- the tier's stream prefetch of a layer-major prompt's layer (XT(stream_prefetch)) on a
 * thread of its own while the engine runs the layer's attention on the device, where the engine
 * called it before the attention and the device waited for its reads and copies.
 *
 * The thread touches the tier, the layer's RAM cache and the tier's copy stream; the attention, the
 * dense chain's buffers and the session's rows: the engine waits for it (xtpf_wait) before the
 * layer's routed experts and on every way out of the prompt. CUDA's tier only (its copies on their
 * own stream); COLI_TIER_PF_ASYNC=0 calls it in place, as before. What the prefetch loads is the
 * same either way, and so are the bits. */
#ifndef COLI_XTIER_PF_H
#define COLI_XTIER_PF_H
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "xtier.h"
#include "coli_team_pin.h"

typedef struct {
    pthread_t th; pthread_mutex_t mx; pthread_cond_t cv;
    int started, failed, busy, layer, S;
    unsigned long long posted; double wait_ms;
} XtPf;

static int xtpf_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_TIER_PF_ASYNC"); on = !(e && *e == '0'); }
    return on && xt_cuda();
}
static void *xtpf_main(void *arg) {
    XtPf *p = (XtPf *)arg;
    coli_team_unpin_self();   /* not its starter's pinned core */
    pthread_mutex_lock(&p->mx);
    for (;;) {
        while (!p->busy) pthread_cond_wait(&p->cv, &p->mx);
        const int layer = p->layer, S = p->S;
        pthread_mutex_unlock(&p->mx);
        XT(stream_prefetch)(layer, S);
        pthread_mutex_lock(&p->mx);
        p->busy = 0;
        pthread_cond_broadcast(&p->cv);
    }
    return NULL;
}
/* layer's prefetch: on the thread, or in place (the thread off or not made) */
static void xtpf_post(XtPf *p, int layer, int S) {
    if (!xtpf_on() || p->failed) { XT(stream_prefetch)(layer, S); return; }
    if (!p->started) {
        pthread_mutex_init(&p->mx, NULL); pthread_cond_init(&p->cv, NULL);
        if (pthread_create(&p->th, NULL, xtpf_main, p)) { p->failed = 1; XT(stream_prefetch)(layer, S); return; }
        pthread_detach(p->th);
        p->started = 1;
        fprintf(stderr, "%s tier: a prompt layer's stream prefetch beside its attention (COLI_TIER_PF_ASYNC=0: before it)\n", XT_TAG);
    }
    pthread_mutex_lock(&p->mx);
    while (p->busy) pthread_cond_wait(&p->cv, &p->mx);
    p->layer = layer; p->S = S; p->busy = 1; p->posted++;
    pthread_cond_signal(&p->cv);
    pthread_mutex_unlock(&p->mx);
}
/* the prefetch done: before the layer's routed experts, and on every way out */
static void xtpf_wait(XtPf *p) {
    if (!p->started) return;
    pthread_mutex_lock(&p->mx);
    if (p->busy) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        while (p->busy) pthread_cond_wait(&p->cv, &p->mx);
        clock_gettime(CLOCK_MONOTONIC, &b);
        p->wait_ms += (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
    }
    pthread_mutex_unlock(&p->mx);
}
#endif
