/* C29 GQA decode-attention organization gate.
 *
 * Qwen3.6's decode geometry is H=16 query heads, KVH=2 cache heads, HD=256:
 * eight query heads share each K/V stream.  The serving loop dispatches the
 * 16 heads independently.  This gate retains every per-head operation and
 * order, but changes only the outer traversal:
 *
 *   baseline:   OMP task per query head, then K-score / softmax / V-context
 *   grouped N:  OMP task per (KV head, N query heads); for each cache row,
 *               score/context all N queries before proceeding to the next row
 *
 * A group retains the same K/V row in the executing core's L1 while using it
 * for N independent queries.  Scores and each context's ascending-t FMA
 * sequence are unchanged, so bit identity is required.  N={2,4,8} exposes
 * the locality/parallelism tradeoff (8, 4, or 2 tasks respectively).
 *
 * Execute only in an authorized idle maintenance window:
 *   sh researchLogs/logs/colibri-c12-workloads/c29_gqa_decode_attention_gate_launch.sh
 */
#include "kv16.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define HD 256
#define H 16
#define KVH 2
#define GQ (H / KVH)

typedef struct { int T; float *q, *sc, *cx; uint16_t *k, *v; double sum; } Cell;
static uint64_t g_rng = UINT64_C(0x6a09e667f3bcc909);
static float rnd(void) { g_rng ^= g_rng<<13; g_rng ^= g_rng>>7; g_rng ^= g_rng<<17; return (float)((int64_t)(g_rng>>40)/8388608.0-1.0); }
static double sec(void) { struct timespec x; clock_gettime(CLOCK_MONOTONIC,&x); return x.tv_sec + x.tv_nsec*1e-9; }
static void *xa(size_t n) { void *p = NULL; if (posix_memalign(&p,64,n)) exit(2); return p; }
static void sm(float *x, int n) {
    float m=-INFINITY,s=0; for(int i=0;i<n;i++) if(x[i]>m)m=x[i];
    for(int i=0;i<n;i++) { x[i]=expf(x[i]-m); s+=x[i]; }
    for(int i=0;i<n;i++) x[i]/=s;
}
static void base(Cell *c) {
    const float z=1.f/sqrtf((float)HD);
#pragma omp parallel for schedule(static)
    for(int h=0;h<H;h++) {
        int kh=h/GQ; float *sc=c->sc+(size_t)h*c->T, *cx=c->cx+(size_t)h*HD;
        const float *q=c->q+(size_t)h*HD; const uint16_t *k=c->k+(size_t)kh*c->T*HD, *v=c->v+(size_t)kh*c->T*HD;
        for(int t=0;t<c->T;t++) sc[t]=kv16_dot_lanes(q,k+(size_t)t*HD,HD)*z;
        sm(sc,c->T); memset(cx,0,HD*sizeof *cx);
        for(int t=0;t<c->T;t++) kv16_axpy(cx,sc[t],v+(size_t)t*HD,HD);
    }
}
static void grouped(Cell *c, int tile) {
    const float z=1.f/sqrtf((float)HD), *q=c->q;
#pragma omp parallel for schedule(static)
    for(int task=0;task<KVH*(GQ/tile);task++) {
        int kh=task/(GQ/tile), h0=(task%(GQ/tile))*tile;
        const uint16_t *k=c->k+(size_t)kh*c->T*HD, *v=c->v+(size_t)kh*c->T*HD;
        /* t outer is the locality change. Each dot retains its exact lanes/tree. */
        for(int t=0;t<c->T;t++) for(int j=0;j<tile;j++) {
            int h=kh*GQ+h0+j;
            c->sc[(size_t)h*c->T+t]=kv16_dot_lanes(q+(size_t)h*HD,k+(size_t)t*HD,HD)*z;
        }
        for(int j=0;j<tile;j++) sm(c->sc+(size_t)(kh*GQ+h0+j)*c->T,c->T);
        for(int j=0;j<tile;j++) memset(c->cx+(size_t)(kh*GQ+h0+j)*HD,0,HD*sizeof(float));
        /* Each head still sees V in strictly ascending t order. */
        for(int t=0;t<c->T;t++) for(int j=0;j<tile;j++) {
            int h=kh*GQ+h0+j;
            kv16_axpy(c->cx+(size_t)h*HD,c->sc[(size_t)h*c->T+t],v+(size_t)t*HD,HD);
        }
    }
}
static double run(Cell *c, int tile, int reps) {
    double t=sec(); for(int r=0;r<reps;r++) { if(tile==1) base(c); else grouped(c,tile); c->sum+=c->cx[0]; } return (sec()-t)/reps;
}
static int exact(const float *a,const float *b,size_t n) { return memcmp(a,b,n*sizeof *a)==0; }
int main(void) {
    const int ts[]={4096,12288,24576,49152}, reps[]={30,12,6,3};
    printf("c29 GQA decode-attention gate: H=%d KVH=%d group=%d HD=%d OMP=%s\n",H,KVH,GQ,HD,
#ifdef _OPENMP
           "on"
#else
           "off"
#endif
    );
    for(unsigned z=0;z<sizeof ts/sizeof *ts;z++) {
        Cell c={.T=ts[z]}; size_t kv=(size_t)KVH*c.T*HD;
        c.q=xa((size_t)H*HD*sizeof(float)); c.k=xa(kv*sizeof(uint16_t)); c.v=xa(kv*sizeof(uint16_t));
        c.sc=xa((size_t)H*c.T*sizeof(float)); c.cx=xa((size_t)H*HD*sizeof(float));
        for(int i=0;i<H*HD;i++) c.q[i]=rnd();
        for(size_t i=0;i<kv;i++) {c.k[i]=kv16_from(rnd());c.v[i]=kv16_from(rnd());}
        double b=run(&c,1,reps[z]); size_t ns=(size_t)H*c.T,nc=(size_t)H*HD;
        float *rs=xa(ns*sizeof(float)),*rc=xa(nc*sizeof(float)); memcpy(rs,c.sc,ns*sizeof(float));memcpy(rc,c.cx,nc*sizeof(float));
        printf("T=%d reps=%d | baseline %.6fs",c.T,reps[z],b);
        for(int tile=2;tile<=GQ;tile*=2) {
            double t=run(&c,tile,reps[z]);
            printf(" | gqa%d %.6fs %.2fx %s",tile,t,b/t,exact(rs,c.sc,ns)&&exact(rc,c.cx,nc)?"exact":"MISMATCH");
        }
        printf("\n");
        free(c.q);free(c.k);free(c.v);free(c.sc);free(c.cx);free(rs);free(rc);
    }
    return 0;
}
