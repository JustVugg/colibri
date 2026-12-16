#ifndef QWEN38_SAMPLE_H
#define QWEN38_SAMPLE_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "argmax_first.h"
#include "compat.h"       /* coli_logit_dump (#3059) */

/* temperature + top-k + top-p sampler of the qwen38 engine (tests/test_qwen38_sample.c).
 *
 * The nucleus is the head of the probabilities in descending order (ties by id),
 * and the tokens at or above a threshold are such a head: when their mass covers
 * top_p only they are sorted, else the threshold goes down. A full qsort of the
 * ~250k vocabulary per token took ~22 ms on one thread, 2-3 tokens a forward with
 * MTP: most of a chat's time beyond the forward at temperature > 0. The same
 * probabilities, the same head in the same order, the same draw. With top_p >= 1
 * and no top-k there is no nucleus: the draw walks the vocabulary in id order (the
 * same distribution, without the sort).
 *
 * top_k > 0 (below the vocabulary) first keeps the k most probable tokens, then
 * applies top_p to their renormalized mass, the order of Hugging Face's and
 * llama.cpp's samplers, which is what a model card's "top-k 20, top-p 0.95" means.
 * The heads above a threshold hold the k most probable tokens as soon as there are
 * k of them, so the same thresholds serve. top_k 0 leaves the sampler as it was. */
typedef struct { float p; int id; } SampleProb;
static int sample_prob_desc(const void *a, const void *b){
    const SampleProb *x=(const SampleProb*)a,*y=(const SampleProb*)b;
    if(x->p!=y->p) return x->p>y->p?-1:1;
    return (x->id>y->id)-(x->id<y->id);
}
static float *g_serve_samp_p = NULL;
static SampleProb *g_serve_samp_head = NULL;
static int g_serve_samp_cap = 0;
static void serve_sample_cleanup(void){
    free(g_serve_samp_p); g_serve_samp_p = NULL;
    free(g_serve_samp_head); g_serve_samp_head = NULL;
    g_serve_samp_cap = 0;
}
/* COLI_TOP_K: the server's top-k for every sampled token (0 or unset: none). The
 * gateway's requests carry temperature and top_p; a model card's top-k is a setting
 * of the server, as COLI_TEMP and COLI_TOP_P are its defaults. */
static int serve_top_k(void){
    static int k = -1;
    if(k < 0){
        const char *e = getenv("COLI_TOP_K");
        char *end = NULL;
        long v = e && *e ? strtol(e, &end, 10) : 0;
        if(e && *e && (*end || v < 0 || v > 1000000)){
            fprintf(stderr, "[qwen38] COLI_TOP_K=%s is not a whole number >= 0; no top-k\n", e);
            v = 0;
        }
        k = (int)v;
        if(k > 0) fprintf(stderr, "[qwen38] top-k %d for sampled tokens (COLI_TOP_K)\n", k);
    }
    return k;
}
/* The top-k head without the vocabulary's exponentials: the k largest logits in one pass
 * (a sorted window of k), then p only for the logits within a hundredth of a temperature
 * of the k-th (p is monotone in the logit, and a logit lower by more than that has a p
 * strictly below the k-th's, so no tie of the full sort is missed), sorted as the full
 * sort orders them (p descending, ids ascending). The same head, the same kept mass and
 * the same draw as the path below: on Qwen4's 248,320 tokens 0.9-1.0 ms a token there,
 * the whole vocabulary through expf on one thread, against one pass of compares here.
 * 0: not taken (k above SAMPLE_FAST_K, or no room), the path below then. */
#define SAMPLE_FAST_K 256
static int serve_sample_topk_fast(const float *lo, int V, float temp, float top_p, int k, int nucleus, SampleProb *head){
    if(k <= 0 || k > SAMPLE_FAST_K) return -1;
    float win[SAMPLE_FAST_K]; int n = 0;            /* the k largest logits so far, descending */
    for(int i=0;i<V;i++){
        const float l = lo[i];
        if(n == k && !(l > win[k-1])) continue;
        int j = n < k ? n++ : k-1;
        while(j > 0 && win[j-1] < l){ win[j] = win[j-1]; j--; }
        win[j] = l;
    }
    const float mx = win[0], lk = win[n-1] - 0.01f*temp, pk = expf((win[n-1]-mx)/temp);
    int m = 0;
    for(int i=0;i<V;i++)
        if(lo[i] >= lk){
            const float p = expf((lo[i]-mx)/temp);
            if(p >= pk) head[m++] = (SampleProb){p, i};
        }
    qsort(head,(size_t)m,sizeof(SampleProb),sample_prob_desc);
    const int nk = m<k ? m : k;
    double mass=0;
    for(int i=0;i<nk;i++) mass+=head[i].p;
    const double cut = nucleus ? top_p*mass : mass;
    double kept=0; int nn=0;
    while(nn<nk&&kept<cut) kept+=head[nn++].p;
    double r=((double)rand()/RAND_MAX)*kept, acc=0; int pick=head[0].id;
    for(int i=0;i<nn;i++){ acc+=head[i].p; if(acc>=r){ pick=head[i].id; break; } }
    return pick;
}
static int serve_sample_k(const float *lo, int V, float temp, float top_p, int top_k){
    coli_logit_dump(lo, V);
    if(temp<=0.f) return argmax_first(lo, V);
    if(V > g_serve_samp_cap){
        if(!g_serve_samp_cap) atexit(serve_sample_cleanup);
        float *np = (float*)realloc(g_serve_samp_p, (size_t)V * sizeof(float));
        SampleProb *nh = (SampleProb*)realloc(g_serve_samp_head, (size_t)V * sizeof(SampleProb));
        if(!np || !nh){ fprintf(stderr,"OOM sampling\n"); exit(1); }
        g_serve_samp_p = np; g_serve_samp_head = nh; g_serve_samp_cap = V;
    }
    const int k = top_k > 0 && top_k < V ? top_k : 0;
    const int nucleus = top_p > 0.f && top_p < 1.f;
    { const int fast = serve_sample_topk_fast(lo, V, temp, top_p, k, nucleus, g_serve_samp_head); if(fast >= 0) return fast; }
    float *p=g_serve_samp_p; SampleProb *head=g_serve_samp_head; float mx=lo[0];
    for(int i=1;i<V;i++) if(lo[i]>mx) mx=lo[i];
    double sum=0;
    for(int i=0;i<V;i++){ p[i]=expf((lo[i]-mx)/temp); sum+=p[i]; }
    int pick=0;
    if(!nucleus && !k){
        double r=((double)rand()/RAND_MAX)*sum, acc=0; pick=V-1;
        for(int i=0;i<V;i++){ acc+=p[i]; if(acc>=r){ pick=i; break; } }
    } else {
        const float ths[3]={1e-4f,1e-9f,0.f};
        double kept=0; int n=0;
        for(int a=0;a<3;a++){
            int m=0;
            for(int i=0;i<V;i++) if(p[i]>=ths[a]) head[m++]=(SampleProb){p[i],i};
            if(k && m<k && m<V) continue;        /* fewer than k above the threshold: go lower */
            qsort(head,(size_t)m,sizeof(SampleProb),sample_prob_desc);
            if(k){
                const int nk = m<k ? m : k;
                double mass=0;
                for(int i=0;i<nk;i++) mass+=head[i].p;
                const double cut = nucleus ? top_p*mass : mass;
                kept=0; n=0;
                while(n<nk&&kept<cut) kept+=head[n++].p;
                break;
            }
            const double cut=top_p*sum;
            kept=0; n=0;
            while(n<m&&kept<cut) kept+=head[n++].p;
            if(kept>=cut||m==V) break;           /* else the nucleus reaches below the threshold */
        }
        double r=((double)rand()/RAND_MAX)*kept, acc=0; pick=head[0].id;
        for(int i=0;i<n;i++){ acc+=head[i].p; if(acc>=r){ pick=head[i].id; break; } }
    }
    return pick;
}
static int serve_sample(const float *lo, int V, float temp, float top_p){
    return serve_sample_k(lo, V, temp, top_p, serve_top_k());
}

#endif
