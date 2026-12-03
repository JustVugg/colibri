#ifndef QWEN36_SAMPLE_H
#define QWEN36_SAMPLE_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "argmax_first.h"
#include "compat.h"       /* coli_logit_dump (#3059) */

/* temperature + top-p sampler. The probabilities and their sum are taken as
 * before, one pass over the vocabulary; the nucleus is then found without
 * sorting all of it (248,320 entries of Qwen3.6: 24 ms a token on the M1).
 * The probabilities go into buckets by their binary exponent; the buckets from
 * the top down until their total passes top_p of the sum, plus one more, hold
 * every token of the nucleus, and only those are sorted, by probability and
 * then token id. The walk over the sorted prefix and the draw are as before,
 * so the token drawn is the same for the same rand() value, unless tokens of
 * exactly equal probability sit where the walk or the draw stops: they are now
 * in token id order, which the full sort left to qsort. With top_p 1 every
 * token is in the nucleus, and when the candidates do not reach the cut
 * (rounding) the whole vocabulary is needed: both take serve_sample_sorted,
 * the full sort as before (ties in token id order there too). */
typedef struct { float p; int id; } SampleProb;
static int sample_prob_desc(const void *a, const void *b){
    const SampleProb *x=(const SampleProb *)a, *y=(const SampleProb *)b;
    if(x->p!=y->p) return (y->p>x->p)-(x->p>y->p);
    return (x->id>y->id)-(x->id<y->id);
}
/* The whole vocabulary sorted. */
static int serve_sample_sorted(const float *lo, int V, float temp, float top_p){
    SampleProb *rank=(SampleProb *)malloc((size_t)V*sizeof(SampleProb)); float mx=lo[0];
    if(!rank){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    for(int i=1;i<V;i++) if(lo[i]>mx) mx=lo[i];
    double sum=0;
    for(int i=0;i<V;i++){ float p=expf((lo[i]-mx)/temp); sum+=p; rank[i].p=p; rank[i].id=i; }
    qsort(rank,(size_t)V,sizeof(SampleProb),sample_prob_desc);
    double cut=(top_p>0.f&&top_p<1.f)?top_p*sum:sum, kept=0; int n=0;
    while(n<V&&kept<cut) kept+=rank[n++].p;
    double r=((double)rand()/RAND_MAX)*kept, acc=0; int pick=rank[0].id;
    for(int i=0;i<n;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
    free(rank); return pick;
}
static float *serve_sample_prob_buf(int V){
#if defined(__GNUC__) || defined(__clang__)
    static __thread float *tls_prob = NULL;
    static __thread int tls_cap = 0;
    if(V > tls_cap){
        float *nb = (float *)realloc(tls_prob, (size_t)V * sizeof(float));
        if(!nb){ fprintf(stderr,"OOM sampling\n"); exit(1); }
        tls_prob = nb; tls_cap = V;
    }
    return tls_prob;
#else
    float *b = (float *)malloc((size_t)V * sizeof(float));
    if(!b){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    return b;
#endif
}
static inline void serve_sample_prob_free(float *b){
#if defined(__GNUC__) || defined(__clang__)
    (void)b;
#else
    free(b);
#endif
}
static SampleProb *serve_sample_rank_buf(int V){
#if defined(__GNUC__) || defined(__clang__)
    static __thread SampleProb *tls_rank = NULL;
    static __thread int tls_rcap = 0;
    if(V > tls_rcap){
        SampleProb *nb = (SampleProb *)realloc(tls_rank, (size_t)V * sizeof(SampleProb));
        if(!nb){ fprintf(stderr,"OOM sampling\n"); exit(1); }
        tls_rank = nb; tls_rcap = V;
    }
    return tls_rank;
#else
    SampleProb *b = (SampleProb *)malloc((size_t)V * sizeof(SampleProb));
    if(!b){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    return b;
#endif
}
static inline void serve_sample_rank_free(SampleProb *b){
#if defined(__GNUC__) || defined(__clang__)
    (void)b;
#else
    free(b);
#endif
}
static int serve_sample(const float *lo, int V, float temp, float top_p){
    coli_logit_dump(lo, V);
    if(temp<=0.f) return argmax_first(lo, V);
    float *prob = serve_sample_prob_buf(V);
    float mx=lo[0];
    const float inv_t = 1.0f / temp;
    double sum=0, bucket[256]={0};
#ifdef _OPENMP
    if(V >= 32768){
        #pragma omp parallel for reduction(max:mx) schedule(static)
        for(int i=0;i<V;i++) if(lo[i]>mx) mx=lo[i];
        #pragma omp parallel
        {
            double lsum=0, lb[256]={0};
            #pragma omp for schedule(static) nowait
            for(int i=0;i<V;i++){
                float p=expf((lo[i]-mx)*inv_t);
                lsum+=p; prob[i]=p;
                uint32_t bits; memcpy(&bits,&p,4);
                lb[255-((bits>>23)&255)]+=p;
            }
            #pragma omp critical
            {
                sum+=lsum;
                for(int k=0;k<256;k++) bucket[k]+=lb[k];
            }
        }
    } else
#endif
    {
        for(int i=1;i<V;i++) if(lo[i]>mx) mx=lo[i];
        for(int i=0;i<V;i++){
            float p=expf((lo[i]-mx)*inv_t);
            sum+=p; prob[i]=p;
            uint32_t bits; memcpy(&bits,&p,4);
            bucket[255-((bits>>23)&255)]+=p;
        }
    }
    if(!(top_p>0.f&&top_p<1.f)){
        /* top_p == 1.0 (full vocabulary): mathematically identical to sorting all V tokens
         * by (p desc, id asc), but only sorts the single exponent bucket containing the draw r
         * (typically 1..500 tokens instead of 248,320: >100x faster, bit-exact for the same srand). */
        double r=((double)rand()/RAND_MAX)*sum;
        double prefix=0; int b=0;
        while(b<255 && prefix+bucket[b]<r){ prefix+=bucket[b]; b++; }
        double eps = sum * 1e-10;
        int lo_b = b, hi_b = b;
        if(lo_b>0 && (r - prefix) <= eps){ lo_b--; prefix -= bucket[lo_b]; }
        if(hi_b<255 && (prefix + (lo_b<b ? bucket[lo_b] : 0.0) + bucket[b] - r) <= eps){ hi_b++; }
        SampleProb *rank = serve_sample_rank_buf(V);
        int m=0;
        for(int i=0;i<V;i++){
            uint32_t bits; memcpy(&bits,&prob[i],4);
            int eb=255-(int)((bits>>23)&255);
            if(eb>=lo_b && eb<=hi_b){ rank[m].p=prob[i]; rank[m].id=i; m++; }
        }
        if(m>0 && m<V){
            qsort(rank,(size_t)m,sizeof(SampleProb),sample_prob_desc);
            double acc=prefix; int pick=-1;
            for(int i=0;i<m;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
            if(pick>=0){ serve_sample_rank_free(rank); serve_sample_prob_free(prob); return pick; }
        }
        /* extreme edge fallback: reuse already-drawn r on full sort */
        for(int i=0;i<V;i++){ rank[i].p=prob[i]; rank[i].id=i; }
        serve_sample_prob_free(prob);
        qsort(rank,(size_t)V,sizeof(SampleProb),sample_prob_desc);
        double acc=0; int pick=rank[0].id;
        for(int i=0;i<V;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
        serve_sample_rank_free(rank); return pick;
    }
    double cut=top_p*sum, kept=0;
    int last=0; double total=0;
    while(last<256){ total+=bucket[last]; if(total>=cut) break; last++; }
    if(last<255) last++;                        /* one bucket more: rounding of the bucket sums */
    SampleProb *rank = serve_sample_rank_buf(V);
    int m=0;
    for(int i=0;i<V;i++){ uint32_t bits; memcpy(&bits,&prob[i],4); if(255-(int)((bits>>23)&255)<=last) { rank[m].p=prob[i]; rank[m].id=i; m++; } }
    serve_sample_prob_free(prob);
    qsort(rank,(size_t)m,sizeof(SampleProb),sample_prob_desc);
    int n=0;
    while(n<m&&kept<cut) kept+=rank[n++].p;
    if(kept<cut && m<V){ serve_sample_rank_free(rank); return serve_sample_sorted(lo,V,temp,top_p); }   /* cut not reached */
    double r=((double)rand()/RAND_MAX)*kept, acc=0; int pick=rank[0].id;
    for(int i=0;i<n;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
    serve_sample_rank_free(rank); return pick;
}

/* Q36_GPU_SAMPLE: the nucleus from a list of candidates the card picked (cuda_chain.h's sample_rows,
 * the same layout as its CcSampleCand): every token whose exponent bucket is at most `last`, with the
 * row's max mx and the sum of every p as the card took them. p is serve_sample's float expression,
 * so each candidate's p is the host's to the bit; the sort, the walk and kept are serve_sample's.
 * Returns the nucleus' size into rank, or -1 when the list cannot stand for the row: the walk did
 * not reach top_p of the sum, or it stopped in the last bucket listed (a token the card's expf put
 * one bucket lower could belong before it). Only the cut, top_p * sum, is the card's. */
typedef struct { int id; float lg; } SampleCand;
static inline int serve_nucleus_cand(const SampleCand *cand, int m, float mx, double sum, int last, float temp, float top_p,
                                     SampleProb *rank, double *kept_out){
    if(m<1) return -1;
    for(int j=0;j<m;j++) { rank[j].p=expf((cand[j].lg-mx)/temp); rank[j].id=cand[j].id; }
    qsort(rank,(size_t)m,sizeof(SampleProb),sample_prob_desc);
    double cut=top_p*sum, kept=0; int n=0;
    while(n<m&&kept<cut) kept+=rank[n++].p;
    if(kept<cut) return -1;
    if(last<255){ uint32_t bits; memcpy(&bits,&rank[n-1].p,4); if(255-(int)((bits>>23)&255)>=last) return -1; }
    *kept_out=kept; return n;
}
/* serve_sample's draw over a sorted nucleus */
static inline int serve_draw_u(const SampleProb *rank, int n, double kept, double u){
    double r=u*kept, acc=0; int pick=rank[0].id;
    for(int i=0;i<n;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
    return pick;
}
static inline int serve_draw(const SampleProb *rank, int n, double kept){
    return serve_draw_u(rank, n, kept, (double)rand()/RAND_MAX);
}

#endif
