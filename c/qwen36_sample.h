#ifndef QWEN36_SAMPLE_H
#define QWEN36_SAMPLE_H
#include <math.h>
#include <float.h>
#include <limits.h>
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
    const SampleProb *x=a, *y=b;
    if(x->p!=y->p) return (y->p>x->p)-(x->p>y->p);
    return (x->id>y->id)-(x->id<y->id);
}
/* Explicit reference/fallback: ordering and comparator are unchanged. */
static void sample_prob_sort_qsort(SampleProb *rank, size_t n){
    qsort(rank,n,sizeof(SampleProb),sample_prob_desc);
}
/* Startup option, sampled once per thread on first sorting use; other values
 * are off. Thread-local initialization adds no shared first-use write/race.
 * Mutating the process environment after startup is unsupported. */
static int sample_prob_radix_enabled(void){
#if defined(__cplusplus)
    static thread_local int enabled=-1;
#elif defined(_MSC_VER)
    static __declspec(thread) int enabled=-1;
#else
    static _Thread_local int enabled=-1;
#endif
    if(enabled<0){
        const char *value=getenv("DORY_CPU_SAMPLE_RADIX");
        enabled=value && !strcmp(value,"1");
    }
    return enabled;
}
/* Only IEEE binary32 bit ordering is supported; memcpy avoids aliasing UB.
 * Check characteristics AND representative encodings, rather than assuming
 * sizeof(float)==4 alone proves the representation (or byte order). */
static int sample_prob_binary32(void){
    if(CHAR_BIT!=8 || sizeof(float)!=4 || sizeof(uint32_t)!=4 ||
       FLT_RADIX!=2 || FLT_MANT_DIG!=24 || FLT_MIN_EXP!=-125 || FLT_MAX_EXP!=128)
        return 0;
    const float values[]={0.f,-0.f,1.f,2.f,FLT_MIN,FLT_MAX};
    const uint32_t expected[]={0u,UINT32_C(0x80000000),UINT32_C(0x3f800000),
                              UINT32_C(0x40000000),UINT32_C(0x00800000),
                              UINT32_C(0x7f7fffff)};
    for(size_t i=0;i<sizeof values/sizeof values[0];i++){
        uint32_t bits;memcpy(&bits,&values[i],4);
        if(bits!=expected[i])return 0;
    }
    /* A host DAZ mode can make qsort compare distinct subnormals as zero.
     * Such an environment is not compatible with raw-bit numeric ordering. */
    const uint32_t least_bits=1u;
    volatile float least;
    float value;memcpy(&value,&least_bits,4);least=value;
    if(!(least>0.f))return 0;
    return 1;
}
/* Stable 4x8-bit LSD sort by descending nonnegative finite FP32 probability.
 * CONTRACT: input token IDs must be strictly ascending, as both sampler rank
 * construction loops guarantee. Stability then yields ascending IDs on ties.
 * Validate that contract; arbitrary rank orders, negative/signbit values
 * (including -0), nonfinite values, unsupported representations, overflow or
 * scratch allocation refusal use the unchanged qsort reference instead.
 * Nothing touches expf, serial FP64 mass/CDF sums, nucleus cuts or rand().
 */
static void sample_prob_sort(SampleProb *rank, size_t n){
    if(n<2)return;
    if(!sample_prob_radix_enabled() || !sample_prob_binary32() ||
       n>SIZE_MAX/sizeof(SampleProb)){
        sample_prob_sort_qsort(rank,n);return;
    }
    for(size_t i=0;i<n;i++){
        uint32_t bits;memcpy(&bits,&rank[i].p,4);
        if((bits & UINT32_C(0x80000000)) ||
           (bits & UINT32_C(0x7f800000))==UINT32_C(0x7f800000) ||
           (i && rank[i-1].id>=rank[i].id)){
            sample_prob_sort_qsort(rank,n);return;
        }
    }
    SampleProb *scratch=malloc(n*sizeof(SampleProb));
    if(!scratch){sample_prob_sort_qsort(rank,n);return;}
    SampleProb *src=rank,*dst=scratch;
    for(unsigned shift=0;shift<32;shift+=8){
        size_t counts[256]={0},offsets[256],next=0;
        for(size_t i=0;i<n;i++){
            uint32_t bits;memcpy(&bits,&src[i].p,4);
            counts[((~bits)>>shift)&255u]++;
        }
        for(unsigned b=0;b<256;b++){offsets[b]=next;next+=counts[b];}
        for(size_t i=0;i<n;i++){
            uint32_t bits;memcpy(&bits,&src[i].p,4);
            dst[offsets[((~bits)>>shift)&255u]++]=src[i];
        }
        SampleProb *tmp=src;src=dst;dst=tmp;
    }
    /* Four passes leave the result in rank, with no extra copy. */
    free(scratch);
}
/* The whole vocabulary sorted. */
static int serve_sample_sorted(const float *lo, int V, float temp, float top_p){
    SampleProb *rank=malloc((size_t)V*sizeof(SampleProb)); float mx=lo[0];
    if(!rank){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    for(int i=1;i<V;i++) if(lo[i]>mx) mx=lo[i];
    double sum=0;
    for(int i=0;i<V;i++){ float p=expf((lo[i]-mx)/temp); sum+=p; rank[i]=(SampleProb){p,i}; }
    sample_prob_sort(rank,(size_t)V);
    double cut=(top_p>0.f&&top_p<1.f)?top_p*sum:sum, kept=0; int n=0;
    while(n<V&&kept<cut) kept+=rank[n++].p;
    double r=((double)rand()/RAND_MAX)*kept, acc=0; int pick=rank[0].id;
    for(int i=0;i<n;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
    free(rank); return pick;
}
static int serve_sample(const float *lo, int V, float temp, float top_p){
    coli_logit_dump(lo, V);
    if(temp<=0.f) return argmax_first(lo, V);
    if(!(top_p>0.f&&top_p<1.f)) return serve_sample_sorted(lo,V,temp,top_p);   /* every token is in the nucleus */
    float *prob=malloc((size_t)V*sizeof(float)), mx=lo[0];
    if(!prob){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    for(int i=1;i<V;i++) if(lo[i]>mx) mx=lo[i];
    double sum=0, bucket[256]={0};
    for(int i=0;i<V;i++){ float p=expf((lo[i]-mx)/temp); sum+=p; prob[i]=p; }
    double cut=top_p*sum, kept=0;
    /* bucket 255 - exponent: the largest probabilities first; zero and subnormals in 255 */
    for(int i=0;i<V;i++){ uint32_t bits; memcpy(&bits,&prob[i],4); bucket[255-((bits>>23)&255)]+=prob[i]; }
    int last=0; double total=0;
    while(last<256){ total+=bucket[last]; if(total>=cut) break; last++; }
    if(last<255) last++;                        /* one bucket more: rounding of the bucket sums */
    int cap=0;
    for(int i=0;i<V;i++){ uint32_t bits; memcpy(&bits,&prob[i],4); if(255-(int)((bits>>23)&255)<=last) cap++; }
    SampleProb *rank=malloc((size_t)(cap>0?cap:1)*sizeof(SampleProb));
    if(!rank){ fprintf(stderr,"OOM sampling\n"); exit(1); }
    int m=0;
    for(int i=0;i<V;i++){ uint32_t bits; memcpy(&bits,&prob[i],4); if(255-(int)((bits>>23)&255)<=last) rank[m++]=(SampleProb){prob[i],i}; }
    free(prob);
    sample_prob_sort(rank,(size_t)m);
    int n=0;
    while(n<m&&kept<cut) kept+=rank[n++].p;
    if(kept<cut && m<V){ free(rank); return serve_sample_sorted(lo,V,temp,top_p); }   /* cut not reached */
    double r=((double)rand()/RAND_MAX)*kept, acc=0; int pick=rank[0].id;
    for(int i=0;i<n;i++){ acc+=rank[i].p; if(acc>=r){ pick=rank[i].id; break; } }
    free(rank); return pick;
}

#endif
