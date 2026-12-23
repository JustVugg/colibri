/* CPU correctness only. Adapted without equation changes from Dory's
 * f84e14b1:c/tools/dory_agent_path_radix_test.c (SHA256 e0adb60e...).
 * Run separately with selector unset, =1 and =other.
 * test_qwen36_sample.c supplies the independent full-sort equation oracle. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#endif
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

static int refuse_malloc;
static unsigned qsort_calls, draw_calls;
static void *checked_malloc(size_t bytes){
    if(refuse_malloc)return NULL;
    return malloc(bytes);
}
static void checked_qsort(void *base,size_t n,size_t width,
                          int (*compare)(const void *,const void *)){
    qsort_calls++;
    qsort(base,n,width,compare);
}
static int checked_rand(void){draw_calls++;return rand();}
#define malloc checked_malloc
#define qsort checked_qsort
#define rand checked_rand
#include "../qwen36_sample.h"
#undef malloc
#undef qsort
#undef rand

static unsigned checks, failures;
static void check(int passed){
    checks++;
    if(!passed)failures++;
}
#ifdef _WIN32
typedef struct { HANDLE gate; int expected; } StartupCheck;
static DWORD WINAPI check_startup_thread(void *arg){
    const StartupCheck *input=arg;
    if(WaitForSingleObject(input->gate,INFINITE)!=WAIT_OBJECT_0)return 1;
    for(int i=0;i<8;i++)
        if(sample_prob_radix_enabled()!=input->expected)return 1;
    return 0;
}
static void startup_thread_checks(int enabled){
    StartupCheck input={CreateEventA(NULL,TRUE,FALSE,NULL),enabled};
    check(input.gate!=NULL);
    if(!input.gate)return;
    HANDLE workers[8];DWORD count=0;
    for(;count<8;count++){
        workers[count]=CreateThread(NULL,0,check_startup_thread,&input,0,NULL);
        if(!workers[count])break;
    }
    check(count==8);
    check(SetEvent(input.gate)!=0);
    if(count){
        check(WaitForMultipleObjects(count,workers,TRUE,INFINITE)==WAIT_OBJECT_0);
        for(DWORD i=0;i<count;i++){
            DWORD status=1;
            check(GetExitCodeThread(workers[i],&status) && status==0);
            CloseHandle(workers[i]);
        }
    }
    CloseHandle(input.gate);
}
#endif
static uint32_t mix32(uint32_t x){
    x^=x>>16;x*=UINT32_C(0x7feb352d);x^=x>>15;
    x*=UINT32_C(0x846ca68b);return x^(x>>16);
}
static float from_bits(uint32_t bits){
    float value;memcpy(&value,&bits,4);return value;
}
static int equal_rank(const SampleProb *a,const SampleProb *b,size_t n){
    for(size_t i=0;i<n;i++)
        if(a[i].id!=b[i].id || memcmp(&a[i].p,&b[i].p,sizeof(float)))return 0;
    return 1;
}
static void fill_rank(SampleProb *rank,size_t n,int shape){
    static const uint32_t edges[]={0u,1u,UINT32_C(0x007fffff),
        UINT32_C(0x00800000),UINT32_C(0x3f000000),UINT32_C(0x3f000001),
        UINT32_C(0x3f800000),UINT32_C(0x7f7fffff)};
    for(size_t i=0;i<n;i++){
        uint32_t bits=0,noise=mix32((uint32_t)i+79u);
        if(shape==1)bits=UINT32_C(0x3e800000);
        if(shape==2)bits=noise%37u;
        if(shape==3){
            bits=noise&UINT32_C(0x7fffffff);
            if((bits&UINT32_C(0x7f800000))==UINT32_C(0x7f800000))
                bits^=UINT32_C(0x00800000);
        }
        if(shape==4)bits=UINT32_C(0x3f800000)-(noise%1024u);
        if(shape==5)bits=edges[noise%8u];
        rank[i]=(SampleProb){from_bits(bits),(int)i*3+1};
    }
}
static void rank_checks(int enabled){
    static const size_t sizes[]={0,1,2,3,7,31,256,1025,131072};
    SampleProb *rank=malloc(131072*sizeof *rank),*ref=malloc(131072*sizeof *ref);
    if(!rank || !ref)exit(1);
    for(size_t s=0;s<sizeof sizes/sizeof sizes[0];s++){
        size_t n=sizes[s];
        for(int shape=0;shape<6;shape++){
            fill_rank(rank,n,shape);memcpy(ref,rank,n*sizeof *rank);
            qsort(ref,n,sizeof *ref,sample_prob_desc);
            qsort_calls=0;
            sample_prob_sort(rank,n);
            check(equal_rank(rank,ref,n));
            check(qsort_calls==(n<2 || enabled ? 0u : 1u));
        }
    }
    for(int trial=0;trial<7;trial++){
        fill_rank(rank,31,5);
        if(trial==0)rank[7].p=-0.f;
        if(trial==1)rank[7].p=-0.5f;
        if(trial==2)rank[7].p=INFINITY;
        if(trial==3)rank[7].p=from_bits(UINT32_C(0x7fc00001));
        if(trial==4){int t=rank[3].id;rank[3].id=rank[7].id;rank[7].id=t;}
        if(trial==5)rank[7].id=rank[6].id;
        memcpy(ref,rank,31*sizeof *rank);
        qsort(ref,31,sizeof *ref,sample_prob_desc);
        qsort_calls=0;
        refuse_malloc=trial==6;
        sample_prob_sort(rank,31);
        refuse_malloc=0;
        check(equal_rank(rank,ref,31));
        check(qsort_calls==1);
    }
#if defined(__SSE2__)
    unsigned old_control=_mm_getcsr();
    _mm_setcsr(old_control|0x40u);
    check(!sample_prob_binary32());
    fill_rank(rank,31,2);memcpy(ref,rank,31*sizeof *rank);
    qsort(ref,31,sizeof *ref,sample_prob_desc);
    qsort_calls=0;sample_prob_sort(rank,31);
    check(equal_rank(rank,ref,31));
    check(qsort_calls==1);
    _mm_setcsr(old_control);
#endif
    free(rank);free(ref);
}
static void sampler_checks(void){
    const int sizes[]={1,7,131072};
    const float tops[]={0.5f,0.9f,1.f};
    float *lo=malloc(131072*sizeof *lo);
    SampleProb *ref=malloc(131072*sizeof *ref);
    if(!lo || !ref)exit(1);
    for(int s=0;s<3;s++)for(int shape=0;shape<4;shape++){
        int n=sizes[s];float maximum=-INFINITY;
        for(int i=0;i<n;i++){
            uint32_t noise=mix32((uint32_t)i+79u);
            lo[i]=shape==0?0.f:shape==1?-(float)(noise%100u)/4.f:
                  shape==2?-(float)(noise%1024u)/64.f:
                  -(float)(noise%1024u)/4096.f;
            if(shape==1 && i<3)lo[i]=4.f-(float)i/4.f;
            if(lo[i]>maximum)maximum=lo[i];
        }
        double sum=0;
        for(int i=0;i<n;i++){
            float p=expf((lo[i]-maximum)/0.7f);
            sum+=p;ref[i]=(SampleProb){p,i};
        }
        sample_prob_sort_qsort(ref,(size_t)n);
        for(int t=0;t<3;t++){
            double cut=tops[t]<1.f?tops[t]*sum:sum,kept=0;
            int count=0;
            while(count<n && kept<cut)kept+=ref[count++].p;
            for(unsigned seed=1;seed<=4;seed++){
                srand(seed*UINT32_C(2654435761));
                double target=((double)rand()/RAND_MAX)*kept,acc=0;
                int want=ref[0].id;
                for(int i=0;i<count;i++){
                    acc+=ref[i].p;if(acc>=target){want=ref[i].id;break;}
                }
                int next=rand();
                srand(seed*UINT32_C(2654435761));draw_calls=0;
                int got=serve_sample(lo,n,0.7f,tops[t]);
                check(got==want);
                check(draw_calls==1);
                check(rand()==next);
            }
        }
        int best=0;
        for(int i=1;i<n;i++)if(lo[i]>lo[best])best=i;
        srand(17);int next=rand();
        srand(17);draw_calls=0;
        check(serve_sample(lo,n,0.f,0.9f)==best);
        check(draw_calls==0);
        check(rand()==next);
    }
    free(lo);free(ref);
}
int main(int argc,char **argv){
    if(argc>2 || (argc==2 && strcmp(argv[1],"radix") && strcmp(argv[1],"qsort")))return 2;
    int enabled=argc==1?sample_prob_radix_enabled():!strcmp(argv[1],"radix");
    if(getenv("COLI_LOGIT_DUMP"))return 2;
#ifdef _WIN32
    startup_thread_checks(enabled);
#endif
    check(sample_prob_binary32());
    check(sample_prob_radix_enabled()==enabled);
    rank_checks(enabled);
    sampler_checks();
#ifdef _WIN32
    check(!_putenv_s("DORY_CPU_SAMPLE_RADIX",enabled?"0":"1"));
    check(sample_prob_radix_enabled()==enabled);
#endif
    printf("sort/RNG correctness: %u checks, %u failures, mode=%s\n",
           checks,failures,enabled?"radix":"qsort");
    return failures!=0;
}
