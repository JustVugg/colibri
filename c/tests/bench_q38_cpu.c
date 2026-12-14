/* Microbench of qwen38's CPU matmuls at Qwen3.8-class shapes (hidden 2048, routed expert
 * inter 512, trunk projections up to 2048x8192): the routed experts as FP8 (128x128 block
 * scales) and as MXFP4, and the trunk's int8 rows plain and interleaved by 16, each through
 * the engine's own entry point (q38_matmul_fp8, q38_weight_matmul), so the same source builds
 * against an older tree for a before/after. Prints the median of 5 timings in us per matrix,
 * and how far each result is from its reference kernel.
 *
 * The FP8 weights are a normal distribution rounded to e4m3 under each block's amax/448
 * scale, as a checkpoint's are: almost no e4m3 subnormals (uniform random bytes would make
 * one in sixteen subnormal, which slows Intel cores' float multiplies far beyond a real
 * model). Build: make tests/bench_q38_cpu; run: ./tests/bench_q38_cpu [shape filter]
 * with OMP_NUM_THREADS, COLI_SPIN_POOL, COLI_ISA and Q38_FP8_KERNEL as for the engine. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#include "../qwen38.c"

static double bt_now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static unsigned g_bs=12345;
static unsigned bu32(void){ g_bs=g_bs*1664525u+1013904223u; return g_bs; }
static double bunif(void){ return ((bu32()>>8)+0.5)/16777216.0; }
static double bgauss(void){ return sqrt(-2*log(bunif()))*cos(6.283185307179586*bunif()); }
static int cmpd(const void *a,const void *b){ double x=*(const double*)a,y=*(const double*)b; return x<y?-1:x>y; }

typedef void (*BenchFn)(void *ctx);
/* median over 5 timings of us per call, each timing ~30 ms of calls */
static double bench_us(BenchFn f,void *ctx){
    f(ctx); f(ctx);
    double t0=bt_now(); int reps=0; while(bt_now()-t0<0.03||reps<3){ f(ctx); reps++; }
    double v[5];
    for(int k=0;k<5;k++){ double t=bt_now(); for(int r=0;r<reps;r++)f(ctx); v[k]=(bt_now()-t)/reps*1e6; }
    qsort(v,5,sizeof v[0],cmpd); return v[2];
}
static double max_rel(const float *a,const float *ref,int n){
    double worst=0,scale=1e-6;
    for(int i=0;i<n;i++){ double d=fabs((double)a[i]-ref[i]); if(d>worst)worst=d; if(fabs((double)ref[i])>scale)scale=fabs((double)ref[i]); }
    return worst/scale;
}

/* nearest e4m3 byte (ties to the even code) of v, |v| <= 448 */
static float g_e4m3_pos[127];
static uint8_t e4m3_round(float v){
    float a=fabsf(v); int lo=0,hi=126;
    while(hi-lo>1){ int m=(lo+hi)/2; if(g_e4m3_pos[m]<=a)lo=m; else hi=m; }
    int c=(a-g_e4m3_pos[lo]<g_e4m3_pos[hi]-a||(a-g_e4m3_pos[lo]==g_e4m3_pos[hi]-a&&!(lo&1)))?lo:hi;
    return (uint8_t)(c|(v<0?0x80:0));
}

typedef struct { float *y; const float *x; const uint8_t *q; const float *sc; int S,I,O; const Q38Weight *w; } BCtx;
static void run_fp8(void *p){ BCtx *c=p; q38_matmul_fp8(c->y,c->x,c->q,c->sc,c->S,c->I,c->O); }
static void run_wm(void *p){ BCtx *c=p; q38_weight_matmul(c->y,c->x,c->w,c->S,c->I,c->O); }

int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IONBF,0);
    const char *only=argc>1?argv[1]:NULL;
    coli_omp_tune_threads("bench_q38_cpu");
    const char *e1=getenv("COLI_SPIN_POOL"),*e2=getenv("COLI_ISA"),*e3=getenv("Q38_FP8_KERNEL");
    printf("threads %d  COLI_SPIN_POOL=%s COLI_ISA=%s Q38_FP8_KERNEL=%s\n",omp_get_max_threads(),e1?e1:"",e2?e2:"",e3?e3:"");
    for(int c=0;c<127;c++)g_e4m3_pos[c]=e4m3_decode((uint8_t)c);
    static const int shapes[][2]={{2048,512},{512,2048}};   /* gate/up and down of a routed expert */
    static const int Ss[]={1,8};
    for(int h=0;h<2;h++)for(int si=0;si<2;si++){
        int I=shapes[h][0],O=shapes[h][1],S=Ss[si];
        char tag[64]; snprintf(tag,sizeof tag,"fp8 %dx%d S=%d",I,O,S);
        if(only&&!strstr(tag,only))continue;
        int nbi=fp8_nblk(I),nbo=fp8_nblk(O);
        uint8_t *q=malloc((size_t)I*O); float *sc=malloc(sizeof(float)*nbi*nbo),*wv=malloc(sizeof(float)*I*O);
        float *x=malloc(sizeof(float)*S*I),*y=malloc(sizeof(float)*S*O),*ref=malloc(sizeof(float)*S*O);
        for(int64_t k=0;k<(int64_t)I*O;k++)wv[k]=(float)(0.02*bgauss());
        int64_t sub=0;
        for(int bo=0;bo<nbo;bo++)for(int bi=0;bi<nbi;bi++){
            float amax=0;
            for(int o=bo*128;o<O&&o<bo*128+128;o++)for(int i=bi*128;i<I&&i<bi*128+128;i++)if(fabsf(wv[(int64_t)o*I+i])>amax)amax=fabsf(wv[(int64_t)o*I+i]);
            float s=amax/448.f; sc[bo*nbi+bi]=s;
            for(int o=bo*128;o<O&&o<bo*128+128;o++)for(int i=bi*128;i<I&&i<bi*128+128;i++){
                uint8_t b=e4m3_round(wv[(int64_t)o*I+i]/s); q[(int64_t)o*I+i]=b; sub+=(b&0x78)==0&&(b&7);
            }
        }
        for(int k=0;k<S*I;k++)x[k]=(float)bgauss();
        matmul_fp8(ref,x,q,sc,S,I,O);
        BCtx c={y,x,q,sc,S,I,O,NULL};
        double us=bench_us(run_fp8,&c);
        printf("%-22s %8.1f us  %6.2f GB/s  reldiff %.1e  subnormal bytes %.3f%%\n",tag,us,(double)I*O/us/1e3,max_rel(y,ref,S*O),100.0*sub/((double)I*O));
        free(q);free(sc);free(wv);free(x);free(y);free(ref);
    }
    for(int h=0;h<2;h++)for(int si=0;si<2;si++){
        int I=shapes[h][0],O=shapes[h][1],S=Ss[si],ng=I/32;
        char tag[64]; snprintf(tag,sizeof tag,"mxfp4 %dx%d S=%d",I,O,S);
        if(only&&!strstr(tag,only))continue;
        uint8_t *q=malloc((size_t)O*I/2),*e8=malloc((size_t)O*ng);
        float *x=malloc(sizeof(float)*S*I),*y=malloc(sizeof(float)*S*O),*ref=malloc(sizeof(float)*S*O);
        for(int64_t k=0;k<(int64_t)O*I/2;k++)q[k]=(uint8_t)bu32();
        for(int64_t k=0;k<(int64_t)O*ng;k++)e8[k]=(uint8_t)(118+bu32()%5);
        for(int k=0;k<S*I;k++)x[k]=(float)bgauss();
        matmul_mxfp4(ref,x,q,e8,S,I,O);
        Q38Weight w; memset(&w,0,sizeof w); w.kind=Q38_WEIGHT_MXFP4; w.rows=O; w.cols=I; w.data=q; w.x2q=e8;
        BCtx c={y,x,NULL,NULL,S,I,O,&w};
        double us=bench_us(run_wm,&c);
        printf("%-22s %8.1f us  %6.2f GB/s  %s\n",tag,us,(double)O*(I/2+ng)/us/1e3,memcmp(y,ref,sizeof(float)*S*O)?"DIFFERS from matmul_mxfp4":"= matmul_mxfp4");
        free(q);free(e8);free(x);free(y);free(ref);
    }
    static const int ts[][2]={{2048,8192},{2048,4096},{4096,2048},{2048,512}};
    for(int h=0;h<4;h++)for(int si=0;si<2;si++)for(int il=0;il<2;il++){
        int I=ts[h][0],O=ts[h][1],S=Ss[si];
        char tag[64]; snprintf(tag,sizeof tag,"int8%s %dx%d S=%d",il?"r16":"",I,O,S);
        if(only&&!strstr(tag,only))continue;
#ifndef IDOT_R16
        if(il)continue;
#endif
        int8_t *q=malloc((size_t)O*I),*p=malloc((size_t)O*I); float *sc=malloc(sizeof(float)*O);
        float *x=malloc(sizeof(float)*S*I),*y=malloc(sizeof(float)*S*O),*ref=malloc(sizeof(float)*S*O);
        for(int64_t k=0;k<(int64_t)O*I;k++)q[k]=(int8_t)(bu32()%255-127);
        for(int k=0;k<O;k++)sc[k]=0.01f;
        for(int k=0;k<S*I;k++)x[k]=(float)bgauss();
        Q38Weight w; memset(&w,0,sizeof w); w.kind=Q38_WEIGHT_BF16; w.rows=O; w.cols=I; w.q8=q; w.q8sc=sc;
        q38_weight_matmul(ref,x,&w,S,I,O);
#ifdef IDOT_R16
        if(il){ i8r16_pack(p,q,O,I); w.q8=p; w.q8r16=1; }
#endif
        BCtx c={y,x,NULL,NULL,S,I,O,&w};
        double us=bench_us(run_wm,&c);
        printf("%-22s %8.1f us  %6.2f GB/s  %s\n",tag,us,(double)O*I/us/1e3,memcmp(y,ref,sizeof(float)*S*O)?"DIFFERS from the plain rows":"= plain rows");
        free(q);free(p);free(sc);free(x);free(y);free(ref);
    }
    return 0;
}
