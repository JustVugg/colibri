/* CPU router parity and optional timing against the engine's FP32 path.
 * Build with the same compiler flags as qwen38.c. */
#define main qwen38_main_unused
#include "../qwen38.c"
#undef main

enum { RI=2048, RO=256, RS=257 };
static float input[RI*RS+1], weights[RO*RI+1], expected[RS*RO], result[RS*RO+2];
static uint32_t rng=41;
static float sample_f32(void) {
    rng=1664525u*rng+1013904223u;
    return ((int)(rng>>8)-8388608)*0x1p-22f;
}

static int check_rows(Q38Weight *router,int rows) {
    for(int i=0;i<RS*RO+2;i++)result[i]=123456.f;
    q38_weight_matmul(result+1,input+1,router,rows,RI,RO);
    for(int i=0;i<rows*RO;i++){
        if(memcmp(result+1+i,expected+i,sizeof(float))){
            fprintf(stderr,"S=%d row=%d expert=%d got %a expected %a\n",
                    rows,i/RO,i%RO,result[i+1],expected[i]);
            return 1;
        }
    }
    if(result[0]!=123456.f)return 1;
    for(int i=1+rows*RO;i<RS*RO+2;i++)if(result[i]!=123456.f)return 1;
    return 0;
}

int main(int argc,char **argv) {
    float *x=input+1,*w=weights+1; /* deliberately unaligned for SIMD */
    for(int i=0;i<RI*RS;i++)x[i]=sample_f32();
    for(int i=0;i<RI*RO;i++)w[i]=sample_f32();
    memset(x,0,2*RI*sizeof(float));
    x[0]=-0.f;x[RI+127]=-1.f;x[RI+128]=1.f+0x1p-23f;
    w[127]=1.f;w[128]=1.f-0x1p-23f;
    memcpy(w+RI,w,RI*sizeof(float)); /* one-ULP neighbor and an exact tie */
    memcpy(w+2*RI,w,RI*sizeof(float));
    w[RI+128]=nextafterf(w[128],1.f);
    Q38Weight router={.kind=Q38_WEIGHT_F32,.data=w,.rows=RO,.cols=RI};
    q38_matmul(expected,x,w,RS,RI,RO);
    if(check_rows(&router,32))return 1;
    int enabled=q38_router_compatible();
    router.router_avx2=enabled;
    if(!enabled)puts("SKIP AVX2 tile: unsupported build or rounding mismatch, checking fallback");
    int all=argc==2 && !strcmp(argv[1],"--all");
    for(int rows=1;rows<=RS;rows++){
        if(!(enabled && all) && rows>17 && rows<255)continue;
        if(check_rows(&router,rows))return 1;
    }
#ifdef Q38_ROUTER_TILE
    if(enabled!=q38_router_used)return 1;
    q38_router_used=0;
#endif
    g_q38_rowwise=1;
    if(check_rows(&router,17))return 1;
    g_q38_rowwise=0;
#ifdef Q38_ROUTER_TILE
    if(q38_router_used)return 1;
#endif
    /* Ensure the same operation is safe in a nested OpenMP caller. */
    int failed=0;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        failed=check_rows(&router,19);
    }
    if(failed)return 1;
    puts("router parity passed");
    if(argc==1 || all)return 0;
    if(argc!=2 || strcmp(argv[1],"--bench") || !enabled)return 2;
    const int sizes[]={16,17,32,64,128,256};
    puts("rows,repeat,avx2,seconds,rows_per_second");
    for(size_t j=0;j<sizeof(sizes)/sizeof(*sizes);j++){
        int rows=sizes[j];
        for(int repeat=0;repeat<=7;repeat++)for(int arm=0;arm<2;arm++){
            router.router_avx2=(arm+repeat)&1;
            double start=now_s();
            q38_weight_matmul(result+1,x,&router,rows,RI,RO);
            double dt=now_s()-start;
            if(memcmp(result+1,expected,rows*RO*sizeof(float)) || dt<=0)return 1;
            if(repeat)printf("%d,%d,%u,%.9f,%.6f\n",rows,repeat,
                             (unsigned)router.router_avx2,dt,rows/dt);
        }
    }
    return 0;
}
