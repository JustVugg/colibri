/* QSA cache lifetime and exact score/ID ordering, no checkpoint required. */
#define main qwen38_unused_main
#include "../qwen38.c"
#undef main

#define CHECK(x) do { if(!(x)){fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);return 1;} } while(0)

static int selection(void) {
    enum { N=32768 };
    const int keep[]={1,7,511,512};
    static Q38Block trial[N], ref[N];
    int sizes[]={1,511,512,513,1024,8192,N};
    uint32_t seed=41;
    for(size_t h=0;h<sizeof(keep)/sizeof(*keep);h++)
    for(int mode=0;mode<6;mode++)for(size_t t=0;t<sizeof(sizes)/sizeof(*sizes);t++){
        int K=keep[h];
        int n=sizes[t];
        for(int i=0;i<n;i++){
            seed=seed*1664525u+1013904223u;
            float v=mode==0?(i%2?-0.f:0.f):mode==1?i:mode==2?n-i:(float)(seed%103)-51.f;
            trial[i]=(Q38Block){v,i};
        }
        if(mode==4)trial[n-1].score=NAN;
        if(mode==5)trial[n/2].score=INFINITY;
        memcpy(ref,trial,n*sizeof(*ref));
        qsort(ref,n,sizeof(*ref),q38_block_desc);
        q38_index_select(trial,n,K);
        CHECK(!memcmp(ref,trial,(mode>=4||n<K?n:K)*sizeof(*ref)));
    }
    return 0;
}

static int lifetime(void) {
    Model m={0};
    m.c.idx_dim=128;m.c.idx_ratio=4;m.c.idx_budget=2048;
    m.c.layers=40;m.max_t=8192;
    q38_index_begin(&m,2048,2);
    CHECK(!m.index_cache);
    m.mtp=1;
    q38_index_begin(&m,4096,128);
    CHECK(!m.index_cache);
    m.mtp=0;
    int pos=0;
    m.mpos=&pos;
    q38_index_begin(&m,4096,128);
    CHECK(!m.index_cache);
    m.mpos=NULL;
    m.vis_map=&pos;m.vis_rows_n=1;
    q38_index_begin(&m,4096,128);
    CHECK(!m.index_cache);
    m.vis_map=NULL;m.vis_rows_n=0;
    q38_index_begin(&m,2048,INT_MAX);
    CHECK(m.index_cache && m.index_cache[3].capacity==2048);
    CHECK(!q38_index_prepare(&m,3,2050,1,0,512));
    Q38IndexCache *a=q38_index_prepare(&m,3,2051,1,0,513);
    CHECK(a && a->keys && !a->valid);
    q38_index_begin(&m,4096,128);
    CHECK(m.index_cache+3==a);
    a->valid=513;
    CHECK(q38_index_prepare(&m,3,2052,1,0,513)==a && a->valid==513);
    Q38IndexCache *b=q38_index_prepare(&m,7,2052,1,0,513);
    CHECK(b && b->keys!=a->keys && !b->valid);
    CHECK(q38_index_prepare(&m,3,2051,1,0,513)==a && !a->valid);
    a->valid=513;
    CHECK(!q38_index_prepare(&m,3,2052,2,0,513) && !a->valid);
    a->valid=513;
    CHECK(!q38_index_prepare(&m,3,2053,1,1,513) && !a->valid);
    CHECK(!q38_index_prepare(&m,40,2053,1,0,513));
    CHECK(!q38_index_prepare(&m,3,2053,1,0,2049));
    q38_index_end(&m);
    CHECK(!m.index_cache);
    q38_index_begin(&m,4096,64);
    CHECK(m.index_cache && !m.index_cache[3].keys && !m.index_cache[3].valid);
    q38_index_end(&m);
    q38_index_end(&m);
    return 0;
}

/* Exercise the actual attention loop with identical raw keys and values.
 * Include a rewind across a block boundary, a multi-row verify and a new turn. */
static int attention_parity(void) {
    enum { H=16, ID=128, CAP=4100 };
    static float keys[CAP*H],values[CAP*H],index[CAP*ID],weights[H*5*ID],norm[ID];
    float *ik=index;
    Model m={0};
    m.c=(Cfg){.layers=1,.hidden=H,.head_dim=H,.q_heads=1,.kv_heads=1,
              .idx_dim=ID,.idx_qheads=4,.idx_kheads=1,.idx_ratio=4,
              .idx_budget=2048,.eps=1e-6f,.theta=10000000.f,.rotary_dim=8};
    m.max_t=m.kv_cap=CAP;
    g_q38_kv16=0; /* synthetic history below uses float storage */
    m.K=malloc(sizeof(*m.K));m.V=malloc(sizeof(*m.V));
    CHECK(m.K && m.V);
    m.K[0]=(void*)keys;m.V[0]=(void*)values;m.IK=&ik;
    Q38Weight w={.kind=Q38_WEIGHT_F32,.data=weights,.cols=H,.rows=H};
    Layer l={.q=w,.k=w,.v=w,.o=w,.idx_qk=w,.kn=norm,.qn=norm,.idx_kn=norm,.idx_qn=norm};
    l.q.rows=2*H;l.idx_qk.rows=5*ID;
    uint32_t seed=17;
    for(int i=0;i<H*5*ID;i++)weights[i]=sinf((float)i)*0.1f;
    for(int i=0;i<CAP*H;i++){keys[i]=cosf((float)i);values[i]=sinf((float)i);}
    for(int turn=0;turn<2;turn++){
        for(int i=0;i<CAP*ID;i++){
            seed=seed*1664525u+1013904223u;
            index[i]=(float)(seed>>8)*0x1p-23f-1.f;
        }
        q38_index_begin(&m,2047,CAP);
        CHECK(m.index_cache);
        int positions[]={2047,2048,2049,2050,2051,2052,2053,2054,2055,2056,2051,2052,4095,4096,4097};
        for(size_t t=0;t<sizeof(positions)/sizeof(*positions);t++){
            int rows=t==8?2:1;
            float x[2*H],ref[2*H],got[2*H];
            for(int j=0;j<rows*H;j++)x[j]=cosf((float)(j+7*t));
            Q38IndexCache *cache=m.index_cache;
            m.index_cache=NULL;
            q38_attention(&m,&l,0,x,rows,positions[t],ref);
            m.index_cache=cache;
            q38_attention(&m,&l,0,x,rows,positions[t],got);
            CHECK(!memcmp(ref,got,rows*H*sizeof(float)));
            CHECK(isfinite(got[0]) && got[0]!=0);
        }
        CHECK(m.index_cache[0].reused);
        q38_index_end(&m);
    }
    free(m.K);free(m.V);
    return 0;
}

int main(void) {
    if(selection() || lifetime() || attention_parity())return 1;
    puts("QSA selection and request lifetime passed");
    return 0;
}
