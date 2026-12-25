/* CPU-only tests for the opt-in SYCL INT4 upload queue. Interpose a refusal
 * after the fake copy touched the new slot. Reuse the slot arena's inputs. */
#define coli_cuda_pipe_upload fake_copy
#include "qwen36_fake_cuda.h"
#undef coli_cuda_pipe_upload
static int refuse;
int coli_cuda_pipe_upload(int device,void *dst,const void *src,size_t bytes) {
    return fake_copy(device,dst,src,bytes) && !refuse;
}
#define main slot_arena_main
#include "test_qwen36_tier_slot_arena.c"
#undef main

static void capacity(int slots) {
    char gb[64];
    size_t bytes = 3*MB + (2*SGU+SD)*sizeof(float);
    snprintf(gb,sizeof gb,"%.17g",(slots+0.5)*bytes/1073741824.0);
    setenv("CUDA_EXPERT_GB",gb,1);
    fake_pipe_uploads=0;
    fake_pipe_upload_bytes=0;
}

/* Model the existing upload's offset-to-signed kernel over the legacy stage. */
static void check_bytes(void) {
    int seen[NL*NE]={0}, n=0;
    for(int l=0;l<NL;l++) for(int e=0;e<NE;e++){
        QSlot *s=qs(l,e);
        if(!s->resident){
            check(!s->aslot && !s->tg && !s->tu && !s->td,"absent expert owns no views");
            continue;
        }
        n++;
        int i=s->aslot-1;
        if(i<0 || i>=G_aslots[0] || seen[i]++){ check(0,"unique device slot"); continue; }
        uint8_t *w=(uint8_t*)G_arena[0]+(size_t)i*G_aslot;
        float *sc=(float*)(w+3*MB);
        _Alignas(8) uint8_t expected[3*MB];
        float scales[2*SGU+SD];
        stage(expected,scales,l,g4[l][e],u4[l][e],d4[l][e],sg[l][e],su[l][e],sd[l][e]);
        for(int j=0;j<3*MB;j++) expected[j]^=0x88;
        check(!memcmp(expected,w,sizeof expected) && !memcmp(scales,sc,sizeof scales),
              "signed matrices and scales match the original conversion");
        check(s->tg && s->tu && s->td && s->tg->w==w && s->tu->w==w+MB && s->td->w==w+2*MB &&
              s->tg->sc==sc && s->tu->sc==sc+SGU && s->td->sc==sc+2*SGU && s->tg->gs==GS &&
              s->tg->I==D && s->tg->O==IH && s->td->I==IH && s->td->O==D,"views reference the right slot");
    }
    for(int k=0;k<G_anfree[0];k++){
        int i=G_afree[0][k];
        check(i>=0 && i<G_aslots[0] && !seen[i]++,"free slot counted once");
    }
    check(n+G_anfree[0]==G_aslots[0] && residents()==n && G.nres==n && G.used[0]==n*G_aslot,
          "all slots and bytes accounted for");
    check(!G.inflight && !G.qn && G_stg_nfree==QT_STG_N,"queue and staging credits returned");
}

static void tick(void) {
    int e=0;
    for(int i=0;i<16;i++) qt_chain_count(0,&e,1);
}

/* Let a decode borrow an old view while the new upload is in flight.
 * The fake refuses the group, leaving the usual issue-to-take window open. */
static void overlap(int fmt) {
    if(fmt!=8) return;
    float x[D]={0};
    int e=7;
    qt_issue(1,&e,1,x);
}

static void partial(void) {
    capacity(NE+5);
    if(!up("partial")) return;
    check(G.adaptive && G.spare && G_aslots[0]==NE+5,"one spare within the last partial layer");
    uint32_t counts[NL][NE]={{0}}, *hist[NL];
    for(int l=0;l<NL;l++) hist[l]=counts[l];
    counts[2][4]=11; counts[2][5]=10; counts[1][7]=19;
    qt_heat_order(hist,NL,NE);
    int l[NL*NE], e[NL*NE], n=qt_plan_fill(l,e,NL*NE);
    if(n!=NE+4){ check(0,"planned one whole layer and four more experts"); qt_shutdown(); return; }
    check(l[0]==2 && e[0]==4 && l[NE-1]==2 && l[NE]==1 && e[NE]==7,
          "layer heat then individual heat");
    qt_chain_hold(1);
    for(int i=0;i<n;i++){
        int a=l[i], b=e[i];
        qt_note_planned(a,b,g4[a][b],u4[a][b],d4[a][b],sg[a][b],su[a][b],sd[a][b]);
    }
    check(!fake_pipe_uploads,"no copy during the forward");
    qt_chain_hold(0);
    qt_fill_wait();
    check(fake_pipe_uploads==(n+7)/8 && fake_pipe_upload_bytes==n*G_aslot && !fake_slot_fills,
          "one transfer per eight adjacent ready slots including a short tail");
    check_bytes();

    /* A single miss fails the admission threshold. A repeatedly routed
     * missing expert merits one prediction. Layer 2 must stay complete. */
    qt_note(3,8,g4[3][8],u4[3][8],d4[3][8],sg[3][8],su[3][8],sd[3][8]);
    tick();
    qt_fill_wait();
    check(!G.forecasts,"cold miss rejected");
    int id=8;
    for(int i=0;i<12;i++) qt_chain_count(3,&id,1);
    unsigned epoch=qt_chain_epoch();
    int changes[4],over;
    qt_chain_changes(changes,4,&over);
    refuse=1;
    qt_chain_hold(1);
    tick();
    check(G.forecasts==1 && G.inflight==1 && !qs(3,8)->resident && qs(1,0)->resident,
          "candidate hidden and old slot available while pending");
    qt_chain_hold(0);
    qt_fill_wait();
    check(!G.landed && qt_chain_epoch()==epoch && qs(1,0)->resident && !qs(3,8)->resident,
          "a refused copy cannot evict or alter the table");
    check_bytes();
    refuse=0;
    fake_upload_hook=overlap;
    tick();
    pthread_mutex_lock(&G.mx);
    while(G.inflight) wait_take_locked();
    check(G.issue_open && G.epoch==epoch && !G.landed,"open group defers publication");
    pthread_mutex_unlock(&G.mx);
    qt_take(0,NULL,1,NULL);
    fake_upload_hook=NULL;
    check_bytes();
    tick();
    qt_fill_wait();
    check(G.landed==1 && qt_chain_epoch()==epoch+2 && qs(3,8)->resident && !qs(1,0)->resident,
          "one successful prediction replaces only a partial-layer expert");
    check(qt_chain_changes(changes,4,&over)==2 && !over,"both table entries marked dirty");
    for(int j=0;j<NE;j++) check(qs(2,j)->resident,"complete layer protected");
    check_bytes();
    qt_stats();
    qt_shutdown();
}

/* A hot miss must never open a hole in a whole layer. Also exercise the
 * last partial slot, which a random sample of all experts can easily miss. */
static void grouped_promotion(int extra) {
    capacity(NE+extra);
    setenv("Q36_SYCL_GROUP_PROMOTE","1",1);
    if (!up("grouped promotion")) return;
    check(G.group_promote && G.layer_live, "direct promotion selected");
    int l[NL*NE], e[NL*NE], n=qt_plan_fill(l,e,NL*NE);
    for(int i=0;i<n;i++){
        int a=l[i], b=e[i];
        qt_note_planned(a,b,g4[a][b],u4[a][b],d4[a][b],sg[a][b],su[a][b],sd[a][b]);
    }
    qt_fill_wait();
    check(G.layer_live[0]==NE && G.layer_live[1]==extra, "live count after grouped fill");
    qt_note(3,8,g4[3][8],u4[3][8],d4[3][8],sg[3][8],su[3][8],sd[3][8]);
    qt_chain_hold(1);
    int id=8;
    for(int i=0;i<32;i++) qt_chain_count(3,&id,1);
    QtPromo pr[4]={{0}};
    int swaps=qt_chain_promote(4,pr);
    check(swaps==extra && !G.forecasts, "only incomplete layers may donate slots");
    if(swaps){
        check(pr[0].vi==NE && pr[0].ci==3*NE+8, "one eligible victim");
        check(G.layer_live[1]==0 && G.layer_live[3]==0, "queued upload not yet resident");
        qt_chain_promote_stage((void *)pr[0].upload.slot,pr);
        qt_chain_promote_done(pr[0].ci,pr[0].vi,1);
        check(G.layer_live[3]==1, "publish only after completion");
    }
    /* A delayed replan must re-check the victim at drain time. */
    G.rp_c=malloc(sizeof *G.rp_c); G.rp_v=malloc(sizeof *G.rp_v);
    G.rp_c[0]=extra ? NE : 3*NE+8; G.rp_v[0]=0; G.rp_n=1;
    pthread_mutex_lock(&G.mx);
    replan_drain_locked(1);
    pthread_mutex_unlock(&G.mx);
    qt_chain_hold(0);
    qt_fill_wait();
    check(G.layer_live[0]==NE && !G.rp_done, "stale plan cannot break a complete layer");
    check_bytes();
    qt_shutdown();
    unsetenv("Q36_SYCL_GROUP_PROMOTE");
}

int main(void) {
    setenv("COLI_CUDA","1",1); setenv("COLI_GPUS","0",1);
    setenv("QT_NO_WARMSTART","1",1); unsetenv("HEAT_FILE"); unsetenv("QT_UPLOAD_SYNC");
    setenv("COLI_CUDA_EXPERT_ARENA","2",1);
    fill_sources();
    capacity(NL*NE);
    unsetenv("QT_ADAPTIVE");
    if(!up("disabled")) return 1;
    check(!G.packed && !G.adaptive,"disabled by default");
    qt_shutdown();
    setenv("QT_ADAPTIVE","1",1);
    fake_host_alloc_fail=1;
    if(!up("pool refused")) return 1;
    fake_host_alloc_fail=0;
    stage_planned();
    check(!G.adaptive && !fake_pipe_uploads && fake_slot_fills==NL*NE,"pool refusal falls back to slot fill");
    qt_shutdown();
    qt_source_planar(1);
    if(!up("all layers")) return 1;
    check(G.adaptive && !G.spare,"full capacity costs no slot");
    stage_planned();
    check_bytes();
    qt_shutdown();
    partial();
    grouped_promotion(0);
    grouped_promotion(1);
    capacity(NE+1);
    if(!up("cancel")) return 1;
    check(!G.spare && G.budget[0]/G_aslot==NE+1,"a single partial slot stays available");
    refuse=1;
    qt_chain_hold(1);
    for(int e=0;e<8;e++) qt_note_block(0,e,g4[0][e],u4[0][e],d4[0][e],sg[0][e],su[0][e],sd[0][e]);
    qt_chain_hold(0);
    qt_fill_wait();
    check(!G.nres && !G.used[0],"failed warm batch returned all reservations");
    check_bytes();
    refuse=0;
    qt_chain_hold(1);
    qt_note_block(0,0,g4[0][0],u4[0][0],d4[0][0],sg[0][0],su[0][0],sd[0][0]);
    qt_shutdown();
    check(!G_stg && !G_arena[0] && fake_pipe_uploads==1,"shutdown drains pending slots without uploading");
    printf("test_qwen36_tier_adaptive: %s\n",fails?"FAIL":"ok");
    return !!fails;
}
