/* CPU-only fixture for the synchronous Qwen3.6 SYCL route during a chain
 * hold. Exercise the real tier's placement, staging and nonowning views. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../compat.h"
#include "../backend_cuda.h"
#define coli_cuda_pipe_upload fake_copy
#define coli_cuda_expert_group fake_group
#define coli_cuda_tensor_at_g fake_view
#include "qwen36_fake_cuda.h"
#undef coli_cuda_pipe_upload
#undef coli_cuda_expert_group
#undef coli_cuda_tensor_at_g
#include "../qwen36_tier.c"

enum { NL=2, NE=32, D=128, IH=64, GS=64, MB=D*IH/2, NS=D*IH/GS,
       BYTES=3*MB+3*NS*sizeof(float) };
static uint8_t weights[3*MB];
static float scales[3*NS];
static float x[4*D], y[4*D];
static int failed, copy_error, view_error, expected_dev;
static void check(int ok,const char *what){
    if(!ok){ fprintf(stderr,"FAIL: %s\n",what); failed++; }
}

int coli_cuda_pipe_upload(int dev,void *dst,const void *src,size_t bytes){
    return fake_copy(dev,dst,src,bytes) && !copy_error;
}
int coli_cuda_tensor_at_g(ColiCudaTensor **t,void *w,float *s,int i,int o,int dev,int gs){
    if(view_error && --view_error==0) return 0;
    return fake_view(t,w,s,i,o,dev,gs);
}
int coli_cuda_expert_group(ColiCudaTensor *const *g,ColiCudaTensor *const *u,
                           ColiCudaTensor *const *d,const int *rows,int n,float *out,const float *in){
    int e=0,r=1;
    check(G.issue_open && G.chain_hold && G.waiters,"protected while the backend runs");
    check(!qt_sycl_batch(0,&e,&r,1,in,out,1),"nested group refused");
    for(int j=0;j<n;j++){
        check(g[j]->device==expected_dev && u[j]->device==expected_dev && d[j]->device==expected_dev,
              "physical device from logical home");
        check(g[j]->I==D && g[j]->O==IH && d[j]->I==IH && d[j]->O==D && g[j]->gs==GS,
              "dimensions and scale grouping");
        check(u[j]->w==(const uint8_t*)g[j]->w+MB && d[j]->w==(const uint8_t*)g[j]->w+2*MB &&
              u[j]->sc==g[j]->sc+NS && d[j]->sc==g[j]->sc+2*NS,"view offsets");
    }
    return fake_group(g,u,d,rows,n,out,in);
}

static int start(int cards,int slots,const char *mode,int cap){
    char gb[64];
    fake_ndev=cards;
    snprintf(gb,sizeof gb,"%.17g",(slots+0.5)*BYTES/1073741824.);
    setenv("CUDA_EXPERT_GB",gb,1);
    setenv("COLI_GPUS",cards==4 ? "3,2,1,0" : cards==2 ? "1,0" : "0",1);
    if(mode) setenv("Q36_SYCL_ROUTE",mode,1); else unsetenv("Q36_SYCL_ROUTE");
    qt_source_planar(1);
    int ok=qt_init(NL,NE,D,IH,cap,2,GS,1);
    check(ok,"tier init");
    return ok;
}

static void partial(int cards){
    if(!start(cards,5,cards==1 ? "auto" : "gpu",NE)) return;
    check(G.spare==(cards==1),"legacy prefetch spare retained on one device");
    for(int i=0;i<cards;i++){
        check(G.batch_slot[i] && G_aslots[i]==5 && G_anfree[i]==4 &&
              G.budget[i]==(4-G.spare)*G_aslot,"transient slot charged inside existing arena");
        for(int j=0;j<2;j++) qt_note_block(0,i+j*cards,weights,weights+MB,weights+2*MB,
                                           scales,scales+NS,scales+2*NS);
        qt_note_host(1,i,weights,weights+MB,weights+2*MB,scales,scales+NS,scales+2*NS);
    }
    qt_fill_wait();
    check(G.nres==2*cards && !fake_host_regs,"warmup keeps ordinary RAM pointers");
    qt_chain_hold(1);
    int epoch=G.epoch, rows[2]={2,1}, e[2]={0,1}, big[2]={QT_SYCL_BATCH_ROWS,1};
    check(!qt_sycl_batch(0,e,big,2,x,y,0),"total rows capped before launch");
    check(!qt_sycl_batch(1,e,rows,2,x,y,1),"never stage two experts together");
    check(!qt_sycl_batch(1,e,rows,1,x,y,0),"no unrequested staging");
    if(cards>1) check(!qt_sycl_batch(0,e,rows,2,x,y,0),"mixed homes declined");
    check(!qt_prefill_group(0,e,rows,1,x,y),"general group still declines under hold");
    size_t saved=fake_free_bytes;
    fake_free_bytes=1;
    check(!qt_sycl_batch(1,e,rows,1,x,y,1),"decline before upload under pressure");
    fake_free_bytes=saved;
    uint8_t *scratch=NULL;
    for(int i=0;i<cards;i++){
        expected_dev=G.dev[i];
        e[0]=i; e[1]=i+cards;
        y[3*D]=-1;
        check(qt_sycl_batch(0,e,rows,2,x,y,0)==1 && y[D]==1 && y[2*D]==1000 && y[3*D]==-1,
              "resident group returns packed rows with guard intact");
        int slot=G.batch_slot[i]-1;
        if(slot<0){ check(0,"missing transient slot"); break; }
        uint8_t *dst=(uint8_t*)G_arena[i]+slot*G_aslot;
        for(int j=0;j<G_anfree[i];j++) check(G_afree[i][j]!=slot,"outside prefetch free list");
        for(int j=0;j<2;j++) check(qs(0,e[j])->aslot!=slot+1,"outside resident slots");
        int frees=fake_tensor_frees, copies=fake_pipe_uploads;
        check(qt_sycl_batch(1,e,rows,1,x,y,1)==1,"one transient expert");
        check(fake_pipe_uploads==copies+1 && fake_tensor_frees==frees+3,"one transfer, all views released");
        if(!scratch) scratch=G.batch_scratch;
        check(scratch && scratch==G.batch_scratch,"one host scratch shared by all devices");
        _Alignas(8) uint8_t packed[3*MB];
        float sc[3*NS];
        stage(packed,sc,1,weights,weights+MB,weights+2*MB,scales,scales+NS,scales+2*NS);
        for(size_t j=0;j<sizeof packed;j++) packed[j]^=0x88;
        check(!memcmp(dst,packed,sizeof packed) && !memcmp(dst+3*MB,sc,sizeof sc),
              "signed pairs and scale bytes agree with the regular uploader");
        check(!qs(1,i)->resident && !qs(1,i)->tg && G.epoch==(unsigned)epoch && G.nres==2*cards &&
              G_anfree[i]==2 && G.used[i]==2*G_aslot,"residency, free list and budget unchanged");
    }
    int frees=fake_tensor_frees;
    copy_error=1;
    check(qt_sycl_batch(1,e,rows,1,x,y,1)==-1 && fake_tensor_frees==frees,"upload failure aborts");
    copy_error=0; view_error=2;
    check(qt_sycl_batch(1,e,rows,1,x,y,1)==-1 && fake_tensor_frees==frees+1,"partial views released");
    fake_group_fail=1;
    check(qt_sycl_batch(1,e,rows,1,x,y,1)==-1 && fake_tensor_frees==frees+4,"execution failure aborts");
    fake_group_fail=0;
    check(!G.issue_open && !G.waiters && G.chain_hold==1,"issue and lifetime guards balanced");
    qt_chain_hold(0);
    qt_shutdown();
    check(!G.batch_scratch,"host scratch retired at shutdown");
}

int main(void){
    setenv("COLI_CUDA","1",1); setenv("COLI_CUDA_EXPERT_ARENA","2",1);
    setenv("QT_ADAPTIVE","1",1); setenv("COLI_CUDA_HOST_POOL","0",1);
    setenv("QT_NO_WARMSTART","1",1); unsetenv("HEAT_FILE"); unsetenv("QT_HOME");
    for(size_t i=0;i<sizeof weights;i++) weights[i]=(uint8_t)(i*11+23);
    for(int i=0;i<3*NS;i++) scales[i]=i+0.25f;
    if(start(1,5,NULL,NE)){ check(!G.batch_slot[0],"default placement unchanged"); qt_shutdown(); }
    if(start(1,5,"hybrid",NE)){ check(!G.batch_slot[0],"hybrid keeps spills on CPU"); qt_shutdown(); }
    if(start(1,NL*NE,"auto",NE)){ check(!G.batch_slot[0],"full residency preserved"); qt_shutdown(); }
    if(start(1,5,"gpu",NE-1)){ check(!G.batch_slot[0],"no borrowing recycled RAM"); qt_shutdown(); }
    for(int cards=1;cards<=4;cards*=2) partial(cards);
    printf("test_qwen36_tier_batch: %s\n",failed ? "FAIL" : "ok");
    return !!failed;
}
