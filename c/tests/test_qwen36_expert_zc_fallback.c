/* Tiny synthetic IQ2 experts: real mmap, expert cache and decode CPU path.
 * Registration deliberately conflicts with an existing Metal interval. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>

#if !defined(COLI_METAL) || defined(NDEBUG)
#error "requires Metal and enabled assertions"
#endif

int main(void) {
    enum { D=256, N=2, PAGE=16384, EB=D*66, SPAN=3*PAGE, SIZE=9*PAGE };
    uint8_t *bytes=calloc(1,SIZE);
    assert(bytes);
    for (int k=0;k<3;k++) for (int e=0;e<N;e++)
        for (int r=0;r<D;r++) {
            uint8_t *b=bytes+k*SPAN+e*EB+r*66;
            b[0]=0; b[1]=0x24; /* finite half 1/64 */
            for (int j=2;j<66;j++) b[j]=(uint8_t)(j*13+r*7+e*31+k*19);
        }
    FILE *f=tmpfile();
    assert(f && fwrite(bytes,1,SIZE,f)==SIZE && !fflush(f));
    int fd=fileno(f);
    g_gg.fds=&fd; g_gg.n_files=1; g_gguf=1;
    setenv("Q36_GQ_ZC","1",1);
    setenv("COLI_METAL_IQ2_XXS","1",1);
    setenv("COLI_METAL_IQ2_ZC_REG","1",1);
    setenv("Q36_EXP_I8","0",1);
    gguf_zc_init();
    assert(g_zc==1 && g_zc_size[0]==SIZE && q36_iq2_metal_enabled());
    gguf_tensor t[3]={{.off=0,.nbytes=N*EB},
                      {.off=SPAN,.nbytes=N*EB},
                      {.off=2*SPAN,.nbytes=N*EB}};
    GqExp gx={.g=&t[0],.u=&t[1],.d=&t[2],
              .eb_g=EB,.eb_u=EB,.eb_d=EB,
              .hb_g=EB,.hb_u=EB,.hb_d=EB,
              .tg=GQ_IQ2_XXS,.tu=GQ_IQ2_XXS,.td=GQ_IQ2_XXS,
              .hg=GQ_IQ2_XXS,.hu=GQ_IQ2_XXS,.hd=GQ_IQ2_XXS};
    Slot slot={0};
    int by_expert[N]={-1,-1};
    LCache cache={.slots=&slot,.slot_by_expert=by_expert,.cap=1};
    Layer layer={0};
    uint8_t queued[N]={0}, pinned[N]={0};
    Model m={.gqx=&gx,.cache=&cache,.L=&layer,.is_queued=queued,.is_pinned=pinned};
    m.c.n_layers=1; m.c.n_experts=N; m.c.hidden=D; m.c.inter=D; m.c.topk=1;

    uint8_t *base=(uint8_t *)g_zc_base[0];
    assert(coli_metal_register_checked(base+SPAN+2*PAGE,PAGE));
    q36_iq2_zc_register(&m);
    assert(g_iq2_zc_state==2 && g_iq2_zc_failed &&
           !g_iq2_zc_intervals && !g_iq2_zc_bytes);
    assert(!q36_iq2_expert_metal_enabled());
    assert(!coli_metal_owner_hold(base,PAGE));
    ColiMetalOwnerHold *prior=coli_metal_owner_hold(base+SPAN+2*PAGE,PAGE);
    assert(prior); coli_metal_owner_release(prior);

    float x[D], got[D]={0}, g[D], u[D], ref[D];
    for (int i=0;i<D;i++) x[i]=(float)((i%17)-8)/16.f;
    int id=1; float weight=1.f;
    assert(!moe_gq_decode(&m,0,x,got,&id,&weight));
    assert(slot.eid==id && !slot.gqe && !slot.busy);
    assert(slot.zcg==base+EB && slot.zcu==base+SPAN+EB &&
           slot.zcd==base+2*SPAN+EB);
    assert(!memcmp(slot.zcg,bytes+EB,EB));
    assert(!memcmp(slot.zcu,bytes+SPAN+EB,EB));
    assert(!memcmp(slot.zcd,bytes+2*SPAN+EB,EB));
    assert(!gq_matmul(g,x,bytes+EB,GQ_IQ2_XXS,1,D,D));
    assert(!gq_matmul(u,x,bytes+SPAN+EB,GQ_IQ2_XXS,1,D,D));
    for (int i=0;i<D;i++) g[i]=(g[i]/(1.f+expf(-g[i])))*u[i];
    assert(!gq_matmul(ref,g,bytes+2*SPAN+EB,GQ_IQ2_XXS,1,D,D));
    float maxdiff=0, maxref=0;
    for (int i=0;i<D;i++) {
        assert(isfinite(got[i]) && isfinite(ref[i]));
        float d=fabsf(got[i]-ref[i]);
        if (d>maxdiff) maxdiff=d;
        if (fabsf(ref[i])>maxref) maxref=fabsf(ref[i]);
    }
    assert(maxref>0 && maxdiff < 1e-4f*(1.f+maxref));
    printf("failed registration, mapped expert 1 CPU decode: maxdiff=%g maxref=%g\n",maxdiff,maxref);
    coli_metal_unregister(base+SPAN+2*PAGE);
    slot_gqe_free(&slot);
    compat_unmap_readonly(&g_zc_map[0]);
    fclose(f);
    free(bytes);
    free(m.ehit[0]); free(m.ehit);
    coli_metal_shutdown();
    return 0;
}
