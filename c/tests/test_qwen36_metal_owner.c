/* Isolated E1 ownership fixture: exercise the engine's mapping and registration
 * entry points, including a refusal after staging a valid first interval. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>

static void test_standalone_kv_refusal(void) {
    enum { rows=4, latent=16, rope=8 };
    struct {
        float lc[rows*latent], rc[rows*rope];
        float raw_l[2*latent], raw_r[2*rope], norm[latent];
    } state, before;
    memset(&state, 0x3e, sizeof state);
    memset(state.raw_l, 0x3f, sizeof state.raw_l);
    memset(state.raw_r, 0x3d, sizeof state.raw_r);
    memcpy(&before, &state, sizeof state);
    assert(coli_metal_kv_write(state.lc,state.rc,state.raw_l,state.raw_r,state.norm,
                               2,1,latent,rope,1e-6f,10000.f)==0);
    assert(!memcmp(&before,&state,sizeof state));
    assert(coli_metal_kv_clear(state.lc,state.rc,1,3,latent,rope)==0);
    assert(!memcmp(&before,&state,sizeof state));
}

#ifdef COLI_METAL_LIFETIME_TEST
static void *read_device_memory(void *arg) {
    size_t *total=arg;
    assert(coli_metal_mem_info(NULL,total));
    return NULL;
}

static void *shutdown_backend(void *unused) {
    coli_metal_shutdown();
    return NULL;
}

static void test_query_shutdown(void) {
    size_t total=0, refused=73;
    pthread_t reader, closer;
    coli_metal_test_pause_before_commit(1);
    assert(!pthread_create(&reader,NULL,read_device_memory,&total));
    assert(coli_metal_test_wait_paused(5000));
    assert(!pthread_create(&closer,NULL,shutdown_backend,NULL));
    assert(coli_metal_test_wait_registry_closed(5000));
    assert(!coli_metal_available() && !coli_metal_max_buffer_length());
    assert(coli_metal_affine_capability()==COLI_METAL_AFFINE_CAP_NOT_INITIALIZED);
    assert(!coli_metal_mem_info(NULL,&refused) && refused==73);
    coli_metal_test_resume_before_commit();
    assert(!pthread_join(reader,NULL) && total>0);
    assert(!pthread_join(closer,NULL));
    assert(coli_metal_init() && coli_metal_available() && coli_metal_max_buffer_length()>0);
    puts("admitted memory query survives close; new queries refuse until reinit: ok");
}
#endif

int main(void) {
    const size_t page=16384;
    FILE *file=tmpfile();
    assert(file && !ftruncate(fileno(file),3*page));
    int fds[]={fileno(file),-1};
    g_gg.fds=fds;
    g_gg.n_files=2;
    setenv("Q36_GQ_ZC","1",1);
    gguf_zc_init();
    assert(!g_zc && !g_zc_nfiles && !g_zc_map[0].base &&
           !g_zc_base[0] && !g_zc_size[0]);

    g_zc=-1;
    g_gg.n_files=1;
    gguf_zc_init();
    assert(g_zc==1 && g_zc_size[0]==3*page);
    setenv("COLI_METAL_IQ2_XXS","1",1);
    setenv("COLI_METAL_IQ2_ZC_REG","1",1);
    assert(q36_iq2_metal_enabled());
    test_standalone_kv_refusal();
    uint8_t *base=(uint8_t *)g_zc_base[0];
    assert(coli_metal_register_checked(base+2*page,page));
    gguf_tensor gate={.off=0,.nbytes=page}, up={.off=page,.nbytes=2*page};
    GqExp expert={.g=&gate,.u=&up,.eb_g=page,.eb_u=2*page,
                  .hg=GQ_IQ2_XXS,.hu=GQ_IQ2_XXS};
    Model model={.gqx=&expert};
    model.c.n_layers=model.c.n_experts=1;
    q36_iq2_zc_register(&model);
    assert(g_iq2_zc_state==2 && !g_iq2_zc_intervals && !g_iq2_zc_bytes);
    assert(!coli_metal_owner_hold(base,page));
    assert(!coli_metal_owner_hold(base+page,page));
    ColiMetalOwnerHold *prior=coli_metal_owner_hold(base+2*page,page);
    assert(prior);
    coli_metal_owner_release(prior);
    coli_metal_unregister(base+2*page);

    g_iq2_zc_state=-1;
    q36_iq2_zc_register(&model);
    assert(g_iq2_zc_state==1 && g_iq2_zc_intervals==2 && g_iq2_zc_bytes==3*page);
    coli_metal_unregister(base);
    coli_metal_unregister(base+page);
    compat_unmap_readonly(&g_zc_map[0]);
    fclose(file);
#ifdef COLI_METAL_LIFETIME_TEST
    test_query_shutdown();
#endif
    coli_metal_shutdown();
    test_standalone_kv_refusal();
    puts("standalone KV refusal preserves inputs and cache: ok (open and closed)");
    puts("partial shard mapping and Metal interval transaction: ok");
    return 0;
}
