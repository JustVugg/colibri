/* Isolated E1 ownership fixture: exercise the engine's mapping and registration
 * entry points, including a refusal after staging a valid first interval. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>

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
    coli_metal_shutdown();
    puts("partial shard mapping and Metal interval transaction: ok");
    return 0;
}
