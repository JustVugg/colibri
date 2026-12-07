/* Dependency-free offset gate for #3240's fused loader. Distinct row/column
 * sentinels catch a wrong starting row even when the slice has a legal shape.
 * Official model/layer coverage lives in the generated qwen4_moe_oracle. */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#define CHECK(x) do {if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static int run(int type,int native) {
    enum { H=8,C=4,R=3,CONV=12,VH=2,Z=8 };
    gguf_tensor t[]={
        {.name="blk.0.hc_attn_down_inject.weight",.ne={H*C,R+C,1,1}},
        {.name="blk.0.hc_ffn_down_inject.weight",.ne={H*C,R+C,1,1}},
        {.name="blk.0.attn_qkv_gate.weight",.ne={H,CONV+Z,1,1}},
        {.name="blk.0.ssm_beta_alpha.weight",.ne={H,2*VH,1,1}},
    };
    FILE *file=tmpfile();CHECK(file);int fd=fileno(file),index[16];
    for(int i=0;i<16;i++)index[i]=-1;
    g_q38gg=(gguf_ctx){.n_files=1,.fds=&fd,.n_tensors=4,.t=t,.idx=index,.idx_cap=16};
    for(int k=0;k<4;k++){
        t[k].type=type;t[k].n_dims=2;t[k].off=(uint64_t)ftell(file);
        t[k].nbytes=t[k].ne[0]*t[k].ne[1]*(type==GQ_F32?4:2);
        for(int r=0;r<t[k].ne[1];r++)for(int c=0;c<t[k].ne[0];c++){
            float v=(float)(k*32+r)+(float)c/32;
            if(type==GQ_F32)CHECK(fwrite(&v,4,1,file)==1);
            else {uint32_t bits;memcpy(&bits,&v,4);uint16_t b=(uint16_t)(bits>>16);CHECK(fwrite(&b,2,1,file)==1);}
        }
        int slot=(int)(gguf_hash(t[k].name)%16);while(index[slot]>=0)slot=(slot+1)%16;index[slot]=k;
    }
    CHECK(!fflush(file));g_q38_gguf=1;
    Model m={0};m.c.hc_rank=R;m.c.dn_conv_dim=CONV;m.c.dn_vheads=VH;m.native_bf16=native;
    const char *names[]={"attn_hyper_connection.input_mix_weight_down.weight","attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight","mlp_hyper_connection.block_inject_weight.weight",
        "linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight","linear_attn.in_proj_b.weight","linear_attn.in_proj_a.weight"};
    const int starts[]={0,R,0,R,0,CONV,0,VH},counts[]={R,C,R,C,CONV,Z,VH,VH};
    for(int i=0;i<8;i++){
        char name[160];snprintf(name,sizeof name,"model.layers.0.%s",names[i]);
        int cols=(int)t[i/2].ne[0];Q38Weight w=q38_gg_weight(&m,name,counts[i],cols);
        float row[H*C];
        for(int r=0;r<counts[i];r++){
            q38_weight_row(&w,r,row);
            for(int c=0;c<cols;c++){
                float want=(float)((i/2)*32+starts[i]+r)+(float)c/32;
                if(type==GQ_BF16){uint32_t b;memcpy(&b,&want,4);b&=0xffff0000u;memcpy(&want,&b,4);}
                CHECK(row[c]==want);
            }
        }
        q38_weight_free(&w);
    }
    fclose(file);memset(&g_q38gg,0,sizeof g_q38gg);g_q38_gguf=0;return 0;
}
int main(void) {
    if(run(GQ_F32,0)||run(GQ_BF16,0)||run(GQ_BF16,1))return 1;
    puts("Qwen4 fused slices: eight offsets, F32 and BF16 expanded/native: ok");return 0;
}
