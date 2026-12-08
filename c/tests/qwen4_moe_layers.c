/* Generated-fixture runner: real loader and layer entry points, no model math here.
 * Write layer outputs and logits as F32 for the official Qwen4Moe oracle. */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
int main(int argc,char **argv) {
    if(argc!=4){fprintf(stderr,"usage: %s snapshot gguf-or-dash output\n",argv[0]);return 2;}
    if(strcmp(argv[2],"-")){
        if(gguf_open(&g_q38gg,argv[2])){fprintf(stderr,"%s\n",g_q38gg.err);return 1;}
        g_q38_gguf=1;g_q38_a_direct=1;g_q38_dn_tiled=1;
    }
    Model m;model_init(&m,argv[1],4,8);
    m.max_t=32;ensure_kv(&m);
    Cfg *c=&m.c;const int ids[]={1,3,4,5,6},S=5;
    float *hyper=falloc(S*c->hc_width),*mix=falloc(S*c->hidden);
    float *inj=falloc(S*c->hc_count),*block=falloc(S*c->hidden),*logits=falloc(S*c->vocab);
    FILE *f=fopen(argv[3],"wb");if(!f)return 1;
    for(int s=0;s<S;s++){
        float *row=hyper+s*c->hc_width;q38_embed_row(&m,ids[s],s,row);
        for(int b=1;b<c->hc_count;b++)memcpy(row+b*c->hidden,row,c->hidden*sizeof(float));
    }
    for(int i=0;i<c->layers;i++){
        q38_layer_forward(&m,i,hyper,ids,S,0,mix,inj,block);
        if(fwrite(hyper,sizeof(float),(size_t)S*c->hc_width,f)!=(size_t)S*c->hc_width)return 1;
        if(i+1<c->layers){
            q38_gr_read(&m,&m.L[i+1].attn_gr,hyper,S,mix,NULL);
            if(fwrite(mix,sizeof(float),(size_t)S*c->hidden,f)!=(size_t)S*c->hidden)return 1;
        }
    }
    q38_gr_read(&m,&m.final_gr,hyper,S,mix,NULL);
    q38_dense_matmul(&m,logits,mix,&m.lm_head,S,c->hidden,c->vocab);
    if(fwrite(logits,sizeof(float),(size_t)S*c->vocab,f)!=(size_t)S*c->vocab)return 1;
    int rc=fclose(f)!=0;
    free(hyper);free(mix);free(inj);free(block);free(logits);q38_model_free(&m);
    if(g_q38_gguf)gguf_close(&g_q38gg);
    return rc;
}
