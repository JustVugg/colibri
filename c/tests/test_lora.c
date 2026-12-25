/* LoRA adapter runtime tests: apply math vs naive dense reference, safetensors
 * round trip, zero-adapter identity, fingerprint mismatch rejection. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#define MKDIR(p) mkdir((p),0700)
#endif

#include "../lora.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static unsigned rng_state = 42;
static float frand(void){          /* deterministic LCG in [-1,1) */
    rng_state = rng_state*1664525u + 1013904223u;
    return (float)(int32_t)rng_state / 2147483648.0f;
}

/* y[S,O] += alpha/rank * B(A x) computed the obvious dense way */
static void naive_apply(int S,int O,int I,int rank,float scale,
                        const float *A,const float *B,const float *x,float *y){
    for(int s=0;s<S;s++) for(int o=0;o<O;o++){
        double acc=0;
        for(int r=0;r<rank;r++){
            double z=0; for(int i=0;i<I;i++) z+=(double)A[r*I+i]*x[s*I+i];
            acc+=(double)B[o*rank+r]*z;
        }
        y[(int64_t)s*O+o]+=(float)(scale*acc);
    }
}


/* PEFT fixtures: a safetensors file of 2-D tensors, each F32 or BF16 */
typedef struct { const char *name; int bf16, O, I; const float *v; } PeftT;
static int write_peft(const char *dir, const char *config, const PeftT *ts, int n){
    char path[1200];
    MKDIR(dir);   /* may exist already; the fopen below reports a real failure */
    snprintf(path,sizeof(path),"%s/adapter_config.json",dir);
    FILE *f=fopen(path,"wb"); if(!f) return -1;
    fputs(config,f); fclose(f);
    char hdr[8192]; int hn=0; long long off=0;
    hn+=snprintf(hdr+hn,sizeof(hdr)-hn,"{");
    for(int i=0;i<n;i++){
        long long nb=(long long)ts[i].O*ts[i].I*(ts[i].bf16?2:4);
        hn+=snprintf(hdr+hn,sizeof(hdr)-hn,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d,%d],\"data_offsets\":[%lld,%lld]}",
                     i?",":"",ts[i].name,ts[i].bf16?"BF16":"F32",ts[i].O,ts[i].I,off,off+nb);
        off+=nb;
    }
    hn+=snprintf(hdr+hn,sizeof(hdr)-hn,"}");
    snprintf(path,sizeof(path),"%s/adapter_model.safetensors",dir);
    f=fopen(path,"wb"); if(!f) return -1;
    uint64_t hl=(uint64_t)hn; fwrite(&hl,8,1,f); fwrite(hdr,1,(size_t)hn,f);
    for(int i=0;i<n;i++) for(int k=0;k<ts[i].O*ts[i].I;k++){
        if(ts[i].bf16){ uint32_t u; memcpy(&u,&ts[i].v[k],4); uint16_t h=(uint16_t)(u>>16); fwrite(&h,2,1,f); }
        else fwrite(&ts[i].v[k],4,1,f);
    }
    return fclose(f);
}

int main(void){
    char cmd0[1300];
    const int S=3, O=16, I=24, rank=4;
    const float alpha=8.f;

    LoraTensor t={.layer=2,.tgt=LORA_T_O,.O=O,.I=I,.rank=rank,.scale=alpha/rank};
    t.A=malloc(rank*I*4); t.B=malloc(O*rank*4);
    float *x=malloc(S*I*4), *y=malloc(S*O*4), *yref=malloc(S*O*4);
    for(int i=0;i<rank*I;i++) t.A[i]=frand();
    for(int i=0;i<O*rank;i++) t.B[i]=frand();
    for(int i=0;i<S*I;i++) x[i]=frand();
    for(int i=0;i<S*O;i++) y[i]=yref[i]=frand();

    /* 1) apply matches the naive dense reference */
    lora_apply(&t,x,y,S);
    naive_apply(S,O,I,rank,t.scale,t.A,t.B,x,yref);
    for(int i=0;i<S*O;i++) CHECK(fabsf(y[i]-yref[i])<1e-4f);

    /* 2) zero B -> bitwise identity */
    float *y0=malloc(S*O*4); memcpy(y0,yref,S*O*4);
    memset(t.B,0,O*rank*4);
    lora_apply(&t,x,yref,S);
    CHECK(memcmp(y0,yref,S*O*4)==0);
    for(int i=0;i<O*rank;i++) t.B[i]=frand();   /* restore nonzero for the round trip */

    /* 3) save -> load round trip preserves tensors and metadata */
    LoraAdapter save={0};
    save.n=1; save.t=&t; save.rank=rank; save.alpha=alpha; save.base_fp=0xabcdef12345678ULL;
    snprintf(save.base_model,sizeof(save.base_model),"tiny-test");
    const char *dir=getenv("TMPDIR")?getenv("TMPDIR"):"/tmp";
    char adir[1024]; snprintf(adir,sizeof(adir),"%s/coli_lora_test_%d",dir,(int)getpid());
    CHECK(lora_save(adir,&save)==0);

    LoraAdapter *ld=lora_load(adir,0xabcdef12345678ULL,0);
    CHECK(ld!=NULL);
    CHECK(ld->n==1 && ld->rank==rank && fabsf(ld->alpha-alpha)<1e-6f);
    CHECK(strcmp(ld->base_model,"tiny-test")==0);
    const LoraTensor *lt=lora_find(ld,2,LORA_T_O);
    CHECK(lt!=NULL && lt->O==O && lt->I==I && lt->rank==rank);
    CHECK(memcmp(lt->A,t.A,rank*I*4)==0);
    CHECK(memcmp(lt->B,t.B,O*rank*4)==0);
    CHECK(lora_find(ld,0,LORA_T_O)==NULL);      /* un-adapted slots stay empty */
    CHECK(lora_find(ld,2,LORA_T_QB)==NULL);
    lora_free(ld);

    /* 4) fingerprint mismatch: rejected strict, accepted with unsafe=1 */
    CHECK(lora_load(adir,0xdeadbeefULL,0)==NULL);
    LoraAdapter *lu=lora_load(adir,0xdeadbeefULL,1);
    CHECK(lu!=NULL); lora_free(lu);

    /* 4b) rank 4.5 must not truncate to 4 and size the I/O for the wrong rank.
     * 4.0 is an integer-valued float and still loads. */
    {
        char jpath[1100]; snprintf(jpath,sizeof(jpath),"%s/adapter.json",adir);
        FILE *jf=fopen(jpath,"rb"); CHECK(jf);
        fseek(jf,0,SEEK_END); long jn=ftell(jf); fseek(jf,0,SEEK_SET);
        char *js=malloc((size_t)jn+1);
        CHECK(js && fread(js,1,(size_t)jn,jf)==(size_t)jn);
        fclose(jf); js[jn]=0;
        char *at=strstr(js,"\"rank\":4,");
        CHECK(at);
        jf=fopen(jpath,"wb"); CHECK(jf);
        CHECK(fwrite(js,1,(size_t)(at-js),jf)==(size_t)(at-js));
        fputs("\"rank\":4.5,",jf);
        fputs(at+9,jf);
        CHECK(fclose(jf)==0);
        CHECK(lora_load(adir,0xabcdef12345678ULL,0)==NULL);
        jf=fopen(jpath,"wb"); CHECK(jf);
        CHECK(fwrite(js,1,(size_t)(at-js),jf)==(size_t)(at-js));
        fputs("\"rank\":4.0,",jf);
        fputs(at+9,jf);
        CHECK(fclose(jf)==0);
        LoraAdapter *lr=lora_load(adir,0xabcdef12345678ULL,0);
        CHECK(lr!=NULL && lr->rank==4);
        lora_free(lr);
        free(js);
    }

    /* 4c) a non-finite alpha becomes scale inf and is applied to every layer. */
    {
        char jpath[1100]; snprintf(jpath,sizeof(jpath),"%s/adapter.json",adir);
        FILE *jf=fopen(jpath,"rb"); CHECK(jf);
        fseek(jf,0,SEEK_END); long jn=ftell(jf); fseek(jf,0,SEEK_SET);
        char *js=malloc((size_t)jn+1);
        CHECK(js && fread(js,1,(size_t)jn,jf)==(size_t)jn);
        fclose(jf); js[jn]=0;
        char *at=strstr(js,"\"alpha\":8,");
        CHECK(at);
        jf=fopen(jpath,"wb"); CHECK(jf);
        CHECK(fwrite(js,1,(size_t)(at-js),jf)==(size_t)(at-js));
        fputs("\"alpha\":1e9999,",jf);
        fputs(at+10,jf);
        CHECK(fclose(jf)==0);
        CHECK(lora_load(adir,0xabcdef12345678ULL,0)==NULL);
        free(js);
    }

    /* 5) a target's layer index sizes and indexes the lookup table: a negative
     * index, or one no model has, is refused instead of written out of bounds */
    const int bad_layers[2]={-1,1<<20};
    for(int k=0;k<2;k++){
        t.layer=bad_layers[k];
        CHECK(lora_save(adir,&save)==0);
        CHECK(lora_load(adir,0xabcdef12345678ULL,0)==NULL);
    }
    t.layer=2;

    /* 6) a digit string that does not fit in int must not wrap onto a real layer.
     * sscanf %d of 4294967296 is 0 here, which is a legal index. */
    {
        int layer=-1, tgt=-1;
        CHECK(lora_parse_target("model.layers.4294967296.self_attn.o_proj",&layer,&tgt)!=0);
        CHECK(lora_parse_target("model.layers.4294967297.self_attn.o_proj",&layer,&tgt)!=0);
        CHECK(lora_parse_target("model.layers.65536.self_attn.o_proj",&layer,&tgt)!=0);
        CHECK(lora_parse_target("model.layers.65535.self_attn.o_proj",&layer,&tgt)==0);
        CHECK(layer==65535 && tgt==LORA_T_O);
        CHECK(lora_parse_target("model.layers.+3.self_attn.o_proj",&layer,&tgt)==0);
        CHECK(layer==3);
        CHECK(lora_parse_target("model.layers.03.self_attn.o_proj",&layer,&tgt)==0);
        CHECK(layer==3);
    }


    /* 7) Hugging Face PEFT adapters load as published */
    {
        char pdir[1100]; snprintf(pdir,sizeof(pdir),"%s_peft",adir);
        float A1[2*6], B1[5*2], A2[4*6], B2[3*4];
        for(int i=0;i<12;i++) A1[i]=(float)(i-6)/8.f;      /* exact in BF16 */
        for(int i=0;i<10;i++) B1[i]=frand();
        for(int i=0;i<24;i++) A2[i]=frand();
        for(int i=0;i<12;i++) B2[i]=frand();
        PeftT ts[4]={
            {"base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight",1,2,6,A1},
            {"base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight",0,5,2,B1},
            {"base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight",0,4,6,A2},
            {"base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight",0,3,4,B2},
        };
        const char *cfg="{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4,\"use_rslora\":false,"
            "\"rank_pattern\":{\"layers.0.self_attn.q_a_proj\":4},\"alpha_pattern\":{\"q_a_proj\":2},"
            "\"bias\":\"none\",\"base_model_name_or_path\":\"org/tiny\",\"modules_to_save\":null}";
        CHECK(write_peft(pdir,cfg,ts,4)==0);
        LoraAdapter *pa=lora_load(pdir,0x1234ULL,0);      /* no fingerprint to compare */
        CHECK(pa!=NULL && pa->n==2);
        CHECK(strcmp(pa->base_model,"org/tiny")==0);
        const LoraTensor *po=lora_find(pa,1,LORA_T_O), *pq=lora_find(pa,0,LORA_T_QA);
        CHECK(po && po->rank==2 && po->O==5 && po->I==6 && po->scale==2.f);
        CHECK(memcmp(po->A,A1,sizeof(A1))==0 && memcmp(po->B,B1,sizeof(B1))==0);
        CHECK(pq && pq->rank==4 && pq->O==3 && pq->I==6 && pq->scale==0.5f);   /* patterns: r 4, alpha 2 */
        lora_free(pa);

        /* rsLoRA: alpha / sqrt(r) */
        char cfg2[600]; snprintf(cfg2,sizeof(cfg2),"{\"r\":2,\"lora_alpha\":4,\"use_rslora\":true,"
            "\"rank_pattern\":{\"q_a_proj\":4}}");
        CHECK(write_peft(pdir,cfg2,ts,4)==0);
        pa=lora_load(pdir,0,0);
        CHECK(pa && fabsf(lora_find(pa,1,LORA_T_O)->scale-4.f/sqrtf(2.f))<1e-6f);
        CHECK(lora_find(pa,0,LORA_T_QA)->scale==2.f);
        lora_free(pa);

        /* refused, never applied in part */
        const char *bad[]={
            "{\"r\":2,\"lora_alpha\":4,\"use_dora\":true,\"rank_pattern\":{\"q_a_proj\":4}}",
            "{\"r\":2,\"lora_alpha\":4,\"fan_in_fan_out\":true,\"rank_pattern\":{\"q_a_proj\":4}}",
            "{\"r\":2,\"lora_alpha\":4,\"bias\":\"all\",\"rank_pattern\":{\"q_a_proj\":4}}",
            "{\"r\":2,\"lora_alpha\":4,\"modules_to_save\":[\"lm_head\"],\"rank_pattern\":{\"q_a_proj\":4}}",
            "{\"peft_type\":\"IA3\",\"r\":2,\"lora_alpha\":4}",
            "{\"r\":2,\"lora_alpha\":4,\"rank_pattern\":{\"^.*q_a_proj\":4}}",   /* regex key */
            "{\"r\":2,\"lora_alpha\":4}",                                         /* q_a_proj A is rank 4, not 2 */
        };
        for(int k=0;k<(int)(sizeof(bad)/sizeof(bad[0]));k++){
            CHECK(write_peft(pdir,bad[k],ts,4)==0);
            CHECK(lora_load(pdir,0,0)==NULL);
        }
        float G[2*6]={0}, H[5*2]={0};
        PeftT mlp[2]={
            {"base_model.model.model.layers.1.mlp.gate_proj.lora_A.weight",0,2,6,G},
            {"base_model.model.model.layers.1.mlp.gate_proj.lora_B.weight",0,5,2,H},
        };
        CHECK(write_peft(pdir,"{\"r\":2,\"lora_alpha\":4}",mlp,2)==0);
        CHECK(lora_load(pdir,0,0)==NULL);                  /* a module colibri does not adapt */
        snprintf(cmd0,sizeof(cmd0),"rm -rf %s",pdir); system(cmd0);
    }
    /* cleanup */
    char cmd[1200]; snprintf(cmd,sizeof(cmd),"rm -rf %s",adir); system(cmd);

    free(t.A); free(t.B); free(x); free(y); free(yref); free(y0);
    puts("lora adapter tests: ok");
    return 0;
}
