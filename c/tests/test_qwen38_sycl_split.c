/* The real GGUF tier on the host-only backend. Exercise the decision
 * before warmup, including loads after a disabled or failed split. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"
#include "../coli_env.h"
#define coli_cuda_mem_info original_mem_info
#include "qwen36_fake_cuda.h"
#undef coli_cuda_mem_info

static int unread=-1, heated, manual;
int coli_cuda_mem_info(int device, size_t *freeb, size_t *total){
    return device!=unread && original_mem_info(device,freeb,total);
}
#include "../qwen36_tier.c"

static int failed, connected=1, first=1;
static int pair(int a,int b){ return connected && a==first && b==1-first; }
static void check(int ok,const char *label){
    if(!ok){ fprintf(stderr,"FAIL: %s\n",label); failed++; }
}
enum { NL=3, NE=5, D=256, TRUNK=4096, SLOT=3*(256*66+3*256) };

static void trial(const char *label, int slots, int expected){
    const int types[NL]={16,16,16};
    const size_t bytes[NL]={256*66,256*66,256*66};
    char budget[64];
    snprintf(budget,sizeof budget,"%.17g",((64u<<20)+TRUNK+slots*SLOT)/1073741824.);
    setenv("CUDA_EXPERT_GB",manual ? "100" : budget,1);
    qt_trunk_together(1);
    qt_q38_split_offer(pair);
    int ok=qt_init_gguf(NL,NE,D,D,NE,2,types,types,bytes,bytes,1);
    qt_q38_split_offer(NULL);
    unsetenv("HEAT_FILE");  /* qt_shutdown must not update this input */
    check(ok,label);
    if(!ok) return;
    check(qt_q38_split_mode()==expected,label);
    if(expected){
        check(G_aslot==SLOT && G_arena_on,"uniform padded slots");
        const int n=expected==1 ? NL*((NE+1)/2) : slots;
        check(G_aslots[0]==n && G_aslots[1]==NL*NE-n,"two charged arenas");
        uint32_t hits[NE]={0,0,0,0,32}, *counts[NL]={hits,hits,hits};
        qt_heat_order(counts,NL,NE);   /* a new ranking must not move the homes */
        for(int e=0;e<NE;e++) for(int l=0;l<NL;l++)
            check(home2(l,e)==(expected==1 ? e%2 : heated ? l*NE+e<NL*NE-n : e*NL+l>=n),label);
    } else check(!G.q38_home,"no stale mapping");
    qt_shutdown();
    check(!G.q38_home && !qt_q38_split_mode(),"shutdown clears homes");
}

int main(void){
    fake_ndev=2; fake_block_elems=256;
    setenv("COLI_CUDA","1",1); setenv("COLI_GPUS","1,0",1);
    setenv("COLI_SYCL_PEER_CONTEXT","1",1);
    setenv("COLI_PLACE","auto",1); setenv("QT_GGUF_ARENA","1",1);
    unsetenv("COLI_CUDA_CHAIN_SPLIT"); unsetenv("COLI_CUDA_CHAIN_SPLIT_REST");
    unsetenv("COLI_CUDA_CHAIN_PEER"); unsetenv("COLI_CUDA_CHAIN_PEER_COPY");
    unsetenv("HEAT_FILE"); unsetenv("QT_HOME"); unsetenv("COLI_CUDA_P2P");
    unsetenv("QT_FAIL_INIT_LATE");
    unsetenv("COLI_SYCL_CHAIN_SPLIT"); unsetenv("COLI_SYCL_CHAIN_SPLIT_REST");
    unsetenv("COLI_SYCL_CHAIN_PEER"); unsetenv("COLI_SYCL_CHAIN_PEER_COPY"); unsetenv("COLI_SYCL_P2P");
    setenv("COLI_CUDA_HEADROOM_MB","512",1);
    qt_trunk_offer("chain",0,TRUNK);
    trial("default",10,0);
    setenv("COLI_SYCL_CHAIN_SPLIT","1",1); coli_env_sycl_aliases();
    trial("odd strided share",9,1);
    trial("one slot short on first",8,0);
    for(unread=0;unread<2;unread++) trial("unreadable memory",10,0);
    unread=-1;
    manual=1; fake_free_bytes=(512ull<<20)+(64ull<<20)+TRUNK+8*SLOT;
    trial("manual budget clamped to physical memory",9,0);
    fake_free_bytes=2ull<<30; manual=0;
    setenv("COLI_CUDA_CHAIN_PEER","0",1); trial("peer disabled",10,0);
    unsetenv("COLI_CUDA_CHAIN_PEER");
    connected=0; trial("not in a shared context",9,0); connected=1;
    unsetenv("COLI_SYCL_PEER_CONTEXT");
    trial("context unset",9,0);
    qt_peer_context_want(1);
    trial("context must be explicit even after a Qwen36 request",9,0);
    check(getenv("COLI_SYCL_PEER_CONTEXT")==NULL,"no inherited automatic context");
    qt_peer_context_want(0);
    setenv("COLI_SYCL_PEER_CONTEXT","0",1); trial("context off",9,0);
    setenv("COLI_SYCL_PEER_CONTEXT","1",1);
    setenv("COLI_CUDA_CHAIN_PEER_COPY","0",1); trial("copy off",9,0);
    unsetenv("COLI_CUDA_CHAIN_PEER_COPY");
    setenv("COLI_CUDA_P2P","0",1); trial("P2P disabled",9,0);
    unsetenv("COLI_CUDA_P2P");
    setenv("COLI_SYCL_CHAIN_SPLIT_REST","1",1); coli_env_sycl_aliases();
    trial("priority over strided",11,2);
    trial("second share too large",7,0);
    trial("no work on second",15,0);
    setenv("COLI_CUDA_CHAIN_SPLIT","0",1); coli_env_sycl_aliases();
    trial("canonical disable wins over both aliases",11,0);
    unsetenv("COLI_CUDA_CHAIN_SPLIT");
    const char *heat="test_qwen38_sycl_split.heat";
    FILE *fp=fopen(heat,"wbx");
    check(fp!=NULL,"create a new heat file");
    if(fp){
        uint32_t values[3+NL*NE]={0x51544831u, NL, NE};
        for(int i=0;i<NL*NE;i++) values[3+i]=i+1;
        check(fwrite(values,sizeof values,1,fp)==1,"write initial heat");
        check(fclose(fp)==0,"close initial heat");
        heated=1; setenv("HEAT_FILE",heat,1); trial("hottest experts on first",11,2); heated=0;
        remove(heat);
    }
    fake_alloc_fail=1; trial("arena refused",11,0); fake_alloc_fail=0;
    setenv("COLI_PLACE","off",1); trial("no automatic placement",11,0);
    setenv("COLI_PLACE","auto",1);
    setenv("COLI_GPUS","0",1); trial("one selected",11,0);
    setenv("COLI_GPUS","0,1",1); first=0;
    trial("reverse selection, REST alone",10,2);
    fake_ndev=3; setenv("COLI_GPUS","0,1,2",1);
    trial("three selected",11,0);
    fake_ndev=2; trial("three selected, only two opened",11,0);
    check(fake_pipe_allocs==fake_pipe_frees,"all arenas released");
    printf("test_qwen38_sycl_split: %s\n",failed ? "FAIL" : "ok");
    return failed!=0;
}
