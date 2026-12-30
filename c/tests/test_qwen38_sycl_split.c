/* The real GGUF tier on the host-only backend. Exercise the decision
 * before warmup, including loads after a disabled or failed split. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"
#include "qwen36_fake_cuda.h"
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
    setenv("CUDA_EXPERT_GB",budget,1);
    qt_trunk_together(1);
    qt_q38_split_offer(pair);
    int ok=qt_init_gguf(NL,NE,D,D,NE,2,types,types,bytes,bytes,1);
    qt_q38_split_offer(NULL);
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
            check(home2(l,e)==(expected==1 ? e%2 : e*NL+l>=n),label);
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
    qt_trunk_offer("chain",0,TRUNK);
    trial("default",10,0);
    setenv("COLI_CUDA_CHAIN_SPLIT","1",1);
    trial("odd strided share",9,1);
    trial("one slot short on first",8,0);
    connected=0; trial("not in a shared context",9,0); connected=1;
    setenv("COLI_SYCL_PEER_CONTEXT","0",1); trial("context off",9,0);
    setenv("COLI_SYCL_PEER_CONTEXT","1",1);
    setenv("COLI_CUDA_CHAIN_PEER_COPY","0",1); trial("copy off",9,0);
    unsetenv("COLI_CUDA_CHAIN_PEER_COPY");
    setenv("COLI_CUDA_P2P","0",1); trial("P2P disabled",9,0);
    unsetenv("COLI_CUDA_P2P");
    setenv("COLI_CUDA_CHAIN_SPLIT_REST","1",1);
    trial("priority over strided",11,2);
    trial("second share too large",7,0);
    trial("no work on second",15,0);
    setenv("COLI_CUDA_CHAIN_SPLIT","0",1); trial("explicit off wins",11,0);
    unsetenv("COLI_CUDA_CHAIN_SPLIT");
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
