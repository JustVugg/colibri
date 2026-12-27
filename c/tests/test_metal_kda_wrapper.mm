// Direct Metal backend regression for cached KDA persistent wrappers (#3629):
// copy-mode wrappers must see host-side state restores before each step, while
// zero-copy wrappers continue to alias host memory without a refresh copy.
#include "../backend_metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Arrays {
  float *win_q=nullptr,*win_k=nullptr,*win_v=nullptr;
  float *taps_q=nullptr,*taps_k=nullptr,*taps_v=nullptr;
  float *S=nullptr,*qt=nullptr,*kt=nullptr,*tv=nullptr;
  float *alpha=nullptr,*beta=nullptr,*oh=nullptr;
  size_t P_K_sz=0, P_sz=0, S_sz=0, a_sz=0, b_sz=0;
  ~Arrays(){
    for(float *p: {win_q,win_k,win_v,taps_q,taps_k,taps_v,S,qt,kt,tv,alpha,beta,oh})
      free(p);
  }
};

static float *alloc(size_t bytes){
  void *p=nullptr;
  if(posix_memalign(&p,16384,bytes?bytes:1)!=0) return nullptr;
  memset(p,0,bytes?bytes:1);
  return (float*)p;
}

static bool init_arrays(Arrays &a, int P, int K, int H, int hd, bool zero_copy, float seed){
  a.P_K_sz=(size_t)P*K*sizeof(float);
  a.P_sz=(size_t)P*sizeof(float);
  a.S_sz=(size_t)H*hd*hd*sizeof(float);
  a.a_sz=(size_t)H*hd*sizeof(float);
  a.b_sz=(size_t)H*sizeof(float);
  auto *ptr=&a.win_q;
  (void)ptr;
  a.win_q=alloc(a.P_K_sz); a.win_k=alloc(a.P_K_sz); a.win_v=alloc(a.P_K_sz);
  a.taps_q=alloc(a.P_K_sz); a.taps_k=alloc(a.P_K_sz); a.taps_v=alloc(a.P_K_sz);
  a.S=alloc(a.S_sz);
  a.qt=alloc(a.P_sz); a.kt=alloc(a.P_sz); a.tv=alloc(a.P_sz);
  a.alpha=alloc(a.a_sz); a.beta=alloc(a.b_sz); a.oh=alloc(a.a_sz);
  if(!a.win_q||!a.win_k||!a.win_v||!a.taps_q||!a.taps_k||!a.taps_v||!a.S||
     !a.qt||!a.kt||!a.tv||!a.alpha||!a.beta||!a.oh) return false;
  // The shape selects the path in wrap(): both pointer and byte size must be
  // 16 KB aligned for zero-copy; otherwise wrap() allocates a copy-mode MTLBuffer.
  if(zero_copy){
    if((a.P_K_sz%16384)||(a.S_sz%16384)) return false;
  } else {
    if(!(a.P_K_sz%16384) || !(a.S_sz%16384)) return false;
  }
  auto fill=[](float *p,size_t n,float s){
    for(size_t i=0;i<n;i++) p[i]=s*std::sin((float)(i+1)*0.173f);
  };
  fill(a.win_q,(size_t)P*K,0.10f+seed); fill(a.win_k,(size_t)P*K,-0.07f+seed);
  fill(a.win_v,(size_t)P*K,0.05f-seed);
  fill(a.taps_q,(size_t)P*K,0.03f+seed); fill(a.taps_k,(size_t)P*K,-0.02f+seed);
  fill(a.taps_v,(size_t)P*K,0.04f-seed);
  fill(a.S,(size_t)H*hd*hd,0.015f+seed);
  fill(a.qt,(size_t)P,0.08f+seed); fill(a.kt,(size_t)P,-0.06f+seed);
  fill(a.tv,(size_t)P,0.07f-seed);
  fill(a.alpha,(size_t)H*hd,0.72f+seed*0.1f);
  for(int h=0;h<H;h++) a.beta[h]=0.35f+0.01f*(float)h+seed;
  return true;
}

static void set_step_inputs(Arrays &a,int P,int H,int hd,float seed){
  auto fill=[](float *p,size_t n,float s){
    for(size_t i=0;i<n;i++) p[i]=s*std::sin((float)(i+3)*0.211f);
  };
  fill(a.qt,(size_t)P,0.11f+seed); fill(a.kt,(size_t)P,-0.09f+seed);
  fill(a.tv,(size_t)P,0.10f-seed);
  fill(a.alpha,(size_t)H*hd,0.66f+seed*0.07f);
  for(int h=0;h<H;h++) a.beta[h]=0.31f+0.013f*(float)h+seed;
  memset(a.oh,0,a.a_sz);
}

static bool close_vec(const std::vector<float>&a,const std::vector<float>&b,float eps=2e-5f){
  if(a.size()!=b.size()) return false;
  float maxd=0;
  for(size_t i=0;i<a.size();i++){
    if(!std::isfinite(a[i])||!std::isfinite(b[i])) return false;
    maxd=std::fmax(maxd,std::fabs(a[i]-b[i]));
  }
  return maxd<=eps;
}

static bool run_case(const char *name,bool zero_copy,int P,int K,int H,int hd){
  // Keep each case's host/fresh allocations alive for the whole process: the
  // persistent-wrapper cache is keyed by host pointer and intentionally assumes
  // model-lifetime allocations are never freed/reused during inference.
  Arrays &host=*new Arrays();
  Arrays &fresh=*new Arrays();
  if(!init_arrays(host,P,K,H,hd,zero_copy,0.0f) ||
     !init_arrays(fresh,P,K,H,hd,zero_copy,0.0f)){
    printf("  %-18s FAIL (allocation)\n",name); return false;
  }
  // First step populates the persistent wrapper cache with the GPU-updated
  // state returned to host memory.
  set_step_inputs(host,P,H,hd,0.0f);
  if(!coli_metal_kda_fused_token(host.win_q,host.qt,host.win_k,host.kt,
       host.win_v,host.tv,host.taps_q,host.taps_k,host.taps_v,host.S,
       host.alpha,host.beta,host.oh,P,K,H,hd)){
    printf("  %-18s FAIL (first fused token)\n",name); return false;
  }
  // Simulate a host-side restore/reset: overwrite the host arrays while the
  // original pointer's wrapper remains cached. The fresh arrays have a
  // different pointer and no cached copy.
  auto fill=[](float *p,size_t n,float s){
    for(size_t i=0;i<n;i++) p[i]=s*std::cos((float)(i+5)*0.137f);
  };
  fill(host.win_q,(size_t)P*K,0.21f); fill(host.win_k,(size_t)P*K,-0.17f);
  fill(host.win_v,(size_t)P*K,0.13f); fill(host.S,(size_t)H*hd*hd,0.045f);
  memcpy(fresh.win_q,host.win_q,host.P_K_sz);
  memcpy(fresh.win_k,host.win_k,host.P_K_sz);
  memcpy(fresh.win_v,host.win_v,host.P_K_sz);
  memcpy(fresh.taps_q,host.taps_q,host.P_K_sz);
  memcpy(fresh.taps_k,host.taps_k,host.P_K_sz);
  memcpy(fresh.taps_v,host.taps_v,host.P_K_sz);
  memcpy(fresh.S,host.S,host.S_sz);
  set_step_inputs(host,P,H,hd,0.3f);
  set_step_inputs(fresh,P,H,hd,0.3f);
  if(!coli_metal_kda_fused_token(host.win_q,host.qt,host.win_k,host.kt,
       host.win_v,host.tv,host.taps_q,host.taps_k,host.taps_v,host.S,
       host.alpha,host.beta,host.oh,P,K,H,hd) ||
     !coli_metal_kda_fused_token(fresh.win_q,fresh.qt,fresh.win_k,fresh.kt,
       fresh.win_v,fresh.tv,fresh.taps_q,fresh.taps_k,fresh.taps_v,fresh.S,
       fresh.alpha,fresh.beta,fresh.oh,P,K,H,hd)){
    printf("  %-18s FAIL (restored fused token)\n",name); return false;
  }
  std::vector<float> hs(host.S,host.S+(size_t)H*hd*hd);
  std::vector<float> fs(fresh.S,fresh.S+(size_t)H*hd*hd);
  auto maxdiff=[](const std::vector<float>&a,const std::vector<float>&b){float m=0; for(size_t i=0;i<a.size();i++) m=std::fmax(m,std::fabs(a[i]-b[i])); return m;};
  bool s_ok=close_vec(hs,fs);
  std::vector<float> hq(host.win_q,host.win_q+(size_t)P*K);
  std::vector<float> fq(fresh.win_q,fresh.win_q+(size_t)P*K);
  bool q_ok=close_vec(hq,fq);
  std::vector<float> ho(host.oh,host.oh+(size_t)H*hd);
  std::vector<float> fo(fresh.oh,fresh.oh+(size_t)H*hd);
  bool o_ok=close_vec(ho,fo);
  bool ok=s_ok&&q_ok&&o_ok;
  printf("  %-18s %s (diff S=%.3g q=%.3g o=%.3g)\n",name,ok?"ok":"*** MISMATCH (stale cached wrapper)",maxdiff(hs,fs),maxdiff(hq,fq),maxdiff(ho,fo));
  return ok;
}

int main(){
  if(!coli_metal_init()){
    printf("SKIP: Metal backend unavailable\n");
    return 77;
  }
  bool ok=true;
  printf("Metal KDA persistent-wrapper regression:\n");
  // Copy mode: tiny fixture dimensions (state 2 KB, conv 512 B).
  ok=run_case("copy-mode",false,32,4,2,16)&&ok;
  // Zero-copy: sizes and pointers 16 KB aligned (conv 16 KB, state 16 KB).
  ok=run_case("zero-copy",true,1024,4,16,16)&&ok;
  coli_metal_shutdown();
  printf(ok?"PASS: copy-mode refresh and zero-copy fast path\n":"FAIL: wrapper regression\n");
  return ok?0:1;
}
