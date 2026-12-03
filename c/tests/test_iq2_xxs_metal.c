#include "../backend_metal.h"
#include "../ggml_quants.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
static uint32_t rng_state = 0x6d2b79f5u;
static uint32_t next_u32(void) {
rng_state ^= rng_state << 13;
rng_state ^= rng_state >> 17;
rng_state ^= rng_state << 5;
return rng_state;
}
static void fill_inputs(uint8_t *weights, size_t weight_bytes, int I, int O,
float *x) {
for (size_t i = 0; i < weight_bytes; i++) weights[i] = (uint8_t)next_u32();
for (int row = 0; row < O; row++)
for (int block = 0; block < I / 256; block++) {
uint8_t *scale = weights + (size_t)row * (I / 256) * 66 + block * 66;
scale[0] = 0x00; scale[1] = 0x3c; /* finite f16 1.0 */
}
for (int i = 0; i < I; i++)
x[i] = ((int)(next_u32() % 2001) - 1000) * 0.001f;
}
static int compare(const char *label, const float *actual, const float *reference,
int O, double tolerance) {
double max_abs = 0.0, max_ref = 0.0, sum_sq = 0.0, sum_ref_sq = 0.0;
for (int i = 0; i < O; i++) {
double d = fabs((double)actual[i] - reference[i]);
if (!isfinite(actual[i]) || !isfinite(reference[i])) {
printf("  %-28s non-finite result MISMATCH\n", label);
return 0;
}
if (d > max_abs) max_abs = d;
if (fabs(reference[i]) > max_ref) max_ref = fabs(reference[i]);
sum_sq += d * d;
sum_ref_sq += (double)reference[i] * reference[i];
}
double max_norm = max_abs / (max_ref + 1e-12);
double rms_norm = sqrt(sum_sq / (sum_ref_sq + 1e-24));
printf("  %-28s max_abs=%.7g max_norm=%.7g rms_norm=%.7g %s\n",
label, max_abs, max_norm, rms_norm,
max_norm <= tolerance ? "ok" : "MISMATCH");
return max_norm <= tolerance;
}
#ifndef C30E_NUMERIC_ONLY
typedef struct {
const int8_t *q; const float *d; const void *weights; float *out; int I, O;
pthread_mutex_t lock; pthread_cond_t cv; int started, done, ok;
} lifetime_call;
static void *lifetime_gpu_thread(void *opaque) {
lifetime_call *c=(lifetime_call *)opaque;
pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
int ok=coli_metal_iq2_xxs_gemv(NULL,c->out,c->q,c->d,c->weights,c->I,c->O);
pthread_mutex_lock(&c->lock); c->ok=ok; c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
return NULL;
}
static void *lifetime_old_gemm_thread(void *opaque) {
lifetime_call *c=(lifetime_call *)opaque;
pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
int ok=coli_metal_gemm(c->out,c->d,c->weights,
(const float *)((const char *)c->weights+8192),1,1,c->I,c->O,0);
pthread_mutex_lock(&c->lock); c->ok=ok; c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
return NULL;
}
static void *lifetime_unregister_thread(void *opaque) {
lifetime_call *c=(lifetime_call *)opaque;
pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
coli_metal_unregister((void *)c->weights);
pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
return NULL;
}
static void *lifetime_shutdown_thread(void *opaque) {
lifetime_call *c=(lifetime_call *)opaque;
pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
coli_metal_shutdown();
pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
return NULL;
}
static void *lifetime_init_thread(void *opaque) {
lifetime_call *c=(lifetime_call *)opaque;
pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
int ok=coli_metal_init();
pthread_mutex_lock(&c->lock); c->ok=ok; c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
return NULL;
}
static int call_started(lifetime_call *c) {
struct timespec deadline; clock_gettime(CLOCK_REALTIME,&deadline); deadline.tv_sec+=5;
pthread_mutex_lock(&c->lock);
while(!c->started && !pthread_cond_timedwait(&c->cv,&c->lock,&deadline)) {}
int ok=c->started; pthread_mutex_unlock(&c->lock); return ok;
}
typedef struct {
 ColiMetalTensor *tensor;
 const int8_t *q;
 const float *d;
 const void *weights;
 float *out;
 int I,O, started,done,ok;
 pthread_mutex_t lock;
 pthread_cond_t cv;
} copied_teardown_call;
static void *copied_gemv_thread(void *opaque) {
 copied_teardown_call *c=(copied_teardown_call *)opaque;
 pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
 c->ok=coli_metal_iq2_xxs_gemv(&c->tensor,c->out,c->q,c->d,c->weights,c->I,c->O);
 pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
 return NULL;
}
static void *copied_free_thread(void *opaque) {
 copied_teardown_call *c=(copied_teardown_call *)opaque;
 pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
 coli_metal_tensor_free(c->tensor);
 pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
 return NULL;
}
static int run_copied_tensor_teardown_regression(void) {
 const int I=256,O=8;
 const size_t page=16384,n=page;
 uint8_t *weights=NULL; float *x=calloc(I,sizeof *x), *out=calloc(O,sizeof *out);
 if(posix_memalign((void **)&weights,page,n)||!x||!out) { free(weights);free(x);free(out);return 1; }
 fill_inputs(weights,n,I,O,x);
 gq_act act={0}; int ok=!gq_act_set(&act,x,1,I);
 copied_teardown_call gpu={NULL,act.q,act.d,weights,out,I,O,0,0,0,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER};
 copied_teardown_call free_call={NULL,NULL,NULL,NULL,NULL,I,O,0,0,0,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER};
 pthread_t gt,ft;
 coli_metal_test_pause_before_commit(1);
 ok &= !pthread_create(&gt,NULL,copied_gemv_thread,&gpu);
 ok &= coli_metal_test_wait_paused(5000);
 free_call.tensor=gpu.tensor;
 ok &= !pthread_create(&ft,NULL,copied_free_thread,&free_call);
 pthread_mutex_lock(&free_call.lock);
 while(!free_call.started && !pthread_cond_wait(&free_call.cv,&free_call.lock)) {}
 ok &= !free_call.done;
 pthread_mutex_unlock(&free_call.lock);
 coli_metal_test_resume_before_commit();
 pthread_join(gt,NULL);
 pthread_mutex_lock(&gpu.lock); ok &= gpu.done&&gpu.ok&&gpu.tensor!=NULL; pthread_mutex_unlock(&gpu.lock);
 pthread_join(ft,NULL);
 pthread_mutex_lock(&free_call.lock); ok &= free_call.done; pthread_mutex_unlock(&free_call.lock);
 printf("  %-28s %s\n","copied tensor teardown",ok?"ok":"MISMATCH");
  pthread_cond_destroy(&gpu.cv); pthread_mutex_destroy(&gpu.lock);
  pthread_cond_destroy(&free_call.cv); pthread_mutex_destroy(&free_call.lock);
  gq_act_free(&act); free(weights);free(x);free(out); return ok?0:1;
}
typedef struct {
  pthread_mutex_t lock;
  pthread_cond_t cv;
  int started,done,ok;
  float *data;
  size_t n;
} stress_call;
static void *stress_add_thread(void *opaque) {
  stress_call *c=(stress_call *)opaque;
  float b[256];
  pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
  for(size_t i=0;i<c->n;i++) b[i%256]=(float)i;
  c->ok=1;
  for(int i=0;i<200;i++) {
   memcpy(c->data,b,256*sizeof(float));
   c->ok &= coli_metal_add(c->data,b,256)==1;
  }
  pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
  return NULL;
}
static int run_teardown_admission_stress(void) {
  const size_t n=256;
  float *a=malloc(n*sizeof(float)), *b=malloc(n*sizeof(float));
  if(!a||!b) { free(a);free(b);return 1; }
  for(size_t i=0;i<n;i++) { a[i]=(float)i;b[i]=1.f; }
  stress_call c={PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0,1,a,n};
  pthread_t add_thread;
  if(pthread_create(&add_thread,NULL,stress_add_thread,&c)) { free(a);free(b);return 1; }
  pthread_mutex_lock(&c.lock); while(!c.started) pthread_cond_wait(&c.cv,&c.lock); pthread_mutex_unlock(&c.lock);
  int ok=1;
  void *slots[4]={NULL,NULL,NULL,NULL};
  for(int i=0;i<4;i++) {
   void *base=NULL;
   if(posix_memalign(&base,16384,16384)) { ok=0;continue; }
   memset(base,0,16384);
   slots[i]=base;
   ColiMetalSlotBuffer *slot=coli_metal_slot_register(base,16384);
   ok &= slot!=NULL;
   if(slot) coli_metal_slot_unregister(slot);
  }
  pthread_join(add_thread,NULL);
  pthread_mutex_lock(&c.lock); ok &= c.done&&c.ok; pthread_mutex_unlock(&c.lock);
  for(int i=0;i<4;i++) free(slots[i]);
  pthread_mutex_destroy(&c.lock); pthread_cond_destroy(&c.cv);
  free(a);free(b);
  printf("  %-28s %s\n","teardown admission stress",ok?"ok":"MISMATCH");
  return ok?0:1;
}
static int run_lifetime_regression(void) {
const int I=256,O=8; const size_t page=16384, n=page;
uint8_t *a=NULL,*b=NULL,*pair=NULL; float *x=calloc(I,sizeof *x), *oa=calloc(O,sizeof *oa), *ob=calloc(O,sizeof *ob);
if(posix_memalign((void **)&a,page,n)||posix_memalign((void **)&b,page,n)||posix_memalign((void **)&pair,page,2*n)||!x||!oa||!ob) return 1;
fill_inputs(a,(size_t)O*66,I,O,x); memcpy(b,a,(size_t)O*66);
gq_act act; memset(&act,0,sizeof act); if(gq_act_set(&act,x,1,I)) return 1;
int ok=coli_metal_register_checked(a,n) && coli_metal_register_checked(b,n);
/* Exact duplicate is safe/idempotent; overlap and replacement are refused. */
ok &= coli_metal_register_checked(a,n);
ok &= coli_metal_register_checked(pair,2*n);
ok &= !coli_metal_register_checked(pair+page,n);
coli_metal_unregister(pair);
lifetime_call gpu={act.q,act.d,a,oa,I,O,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0,0};
lifetime_call unreg={0}; pthread_mutex_init(&unreg.lock,NULL); pthread_cond_init(&unreg.cv,NULL); unreg.weights=a;
lifetime_call unreg2={0}; pthread_mutex_init(&unreg2.lock,NULL); pthread_cond_init(&unreg2.cv,NULL); unreg2.weights=a;
pthread_t gt,ut,ut2;
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&gt,NULL,lifetime_gpu_thread,&gpu);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&ut,NULL,lifetime_unregister_thread,&unreg);
ok &= call_started(&unreg) && coli_metal_test_wait_retired(5000);
ok &= !pthread_create(&ut2,NULL,lifetime_unregister_thread,&unreg2);
ok &= call_started(&unreg2) && coli_metal_test_wait_retirement_joiner(5000);
/* A is retiring: new A acquisition must fail, but unrelated B still runs. */
ok &= !coli_metal_register_checked(a,n);
ok &= !coli_metal_iq2_xxs_gemv(NULL,oa,act.q,act.d,a,I,O);
ok &= coli_metal_iq2_xxs_gemv(NULL,ob,act.q,act.d,b,I,O);
pthread_mutex_lock(&unreg.lock); ok &= !unreg.done; pthread_mutex_unlock(&unreg.lock);
pthread_mutex_lock(&unreg2.lock); ok &= !unreg2.done; pthread_mutex_unlock(&unreg2.lock);
coli_metal_test_resume_before_commit();
pthread_join(gt,NULL); pthread_join(ut,NULL); pthread_join(ut2,NULL);
ok &= gpu.ok && unreg.done && unreg2.done;
/* A is now safely retired; B remains independently usable and then drains. */
ok &= coli_metal_iq2_xxs_gemv(NULL,ob,act.q,act.d,b,I,O);
coli_metal_unregister(b);
printf("  %-28s %s\n", "registration lifetime", ok?"ok":"MISMATCH");
pthread_cond_destroy(&gpu.cv); pthread_mutex_destroy(&gpu.lock); pthread_cond_destroy(&unreg.cv); pthread_mutex_destroy(&unreg.lock);
pthread_cond_destroy(&unreg2.cv); pthread_mutex_destroy(&unreg2.lock);
gq_act_free(&act); free(a); free(b); free(pair); free(x); free(oa); free(ob); return ok?0:1;
}
static int run_shutdown_regression(void) {
const int I=256,O=8; const size_t page=16384;
uint8_t *a=NULL; float x[256], out[8], other[8];
if (posix_memalign((void **)&a,page,page)) return 1;
fill_inputs(a,(size_t)O*66,I,O,x);
gq_act act={0};
if (gq_act_set(&act,x,1,I) || !coli_metal_register_checked(a,page)) { free(a); return 1; }
lifetime_call gpu={act.q,act.d,a,out,I,O,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0,0};
lifetime_call shutdown_call={0}, init_call={0};
pthread_mutex_init(&shutdown_call.lock,NULL); pthread_cond_init(&shutdown_call.cv,NULL);
pthread_mutex_init(&init_call.lock,NULL); pthread_cond_init(&init_call.cv,NULL);
pthread_t gt,st,it;
int ok=1;
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&gt,NULL,lifetime_gpu_thread,&gpu);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&st,NULL,lifetime_shutdown_thread,&shutdown_call);
ok &= call_started(&shutdown_call) && coli_metal_test_wait_registry_closed(5000);
ok &= !coli_metal_iq2_xxs_gemv(NULL,other,act.q,act.d,a,I,O);
ok &= !pthread_create(&it,NULL,lifetime_init_thread,&init_call);
ok &= call_started(&init_call);
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
pthread_mutex_lock(&init_call.lock); ok &= !init_call.done; pthread_mutex_unlock(&init_call.lock);
coli_metal_test_resume_before_commit();
pthread_join(gt,NULL); pthread_join(st,NULL); pthread_join(it,NULL);
ok &= gpu.ok && shutdown_call.done && init_call.done && init_call.ok;
ok &= coli_metal_register_checked(a,page);
ok &= coli_metal_iq2_xxs_gemv(NULL,other,act.q,act.d,a,I,O);
coli_metal_unregister(a);
printf("  %-28s %s\n","IQ2 shutdown/reinit",ok?"ok":"MISMATCH");
pthread_cond_destroy(&gpu.cv); pthread_mutex_destroy(&gpu.lock);
pthread_cond_destroy(&shutdown_call.cv); pthread_mutex_destroy(&shutdown_call.lock);
pthread_cond_destroy(&init_call.cv); pthread_mutex_destroy(&init_call.lock);
gq_act_free(&act); free(a); return ok?0:1;
}
static int run_old_gemm_shutdown_regression(void) {
const int I=256,O=8; const size_t page=16384;
unsigned char *a=NULL; float x[256], out[8];
if (posix_memalign((void **)&a,page,page)) return 1;
memset(a,0,page);
for (int i=0;i<I;i++) x[i]=1.f;
for (int i=0;i<O;i++) { ((float *)(a+8192))[i]=1.f; out[i]=1.f; }
if (!coli_metal_register_checked(a,page)) { free(a); return 1; }
lifetime_call gpu={NULL,x,a,out,I,O,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0,0};
lifetime_call shutdown_call={0};
pthread_mutex_init(&shutdown_call.lock,NULL); pthread_cond_init(&shutdown_call.cv,NULL);
pthread_t gt,st; int ok=1;
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&gt,NULL,lifetime_old_gemm_thread,&gpu);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&st,NULL,lifetime_shutdown_thread,&shutdown_call);
ok &= call_started(&shutdown_call) && coli_metal_test_wait_registry_closed(5000);
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
coli_metal_test_resume_before_commit();
pthread_join(gt,NULL); pthread_join(st,NULL);
ok &= gpu.ok && shutdown_call.done;
for (int i=0;i<O;i++) ok &= out[i]==0.f;
ok &= coli_metal_init();
printf("  %-28s %s\n","old GEMM shutdown",ok?"ok":"MISMATCH");
pthread_cond_destroy(&gpu.cv); pthread_mutex_destroy(&gpu.lock);
pthread_cond_destroy(&shutdown_call.cv); pthread_mutex_destroy(&shutdown_call.lock);
free(a); return ok?0:1;
}
/* ---- backend-wide admission and async-handle deterministic fixtures ---- */
typedef struct {
int nb, D, Iinter, fmt, qgs;
const void *g[1], *u[1], *d[1];
const float *gs[1], *us[1], *ds[1];
float xg[16], out[16], rw[1];
int xoff[1], nr[1], rows[1];
ColiMetalMoeHandle *h;
pthread_mutex_t lock; pthread_cond_t cv; int started, done;
} moe_fixture;
static void moe_fixture_init(moe_fixture *f, unsigned char *a) {
f->nb=1; f->D=16; f->Iinter=16; f->fmt=1; f->qgs=0;
memset(a,0,16384);
f->g[0]=a; f->u[0]=a+256; f->d[0]=a+512;
float *gs=(float *)(a+768), *us=(float *)(a+832), *ds=(float *)(a+896);
for (int i=0;i<16;i++) { gs[i]=1.f; us[i]=1.f; ds[i]=1.f; f->xg[i]=0.f; f->out[i]=7.f; }
f->gs[0]=gs; f->us[0]=us; f->ds[0]=ds;
f->xoff[0]=0; f->nr[0]=1; f->rows[0]=0; f->rw[0]=1.f; f->h=NULL;
f->started=0; f->done=0;
pthread_mutex_init(&f->lock,NULL); pthread_cond_init(&f->cv,NULL);
}
typedef struct {
  ColiMetalSlotBuffer *slot;
  pthread_mutex_t lock;
  pthread_cond_t cv;
  int started,done;
} async_teardown_call;
static void *async_begin_for_teardown(void *opaque) {
  moe_fixture *f=(moe_fixture *)opaque;
  f->h=coli_metal_moe_block_begin(f->nb,f->D,f->Iinter,f->fmt,f->qgs,f->g,f->u,f->d,
  f->gs,f->us,f->ds,f->xg,f->xoff,f->nr,f->rows,f->rw);
  pthread_mutex_lock(&f->lock); f->done=1; pthread_cond_broadcast(&f->cv); pthread_mutex_unlock(&f->lock);
  return NULL;
}
static void *async_slot_free_thread(void *opaque) {
  async_teardown_call *c=(async_teardown_call *)opaque;
  pthread_mutex_lock(&c->lock); c->started=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
  coli_metal_slot_unregister(c->slot);
  pthread_mutex_lock(&c->lock); c->done=1; pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->lock);
  return NULL;
}
static int run_async_teardown_transfer_regression(void) {
  const size_t page=16384;
  unsigned char *weights=NULL; void *slot_base=NULL;
  if(posix_memalign((void **)&weights,page,page)||posix_memalign(&slot_base,page,page)) {
   free(weights);free(slot_base);return 1;
  }
  memset(weights,0,page); memset(slot_base,0,page);
  moe_fixture f; moe_fixture_init(&f,weights);
  int ok=coli_metal_register_checked(weights,page);
  ColiMetalSlotBuffer *slot=coli_metal_slot_register(slot_base,page);
  ok &= slot!=NULL;
  async_teardown_call sf={slot,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0};
  pthread_t bt,ft;
  coli_metal_test_pause_before_commit(1);
  ok &= !pthread_create(&bt,NULL,async_begin_for_teardown,&f);
  ok &= coli_metal_test_wait_paused(5000);
  ok &= !pthread_create(&ft,NULL,async_slot_free_thread,&sf);
  pthread_mutex_lock(&sf.lock);
  while(!sf.started) pthread_cond_wait(&sf.cv,&sf.lock);
  ok &= !sf.done;
  pthread_mutex_unlock(&sf.lock);
  coli_metal_test_resume_before_commit();
  pthread_join(bt,NULL);
  ok &= f.h!=NULL;
  if(f.h) coli_metal_moe_block_abandon(f.h);
  pthread_join(ft,NULL);
  pthread_mutex_lock(&sf.lock); ok &= sf.done; pthread_mutex_unlock(&sf.lock);
  coli_metal_unregister(weights);
  pthread_cond_destroy(&f.cv);pthread_mutex_destroy(&f.lock);
  pthread_cond_destroy(&sf.cv);pthread_mutex_destroy(&sf.lock);
  free(weights);free(slot_base);
  printf("  %-28s %s\n","async teardown transfer",ok?"ok":"MISMATCH");
  return ok?0:1;
}
static void *moe_begin_thread(void *op) {
moe_fixture *f=(moe_fixture *)op;
pthread_mutex_lock(&f->lock); f->started=1; pthread_cond_broadcast(&f->cv); pthread_mutex_unlock(&f->lock);
f->h=coli_metal_moe_block_begin(f->nb,f->D,f->Iinter,f->fmt,f->qgs,f->g,f->u,f->d,
f->gs,f->us,f->ds,f->xg,f->xoff,f->nr,f->rows,f->rw);
pthread_mutex_lock(&f->lock); f->done=1; pthread_cond_broadcast(&f->cv); pthread_mutex_unlock(&f->lock);
return NULL;
}
static int run_async_handle_regression(void) {
const size_t page=16384;
unsigned char *a=NULL;
if (posix_memalign((void **)&a,page,page)) return 1;
moe_fixture f; moe_fixture_init(&f,a);
lifetime_call shutdown_call={0};
pthread_mutex_init(&shutdown_call.lock,NULL); pthread_cond_init(&shutdown_call.cv,NULL);
pthread_t bt,st; int ok=coli_metal_register_checked(a,page);
/* Identity matrices and x=1 give a nonzero scatter, distinguishing a retained
 * result from an untouched output after destroying the source allocation. */
for (int i=0;i<16;i++) {
    a[17*i]=a[256+17*i]=a[512+17*i]=1;
    f.xg[i]=1.f;
}
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&bt,NULL,moe_begin_thread,&f);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&st,NULL,lifetime_shutdown_thread,&shutdown_call);
ok &= call_started(&shutdown_call) && coli_metal_test_wait_registry_closed(5000);
/* A new begin after closed admission must fail closed. */
ok &= coli_metal_moe_block_begin(f.nb,f.D,f.Iinter,f.fmt,f.qgs,f.g,f.u,f.d,
f.gs,f.us,f.ds,f.xg,f.xoff,f.nr,f.rows,f.rw)==NULL;
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
coli_metal_test_resume_before_commit();
pthread_join(bt,NULL);
ok &= f.h!=NULL;
/* The transferred handle terminal is required before shutdown can drain.
 * Abandon releases its guarded ownership; end/fault has separate coverage. */
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
if(f.h) { coli_metal_moe_block_abandon(f.h); f.h=NULL; }
ok &= coli_metal_moe_block_end(NULL,f.out)==0; coli_metal_moe_block_abandon(NULL);
pthread_join(st,NULL);
ok &= shutdown_call.done;
free(a); a=NULL;
ok &= coli_metal_init();
if (posix_memalign((void **)&a,page,page)) return 1;
pthread_cond_destroy(&f.cv); pthread_mutex_destroy(&f.lock);
moe_fixture_init(&f,a);
ok &= coli_metal_register_checked(a,page);
ColiMetalMoeHandle *h=coli_metal_moe_block_begin(f.nb,f.D,f.Iinter,f.fmt,f.qgs,
f.g,f.u,f.d,f.gs,f.us,f.ds,f.xg,f.xoff,f.nr,f.rows,f.rw);
ok &= h!=NULL;
coli_metal_moe_block_abandon(h);
coli_metal_unregister(a);
printf("  %-28s %s\n","async handle abandon",ok?"ok":"MISMATCH");
pthread_cond_destroy(&f.cv); pthread_mutex_destroy(&f.lock);
pthread_cond_destroy(&shutdown_call.cv); pthread_mutex_destroy(&shutdown_call.lock);
free(a); return ok?0:1;
}
static int run_backend_admission_regression(void) {
const int I=256,O=8; const size_t page=16384;
uint8_t *a=NULL; float x[256], out[8];
if (posix_memalign((void **)&a,page,page)) return 1;
fill_inputs(a,(size_t)O*66,I,O,x);
gq_act act={0};
if (gq_act_set(&act,x,1,I) || !coli_metal_register_checked(a,page)) { free(a); return 1; }
lifetime_call gpu={act.q,act.d,a,out,I,O,PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0,0};
lifetime_call shutdown_call={0};
pthread_mutex_init(&shutdown_call.lock,NULL); pthread_cond_init(&shutdown_call.cv,NULL);
pthread_t gt,st; int ok=1;
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&gt,NULL,lifetime_gpu_thread,&gpu);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&st,NULL,lifetime_shutdown_thread,&shutdown_call);
ok &= call_started(&shutdown_call) && coli_metal_test_wait_registry_closed(5000);
/* These used to be unguarded; with closed admission they must all fail closed. */
float v[16]={0}, w[16], o[16], ww[8]; int idx[8], keff[1];
for (int i=0;i<16;i++) w[i]=1.f;
ok &= coli_metal_rmsnorm(v,w,1,16,1e-6f)==0;
ok &= coli_metal_add(o,v,16)==0;
ok &= coli_metal_silu_mul(o,v,16)==0;
ok &= coli_metal_silu_mul_clamped(o,v,16,1.f)==0;
ok &= coli_metal_matmul(NULL,o,v,w,w,1,1,16,16,0)==0;
ok &= coli_metal_matmul_affine(NULL,o,v,1,NULL)==0;
ok &= coli_metal_matmul_affine_slot(NULL,0,0,0,o,v,1,NULL)==0;
ok &= coli_metal_rtop8(1,v,w,1,16,8,8,1.f,1,1.f,idx,ww,keff)==0;
ok &= coli_metal_train_tmul(v,v,w,w,1,0,1,16,16)==0;
ok &= coli_metal_train_lora_fwd(NULL,NULL,v,NULL,NULL,1.f,1,16,16,4)==0;
ok &= coli_metal_train_lora_bwd(NULL,NULL,NULL,v,NULL,NULL,NULL,NULL,1.f,1,16,16,4)==0;
ok &= coli_metal_kv_write(v,v,v,v,w,1,0,16,16,1e-6f,1.f)==0;
ok &= coli_metal_kv_clear(v,v,0,1,16,16)==0;
ok &= coli_metal_kda_state(v,v,v,v,v,w,v,1,16)==0;
ok &= coli_metal_kda_conv_silu(v,v,w,16,4)==0;
ok &= coli_metal_kda_l2_norm(v,v,1,16,1.f)==0;
ok &= coli_metal_kda_fused_token(v,v,v,v,v,v,w,w,w,v,v,v,v,16,4,1,16)==0;
/* Guarded slab-dispatch entry points also fail closed at the admission gate. */
{ const void *g[1]={w}, *u[1]={w}, *d[1]={w};
  const float *gs[1]={w}, *us[1]={w}, *ds[1]={w};
  int xo[1]={0}, nr[1]={1}, rwrow[1]={0}; float rwv[1]={1.f};
  ok &= coli_metal_moe_block(1,16,16,1,0,g,u,d,gs,us,ds,v,xo,nr,rwrow,rwv,o,1)==0;
  ok &= coli_metal_moe_block_begin(1,16,16,1,0,g,u,d,gs,us,ds,v,xo,nr,rwrow,rwv)==NULL; }
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
coli_metal_test_resume_before_commit();
pthread_join(gt,NULL); pthread_join(st,NULL);
ok &= gpu.ok && shutdown_call.done;
ok &= coli_metal_init();
printf("  %-28s %s\n","backend-wide admission",ok?"ok":"MISMATCH");
pthread_cond_destroy(&gpu.cv); pthread_mutex_destroy(&gpu.lock);
pthread_cond_destroy(&shutdown_call.cv); pthread_mutex_destroy(&shutdown_call.lock);
gq_act_free(&act); free(a); return ok?0:1;
}
static int run_owner_lifetime_regression(void) {
const int I=256,O=8; const size_t page=16384;
uint8_t *a=NULL; float x[256], out[8];
if (posix_memalign((void **)&a,page,page)) return 1;
fill_inputs(a,(size_t)O*66,I,O,x);
gq_act act={0};
if (gq_act_set(&act,x,1,I) || !coli_metal_register_checked(a,page)) { free(a); return 1; }
lifetime_call unreg={0};
pthread_mutex_init(&unreg.lock,NULL); pthread_cond_init(&unreg.cv,NULL); unreg.weights=a;
pthread_t ut; int ok=1;
ColiMetalOwnerHold *hold=coli_metal_owner_hold(a,page);
ok &= hold!=NULL;
ok &= !pthread_create(&ut,NULL,lifetime_unregister_thread,&unreg);
ok &= call_started(&unreg) && coli_metal_test_wait_retired(5000);
/* Retired: new leases fail, but unregister cannot drain while the owner holds. */
ok &= !coli_metal_iq2_xxs_gemv(NULL,out,act.q,act.d,a,I,O);
pthread_mutex_lock(&unreg.lock); ok &= !unreg.done; pthread_mutex_unlock(&unreg.lock);
coli_metal_owner_release(hold);
pthread_join(ut,NULL);
ok &= unreg.done;
/* Mapping destruction: after unregister, free + reallocate + re-register. */
memset(a,0xAA,page); free(a);
uint8_t *b=NULL;
ok &= !posix_memalign((void **)&b,page,page);
fill_inputs(b,(size_t)O*66,I,O,x);
ok &= coli_metal_register_checked(b,page);
ok &= coli_metal_iq2_xxs_gemv(NULL,out,act.q,act.d,b,I,O);
coli_metal_unregister(b); free(b);
printf("  %-28s %s\n","owner/mapping lifetime",ok?"ok":"MISMATCH");
pthread_cond_destroy(&unreg.cv); pthread_mutex_destroy(&unreg.lock);
gq_act_free(&act); return ok?0:1;
}
static int run_partial_registration_regression(void) {
const size_t page=16384;
uint8_t *a=NULL,*b=NULL;
if (posix_memalign((void **)&a,page,page)||posix_memalign((void **)&b,page,page)) { free(a); free(b); return 1; }
int ok=1;
ok &= coli_metal_register_checked(a,page);
coli_metal_shutdown();
/* Closed admission refuses both a new registration and a new owner hold. */
ok &= !coli_metal_register_checked(b,page);
ok &= coli_metal_owner_hold(a,page)==NULL;
ok &= coli_metal_init();
/* The shutdown-drained mapping can be re-registered after reinit. */
ok &= coli_metal_register_checked(a,page);
ok &= coli_metal_register_checked(b,page);
ColiMetalOwnerHold *hold=coli_metal_owner_hold(b,page);
ok &= hold!=NULL;
coli_metal_owner_release(hold);
coli_metal_unregister(a); coli_metal_unregister(b);
printf("  %-28s %s\n","partial registration",ok?"ok":"MISMATCH");
free(a); free(b); return ok?0:1;
}
static int run_async_fault_regression(void) {
const size_t page=16384;
unsigned char *a=NULL;
if (posix_memalign((void **)&a,page,page)) return 1;
moe_fixture f; moe_fixture_init(&f,a);
int ok=coli_metal_register_checked(a,page);
ColiMetalMoeHandle *h=coli_metal_moe_block_begin(f.nb,f.D,f.Iinter,f.fmt,f.qgs,
f.g,f.u,f.d,f.gs,f.us,f.ds,f.xg,f.xoff,f.nr,f.rows,f.rw);
ok &= h!=NULL;
if (h) {
coli_metal_test_inject_moe_fault(1);
ok &= coli_metal_moe_block_end(h,f.out)==0;   // fault terminal, no scatter
coli_metal_test_inject_moe_fault(0);
for (int i=0;i<16;i++) ok &= f.out[i]==7.f;
}
/* Admission released exactly once at the fault terminal: shutdown must drain. */
coli_metal_shutdown();
ok &= coli_metal_init();
printf("  %-28s %s\n","async handle fault",ok?"ok":"MISMATCH");
pthread_cond_destroy(&f.cv); pthread_mutex_destroy(&f.lock);
free(a); return ok?0:1;
}
static int run_slot_lifecycle_regression(void) {
const size_t page=16384;
void *base=NULL;
if (posix_memalign(&base,page,page)) return 1;
memset(base,0,page);
int ok=1;
ok &= coli_metal_slot_register((char *)base+1,page)==NULL;  // unaligned refused
ColiMetalSlotBuffer *slot=coli_metal_slot_register(base,page);
ok &= slot!=NULL;
if (slot) coli_metal_slot_unregister(slot);
slot=coli_metal_slot_register(base,page);                  // re-register after unregister
ok &= slot!=NULL;
if (slot) coli_metal_slot_unregister(slot);
printf("  %-28s %s\n","slot lifecycle",ok?"ok":"MISMATCH");
free(base); return ok?0:1;
}
static void *moe_block_thread(void *op) {
moe_fixture *f=(moe_fixture *)op;
pthread_mutex_lock(&f->lock); f->started=1; pthread_cond_broadcast(&f->cv); pthread_mutex_unlock(&f->lock);
int ok=coli_metal_moe_block(f->nb,f->D,f->Iinter,f->fmt,f->qgs,f->g,f->u,f->d,
f->gs,f->us,f->ds,f->xg,f->xoff,f->nr,f->rows,f->rw,f->out,1);
pthread_mutex_lock(&f->lock); f->done=ok; pthread_cond_broadcast(&f->cv); pthread_mutex_unlock(&f->lock);
return NULL;
}
static int run_moe_shutdown_regression(void) {
const size_t page=16384;
unsigned char *a=NULL;
if (posix_memalign((void **)&a,page,page)) return 1;
moe_fixture f; moe_fixture_init(&f,a);
lifetime_call shutdown_call={0};
pthread_mutex_init(&shutdown_call.lock,NULL); pthread_cond_init(&shutdown_call.cv,NULL);
pthread_t mt,st; int ok=coli_metal_register_checked(a,page);
coli_metal_test_pause_before_commit(1);
ok &= !pthread_create(&mt,NULL,moe_block_thread,&f);
ok &= coli_metal_test_wait_paused(5000);
ok &= !pthread_create(&st,NULL,lifetime_shutdown_thread,&shutdown_call);
ok &= call_started(&shutdown_call) && coli_metal_test_wait_registry_closed(5000);
pthread_mutex_lock(&shutdown_call.lock); ok &= !shutdown_call.done; pthread_mutex_unlock(&shutdown_call.lock);
coli_metal_test_resume_before_commit();
pthread_join(mt,NULL); pthread_join(st,NULL);
ok &= f.done && shutdown_call.done;
for (int i=0;i<16;i++) ok &= f.out[i]==7.f;   // zero-weight scatter
ok &= coli_metal_init(); coli_metal_unregister(a);
printf("  %-28s %s\n","MoE sync shutdown",ok?"ok":"MISMATCH");
pthread_cond_destroy(&f.cv); pthread_mutex_destroy(&f.lock);
pthread_cond_destroy(&shutdown_call.cv); pthread_mutex_destroy(&shutdown_call.lock);
free(a); return ok?0:1;
}
static int run_spin_shutdown_regression(void) {
int ok=1;
coli_metal_spin_start();
coli_metal_spin_stop();
coli_metal_shutdown();   // must not hang with the detached spinner armed
ok &= coli_metal_init();
printf("  %-28s %s\n","spin stop/shutdown",ok?"ok":"MISMATCH");
return ok?0:1;
}
#endif
/* Numerical qualification for non-IQ2 public kernels. Managed-copy ops
 * (add/silu/rmsnorm) copy results back to host; wrap()-based KDA ops require
 * page-aligned host buffers for in-place visibility and are tested that way. */
static int run_elementwise_numeric_regression(void) {
const size_t n=256; int ok=1;
float *a=calloc(n,4), *b=calloc(n,4), *got=calloc(n,4), *ref=calloc(n,4);
if(!a||!b||!got||!ref){ free(a); free(b); free(got); free(ref); return 1; }
for(size_t i=0;i<n;i++){ a[i]=((float)(i%17)-8.f)*0.25f; b[i]=1.f+0.125f*(float)(i%7); }
memcpy(got,a,n*4); memcpy(ref,b,n*4);
ok &= coli_metal_add(got,ref,n)==1;
float e1=0,e2=0,e3=0,e4=0;
for(size_t i=0;i<n;i++){ float d=fabsf(got[i]-(a[i]+b[i])); if(d>e1)e1=d;
ok &= d<=1e-5f; }
printf("    add max_abs=%.7g\n",e1);
memcpy(got,a,n*4);
ok &= coli_metal_silu_mul(got,b,n)==1;
for(size_t i=0;i<n;i++){ float e=a[i]/(1.f+expf(-a[i]))*b[i]; float d=fabsf(got[i]-e);
if(d>e2)e2=d; ok &= d<=2e-5f*(1.f+fabsf(e)); }
printf("    silu max_abs=%.7g\n",e2);
float w[16]; for(int i=0;i<16;i++) w[i]=1.f+0.1f*(float)i;
memcpy(got,a,n*4);
for(int row=0;row<16;row++){
float s=0; for(int j=0;j<16;j++) s+=a[row*16+j]*a[row*16+j];
float rr=1.f/sqrtf(s/16.f+1e-6f);
for(int j=0;j<16;j++) ref[row*16+j]=a[row*16+j]*rr*w[j]; }
ok &= coli_metal_rmsnorm(got,w,16,16,1e-6f)==1;
for(size_t i=0;i<n;i++){ float d=fabsf(got[i]-ref[i]); if(d>e3)e3=d;
ok &= d<=2e-5f*(1.f+fabsf(ref[i])); }
printf("    rmsnorm max_abs=%.7g\n",e3);
/* Page-aligned KDA L2 norm: in-place zero-copy is the supported path. */
float *q=NULL,*k=NULL,*rq=NULL,*rk=NULL;
/* wrap() zero-copies only when len is a page multiple; a 128-byte range would
 * be copied with no write-back, so qualify the supported page-multiple path. */
if(posix_memalign((void**)&q,16384,16384)||posix_memalign((void**)&k,16384,16384)||
posix_memalign((void**)&rq,16384,16384)||posix_memalign((void**)&rk,16384,16384)) ok=0;
else {
/* coli_metal_kda_l2_norm wraps H*hd floats; that byte count must itself be a
 * page multiple for the in-place zero-copy path to be observable on the host. */
const int KH=4, KHD=1024, KN=KH*KHD; float kqs=1.f/sqrtf((float)KHD);
for(int i=0;i<KN;i++){ q[i]=0.5f+(float)(i%11)*0.125f; k[i]=0.25f+(float)(i%7)*0.25f; }
memcpy(rq,q,KN*4); memcpy(rk,k,KN*4);
ok &= coli_metal_kda_l2_norm(q,k,KH,KHD,kqs)==1;
for(int h=0;h<KH;h++){ float sq=0,sk=0;
for(int j=0;j<KHD;j++){ sq+=rq[h*KHD+j]*rq[h*KHD+j]; sk+=rk[h*KHD+j]*rk[h*KHD+j]; }
float iq=1.f/sqrtf(sq+1e-6f), ik=1.f/sqrtf(sk+1e-6f);
for(int j=0;j<KHD;j++){
float dq=fabsf(q[h*KHD+j]-rq[h*KHD+j]*iq*kqs), dk=fabsf(k[h*KHD+j]-rk[h*KHD+j]*ik);
if(dq>e4)e4=dq; if(dk>e4)e4=dk;
ok &= dq<=2e-5f && dk<=2e-5f; } }
printf("    kda_l2 max_abs=%.7g\n",e4);
free(q); free(k); free(rq); free(rk);
}
free(a); free(b); free(got); free(ref);
printf("  %-28s %s\n","elementwise/KDA numeric",ok?"ok":"MISMATCH");
return ok?0:1;
}
static int run_shape(int I, int O) {
const size_t row_bytes = (size_t)(I / 256) * 66;
const size_t weight_bytes = (size_t)O * row_bytes;
const size_t page = 16384;
const size_t alloc_bytes = (weight_bytes + page - 1) & ~(page - 1);
uint8_t *weights = NULL;
if (posix_memalign((void **)&weights, page, alloc_bytes)) return 1;
float *x = (float *)malloc((size_t)I * sizeof(float));
float *cpu = (float *)malloc((size_t)O * sizeof(float));
float *exact = (float *)malloc((size_t)O * sizeof(float));
float *gpu_registered = (float *)malloc((size_t)O * sizeof(float));
float *gpu_copied = (float *)malloc((size_t)O * sizeof(float));
if (!x || !cpu || !exact || !gpu_registered || !gpu_copied) {
free(weights); free(x); free(cpu); free(exact); free(gpu_registered); free(gpu_copied); return 1;
}
fill_inputs(weights, weight_bytes, I, O, x);
gq_act act; memset(&act, 0, sizeof act);
if (!gq_int_ok(GQ_IQ2_XXS, I) ||
gq_act_set(&act, x, 1, I) ||
gq_matmul(cpu, x, weights, GQ_IQ2_XXS, 1, I, O) ||
gq_matmul_f32(exact, x, weights, GQ_IQ2_XXS, 1, I, O)) {
fprintf(stderr, "CPU IQ2_XXS reference unavailable for I=%d O=%d\n", I, O);
gq_act_free(&act); free(weights); free(x); free(cpu); free(exact); free(gpu_registered); free(gpu_copied); return 1;
}
coli_metal_register(weights, alloc_bytes);
int registered_ok = coli_metal_iq2_xxs_gemv(NULL, gpu_registered, act.q, act.d,
weights, I, O);
coli_metal_unregister(weights);
ColiMetalTensor *tensor = NULL;
int copied_ok = coli_metal_iq2_xxs_gemv(&tensor, gpu_copied, act.q, act.d,
weights, I, O);
int ok = registered_ok && copied_ok;
/* Only the retained deterministic 256x1 fixture has an approved FP32
* exception. Both discrepancies use the same |FP32| denominator. Bound
* the baseline itself and allow at most 1e-5 additional FP32-normalized
* error; the separate integer-reference gate below is unchanged. */
double f32_limit = 0.01;
if (I == 256 && O == 1) {
double baseline = fabs((double)cpu[0] - exact[0]) /
(fabs((double)exact[0]) + 1e-12);
printf("  CPU int8 vs dequant F32      max_norm=%.7g fixture exception\n", baseline);
if (!isfinite(baseline) || baseline < 0.01191 || baseline > 0.01193) ok = 0;
f32_limit = baseline + 1e-5;
} else {
(void)compare("CPU int8 vs dequant F32", cpu, exact, O, 0.01);
}
if (registered_ok) {
ok &= compare("registered vs CPU int8", gpu_registered, cpu, O, 1e-5);
ok &= compare("registered vs dequant F32", gpu_registered, exact, O, f32_limit);
}
if (copied_ok) {
ok &= compare("copied vs CPU int8", gpu_copied, cpu, O, 1e-5);
ok &= compare("copied vs dequant F32", gpu_copied, exact, O, f32_limit);
}
if (!registered_ok || !copied_ok)
fprintf(stderr, "Metal IQ2_XXS GEMV unavailable for I=%d O=%d\n", I, O);
if (copied_ok) coli_metal_tensor_free(tensor);
gq_act_free(&act);
free(weights); free(x); free(cpu); free(exact); free(gpu_registered); free(gpu_copied);
return ok ? 0 : 1;
}
/* C30e D2/D3: batch rows and one-command-buffer multi-dispatch. */
static int run_batch_shape(int I, int O, int batch) {
const size_t row_bytes = (size_t)(I / 256) * 66;
const size_t weight_bytes = (size_t)O * row_bytes;
const size_t page = 16384;
const size_t alloc_bytes = (weight_bytes + page - 1) & ~(page - 1);
uint8_t *weights = NULL;
if (posix_memalign((void **)&weights, page, alloc_bytes)) return 1;
float *x = (float *)malloc((size_t)batch * I * sizeof(float));
float *cpu = (float *)malloc((size_t)batch * O * sizeof(float));
float *gpu = (float *)malloc((size_t)batch * O * sizeof(float));
float *g1 = (float *)malloc((size_t)O * sizeof(float));
float *g2 = (float *)malloc((size_t)O * sizeof(float));
float *m1 = (float *)malloc((size_t)O * sizeof(float));
float *m2 = (float *)malloc((size_t)O * sizeof(float));
if (!x || !cpu || !gpu || !g1 || !g2 || !m1 || !m2) {
free(weights); free(x); free(cpu); free(gpu); free(g1); free(g2); free(m1); free(m2);
return 1;
}
fill_inputs(weights, weight_bytes, I, O, x);
for (int b = 1; b < batch; b++)
for (int i = 0; i < I; i++)
x[(size_t)b * I + i] = x[i] * (0.5f + 0.05f * (float)b);
gq_act act; memset(&act, 0, sizeof act);
int ok = 1;
if (!gq_int_ok(GQ_IQ2_XXS, I) || gq_act_set(&act, x, batch, I)) {
fprintf(stderr, "CPU IQ2_XXS batch activation unavailable I=%d O=%d b=%d\n", I, O, batch);
ok = 0;
}
if (ok) {
for (int b = 0; b < batch; b++) {
gq_act one = act; one.S = 1;
one.q = act.q + (int64_t)b * I;
one.d = act.d + (int64_t)b * (I / 32);
one.s = NULL; one.l4 = NULL;
gq_matmul_act(cpu + (size_t)b * O, &one, weights, GQ_IQ2_XXS, O);
}
}
coli_metal_register(weights, alloc_bytes);
int gpu_ok = ok && coli_metal_iq2_xxs_gemm(NULL, gpu, act.q, act.d, weights, batch, I, O);
if (batch == 64) {
for (int unsupported = 65; unsupported <= 128; unsupported += 63) {
float sentinel = 12345.f;
if (coli_metal_iq2_xxs_gemm(NULL, &sentinel, act.q, act.d, weights, unsupported, I, O) ||
sentinel != 12345.f ||
coli_metal_iq2_xxs_multi(act.q, act.d, unsupported,
(const void *const[]){weights}, (float *const[]){&sentinel}, 1, I, O) ||
sentinel != 12345.f) {
printf("  unsupported batch %d MISMATCH\n", unsupported);
ok = 0;
} else {
printf("  unsupported batch %d rejected ok\n", unsupported);
}
}
}
if (!gpu_ok) {
fprintf(stderr, "Metal IQ2_XXS GEMM unavailable I=%d O=%d b=%d\n", I, O, batch);
ok = 0;
} else {
for (int b = 0; b < batch; b++) {
char label[64];
snprintf(label, sizeof label, "gemm row %d", b);
ok &= compare(label, gpu + (size_t)b * O, cpu + (size_t)b * O, O, 1e-5);
}
}
/* batch==1 must be byte-identical to the legacy 1-row kernel. */
if (ok && batch == 1) {
ColiMetalTensor *t = NULL;
int one_ok = coli_metal_iq2_xxs_gemv(&t, g1, act.q, act.d, weights, I, O);
if (!one_ok || memcmp(g1, gpu, (size_t)O * sizeof(float)) != 0) {
printf("  %-28s batch==1 is not byte-identical MISMATCH\n", "gemv vs gemm");
ok = 0;
}
if (t) coli_metal_tensor_free(t);
}
/* D3: two matrices in one command buffer must match the two legacy calls. */
if (ok) {
int mok = coli_metal_iq2_xxs_multi(act.q, act.d, 1, (const void *const[]){weights, weights},
(float *const[]){m1, m2}, 2, I, O);
int gok = coli_metal_iq2_xxs_gemv(NULL, g1, act.q, act.d, weights, I, O) &&
coli_metal_iq2_xxs_gemv(NULL, g2, act.q, act.d, weights, I, O);
if (!mok || !gok || memcmp(m1, g1, (size_t)O * sizeof(float)) != 0 ||
memcmp(m2, g2, (size_t)O * sizeof(float)) != 0) {
printf("  %-28s multi differs from two GEMVs MISMATCH\n", "multi");
ok = 0;
}
/* A second matrix at a nonzero registered offset, with different codes. */
uint8_t *pair = NULL;
if (posix_memalign((void **)&pair, page, 2 * alloc_bytes)) {
ok = 0;
} else {
memcpy(pair, weights, weight_bytes);
memcpy(pair + alloc_bytes, weights, weight_bytes);
pair[2] ^= 0x7f;
pair[alloc_bytes + 3] ^= 0x55;
int registered = coli_metal_register_checked(pair, 2 * alloc_bytes);
int distinct_ok = registered &&
coli_metal_iq2_xxs_gemv(NULL, g1, act.q, act.d, pair, I, O) &&
coli_metal_iq2_xxs_gemv(NULL, g2, act.q, act.d, pair + alloc_bytes, I, O) &&
coli_metal_iq2_xxs_multi(act.q, act.d, 1,
(const void *const[]){pair, pair + alloc_bytes},
(float *const[]){m1, m2}, 2, I, O) &&
!memcmp(m1, g1, (size_t)O * sizeof(float)) &&
!memcmp(m2, g2, (size_t)O * sizeof(float));
if (!distinct_ok) {
printf("  %-28s distinct matrices differ MISMATCH\n", "multi distinct");
ok = 0;
}
if (registered) coli_metal_unregister(pair);
free(pair);
}
m1[0] = 12345.f;
if (coli_metal_iq2_xxs_multi(act.q, act.d, 1,
(const void *const[]){weights, weights},
(float *const[]){m1, NULL}, 2, I, O) || m1[0] != 12345.f ||
coli_metal_iq2_xxs_multi(act.q, act.d, 1,
(const void *const[]){weights, weights},
(float *const[]){m1, m1}, 2, I, O) || m1[0] != 12345.f ||
(O > 1 && coli_metal_iq2_xxs_multi(act.q, act.d, 1,
(const void *const[]){weights, weights},
(float *const[]){m1, m1 + 1}, 2, I, O)) || m1[0] != 12345.f ||
coli_metal_iq2_xxs_multi(act.q, act.d, 1,
(const void *const[]){weights, weights + alloc_bytes},
(float *const[]){m1, m2}, 2, I, O) || m1[0] != 12345.f) {
printf("  %-28s invalid destination or weight accepted MISMATCH\n", "multi negative");
ok = 0;
}
}
/* Negative: an unregistered weight must refuse, and batch 0/I%256!=0 must refuse. */
if (ok) {
coli_metal_unregister(weights);
float dummy = 0.f;
if (coli_metal_iq2_xxs_gemm(NULL, gpu, act.q, act.d, weights + 32, batch, I, O)) {
printf("  %-28s unregistered weight accepted MISMATCH\n", "negative");
ok = 0;
}
if (coli_metal_iq2_xxs_gemm(NULL, gpu, act.q, act.d, weights, 0, I, O) ||
coli_metal_iq2_xxs_gemm(NULL, &dummy, act.q, act.d, weights, 1, I + 1, O)) {
printf("  %-28s invalid shape accepted MISMATCH\n", "negative");
ok = 0;
}
ColiMetalTensor *copied = NULL;
if (!coli_metal_iq2_xxs_gemm(&copied, gpu, act.q, act.d, weights, batch, I, O)) {
printf("  %-28s copied weight rejected MISMATCH\n", "batch copied");
ok = 0;
} else {
for (int b = 0; b < batch; b++)
ok &= compare("batch copied vs CPU", gpu + (size_t)b * O,
cpu + (size_t)b * O, O, 1e-5);
if (!coli_metal_iq2_xxs_gemm(&copied, gpu, act.q, act.d, weights, batch, I, O)) {
printf("  %-28s copied weight reuse failed MISMATCH\n", "batch copied");
ok = 0;
}
}
if (copied) coli_metal_tensor_free(copied);
coli_metal_register(weights, alloc_bytes);
}
coli_metal_unregister(weights);
gq_act_free(&act);
free(weights); free(x); free(cpu); free(gpu); free(g1); free(g2); free(m1); free(m2);
return ok ? 0 : 1;
}
static double now_ms(void) {
struct timespec ts;
clock_gettime(CLOCK_MONOTONIC, &ts);
return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int compare_double(const void *a, const void *b) {
double x=*(const double *)a, y=*(const double *)b;
return (x>y)-(x<y);
}
static double median(double *values, int count) {
qsort(values,(size_t)count,sizeof *values,compare_double);
return count&1 ? values[count/2] : (values[count/2-1]+values[count/2])*0.5;
}
static double ns_ms(uint64_t ns) { return (double)ns/1e6; }
static int benchmark_shape(int I, int O, int warm, int cpu_runs) {
const size_t row_bytes=(size_t)(I/256)*66, weight_bytes=(size_t)O*row_bytes;
const size_t page=16384, alloc_bytes=(weight_bytes+page-1)&~(page-1);
uint8_t *weights=NULL;
if (posix_memalign((void **)&weights,page,alloc_bytes)) return 1;
float *x=(float *)malloc((size_t)I*sizeof(float));
float *cpu=(float *)malloc((size_t)O*sizeof(float));
float *gpu=(float *)malloc((size_t)O*sizeof(float));
if (!x || !cpu || !gpu) {
free(weights); free(x); free(cpu); free(gpu); return 1;
}
fill_inputs(weights,weight_bytes,I,O,x);
coli_metal_register(weights,alloc_bytes);
double start=now_ms();
gq_act act; memset(&act,0,sizeof act);
int prep_ok=!gq_act_set(&act,x,1,I);
double prep_reused_ms=0;
if (prep_ok) {
start=now_ms();
for (int i=0;i<warm;i++)
if (gq_act_set(&act,x,1,I)) prep_ok=0;
prep_reused_ms=(now_ms()-start)/warm;
}
double prep_fresh_ms=0;
for (int i=0;i<warm;i++) {
gq_act fresh; memset(&fresh,0,sizeof fresh);
start=now_ms();
if (gq_act_set(&fresh,x,1,I)) prep_ok=0;
gq_act_free(&fresh);
prep_fresh_ms+=(now_ms()-start)/warm;
}
ColiMetalIq2Timing cold={0};
start=now_ms();
int cold_ok=prep_ok && coli_metal_iq2_xxs_gemv_profile(
NULL,gpu,act.q,act.d,weights,I,O,&cold);
double cold_wall_ms=now_ms()-start;
double total[32], resolve[32], weight_copy[32], allocation[32], input_copy[32];
double submit_wait[32], kernel[32], output_copy[32];
int warm_ok=1;
for (int i=0;i<warm;i++) {
ColiMetalIq2Timing t={0};
if (!coli_metal_iq2_xxs_gemv_profile(NULL,gpu,act.q,act.d,weights,I,O,&t))
warm_ok=0;
total[i]=ns_ms(t.total_ns); resolve[i]=ns_ms(t.weight_resolve_ns);
weight_copy[i]=ns_ms(t.weight_copy_ns); allocation[i]=ns_ms(t.scratch_allocation_ns);
input_copy[i]=ns_ms(t.activation_copy_ns); submit_wait[i]=ns_ms(t.encode_submit_wait_ns);
kernel[i]=ns_ms(t.gpu_execution_ns); output_copy[i]=ns_ms(t.output_copy_ns);
}
int cpu_ok=prep_ok;
double cpu_kernel[32], cpu_e2e[32];
for (int i=0;i<cpu_runs;i++) {
start=now_ms();
gq_matmul_act(cpu,&act,weights,GQ_IQ2_XXS,O);
cpu_kernel[i]=(now_ms()-start);
start=now_ms();
if (gq_matmul(cpu,x,weights,GQ_IQ2_XXS,1,I,O)) cpu_ok=0;
cpu_e2e[i]=(now_ms()-start);
}
double total_med=median(total,warm), resolve_med=median(resolve,warm);
double weight_copy_med=median(weight_copy,warm), alloc_med=median(allocation,warm);
double input_copy_med=median(input_copy,warm), submit_med=median(submit_wait,warm);
double kernel_med=median(kernel,warm), output_med=median(output_copy,warm);
double cpu_kernel_med=median(cpu_kernel,cpu_runs), cpu_e2e_med=median(cpu_e2e,cpu_runs);
double submit_non_gpu=submit_med>kernel_med?submit_med-kernel_med:0;
double effective_gb_s=kernel_med>0 ? (double)weight_bytes/(kernel_med*1e6) : 0;
double metal_e2e=prep_fresh_ms+total_med;
coli_metal_unregister(weights);
printf("\nIQ2_XXS %s GEMV (I=%d O=%d, weights=%.2f MiB, %d warm samples):\n",
(I>=4096 && O>=2048)?"large":"small",I,O,(double)weight_bytes/(1024.0*1024.0),warm);
printf("  activation preparation: reused quantization=%.4f ms; fresh allocation+quantize+free=%.4f ms\n",
prep_reused_ms,prep_fresh_ms);
printf("  cold first call: wall=%.4f ms, profile total=%.4f ms, resolve=%.4f ms, scratch allocation=%.4f ms, submit+sync=%.4f ms, GPU=%.4f ms\n",
cold_wall_ms,ns_ms(cold.total_ns),ns_ms(cold.weight_resolve_ns),
ns_ms(cold.scratch_allocation_ns),ns_ms(cold.encode_submit_wait_ns),
ns_ms(cold.gpu_execution_ns));
printf("  warm medians: total=%.4f ms, resolve=%.4f ms, weight-copy=%.4f ms, scratch-allocation=%.4f ms, activation-copy=%.4f ms, submit+sync=%.4f ms, GPU=%.4f ms, output-copy=%.4f ms\n",
total_med,resolve_med,weight_copy_med,alloc_med,input_copy_med,
submit_med,kernel_med,output_med);
printf("  inferred non-GPU dispatch/sync=%.4f ms; effective weight-read rate=%.2f GB/s\n",
submit_non_gpu,effective_gb_s);
printf("  CPU: prequantized kernel=%.4f ms; full gq_matmul=%.4f ms; Metal end-to-end estimate=%.4f ms; CPU/Metal=%.2fx\n",
cpu_kernel_med,cpu_e2e_med,metal_e2e,cpu_e2e_med/metal_e2e);
gq_act_free(&act);
free(weights); free(x); free(cpu); free(gpu);
return cold_ok && warm_ok && cpu_ok ? 0 : 1;
}
int main(void) {
if (!coli_metal_init()) {
fprintf(stderr, "Metal IQ2_XXS pipeline unavailable\n");
return 1;
}
int failed = 0;
failed |= run_elementwise_numeric_regression();
#ifdef C30E_LIFECYCLE_ONLY
failed |= run_copied_tensor_teardown_regression();
failed |= run_teardown_admission_stress();
failed |= run_async_teardown_transfer_regression();
failed |= run_lifetime_regression();
failed |= run_shutdown_regression();
failed |= run_old_gemm_shutdown_regression();
failed |= run_async_handle_regression();
failed |= run_backend_admission_regression();
failed |= run_owner_lifetime_regression();
failed |= run_partial_registration_regression();
failed |= run_async_fault_regression();
failed |= run_slot_lifecycle_regression();
failed |= run_moe_shutdown_regression();
failed |= run_spin_shutdown_regression();
#else
#ifndef C30E_NUMERIC_ONLY
failed |= run_copied_tensor_teardown_regression();
failed |= run_lifetime_regression();
#else
/* Advance the identical deterministic fixture used by the lifetime test. */
{ uint8_t fixture[8 * 66]; float x[256]; fill_inputs(fixture,sizeof fixture,256,8,x); }
#endif
failed |= run_shape(256, 1);
failed |= run_shape(1024, 13);
failed |= run_shape(4096, 32);
/* C30e D2/D3: the checkpoint's gate/up pair (2048x512) and the same shapes
* as API coverage for a hypothetical IQ2 down, plus a mixed batch. */
for (int b = 1; b <= 8; b++) {
failed |= run_batch_shape(2048, 512, b);
failed |= run_batch_shape(512, 2048, b);
}
failed |= run_batch_shape(1024, 13, 5);
failed |= run_batch_shape(256, 8, 64);
failed |= benchmark_shape(256,1,16,8);
failed |= benchmark_shape(1024,13,16,8);
failed |= benchmark_shape(4096,2048,16,5);
failed |= benchmark_shape(5120,17408,8,3);
#ifndef C30E_NUMERIC_ONLY
failed |= run_shutdown_regression();
failed |= run_old_gemm_shutdown_regression();
failed |= run_async_handle_regression();
failed |= run_backend_admission_regression();
failed |= run_owner_lifetime_regression();
failed |= run_partial_registration_regression();
failed |= run_async_fault_regression();
failed |= run_slot_lifecycle_regression();
failed |= run_moe_shutdown_regression();
failed |= run_spin_shutdown_regression();
#endif
#endif
coli_metal_shutdown();
return failed ? 1 : 0;
}
