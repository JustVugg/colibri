/* #3366: the K/V caches' element where qwen38's attention runs on Metal. Those kernels (q38m_attn,
 * q38m_dec_attn, q38m_dec_qsa) read and write the caches as floats, so a served model's default
 * (halves) is floats where Metal runs, and Q38_KV=f16 set by hand keeps halves with the attention
 * on the CPU (q38_kv_metal_ok). No Metal here: the policy is a plain function of Q38_KV, SERVE and
 * whether Metal runs, and the gate follows q38_kv16 in any build. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#define QWEN38_TEST_SERVE
#include "../qwen38.c"
#ifdef Q38_METAL
#error "build this test without METAL=1: it pins Metal off"
#endif

#define CHECK(x) do { if(!(x)){ \
    fprintf(stderr,"%s:%d: check failed: %s\n",__FILE__,__LINE__,#x);return 1; \
} } while(0)

static int kv16_with(const char *kv,const char *serve){
    if(kv)setenv("Q38_KV",kv,1);else unsetenv("Q38_KV");
    if(serve)setenv("SERVE",serve,1);else unsetenv("SERVE");
    g_q38_kv16=-1;   /* q38_kv16 decides once a process: decide again */
    return q38_kv16();
}

int main(void){
    /* Metal on, Q38_KV unset: floats, served or not */
    CHECK(q38_kv16_policy(NULL,"1",1)==0);
    CHECK(q38_kv16_policy("","1",1)==0);
    CHECK(q38_kv16_policy(NULL,NULL,1)==0);
    /* Metal off: the default as before -- halves served, floats in an argv run */
    CHECK(q38_kv16_policy(NULL,"1",0)==1);
    CHECK(q38_kv16_policy("","1",0)==1);
    CHECK(q38_kv16_policy(NULL,"0",0)==0);
    CHECK(q38_kv16_policy(NULL,NULL,0)==0);
    /* Q38_KV set by hand wins, Metal or not */
    CHECK(q38_kv16_policy("f16","1",1)==1);
    CHECK(q38_kv16_policy("f16",NULL,1)==1);
    CHECK(q38_kv16_policy("f16",NULL,0)==1);
    CHECK(q38_kv16_policy("f32","1",1)==0);
    CHECK(q38_kv16_policy("f32","1",0)==0);

    /* this build has no Metal: q38_kv16 is the policy with Metal off. The Metal attention's gate
     * follows the caches: bypassed over halves (Q38_KV=f16 by hand, or a served default without
     * Metal, where it is never asked), taken over floats */
    CHECK(kv16_with(NULL,"1")==1);
    CHECK(q38_kv_es()==sizeof(uint16_t));
    CHECK(kv16_with("f16","1")==1&&!q38_kv_metal_ok());
    CHECK(kv16_with("f16",NULL)==1&&!q38_kv_metal_ok());
    CHECK(kv16_with("f32","1")==0&&q38_kv_metal_ok());
    CHECK(q38_kv_es()==sizeof(float));
    CHECK(kv16_with(NULL,NULL)==0&&q38_kv_metal_ok());
    unsetenv("Q38_KV");unsetenv("SERVE");
    printf("test_qwen38_metal_kv_policy: ok\n");
    return 0;
}
