// Host-only. Include the private decisions without exporting a test ABI.
#include "../sycl/coli_sycl_dnnl.cpp"
#include <string>
#define CHECK(x) do { if (!(x)) { std::printf("FAIL sycl-dnnl-policy: %s\n", #x); return 1; } } while (0)
int main() {
    auto v = *dnnl_version();
    auto decide = [&](Word val, Word legacy = {}) { return policy("1", val, legacy, &v); };
    CHECK(policy("0", "1", "", nullptr) == off && policy("", "", "", &v) == invalid);
    CHECK(policy("01", "", "", &v) == invalid && policy("1", "", "", nullptr) == untested);
    for (auto s : {"", "0", "none", "check", "warn", "error", "dispatch", "profile_create",
                   "profile_externals", "filter=graph", "debuginfo=4", "1,none", "2,0,ChEcK", ",,"})
        CHECK(decide(s) == enabled);
    for (auto s : {"1", "2", "-1", "all", "profile", "PROFILE_EXEC", "none,1,filter=x",
                   "invalid", "unknown,0", " 1", "filter=x,profile,profile_create"})
        CHECK(decide(s) == profiling);
    CHECK(decide("0","1") == enabled && decide("","1") == profiling && decide("1","0") == profiling);
    CHECK(decide("filter=" + std::string(120,'a'),"1") == enabled);
    CHECK(decide("filter=" + std::string(121,'a'),"1") == profiling);
    for (int n : {14,16}) { v.minor = n; CHECK(decide("") == untested); }
    v = *dnnl_version(); v.hash = nullptr; CHECK(decide("") == untested);
    v.hash = "other"; CHECK(decide("") == untested);

    char buf[512]{};
    FILE *log = fmemopen(buf, sizeof(buf), "w");
    CHECK(log);
    for (int i = 0; i < 2; ++i) {
        unsetenv("COLI_SYCL_DNNL_ATTN"); CHECK(!configured(&v, log));
        setenv("COLI_SYCL_DNNL_ATTN","yes",1); CHECK(!configured(&v, log));
        setenv("COLI_SYCL_DNNL_ATTN","1",1); CHECK(!configured(&v, log));
        setenv("DNNL_VERBOSE","1",1); unsetenv("ONEDNN_VERBOSE"); CHECK(!configured(dnnl_version(), log));
        setenv("ONEDNN_VERBOSE","0",1); CHECK(configured(dnnl_version(), log));
        CHECK(coli_sycl_dnnl_attn_on());
    }
    CHECK(!fclose(log));
    CHECK(Word(buf) == "[SYCL] oneDNN attention disabled (COLI_SYCL_DNNL_ATTN must be 0 or 1)\n"
                       "[SYCL] oneDNN attention disabled (untested oneDNN revision)\n"
                       "[SYCL] oneDNN attention disabled (execution profiling or unknown verbose setting)\n");
    CHECK(plan_room(262144,16,239) && !plan_room(262144,16,240));
    CHECK(plan_room(262145,16,240));
    CHECK(plan_room(1010000,16,1007) && !plan_room(1010000,16,1008));
    // The short first chunk stays native. Every later prefix has a new key.
    size_t made = 0;
    for (int pos = 1024; pos < 1009984; pos += 1024) {
        size_t active = std::min<size_t>(made,16);
        CHECK(plan_room(1010000,active,made-active));
        ++made;
    }
    CHECK(made == 986);
    float x{};
    int id{};
    CcAttn p{16,8,2,64,37,64,0,1024,128,64,1024,128,1,0,512,0,0,0.125f,0,0};
    coli_sycl_attn a{&x,&x,&x,1,&x,&x,p,4,0,nullptr,0,0,nullptr};
    CHECK(supported(a,true,true) && !supported(a,false,true) && !supported(a,true,false));
#define REJECT(field,value) do { auto b = a; b.field = value; CHECK(!supported(b,true,true)); } while (0)
    REJECT(q,nullptr); REJECT(o,nullptr); REJECT(kc,nullptr); REJECT(vc,nullptr); REJECT(gate,nullptr);
    REJECT(kv_f16,0); REJECT(win,1); REJECT(snk,&x); REJECT(ring,1); REJECT(sel,&id); REJECT(p.sel_row,1);
    REJECT(p.S,0); REJECT(p.H,0); REJECT(p.KVH,0); REJECT(p.KVH,3); REJECT(G,2);
    REJECT(p.hd,0); REJECT(p.hd,257); REJECT(p.pos_base,-1); REJECT(p.cap,52);
    REJECT(p.scale,NAN); REJECT(p.scale,0); REJECT(p.has_gate,2); REJECT(p.g_seg,63);
    REJECT(p.q_seg,63); REJECT(p.q_row,959); REJECT(p.o_row,511); REJECT(p.g_row,959);
    REJECT(p.q_off,-1); REJECT(p.g_off,-1); REJECT(p.o_off,-1); REJECT(p.k_off,-1); REJECT(p.v_off,-1);
    REJECT(p.S,INT_MAX); REJECT(p.pos_base,INT_MAX); REJECT(p.cap,INT_MAX); REJECT(p.q_row,INT_MAX);
    REJECT(p.o_off,INT_MAX); REJECT(p.g_off,INT_MAX); REJECT(p.k_off,INT_MAX); REJECT(p.v_off,INT_MAX);
    a.p.pos_base = a.p.has_gate = 0; a.gate = nullptr;
    CHECK(supported(a,true,true));
    std::puts("PASS sycl-dnnl-policy");
}
