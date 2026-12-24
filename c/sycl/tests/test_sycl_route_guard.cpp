/* Mixed residency, one decode row. Check the real in-order kernel and
 * the host task with a miss immediately followed by an all-device hit. */
#ifdef COLI_SYCL_ROUTE_CPU_TEST
#include "../coli_sycl_profile.cpp"
#endif
#include "../../backend_cuda.h"
#include "../../cuda_chain.h"
#include "sycl_test_args.h"
#include <algorithm>
#include <stdexcept>

static void need(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

struct Result {
    float *out;
    int calls;
};
static void contribute(void *ctx, int layer) {
    auto *r = static_cast<Result *>(ctx);
    r->calls++;
    r->out[0] = 100.f + layer;
}

int main(int argc, char **argv) try {
    int dev = 0;
#ifdef COLI_SYCL_ROUTE_CPU_TEST
    const auto cpus = sycl::device::get_devices(sycl::info::device_type::cpu);
    need(!cpus.empty() && gpu_list().empty(), "use ONEAPI_DEVICE_SELECTOR=opencl:cpu");
    const_cast<std::vector<sycl::device>&>(gpu_list()).push_back(cpus.front());
#else
    const int n = sycl_test_devices(argc, argv, &dev, 1);
    if (n < 0) return 0;
    need(n == 1, "select one device");
#endif
    need(coli_cuda_init(&dev, 1) && cc_init(dev) && cc_eval_misses_ready(), "init");
    constexpr int E = 4, K = 3, D = 513;
    int ids[2*K] = {-1,-1,-1, 0,1,-1};
    float weights[2*K] = {0,0,0, 0.6f,0.4f,0.f};
    float input[D];
    for (int i = 0; i < D; ++i) input[i] = i+1;
    CcExpert tab[2*E]{};
    auto buf = [](size_t bytes, int kind) {
        auto *b = cc_buf(bytes, kind);
        need(b != nullptr, "allocation");
        return b;
    };
    CcHostRoute r{buf(sizeof tab, CC_DEV), buf(sizeof ids, CC_DEV), buf(sizeof weights, CC_DEV),
                  buf(sizeof input, CC_DEV), buf(sizeof ids, CC_DOWN), buf(sizeof weights, CC_DOWN),
                  buf(sizeof input, CC_DOWN), buf(sizeof input, CC_UP), buf(64, CC_DOWN), 1,E,K,D};
    tab[E].g = tab[E+2].g = cc_dev_addr(r.x);
    need(tab[E].g, "resident address");
    auto *host_x = static_cast<float *>(cc_ptr(r.x_host));
    auto *host_w = static_cast<float *>(cc_ptr(r.w_host));
    auto *out = static_cast<float *>(cc_ptr(r.out_host));
    Result result{out,0};
    unsigned long long skipped = 0;
    CcHostRoute bad = r;
    bad.layer = 2;
    need(!cc_eval_misses(&bad, contribute, &result, &skipped), "layer bounds");
    for (int pass = 0; pass < 4; ++pass) {
        const bool hit = pass % 2;
        ids[K+1] = hit ? 2 : 1;
        std::fill_n(host_x,D,-7.f);
        std::fill_n(host_w,2*K,-8.f);
        std::fill_n(out,D,42.f);
        need(cc_begin() && cc_write(r.tab,0,tab,sizeof tab) && cc_write(r.ids,0,ids,sizeof ids) &&
             cc_write(r.w,0,weights,sizeof weights) && cc_write(r.x,0,input,sizeof input) &&
             cc_eval_misses(&r, contribute, &result, &skipped) && cc_submit(1), "ordered handoff");
        need(!std::memcmp(static_cast<int *>(cc_ptr(r.ids_host))+K,ids+K,K*sizeof(int)), "heat IDs");
        need(result.calls == 1+pass/2 && skipped == (unsigned)(pass+1)/2, "callbacks");
        for (int i=0; i<D; ++i) {
            need(host_x[i] == (hit ? -7.f : input[i]), "row readback");
            if (hit) need(out[i] == 0.f, "stale contribution");
        }
        for (int k=0; k<K; ++k)
            need(host_w[k] == -8.f && host_w[K+k] == (hit ? -8.f : weights[K+k]), "weight readback");
        if (!hit) need(out[0] == 101.f, "host task order");
    }
    for (auto *b : {r.tab,r.ids,r.w,r.x,r.ids_host,r.w_host,r.x_host,r.out_host,r.flag}) cc_free(b);
    cc_shutdown();
    coli_cuda_shutdown();
    std::puts("PASS sycl_route_guard");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL sycl_route_guard: %s\n",e.what());
    return 1;
}
