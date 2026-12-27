/* Explicit KV placement, queue ordering and teardown. CPU mode uses
 * test_sycl_loss_cpu's private profile fixture in place of its object. */
#ifdef COLI_SYCL_KV_CPU_TEST
#include "../coli_sycl_profile.cpp"
#endif
#include "../../cuda_chain.h"
#include "../coli_sycl_kv.h"
#include "sycl_test_args.h"

static void need(bool ok, const char *why) {
    if (!ok) { std::fprintf(stderr, "FAIL sycl_kv: %s\n", why); std::exit(1); }
}

static void check(int consumer, int logical, int owner) {
    const size_t bytes = 4096;
    auto &q = coli_sycl_queue(consumer);
    CcStats before{}, during{}, after{};
    cc_stats(&before);
    auto *b = cc_sycl_kv_buf(bytes, logical);
    need(b && !cc_ptr(b) && cc_bytes(b) == bytes && cc_device_now() == consumer, "buffer");
    cc_stats(&during);
    need(during.dev_bytes == before.dev_bytes + (owner < 0 ? 0 : bytes), "VRAM accounting");
    const auto *p = static_cast<const float *>(cc_dev_addr(b));
    const auto kind = sycl::get_pointer_type(p, q.get_context());
    need(kind == (owner < 0 ? sycl::usm::alloc::host : sycl::usm::alloc::device), "USM type");
    if (owner >= 0)
        need(sycl::get_pointer_device(p, q.get_context()) == coli_sycl_device(owner), "owner");

    float in[] = {2,3,4}, out[5] = {};
    need(cc_write(b, 1, in, sizeof in) && cc_zero(b, 2, 1), "ordered updates");
    need(cc_read(b, 0, out, sizeof out) && out[0] == 0 && out[1] == 2 &&
         out[2] == 0 && out[3] == 4 && out[4] == 0, "contents");
    // A real kernel on the consumer loads and stores the backing memory.
    auto *dst = const_cast<float *>(p);
    q.single_task([=] { dst[0] = dst[1] + dst[3]; });
    q.memcpy(out, p, sizeof(float));
    cc_free(b);
    cc_stats(&after);
    need(out[0] == 6 && !cc_lost() && after.dev_bytes == before.dev_bytes, "drain and release");
}

int main(int argc, char **argv) try {
    int dev[4];
#ifdef COLI_SYCL_KV_CPU_TEST
    const auto cpus = sycl::device::get_devices(sycl::info::device_type::cpu);
    need(!cpus.empty() && gpu_list().empty(), "use ONEAPI_DEVICE_SELECTOR=opencl:cpu");
    // Two independent contexts over one CPU, with logical and ordinal order reversed.
    auto &list = const_cast<std::vector<sycl::device>&>(gpu_list());
    list.assign(2, cpus.front());
    dev[0] = 1;
    dev[1] = 0;
    const int n = 2;
    const bool shared = false;
#else
    const int n = sycl_test_devices(argc, argv, dev, 4);
    if (n < 0) return 0;
    need(n >= 2, "explicitly select two to four B60s");
    const char *peer = std::getenv("COLI_SYCL_PEER_CONTEXT");
    const bool shared = peer && !std::strcmp(peer, "1");
#endif
    need(cc_sycl_kv_devices() == 1 && !cc_sycl_kv_buf(4, -1), "before init");
    need(coli_cuda_init(dev, n), "init");
    need(cc_sycl_kv_devices() == (shared ? n : 1), "peer count before chain init");
    for (int i = 0; i < n; ++i) {
        need(cc_init(dev[i]), "chain init");
        need(!cc_sycl_kv_buf(4, -2) && !cc_sycl_kv_buf(4, n) && !cc_sycl_kv_buf(0, -1) &&
             !cc_sycl_kv_buf(SIZE_MAX, i) && !cc_sycl_kv_buf(PTRDIFF_MAX, i), "invalid placements");
        check(dev[i], -1, -1);
        for (int j = 0; j < n; ++j) {
            if (i == j || shared) check(dev[i], j, dev[j]);
            else need(!cc_sycl_kv_buf(4096, j), "separate contexts refused");
        }
    }
#ifdef COLI_SYCL_KV_CPU_TEST
    cc_device(dev[0]);
    coli_sycl_mark_lost(dev[0]);
    need(!cc_sycl_kv_buf(4, -1) && !cc_sycl_kv_buf(4, 0), "loss");
#endif
    cc_shutdown();
    coli_cuda_shutdown();
    std::puts("PASS sycl_kv");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL sycl_kv: %s\n", e.what());
    return 1;
}
