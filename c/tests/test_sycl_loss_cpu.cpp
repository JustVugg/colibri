// CPU only. Use the real backend and profile with a single CPU in the private device list.
// No queue is active at the point where we simulate the chain cancelling its loss flag.
#include "../sycl/coli_sycl_profile.cpp"
#include "../backend_cuda.h"
#include "../cuda_chain.h"

static int fail(const char *why) {
    std::printf("FAIL sycl_loss_cpu: %s\n", why);
    return 1;
}
int main() try {
    auto cpus = sycl::device::get_devices(sycl::info::device_type::cpu);
    if (cpus.empty() || !gpu_list().empty()) return fail("set ONEAPI_DEVICE_SELECTOR=opencl:cpu");
    // gpu_list owns a non-const vector. This is the only thread and no device has opened.
    const_cast<std::vector<sycl::device>&>(gpu_list()).push_back(cpus.front());
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) return fail("initialization");
    auto &q = coli_sycl_queue(dev);
    if (!q.get_device().is_cpu()) return fail("selector");
    auto *w = sycl::malloc_shared<unsigned char>(2048, q);
    auto *scales = sycl::malloc_shared<float>(64, q);
    unsigned char src[2048] = {23};
    float x[64] = {1};
    if (!w || !scales || !coli_cuda_pipe_upload(dev, w, src, sizeof src) ||
        std::memcmp(w, src, sizeof src)) return fail("healthy upload");
    ColiCudaTensor *matrix = nullptr;
    if (!coli_cuda_tensor_at_g(&matrix, w, scales, 64, 64, dev, 64)) return fail("tensor");
    if (!cc_init(dev)) return fail("chain init");
    auto *buf = cc_buf(256, CC_DEV);
    if (!buf || !coli_sycl_scratch(dev, 128, 0) || !coli_sycl_scratch(dev, 512, 0))
        return fail("initial scratch");
    for (int i = 1; i < COLI_SYCL_RETIRED_MAX; ++i)
        if (!coli_sycl_scratch(dev, coli_sycl_scratch_bytes(dev) + 1, 0))
            return fail("fill retirement list");
    auto held = coli_sycl_scratch_bytes(dev);
    if (coli_sycl_scratch(dev, held + 1, 0) || held != coli_sycl_scratch_bytes(dev))
        return fail("replaced a live block with a full list");
    const auto flag = coli_sycl_host_state(dev);
    q.wait_and_throw();
    coli_sycl_mark_lost(dev);
    if (!flag->lost() || !coli_sycl_is_open(dev)) return fail("loss injection");
    src[0] = 77;
    if (coli_cuda_pipe_upload(dev, w, src, sizeof src) || w[0] != 23) return fail("late upload");
    if (coli_cuda_slot_fill_s4(dev, w, src, sizeof src, scales, x, 64) || w[0] != 23)
        return fail("late slot fill");
    int rows = 1;
    if (coli_cuda_expert_group_issue(&matrix, &matrix, &matrix, &rows, 1, x)) return fail("late group");
    if (coli_cuda_init(&dev, 1)) return fail("accepted lost context");
    if (cc_init(dev) || cc_finish() || coli_sycl_scratch(dev, 2048, 0))
        return fail("resumed chain");
    coli_sycl_scratch_reap(dev);
    if (!g_dev[dev]->n_retired) return fail("reclaimed after loss");
    cc_free(buf);
    cc_shutdown();
    coli_cuda_tensor_free(matrix);
    coli_cuda_shutdown();
    if (!coli_sycl_is_open(dev) || coli_cuda_init(&dev, 1)) return fail("reopened on loss");
    std::puts("PASS sycl_loss_cpu");
    return 0;
} catch (const std::exception &e) { return fail(e.what()); }
