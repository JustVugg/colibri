/* Synchronous peer copies: separate-context refusal, owner validation,
 * pending source writes, both directions, and shutdown/reinitialization. */
#include "../../backend_cuda.h"
#include "sycl_test_args.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

static void need(bool ok,const char *what) {
    if (!ok) { std::fprintf(stderr,"PEER COPY FAIL: %s\n",what); std::exit(1); }
}

// The matrix has a stricter interface than the legacy two-device test. Require
// the whole masked set explicitly, with logical ordinals in discovery order.
static bool valid_mask(const char *s, int n) {
    unsigned used = 0;
    for (int i = 0; i < n; ++i) {
        if (!s || *s < '0' || *s > '9') return false;
        unsigned bit = 1u << (*s++ - '0');
        if (used & bit) return false;
        used |= bit;
        if (i + 1 < n && *s++ != ',') return false;
    }
    return !*s;
}

enum class Route { Store, Copy, Host };
static constexpr size_t pad = 16;
static void measure(Route route, int from, int to, float *src, float *dst, float *stage,
                    size_t bytes, unsigned &trial) {
    const char *path = route == Route::Store ? "peer-store" : route == Route::Copy ? "driver-copy" : "host-stage";
    constexpr int samples = 5;
    const size_t count = bytes / sizeof(float), total = count + 2 * pad;
    std::vector<float> pattern(total, -1), result(total);
    double us[samples];
    auto &sender = coli_sycl_queue(from);
    auto &receiver = coli_sycl_queue(to);
    for (int rep = -1; rep < samples; ++rep) {
        // A fresh payload every time catches stale reads and missing copies.
        const unsigned seed = ++trial;
        for (size_t i = 0; i < count; ++i)
            pattern[i + pad] = float(((i * 2654435761u) ^ seed) & 0x7fffff);
        sender.memcpy(src, pattern.data(), total * sizeof(float)).wait_and_throw();
        need(!coli_sycl_lost(from), "source upload");
        receiver.fill(dst, -2.f, total).wait_and_throw();
        need(!coli_sycl_lost(to), "destination poison");

        const auto start = std::chrono::steady_clock::now();
        if (route == Route::Store) {
            // Executed on the source card, writing the peer's device USM.
            sender.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
                dst[i[0] + pad] = src[i[0] + pad];
            }).wait_and_throw();
        } else if (route == Route::Copy) {
            need(coli_cuda_pipe_peer_copy(to, dst + pad, from, src + pad, bytes), "peer memcpy");
        } else {
            sender.memcpy(stage, src + pad, bytes).wait_and_throw();
            need(!coli_sycl_lost(from), "staging download");
            receiver.memcpy(dst + pad, stage, bytes).wait_and_throw();
        }
        const auto stop = std::chrono::steady_clock::now();
        need(!coli_sycl_lost(from) && !coli_sycl_lost(to), "transfer failure");
        receiver.memcpy(result.data(), dst, total * sizeof(float)).wait_and_throw();
        need(!coli_sycl_lost(to), "verification download");
        for (size_t i = 0; i < total; ++i) {
            float expected = i < pad || i >= pad + count ? -2.f : pattern[i];
            if (std::memcmp(&result[i], &expected, sizeof(float))) {
                std::fprintf(stderr, "PEER COPY FAIL: %d->%d %s bytes=%zu rep=%d index=%zu\n",
                             from, to, path, bytes, rep, i);
                std::exit(1);
            }
        }
        if (rep >= 0) us[rep] = std::chrono::duration<double, std::micro>(stop - start).count();
    }
    std::printf("peer-matrix %d->%d path=%s bytes=%zu samples_us=", from, to, path, bytes);
    for (int i = 0; i < samples; ++i) std::printf("%s%.3f", i ? "," : "", us[i]);
    std::sort(us, us + samples);
    const double median = us[samples / 2];
    need(median > 0, "timer resolution");
    std::printf(" median_us=%.3f payload_GB_s=%.3f verified=6\n", median, bytes / (median * 1000));
    std::fflush(stdout);
}

static int peer_matrix(int argc, char **argv) try {
    const char *mask = std::getenv("ZE_AFFINITY_MASK");
    const char *peer = std::getenv("COLI_SYCL_PEER_CONTEXT");
    const char *list = argc == 4 && !std::strcmp(argv[2], "--device") ? argv[3] : "";
    const int n = !std::strcmp(list, "0,1") ? 2 : !std::strcmp(list, "0,1,2,3") ? 4 : 0;
    if (!n || !valid_mask(mask, n) || !peer || std::strcmp(peer, "1") || std::getenv("COLI_SYCL_LIST")) {
        std::fprintf(stderr, "usage: ZE_AFFINITY_MASK=<2 or 4 distinct card digits> COLI_SYCL_PEER_CONTEXT=1 "
                             "%s --matrix --device 0,1[,2,3] (no spaces, unset COLI_SYCL_LIST)\n", argv[0]);
        return 2;
    }
    int dev[] = {0, 1, 2, 3};
    need(coli_sycl_available_device_count() == n, "visible device count differs from mask");
    need(coli_cuda_init(dev, n), "matrix init");
    bool supported = true;
    for (int i = 0; i < n; ++i) {
        auto &d = coli_sycl_device(i);
        auto bdf = d.get_info<sycl::ext::intel::info::device::pci_address>();
        need(!bdf.empty(), "missing PCI address");
        std::printf("peer-matrix mask=%s device=%d pci=%s\n", mask, i, bdf.c_str());
        for (int j = 0; j < n; ++j) if (i != j) {
            bool shared = coli_sycl_context(i) == coli_sycl_context(j);
            bool access = false;
            try { access = d.ext_oneapi_can_access_peer(coli_sycl_device(j)); }
            catch (const sycl::exception &ex) {
                std::fprintf(stderr, "PEER COPY FAIL: peer query %d->%d: %s\n", i, j, ex.what());
            }
            if (!shared || !access) {
                std::fprintf(stderr, "PEER COPY FAIL: unsupported %d->%d shared_context=%d peer_access=%d\n",
                             i, j, int(shared), int(access));
                supported = false;
            }
        }
    }
    if (!supported) { coli_cuda_shutdown(); return 1; }

    constexpr size_t largest = 8u << 20;
    float *buffers[4] = {};
    for (int i = 0; i < n; ++i) {
        buffers[i] = static_cast<float *>(coli_cuda_pipe_alloc(i, largest + 2 * pad * sizeof(float)));
        need(buffers[i], "device allocation");
    }
    float *stage = sycl::malloc_host<float>(largest / sizeof(float), coli_sycl_queue(0));
    need(stage, "staging allocation");
    unsigned trial = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (i != j) {
        for (size_t bytes : {size_t(8192), size_t(1u << 20), largest})
            for (Route route : {Route::Store, Route::Copy, Route::Host})
                measure(route, i, j, buffers[i], buffers[j], stage, bytes, trial);
    }
    sycl::free(stage, coli_sycl_queue(0));
    for (int i = 0; i < n; ++i) coli_cuda_pipe_free(i, buffers[i]);
    coli_cuda_shutdown();
    std::printf("peer-matrix devices=%d pairs=%d trials=%u PASS\n", n, n * (n - 1), trial);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "PEER COPY FAIL: matrix exception: %s\n", e.what());
    return 1;
}

int main(int argc,char **argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--matrix")) return peer_matrix(argc, argv);
    int dev[2], n=sycl_test_devices(argc,argv,dev,2); if(n<0)return 0;
    need(n==2,"two devices required");
    const char *e=std::getenv("COLI_SYCL_PEER_CONTEXT");
    const bool requested=e && !std::strcmp(e,"1");
    constexpr size_t count=262144, bytes=count*sizeof(float);
    for(int cycle=0;cycle<3;cycle++){
        need(coli_cuda_init(dev,n),"init");
        bool shared=coli_sycl_context(dev[0])==coli_sycl_context(dev[1]);
        need(shared==requested,"context selection");
        auto *a=(float*)coli_cuda_pipe_alloc(dev[0],bytes);
        auto *b=(float*)coli_cuda_pipe_alloc(dev[1],bytes);
        need(a&&b,"device allocations");
        std::vector<float> out(count,0);
        /* Leave the producer pending: the peer-copy API must order it. */
        coli_sycl_queue(dev[0]).parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){a[i]=(float)(i[0]%997);});
        if(shared){
            need(coli_cuda_pipe_peer_copy(dev[1],b,dev[0],a,bytes),"device 0 to 1");
            need(coli_cuda_pipe_download(dev[1],b,out.data(),bytes),"download device 1");
            for(size_t i=0;i<count;i++)need(out[i]==(float)(i%997),"forward contents");
            if(cycle==0) for(size_t nb : {size_t(8192),bytes}) for(int dir=0;dir<2;dir++) {
                std::vector<double> times;
                for(int rep=0;rep<5;rep++){
                    auto start=std::chrono::steady_clock::now();
                    need(dir ? coli_cuda_pipe_peer_copy(dev[0],a,dev[1],b,nb)
                             : coli_cuda_pipe_peer_copy(dev[1],b,dev[0],a,nb),"timed peer copy");
                    auto stop=std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double>(stop-start).count());
                }
                std::sort(times.begin(),times.end());
                std::printf("peer-copy %d->%d bytes=%zu median_us=%.3f\n",dev[dir?1:0],dev[dir?0:1],nb,times[2]*1e6);
            }
            std::fill(out.begin(),out.end(),-1.f);
            need(coli_cuda_pipe_upload(dev[1],b,out.data(),bytes),"initialize offset destination");
            need(coli_cuda_pipe_peer_copy(dev[1],b+17,dev[0],a+17,(count-34)*sizeof(float)),"offset pointers");
            need(coli_cuda_pipe_download(dev[1],b,out.data(),bytes),"download offset destination");
            for(size_t i=0;i<count;i++)need(out[i]==(i<17 || i>=count-17 ? -1.f : (float)(i%997)),"offset bounds");
            need(!coli_cuda_pipe_peer_copy(dev[1],b,dev[0],b,bytes),"source owner refused");
            need(!coli_cuda_pipe_peer_copy(dev[0],b,dev[1],a,bytes),"destination owner refused");
            need(!coli_cuda_pipe_peer_copy(dev[1],b,dev[0],out.data(),bytes),"host pointer refused");
            coli_sycl_queue(dev[1]).parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){b[i]=(float)(i[0]%991);});
            need(coli_cuda_pipe_peer_copy(dev[0],a,dev[1],b,bytes),"device 1 to 0");
            need(coli_cuda_pipe_download(dev[0],a,out.data(),bytes),"download device 0");
            for(size_t i=0;i<count;i++)need(out[i]==(float)(i%991),"reverse contents");
        } else {
            need(!coli_cuda_pipe_peer_copy(dev[1],b,dev[0],a,bytes),"separate contexts refused");
            coli_sycl_queue(dev[0]).wait_and_throw();
        }
        coli_cuda_pipe_free(dev[1],b); coli_cuda_pipe_free(dev[0],a); coli_cuda_shutdown();
        std::printf("peer-copy cycle=%d mode=%s PASS\n",cycle,shared?"shared":"separate");
    }
    return 0;
}
