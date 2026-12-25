/* Host-only synchronization. Never use these atomics from a device kernel.
 * Tasks share ownership of this state independently of the chain context.
 * After cancel returns, callers may retire flags and callback data. A running
 * callback holds access_ until it returns, and queued tasks skip retired data. */
#ifndef COLI_SYCL_HOST_SYNC_H
#define COLI_SYCL_HOST_SYNC_H
#include <atomic>
#include <mutex>
#include <time.h>
#include <sched.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

class coli_sycl_host_sync {
    std::atomic<bool> canceled_{false};
    std::mutex access_;
public:
    bool lost() const { return canceled_.load(std::memory_order_acquire); }
    void cancel() {
        std::lock_guard<std::mutex> lock(access_);
        canceled_.store(true, std::memory_order_release);
    }
    bool eval(void (*run)(void *, int), void *ctx, int layer,
              const unsigned *miss = nullptr, unsigned long long *skipped = nullptr) {
        std::lock_guard<std::mutex> lock(access_);
        if (lost() || !run || !ctx || layer < 0) return false;
        // Both the host flag and counters belong to the frame. Never touch
        // either after cancellation. The in-order kernel wrote miss first.
        if (miss && !*miss) {
            if (skipped) ++*skipped;
            return true;
        }
        run(ctx, layer);  // CPU only. Do not wait on the chain or reenter this lock.
        return true;
    }
    bool signal(unsigned *flag, unsigned value) {
        std::lock_guard<std::mutex> lock(access_);
        if (lost()) return false;
        __atomic_store_n(flag, value, __ATOMIC_SEQ_CST);
        return true;
    }
    bool wait(const unsigned *flag, unsigned value) {
        unsigned spins = 0;
        for (;;) {
            {
                std::lock_guard<std::mutex> lock(access_);
                if (lost()) return false;  // before touching a possibly retired flag
                if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) >= value) return true;
            }
            if (spins < 1024) {
                ++spins;
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#else
                sched_yield();
#endif
            } else {
                struct timespec ts = {0, 20000};
                nanosleep(&ts, nullptr);
            }
        }
    }
};
#endif
