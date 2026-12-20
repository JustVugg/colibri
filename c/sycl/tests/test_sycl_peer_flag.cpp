/* A card-to-card flag through the shared context (COLI_SYCL_PEER_CONTEXT=1): the cost of a
 * join on the devices, and whether the payload a kernel stores into the other card's memory is
 * there once the flag it raises after it is seen.
 *
 * A round trip: card A stores a payload (P bytes) and then a flag into card B's memory; card B's
 * kernel spins on the flag, checks the payload, and answers with a payload (Q bytes, 0: the flag
 * alone) and a flag in A's memory, which A's kernel spins on and checks.
 *
 * Launched rounds: every kernel of every round is submitted before the first runs (as a chain's
 * frame is), so nothing of the host is between them; the mean over the rounds is the host's
 * clock over all of them, every launch included.
 *   one   the stores, a release fence and the flag in one kernel of one work-group; the wait
 *         and the check in one kernel
 *   two   the engine's form: the payload by a kernel of several work-groups, the flag by a
 *         kernel after it; the wait by a kernel of one work-item, the check by a kernel after
 *   host  the chain's host tasks (cc_signal, cc_wait_host's form): a tiny kernel, the signal,
 *         the wait for the answer, a tiny kernel
 * Resident rounds: one kernel on each card runs every round (no launch between rounds), and the
 * work-item that raises A's flag times each round on its own counter (OpReadClockKHR; the
 * runtime offers no device-wide clock on this part), the counter's rate taken against the
 * host's clock: the round trip itself, its median and its worst.
 *
 * Spins are bounded (SPIN_MAX loads); a round that runs out is counted, never waited for.
 * Usage: test_sycl_peer_flag --device A,B [rounds] (COLI_SYCL_PEER_CONTEXT=1 required). */
#include "sycl_test_args.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr unsigned SPIN_MAX = 1u << 20;   /* loads a wait takes at most before it gives up */
using flag_ref = sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                  sycl::access::address_space::global_space>;

void need(bool ok, const char *what) {
    if (!ok) { std::fprintf(stderr, "PEER FLAG FAIL: %s\n", what); std::exit(1); }
}
unsigned word_of(unsigned round, unsigned j, unsigned salt) { return round * 2654435761u + j * 40503u + salt; }
/* the executing hardware thread's counter (SPV_KHR_shader_clock at sub-group scope): only
 * differences taken on one work-item mean anything */
inline uint64_t tclock() {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_ReadClockKHR(3);
#else
    return 0;
#endif
}

/* per side: its flag, the payload the other side stores into it, its results (stale words,
 * waits that ran out, a tiny kernel's counter) */
struct Side {
    int dev; sycl::queue q;
    unsigned *flag, *pay, *res;
};

struct Layout { const char *name; size_t pay_ab, pay_ba; int mode; };   /* mode 0 one, 1 two, 2 host */

/* from's payload (words) and flag into to's memory */
void send(Side &from, Side &to, unsigned round, size_t words, unsigned salt, int mode) {
    unsigned *pay = to.pay, *flag = to.flag;
    if (mode == 0) {
        from.q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
            for (size_t j = it.get_local_id(0); j < words; j += 256) pay[j] = word_of(round, (unsigned)j, salt);
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) flag_ref(*flag).store(round, sycl::memory_order::release);
        });
        return;
    }
    if (words) {
        size_t groups = (words + 255) / 256;
        from.q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
            size_t j = it.get_global_id(0);
            if (j < words) pay[j] = word_of(round, (unsigned)j, salt);
        });
    }
    from.q.single_task([=] {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        flag_ref(*flag).store(round, sycl::memory_order::release);
    });
}
/* s's wait for round `round` and its check of the payload (stale words into res[0], a wait that
 * ran out into res[1]) */
void wait_check(Side &s, unsigned round, size_t words, unsigned salt, int mode) {
    unsigned *pay = s.pay, *flag = s.flag, *res = s.res;
    if (mode == 0) {
        s.q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
            if (it.get_local_id(0) == 0) {
                unsigned n = 0;
                while (flag_ref(*flag).load(sycl::memory_order::acquire) < round && ++n < SPIN_MAX) {}
                if (n >= SPIN_MAX) flag_ref(res[1]).fetch_add(1u, sycl::memory_order::relaxed);
            }
            sycl::group_barrier(it.get_group());
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            unsigned bad = 0;
            for (size_t j = it.get_local_id(0); j < words; j += 256) bad += pay[j] != word_of(round, (unsigned)j, salt);
            if (bad) flag_ref(res[0]).fetch_add(bad, sycl::memory_order::relaxed);
        });
        return;
    }
    s.q.single_task([=] {
        unsigned n = 0;
        while (flag_ref(*flag).load(sycl::memory_order::acquire) < round && ++n < SPIN_MAX) {}
        if (n >= SPIN_MAX) flag_ref(res[1]).fetch_add(1u, sycl::memory_order::relaxed);
    });
    if (words) {
        size_t groups = (words + 255) / 256;
        s.q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
            size_t j = it.get_global_id(0);
            if (j < words && pay[j] != word_of(round, (unsigned)j, salt)) flag_ref(res[0]).fetch_add(1u, sycl::memory_order::relaxed);
        });
    }
}

/* the chain's host flags (cc_signal / cc_wait_host's form: a host task stores, a host task
 * spins with a pause, then sleeps 20 us a try past 1024 tries), the spin bounded here */
void host_signal(sycl::queue &q, unsigned *f, unsigned v) {
    q.submit([&](sycl::handler &h) { h.host_task([=] { __atomic_store_n(f, v, __ATOMIC_SEQ_CST); }); });
}
void host_wait(sycl::queue &q, const unsigned *f, unsigned v, std::atomic<unsigned> *timeouts) {
    q.submit([&](sycl::handler &h) { h.host_task([=] {
        auto t0 = std::chrono::steady_clock::now();
        for (unsigned spins = 0; __atomic_load_n(f, __ATOMIC_ACQUIRE) < v; ) {
            if (spins < 1024) { ++spins; _mm_pause(); }
            else {
                struct timespec ts = {0, 20000}; nanosleep(&ts, nullptr);
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { timeouts->fetch_add(1); return; }
            }
        }
    }); });
}
void tiny(sycl::queue &q, unsigned *p) { q.single_task([=] { p[2] += 1; }); }

struct Result { double mean_us; unsigned stale, timeouts; };

Result run(Side &a, Side &b, const Layout &L, int rounds) {
    Result r{};
    const size_t wab = L.pay_ab / 4, wba = L.pay_ba / 4;
    for (Side *s : {&a, &b}) { s->q.memset(s->flag, 0, 4); s->q.memset(s->res, 0, 16); s->q.wait(); }
    std::atomic<unsigned> host_timeouts{0};
    unsigned *hab = nullptr, *hba = nullptr;
    if (L.mode == 2) {
        hab = sycl::malloc_host<unsigned>(1, a.q); hba = sycl::malloc_host<unsigned>(1, a.q);
        *hab = 0; *hba = 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= rounds; i++) {
        const unsigned v = (unsigned)i;
        if (L.mode == 2) {
            tiny(a.q, a.res);
            host_signal(a.q, hab, v);
            host_wait(b.q, hab, v, &host_timeouts); tiny(b.q, b.res); host_signal(b.q, hba, v);
            host_wait(a.q, hba, v, &host_timeouts);
            tiny(a.q, a.res);
        } else {
            send(a, b, v, wab, 0x5a5a5a5au, L.mode);
            wait_check(b, v, wab, 0x5a5a5a5au, L.mode);
            send(b, a, v, wba, 0x3c3c3c3cu, L.mode);
            wait_check(a, v, wba, 0x3c3c3c3cu, L.mode);
        }
    }
    a.q.wait(); b.q.wait();
    auto t1 = std::chrono::steady_clock::now();
    r.mean_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / rounds;
    unsigned ra[4], rb[4];
    a.q.memcpy(ra, a.res, 16).wait(); b.q.memcpy(rb, b.res, 16).wait();
    r.stale = ra[0] + rb[0]; r.timeouts = ra[1] + rb[1] + host_timeouts.load();
    if (hab) { sycl::free(hab, a.q); sycl::free(hba, a.q); }
    return r;
}

/* the resident rounds: A's kernel and B's kernel each run every round; t[i] A's counter over
 * round i (from before A's payload to the load that saw B's answer), t[rounds] over them all */
struct Resident { std::vector<double> rt_us; unsigned stale, timeouts; double ticks_per_us; };
Resident resident(Side &a, Side &b, size_t pab, size_t pba, int rounds) {
    Resident r{};
    const size_t wab = pab / 4, wba = pba / 4;
    for (Side *s : {&a, &b}) { s->q.memset(s->flag, 0, 4); s->q.memset(s->res, 0, 16); s->q.wait(); }
    uint64_t *t = sycl::malloc_device<uint64_t>((size_t)rounds + 1, a.q);
    unsigned *fa = a.flag, *fb = b.flag, *pa = a.pay, *pb = b.pay, *resa = a.res, *resb = b.res;
    auto side = [&](sycl::queue &q, bool is_a) {
        return q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
            const size_t lid = it.get_local_id(0);
            unsigned *myflag = is_a ? fa : fb, *peerflag = is_a ? fb : fa, *mypay = is_a ? pa : pb, *peerpay = is_a ? pb : pa;
            const size_t wout = is_a ? wab : wba, win = is_a ? wba : wab;
            const unsigned sout = is_a ? 0x5a5a5a5au : 0x3c3c3c3cu, sin = is_a ? 0x3c3c3c3cu : 0x5a5a5a5au;
            unsigned *res = is_a ? resa : resb;
            uint64_t all0 = tclock(), c0 = 0;
            for (unsigned round = 1; round <= (unsigned)rounds; round++) {
                if (!is_a) {   /* B: A's payload first */
                    if (lid == 0) {
                        unsigned n = 0;
                        while (flag_ref(*myflag).load(sycl::memory_order::acquire) < round && ++n < SPIN_MAX) {}
                        if (n >= SPIN_MAX) flag_ref(res[1]).fetch_add(1u, sycl::memory_order::relaxed);
                    }
                    sycl::group_barrier(it.get_group());
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    unsigned bad = 0;
                    for (size_t j = lid; j < win; j += 256) bad += mypay[j] != word_of(round, (unsigned)j, sin);
                    if (bad) flag_ref(res[0]).fetch_add(bad, sycl::memory_order::relaxed);
                }
                if (is_a && lid == 0) c0 = tclock();
                for (size_t j = lid; j < wout; j += 256) peerpay[j] = word_of(round, (unsigned)j, sout);
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                sycl::group_barrier(it.get_group());
                if (lid == 0) flag_ref(*peerflag).store(round, sycl::memory_order::release);
                if (is_a) {   /* A: B's answer */
                    if (lid == 0) {
                        unsigned n = 0;
                        while (flag_ref(*myflag).load(sycl::memory_order::acquire) < round && ++n < SPIN_MAX) {}
                        t[round - 1] = tclock() - c0;
                        if (n >= SPIN_MAX) flag_ref(res[1]).fetch_add(1u, sycl::memory_order::relaxed);
                    }
                    sycl::group_barrier(it.get_group());
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    unsigned bad = 0;
                    for (size_t j = lid; j < win; j += 256) bad += mypay[j] != word_of(round, (unsigned)j, sin);
                    if (bad) flag_ref(res[0]).fetch_add(bad, sycl::memory_order::relaxed);
                }
            }
            if (is_a && lid == 0) t[rounds] = tclock() - all0;
        });
    };
    auto h0 = std::chrono::steady_clock::now();
    sycl::event eb = side(b.q, false);
    sycl::event ea = side(a.q, true);
    ea.wait(); eb.wait();
    auto h1 = std::chrono::steady_clock::now();
    std::vector<uint64_t> h((size_t)rounds + 1);
    a.q.memcpy(h.data(), t, h.size() * 8).wait();
    sycl::free(t, a.q);
    /* the counter's rate: A's whole loop against the host's time from the submit to the end
     * (a launch or two of difference, against thousands of rounds) */
    r.ticks_per_us = (double)h[rounds] / std::chrono::duration<double, std::micro>(h1 - h0).count();
    for (int i = 0; i < rounds; i++) r.rt_us.push_back((double)h[i] / r.ticks_per_us);
    unsigned ra[4], rb[4];
    a.q.memcpy(ra, a.res, 16).wait(); b.q.memcpy(rb, b.res, 16).wait();
    r.stale = ra[0] + rb[0]; r.timeouts = ra[1] + rb[1];
    return r;
}
}   // namespace

int main(int argc, char **argv) {
    int rounds = 1000;
    if (argc > 3) { rounds = std::atoi(argv[argc - 1]); argc--; }
    if (rounds < 10) rounds = 10;
    if (!std::getenv("SYCL_QUEUE_THREAD_POOL_SIZE")) setenv("SYCL_QUEUE_THREAD_POOL_SIZE", "4", 1);   /* the host layout's two waits at once */
    int dev[2], n = sycl_test_devices(argc, argv, dev, 2);
    if (n < 0) return 0;
    const char *e = std::getenv("COLI_SYCL_PEER_CONTEXT");
    if (n != 2 || !e || std::strcmp(e, "1")) { std::printf("peer-flag SKIP: two devices and COLI_SYCL_PEER_CONTEXT=1\n"); return 0; }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(coli_sycl_open(dev, 2), "open");
    need(coli_sycl_context(dev[0]) == coli_sycl_context(dev[1]), "shared context (the pair cannot share one)");
    for (int k = 0; k < 2; k++) {
        auto caps = coli_sycl_device(dev[k]).get_info<sycl::info::device::atomic_memory_scope_capabilities>();
        bool sys = std::find(caps.begin(), caps.end(), sycl::memory_scope::system) != caps.end();
        std::printf("peer-flag device %d: atomic scope system %s\n", dev[k], sys ? "offered" : "NOT offered");
    }
    const Layout layouts[] = {
        {"one 8K/flag", 8192, 0, 0},   {"one 40K/flag", 40960, 0, 0}, {"one 8K/32K", 8192, 32768, 0},
        {"two 8K/flag", 8192, 0, 1},   {"two 40K/flag", 40960, 0, 1}, {"two 8K/32K", 8192, 32768, 1},
        {"two 0/0", 0, 0, 1},
        {"host 0/0", 0, 0, 2},
    };
    const size_t res_sizes[][2] = {{0, 0}, {8192, 0}, {40960, 0}, {8192, 32768}};
    int bad = 0;
    for (int dir = 0; dir < 2; dir++) {
        Side s[2];
        for (int k = 0; k < 2; k++) {
            int d = dev[dir ? 1 - k : k];
            s[k].dev = d;
            s[k].q = sycl::queue(coli_sycl_context(d), coli_sycl_device(d), sycl::property_list{sycl::property::queue::in_order()});
            s[k].flag = sycl::malloc_device<unsigned>(1, s[k].q);
            s[k].pay = sycl::malloc_device<unsigned>(40960 / 4, s[k].q);
            s[k].res = sycl::malloc_device<unsigned>(4, s[k].q);
            need(s[k].flag && s[k].pay && s[k].res, "device allocations");
        }
        for (const Layout &L : layouts) {
            (void)run(s[0], s[1], L, 20);   /* warm: modules loaded, first submissions past */
            Result p = run(s[0], s[1], L, rounds), h = run(s[0], s[1], L, rounds);
            std::printf("peer-flag %d->%d launched %-13s rounds=%d mean_us=%.2f %.2f | stale_words=%u+%u timeouts=%u+%u\n",
                        s[0].dev, s[1].dev, L.name, rounds, p.mean_us, h.mean_us, p.stale, h.stale, p.timeouts, h.timeouts);
            bad += p.stale + h.stale + p.timeouts + h.timeouts;
        }
        for (auto &z : res_sizes) {
            (void)resident(s[0], s[1], z[0], z[1], 20);
            Resident r = resident(s[0], s[1], z[0], z[1], rounds);
            std::vector<double> v = r.rt_us;
            std::sort(v.begin(), v.end());
            std::printf("peer-flag %d->%d resident %zuK/%zuK rounds=%d rt_us median=%.2f best=%.2f p90=%.2f p99=%.2f worst=%.2f "
                        "(counter %.1f ticks/us) | stale_words=%u timeouts=%u\n",
                        s[0].dev, s[1].dev, z[0] / 1024, z[1] / 1024, rounds, v[v.size() / 2], v.front(), v[(v.size() * 9) / 10],
                        v[(v.size() * 99) / 100], v.back(), r.ticks_per_us, r.stale, r.timeouts);
            bad += r.stale + r.timeouts;
        }
        for (int k = 0; k < 2; k++) { sycl::free(s[k].flag, s[k].q); sycl::free(s[k].pay, s[k].q); sycl::free(s[k].res, s[k].q); }
    }
    coli_sycl_close();
    std::printf("peer-flag %s\n", bad ? "FAIL (stale payloads or waits that ran out)" : "PASS");
    return bad ? 1 : 0;
}
