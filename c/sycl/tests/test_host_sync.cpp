#include "../coli_sycl_host_sync.h"
#include "../../cuda_chain.h"
#include <chrono>
#include <future>
#include <cstdio>
#include <memory>
#include <thread>
using namespace std::chrono_literals;
static int failures;
static void check(bool ok, const char *name) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", name);
    failures += !ok;
}
// Exercise optional dispatch without a GPU or a runtime.
static ColiCudaChainOps table{};
extern "C" const ColiCudaChainOps *coli_cuda_chain_ops(void) { return &table; }
static void record_layer(void *ctx, int layer) { *static_cast<int *>(ctx) += layer; }

static void test_host_eval() {
    int total = 0;
    auto dispatch = [](void (*run)(void *, int), void *ctx, int layer) {
        run(ctx, layer);
        return 1;
    };
    table.size = offsetof(ColiCudaChainOps, host_eval);
    table.host_eval = dispatch;
    check(!cc_host_eval_ready() && !cc_host_eval(record_layer, &total, 1), "older table omits host eval");
    table.size = sizeof(table);
    table.host_eval = nullptr;
    check(!cc_host_eval_ready() && !cc_host_eval(record_layer, &total, 1), "backend may omit host eval");
    table.host_eval = dispatch;
    check(!cc_host_eval(nullptr, &total, 1) && !cc_host_eval(record_layer, nullptr, 1) &&
          !cc_host_eval(record_layer, &total, -1), "invalid callback inputs rejected");
    check(cc_host_eval_ready() && cc_host_eval(record_layer, &total, 7) && total == 7, "dispatch delivers the layer once");

    CcHostRoute r{};
    unsigned long long skipped = 0;
    table.eval_misses = [](const CcHostRoute *, void (*)(void *, int), void *, unsigned long long *) { return 1; };
    table.size = offsetof(ColiCudaChainOps, eval_misses);
    check(!cc_eval_misses_ready() && !cc_eval_misses(&r,record_layer,&total,&skipped), "old backend uses ordered eval");
    table.size = sizeof(table);
    check(cc_eval_misses_ready() && !cc_eval_misses(nullptr,record_layer,&total,&skipped) &&
          cc_eval_misses(&r,record_layer,&total,&skipped), "optional guarded handoff");

    struct Probe {
        std::promise<void> entered, release;
        int layer = -1;
    } probe;
    auto run = [](void *ctx, int layer) {
        auto &p = *static_cast<Probe *>(ctx);
        p.entered.set_value();
        p.release.get_future().wait();
        p.layer = layer;
    };
    auto owner = std::make_shared<coli_sycl_host_sync>();
    auto captured = owner;
    bool ran = false;
    unsigned miss = 0;
    check(captured->eval(record_layer,&total,3,&miss,&skipped) && total==7 && skipped==1,
          "all resident avoids the expert callback");
    miss = 1;
    check(captured->eval(record_layer,&total,3,&miss,&skipped) && total==10 && skipped==1,
          "a miss executes the callback exactly once");
    total = 7;
    std::thread task([&] { ran = captured->eval(run, &probe, 5); });
    check(probe.entered.get_future().wait_for(2s) == std::future_status::ready, "callback entered");
    std::promise<void> started, finished;
    std::thread cancel([&] {
        started.set_value();
        owner->cancel();
        finished.set_value();
    });
    started.get_future().wait();
    check(finished.get_future().wait_for(10ms) == std::future_status::timeout, "cancel waits for callback data");
    probe.release.set_value();
    task.join();
    cancel.join();
    owner.reset();
    check(ran && probe.layer == 5 && captured->lost(), "active callback completes before retirement");
    miss = 0;
    check(!captured->eval(record_layer,&total,9,&miss,&skipped) && skipped==1,
          "cancellation never touches the miss flag or result");
    check(!captured->eval(record_layer, &total, 9) && total == 7, "queued callback skips retired data");
}

int main() {
    test_host_eval();
    coli_sycl_host_sync s;
    unsigned word = 3;
    check(s.wait(&word, 2) && s.wait(&word, 3), "ready word uses >=");
    std::atomic<bool> done{false};
    bool answer = false;
    std::thread waiter([&] { answer = s.wait(&word, 5); done = true; });
    std::this_thread::sleep_for(5ms);
    check(!done, "lower value does not release the waiter");
    check(s.signal(&word, 5), "healthy signal stores the answer");
    waiter.join();
    check(answer && word == 5, "delayed writer releases wait");
    word = 0; done = false;
    std::thread canceled([&] { answer = s.wait(&word, 9); done = true; });
    std::this_thread::sleep_for(5ms);
    s.cancel();
    // A broken cancellation must not leave a test waiting forever.
    for (int i = 0; !done && i < 200; ++i) std::this_thread::sleep_for(1ms);
    bool released = done;
    if (!released) __atomic_store_n(&word, 9u, __ATOMIC_RELEASE);
    canceled.join();
    check(released && !answer && s.lost(), "cancellation releases a blocked wait");
    check(!s.wait(nullptr, 1) && !s.signal(nullptr, 1), "canceled tasks never dereference their flag");
    check(word == 0, "cancellation never fabricates host completion");
    auto owner = std::make_shared<coli_sycl_host_sync>();
    auto captured = owner;
    owner->cancel(); owner.reset();
    check(!captured->wait(nullptr, 1), "captured state outlives its owner");
    std::printf("host synchronization: %d failures\n", failures);
    return failures != 0;
}
