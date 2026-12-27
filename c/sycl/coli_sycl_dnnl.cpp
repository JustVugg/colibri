/* Optional oneDNN prompt attention. Queue-owned buffers and user scratchpad. */
#include "coli_sycl.h"
#include <oneapi/dnnl/dnnl_version.h>

// v3.15 (8b092fef), src/gpu/intel/sdpa/micro.cl:589-600 bounds the short-row store.
// v3.14.2 identifies itself as 3.14.1, so it cannot establish that the fix is present.
#define COLI_DNNL_VERSION(major, minor, patch) ((major) * 1000000LL + (minor) * 1000LL + (patch))
#define COLI_DNNL_MIN COLI_DNNL_VERSION(3, 15, 0)
#if COLI_DNNL_VERSION(DNNL_VERSION_MAJOR, DNNL_VERSION_MINOR, DNNL_VERSION_PATCH) < COLI_DNNL_MIN
#error "oneDNN headers below the minimum for SYCL attention"
#endif
#include <oneapi/dnnl/dnnl_common.h>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <stdexcept>
#include <list>
#include <array>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace {
using Word = std::string_view;
// 8b092fef src/common/utils.cpp:54-85,113-126 and verbose.cpp:192-215,272-284.
// The first nonempty value fitting 128 bytes wins. Unknown words always decline.
bool unsafe_verbose(Word primary, Word legacy) {
    auto valid = [](Word v) { return !v.empty() && v.size() < 128; };
    Word v = valid(primary) ? primary : valid(legacy) ? legacy : Word{};
    char lower[128];
    for (size_t i = 0; i < v.size(); ++i)
        lower[i] = v[i] >= 'A' && v[i] <= 'Z' ? v[i] + ('a' - 'A') : v[i];
    v = Word(lower, v.size());
    bool exec = false;
    for (;;) {
        auto comma = v.find(',');
        auto t = v.substr(0, comma);
        if (t == "0" || t == "none") exec = false;
        else if (t == "1" || t == "2" || t == "-1" || t == "profile" ||
                 t == "profile_exec" || t == "all") exec = true;
        else if (!t.empty() && t != "error" && t != "check" && t != "dispatch" && t != "warn" &&
                 t != "profile_create" && t != "profile_externals" &&
                 t.substr(0, 7) != "filter=" && t.substr(0, 10) != "debuginfo=") return true;
        if (comma == Word::npos) return exec;
        v.remove_prefix(comma + 1);
    }
}

enum Policy { off, invalid, untested, profiling, enabled };
Policy policy(Word sw, Word primary, Word legacy, const dnnl_version_t *v) {
    if (sw == "0") return off;
    if (sw != "1") return invalid;
    if (!v || v->minor < 0 || v->minor >= 1000 || v->patch < 0 || v->patch >= 1000 ||
        COLI_DNNL_VERSION(v->major, v->minor, v->patch) != COLI_DNNL_MIN ||
        !v->hash || Word(v->hash) != "8b092fef54c694593f31626d756cd8f3340966c8") return untested;
    return unsafe_verbose(primary, legacy) ? profiling : enabled;
}

[[maybe_unused]] bool configured(const dnnl_version_t *v, FILE *log = stderr) {
    const char *sw = std::getenv("COLI_SYCL_DNNL_ATTN");
    const char *primary = std::getenv("ONEDNN_VERBOSE");
    const char *legacy = std::getenv("DNNL_VERBOSE");
    Policy p = policy(sw ? sw : "0", primary ? primary : "", legacy ? legacy : "", v);
    static std::atomic<bool> reported[enabled]{};
    const char *why[] = {"", "COLI_SYCL_DNNL_ATTN must be 0 or 1", "untested oneDNN revision",
                         "execution profiling or unknown verbose setting"};
    if (p != off && p != enabled && !reported[p].exchange(true))
        std::fprintf(log, "[SYCL] oneDNN attention disabled (%s)\n", why[p]);
    return p == enabled;
}

// Bound element indices to the signed indices used by chain_sycl.cpp:555-582.
// The graph adds K to a row index before subtracting S (T0 bottom-right mask).
[[maybe_unused]] bool supported(const coli_sycl_attn &a, bool ordered, bool available) {
    const auto &p = a.p;
    if (!ordered || !available || !a.q || !a.o || !a.kc || !a.vc || a.kv_f16 != 1 ||
        a.win || a.snk || a.ring || a.sel || p.sel_row > 0 || p.S < 1 || p.H < 1 ||
        p.KVH < 1 || p.H % p.KVH || a.G != p.H / p.KVH || p.hd < 1 || p.hd > 256 ||
        p.pos_base < 0 || p.pos_base + 2LL*p.S > INT_MAX || p.cap < p.pos_base + p.S ||
        !std::isfinite(p.scale) || p.scale <= 0 || p.k_off < 0 || p.v_off < 0) return false;
    auto fits = [&](int off, int row, int seg) {
        int64_t width = (p.H - 1LL)*seg + p.hd;
        return off >= 0 && seg >= p.hd && row >= width && off + (p.S - 1LL)*row + width <= INT_MAX;
    };
    return fits(p.q_off, p.q_row, p.q_seg) && fits(p.o_off, p.o_row, p.hd) &&
           (!p.has_gate || (p.has_gate == 1 && a.gate && fits(p.g_off, p.g_row, p.g_seg))) &&
           p.cap <= (INT_MAX - std::max(p.k_off, p.v_off)) / p.hd / p.KVH;
}
} // namespace

namespace {
using namespace dnnl::graph;
using Lt = logical_tensor;
using FP = sycl::half;
using T = Lt::data_type;
using Kind = op::kind;
using Attr = op::attr;
constexpr auto strided = Lt::layout_type::strided;

// oneDNN 8b092fef examples/graph/sdpa_bottom_right_causal_mask.cpp:125-231,
// T0 probe. The last two axes are rows and channels. Query head h uses KV
// head h/G. Collapse [KVH,G] for G=1. K and V keep the cache's cap stride.
using Shape = std::array<int,6>;
Shape shape(const CcAttn &p) {
    return {p.S, p.pos_base, p.H, p.KVH, p.hd, p.cap};
}
// A 1,009,984-token prompt can need 986 fused shapes at 1,024 rows
// per chunk. Only extended caches can exceed the native handle budget.
// Count retired partitions until release. The USM limits do not change.
bool plan_room(int cap, size_t live, size_t retired) {
    return live + retired < (cap > 262144 ? 1024u : 256u);
}
struct Plan {
    Shape signature;
    Lt q, key, scale, nk, ns, neg, val, out, pad;
    compiled_partition cp;

    Plan(const CcAttn &p, const dnnl::engine &engine) : signature(shape(p)) {
        const int H = p.H, B = p.KVH, G = H/B, S = p.S, K = p.pos_base+S, D = p.hd;
        const int64_t pitch = int64_t(p.cap)*D;
        graph g(dnnl::engine::kind::gpu);
        size_t id = 1;
        auto dims = [&](int n) {
            return G == 1 ? Lt::dims{1,H,S,n} : Lt::dims{1,B,G,S,n};
        };
        auto kv = G == 1 ? Lt::dims{1,B,K,D} : Lt::dims{1,B,1,K,D};
        auto strides = G == 1 ? Lt::dims{B*pitch,pitch,D,1} : Lt::dims{B*pitch,pitch,K*D,D,1};
        q = Lt(id++,T::f16,dims(D),strided);
#ifdef COLI_DNNL_TEST
        // T0 probe. Interleave rows with G to force a real reorder scratchpad.
        if (usm::reorder) q = Lt(q.get_id(),T::f16,dims(D),Lt::dims{H*S*D,G*S*D,D,G*D,1});
#endif
        key = Lt(id++,T::f16,kv,strides);
        val = Lt(id++,T::f16,kv,strides);
        out = Lt(id++,T::f16,dims(D),strided);
        auto scalar = [&](T t) { return Lt(id++,t,0,strided,Lt::property_type::host_scalar); };
        scale = scalar(T::f32); nk = scalar(T::s32); ns = scalar(T::s32); neg = scalar(T::f32);
        auto score = [&](T t) { return Lt(id++,t,dims(K),strided); };
        auto dot = score(T::f32), z = score(T::f32), row = score(T::s32), col = score(T::s32);
        auto sum = score(T::s32), lim = score(T::s32), keep = score(T::boolean);
        auto masked = score(T::f32), prob = score(T::f16);
        g.add_op(op(id++,Kind::MatMul,{q,key},{dot}).set_attr<bool>(Attr::transpose_b,true));
        g.add_op(op(id++,Kind::Multiply,{dot,scale},{z}));
        // j <= i + K - S, with K - S equal to the cached prefix.
        g.add_op(op(id++,Kind::GenIndex,{z},{row}).set_attr<int64_t>(Attr::axis,-2));
        g.add_op(op(id++,Kind::Add,{row,nk},{sum}));
        g.add_op(op(id++,Kind::Subtract,{sum,ns},{lim}));
        g.add_op(op(id++,Kind::GenIndex,{z},{col}).set_attr<int64_t>(Attr::axis,-1));
        g.add_op(op(id++,Kind::GreaterEqual,{lim,col},{keep}));
        g.add_op(op(id++,Kind::Select,{keep,z,neg},{masked}));
        g.add_op(op(id++,Kind::SoftMax,{masked},{prob}).set_attr<int64_t>(Attr::axis,-1)
                 .set_attr<std::string>(Attr::mode,"inf_as_zero"));
        g.add_op(op(id++,Kind::MatMul,{prob,val},{out}));
        g.finalize();
        auto parts = g.get_partitions();
        if (parts.size() != 1 || !parts[0].is_supported()) throw std::runtime_error("SDPA partition");
        cp = parts[0].compile({q,key,scale,nk,ns,neg,val},{out},engine);
        const char *name = cp.impl_info_str();
        if (!name || Word(name) != "sdp_primitive_kernel_t") throw std::runtime_error("unfused SDPA");
        pad = cp.get_scratchpad_logical_tensor();
        if (q.get_mem_size() != size_t(H)*S*D*sizeof(FP) || out.get_mem_size() != q.get_mem_size())
            throw std::runtime_error("unexpected SDPA layout");
    }
};
} // namespace

namespace {
using Loss = std::shared_ptr<coli_sycl_host_sync>;
std::atomic<bool> stopped{};
std::atomic<size_t> unexpected{};
std::atomic<bool> exiting{};
struct Counts {
    std::atomic<size_t> calls{}, shape{}, disabled{}, limit{}, failed{}, compiled{}, executed{}, frees{}, blocks{};
} stats;

// Engine shutdown must be registered before the first eligible call. A later
// atexit handler would run before this flag and must never call the unit.
bool ready() {
    if (exiting || stopped) return false;
    static const bool registered = [] {
        auto install = [](void (*fn)()) {
#ifdef COLI_DNNL_TEST
            if (fail_registration) return -1;
#endif
            return std::atexit(fn);
        };
        if (install([] {
            std::fprintf(stderr, "[SYCL] oneDNN attention executions=%zu kept=%zu unexpected=%zu\n",
                         stats.executed.load(),stats.blocks.load(),unexpected.load());
        })) return false;
        return install([] { exiting = true; }) == 0;
    }();
    return registered && !exiting;
}
// T0 probe saw no allocator callbacks with the supplied scratchpad. Never
// guess ownership from a callback, even when it supplies an event.
void *refuse(size_t, size_t, const void *, const void *) noexcept {
    stopped = true; ++unexpected; return nullptr;
}
void retain(void *, const void *, const void *, void *) noexcept {
    stopped = true; ++unexpected;
}

// The bound includes all live and replaced USM, even on a failed device.
constexpr size_t per_queue = 256u << 20, process_limit = 4*per_queue;
std::atomic<size_t> charged{};
#ifndef COLI_DNNL_TEST
namespace usm = sycl;
using SubmitMutex = std::mutex;
#endif
struct State {
    sycl::queue queue;
    Loss loss;
    SubmitMutex submit;
    unsigned active = 0;
    std::atomic<bool> closing{};
    bool kept = false;
    dnnl::engine engine;
    dnnl::stream stream;
    // Front is most recent. Scale and data offsets are bound on every call.
    // 8b092fef src/graph/interface/partition.cpp:508 deletes the handle directly.
    // Keep evictions until a clean release wait. Bound retained handles too.
    std::list<Plan> plans, retired;
    Plan *lookup(const CcAttn &p) {
        const auto key = shape(p);
        for (auto it=plans.begin(); it!=plans.end(); ++it) {
            if (it->signature != key) continue;
            plans.splice(plans.begin(),plans,it);
            return &plans.front();
        }
        if (!plan_room(p.cap,plans.size(),retired.size())) return nullptr;
        plans.emplace_front(p,engine);
        ++stats.compiled;
        if (plans.size() > 16) retired.splice(retired.end(),plans,std::prev(plans.end()));
        return &plans.front();
    }
    struct Block { void *base = nullptr; size_t capacity = 0; };
    Block current[3];
    std::vector<Block> replaced;
    size_t held = 0;

    State(sycl::queue q, Loss l) : queue(q), loss(l),
        engine(sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(),
                                                       sycl_interop::make_allocator(refuse, retain))),
        stream(dnnl::sycl_interop::make_stream(engine, q)) {}
#ifdef COLI_DNNL_TEST
    static constexpr size_t guard = 256;
#else
    static constexpr size_t guard = 0;
#endif
    void *data(int i) const { return static_cast<unsigned char *>(current[i].base)+guard; }
    bool ensure(size_t bytes, size_t scratch) {
        size_t want[] = {bytes, bytes, std::max(scratch,size_t(1))};
        size_t extra = 0;
        for (int i=0;i<3;++i) {
            if (want[i] <= current[i].capacity) continue;
            if (want[i] > per_queue-2*guard) return false;
            extra += want[i]+2*guard;
        }
        if (!extra) return true;
        if (extra > per_queue-held) return false;
        size_t used = charged.load();
        do {
            if (used > process_limit-extra) return false;
        } while (!charged.compare_exchange_weak(used,used+extra));
        try {
            for (int i=0;i<3;++i) {
                auto &slot = current[i];
                if (want[i] <= slot.capacity) continue;
                if (slot.base) replaced.push_back(slot);
                slot = {};
                size_t n = want[i]+2*guard;
                void *p = usm::aligned_alloc_device(256,n,queue);
                if (!p) throw std::bad_alloc();
                slot = {p,want[i]};
                ++stats.blocks;
                held += n;
                extra -= n;
            }
        } catch (...) {
            charged -= extra;
            throw;
        }
        return true;
    }
};
struct Device {
    sycl::device id;
    std::atomic<bool> disabled{};
    std::list<State> states;
    explicit Device(sycl::device d) : id(d) {}
};
struct Registry {
    std::mutex lock;
    std::list<Device> devices;
    std::condition_variable changed;
};
[[maybe_unused]] Registry &registry() {
    static Registry *r = new Registry;
    return *r;
}

#ifndef ATTN_STAGE
#define ATTN_STAGE(name) ((void)0)
#endif
// Pin and close observe the same count under the registry mutex. The pin
// outlives the submission lock, including the exception path.
struct Pin {
    State *state = nullptr;
    ~Pin() {
        if (!state) return;
        auto &r = registry();
        std::lock_guard<std::mutex> hold(r.lock);
        ATTN_STAGE("left");
        if (!--state->active) r.changed.notify_all();
    }
};

bool reclaim(State &s) {
    auto healthy = [&] { return !exiting && !stopped && !s.loss->lost(); };
    if (!healthy()) return false;
    try {
        ATTN_STAGE("waiting");
        s.queue.wait_and_throw();
        ATTN_STAGE("clean");
        if (!healthy()) return false;
        auto drop = [&](State::Block &b) {
            if (!b.base) return true;
            if (!healthy()) return false;
            usm::free(b.base,s.queue);
            size_t bytes = b.capacity+2*State::guard;
            s.held -= bytes;
            ++stats.frees;
            --stats.blocks;
            charged -= bytes;
            b = {};
            return true;
        };
        for (auto &b : s.replaced) if (!drop(b)) return false;
        for (auto &b : s.current) if (!drop(b)) return false;
        if (!healthy()) return false;
        s.plans.clear();
        s.retired.clear();
        s.stream = {};
        s.engine = {};
        return true;
    } catch (...) {
        s.loss->cancel();
        return false;
    }
}

void drain(const sycl::device &id, const sycl::queue *only) {
    auto &r = registry();
    std::unique_lock<std::mutex> lock(r.lock);
    Device *dev = nullptr;
    for (auto &d : r.devices) if (d.id == id) dev = &d;
    if (!dev && only) return;
    if (!dev) dev = &r.devices.emplace_back(id);
    if (!only) dev->disabled = true;
    for (;;) {
        auto &states = dev->states;
        auto it = std::find_if(states.begin(),states.end(),[&](const State &s) {
            return !s.kept && (!only || s.queue == *only);
        });
        if (it == states.end()) return;
        if (it->closing) {
            ATTN_STAGE("follower");
            r.changed.wait(lock);
            continue;
        }
        it->closing = true;
        r.changed.wait(lock,[&] { if (it->active) ATTN_STAGE("blocked"); return !it->active; });
        lock.unlock();
        bool clean = reclaim(*it);
        lock.lock();
        if (clean) states.erase(it);
        else { dev->disabled = true; it->kept = true; }
        r.changed.notify_all();
        if (only) return;
    }
}

template<class Check>
int submit_attention(sycl::queue &queue, const coli_sycl_attn &a, Loss loss, Check before_commit) {
    if (exiting) return 0;
    ++stats.calls;
    if (!ready() || !configured(dnnl_version())) { ++stats.disabled; return 0; }
    if (!loss || loss->lost()) throw std::runtime_error("attention device lost");
    if (!supported(a,queue.is_in_order(),true)) { ++stats.shape; return 0; }
    Device *dev = nullptr;
    State *st = nullptr;
    Pin pin;
    std::unique_lock<SubmitMutex> serial;
    bool committing = false;
    try {
        auto &r = registry();
        {
            std::lock_guard<std::mutex> hold(r.lock);
            auto id = queue.get_device();
            for (auto &d : r.devices) if (d.id == id) dev = &d;
            if (!dev) dev = &r.devices.emplace_back(id);
            if (loss->lost()) throw std::runtime_error("attention device lost");
            if (exiting || stopped || dev->disabled) { ++stats.disabled; return 0; }
            for (auto &s : dev->states) if (s.queue == queue) st = &s;
            if (!st) st = &dev->states.emplace_back(queue,loss);
            if (st->closing) { ++stats.disabled; return 0; }
            ++st->active;
            pin.state = st;
        }
        ATTN_STAGE("pinned");
        serial = std::unique_lock<SubmitMutex>(st->submit);
        ATTN_STAGE("locked");
        if (st->loss != loss || loss->lost()) { loss->cancel(); throw std::runtime_error("attention device changed"); }
        if (exiting || stopped || dev->disabled || st->closing) { ++stats.disabled; return 0; }
        auto p = a.p;
        int K = p.pos_base + p.S;
        size_t n = size_t(p.H)*p.S*p.hd;
        if (n > per_queue/(2*sizeof(FP))) { ++stats.limit; return 0; }
        auto &engine = st->engine;
        auto *hit = st->lookup(p);
        if (!hit) { ++stats.limit; return 0; }
        auto &plan = *hit;
        if (!st->ensure(n*sizeof(FP),plan.pad.get_mem_size())) { ++stats.limit; return 0; }
        auto x = static_cast<FP *>(st->data(0));
        auto y = static_cast<FP *>(st->data(1));
        tensor scratch(plan.pad,engine,st->data(2));
        float minus = -INFINITY;
        // src/graph/interface/tensor.cpp:124-136 copies scalar values.
        auto scalar = tensor::make_scalar_tensor;
        auto cache = [](const void *ptr, int off) { return static_cast<FP *>(const_cast<void *>(ptr))+off; };
        std::vector<tensor> in{{plan.q,engine,x},{plan.key,engine,cache(a.kc,p.k_off)},
                               scalar(plan.scale,&p.scale),scalar(plan.nk,&K),scalar(plan.ns,&p.S),
                               scalar(plan.neg,&minus),{plan.val,engine,cache(a.vc,p.v_off)}};
        std::vector<tensor> out{{plan.out,engine,y}};
        auto q = a.q, gate = a.gate;
        float *o = a.o;
        if (loss->lost()) throw std::runtime_error("attention device lost");
        if (exiting || stopped || dev->disabled) { ++stats.disabled; return 0; }
#ifdef COLI_DNNL_TEST
        bool interleave = usm::reorder;
#endif
        // coli_sycl_attn.cpp:24-25,57. Pack strided Q into [H,S,D] with XMX rounding.
        queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            int j = int(i[0]), d = j % p.hd, s = j / p.hd % p.S, h = j / p.hd / p.S;
            float value = q[p.q_off + s*p.q_row + h*p.q_seg + d];
#ifdef COLI_DNNL_TEST
            int group = p.H/p.KVH;
            if (interleave) j = ((h/group*p.S+s)*group+h%group)*p.hd+d;
#endif
            x[j] = FP(sycl::fmin(sycl::fmax(value,-65504.f),65504.f));
        });
        sycl_interop::execute(plan.cp,st->stream,in,out,scratch);
        ++stats.executed;
        before_commit();
        if (loss->lost()) throw std::runtime_error("attention device lost");
        if (exiting || stopped || dev->disabled) { ++stats.disabled; return 0; }
        // The only write to caller output. Match coli_sycl_attn.cpp:133's FP32 sigmoid.
        committing = true;
        ATTN_STAGE("commit");
        queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            int j = int(i[0]), d = j % p.hd, s = j / p.hd % p.S, h = j / p.hd / p.S;
            float v = float(y[j]);
            if (p.has_gate) v *= 1.f / (1.f + sycl::exp(-gate[p.g_off+s*p.g_row+h*p.g_seg+d]));
            o[p.o_off + s*p.o_row + h*p.hd + d] = v;
        });
        return 1;
    } catch (...) {
        ++stats.failed;
        if (dev) dev->disabled = true;
        else stopped = true;
        if (committing || loss->lost()) { loss->cancel(); throw; }
        try { throw; }
        catch (const sycl::exception &e) {
            if (e.code() != sycl::errc::memory_allocation) { loss->cancel(); throw; }
        } catch (const dnnl::error &e) {
            if (e.status == dnnl_runtime_error) { loss->cancel(); throw; }
        } catch (const std::exception &) {}
        catch (...) { loss->cancel(); throw std::runtime_error("unknown attention failure"); }
        return 0;
    }
}
} // namespace

int coli_sycl_dnnl_attn_on(void) {
    return !exiting && !stopped && configured(dnnl_version()) && ready();
}
int coli_sycl_dnnl_attn(const coli_sycl_profile &, sycl::queue &q, const coli_sycl_attn &a) {
    if (exiting || stopped) return 0;
#ifdef COLI_DNNL_TEST
    if (usm::alternate) {
        auto &other = *usm::alternate;
        return submit_attention(other,a,coli_sycl_owner(other),[] {});
    }
#endif
    auto loss = coli_sycl_owner(q);
    if (!loss) return 0;
    return submit_attention(q,a,loss,[] {});
}
void coli_sycl_dnnl_release(sycl::queue &q) {
    if (exiting) return;
    try { drain(q.get_device(),&q); } catch (...) { stopped = true; }
}
void coli_sycl_dnnl_close(const sycl::device &d) {
    if (exiting) return;
    try { drain(d,nullptr); } catch (...) { stopped = true; }
}
