// Run private unit tests or repeat the lifetime cases through cc_attn_h.
#include "../../backend_cuda.h"
// Track only allocations made by the attention unit. Fixture uploads use SYCL directly.
#include "../coli_sycl.h"
#include <vector>
#include <future>
#include <thread>
#include <string_view>
#include <algorithm>
#include <chrono>
#include "../chain_buffer.hpp"
static bool chain, reject_open;
extern "C" int __real__Z17coli_sycl_is_openi(int);
extern "C" int __wrap__Z17coli_sycl_is_openi(int d) {
    if (reject_open) { reject_open=false; return 0; }
    return __real__Z17coli_sycl_is_openi(d);
}
namespace {
[[noreturn]] void finish(const char *);
// Optional lifetime trace. Only one test scenario runs in a process.
struct Trace {
    FILE *log = nullptr;
    std::mutex lock;
    bool close_first = false, owner = false;
    std::promise<void> pinned, blocked, follower, resume, waiting, answered;
    bool left = false, waited = false, premature = false;
    std::atomic<bool> gate_done{false};
    int claimants = 0;
    std::vector<void *> freed;
    void record(const char *event) {
        std::lock_guard<std::mutex> hold(lock);
        std::fprintf(log,"%s\n",event);
        std::fflush(log);
    }
};
Trace *trace;
bool fail_registration, in_observer;
std::string_view fault;
std::shared_ptr<coli_sycl_host_sync> injected;
int waits;
void observe(const char *name) {
    if (!fault.empty()) {
        std::string_view stage(name);
        std::fprintf(stderr,"test stage %s\n",name);
        if (stage=="waiting") {
            ++waits;
            if (fault=="--throw") throw std::runtime_error("injected wait failure");
        }
        if (stage=="clean" && fault=="--async") injected->cancel();
        if (stage=="locked" && fault=="--loss") injected->cancel();
        if (stage=="commit" && fault=="--commit") throw std::runtime_error("injected submission failure");
    }
    auto t=trace;
    if (!t) return;
    std::string_view event(name);
    t->record(name);
    if (!t->owner && event==(t->close_first ? "pinned" : "locked")) {
        t->pinned.set_value();
        t->resume.get_future().wait();
    }
    if (event=="left") t->left=true;
    if (event=="blocked" && !t->claimants) { ++t->claimants; t->blocked.set_value(); }
    if (event=="follower" && t->claimants==1) { ++t->claimants; t->follower.set_value(); }
    if (event=="waiting") {
        if (!t->owner && !t->left) {
            t->premature=true; // Latch the failure, then let the test open both gates.
            if (!t->claimants) { ++t->claimants; t->blocked.set_value(); }
        }
        t->waiting.set_value();
    }
    if (event=="clean") t->waited=true;
}
#define ATTN_STAGE(name) observe(name)

struct Interleave {
    std::promise<void> packed, proceed, returned;
    std::atomic<bool> sent{false};
    bool separate;
    void resume() { if (!sent.exchange(true)) proceed.set_value(); }
};
thread_local Interleave *first, *second;
struct SubmitMutex {
    std::mutex real;
    void lock() {
        if (second && !second->separate) second->resume();
        real.lock();
        // Keep the chain's unrelated operation counter out of the race.
        if (chain && second && !second->separate) second->returned.get_future().wait();
    }
    void unlock() { real.unlock(); }
};
namespace usm {
// Supply a copy or the other backend queue only in the second T7 call.
thread_local sycl::queue *alternate;
std::mutex trace_lock;
bool reorder, held_growth, intercepted;
std::vector<std::pair<void *,size_t>> blocks;
void *aligned_alloc_device(size_t a, size_t n, const sycl::queue &q) {
    void *p = sycl::aligned_alloc_device(a,n,q);
    if (!p || a!=256 || uintptr_t(p)%a) finish("USM alignment");
    std::lock_guard<std::mutex> lock(trace_lock);
    blocks.emplace_back(p,n);
    return p;
}
void free(void *p, const sycl::queue &q) {
    if (held_growth || (trace && trace->premature)) {
        intercepted=true;
        throw std::runtime_error("early free intercepted");
    }
    if (!trace || !trace->waited || !trace->gate_done) finish("early free intercepted");
    if (std::find(trace->freed.begin(),trace->freed.end(),p)!=trace->freed.end()) finish("double free");
    trace->record("free");
    trace->freed.push_back(p);
    sycl::free(p,q);
}
}
}
#define COLI_DNNL_TEST 1
#include "../coli_sycl_dnnl.cpp"

namespace {
[[noreturn]] void finish(const char *error) {
    std::printf("%s sycl-attn%s%s\n", error ? "FAIL" : "PASS", error ? ": " : "", error ? error : "");
    std::fflush(nullptr);
    // Let the runtime finish its own teardown. An observer already executing
    // inside exit cannot call exit recursively if it detects destruction.
    if (in_observer) std::_Exit(1);
    std::exit(error ? 1 : 0);
}
void check(bool ok, const char *what) { if (!ok) finish(what); }
constexpr int edge = 256;
std::atomic<int> compiles{}, destroyed{}, engines{}, streams{};
bool observing;
thread_local int executions, expected_k;
thread_local unsigned char *internal;
thread_local size_t bytes;
thread_local sycl::queue *observed;
thread_local unsigned char *copy_out;
thread_local void *pad_data;
thread_local size_t pad_bytes;
}

// oneDNN 8b092fef dnnl_graph.hpp:1421-1428 calls the C compile entry.
extern "C" decltype(dnnl_graph_partition_compile) __real_dnnl_graph_partition_compile;
extern "C" dnnl_status_t __wrap_dnnl_graph_partition_compile(dnnl_graph_partition_t p,
        dnnl_graph_compiled_partition_t cp, size_t ni, const dnnl_graph_logical_tensor_t **in,
        size_t no, const dnnl_graph_logical_tensor_t **out, dnnl_engine_t engine) {
    ++compiles;
    return __real_dnnl_graph_partition_compile(p,cp,ni,in,no,out,engine);
}
extern "C" decltype(dnnl_graph_compiled_partition_destroy) __real_dnnl_graph_compiled_partition_destroy;
extern "C" dnnl_status_t __wrap_dnnl_graph_compiled_partition_destroy(dnnl_graph_compiled_partition_t cp) {
    ++destroyed;
    return observing ? dnnl_success : __real_dnnl_graph_compiled_partition_destroy(cp);
}
extern "C" decltype(dnnl_engine_destroy) __real_dnnl_engine_destroy;
extern "C" dnnl_status_t __wrap_dnnl_engine_destroy(dnnl_engine_t e) {
    ++engines;
    return observing ? dnnl_success : __real_dnnl_engine_destroy(e);
}
extern "C" decltype(dnnl_stream_destroy) __real_dnnl_stream_destroy;
extern "C" dnnl_status_t __wrap_dnnl_stream_destroy(dnnl_stream_t s) {
    ++streams;
    return observing ? dnnl_success : __real_dnnl_stream_destroy(s);
}

extern "C" decltype(dnnl_graph_sycl_interop_compiled_partition_execute_v2)
    __real_dnnl_graph_sycl_interop_compiled_partition_execute_v2;
extern "C" dnnl_status_t __wrap_dnnl_graph_sycl_interop_compiled_partition_execute_v2(
        const_dnnl_graph_compiled_partition_t p, dnnl_stream_t s, size_t ni,
        const_dnnl_graph_tensor_t *in, size_t no, const_dnnl_graph_tensor_t *out,
        const_dnnl_graph_tensor_t pad, const void *deps, void *ev) {
    // Q packing has already been submitted on the in-order queue.
    if (first) {
        auto release=first->proceed.get_future();
        first->packed.set_value();
        release.wait();
    }
    const char *name = nullptr;
    void *ptr = nullptr;
    check(dnnl_graph_compiled_partition_query_impl_info(p,&name) == dnnl_success && name &&
          std::strcmp(name,"sdp_primitive_kernel_t") == 0, "unfused");
    check(pad && no == 1 && dnnl_graph_tensor_get_data_handle(out[0],&ptr) == dnnl_success && ptr,
          "missing scratchpad or output");
    dnnl_graph_logical_tensor_t key{}, compiled{};
    check(ni==7 && dnnl_graph_tensor_get_logical_tensor(in[1],&key)==dnnl_success &&
          dnnl_graph_compiled_partition_query_logical_tensor(p,key.id,&compiled)==dnnl_success &&
          (compiled.ndims==4 || compiled.ndims==5) && compiled.dims[compiled.ndims-2]==expected_k,
          "cached key length");
    if (usm::reorder) {
        dnnl_graph_logical_tensor_t desc{};
        check(dnnl_graph_tensor_get_logical_tensor(pad,&desc)==dnnl_success &&
              dnnl_graph_logical_tensor_get_mem_size(&desc,&pad_bytes)==dnnl_success &&
              dnnl_graph_tensor_get_data_handle(pad,&pad_data)==dnnl_success && pad_data &&
              pad_bytes && pad_bytes<=bytes+4096, "scratchpad descriptor");
        observed->memset(pad_data,0xa5,pad_bytes);
    }
    internal = static_cast<unsigned char *>(ptr);
    observed->memset(internal-edge,0xa5,edge);
    observed->memset(internal,0xff,bytes);
    observed->memset(internal+bytes,0xa5,edge);
    auto rc = __real_dnnl_graph_sycl_interop_compiled_partition_execute_v2(p,s,ni,in,no,out,pad,deps,ev);
    if (rc == dnnl_success) {
        ++executions;
        if (copy_out) observed->memcpy(copy_out,internal-edge,bytes+2*edge);
    }
    return rc;
}

static int dispatch(const coli_sycl_attn &a) {
    auto buf=[](const void *p) { return CcBuf{CC_DEV,0,0,0,(float *)p,nullptr}; };
    auto q=buf(a.q), k=buf(a.kc), v=buf(a.vc), o=buf(a.o), g=buf(a.gate);
    return cc_attn_h(&q,&k,&v,&o,a.gate ? &g : nullptr,nullptr,&a.p);
}
static void trial(sycl::queue &q, Loss loss, int sign, bool fail, FILE *rows = nullptr,
                  int S=16, int prefix=37, int D=64, int G=4, int capacity=0, bool native=false) {
    const int B=2, H=B*G, K=prefix+S, cap=capacity ? capacity : K+7;
    expected_k=K;
    bool gated = !rows || sign > 0;
    const int qr=2*H*D, stride=H*D+8, off=64;
    std::vector<float> x(off+S*qr+off), o(off+S*stride+off);
    std::vector<FP> k(128+B*cap*D+128), v(256+B*cap*D+128);
    for (size_t j=0;j<x.size();++j) x[j]=sign*(int(j*17%29)-14)/32.f;
    for (size_t j=0;j<k.size();++j) k[j]=FP((int(j*5%23)-11)/32.f);
    for (size_t j=0;j<v.size();++j) v[j]=FP(sign*(int(j*7%31)-15)/32.f);
    // A direct FP16 cast overflows. A zero key lane keeps the reference dot finite.
    x[off]=sign*70000.f;
    for (int j=0;j<K;++j) k[128+j*D]=FP(0.f);
    if (first || second) {
        // Opposite queries select opposite signs. Overwriting Q must change a row
        // by much more than the FP16 limit, even with a long cached prefix.
        for (int i=0;i<S;++i) for (int h=0;h<H;++h)
            std::fill_n(&x[off+i*qr+h*2*D],D,sign*0.5f);
        for (int h=0;h<B;++h) for (int j=0;j<K;++j) {
            FP value=FP(j%2 ? -0.5f : 0.5f);
            std::fill_n(&k[128+(h*cap+j)*D],D,value);
            std::fill_n(&v[256+(h*cap+j)*D],D,value);
        }
    }
    // Repeated query rows let the reference extend exact FP64 sums as the prefix grows.
    // Keep distinct gates and key/value rows. The short regression uses unique queries.
    int period = rows ? 3 : S;
    for (int i=period;i<S;++i) for (int h=0;h<H;++h)
        std::copy_n(&x[off+(i%period)*qr+h*2*D],D,&x[off+i*qr+h*2*D]);
    std::memset(o.data(),0xa5,o.size()*sizeof(float));
    for (int i=0;i<S;++i) std::memset(&o[off+i*stride],0xff,H*D*sizeof(float));
    auto poison = o;
    auto upload = [&](auto &host) {
        size_t n = host.size()*sizeof(host[0]);
        void *ptr = sycl::aligned_alloc_device(256,n,q);
        check(ptr, "allocation");
        q.memcpy(ptr,host.data(),n).wait_and_throw();
        return ptr;
    };
    float *query = static_cast<float *>(upload(x)), *result = static_cast<float *>(upload(o));
    CcAttn p{S,H,B,D,prefix,cap,off,qr,2*D,off+D,qr,2*D,gated,off,stride,0,0,1.f/std::sqrt(float(D)),128,256};
    coli_sycl_attn a{query,upload(k),upload(v),1,result,gated ? query : nullptr,p,H/B,0,nullptr,0,0,nullptr};
    observed = &q;
    bytes = size_t(S)*H*D*sizeof(FP);
    int prior = executions, rc = -1;
    // Take the copy before the next submission can poison this shared slot.
    std::vector<unsigned char> half(bytes+2*edge);
    auto inject = [&] {
        q.memcpy(half.data(),internal-edge,half.size());
        if (fail && fault!="--commit") throw std::runtime_error("injected");
    };
    if (chain) {
        copy_out=half.data();
        usm::alternate=second ? &q : nullptr;
        rc=dispatch(a);
        usm::alternate=nullptr;
        copy_out=nullptr;
    } else try { rc = submit_attention(q,a,loss,inject); }
    catch (...) { if (!fail) throw; }
    if (!fault.empty()) std::fputs("test result copy\n",stderr);
    q.memcpy(o.data(),result,o.size()*sizeof(float));
    q.wait_and_throw();
    if (!fault.empty()) std::fputs("test result ready\n",stderr);
    if (native) {
        check(chain && !compiles && !executions && !unexpected, "unexpected graph for short prompt");
    } else {
        check(executions == prior+1 && !unexpected, "execution or allocator witness");
        for (size_t j=0;j<edge;++j)
            check(half[j]==0xa5 && half[edge+bytes+j]==0xa5, "internal guard");
        for (size_t j=edge;j<edge+bytes;j+=2)
            check((half[j+1]&0x7c)!=0x7c, "nonfinite internal output");
    }
    if (fail) {
        check(!std::memcmp(o.data(),poison.data(),o.size()*sizeof(float)), "premature output write");
        if (fault=="--commit") {
            check((chain ? rc==0 && cc_lost() : rc==-1) && loss->lost(),"submission failure status");
            return;
        }
        check(rc == 0 && !loss->lost(), "failure status");
        return;
    }
    check(rc == 1 && !loss->lost(), "success status");
    // Independent FP64 reference. Scale by 1/sqrt(D), normalize over the visible prefix.
    std::vector<double> worst(S);
    for (int h=0;h<H;++h) for (int r=0;r<period;++r) {
        int base=h/G*cap*D, j=0;
        std::vector<double> sum(D);
        double total=0;
        for (int i=r;i<S;i+=period) {
            int query_base=off+i*qr+h*2*D;
            for (;j<=prefix+i;++j) {
                double dot=0;
                for (int d=0;d<D;++d) dot+=double(x[query_base+d])*double(k[128+base+j*D+d]);
                double weight=std::exp(dot/std::sqrt(double(D)));
                total+=weight;
                for (int d=0;d<D;++d) sum[d]+=weight*double(v[256+base+j*D+d]);
            }
            for (int d=0;d<D;++d) {
                double ref=sum[d]/total;
                if (gated) ref/=1+std::exp(-double(x[query_base+D+d]));
                float &value=o[off+i*stride+h*D+d];
                double error=std::abs(value-ref);
                check(std::isfinite(error),"nonfinite row");
                worst[i]=std::max(worst[i],error);
                std::memset(&value,0xff,sizeof(value));
            }
        }
    }
    check(!std::memcmp(o.data(),poison.data(),o.size()*sizeof(float)), "output guard");
    for (int i=0;i<S;++i) {
        if (rows) std::fprintf(rows,"%d,%d,%d,%d,%d,%d,%.17g\n",S,prefix,D,G,sign,i,worst[i]);
        check(worst[i]<=0.005,"row error"); // Owner's absolute limit, every component.
    }
    if (rows) check(!std::fflush(rows) && !std::ferror(rows),"row log");
}

static void memory_test(sycl::queue &q, Loss loss, const char *path) {
    usm::reorder = true; // T0's nonzero scratchpad layout for this process only.
    auto fresh = [&](size_t n) {
        auto ptr = sycl::aligned_alloc_device(256,n,q);
        check(ptr, "fixture");
        q.memset(ptr,0,n);
        return ptr;
    };
    float *x = static_cast<float *>(fresh(32768));
    auto output = [&](int S) {
        size_t n=size_t(S)*256*sizeof(float);
        auto ptr=static_cast<unsigned char *>(fresh(n+2*edge));
        q.memset(ptr,0xa5,n+2*edge);
        q.memset(ptr+edge,0xff,n);
        return reinterpret_cast<float *>(ptr+edge);
    };
    float *o=output(16), *large=output(32);
    CcAttn p{16,4,2,64,16,48,0,256,64,0,0,0,0,0,256,0,0,0.125f,0,0};
    coli_sycl_attn a{x,fresh(12288),fresh(12288),1,o,nullptr,p,2,0,nullptr,0,0,nullptr};
    observed=&q;
    q.wait_and_throw();
    auto call = [&](int S) {
        a.p.S=S; a.p.cap=expected_k=S+16;
        bytes=size_t(S)*256*sizeof(FP);
        return submit_attention(q,a,loss,[]{});
    };
    check(call(300000)==0 && usm::blocks.empty() && !executions,"queue budget");
    charged=process_limit;
    check(call(16)==0 && usm::blocks.empty() && !executions,"global budget");
    charged=0;
    // The host task holds only ordinary host synchronization objects.
    struct Gate { std::promise<void> entered, resume; };
    auto g=std::make_shared<Gate>();
    auto entered=g->entered.get_future();
    auto resume=g->resume.get_future().share();
    q.submit([&](sycl::handler &h) {
        h.host_task([g,resume] { g->entered.set_value(); resume.wait(); });
    });
    entered.wait();
    auto v=const_cast<FP *>(static_cast<const FP *>(a.vc));
    q.fill(v,FP(0.25f),6144);
    check(call(16)==1 && usm::blocks.size()==3,"first buffers");
    auto small=usm::blocks;
    a.o=large;
    q.fill(v,FP(-0.25f),6144);
    usm::held_growth=true;
    int grown=call(32);
    usm::held_growth=false;
    if (usm::intercepted) {
        g->resume.set_value();
        q.wait_and_throw();
        finish("early free intercepted");
    }
    check(grown==1 && usm::blocks.size()==6,"growth");
    auto &st=registry().devices.front().states.front();
    size_t sum=0;
    for (auto block : usm::blocks) sum+=block.second;
    check(sum==charged && sum==st.held && st.replaced.size()==3,"retired charge");
    for (int i=0;i<3;++i) check(small[i].first==st.replaced[i].base,"missing retired block");
    g->resume.set_value();
    q.wait_and_throw();
    for (int S : {16,32}) {
        auto check_edges = [&](void *base, size_t n) {
            std::vector<unsigned char> host(n+2*edge);
            q.memcpy(host.data(),base,host.size()).wait_and_throw();
            for (int i=0;i<edge;++i)
                check(host[i]==0xa5 && host[i+n+edge]==0xa5,"growth guard");
        };
        float *result=S==16 ? o : large;
        check_edges(reinterpret_cast<unsigned char *>(result)-edge,S*256*sizeof(float));
        check_edges(usm::blocks[S==16 ? 1 : 4].first,S*256*sizeof(FP));
        std::vector<float> actual(S*256);
        q.memcpy(actual.data(),result,actual.size()*sizeof(float)).wait_and_throw();
        for (auto value : actual)
            check(std::abs(value-(S==16 ? 0.25f : -0.25f))<=0.005f,"growth output");
    }
    check(!loss->lost() && pad_bytes>0 && pad_data==static_cast<unsigned char *>(usm::blocks[5].first)+edge,
          "scratchpad pointer");
    std::vector<unsigned char> data(pad_bytes);
    q.memcpy(data.data(),pad_data,pad_bytes).wait_and_throw();
    size_t changed=std::count_if(data.begin(),data.end(),[](auto b){return b!=0xa5;});
    check(changed>=32*4*64*sizeof(FP),"unused scratchpad");
    FILE *log=std::fopen(path,"wx");
    check(log,"memory log");
    std::fprintf(log,"scratch=%zu changed=%zu charged=%zu\n",pad_bytes,changed,sum);
    check(!std::fclose(log),"write memory log");
    trial(q,loss,1,false,nullptr,32,16,64,2,48);
    trial(q,loss,-1,false,nullptr,16,16,64,2,32);
    check(usm::blocks.size()==6 && !unexpected,"allocated on reuse");
    q.fill(x,19.f,1).wait_and_throw();
    retain(x,nullptr,nullptr,nullptr);
    float marker=0;
    q.memcpy(&marker,x,sizeof(marker)).wait_and_throw();
    check(marker==19.f && !loss->lost(),"callback retention");
    check(call(16)==0 && unexpected==1 && executions==4,"callback shutdown");
    check(!refuse(64,256,nullptr,nullptr) && unexpected==2,"allocation callback");
    finish(nullptr);
}

static void pair_test(sycl::queue &a, sycl::queue &b, Loss loss, bool separate) {
    check((a==b)!=separate && a.get_context()==b.get_context(),"queue setup");
    Interleave sync;
    sync.separate=separate;
    auto packed=sync.packed.get_future();
    unsigned char *first_slot=nullptr;
    std::thread worker([&] {
        try {
            first=&sync;
            trial(a,loss,1,false);
            first_slot=internal;
            sync.returned.set_value();
        } catch (...) { finish("worker exception"); }
    });
    packed.wait();
    second=&sync;
    try { trial(b,loss,-1,false); }
    catch (...) { finish("second exception"); }
    second=nullptr;
    // A separate queue completes while the first is held. Without the lock
    // this also lets the second caller overwrite Q before the first graph.
    sync.resume();
    worker.join();
    check((first_slot!=internal)==separate,"queue buffer identity");
}

static void release_test(Word mode, const char *path) {
    int ordinal=0;
    check(coli_sycl_open(&ordinal,1),"profile open");
    auto q=coli_sycl_queue(ordinal);
    auto loss=coli_sycl_owner(q);
    check(loss && loss==coli_sycl_host_state(ordinal),"queue owner");
    trial(q,loss,1,false);
    trial(q,loss,-1,false,nullptr,32);
    check(usm::blocks.size()>3 && !destroyed,"missing retired fixture");
    // All post-mark probes must decline without submitting.
    auto mem=sycl::aligned_alloc_device(256,65536,q);
    check(mem,"probe storage");
    CcAttn p{16,4,2,64,16,32,0,256,64,0,0,0,0,0,256,0,0,0.125f,0,0};
    auto f=static_cast<float *>(mem);
    coli_sycl_attn a{f,f+4096,f+6144,1,f+8192,nullptr,p,2,0,nullptr,0,0,nullptr};
    auto probe=[&] { check(!submit_attention(q,a,loss,[]{}),"post-mark submission"); };
    q.memset(mem,0,65536);
    q.memset(a.o,0xff,4096*sizeof(float)).wait_and_throw();
    auto t=std::make_shared<Trace>();
    t->log=std::fopen(path,"wx");
    check(t->log,"new trace required");
    t->owner=mode=="--owner";
    t->close_first=mode=="--close";
    trace=t.get();
    std::promise<void> arrived,gate;
    auto ready=arrived.get_future();
    auto open=gate.get_future().share();
    q.submit([&](sycl::handler &h) {
        h.host_task([t,open,&arrived] {
            arrived.set_value();
            open.wait();
            t->gate_done=true;
        });
    });
    ready.wait();
    std::thread caller, follower;
    if (!t->owner) {
        caller=std::thread([&] {
            if (chain) check(dispatch(a) && !executions,"chain decline");
            else probe();
        });
        t->pinned.get_future().wait();
    }
    auto close=[&] { coli_sycl_close(); t->record("closed"); };
    auto release=[&] { coli_sycl_dnnl_release(q); t->record("released"); };
    std::thread leader([&] { if (t->owner || t->close_first) close(); else release(); });
    if (!t->owner) {
        t->blocked.get_future().wait();
        follower=std::thread([&] { if (t->close_first) release(); else close(); });
        t->follower.get_future().wait();
        t->resume.set_value();
        caller.join();
    }
    t->waiting.get_future().wait();
    if (t->owner) {
        bool answered=false;
        std::thread host([&] {
            answered=coli_sycl_owner(q)==loss && coli_sycl_open(&ordinal,1);
            t->record("owner and open answered");
            t->answered.set_value();
        });
        if (t->answered.get_future().wait_for(std::chrono::seconds(5))!=std::future_status::ready)
        {
            gate.set_value();
            host.join();
            leader.join();
            finish("owner/open watchdog");
        }
        host.join();
        check(answered,"owner/open");
    }
    check(!destroyed && !t->waited,"reaped behind gate");
    gate.set_value();
    leader.join();
    if (follower.joinable()) follower.join();
    check(!t->premature,"reclaim before drain");
    trace=nullptr;
    check(!coli_sycl_is_open(ordinal) && t->waited && charged==0 && destroyed==compiles && engines==1 && streams==1 &&
          t->freed.size()==usm::blocks.size(),"incomplete reclamation");
    for (auto block : usm::blocks)
        check(std::count(t->freed.begin(),t->freed.end(),block.first)==1,"free count");
    probe();
    if (chain && !t->owner) {
        std::vector<float> out(4096);
        q.memcpy(out.data(),a.o,out.size()*sizeof(float)).wait_and_throw();
        for (auto v : out) check(v==0,"fallback result");
    }
    check(!std::fclose(t->log),"trace write");
    finish(nullptr);
}

// These observers use only counters with static storage and a deliberately
// retained queue. Never call oneDNN destruction in the owning-static mutant.
static sycl::queue *saved;
static bool late_seen;
static bool intact() { return !destroyed && !engines && !streams && charged>0; }
static void early() {
    in_observer=true;
    check(late_seen && exiting && !coli_sycl_dnnl_attn_on(),"exit ordering");
    coli_sycl_dnnl_release(*saved);
    check(intact() && !waits,"destruction at exit");
    std::puts("PASS sycl-attn");
    in_observer=false;
}
static void late() {
    in_observer=true;
    check(!exiting && intact(),"early destruction");
    late_seen=true;
    // A later handler is outside the entry contract. Limit this probe to
    // an already lost device, on which a release must always retain.
    if (fault=="--late") coli_sycl_dnnl_release(*saved);
    in_observer=false;
}
static int fault_test(Word mode) {
    int ordinal=0;
    check(coli_sycl_open(&ordinal,1),"fault profile");
    saved=new sycl::queue(coli_sycl_queue(ordinal));
    auto &q=*saved;
    auto loss=coli_sycl_owner(q);
    check(bool(loss),"fault owner");
    if (mode=="--exit" || mode=="--late") {
        check(!std::atexit(early),"early observer");
        if (chain) check(!std::atexit(coli_cuda_shutdown) && !std::atexit(cc_shutdown),"shutdown registration");
        trial(q,loss,1,false);
        fault=mode;
        if (mode=="--late") loss->cancel();
        check(!std::atexit(late),"late observer");
        observing=true;
        return 0; // Run the real termination sequence.
    }
    fail_registration=mode=="--registration";
    if (!fail_registration) trial(q,loss,1,false);
    fault=mode;
    injected=loss;
    auto mem=static_cast<float *>(sycl::aligned_alloc_device(256,65536,q));
    check(mem,"probe storage");
    CcAttn p{16,4,2,64,16,32,0,256,64,0,0,0,0,0,256,0,0,0.125f,0,0};
    coli_sycl_attn a{mem,mem+4096,mem+6144,1,mem+8192,nullptr,p,2,0,nullptr,0,0,nullptr};
    q.memset(mem,0,65536).wait_and_throw();
    auto probe=[&] {
        if (chain) {
            if (mode=="--registration") {
                q.memset(a.o,0xff,4096*sizeof(float));
                check(dispatch(a) && !executions && !compiles,"chain registration fallback");
                std::vector<float> out(4096);
                q.memcpy(out.data(),a.o,out.size()*sizeof(float)).wait_and_throw();
                for (auto v : out) check(v==0,"registration fallback result");
            } else check(!dispatch(a) && cc_lost(),"chain lost retry");
            return;
        }
        try { check(!submit_attention(q,a,loss,[]{}),"unsafe retry"); }
        catch (const std::exception &) { check(loss->lost(),"unexpected exception"); }
    };
    if (fail_registration) {
        probe();
        fail_registration=false;
        probe();
        check(!executions && !compiles && !charged && !loss->lost(),"registration retry");
        finish(nullptr);
    }
    if (mode=="--loss") probe();
    if (mode=="--commit") trial(q,loss,-1,true);
    auto held=charged.load();
    coli_sycl_dnnl_release(q);
    check(loss->lost() && waits==int(mode=="--throw" || mode=="--async"),"failed drain");
    probe();
    coli_sycl_dnnl_release(q);
    check(intact() && held==charged && executions==1+(mode=="--commit"),"loss retention");
    finish(nullptr);
}

static void shutdown_test(Word mode) {
    int ordinal=0;
    auto q=coli_sycl_queue(ordinal);
    trial(q,coli_sycl_owner(q),1,false);
    Trace state;
    state.gate_done=true;
    state.owner=true;
    state.log=stderr;
    trace=&state;
    if (mode=="--select") {
        reject_open=true;
        check(!coli_cuda_init(&ordinal,1) && !reject_open,"selection fault");
    } else if (mode=="--shutdown") cc_shutdown();
    else coli_cuda_shutdown();
    check(state.waited && state.freed.size()==3 && charged==0 && destroyed==1 && engines==1 && streams==1 &&
          bool(coli_sycl_is_open(ordinal))==(mode=="--shutdown"),"shutdown drain");
    finish(nullptr);
}
int main(int argc, char **argv) try {
    auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    int count=1, ids[]={0,1,2,3};
    // Exercise the same native and fused boundaries with multiple open
    // devices. The chain and its KV mirror live on the first selected card.
    if (argc==5 && Word(argv[1])=="--chain" && Word(argv[2])=="--devices") {
        count=Word(argv[3])=="2" ? 2 : Word(argv[3])=="4" ? 4 : 0;
        check(count && coli_sycl_dnnl_attn_on(),"enable oneDNN and select 2 or 4 GPUs");
    }
    check(devices.size()==size_t(count),"unexpected visible GPU count");
    if (argc>=3 && Word(argv[1])=="--chain") {
        chain=true;
        --argc; ++argv;
        int ordinal=0;
        Word mode=argv[1];
        check((mode=="--select" ? coli_sycl_open(&ordinal,1) : coli_cuda_init(ids,count)) &&
              cc_init(ordinal),"chain init");
        if (mode=="--shutdown" || mode=="--backend" || mode=="--select") shutdown_test(mode);
        if ((mode=="--short" && argc==3) || count>1) {
            auto &q=coli_sycl_queue(ordinal);
            auto loss=coli_sycl_owner(q);
            FILE *rows=std::fopen(argv[argc-1],"wx");
            check(rows,"new row log required");
            trial(q,loss,1,false,rows,23,0,64,4,0,true);
            trial(q,loss,-1,false,rows,2047,0,64,4,0,true);
            trial(q,loss,1,false,rows,2048,0);
            trial(q,loss,-1,false,rows,23,4096);
            check(!std::fclose(rows) && executions==2 && !cc_lost(),"prompt dispatch");
            finish(nullptr);
        }
        if (mode=="--parallel") {
            auto &a=coli_sycl_queue(ordinal);
            auto copy=a;
            auto loss=coli_sycl_owner(a);
            pair_test(a,a,loss,false);
            pair_test(a,copy,loss,false);
            pair_test(a,coli_sycl_copy_queue(ordinal),loss,true);
            check(compiles==2 && usm::blocks.size()==6 && !cc_lost(),"chain queue state count");
            finish(nullptr);
        }
    }
    if (argc==2) for (Word f : {"--exit","--late","--registration","--throw","--async","--loss","--commit"})
        if (f==argv[1]) return fault_test(f);
    if (argc==3 && (Word(argv[1])=="--release" || Word(argv[1])=="--close" || Word(argv[1])=="--owner"))
        release_test(argv[1],argv[2]);
    auto loss = std::make_shared<coli_sycl_host_sync>();
    sycl::queue q(devices[0],[loss](sycl::exception_list l) { if (l.size()) loss->cancel(); },
                  sycl::property::queue::in_order{});
    if (argc==2 && Word(argv[1])=="--parallel") {
        auto copy=q;
        sycl::queue other(q.get_context(),devices[0],[loss](sycl::exception_list l) {
            if (l.size()) loss->cancel();
        },sycl::property::queue::in_order{});
        pair_test(q,q,loss,false);
        pair_test(q,copy,loss,false);
        pair_test(q,other,loss,true);
        check(compiles==2 && usm::blocks.size()==6 && !loss->lost(),"queue state count");
        finish(nullptr);
    }
    if (argc==3 && Word(argv[1])=="--memory") memory_test(q,loss,argv[2]);
    if (argc==2 && Word(argv[1])=="--cache") {
        int sign=-1;
        auto run = [&](int prefix, int count, int capacity=64) {
            sign=-sign;
            trial(q,loss,sign,false,nullptr,16,prefix,64,4,capacity);
            check(compiles==count,"compile count or LRU");
            check(!destroyed,"early partition destruction");
        };
        // Same cap, only prefix changes. Touch 0, evict 1, then reload 1.
        for (int i=0;i<16;++i) run(i,i+1);
        run(0,16); run(16,17); run(0,17); run(1,18);
        run(1,19,80); run(1,19,80);
        check(executions==22,"cache executions");
        finish(nullptr);
    }
    if (argc==3 && Word(argv[1])=="--grid") {
        FILE *rows=std::fopen(argv[2],"wx");
        check(rows,"new row log required");
        std::fputs("S,prefix,hd,G,sign,row,max_abs\n",rows);
        for (int S : {16,17,31,32,33,48,64,128,1000})
            for (int prefix : {0,37,4096}) for (int D : {64,128,256})
                for (int G : {1,4,8}) for (int sign : {1,-1})
                    trial(q,loss,sign,false,rows,S,prefix,D,G);
        check(!std::fclose(rows) && executions==486,"incomplete grid");
        finish(nullptr);
    }
    check(argc==1,"usage: [--grid new.csv | --cache | --memory new.log | --parallel]");
    trial(q,loss,1,false);
    trial(q,loss,-1,false);
    trial(q,loss,1,true);
    finish(nullptr);
} catch (const std::exception &e) { finish(e.what()); }
  catch (...) { finish("unknown exception"); }
