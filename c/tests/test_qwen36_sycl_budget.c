/* Host-only. Record arena sizes without allocating GPU-sized buffers or accessing slots. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include "../compat.h"
#define coli_cuda_mem_info original_fake_mem_info
#define coli_cuda_pipe_alloc unused_pipe_alloc
#include "qwen36_fake_cuda.h"
#undef coli_cuda_pipe_alloc
/* This fixture models independent devices. A distributed KV allocation
 * would invalidate its accounting and must never reach the real backend. */
int coli_cuda_device_at(int index) {
    return index >= 0 && index < fake_ndev ? index : -1;
}
int cc_sycl_kv_devices(void) { return 1; }
struct CcBuf *cc_sycl_kv_buf(size_t bytes, int owner) {
    (void)bytes;
    (void)owner;
    abort();
}
static size_t allocs[4];
static int missing;
void *coli_cuda_pipe_alloc(int d, size_t bytes) {
    if (d < 0 || d >= fake_ndev) abort();
    allocs[d] += bytes;
    return calloc(1, 1);
}
#undef coli_cuda_mem_info
int coli_cuda_mem_info(int device, size_t *freeb, size_t *total) {
    if (device < 0 || device >= fake_ndev) abort();
    *freeb = fake_free_bytes; *total = 24ull << 30;
    return !missing;
}
#include "../qwen36_tier.c"
static int halves(void) { return 1; }
static Model model(void) {
    static uint8_t attn[40] = {0};
    for (int i = 3; i < 40; i += 4) attn[i] = 1;
    Model m = {0};
    m.c = (Cfg){.is_attn=attn,.n_layers=40,.hidden=2048,.vocab=248320,.q_heads=16,.kv_heads=2,
        .head_dim=256,.q_head_dim=512,.k_head_dim=256,.dn_vheads=32,.dn_vdim=128,
        .dn_conv_dim=8192,.n_experts=256,.topk=8,.inter=512,.shared_inter=512};
    fake_chain_table.size = sizeof fake_chain_table;
    fake_chain_table.kvh = halves;
    g_q36_kv16 = 1;

    return m;
}
static int budget(int devices, const char *ctx, int chunk) {
    Model m = model();
    fake_ndev = devices;
    memset(allocs, 0, sizeof allocs);
    char rows[16];
    snprintf(rows, sizeof rows, "%d", chunk);
    setenv("COLI_CUDA_CHAIN_ROWS", rows, 1);
    setenv("COLI_KV_PLAN", "1", 1);
    setenv("COLI_CUDA_KV16", "1", 1);
    setenv("Q36_MAXT",ctx,1); setenv("COLI_CUDA","1",1); setenv("COLI_CUDA_EXPERT_ARENA","1",1);
    setenv("COLI_GPUS",fake_ndev==1?"0":fake_ndev==2?"0,1":"0,1,2,3",1);
    setenv("COLI_PLACE","auto",1); setenv("QT_NO_WARMSTART","1",1); setenv("CUDA_EXPERT_GB","auto",1);
    setenv("HEAT_FILE", "", 1);
    const size_t mib=1ull<<20, initial=(234ull<<30)/10;
    fake_free_bytes = initial;
    m.max_t = m.kv_cap = qwen36_max_ctx();
    size_t mirror = q36cc_mirror_bytes(&m, m.kv_cap);
    qt_reserve(353*mib/10);
    qt_reserve_mirror(mirror,q36cc_mirror_bytes(&m,8192));
    q36cc_places_plan_at_tier(&m);
    if (!qt_init(40,256,2048,512,256,8,64,1) || G.ndev!=fake_ndev || !G_arena_on || !allocs[0]) return 0;


    /* Count independently from the intercepted allocation. The slot holds three
     * packed INT4 projections and their group-of-64 FP32 scales. */
    const size_t slot = 3u * 2048 * 512 / 2 + 3u * 2048 * 512 / 64 * 4;
    const size_t fixed = 18285*mib/10 + 353*mib/10 + (1ull<<30);
    const size_t kv = (size_t)atoi(ctx) * 20480;
    const int expected_rows = chunk ? chunk : (atoi(ctx) == 1010000 ? 1024 : 4096);
    const size_t prompt = (size_t)expected_rows * 292740;
    const size_t available = initial - fixed - kv;
    if (available < 2 * prompt + 640 * mib) return 0;
    size_t slots = (available - 2 * prompt - 640 * mib) / slot;
    if (slots > 10240u/devices) slots = 10240u/devices;
    int ok = allocs[0] == slots * slot;
    size_t other_slots = (initial - (1ull<<30) - 353*mib/10 - kv) / slot;
    if (other_slots > 10240u/devices) other_slots = 10240u/devices;
    for (int i = 1; i < devices; ++i) ok &= allocs[i] == other_slots * slot;
    if (atoi(ctx) == 262144 && !chunk) ok &= slots <= 7720;
    /* Leave 205 MiB for other setup allocations in the simulation. */
    fake_free_bytes = initial - G_trunk_bytes[0] - allocs[0] - G_reserve - 205*mib;
    CcBuf *keys[40] = {0}, *values[40] = {0};
    Q36CChain ch = {.dm_fmt=4, .kc=keys, .vc=values};
    ok &= q36cc_admit_chunk(&ch, &m, 8448, 1) == expected_rows;
    qt_shutdown();
    return ok;
}
static int attempts;
static CcBuf *unexpected(size_t bytes, int kind) { ++attempts; return NULL; }

static int admission(void) {
    Model m = model();
    CcBuf *keys[40] = {0}, *values[40] = {0};
    Q36CChain ch = {.ok=1, .dm_fmt=4, .kc=keys, .vc=values, .device_profile=Q36_GPU_BATTLEMAGE};
    m.cchain = &ch;
    m.max_t = m.kv_cap = 262144;
    setenv("Q36_MAXT", "262144", 1);
    setenv("COLI_SYCL_DNNL_ATTN", "1", 1);
    setenv("COLI_CUDA_CHAIN_ROWS", "4096", 1);
    const size_t row = 292740, kv = 5ull << 30, output = 4 * (248320 + 2048);
    const size_t fixed = kv + (768ull << 20) + output;
    fake_free_bytes = 25ull << 30;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1)) return 0;
    fake_free_bytes = fixed + 4096 * row;
    missing = 1;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1)) return 0;
    missing = 0;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1) != 4096) return 0;
    fake_free_bytes--;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1) != 2048) return 0;
    fake_free_bytes = fixed + 256 * row;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1) != 256) return 0;
    if (q36cc_admit_chunk(&ch, &m, 8448, 2)) return 0;
    fake_free_bytes--;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1)) return 0;
    fake_free_bytes = (58ull << 30) / 10;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1)) return 0;
    g_cuda_chain = 1;
    fake_chain_table.buf = unexpected;
    int rows_only = -1;
    q36cc_warm_buffers(&m);
    if (q36cc_forward(&m, NULL, 8448, 0, NULL, 0, 1, NULL, &rows_only) ||
        rows_only || attempts || fake_chain_frames || fake_chain_ops) return 0;
    fake_free_bytes = 0;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1)) return 0;
    ch.cap = 262144;
    fake_free_bytes = fixed - kv + 1024 * row;
    if (q36cc_admit_chunk(&ch, &m, 8448, 1) != 1024) return 0;
    ch.rows = 1024;
    fake_free_bytes = 0;
    return q36cc_admit_chunk(&ch, &m, 1, 1) > 0;
}

static int split_policy(void) {
    unsetenv("COLI_CUDA_CHAIN_SPLIT");
    unsetenv("COLI_SYCL_CHAIN_SPLIT");
    setenv("COLI_CUDA_CHAIN", "1", 1);
    setenv("COLI_CUDA_CHAIN_MOE", "1", 1);
    if (q36cc_split_wanted()) return 0;
    setenv("COLI_SYCL_CHAIN_SPLIT", "1", 1);
    coli_env_sycl_aliases();
    if (!q36cc_split_wanted()) return 0;
    setenv("COLI_CUDA_CHAIN", "0", 1);
    if (q36cc_split_wanted()) return 0;
    setenv("COLI_CUDA_CHAIN", "1", 1);
    unsetenv("COLI_SYCL_CHAIN_SPLIT");
    const char *off[] = {"0", "", "1x"};
    for (int i = 0; i < 3; ++i) {
        setenv("COLI_CUDA_CHAIN_SPLIT", off[i], 1);
        if (q36cc_split_wanted()) return 0;
    }
    unsetenv("COLI_CUDA_CHAIN_SPLIT");
    return 1;
}

/* A split expert tier can still have the entire vocabulary on one card.
 * With a split head, step_ex must allocate logits for both halves instead. */
static int greedy_head_policy(void) {
    Model m = model();
    CcBuf pick = {0};
    ColiCudaTensor half = {0};
    Q36CChain ch = {.ok=1, .split=1, .gpick=&pick};
    int ids[3], saved = g_cuda_chain;
    m.cchain = &ch;
    m.greedy_out = ids;
    setenv("Q36_GREEDY_CARD", "1", 1);
    g_cuda_chain = 1;
    int ok = q36cc_greedy_ok(&m, 1, 1) && q36cc_greedy_ok(&m, 3, 3);
    ch.t_lm1 = &half;
    ok = ok && !q36cc_greedy_ok(&m, 1, 1) && !q36cc_greedy_ok(&m, 3, 3);
    g_cuda_chain = saved;

    unsetenv("Q36_SYCL_HEAD_SPLIT");
    ok = ok && q36cc_head_split_wanted();
    setenv("Q36_SYCL_HEAD_SPLIT", "0", 1);
    ok = ok && !q36cc_head_split_wanted();
    setenv("Q36_SYCL_HEAD_SPLIT", "1", 1);
    ok = ok && q36cc_head_split_wanted();
    unsetenv("Q36_SYCL_HEAD_SPLIT");

    /* Unequal halves, winners on each card, then a tie across cards. */
    const float left[]  = {1, 9,  3, 2,  -1, 0};
    const float right[] = {7, 2, 1,  1, 2, 8,  0, -2, -3};
    const float whole[] = {1, 9, 7, 2, 1,  3, 2, 1, 2, 8,  -1, 0, 0, -2, -3};
    const int expected[] = {1, 4, 1};
    float joined[15];
    q36cc_join_head(joined, 3, 5, 2, left, right);
    if (memcmp(joined, whole, sizeof(whole))) return 0;
    /* Compare the split host result to the fake backend's whole-head picker. */
    const int ops0 = fake_chain_ops, picks0 = fake_pick_rows;
    if (!cc_init(0)) return 0;
    CcBuf *full = cc_buf(sizeof(whole), CC_DEV);
    CcBuf *picks = cc_buf(3 * 8, CC_DOWN);
    if (full && picks) {
        memcpy(full->d, whole, sizeof(whole));
        ok = ok && cc_pick_rows(full, 0, picks, 5, 3);
        for (int i = 0; ok && i < 3; i++)
            ok = argmax_first(joined + 5 * i, 5) == expected[i] &&
                 ((const int *)cc_ptr(picks))[2 * i] == expected[i];
    } else ok = 0;
    cc_free(full);
    cc_free(picks);
    cc_shutdown();
    ok = ok && fake_chain_ops == ops0 + 1 && fake_pick_rows == picks0 + 3;
    /* The admission test independently checks that it submitted no work. */
    fake_chain_ops = ops0;
    fake_pick_rows = picks0;
    return ok;
}

int main(void) {
    if (!greedy_head_policy()) {
        puts("FAIL qwen36_sycl_budget: greedy selection with a split vocabulary");
        return 1;
    }
    if (!split_policy()) {
        puts("FAIL qwen36_sycl_budget: SYCL split default or opt-in");
        return 1;
    }
    setenv("COLI_SYCL_DNNL_ATTN", "1", 1);
    qt_trunk_offer("lmhead", 0, (18285ull << 20) / 10);   /* one model across tier restarts */
    for (int n=1; n<=4; n*=2) {
        if (!budget(n,"40000",0) || !budget(n,"131072",0) ||
            !budget(n,"262144",0) || !budget(n,"262144",1024)) {
            printf("FAIL qwen36_sycl_budget: device count %d\n", n);
            return 1;
        }
    }
    if (!admission()) {
        puts("FAIL qwen36_sycl_budget: buffer admission");
        return 1;
    }
    Model m = model();
    fake_free_bytes = 24ull << 30;
    g_q36_limit = q36_cli_limit("4");
    q36_yarn_init();
    for (int n = 1; n <= 4; n *= 2) {
        if (!budget(n,"294912",0) || !budget(n,"524288",0) || !budget(n,"1010000",0)) {
            printf("FAIL qwen36_sycl_budget: YaRN slots or rows on %d devices\n", n);
            return 1;
        }
    }
    for (int plan = 0; plan <= 1; ++plan) {
        setenv("COLI_KV_PLAN", plan ? "1" : "0", 1);
        if (q36cc_mirror_bytes(&m, 1010000) != 1010000ull * 10 * 2 * 2 * 256 * 2) {
            puts("FAIL qwen36_sycl_budget: clipped YaRN reservation");
            return 1;
        }
    }
    Q36CChain ch = {.ok=1, .dm_fmt=4, .device_profile=Q36_GPU_BATTLEMAGE};
    m.max_t = m.kv_cap = 1010000;
    setenv("COLI_KV_PLAN", "0", 1);
    if (q36cc_admit_chunk(&ch, &m, 4096, 1)) {
        puts("FAIL qwen36_sycl_budget: YaRN bypassed admission");
        return 1;
    }
    puts("PASS qwen36_sycl_budget");
    return 0;
}
