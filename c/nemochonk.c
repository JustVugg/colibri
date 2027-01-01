/* nemochonk.c: Mistral's NemoChonk (Mistral 5 Nano: GDP mixers, sparse MQA, a three-stream wide residual,
 * 512 MXFP4 experts behind a latent projection) on the CPU, from the int4g64 snapshot of
 * tools/convert_nemochonk_int4.py. Reference: the formulas of Mistral's vLLM model (mistral_large5/nvidia),
 * the same ones a step at a time.
 *
 *   ./nemochonk --model DIR --prompt "text" [-n 16] [--top 5] [--ids 1,2,3]
 *
 * The weights are the snapshot's files mapped (the page cache holds them): int4g64 matrices through
 * matmul_i4_grouped, the output head int8 by rows through matmul_q, the experts MXFP4 through matmul_mxfp4,
 * the small tensors (router, gates, norms, conv taps) widened to f32 at load. The GDP state and every sum
 * in f32. The sparse attention's lightning indexer picks a query's 2048 keys once the context holds more. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "compat.h"
#include "json.h"
#define ST_GGUF   /* a gguf_import folder reads as the snapshot (st_gguf.h, its "nemochonk" names) */
#include "st.h"
#include "quant.h"
#include "tok.h"
#include "serve_codec.h"
#include "serve_poll.h"
#include "coli_env.h"

#include "nemochonk.h"
#include "mistral_vision.h"   /* the Pixtral tower, NemoChonk's as Mistral Large 4's: the converter's mmproj.gguf */
#ifdef NC_GPU_DLL
/* the GPU path from a library loaded at start (nemochonk.h's NcGpu): on Windows nemochonk_cuda.dll beside the program
 * (CUDA_DLL=1, make nemochonk-cuda-dll) or nemochonk_hip.dll (HIP_DLL=1, make nemochonk-hip-dll), one name a build,
 * libnemochonk_gpu.so on Linux; NC_GPU_LIB names another. Not there: the CPU */
#ifdef _WIN32
#include <windows.h>
#ifdef COLI_HIP_DLL
#define NC_GPU_LIBNAME "nemochonk_hip.dll"
#define NC_GPU_NEEDS "the HIP runtime it links, amdhip64_7.dll, on PATH or in COLI_HIP_RUNTIME_DIR"
#else
#define NC_GPU_LIBNAME "nemochonk_cuda.dll"
#define NC_GPU_NEEDS "the CUDA runtime it links, cudart64_12.dll, goes beside it, with an NVIDIA driver for CUDA 12"
#endif
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <mach-o/dyld.h>
#define NC_GPU_LIBNAME "libnemochonk_metal.dylib"   /* nemochonk_metal.m: the decode on an Apple GPU */
#else
#include <dlfcn.h>
#include <unistd.h>
#define NC_GPU_LIBNAME "libnemochonk_gpu.so"
#endif
static NcGpu g_gpu;
static char g_gpu_path[4096];   /* the library's, as loaded */
static int nc_gpu_load(void) {
    char path[4096] = "";
    const char *env = getenv("NC_GPU_LIB");
    if (env && *env) snprintf(path, sizeof path, "%s", env);
    else {   /* beside the program */
#ifdef _WIN32
        DWORD n = GetModuleFileNameA(NULL, path, sizeof path);
        if (n == 0 || n >= sizeof path) path[0] = 0;
#elif defined(__APPLE__)
        uint32_t n = sizeof path;
        if (_NSGetExecutablePath(path, &n)) path[0] = 0;
#else
        ssize_t n = readlink("/proc/self/exe", path, sizeof path - 1);
        path[n > 0 ? n : 0] = 0;
#endif
        char *cut = strrchr(path, '/'), *cut2 = strrchr(path, '\\');
        if (!cut || (cut2 && cut2 > cut)) cut = cut2;
        if (cut) cut[1] = 0; else path[0] = 0;
        strncat(path, NC_GPU_LIBNAME, sizeof path - strlen(path) - 1);
    }
#ifdef _WIN32
#ifdef COLI_HIP_DLL
    {   /* the HIP runtime from COLI_HIP_RUNTIME_DIR first, by its exact path (backend_loader.c's contract): the library
         * then binds that one, not whichever amdhip64_7.dll PATH finds */
        const char *rd = getenv("COLI_HIP_RUNTIME_DIR");
        if (rd && *rd) {
            char rp[4096]; snprintf(rp, sizeof rp, "%s\\amdhip64_7.dll", rd);
            if (!LoadLibraryExA(rp, NULL, LOAD_WITH_ALTERED_SEARCH_PATH)) fprintf(stderr, "nemochonk: no HIP runtime at %s\n", rp);
        }
    }
#endif
    HMODULE h = LoadLibraryA(path);
    const unsigned long why = h ? 0 : (unsigned long)GetLastError();
    if (!h && GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) {   /* there, but a library it links is not */
        fprintf(stderr, "nemochonk: %s is there but did not load (Windows error %lu): %s\n", path, why, NC_GPU_NEEDS);
        return 0;
    }
    nc_gpu_open_fn open = h ? (nc_gpu_open_fn)(void (*)(void))GetProcAddress(h, "nc_gpu_open") : NULL;
#else
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    nc_gpu_open_fn open = h ? (nc_gpu_open_fn)dlsym(h, "nc_gpu_open") : NULL;
#endif
    const NcHost host = {nc_cpu_expert, nc_cpu_expert_rows, nc_cpu_expert_mx, nc_cpu_experts};
    if (!open || !open(NC_GPU_ABI, &host, &g_gpu)) {
        fprintf(stderr, "nemochonk: no GPU library at %s%s\n", path, h ? " (not this engine's)" : "");
        return 0;
    }
    fprintf(stderr, "nemochonk: the GPU path from %s\n", path); memcpy(g_gpu_path, path, sizeof path);
    return 1;
}
#define nc_cuda_init(...) g_gpu.init(__VA_ARGS__)
#define nc_cuda_forward(...) g_gpu.forward(__VA_ARGS__)
#define nc_cuda_stats(...) g_gpu.stats(__VA_ARGS__)
#define nc_cuda_forward_t(...) g_gpu.forward_t(__VA_ARGS__)
#define nc_cuda_keep(...) g_gpu.keep(__VA_ARGS__)
#define nc_cuda_mtp(...) g_gpu.mtp(__VA_ARGS__)
#define nc_cuda_state(...) g_gpu.state(__VA_ARGS__)
#define nc_cuda_prefill(...) g_gpu.prefill(__VA_ARGS__)
#define nc_cuda_warm(...) g_gpu.warm(__VA_ARGS__)
#define nc_cuda_save_usage(...) g_gpu.save_usage(__VA_ARGS__)
#define nc_cuda_vis_mm(...) g_gpu.vis_mm(__VA_ARGS__)
#define nc_cuda_vis_attn g_gpu.vis_attn
#define nc_cuda_vis_free(...) g_gpu.vis_free(__VA_ARGS__)
#define nc_cuda_cache(...) g_gpu.cache(__VA_ARGS__)
#define nc_cuda_cache_copy(...) g_gpu.cache_copy(__VA_ARGS__)
#endif

static NcModel M;
static shards g_S;
static uint8_t **g_base;   /* the shard files mapped, by st_fidx */
static int g_gg;           /* the model a GGUF (gguf_import's folder): its blocks by index, its matrices in ggml types */

static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "nemochonk: out of memory (%zu)\n", n); exit(1); } return p; }
static void *xz(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { fprintf(stderr, "nemochonk: out of memory (%zu)\n", n); exit(1); } return p; }

static const void *tp(const char *name, st_tensor **out) {
    st_tensor *t = st_find(&g_S, name);
    if (!t) { fprintf(stderr, "nemochonk: missing tensor %s\n", name); exit(1); }
    if (out) *out = t;
    return g_base[st_fidx(&g_S, t->fd)] + t->off;
}
static float *vec(const char *name) {   /* a small tensor widened to f32 */
    st_tensor *t; const void *p = tp(name, &t);
    float *f = xm((size_t)t->numel * 4);
    for (int64_t i = 0; i < t->numel; i++)
        f[i] = t->dtype == 0 ? bf16_to_f32(((const uint16_t *)p)[i]) : t->dtype == 2 ? ((const float *)p)[i] : f16_to_f32(((const uint16_t *)p)[i]);
    return f;
}
static float *vecf(const char *fmt, int i) { char n[256]; snprintf(n, sizeof n, fmt, i); return vec(n); }
static void logit3(const char *fmt, int i, float *o, int kind) {   /* kind 0 sigmoid, 1 2*sigmoid, 2 retention */
    float *v = vecf(fmt, i);
    if (g_gg) {   /* a GGUF has them computed: the read and write weights, the retention as hc_*_mix's diagonal */
        char n[256]; snprintf(n, sizeof n, fmt, i); st_tensor *t = st_find(&g_S, n);
        for (int s = 0; s < NS; s++) o[s] = kind == 2 && t->numel == NS * NS ? v[s * NS + s] : v[s];
        free(v); return;
    }
    for (int s = 0; s < NS; s++) {
        float sg = 1.f / (1.f + expf(-v[s]));
        o[s] = kind == 0 ? sg : kind == 1 ? 2.f * sg : 1.f - M.maxf * (1.f / (1.f + expf(v[s])));
    }
    free(v);
}
static Mat mat(const char *fmt, int i) {
    char n[256], qn[264]; snprintf(n, sizeof n, fmt, i); snprintf(qn, sizeof qn, "%s.qs", n);
    Mat m = {0}; st_tensor *t; const void *p = tp(n, &t);
    if (t->dtype >= ST_GGML_BASE) {   /* a GGUF's quantized rows, read where the file has them */
        m.kind = NC_GGML + (t->dtype - ST_GGML_BASE); m.q = p; m.O = (int)t->shape[0]; m.I = (int)t->shape[1];
    } else if (st_has(&g_S, qn)) {
        m.q = p; m.s = tp(qn, NULL); m.O = (int)t->shape[0];
        if (t->dtype == 3 && !strstr(n, "output.")) { m.kind = 4; m.I = (int)t->shape[1] * 2; }
        else { m.kind = 8; m.I = (int)t->shape[1]; }
    } else { m.kind = 32; m.O = (int)t->shape[0]; m.I = (int)t->shape[1]; m.f = vec(n); if (t->dtype == 0) m.bf = p; }
    return m;
}
/* a GGUF's GDP rows key-major ((j H + h) d + c, j of the nh Householder keys, h of the H heads) into the snapshot's
 * head-major order ((h nh + j) d + c): k's (d = dk), v's (d = dv) and beta's (d = 1) rows, their convolution's channels too */
static int nc_gg_src(int r, int H, int nh, int d) { const int c = r % d, hj = r / d, h = hj / nh, j = hj % nh; return (j * H + h) * d + c; }
static void nc_gg_perm(Mat *m, int H, int nh, int d) {
    if (m->O != H * nh * d) { fprintf(stderr, "nemochonk: a GDP matrix of %d rows, not %d x %d x %d\n", m->O, H, nh, d); exit(1); }
    if (m->kind >= NC_GGML) {
        const int64_t rb = gq_row_bytes(m->kind - NC_GGML, m->I);
        uint8_t *q = xm((size_t)rb * m->O);
        for (int r = 0; r < m->O; r++) memcpy(q + (size_t)r * rb, m->q + (size_t)nc_gg_src(r, H, nh, d) * rb, (size_t)rb);
        m->q = q;
    } else if (m->kind == 32) {
        float *f = xm((size_t)m->O * m->I * 4);
        for (int r = 0; r < m->O; r++) memcpy(f + (size_t)r * m->I, m->f + (size_t)nc_gg_src(r, H, nh, d) * m->I, (size_t)m->I * 4);
        free(m->f); m->f = f; m->bf = NULL;
    } else { fprintf(stderr, "nemochonk: a GGUF's GDP matrix of kind %d\n", m->kind); exit(1); }
}
static float *nc_gg_perm_taps(const float *t, int H, int nh, int d) {   /* the convolution's channels, four taps each */
    const int C = H * nh * d; float *o = xm((size_t)C * 16);
    for (int r = 0; r < C; r++) memcpy(o + (size_t)r * 4, t + (size_t)nc_gg_src(r, H, nh, d) * 4, 16);
    return o;
}
static void mm(float *y, const float *x, const Mat *m) {
    if (m->kind >= NC_GGML) { if (gq_matmul(y, x, m->q, m->kind - NC_GGML, 1, m->I, m->O)) { fprintf(stderr, "nemochonk: ggml type %d\n", m->kind - NC_GGML); exit(1); } }
    else if (m->kind == 4) matmul_i4_grouped(y, x, m->q, m->s, 1, m->I, m->O, 64);
    else if (m->kind == 8) matmul_q(y, x, (const int8_t *)m->q, m->s, 1, m->I, m->O);
    else matmul(y, x, m->f, 1, m->I, m->O);
}

/* an expert's matrix: MXFP4 with its scales (the snapshot's), or a GGUF's ggml rows of type t */
static void nc_ex_mm(float *y, const float *x, const uint8_t *w, const uint8_t *s, int t, int S, int I, int O) {
    if (!s) { if (gq_matmul(y, x, w, t, S, I, O)) { fprintf(stderr, "nemochonk: expert ggml type %d\n", t); exit(1); } }
    else matmul_mxfp4(y, x, w, s, S, I, O);
}
/* MXFP4 of n floats (n a multiple of 32): each 32 a UE8M0 scale 2^(e - 127) and e2m1 codes (sign, then the index of
 * 0, 0.5, 1, 1.5, 2, 3, 4, 6), two a byte (the even one low). The scale's exponent is the shared one of the block's
 * largest magnitude (floor(log2(amax)) - 2) or the one above it, whichever leaves the smaller squared error */
static const float NC_E2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static int nc_e2m1_code(float a) {   /* a >= 0 in units of the scale: the nearest magnitude's index, 6 past it */
    return a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
}
static void nc_mx_quant(const float *x, int n, uint8_t *q, uint8_t *sc) {
    for (int b = 0; b < n / 32; b++) {
        const float *v = x + b * 32; float am = 0.f;
        for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
        int best = 0; uint8_t code[32];
        if (am > 0.f) {
            const int e0 = (int)floorf(log2f(am)) - 2; double err[2]; uint8_t cs[2][32];
            for (int k = 0; k < 2; k++) {
                int e = e0 + k; if (e < -127) e = -127; if (e > 127) e = 127;
                const float inv = ldexpf(1.f, -e), s = ldexpf(1.f, e); double er = 0.;
                for (int i = 0; i < 32; i++) {
                    const int c = nc_e2m1_code(fabsf(v[i]) * inv);
                    const float d = (v[i] < 0.f ? -NC_E2M1[c] : NC_E2M1[c]) * s - v[i]; er += (double)d * d;
                    cs[k][i] = (uint8_t)(c | (v[i] < 0.f && c ? 8 : 0));
                }
                err[k] = er;
            }
            best = err[1] < err[0];
            int e = e0 + best; if (e < -127) e = -127; if (e > 127) e = 127;
            sc[b] = (uint8_t)(e + 127); memcpy(code, cs[best], 32);
        } else { sc[b] = 0; memset(code, 0, 32); }
        for (int j = 0; j < 16; j++) q[b * 16 + j] = (uint8_t)(code[2 * j] | (code[2 * j + 1] << 4));
    }
}
static void nc_mx_rows(const uint8_t *w, int t, int O, int I, uint8_t *q, uint8_t *sc) {
    const int64_t rb = gq_row_bytes(t, I); float *row = xm((size_t)I * 4);
    for (int r = 0; r < O; r++) {
        gq_dequant_row(t, w + (size_t)r * rb, row, I);
        nc_mx_quant(row, I, q + (size_t)r * (I / 2), sc + (size_t)r * (I / 32));
    }
    free(row);
}
void nc_cpu_expert_mx(const NcModel *m, const Expert *x, uint8_t *dst) {
    const size_t L = (size_t)m->lat, E = (size_t)m->einter;
    uint8_t *q1 = dst, *s1 = q1 + E * (L / 2), *q2 = s1 + E * (L / 32), *s2 = q2 + L * (E / 2);
    nc_mx_rows(x->w1, x->t1, (int)E, (int)L, q1, s1);
    nc_mx_rows(x->w2, x->t2, (int)L, (int)E, q2, s2);
}
/* A GGUF's matrices in the snapshot's formats, for the card's kernels (nc_cuda_init): int4g64 where the snapshot has it
 * (tools/convert_nemochonk_int4.py's quant_int4_grouped), int8 rows for the output head (quant_int8_rows), from the
 * file's ggml rows or floats. The router, the GDP's gates and the indexer's head weights stay floats, as there */
static float *nc_gg_rowsf(const Mat *m) {
    float *w = xm((size_t)m->O * m->I * 4);
    if (m->kind >= NC_GGML) {
        const int t = m->kind - NC_GGML; const int64_t rb = gq_row_bytes(t, m->I);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < m->O; r++) gq_dequant_row(t, m->q + (size_t)r * rb, w + (size_t)r * m->I, m->I);
    } else memcpy(w, m->f, (size_t)m->O * m->I * 4);
    return w;
}
static void nc_gg_req(Mat *m, int bits) {
    if (!m->O || m->kind == 4 || m->kind == 8 || (m->kind != 32 && m->kind < NC_GGML)) return;
    if (bits == 32) { if (m->kind == 32) return; m->f = nc_gg_rowsf(m); m->kind = 32; m->q = NULL; m->s = NULL; m->bf = NULL; return; }
    float *w = nc_gg_rowsf(m);
    const int O = m->O, I = m->I;
    if (bits == 4) {
        if (I % 64) { fprintf(stderr, "nemochonk: a matrix of %d inputs for int4g64\n", I); exit(1); }
        uint8_t *q = xm((size_t)O * I / 2); float *sc = xm((size_t)O * (I / 64) * 4);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < O; r++)
            for (int g = 0; g < I / 64; g++) {
                const float *x = w + (size_t)r * I + g * 64; float am = 0.f;
                for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(x[i]));
                float s = am / 7.f; if (s < 1e-8f) s = 1e-8f;
                sc[(size_t)r * (I / 64) + g] = s;
                uint8_t *d = q + (size_t)r * (I / 2) + g * 32;
                for (int j = 0; j < 32; j++) {
                    int lo = (int)rintf(x[2 * j] / s), hi = (int)rintf(x[2 * j + 1] / s);
                    lo = lo < -8 ? -8 : lo > 7 ? 7 : lo; hi = hi < -8 ? -8 : hi > 7 ? 7 : hi;
                    d[j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
                }
            }
        m->q = q; m->s = sc; m->kind = 4;
    } else {
        int8_t *q = xm((size_t)O * I); float *sc = xm((size_t)O * 4);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < O; r++) {
            const float *x = w + (size_t)r * I; float am = 0.f;
            for (int i = 0; i < I; i++) am = fmaxf(am, fabsf(x[i]));
            float s = am / 127.f; if (s < 1e-12f) s = 1e-12f;
            sc[r] = s;
            for (int i = 0; i < I; i++) { int v = (int)rintf(x[i] / s); q[(size_t)r * I + i] = (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v); }
        }
        m->q = (const uint8_t *)q; m->s = sc; m->kind = 8;
    }
    m->f = NULL; m->bf = NULL;
    free(w);
}
/* NC_GG_DENSE (0 by default: on an RTX 5090 the decode read them slower than int4g64, 225 against 290 tok/s): the dense matrices of a type the card's integer products read (cuda_bd.cuh's bdi_step)
 * stay as the file has them, read so at each step and made int8 for the prompt's tiles (an IQ3's rows a third smaller
 * than int4g64, the head's half of int8's, and no second rounding); the DSA indexer's keep int4g64 (k_dsa_proj) */
static int nc_gg_keep(const Mat *m) {
    static int on = -1;
#ifdef __APPLE__
    on = 0;   /* (the Metal decode reads int4g64) */
#endif
    if (on < 0) { const char *e = getenv("NC_GG_DENSE"); on = e && atoi(e); }
    if (!on || !m->O || m->kind < NC_GGML) return 0;
    const int t = m->kind - NC_GGML;
    return (t == 6 || t == 7 || t == 8 || (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29) && m->I % 256 == 0;
}
static void nc_gg_for_card(void) {
    if (!g_gg) return;
    for (int bi = 0; bi < M.nb + (M.mtp ? 1 : 0); bi++) {   /* (the MTP head's block too) */
        Block *B = &M.b[bi];
        Mat *q4[] = {&B->wq, &B->wk, &B->wv, &B->wog, &B->wo, &B->iq, &B->ik, &B->w1, &B->w2, &B->down, &B->up, &B->sw1, &B->sw2};
        for (size_t k = 0; k < sizeof q4 / sizeof *q4; k++) if (!(k != 5 && k != 6 && nc_gg_keep(q4[k]))) nc_gg_req(q4[k], 4);
        Mat *f32[] = {&B->wdec, &B->wbeta, &B->gate, &B->iw};
        for (size_t k = 0; k < sizeof f32 / sizeof *f32; k++) nc_gg_req(f32[k], 32);
    }
    if (!nc_gg_keep(&M.out)) nc_gg_req(&M.out, 8);
    if (M.mtp) nc_gg_req(&M.mtp_lin, 4);   /* (the CPU head keeps the file's rows in g_mtp_lin) */
}
static int jint(jval *o, const char *k) { jval *v = json_get(o, k); if (!v || v->t != J_NUM) { fprintf(stderr, "nemochonk: params.json: %s\n", k); exit(1); } return (int)v->num; }
static double jnum(jval *o, const char *k) { jval *v = json_get(o, k); if (!v || v->t != J_NUM) { fprintf(stderr, "nemochonk: params.json: %s\n", k); exit(1); } return v->num; }

static void load(const char *dir) {
    char p[1024]; snprintf(p, sizeof p, "%s/params.json", dir);
    long n; char *txt = tk_read_file(p, &n);
    jval *P = json_parse_checked(txt);
    if (!P) { fprintf(stderr, "nemochonk: %s malformed\n", p); exit(1); }
    M.dim = jint(P, "dim"); M.nh = jint(P, "n_heads"); M.hd = jint(P, "head_dim"); M.vocab = jint(P, "vocab_size");
    M.eps = (float)jnum(P, "norm_eps"); M.clamp = (float)jnum(P, "squared_relu_tanh_clamp_scale");
    { jval *ds = json_get(P, "dsa");   /* the sparse attention: NC_DSA_TOPK sets the keys a query keeps (a test at small contexts), 0 full attention */
      if (ds && ds->t == J_OBJ && json_get(ds, "topk")) { M.dsa_topk = jint(ds, "topk"); M.dsa_nh = jint(ds, "n_heads"); M.dsa_hd = jint(ds, "head_dim"); }
      const char *e = getenv("NC_DSA_TOPK");
      if (e) {   /* a count of keys; 0 full attention. A negative one or no number read keys before the cache (#3578) */
          char *end = NULL; const long v = strtol(e, &end, 10);
          if (end == e || *end || v < 0 || v > INT32_MAX) {
              fprintf(stderr, "nemochonk: NC_DSA_TOPK=%s: the keys a query keeps, a count (0 = full attention)\n", e); exit(2);
          }
          M.dsa_topk = (int)v;
      }
      if (M.dsa_topk < 0) { fprintf(stderr, "nemochonk: the container's dsa.topk is %d, not a count\n", M.dsa_topk); exit(2); } }
    jval *moe = json_get(P, "moe"), *g = json_get(P, "gdp");
    M.topk = jint(moe, "num_experts_per_tok"); M.nexp = jint(moe, "num_experts"); M.rscale = (float)jnum(moe, "routed_scale");
    M.gH = jint(g, "n_qk_heads"); M.gdk = jint(g, "qk_head_dim"); M.gdv = jint(g, "v_head_dim"); M.gnh = jint(g, "num_householder");
    M.maxf = (float)jnum(json_get(json_get(json_get(P, "residual"), "wide_residual"), "retention"), "max_forget");
    const char *pat = json_get(P, "hybrid_layer_pattern")->str;

    st_init(&g_S, dir);
    { char gj[1100]; snprintf(gj, sizeof gj, "%s/gguf.json", dir); FILE *gf = fopen(gj, "rb"); if (gf) { g_gg = 1; fclose(gf); } }
    g_base = xz(sizeof(uint8_t *) * (size_t)g_S.nfd);
    for (int f = 0; f < g_S.nfd; f++) {   /* read only, the files whole (compat.h: a view on Windows) */
        compat_ro_map mp; const void *d;
        if (compat_map_readonly(g_S.fds[f], 0, (size_t)g_S.sizes[f], &mp, &d)) { perror("nemochonk: mapping a shard"); exit(1); }
        g_base[f] = (uint8_t *)d;
    }
    { size_t sb = 0; for (int f = 0; f < g_S.nfd; f++) sb += (size_t)g_S.sizes[f];
      M.advise = nc_advise_pick(sb);
      if (getenv("NC_ADVISE") == NULL && M.advise)
          fprintf(stderr, "nemochonk: the shards (%.1f GB) are more than 85%% of the RAM: missing experts asked of the OS whole (NC_ADVISE=0 off)\n", sb / 1e9); }
    M.b = xz(sizeof(Block) * (strlen(pat) + 1));   /* (+1: the MTP head's block) */
    for (int i = 0; pat[i]; i++) {
        char c = pat[i];
        if (c == 'M' || c == '*') { M.b[M.nb].mixer = c; M.b[M.nb].idx = i; M.nb++; continue; }
        Block *B = &M.b[M.nb - 1]; char nm[128]; snprintf(nm, sizeof nm, "layers.%d.ffn_norm.weight", i);
        B->ffn = c; B->fidx = st_has(&g_S, nm) ? i : B->idx;
    }
    if (g_gg) for (int bi = 0; bi < M.nb; bi++) M.b[bi].idx = M.b[bi].fidx = bi;   /* a GGUF's block, mixer and FFN alike */
    for (int bi = 0; bi < M.nb; bi++) {
        Block *B = &M.b[bi]; int i = B->idx, fi = B->fidx;
        logit3("layers.%d.attention_connection.reader.read_logit", i, B->rd_att, 0);
        logit3("layers.%d.attention_connection.writer.write_logit", i, B->wr_att, 1);
        logit3("layers.%d.attention_connection.writer.discount.retention_logit", i, B->rt_att, 2);
        B->att_norm = vecf("layers.%d.attention_norm.weight", i);
        if (B->mixer == 'M') {
            B->wq = mat("layers.%d.attention.wq.weight", i); B->wk = mat("layers.%d.attention.wk.weight", i);
            B->wv = mat("layers.%d.attention.wv.weight", i); B->wog = mat("layers.%d.attention.wo_gate.weight", i);
            B->wdec = mat("layers.%d.attention.w_decay.weight", i); B->wbeta = mat("layers.%d.attention.w_beta.weight", i);
            B->wo = mat("layers.%d.attention.wo.weight", i);
            if (g_gg) {   /* one tensor of q's, k's then v's channels, four taps each; A as -exp(A_log) */
                float *cv = vecf("layers.%d.attention.conv1d.weight", i);
                const size_t nq = (size_t)B->wq.O * 4, nk = (size_t)B->wk.O * 4, nv = (size_t)B->wv.O * 4;
                B->qconv = xm(nq * 4); B->kconv = xm(nk * 4); B->vconv = xm(nv * 4);
                const int nh = M.gnh;
                memcpy(B->qconv, cv, nq * 4); free(B->kconv); free(B->vconv);
                B->kconv = nc_gg_perm_taps(cv + nq, M.gH, nh, M.gdk); B->vconv = nc_gg_perm_taps(cv + nq + nk, M.gH, nh, M.gdv); free(cv);
                nc_gg_perm(&B->wk, M.gH, nh, M.gdk); nc_gg_perm(&B->wv, M.gH, nh, M.gdv); nc_gg_perm(&B->wbeta, M.gH, nh, 1);
                B->A = vecf("layers.%d.attention.decay.A", i);
                for (int h = 0; h < M.gH; h++) B->A[h] = logf(-B->A[h]);
            } else {
            B->qconv = vecf("layers.%d.attention.q_conv1d.weight", i); B->kconv = vecf("layers.%d.attention.k_conv1d.weight", i);
            B->vconv = vecf("layers.%d.attention.v_conv1d.weight", i);
            B->A = vecf("layers.%d.attention.decay.A_log", i);
            }
            B->dtb = vecf("layers.%d.attention.decay.dt_bias", i);
            B->onorm = vecf("layers.%d.attention.o_norm.weight", i);
            B->hq = xz((size_t)B->wq.O * 3 * 4); B->hk = xz((size_t)B->wk.O * 3 * 4); B->hv = xz((size_t)B->wv.O * 3 * 4);
            B->st = xz((size_t)M.gH * M.gdv * M.gdk * 4);
        } else {
            B->wq = mat("layers.%d.attention.wq.weight", i); B->wk = mat("layers.%d.attention.wk.weight", i);
            B->wv = mat("layers.%d.attention.wv.weight", i); B->wo = mat("layers.%d.attention.wo.weight", i);
            M.hdim = B->wk.O;
            B->kc = xz((size_t)M.ctx * B->wk.O * 4); B->vc = xz((size_t)M.ctx * B->wv.O * 4);
            char inm[128]; snprintf(inm, sizeof inm, "layers.%d.attention.indexer.wk.weight", i);
            if (M.dsa_topk && st_has(&g_S, inm)) {
                B->iq = mat("layers.%d.attention.indexer.wq_b.weight", i); B->ik = mat("layers.%d.attention.indexer.wk.weight", i);
                B->iw = mat("layers.%d.attention.indexer.weights_proj.weight", i);
                B->iqn_w = vecf("layers.%d.attention.indexer.q_input_norm.weight", i); B->iqn_b = vecf("layers.%d.attention.indexer.q_input_norm.bias", i);
                B->ikn_w = vecf("layers.%d.attention.indexer.k_norm.weight", i); B->ikn_b = vecf("layers.%d.attention.indexer.k_norm.bias", i);
                B->ik8 = xz((size_t)M.ctx * M.dsa_hd * 4); B->iks = xz((size_t)M.ctx * 4);
            }
        }
        if (!B->ffn) continue;
        logit3("layers.%d.ffn_connection.reader.read_logit", fi, B->rd_ffn, 0);
        logit3("layers.%d.ffn_connection.writer.write_logit", fi, B->wr_ffn, 1);
        logit3("layers.%d.ffn_connection.writer.discount.retention_logit", fi, B->rt_ffn, 2);
        B->ffn_norm = vecf("layers.%d.ffn_norm.weight", fi);
        if (B->ffn == '-') { B->w1 = mat("layers.%d.ffn.ffn.w1.weight", fi); B->w2 = mat("layers.%d.ffn.ffn.w2.weight", fi); continue; }
        logit3("layers.%d.shortcut_moe_reader.read_logit", fi, B->rd_sc, 0);
        B->sc_norm = vecf("layers.%d.shortcut_moe_pre_norm.weight", fi);
        B->gate = mat("layers.%d.gate.weight", fi); B->bias = vecf("layers.%d.router_biases", fi);
        B->down = mat("layers.%d.routed_expert_down_proj.weight", fi); B->up = mat("layers.%d.routed_expert_up_proj.weight", fi);
        B->renorm = vecf("layers.%d.routed_expert_norm.weight", fi);
        B->sw1 = mat("layers.%d.shared_experts.w1.weight", fi); B->sw2 = mat("layers.%d.shared_experts.w2.weight", fi);
        B->ex = xz(sizeof(Expert) * (size_t)M.nexp);
        for (int e = 0; e < M.nexp && g_gg; e++) {   /* a GGUF's experts: their ggml rows, no scales */
            char nm[160]; st_tensor *t;
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w1.weight", fi, e); B->ex[e].w1 = tp(nm, &t); B->ex[e].t1 = t->dtype - ST_GGML_BASE;
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w2.weight", fi, e); B->ex[e].w2 = tp(nm, &t); B->ex[e].t2 = t->dtype - ST_GGML_BASE;
        }
        for (int e = 0; e < M.nexp && !g_gg; e++) {
            char nm[160];
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w1.weight", fi, e); B->ex[e].w1 = tp(nm, NULL);
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w1.weight_scale", fi, e); B->ex[e].s1 = tp(nm, NULL);
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w2.weight", fi, e); B->ex[e].w2 = tp(nm, NULL);
            snprintf(nm, sizeof nm, "layers.%d.experts.%d.w2.weight_scale", fi, e); B->ex[e].s2 = tp(nm, NULL);
        }
        M.lat = B->down.O;
    }
    for (int bi = 0; bi < M.nb; bi++) if (M.b[bi].ffn == 'E') {
        char nm[128]; st_tensor *t; snprintf(nm, sizeof nm, "layers.%d.experts.0.w1.weight", M.b[bi].fidx);
        tp(nm, &t); M.einter = (int)t->shape[0]; break;
    }
    { st_tensor *t; M.emb = tp("tok_embeddings.weight", &t); M.emb_mapped = t->dtype == 0;
      if (t->dtype != 0) {   /* F16, F32 or quantized rows to bf16 for nc_embed_row and mtp_step (round to nearest even) */
          const int gt = st_ggml_type_any(t->dtype);
          const int64_t D = t->shape[1], V = t->shape[0], rb = gq_row_bytes(gt, D);
          if (rb < 0) { fprintf(stderr, "nemochonk: unsupported tok_embeddings.weight dtype %d or row width %lld\n", t->dtype, (long long)D); exit(1); }
          uint16_t *e = xm((size_t)V * D * 2);
          #pragma omp parallel
          { float *row = xm((size_t)D * 4);
            #pragma omp for schedule(static)
            for (int64_t v = 0; v < V; v++) {
                gq_dequant_row(gt, (const uint8_t *)M.emb + (size_t)v * rb, row, D);
                for (int64_t d = 0; d < D; d++) { union { float f; uint32_t u; } b; b.f = row[d]; e[(size_t)v * D + d] = (uint16_t)((b.u + 0x7fff + ((b.u >> 16) & 1)) >> 16); }
            }
            free(row); }
          M.emb = e; M.emb_mapped = 0;
      } }
    M.out = mat("output.weight%.0d", 0);
    M.norm = vec("norm.weight");
    logit3("wide_residual_readout.read_logit%.0d", 0, M.rd_out, 0);
    free(txt);
}

/* ---- the operations, one token ---- */
static void rd(const float *S, const float *f, float *o) {
    for (int d = 0; d < M.dim; d++) { float a = 0; for (int s = 0; s < NS; s++) a += f[s] * S[s * M.dim + d]; o[d] = a; }
}
static void rms(float *x, const float *w, int n) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(ss / n) + M.eps);
    for (int i = 0; i < n; i++) x[i] = x[i] * r * (w ? w[i] : 1.f);
}
static void wr(float *S, const float *U, const float *w, const float *r) {
    for (int s = 0; s < NS; s++) for (int d = 0; d < M.dim; d++) S[s * M.dim + d] = S[s * M.dim + d] * r[s] + U[d] * w[s];
}
static inline float relu2c(float x) { float t = M.clamp * tanhf(x / M.clamp); return t > 0 ? t * t : 0.f; }
static inline float siluf(float x) { return x / (1.f + expf(-x)); }
static inline float softplusf(float x) { return x > 20.f ? x : log1pf(expf(x)); }
static void conv(float *x, float *h, const float *w, int C) {   /* causal width 4, tap 3 the current token, then SiLU */
    for (int c = 0; c < C; c++) {
        const float *wc = w + (size_t)c * 4; float *hc = h + (size_t)c * 3;
        float y = wc[0] * hc[0] + wc[1] * hc[1] + wc[2] * hc[2] + wc[3] * x[c];
        hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = x[c];
        x[c] = siluf(y);
    }
}
static void l2n(float *x, int n, float sc) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = sc / sqrtf((float)ss + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= r;
}

static void gdp(Block *B, const float *x, float *out) {
    const int H = M.gH, dk = M.gdk, dv = M.gdv, nh = M.gnh;
    float *q = xm((size_t)B->wq.O * 4), *k = xm((size_t)B->wk.O * 4), *v = xm((size_t)B->wv.O * 4);
    float *gt = xm((size_t)B->wog.O * 4), dec[64], beta[256];
    mm(q, x, &B->wq); mm(k, x, &B->wk); mm(v, x, &B->wv); mm(gt, x, &B->wog); mm(dec, x, &B->wdec); mm(beta, x, &B->wbeta);
    conv(q, B->hq, B->qconv, B->wq.O); conv(k, B->hk, B->kconv, B->wk.O); conv(v, B->hv, B->vconv, B->wv.O);
    float *y = xm((size_t)H * dv * 4);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        float *qh = q + (size_t)h * dk; l2n(qh, dk, 1.f / sqrtf((float)dk));
        float al = expf(-expf(B->A[h]) * softplusf(dec[h] + B->dtb[h]));
        float *Sh = B->st + (size_t)h * dv * dk;
        for (int i = 0; i < dv * dk; i++) Sh[i] *= al;
        for (int j = 0; j < nh; j++) {
            float *kh = k + ((size_t)h * nh + j) * dk; l2n(kh, dk, 1.f);
            const float *vh = v + ((size_t)h * nh + j) * dv;
            float bt = 1.f / (1.f + expf(-beta[h * nh + j]));
            for (int a = 0; a < dv; a++) {
                float *row = Sh + (size_t)a * dk; float u = 0;
                for (int c = 0; c < dk; c++) u += row[c] * kh[c];
                float d = bt * (vh[a] - u);
                for (int c = 0; c < dk; c++) row[c] += d * kh[c];
            }
        }
        float *yh = y + (size_t)h * dv;
        for (int a = 0; a < dv; a++) { const float *row = Sh + (size_t)a * dk; float s = 0; for (int c = 0; c < dk; c++) s += row[c] * qh[c]; yh[a] = s; }
        for (int a = 0; a < dv; a++) yh[a] *= siluf(gt[h * dv + a]);
        rms(yh, B->onorm + (size_t)h * dv, dv);
    }
    mm(out, y, &B->wo);
    free(q); free(k); free(v); free(gt); free(y);
}

/* the indexer's numbers as the reference's kernels make them: LayerNorm with a bias, e4m3 (round to nearest even,
 * saturating at 448) under a power-of-two scale rounded up from amax / 448 (ue8m0), bf16 rounding */
static void layernorm(float *y, const float *x, const float *w, const float *b, int n, float eps) {
    double m = 0, v = 0; for (int i = 0; i < n; i++) m += x[i]; m /= n;
    for (int i = 0; i < n; i++) { const double d = x[i] - m; v += d * d; } v /= n;
    const float r = 1.f / sqrtf((float)v + eps);
    for (int i = 0; i < n; i++) y[i] = (float)(x[i] - m) * r * w[i] + b[i];
}
static float e4m3(float v) {
    if (v != v) return v;
    const float a = fminf(fabsf(v), 448.f);
    if (a == 0.f) return 0.f;
    int e; frexpf(a, &e); e -= 1;   /* a in [2^e, 2^(e+1)) */
    const float step = e < -6 ? ldexpf(1.f, -9) : ldexpf(1.f, e - 3);
    const float r = fminf(rintf(a / step) * step, 448.f);
    return v < 0 ? -r : r;
}
static float ue8m0(float amax) {
    union { float f; uint32_t u; } s = {amax / 448.f};
    s.u = (s.u + 0x007FFFFFu) & 0x7F800000u;
    return s.f;
}
static float bf16r(float v) { union { float f; uint32_t u; } a = {v}; a.u = (a.u + 0x7FFFu + ((a.u >> 16) & 1u)) & 0xFFFF0000u; return a.f; }
/* the indexer for this token: its key to the fp8 cache, and when the context holds more than topk keys the topk
 * the query keeps in sel (count returned); -1 every key */
static int dsa_select(Block *B, const float *x, int T, int *sel) {
    const int D = M.dim, IH = M.dsa_nh, IHD = M.dsa_hd;
    float *xn = xm((size_t)D * 4), *q = xm((size_t)IH * IHD * 4), k[512], w[64];
    layernorm(xn, x, B->iqn_w, B->iqn_b, D, 1e-6f);
    mm(q, xn, &B->iq); mm(k, x, &B->ik); mm(w, x, &B->iw);
    layernorm(k, k, B->ikn_w, B->ikn_b, IHD, 1e-6f);
    float am = 0; for (int c = 0; c < IHD; c++) { k[c] = bf16r(k[c]); am = fmaxf(am, fabsf(k[c])); }
    const float ks = ue8m0(am); float *k8 = B->ik8 + (size_t)M.pos * IHD;
    for (int c = 0; c < IHD; c++) k8[c] = ks > 0 ? e4m3(k[c] / ks) : 0.f;
    B->iks[M.pos] = ks;
    int n = -1;
    if (T > M.dsa_topk) {
        float wq[64];
        for (int h = 0; h < IH; h++) {
            float *qh = q + (size_t)h * IHD, a = 0; for (int c = 0; c < IHD; c++) a = fmaxf(a, fabsf(qh[c]));
            const float qs = ue8m0(a); for (int c = 0; c < IHD; c++) qh[c] = qs > 0 ? e4m3(qh[c] / qs) : 0.f;
            wq[h] = w[h] * qs / sqrtf((float)IHD) / sqrtf((float)IH);
        }
        float *lg = xm((size_t)T * 4), *cp = xm((size_t)T * 4);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            const float *kt = B->ik8 + (size_t)t * IHD; float s = 0;
            for (int h = 0; h < IH; h++) { float d = 0; for (int c = 0; c < IHD; c++) d += q[(size_t)h * IHD + c] * kt[c]; s += wq[h] * fmaxf(d, 0.f); }
            lg[t] = s * B->iks[t];
        }
        /* the topk largest: the threshold by selection, then the keys above it and ties in order */
        memcpy(cp, lg, (size_t)T * 4);
        int lo = 0, hi = T - 1; const int kth = M.dsa_topk - 1;   /* descending order's kth */
        while (lo < hi) {
            const float piv = cp[(lo + hi) / 2]; int i = lo, j = hi;
            while (i <= j) { while (cp[i] > piv) i++; while (cp[j] < piv) j--; if (i <= j) { float t2 = cp[i]; cp[i] = cp[j]; cp[j] = t2; i++; j--; } }
            if (kth <= j) hi = j; else if (kth >= i) lo = i; else break;
        }
        const float thr = cp[kth];
        n = 0; for (int t = 0; t < T && n < M.dsa_topk; t++) if (lg[t] > thr) sel[n++] = t;
        for (int t = 0; t < T && n < M.dsa_topk; t++) if (lg[t] == thr) sel[n++] = t;
        free(lg); free(cp);
    }
    free(xn); free(q);
    return n;
}

static void attn(Block *B, const float *x, float *out) {
    const int H = M.nh, hd = M.hd, kd = B->wk.O, T0 = M.pos + 1;
    float *q = xm((size_t)B->wq.O * 4), *o = xm((size_t)H * hd * 4);
    mm(q, x, &B->wq); mm(B->kc + (size_t)M.pos * kd, x, &B->wk); mm(B->vc + (size_t)M.pos * kd, x, &B->wv);
    int *sel = NULL, T = T0;
    if (B->ik8) { sel = (int *)xm((size_t)T0 * 4); const int n = dsa_select(B, x, T0, sel); if (n >= 0) T = n; else { free(sel); sel = NULL; } }
    const float sc = 1.f / sqrtf((float)hd);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        float *p = xm((size_t)T * 4), mx = -INFINITY; const float *qh = q + (size_t)h * hd;
        for (int i = 0; i < T; i++) { const int t = sel ? sel[i] : i; const float *kt = B->kc + (size_t)t * kd; float s = 0; for (int c = 0; c < hd; c++) s += qh[c] * kt[c]; p[i] = s * sc; if (p[i] > mx) mx = p[i]; }
        float sum = 0; for (int i = 0; i < T; i++) { p[i] = expf(p[i] - mx); sum += p[i]; }
        float *oh = o + (size_t)h * hd; for (int c = 0; c < hd; c++) oh[c] = 0;
        for (int i = 0; i < T; i++) { const int t = sel ? sel[i] : i; const float *vt = B->vc + (size_t)t * kd; float w = p[i] / sum; for (int c = 0; c < hd; c++) oh[c] += w * vt[c]; }
        free(p);
    }
    free(sel);
    mm(out, o, &B->wo);
    free(q); free(o);
}

static void dense(Block *B, const float *x, float *out) {
    float *h = xm((size_t)B->w1.O * 4);
    mm(h, x, &B->w1); for (int i = 0; i < B->w1.O; i++) h[i] = relu2c(h[i]);
    mm(out, h, &B->w2); free(h);
}

static int g_routes[64];
static void moe(Block *B, const float *ffn_in, const float *sc, float *out) {
    const int E = M.nexp, K = M.topk, L = M.lat, I = M.einter;
    float lg[1024], key[1024]; int ids[64]; float w[64], sum = 0;
    mm(lg, sc, &B->gate);
    for (int e = 0; e < E; e++) { lg[e] = 1.f / (1.f + expf(-lg[e])); key[e] = lg[e] + B->bias[e]; }
    for (int k = 0; k < K; k++) {
        int bi = -1; for (int e = 0; e < E; e++) if (key[e] > -INFINITY && (bi < 0 || key[e] > key[bi])) bi = e;
        ids[k] = bi; w[k] = lg[bi]; sum += w[k]; key[bi] = -INFINITY;
    }
    for (int k = 0; k < K; k++) { w[k] = w[k] / sum * M.rscale; g_routes[k] = ids[k]; }
    if (nc_advise_on(&M)) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < K; k++) nc_advise(&M, &B->ex[ids[k]]);
    }
    float *lat = xm((size_t)L * 4), *acc = xz((size_t)L * 4), *h = xm((size_t)I * 4), *o = xm((size_t)L * 4);
    mm(lat, sc, &B->down);
    for (int k = 0; k < K; k++) {
        const Expert *X = &B->ex[ids[k]];
        nc_ex_mm(h, lat, X->w1, X->s1, X->t1, 1, L, I);
        for (int i = 0; i < I; i++) h[i] = relu2c(h[i]);
        nc_ex_mm(o, h, X->w2, X->s2, X->t2, 1, I, L);
        for (int i = 0; i < L; i++) acc[i] += w[k] * o[i];
    }
    rms(acc, B->renorm, L);
    mm(out, acc, &B->up);
    float *sh = xm((size_t)B->sw1.O * 4), *so = xm((size_t)M.dim * 4);
    mm(sh, ffn_in, &B->sw1); for (int i = 0; i < B->sw1.O; i++) sh[i] = relu2c(sh[i]);
    mm(so, sh, &B->sw2);
    for (int d = 0; d < M.dim; d++) out[d] += so[d];
    free(lat); free(acc); free(h); free(o); free(sh); free(so);
}

/* an expert over S rows of the latent (a prompt's few-row missing experts, nc_cuda_prefill) */
void nc_cpu_expert_rows(const NcModel *m, const Expert *x, const float *lat, int S, float *out) {
    float *h = xm((size_t)S * m->einter * 4);
    nc_ex_mm(h, lat, x->w1, x->s1, x->t1, S, m->lat, m->einter);
    for (size_t i = 0; i < (size_t)S * m->einter; i++) h[i] = relu2c(h[i]);
    nc_ex_mm(out, h, x->w2, x->s2, x->t2, S, m->einter, m->lat);
    free(h);
}
void nc_cpu_expert(const NcModel *m, const Expert *x, const float *lat, float *out) {
    float *h = xm((size_t)m->einter * 4);
    nc_ex_mm(h, lat, x->w1, x->s1, x->t1, 1, m->lat, m->einter);
    for (int i = 0; i < m->einter; i++) h[i] = relu2c(h[i]);
    nc_ex_mm(out, h, x->w2, x->s2, x->t2, 1, m->einter, m->lat);
    free(h);
}
/* A decode step's CPU experts of one block, out[i * lat] = nc_cpu_expert(xs[i]), all of them in one parallel region a
 * projection: the work is n experts' rows in tiles of 32, so every thread has a share however few the experts are and
 * the team meets twice a block, not twice an expert (one expert's 768 rows of the second projection on 16 threads
 * left most of them idle, and a hybrid CPU's slow cores held the fast ones at every meeting: 4x on an i7-1355U). A
 * tile of the first projection takes its activation before it ends. The latent is quantized once. Each row is the
 * same kernel on the same quantized input as nc_cpu_expert's, so the numbers are the same; other formats (the
 * snapshot's MXFP4, a type gq_matmul does not take in integers) go expert by expert as before. */
#define NC_TILE 32
void nc_cpu_experts(const NcModel *m, const Expert *const *xs, int n, const float *lat, float *out) {
    static gq_act a1, a2[64]; static float *h; static int hn;
    const int L = m->lat, E = m->einter;
    int ok = n <= 64;
    for (int i = 0; ok && i < n; i++)
        ok = !xs[i]->s1 && !xs[i]->s2 && gq_int_ok(xs[i]->t1, L) && gq_int_ok(xs[i]->t2, E) &&
             gq_row_bytes(xs[i]->t1, L) > 0 && gq_row_bytes(xs[i]->t2, E) > 0;
    if (!ok) { for (int i = 0; i < n; i++) nc_cpu_expert(m, xs[i], lat, out + (size_t)i * L); return; }
    if (hn < n) { free(h); h = xm((size_t)n * E * 4); hn = n; }
    if (gq_act_set(&a1, lat, 1, L)) { for (int i = 0; i < n; i++) nc_cpu_expert(m, xs[i], lat, out + (size_t)i * L); return; }
    const int t1 = (E + NC_TILE - 1) / NC_TILE, t2 = (L + NC_TILE - 1) / NC_TILE;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < n * t1; k++) {
        const int i = k % n, r0 = k / n * NC_TILE, r1 = r0 + NC_TILE < E ? r0 + NC_TILE : E;
        const Expert *x = xs[i]; const int64_t rb = gq_row_bytes(x->t1, L); float *y = h + (size_t)i * E;
        for (int o = r0; o < r1; o++) gq_row_all(y + o, E, &a1, x->w1 + o * rb, x->t1, L);
        for (int o = r0; o < r1; o++) y[o] = relu2c(y[o]);
    }
    for (int i = 0; i < n; i++)
        if (gq_act_set(&a2[i], h + (size_t)i * E, 1, E)) {   /* (no memory for the codes: the float path, expert by expert) */
            for (int j = 0; j < n; j++) nc_cpu_expert(m, xs[j], lat, out + (size_t)j * L);
            return;
        }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < n * t2; k++) {
        const int i = k % n, r0 = k / n * NC_TILE, r1 = r0 + NC_TILE < L ? r0 + NC_TILE : L;
        const Expert *x = xs[i]; const int64_t rb = gq_row_bytes(x->t2, E); float *y = out + (size_t)i * L;
        for (int o = r0; o < r1; o++) gq_row_all(y + o, L, &a2[i], x->w2 + o * rb, x->t2, E);
    }
}

/* ---- the multi-token-prediction head (vLLM's NemotronShortcutMTP): the target's last hidden state after its norm, h,
 * and the next token's embedding e: x = mtp_linear [mtp_norm_e(e); mtp_norm_h(h)], one shortcut-MoE attention block
 * on a plain residual (the routed experts read the block's input, the shared ones the state after attention), then
 * mtp_norm: the draft's hidden state, which the shared head reads and the next draft step takes as h (one block for
 * every step, mtp.depth of them). Its K/V at the position of the pair (h_t, token t + 1) ---- */
static float *g_hf;            /* forward's last hidden state after the norm, when set */
#define g_mtp (M.b[M.nb])
static Mat g_mtp_lin; static float *g_mtp_ne, *g_mtp_nh, *g_mtp_n; static int g_mtp_on;
static void mtp_load(void) {
    Block *B = &g_mtp;
    if (!st_has(&g_S, "mtp_linear.weight")) return;
    B->mixer = '*'; B->ffn = 'E';
    B->att_norm = vecf("mtp_layers.%d.attention_norm.weight", 0);
    B->wq = mat("mtp_layers.%d.attention.wq.weight", 0); B->wk = mat("mtp_layers.%d.attention.wk.weight", 0);
    B->wv = mat("mtp_layers.%d.attention.wv.weight", 0); B->wo = mat("mtp_layers.%d.attention.wo.weight", 0);
    B->kc = xz((size_t)M.ctx * B->wk.O * 4); B->vc = xz((size_t)M.ctx * B->wv.O * 4);
    if (M.dsa_topk && st_has(&g_S, "mtp_layers.0.attention.indexer.wk.weight")) {
        B->iq = mat("mtp_layers.%d.attention.indexer.wq_b.weight", 0); B->ik = mat("mtp_layers.%d.attention.indexer.wk.weight", 0);
        B->iw = mat("mtp_layers.%d.attention.indexer.weights_proj.weight", 0);
        B->iqn_w = vecf("mtp_layers.%d.attention.indexer.q_input_norm.weight", 0); B->iqn_b = vecf("mtp_layers.%d.attention.indexer.q_input_norm.bias", 0);
        B->ikn_w = vecf("mtp_layers.%d.attention.indexer.k_norm.weight", 0); B->ikn_b = vecf("mtp_layers.%d.attention.indexer.k_norm.bias", 0);
        B->ik8 = xz((size_t)M.ctx * M.dsa_hd * 4); B->iks = xz((size_t)M.ctx * 4);
    }
    B->ffn_norm = vecf("mtp_layers.%d.ffn_norm.weight", 0);
    B->sc_norm = vecf("mtp_layers.%d.shortcut_moe_pre_norm.weight", 0);
    B->gate = mat("mtp_layers.%d.gate.weight", 0); B->bias = vecf("mtp_layers.%d.router_biases", 0);
    B->down = mat("mtp_layers.%d.routed_expert_down_proj.weight", 0); B->up = mat("mtp_layers.%d.routed_expert_up_proj.weight", 0);
    B->renorm = vecf("mtp_layers.%d.routed_expert_norm.weight", 0);
    B->sw1 = mat("mtp_layers.%d.shared_experts.w1.weight", 0); B->sw2 = mat("mtp_layers.%d.shared_experts.w2.weight", 0);
    B->ex = xz(sizeof(Expert) * (size_t)M.nexp);
    for (int e = 0; e < M.nexp && g_gg; e++) {   /* a GGUF head's experts: ggml rows, no scales */
        char nm[160]; st_tensor *t;
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w1.weight", e); B->ex[e].w1 = tp(nm, &t); B->ex[e].t1 = t->dtype - ST_GGML_BASE;
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w2.weight", e); B->ex[e].w2 = tp(nm, &t); B->ex[e].t2 = t->dtype - ST_GGML_BASE;
    }
    for (int e = 0; e < M.nexp && !g_gg; e++) {
        char nm[160];
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w1.weight", e); B->ex[e].w1 = tp(nm, NULL);
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w1.weight_scale", e); B->ex[e].s1 = tp(nm, NULL);
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w2.weight", e); B->ex[e].w2 = tp(nm, NULL);
        snprintf(nm, sizeof nm, "mtp_layers.0.experts.%d.w2.weight_scale", e); B->ex[e].s2 = tp(nm, NULL);
    }
    g_mtp_lin = mat("mtp_linear.weight%.0d", 0);
    g_mtp_ne = vec("mtp_norm_e.weight"); g_mtp_nh = vec("mtp_norm_h.weight"); g_mtp_n = vec("mtp_norm.weight");
    g_mtp_on = 1;
    M.mtp = 1; M.mtp_lin = g_mtp_lin; M.mtp_ne = g_mtp_ne; M.mtp_nh = g_mtp_nh; M.mtp_n = g_mtp_n;
}
/* one draft step at position pos: h (D, in: the previous hidden state; out: the draft's), tok the input token; the
 * logits' argmax returned */
static int mtp_step(float *h, int tok, int pos, float *lg) {
    const int D = M.dim, save = M.pos;
    float *cat = xm((size_t)2 * D * 4), *x = xm((size_t)D * 4), *sc = xm((size_t)D * 4), *U = xm((size_t)D * 4), *y = xm((size_t)D * 4);
    for (int d = 0; d < D; d++) cat[d] = bf16_to_f32(M.emb[(size_t)tok * D + d]);
    rms(cat, g_mtp_ne, D);
    memcpy(cat + D, h, (size_t)D * 4); rms(cat + D, g_mtp_nh, D);
    mm(y, cat, &g_mtp_lin);
    M.pos = pos;
    memcpy(x, y, (size_t)D * 4); rms(x, g_mtp.att_norm, D);
    memcpy(sc, y, (size_t)D * 4); rms(sc, g_mtp.sc_norm, D);
    attn(&g_mtp, x, U);
    for (int d = 0; d < D; d++) y[d] += U[d];
    memcpy(x, y, (size_t)D * 4); rms(x, g_mtp.ffn_norm, D);
    moe(&g_mtp, x, sc, U);
    for (int d = 0; d < D; d++) y[d] += U[d];
    rms(y, g_mtp_n, D);
    memcpy(h, y, (size_t)D * 4);
    M.pos = save;
    mm(lg, h, &M.out);
    int b = 0; for (int v = 1; v < M.out.O; v++) if (lg[v] > lg[b]) b = v;
    free(cat); free(x); free(sc); free(U); free(y);
    return b;
}

static void forward(int tok, float *logits) {
    const int D = M.dim;
    float *S = xm((size_t)NS * D * 4), *x = xm((size_t)D * 4), *sc = xm((size_t)D * 4), *U = xm((size_t)D * 4);
    nc_embed_row(&M, tok, M.pos, x);
    for (int d = 0; d < D; d++) for (int s = 0; s < NS; s++) S[s * D + d] = x[d];
    for (int bi = 0; bi < M.nb; bi++) {
        Block *B = &M.b[bi];
        rd(S, B->rd_att, x); rms(x, B->att_norm, D);
        if (B->ffn == 'E') { rd(S, B->rd_sc, sc); rms(sc, B->sc_norm, D); }
        if (B->mixer == 'M') gdp(B, x, U); else attn(B, x, U);
        wr(S, U, B->wr_att, B->rt_att);
        if (!B->ffn) continue;
        rd(S, B->rd_ffn, x); rms(x, B->ffn_norm, D);
        if (B->ffn == '-') dense(B, x, U); else moe(B, x, sc, U);
        wr(S, U, B->wr_ffn, B->rt_ffn);
    }
    rd(S, M.rd_out, x); rms(x, M.norm, D);
    if (g_hf) memcpy(g_hf, x, (size_t)D * 4);
    if (logits) mm(logits, x, &M.out);   /* none: the caller's screen reads g_hf */
    M.pos++;
    free(S); free(x); free(sc); free(U);
}

/* a token through the model: the CPU's forward with the logits' top k here, or the card's */
#define forward_head forward
/* the vocabulary's screen on the CPU (as the card's): a 4-bit copy of the
 * int8 head read whole (450 MB against 805), a slice of 1024 names its best T, those rows again through matmul_q (the
 * same bits), their top K the token's. NC_SCREEN=0 the whole product; NC_SCREEN_CHECK=1 both, compared */
static uint8_t *g_scr_q; static float *g_scr_s; static int g_scr = -1; static long long g_scr_n, g_scr_bad;
static int screen_on(void) {
    if (g_scr >= 0) return g_scr;
    const char *e = getenv("NC_SCREEN");
    g_scr = (!e || atoi(e)) && M.out.kind == 8 && M.out.O >= 65536 && M.out.I % 64 == 0;
    if (!g_scr) return 0;
    const int O = M.out.O, I = M.out.I, G = I / 64;
    g_scr_q = (uint8_t *)xm((size_t)O * I / 2); g_scr_s = (float *)xm((size_t)O * G * 4);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < O; r++)
        for (int g = 0; g < G; g++) {
            const int8_t *src = (const int8_t *)M.out.q + (size_t)r * I + g * 64; int am = 0;
            for (int i = 0; i < 64; i++) { const int a = src[i] < 0 ? -src[i] : src[i]; if (a > am) am = a; }
            const float sc = am ? am / 7.f : 1.f;
            uint8_t *dst = g_scr_q + (size_t)r * (I / 2) + g * 32;
            for (int j = 0; j < 32; j++) {
                int lo = (int)rintf(src[2 * j] / sc), hi = (int)rintf(src[2 * j + 1] / sc);
                lo = lo < -8 ? -8 : lo > 7 ? 7 : lo; hi = hi < -8 ? -8 : hi > 7 ? 7 : hi;
                dst[j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
            g_scr_s[(size_t)r * G + g] = M.out.s[r] * sc;
        }
    return 1;
}
static void topk_full(const float *lg, int K, int *best, float *bv) {
    for (int k = 0; k < K; k++) { int b = -1; for (int v = 0; v < M.out.O; v++) { int seen = 0; for (int j = 0; j < k; j++) seen |= best[j] == v; if (!seen && (b < 0 || lg[v] > lg[b])) b = v; } best[k] = b; bv[k] = lg[b]; }
}
static void topk_screen(const float *x, float *slog, int K, int *best, float *bv) {
    const int O = M.out.O, I = M.out.I, T = K + 7 < 16 ? K + 7 : 16, nb = (O + 1023) / 1024;
    matmul_i4_grouped(slog, x, g_scr_q, g_scr_s, 1, I, O, 64);
    int *ci = (int *)xm((size_t)nb * T * 4); float *cv = (float *)xm((size_t)nb * T * 4);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {   /* a slice's best T: the value, then the lower id */
        const int i0 = b * 1024, i1 = i0 + 1024 < O ? i0 + 1024 : O;
        for (int k = 0; k < T; k++) {
            int c = -1;
            for (int i = i0; i < i1; i++) { int seen = 0; for (int j = 0; j < k; j++) seen |= ci[b * T + j] == i; if (!seen && (c < 0 || slog[i] > slog[c])) c = i; }
            ci[b * T + k] = c;
            if (c >= 0) matmul_q(&cv[b * T + k], x, (const int8_t *)M.out.q + (size_t)c * I, &M.out.s[c], 1, I, 1);
        }
    }
    for (int k = 0; k < K; k++) {   /* the candidates' top K, the order k_topk's */
        int p = -1;
        for (int q = 0; q < nb * T; q++) {
            if (ci[q] < 0) continue;
            int seen = 0; for (int j = 0; j < k; j++) seen |= best[j] == ci[q];
            if (!seen && (p < 0 || cv[q] > cv[p] || (cv[q] == cv[p] && ci[q] < ci[p]))) p = q;
        }
        best[k] = ci[p]; bv[k] = cv[p];
    }
    free(ci); free(cv);
}
static void step(int cuda, int tok, float *lg, int K, int *best, float *bv) {
#ifdef NC_CUDA
    if (cuda) { nc_cuda_forward(&M, tok, NULL, K, best, bv); return; }
#endif
    (void)cuda;
    if (K <= 16 && screen_on()) {
        static int chk = -1; if (chk < 0) { const char *e = getenv("NC_SCREEN_CHECK"); chk = e && atoi(e); }
        static float *hx; if (!hx) hx = (float *)xm((size_t)M.dim * 4);
        float *keep = g_hf; g_hf = hx;
        forward_head(tok, NULL);
        g_hf = keep; if (g_hf) memcpy(g_hf, hx, (size_t)M.dim * 4);
        topk_screen(hx, lg, K, best, bv);
        if (chk) {
            int b2[16]; float v2[16]; mm(lg, hx, &M.out); topk_full(lg, K, b2, v2);
            int same = 1; for (int k = 0; k < K; k++) same &= b2[k] == best[k] && memcmp(&v2[k], &bv[k], 4) == 0;
            g_scr_n++; g_scr_bad += !same;
        }
        return;
    }
    forward(tok, lg);
    for (int k = 0; k < K; k++) { int b = -1; for (int v = 0; v < M.out.O; v++) { int seen = 0; for (int j = 0; j < k; j++) seen |= best[j] == v; if (!seen && (b < 0 || lg[v] > lg[b])) b = v; } best[k] = b; bv[k] = lg[b]; }
}

static double now(void) { return compat_now_s(); }
#ifdef NC_CUDA
static double g_t_mtp, g_t_ver;   /* (measurement: the MTP rounds' head and verify time) */
#endif

/* prompt lookup (suffix drafts): the longest suffix of ids[0..n) of at least
 * lmin tokens (up to 16) that occurred before proposes what followed its last earlier occurrence; up to max drafts */
static int lookup_drafts(const int *ids, int n, int lmin, int max, int *out) {
    for (int L = n - 1 < 16 ? n - 1 : 16; L >= lmin; L--) {
        const int *suf = ids + n - L;
        for (int p = n - L - 1; p >= 0; p--) {   /* ids[p .. p+L) == the suffix, followed by at least one token */
            if (ids[p + L - 1] != suf[L - 1] || ids[p] != suf[0]) continue;
            if (memcmp(ids + p, suf, (size_t)L * 4)) continue;
            int k = 0; while (k < max && p + L + k < n) { out[k] = ids[p + L + k]; k++; }
            if (k) return k;
        }
    }
    return 0;
}

/* --chat FILE: the turns of a conversation (the user's, separated by lines "@@@") one after another on one state, the
 * template [INST] the turn [/INST]; a turn's new tokens only through the prompt path (the conversation's K/V and GDP
 * state kept), the answer greedy up to </s> or -n tokens; a turn's prompt and answer times */
static int chat_run(const char *path, Tok *T, int cuda, int ngen) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "nemochonk: cannot read %s\n", path); return 2; }
    fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
    char *all = xm((size_t)l + 1); if (fread(all, 1, (size_t)l, f) != (size_t)l) l = 0; all[l] = 0; fclose(f);
    int *ids = (int *)xm((size_t)M.ctx * 4), n = 0, last = -1, turn = 0;
    float *lg = xm((size_t)M.out.O * 4); int best[16]; float bv[16];
    char *txt = xm(1 << 20);
    for (char *p = all; p && *p && n < M.ctx - 8; turn++) {
        char *e = strstr(p, "\n@@@"); if (e) *e = 0;
        int k = 0, *nw = ids + n;
        if (!n) nw[k++] = 1;                 /* <s> */
        else nw[k++] = 2;                    /* the last answer's </s> */
        nw[k++] = 3;                         /* [INST] */
        k += tok_encode(T, p, (int)strlen(p), nw + k, M.ctx - n - k - 2);
        nw[k++] = 4;                         /* [/INST] */
        const double t0 = now();
        int i0 = 0;
#ifdef NC_CUDA
        { const char *ev = getenv("NC_PREFILL"); if (cuda && k > 8 && (!ev || atoi(ev))) { const int p0 = M.pos; nc_cuda_prefill(&M, nw, k - 1); i0 = M.pos - p0; } }   /* (what it read: nothing without room for its workspace) */
#endif
        for (int i = i0; i < k; i++) step(cuda, nw[i], lg, 1, best, bv);
        n += k;
        const double t1 = now(); int gen = 0, a0 = n;
        while (gen < ngen && n < M.ctx) {
            const int tk = best[0]; ids[n++] = tk; gen++;
            if (tk == 2) { n--; break; }     /* </s>: the next turn's first token */
            step(cuda, tk, lg, 1, best, bv);
        }
        const double t2 = now();
        int ln = tok_decode(T, ids + a0, n - a0, txt, (1 << 20) - 1); txt[ln < 0 ? 0 : ln] = 0;
        printf("[turn %d] %s\n", turn + 1, txt); fflush(stdout);
        fprintf(stderr, "nemochonk chat: turn %d: %d new prompt tokens in %.2f s (%.0f tok/s), %d answer tokens %.2f tok/s, context %d\n",
                turn + 1, k, t1 - t0, k / (t1 - t0), gen, gen > 1 ? (gen - 1) / (t2 - t1) : 0., n);
        last = n;
        p = e ? e + 4 : NULL;
        if (p && *p == '\n') p++;
    }
    (void)last;
#ifdef NC_CUDA
    if (cuda) { char st[256]; nc_cuda_stats(st, sizeof st); fprintf(stderr, "nemochonk cuda: %s\n", st); }
#endif
    return 0;
}

/* ---- SERVE=1: the gateway's protocol (serve_codec.h). A SUBMIT carries the prompt rendered (openai_server.py's
 * render_chat_nemochonk), tokenized here with its special tokens. The state carries over: a prompt that extends
 * what the engine has read goes on from there, one that extends the last prompt (the history re-sent with the
 * reply's reasoning dropped) from the checkpoint kept at its end, any other from zero. Greedy at temperature 0;
 * else the 16 best (exact, through the head's screen) sampled at the temperature, cut at top_p ---- */
static void state_cpu(int op) {   /* as nc_cuda_state, for the CPU's blocks */
    static float **keep = NULL;
    if (op == 1 && !keep) keep = xz(sizeof(float *) * (size_t)M.nb * 4);
    for (int i = 0; i < M.nb; i++) {
        Block *B = &M.b[i];
        if (B->mixer != 'M') continue;
        float *a[4] = {B->st, B->hq, B->hk, B->hv};
        const size_t n[4] = {(size_t)M.gH * M.gdv * M.gdk, (size_t)B->wq.O * 3, (size_t)B->wk.O * 3, (size_t)B->wv.O * 3};
        for (int j = 0; j < 4; j++) {
            if (op == 0) memset(a[j], 0, n[j] * 4);
            else if (op == 1) { float **k = &keep[(size_t)i * 4 + j]; if (!*k) *k = xm(n[j] * 4); memcpy(*k, a[j], n[j] * 4); }
            else if (keep) memcpy(a[j], keep[(size_t)i * 4 + j], n[j] * 4);
        }
    }
}
static void state_op(int cuda, int op) {
#ifdef NC_CUDA
    if (cuda) { nc_cuda_state(&M, op); return; }
#endif
    (void)cuda; state_cpu(op);
}
/* ---- the prefix store (prefix_store.h): the prompts read, kept by content for any later request. The slot goes on
 * from what it holds or from the last prompt's end; a new conversation on the same system prompt, or one that comes
 * back after another took the slot, read its whole prompt again. The attention blocks' rows (K, V, the indexer's
 * keys) are kept in blocks of tokens every prompt that starts with them shares; a checkpoint holds the GDP blocks'
 * states and conv histories, which cannot be wound back: where a prompt's messages start, and where a conversation
 * stood when another takes the slot. The rows go between the store and where the backend keeps them, in its own
 * format. Text only: a picture's rows are not its ids'. ---- */
static int g_ps_cuda;
static void nc_ps_copy(void *buf, void *a, size_t n, int out) {
#ifdef NC_CUDA
    if (g_ps_cuda) { nc_cuda_cache_copy(buf, a, n, out); return; }
#endif
    memcpy(out ? buf : a, out ? a : buf, n);
}
#define COLI_PS_COPY(buf, a, len, out) nc_ps_copy(buf, a, len, out)
#include "prefix_store.h"
static ColiPrefixStore g_ps;
static int nc_ps_cache(int bi, NcCache out[4]) {   /* as nc_cuda_cache, for the CPU's blocks */
#ifdef NC_CUDA
    if (g_ps_cuda) return nc_cuda_cache(&M, bi, out);
#endif
    const Block *B = &M.b[bi];
    if (B->mixer == 'M') {
        out[0] = (NcCache){B->st, (size_t)M.gH * M.gdv * M.gdk * 4}; out[1] = (NcCache){B->hq, (size_t)B->wq.O * 3 * 4};
        out[2] = (NcCache){B->hk, (size_t)B->wk.O * 3 * 4}; out[3] = (NcCache){B->hv, (size_t)B->wv.O * 3 * 4};
        return 4;
    }
    out[0] = (NcCache){B->kc, (size_t)B->wk.O * 4}; out[1] = (NcCache){B->vc, (size_t)B->wv.O * 4};
    if (!B->ik8) return 2;
    out[2] = (NcCache){B->ik8, (size_t)M.dsa_hd * 4}; out[3] = (NcCache){B->iks, 4};
    return 4;
}
static int nc_ps_parts(ColiPsPart *parts) {   /* the attention blocks' rows; parts[4 * M.nb] */
    int n = 0; NcCache c[4];
    for (int bi = 0; bi < M.nb; bi++) {
        if (M.b[bi].mixer == 'M') continue;
        const int k = nc_ps_cache(bi, c);
        for (int j = 0; j < k; j++) parts[n++] = (ColiPsPart){c[j].base, c[j].row, M.ctx, 1, 0, 1};
    }
    return n;
}
static size_t nc_ps_state(char *st, int out) {   /* the GDP blocks' states one after the other to st (out) or back; their bytes */
    size_t b = 0; NcCache c[4];
    for (int bi = 0; bi < M.nb; bi++) {
        if (M.b[bi].mixer != 'M') continue;
        const int k = nc_ps_cache(bi, c);
        for (int j = 0; j < k; j++) { if (st) nc_ps_copy(st + b, c[j].base, c[j].row, out); b += c[j].row; }
    }
    return b;
}
static int nc_ps_save(const int *ids, int P) {   /* ids[0, P) as the state holds them now; 1 when kept */
    if (!g_ps.on || P < g_ps.B) return 0;
    ColiPsPart *parts = xm((size_t)M.nb * 4 * sizeof *parts);
    const int np = nc_ps_parts(parts);
    const size_t sb = nc_ps_state(NULL, 1);
    char *st = malloc(sb); int ok = 0;
    if (st) { nc_ps_state(st, 1); ok = coli_ps_save(&g_ps, ids, P, parts, np, st, sb, free, compat_mem_available_gb() * 1024.0); }
    free(parts);
    return ok;
}
/* another conversation takes the slot: this one kept where its last prompt ended and where it stands (a client that sends
 * the reply back without its reasoning parts at the first), each when a block past what the store has of it */
static void nc_ps_leave(const int *fed, int nfed, const int *ck, int nck, int kept) {
    const int mid = nck - kept >= g_ps.B, end = nfed - (mid ? nck : kept) >= g_ps.B;
    if (!g_ps.on) return;
    if (end) nc_ps_save(fed, nfed);
    if (mid) { state_op(g_ps_cuda, 2); nc_ps_save(ck, nck); }
}
/* the deepest prefix of ids[0, n) the store holds, when it reaches past the `held` positions the slot goes on from: its
 * rows (those below `same` are in place) and its state put back. The positions now held; 0 when nothing */
static int nc_ps_take(const int *ids, int n, int held, int same) {
    if (!g_ps.on || n < 2) return 0;
    ColiPsPart *parts = xm((size_t)M.nb * 4 * sizeof *parts);
    const int np = nc_ps_parts(parts);
    ColiPsHit h; int P = 0;
    if (coli_ps_layout(&g_ps, parts, np)) {
        P = coli_ps_lookup(&g_ps, ids, n, n - 1, 1, &h);
        if (P <= held + coli_ps_min_gain(&g_ps)) P = 0;
        if (P) {
            state_op(g_ps_cuda, 0);
            nc_ps_state((char *)coli_ps_load_from(&g_ps, &h, parts, np, same), 0);
            if (getenv("COLI_PREFIX_LOG"))
                fprintf(stderr, "[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d and a checkpoint; the slot held %d)\n",
                        P, n, h.depth, g_ps.B, held);
        }
        coli_ps_hit_free(&h);
    }
    free(parts);
    return P;
}
/* ---- NC_PREFIX_DISK=1 (off by default): a system prompt's checkpoint on disk too. The store goes with the process, so the
 * first request after a start reads its whole system prompt again. Where a new conversation's system prompt ends, its rows
 * and state also go to NC_PREFIX_DIR (<model>/.coli_ckpt, as qwen38.c's) as nc_<identity>_<ids>.bin, on a thread of their
 * own, written aside then renamed; a request the slot and the store have less of looks for its own by that name. Only
 * what stands before the first [INST] is written, never a conversation. The identity: the weights' files and params.json by
 * size and time, this program and its GPU library, the row layout and every NC_ variable, since most change a kernel and so
 * the last bits. A file is read and summed whole before the state is touched; a bad one is deleted. NC_PREFIX_DISK_MB
 * (4096) caps the engine's files there, the last used kept. ---- */
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <utime.h>
#include "own_file.h"   /* the directory comes with a downloaded model */
#ifdef _WIN32
#include <direct.h>
#define nc_pd_mkdir(p) _mkdir(p)
#define NC_ENVIRON _environ
#else
#define nc_pd_mkdir(p) mkdir((p), 0700)
extern char **environ;
#define NC_ENVIRON environ
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
typedef struct { char magic[8]; uint64_t id, rows, state, sum; int32_t P, np; } NcPdHead;
typedef struct { char *buf; size_t n; char path[1100]; } NcPdJob;
static const char *g_dir;   /* the model's directory */
static char g_pd[1024]; static uint64_t g_pd_id; static int g_pd_on = -1, g_pd_busy; static pthread_t g_pd_th;
static uint64_t nc_pd_sum(const void *p, size_t n, uint64_t h) {
    const uint8_t *b = p; uint64_t v;
    for (; n >= 8; n -= 8, b += 8) { memcpy(&v, b, 8); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; n; n--, b++) { h = (h ^ *b) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    return h;
}
static uint64_t nc_pd_stamp(const char *path, uint64_t h) {
    struct stat st; int64_t v[2] = {-1, -1};
    if (!stat(path, &st)) { v[0] = (int64_t)st.st_size; v[1] = (int64_t)st.st_mtime; }
    return nc_pd_sum(v, sizeof v, h);
}
static double nc_pd_cap(void) { const char *e = getenv("NC_PREFIX_DISK_MB"); return (e && *e ? atof(e) : 4096.0) * 1048576.0; }
static int nc_pd_ready(const ColiPsPart *parts, int np) {   /* the directory and the identity, once a serve */
    if (g_pd_on >= 0) return g_pd_on;
    g_pd_on = 0;
    const char *e = getenv("NC_PREFIX_DISK"), *d = getenv("NC_PREFIX_DIR");
    if (!e || atoi(e) < 1 || !g_ps.on) return 0;
    if (d && *d) snprintf(g_pd, sizeof g_pd, "%s", d);
    else if (g_dir) snprintf(g_pd, sizeof g_pd, "%s/.coli_ckpt", g_dir);
    else return 0;
    if (coli_own_is_link(g_pd)) { fprintf(stderr, "[PREFIX] disk: %s is a link, not the engine's directory: nothing kept there\n", g_pd); return 0; }
    char p[4200]; uint64_t h = nc_pd_sum("NCPREF1", 8, 0x51ed270b0f7a5e3dull), vars = 0;
    h = nc_pd_sum(__DATE__ " " __TIME__, sizeof(__DATE__ " " __TIME__), h);
    for (int f = 0; f < g_S.nfd; f++) h = nc_pd_stamp(g_S.paths[f], h);
    if (g_dir) { snprintf(p, sizeof p, "%s/params.json", g_dir); h = nc_pd_stamp(p, h); }
#ifdef _WIN32
    { const DWORD n = GetModuleFileNameA(NULL, p, sizeof p); if (n && n < sizeof p) h = nc_pd_stamp(p, h); }
#elif defined(__APPLE__)
    { uint32_t n = sizeof p; if (!_NSGetExecutablePath(p, &n)) h = nc_pd_stamp(p, h); }
#else
    h = nc_pd_stamp("/proc/self/exe", h);
#endif
#ifdef NC_GPU_DLL
    if (g_ps_cuda) h = nc_pd_stamp(g_gpu_path, h);
#endif
    h = nc_pd_sum(&g_ps_cuda, sizeof g_ps_cuda, h);
    for (int i = 0; i < np; i++) { const uint64_t v = parts[i].row; h = nc_pd_sum(&v, 8, h); }
    for (char **v = NC_ENVIRON; v && *v; v++) if (!strncmp(*v, "NC_", 3) && strncmp(*v, "NC_PREFIX_", 10)) vars += nc_pd_sum(*v, strlen(*v), 1);
    g_pd_id = nc_pd_sum(&vars, 8, h);
    return g_pd_on = 1;
}
/* where the system prompt ends: the first [INST], a block in at least; 0 none */
static int nc_pd_system(const int *ids, int n) {
    for (int p = 1; p < n; p++) if (ids[p] == 3 || ids[p] == 4) return ids[p] == 3 && p >= g_ps.B ? p : 0;
    return 0;
}
static void nc_pd_path(char *out, size_t n, const int *ids, int P) {
    snprintf(out, n, "%s/nc_%016llx_%016llx.bin", g_pd, (unsigned long long)g_pd_id, (unsigned long long)nc_pd_sum(ids, (size_t)P * 4, g_pd_id));
}
typedef struct { time_t used; double bytes; char path[1100]; } NcPdFile;
static int nc_pd_older(const void *a, const void *b) { const time_t x = ((const NcPdFile *)a)->used, y = ((const NcPdFile *)b)->used; return (x > y) - (x < y); }
static void nc_pd_trim(const char *keep) {   /* this engine's files, those a stopped write left included, under the cap */
    DIR *d = opendir(g_pd); if (!d) return;
    NcPdFile *f = NULL; int n = 0, room = 0; double all = 0; struct stat st; char p[1100];
    for (struct dirent *e; (e = readdir(d));) {
        const char *s = e->d_name; const size_t l = strlen(s);
        if (l < 40 || l > 44 || strncmp(s, "nc_", 3) || strspn(s + 3, "0123456789abcdef") != 16 || s[19] != '_'
            || strspn(s + 20, "0123456789abcdef") != 16 || (strcmp(s + 36, ".bin") && strcmp(s + 36, ".bin.tmp"))) continue;
        snprintf(p, sizeof p, "%s/%s", g_pd, s); if (stat(p, &st) || !S_ISREG(st.st_mode)) continue;
        all += (double)st.st_size; if (!strcmp(p, keep)) continue;
        if (n == room) { NcPdFile *g = realloc(f, (size_t)(room ? 2 * room : 32) * sizeof *f); if (!g) break; f = g; room = room ? 2 * room : 32; }
        f[n].used = st.st_mtime; f[n].bytes = (double)st.st_size; memcpy(f[n++].path, p, sizeof p);
    }
    closedir(d); if (n) qsort(f, (size_t)n, sizeof *f, nc_pd_older);
    for (int i = 0; i < n && all > nc_pd_cap(); i++) if (!remove(f[i].path)) all -= f[i].bytes;
    free(f);
}
static void *nc_pd_writer(void *a) {
    NcPdJob *j = a; NcPdHead h; memcpy(&h, j->buf, sizeof h); h.sum = nc_pd_sum(j->buf + sizeof h, j->n - sizeof h, h.id); memcpy(j->buf, &h, sizeof h);
    FILE *f = coli_own_fopen_tmp(j->path); if (!f) { nc_pd_mkdir(g_pd); f = coli_own_fopen_tmp(j->path); }
    int ok = f && fwrite(j->buf, 1, j->n, f) == j->n; if (f) ok = !fclose(f) && ok;
    ok = ok && !coli_own_replace(j->path);
    fprintf(stderr, "[PREFIX] disk: a system prompt of %d tokens %s %s (%.1f MiB)\n", h.P, ok ? "kept in" : "not written to", j->path, j->n / 1048576.0);
    if (ok) nc_pd_trim(j->path); else { char *t = coli_own_tmp_name(j->path); if (f && t) remove(t); free(t); }
    free(j->buf); free(j); return NULL;
}
static void nc_pd_join(void) { if (g_pd_busy) { pthread_join(g_pd_th, NULL); g_pd_busy = 0; } }
static void nc_pd_write(const int *ids, int P) {   /* the state stands at P, where the system prompt ends */
    ColiPsPart *parts = xm((size_t)M.nb * 4 * sizeof *parts); const int np = nc_ps_parts(parts); NcPdJob *j = NULL; struct stat sb;
    if (nc_pd_ready(parts, np)) {
        NcPdHead h = {"NCPREF1", g_pd_id, coli_ps_span(parts, np, P), nc_ps_state(NULL, 1), 0, P, np};
        const size_t n = sizeof h + (size_t)P * 4 + h.rows + h.state; const double avail = compat_mem_available_gb() * 1024.0;
        j = xm(sizeof *j); j->n = n; j->buf = NULL; nc_pd_path(j->path, sizeof j->path, ids, P);
        if (stat(j->path, &sb) && (double)n <= nc_pd_cap() && (avail < 0 || avail - n / 1048576.0 >= COLI_PS_RAM_FLOOR_MB)) j->buf = malloc(n);
        if (j->buf) {
            char *b = j->buf; memcpy(b, &h, sizeof h); b += sizeof h; memcpy(b, ids, (size_t)P * 4); b += (size_t)P * 4;
            coli_ps_rows(parts, np, 0, P, b, 1); nc_ps_state(b + h.rows, 1);
            nc_pd_join(); if (pthread_create(&g_pd_th, NULL, nc_pd_writer, j)) nc_pd_writer(j); else g_pd_busy = 1;
        } else free(j);
    }
    free(parts);
}
/* ids' system prompt from its file, when it reaches past the `held` positions the slot goes on from: its rows and state put
 * in place and given to the store. The positions now held; 0 when nothing (the state as it was) */
static int nc_pd_take(const int *ids, int n, int held) {
    const int P = g_ps.on ? nc_pd_system(ids, n) : 0; if (!P) return 0;
    ColiPsPart *parts = xm((size_t)M.nb * 4 * sizeof *parts); const int np = nc_ps_parts(parts); int got = 0;
    if (nc_pd_ready(parts, np)) {
        char path[1100]; nc_pd_path(path, sizeof path, ids, P); nc_pd_join();
        FILE *f = held < P ? coli_own_fopen(path, "rb") : NULL; const double t0 = now();
        if (f) {
            NcPdHead h; const size_t rows = coli_ps_span(parts, np, P), state = nc_ps_state(NULL, 1), body = (size_t)P * 4 + rows + state;
            int ok = fread(&h, 1, sizeof h, f) == sizeof h && !memcmp(h.magic, "NCPREF1", 8) && h.id == g_pd_id && h.P == P && h.np == np && h.rows == rows && h.state == state;
            char *b = ok ? malloc(body) : NULL; const int mem = !ok || b;
            ok = b && fread(b, 1, body, f) == body && fgetc(f) == EOF && nc_pd_sum(b, body, g_pd_id) == h.sum && !memcmp(b, ids, (size_t)P * 4);
            fclose(f);
            if (ok) {
                state_op(g_ps_cuda, 0); coli_ps_rows(parts, np, 0, P, b + (size_t)P * 4, 0); nc_ps_state(b + (size_t)P * 4 + rows, 0); got = P;
                fprintf(stderr, "[PREFIX] disk: a system prompt of %d tokens from %s in %.2f s\n", P, path, now() - t0);
            } else if (mem) { fprintf(stderr, "[PREFIX] disk: %s is not whole: deleted\n", path); remove(path); }
            free(b);
        }
        if (got || held >= P) utime(path, NULL);   /* its last use */
    }
    free(parts);
    if (got) nc_ps_save(ids, got);
    return got;
}
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static double rand01(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (double)(g_rng >> 11) / 9007199254740992.0; }
static int pick(const int *best, const float *bv, int K, float temp, float top_p) {
    if (!(temp > 1e-6f) || K < 2) return best[0];
    double p[16], sum = 0;
    for (int k = 0; k < K; k++) { p[k] = exp((double)(bv[k] - bv[0]) / temp); sum += p[k]; }
    int n = K; double acc = 0;
    if (top_p > 0.f && top_p < 1.f) for (int k = 0; k < K; k++) { acc += p[k] / sum; if (acc >= top_p) { n = k + 1; break; } }
    double tot = 0; for (int k = 0; k < n; k++) tot += p[k];
    double r = rand01() * tot;
    for (int k = 0; k < n; k++) { r -= p[k]; if (r <= 0) return best[k]; }
    return best[n - 1];
}
static double rss_gb(void) { return compat_rss_gb(); }
static int serve_poll_cancel(ColiServeWireProfile *prof, const char *id) {
    int r = 0;
    while (!r && coli_serve_stdin_ready()) {
        ColiServeCommand ctl; memset(&ctl, 0, sizeof ctl);
        ColiServeReadResult rr = coli_serve_read_command(stdin, prof, &ctl);
        if (rr == COLI_SERVE_READ_OK) {
            if (strcmp(ctl.id, id) == 0) {
                if (ctl.kind == COLI_SERVE_COMMAND_CANCEL) r = 1;
                else if (ctl.kind == COLI_SERVE_COMMAND_STOP) r = 2;
            }
            coli_serve_command_dispose(&ctl);
        } else {
            coli_serve_command_dispose(&ctl);
            if (rr == COLI_SERVE_READ_EOF || rr == COLI_SERVE_READ_BAD_FRAME) break;
        }
    }
    return r;
}
/* ---- pictures: the IMAGE frame's patches (openai_server.py's expand_nemochonk_images) through the vision tower,
 * its rows read in place of the prompt's [IMG] tokens. The tower is loaded at the first
 * picture, on the CPU, nothing of it beside the model on the card; a picture's rows are kept by its pixels, so the
 * next turn of a conversation (which sends its pictures again) costs the tower nothing; and the state goes on past
 * a picture only when the prompt holds the same picture at the same place ---- */
#define NC_IMG 10
static int g_cuda;   /* SERVE on the card */
static MistralVision g_ncv; static int g_ncv_tried;
static struct { float *pix; uint64_t bytes, digest; int gh, gw; char id[COLI_SERVE_ID_CAP]; } g_img;   /* the IMAGE frame waiting for its SUBMIT */
/* the waiting picture goes: its request was refused, or another request came (#3568) */
static void nc_img_drop(void) { free(g_img.pix); g_img.pix = NULL; g_img.id[0] = 0; }
static struct { float *rows; uint64_t digest; int gh, gw, n; } g_rows;          /* the last picture's rows */
static uint64_t nc_digest(const void *p, size_t n, int gh, int gw) {           /* FNV-1a over the patches and the grid */
    uint64_t h = 1469598103934665603ull ^ ((uint64_t)gh << 32 | (uint32_t)gw);
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
#ifdef NC_CUDA
static int nc_vis_mm(MvMat *w, float *y, const float *x, int S) {
    if (w->type != GQ_BF16 && w->type != GQ_F32) return 0;
    return nc_cuda_vis_mm(w->data, w->type == GQ_BF16, w->O, w->I, x, S, y);
}
#endif
static int nc_has_tower(void) {
    if (getenv("NC_VISION") && !atoi(getenv("NC_VISION"))) return 0;
    char p[1200]; snprintf(p, sizeof p, "%s/mmproj.gguf", g_dir);
    FILE *f = fopen(p, "rb"); if (!f) return 0;
    fclose(f); return 1;
}
/* the rows of the waiting picture placed at the prompt's [IMG] tokens: M.vis_map over ids[0, n). *first: the first
 * [IMG]; *digest the picture's. NULL, or why not (the gateway's error) */
static const char *nc_place_picture(const int *ids, int n, int *map, int *first, uint64_t *digest) {
    if (!g_ncv_tried) {
        g_ncv_tried = 1;
        char p[1200]; snprintf(p, sizeof p, "%s/mmproj.gguf", g_dir);
        const double t0 = now();
        if (mistral_vision_load(&g_ncv, p, M.dim, M.eps) == 0)
            fprintf(stderr, "nemochonk: the vision tower, %d layers of %d, loaded in %.1f s\n", g_ncv.depth, g_ncv.hidden, now() - t0);
    }
    if (!g_ncv.ready) return "this engine's vision tower did not load (mmproj.gguf)";
    const int mg = g_ncv.merge, pd = g_ncv.in_ch * g_ncv.patch * g_ncv.patch;
    if (g_img.gh % mg || g_img.gw % mg || g_img.bytes != (uint64_t)g_img.gh * g_img.gw * pd * sizeof(float))
        return "IMAGE_BYTES the picture's bytes do not match its grid";
    const int rows = (g_img.gh / mg) * (g_img.gw / mg);
    int slots = 0; *first = -1;
    for (int i = 0; i < n; i++) if (ids[i] == NC_IMG) { if (*first < 0) *first = i; map[i] = slots++; } else map[i] = -1;
    if (slots != rows) {
        fprintf(stderr, "nemochonk: the prompt has %d [IMG] tokens, the picture %d rows\n", slots, rows);
        return "BAD_IMAGE the prompt's [IMG] tokens do not match the picture";
    }
    *digest = g_img.digest;
    if (g_rows.rows && g_rows.digest == g_img.digest && g_rows.gh == g_img.gh && g_rows.gw == g_img.gw) return NULL;
    free(g_rows.rows); memset(&g_rows, 0, sizeof g_rows);
    g_rows.rows = malloc((size_t)rows * M.dim * sizeof(float));
    if (!g_rows.rows) return "BAD_IMAGE no memory for the picture's rows";
    const double t0 = now();
#ifdef NC_CUDA
    /* the tower's products on the card unless NC_VISION_GPU=0 */
    mv_device_mm = g_cuda && !(getenv("NC_VISION_GPU") && !atoi(getenv("NC_VISION_GPU"))) ? nc_vis_mm : NULL;
    mv_device_attn = mv_device_mm ? nc_cuda_vis_attn : NULL;
#endif
    const int got = mistral_vision_forward(&g_ncv, g_img.pix, g_img.gh, g_img.gw, g_rows.rows);
#ifdef NC_CUDA
    if (mv_device_mm) nc_cuda_vis_free();
#endif
    if (got != rows) { free(g_rows.rows); g_rows.rows = NULL; return "BAD_IMAGE the vision tower failed"; }
    fprintf(stderr, "nemochonk: a picture of %d x %d patches, %d rows, the tower %.2f s%s\n", g_img.gh, g_img.gw, rows,
            now() - t0, mv_device_mm ? " (its products on the card)" : "");
    const char *dump = getenv("NC_VISION_DUMP");   /* the rows, raw f32, for a check against a reference */
    if (dump && *dump) { FILE *f = fopen(dump, "wb"); if (f) { fwrite(g_rows.rows, sizeof(float), (size_t)rows * M.dim, f); fclose(f); } }
    g_rows.digest = g_img.digest; g_rows.gh = g_img.gh; g_rows.gw = g_img.gw; g_rows.n = rows;
    return NULL;
}

/* ids[i, to) read into the state, in chunks on the card, a CANCEL polled between; else, or without room for the chunks'
 * workspace, a token at a time. The position reached */
static int serve_read(int cuda, const int *ids, int i, int to, float *lg, int K, int *best, float *bv,
                      ColiServeWireProfile *prof, const char *id, int *cancelled) {
#ifdef NC_CUDA
    const char *e = getenv("NC_PREFILL");
    if (cuda && to - i > 8 && (!e || atoi(e))) {
        const int CH = 8192;
        while (i < to && !(*cancelled = serve_poll_cancel(prof, id))) {
            nc_cuda_prefill(&M, ids + i, to - i < CH ? to - i : CH);
            if (M.pos == i) break;
            i = M.pos;
        }
    }
#endif
    for (int k = 0; i < to && !*cancelled; i++, k++) {
        if (!(k & 255) && (*cancelled = serve_poll_cancel(prof, id))) break;
        step(cuda, ids[i], lg, K, best, bv);
    }
    return i;
}

static void serve_logits(const int *best, const float *bv) {   /* COLI_LOGIT_DUMP: coli_logit_dump's line, from the step's best 5 */
    fprintf(stderr, "[LOGITS]");
    for (int k = 0; k < 5; k++) fprintf(stderr, " %d:%.6f", best[k], bv[k]);
    fprintf(stderr, "\n");
}

static int run_serve(Tok *T, int cuda, const char *usage) {
    coli_serve_stdio_init();
    g_cuda = g_ps_cuda = cuda;
    const char *pe = getenv("COLI_KV_PREFIX");
    const int reuse = !(pe && *pe == '0'), plog = getenv("COLI_PREFIX_LOG") != NULL, ldump = getenv("COLI_LOGIT_DUMP") != NULL;
    int ps_ready = 0, kept = 0;   /* the store set up; the positions of the slot's conversation it holds */
    const int vision = nc_has_tower();
    if (!coli_serve_write_ready_caps(stdout, rss_gb(), vision ? "vision=1" : "vision=0")) return 1;
    ColiServeWireProfile prof; memset(&prof, 0, sizeof prof);
    prof.max_header_bytes = 4096; prof.max_payload_bytes = 64ULL << 20; prof.require_exact_lf = 1; prof.require_finite_sampling = 1;
    int *ids = xm((size_t)(M.ctx + 16) * 4), *fed = xm((size_t)(M.ctx + 16) * 4), *ck = xm((size_t)(M.ctx + 16) * 4);
    int nfed = 0, nck = -1;   /* what the state has read; the prompt the checkpoint ends (-1 none) */
    int *vmap = xm((size_t)(M.ctx + 16) * 4);
    int pic_at = -1; uint64_t pic_dg = 0;   /* the picture the state has read: its first [IMG], its digest (-1 none) */
    float *lg = xm((size_t)M.out.O * 4);
    char out[512];
    for (;;) {
        ColiServeCommand cmd; memset(&cmd, 0, sizeof cmd);
        ColiServeReadResult rr = coli_serve_read_command(stdin, &prof, &cmd);
        if (rr == COLI_SERVE_READ_EOF) break;
        if (rr == COLI_SERVE_READ_IGNORED) continue;
        if (rr != COLI_SERVE_READ_OK) { nc_img_drop(); coli_serve_write_error(stdout, cmd.id[0] ? cmd.id : "0", "BAD_REQUEST"); coli_serve_command_dispose(&cmd); continue; }
        if (cmd.kind == COLI_SERVE_COMMAND_STOP || cmd.kind == COLI_SERVE_COMMAND_CANCEL) { coli_serve_command_dispose(&cmd); continue; }
        if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) {   /* the picture waits for its SUBMIT */
            if (!vision) coli_serve_write_error(stdout, cmd.id, "this engine has no vision tower; images are not supported");
            else {
                if (g_img.pix) fprintf(stderr, "nemochonk: a second picture before its SUBMIT; the first dropped\n");
                free(g_img.pix);
                g_img.bytes = cmd.payload_bytes; g_img.gh = cmd.grid_h; g_img.gw = cmd.grid_w;
                g_img.pix = (float *)coli_serve_command_take_payload(&cmd);
                g_img.digest = g_img.pix ? nc_digest(g_img.pix, (size_t)g_img.bytes, g_img.gh, g_img.gw) : 0;
                snprintf(g_img.id, sizeof g_img.id, "%s", cmd.id);
            }
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind != COLI_SERVE_COMMAND_SUBMIT) { nc_img_drop(); coli_serve_write_error(stdout, cmd.id[0] ? cmd.id : "0", "UNSUPPORTED_COMMAND"); coli_serve_command_dispose(&cmd); continue; }
        if (g_img.pix && strcmp(g_img.id, cmd.id)) {   /* a picture is its own request's only */
            fprintf(stderr, "nemochonk: the picture of request %s dropped: request %s came instead\n", g_img.id, cmd.id);
            nc_img_drop();
        }
        int n = tok_encode(T, (const char *)cmd.payload, (int)cmd.payload_bytes, ids, M.ctx + 1);
        if (n < 1) { nc_img_drop(); coli_serve_write_error(stdout, cmd.id, "EMPTY_PROMPT"); coli_serve_command_dispose(&cmd); continue; }
        if (n >= M.ctx) {
            if (n > M.ctx) {   /* the encode stopped at ctx + 1: the prompt's whole count, for the client (#3578) */
                int *all = (int *)malloc(((size_t)cmd.payload_bytes + 16) * sizeof(int));
                if (all) { n = tok_encode(T, (const char *)cmd.payload, (int)cmd.payload_bytes, all, (int)cmd.payload_bytes + 16); free(all); }
            }
            nc_img_drop();
            char msg[128]; snprintf(msg, sizeof msg, "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d", n, cmd.max_tokens, M.ctx);
            coli_serve_write_error(stdout, cmd.id, msg); coli_serve_command_dispose(&cmd); continue;
        }
        if (cmd.has_seed) g_rng = cmd.seed * 0x9E3779B97F4A7C15ull + 1;
        int budget = cmd.max_tokens; if (budget > M.ctx - n) budget = M.ctx - n; if (budget < 0) budget = 0;
        int at = -1; uint64_t dg = 0;   /* this prompt's picture */
        if (g_img.pix) {
            const char *why = nc_place_picture(ids, n, vmap, &at, &dg);
            nc_img_drop();
            if (why) { coli_serve_write_error(stdout, cmd.id, why); coli_serve_command_dispose(&cmd); continue; }
        }
        /* where the state starts: at least the prompt's last token is read again, for its logits. Past a picture
         * only when the state read the same one at the same place: else the same [IMG] ids stand for other rows */
        int lim = n;
        if (at != pic_at || dg != pic_dg) { if (at >= 0) lim = at; if (pic_at >= 0 && pic_at < lim) lim = pic_at; }
        int from = 0;
        if (!ps_ready) { ps_ready = 1; coli_ps_init_env(&g_ps, !reuse, compat_mem_available_gb() * 1024.0); }
        if (reuse && nfed > 0 && nfed < n && nfed <= lim && !memcmp(fed, ids, (size_t)nfed * 4)) from = nfed;
        else if (reuse && nck > 0 && nck < n && nck <= lim && !memcmp(ck, ids, (size_t)nck * 4)) { state_op(cuda, 2); from = nck; }
        else {
            if (pic_at < 0) nc_ps_leave(fed, nfed, ck, nck, kept);
            state_op(cuda, 0); kept = 0;
        }
        if (at < 0) {   /* the store's, when it reaches further */
            int same = 0; while (same < nfed && same < lim && fed[same] == ids[same]) same++;
            const int got = nc_ps_take(ids, n, from, same);
            if (got) from = kept = got;
            const int disk = nc_pd_take(ids, n, from); if (disk) from = kept = disk;
        }
        if (plog) fprintf(stderr, "[PREFIX] %s %d of %d prompt tokens\n", from ? "reusing" : "no reuse,", from, n);
        pic_at = at; pic_dg = dg;
        if (at >= 0) { M.vis_rows = g_rows.rows; M.vis_map = vmap; M.vis_len = n; }
        M.pos = from;
        coli_serve_write_accept(stdout, cmd.id, n);
        int best[16], K = cmd.temperature > 1e-6f ? 16 : ldump ? 5 : 1; float bv[16];
        const double t0 = now();
        /* the prompt but its last token, in pieces where its messages start ([INST]; [/INST] opens the reply), each kept */
        static const int opens[2] = {3, 4};
        int cancelled = 0, i = from, marks[2];
        const int nm = g_ps.on && at < 0 ? coli_ps_marks(ids, n, from, g_ps.B, opens, 2, marks) : 0;
        for (int k = 0; k < nm && !cancelled; k++) {
            i = serve_read(cuda, ids, i, marks[k], lg, K, best, bv, &prof, cmd.id, &cancelled);
            if (!cancelled && nc_ps_save(ids, i)) { kept = i; if (i == nc_pd_system(ids, n)) nc_pd_write(ids, i); }
        }
        if (!cancelled) i = serve_read(cuda, ids, i, n - 1, lg, K, best, bv, &prof, cmd.id, &cancelled);
        if (!cancelled) serve_read(cuda, ids, i, n, lg, K, best, bv, &prof, cmd.id, &cancelled);
        M.vis_rows = NULL; M.vis_map = NULL; M.vis_len = 0;   /* the answer's tokens are text */
        nfed = cancelled ? 0 : n; if (!cancelled) memcpy(fed, ids, (size_t)n * 4);
        if (!cancelled) { state_op(cuda, 1); memcpy(ck, ids, (size_t)n * 4); nck = n; }   /* the checkpoint: the prompt's end */
        else { nck = -1; kept = 0; pic_at = -1; pic_dg = 0; state_op(cuda, 0); M.pos = 0; }
        const double t1 = now();
        int gen = 0, eos = 0;
        for (int s = 0; s < budget && !cancelled; s++) {
            if ((cancelled = serve_poll_cancel(&prof, cmd.id))) break;
            if (ldump) serve_logits(best, bv);
            const int tk = pick(best, bv, K, cmd.temperature, cmd.top_p);
            if (tk == 2) { eos = 1; break; }   /* </s> */
            const int nb = tok_decode(T, &tk, 1, out, (int)sizeof out);
            if (nb > 0) coli_serve_write_data(stdout, cmd.id, out, (size_t)nb);
            gen++;
            if (s + 1 < budget && M.pos < M.ctx) { step(cuda, tk, lg, K, best, bv); fed[nfed++] = tk; }
        }
        if (cancelled == 1) { nfed = 0; nck = -1; kept = 0; pic_at = -1; pic_dg = 0; state_op(cuda, 0); M.pos = 0; }
        const double el = now() - t1;
        ColiServeDone done; memset(&done, 0, sizeof done);
        done.completion_tokens = gen; done.tokens_per_second = gen > 0 && el > 0 ? gen / el : 0.0;
        done.cache_hit_percent = 100.0; done.rss_gb = rss_gb(); done.prompt_tokens = n;
        done.length_limited = !eos && !cancelled && gen >= budget && budget > 0;
        coli_serve_write_done(stdout, cmd.id, &done);
        fprintf(stderr, "nemochonk serve: %d prompt tokens (%d read again from %d) in %.2f s, %d answer tokens %.2f tok/s\n",
                n, n - from, from, t1 - t0, gen, done.tokens_per_second);
#ifdef NC_CUDA
        if (cuda && usage) nc_cuda_save_usage(&M, usage);   /* after the answer went out: Ctrl-C and a service's stop reach this process before the gateway closes its stdin */
#endif
        coli_serve_command_dispose(&cmd);
    }
    nc_pd_join(); coli_ps_report(&g_ps); coli_ps_clear(&g_ps);
    free(ids); free(fed); free(ck); free(lg); free(vmap);
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = NULL, *prompt = NULL, *idarg = NULL, *pfile = NULL, *chat = NULL; int ngen = 16, top = 5, cuda = 0, mtp_depth = 0; double cache_gb = 0;
    M.ctx = 8192;
    coli_env_check(CE_NEMOCHONK, "nemochonk");
    /* SERVE=1 (the gateway): the model SNAP, the context CTX, the card unless COLI_CUDA=0 (argv[1] is the cap) */
    const int serve = getenv("SERVE") && atoi(getenv("SERVE"));
    if (serve) {
        dir = getenv("SNAP");
        if (getenv("CTX") && atoi(getenv("CTX")) > 0) M.ctx = atoi(getenv("CTX"));
#ifdef NC_CUDA
        cuda = !(getenv("COLI_CUDA") && !strcmp(getenv("COLI_CUDA"), "0"));
#ifdef __APPLE__
        if (getenv("COLI_METAL") && !strcmp(getenv("COLI_METAL"), "0")) cuda = 0;   /* the Apple GPU's switch, as the other engines' */
#endif
#endif
        if (getenv("NC_CACHE_GB")) cache_gb = atof(getenv("NC_CACHE_GB"));
    }
    for (int i = 1; i < argc && !serve; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) pfile = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) M.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat") && i + 1 < argc) chat = argv[++i];
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) idarg = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cuda")) cuda = 1;
        else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) cache_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--mtp-check") && i + 1 < argc) mtp_depth = atoi(argv[++i]);
    }
    if (pfile) {
        FILE *f = fopen(pfile, "rb"); if (!f) { fprintf(stderr, "nemochonk: cannot read %s\n", pfile); return 2; }
        fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
        char *b = xm((size_t)l + 1); if (fread(b, 1, (size_t)l, f) != (size_t)l) l = 0; b[l] = 0; fclose(f); prompt = b;
    }
    if (M.ctx < 64) M.ctx = 64;
    if (!dir || (!serve && !prompt && !idarg && !chat)) { fprintf(stderr, "usage: nemochonk --model DIR (--prompt TEXT | --ids 1,2,3) [-n N] [--top K]\n"); return 2; }
    double t0 = now();
    load(dir); g_dir = dir;
    Tok T; char tp_[1024]; snprintf(tp_, sizeof tp_, "%s/tokenizer.json", dir); tok_load(&T, tp_);
    fprintf(stderr, "nemochonk: %d blocks, %d experts top %d, loaded in %.1f s\n", M.nb, M.nexp, M.topk, now() - t0);
    char usage[1100]; snprintf(usage, sizeof usage, "%s/.nc_usage", dir);   /* run_serve's too, on the CPU build */
#ifdef NC_CUDA
    const int mtp_w = getenv("NC_MTP") ? atoi(getenv("NC_MTP")) : 0;   /* MTP drafts on the card: drafts a round (1); 0 off */
    if (cuda && mtp_w > 0) { mtp_load(); if (!g_mtp_on) { fprintf(stderr, "nemochonk: the checkpoint has no MTP head\n"); return 2; } }
#ifdef NC_GPU_DLL
#ifdef __APPLE__
    if (cuda && g_gg) {   /* libnemochonk_metal.dylib reads the engine's container: a GGUF's experts are ggml rows it does not take */
        fprintf(stderr, "nemochonk: a GGUF runs on the CPU here (the Metal library reads the engine's own container)\n");
        if (!serve) return 1;
        cuda = 0;
    }
#endif
    if (cuda && !nc_gpu_load()) {
        if (!serve) return 1;
        cuda = 0;   /* the gateway's engine still serves, on the CPU */
    }
#endif
    if (cuda) nc_gg_for_card();   /* a GGUF's dense matrices in the formats the card's kernels read */
    if (cuda && nc_cuda_init(&M, cache_gb)) {
        if (!serve) { fprintf(stderr, "nemochonk: --cuda, but no card\n"); return 1; }
        fprintf(stderr, "nemochonk: no CUDA card, the CPU\n"); cuda = 0;   /* the gateway's engine still serves */
    }
    if (cuda && !getenv("NC_NO_WARM")) nc_cuda_warm(&M, usage);
#else
    (void)cache_gb;
    if (cuda) { fprintf(stderr, "nemochonk: built without CUDA (NC_CUDA)\n"); return 2; }
#endif
    if (top > 16) top = 16;
#ifdef NC_CUDA
    {   /* (NC_PF_WARM) a 128-token prompt and one step at load, the state then cleared: the first request finds the
         * card's kernels loaded, the prompt's buffers made and the step's graphs captured, as a server's second does */
        const char *e = getenv("NC_PF_WARM");
        if (cuda && !(e && *e == '0') && M.ctx >= 256 && !(getenv("NC_PREFILL") && !atoi(getenv("NC_PREFILL")))) {
            const double t0 = now(); int wt[129], b[16]; float v[16];
            for (int i = 0; i < 129; i++) wt[i] = 1000 + (i * 37) % 4096;
            nc_cuda_prefill(&M, wt, 128);
            step(cuda, wt[128], NULL, top, b, v);
            state_op(cuda, 0); M.pos = 0;
            fprintf(stderr, "nemochonk: the prompt's path warmed in %.0f ms (NC_PF_WARM=0: not)\n", (now() - t0) * 1e3);
        }
    }
#endif
    if (mtp_depth > 0) {   /* --mtp-check D: the head's D drafts at every position against the tokens that follow (CPU) */
        if (cuda) { fprintf(stderr, "nemochonk: --mtp-check runs on the CPU only\n"); return 2; }
        mtp_load();
        if (!g_mtp_on) { fprintf(stderr, "nemochonk: the checkpoint has no MTP head\n"); return 2; }
        if (mtp_depth > 8) mtp_depth = 8;
        g_hf = xm((size_t)M.dim * 4);
    }
    if (serve) return run_serve(&T, cuda, getenv("NC_NO_USAGE_SAVE") ? NULL : usage);
    if (chat) return chat_run(chat, &T, cuda, ngen);
    int *ids = (int *)xm((size_t)M.ctx * 4), n = 0;
    if (idarg) { for (const char *p = idarg; *p && n < M.ctx;) { ids[n++] = atoi(p); p = strchr(p, ','); if (!p) break; p++; } }
    else {   /* NC_INST=1: the prompt in the chat template, <s>[INST] the prompt [/INST] */
        const int inst = getenv("NC_INST") && atoi(getenv("NC_INST"));
        ids[n++] = 1; if (inst) ids[n++] = 3;
        n += tok_encode(&T, prompt, (int)strlen(prompt), ids + n, M.ctx - n - 1);
        if (inst) ids[n++] = 4;
    }
    if (n < 64) { printf("token:"); for (int i = 0; i < n; i++) printf(" %d", ids[i]); printf("\n"); }
    float *lg = xm((size_t)M.out.O * 4);
    double tp0 = now();
    int best[16]; float bv[16]; const int K = top;
    int i0 = 0;
#ifdef NC_CUDA
    { const char *e = getenv("NC_PREFILL"); if (cuda && n > 8 && (!e || atoi(e))) { nc_cuda_prefill(&M, ids, n - 1); i0 = M.pos; } }   /* (what it read: nothing without room for its workspace) */
    const double tpf = now();
#else
    const double tpf = now();
#endif
    int *dr = mtp_depth ? (int *)xm((size_t)M.ctx * 8 * 4) : NULL;   /* position t's drafts of tokens t + 2 .. */
    float *hd = mtp_depth ? xm((size_t)M.dim * 4) : NULL, *lgd = mtp_depth ? xm((size_t)M.out.O * 4) : NULL;
    double tm = 0;
#define MTP_DRAFT(t, next) do { if (dr) { const double a_ = now(); memcpy(hd, g_hf, (size_t)M.dim * 4); int tk_ = (next); \
        for (int d_ = 0; d_ < mtp_depth; d_++) { tk_ = mtp_step(hd, tk_, (t) + d_, lgd); dr[(size_t)(t) * 8 + d_] = tk_; } tm += now() - a_; } } while (0)
    const int mtp_from = getenv("NC_MTP_TAIL") ? n - atoi(getenv("NC_MTP_TAIL")) : 0;   /* (measurement: the head's K/V only for the prompt's last tokens) */
    for (int i = i0; i < n; i++) { step(cuda, ids[i], lg, K, best, bv); if (i >= mtp_from) MTP_DRAFT(i, i + 1 < n ? ids[i + 1] : best[0]); }
    const int np = n;
    double tp1 = now(); int gen = 0;
#ifdef NC_CUDA
    int lw = getenv("NC_LOOKUP") ? atoi(getenv("NC_LOOKUP")) : 0;   /* the verify window (2..6): prompt-lookup drafts; 0 off */
    if (lw > 6) lw = 6;
    if (cuda && M.mtp && !dr) {   /* greedy with the MTP head's drafts (depth 1): a round verifies the pending token and the draft */
        long rounds = 0, kept = 0;
        int s = 0, P = n - 1;   /* the prompt's last token was stepped: its state is the head's input with the first answer token */
        int dft = nc_cuda_mtp(&M, &best[0], 1, P);
        while (s < ngen && n < M.ctx) {
            ids[n++] = best[0]; s++; P = n - 1;
            if (s >= ngen || n >= M.ctx) break;
            if (s + 1 >= ngen || n + 1 >= M.ctx) { step(cuda, best[0], lg, 1, best, bv); gen++; continue; }
            int tk[2] = {best[0], dft}, o[2]; float ov[2];
            double t0 = now();
            nc_cuda_forward_t(&M, tk, 2, 1, o, ov, 1);
            g_t_ver += now() - t0; t0 = now();
            rounds++;
            if (o[0] == dft) {   /* both kept: the head over the two positions, the second's draft the next */
                nc_cuda_keep(&M, 2); kept++; gen += 2;
                ids[n++] = dft; s++;
                int mt[2] = {dft, o[1]}; dft = nc_cuda_mtp(&M, mt, 2, P);
                best[0] = o[1];
            } else {
                nc_cuda_keep(&M, 1); gen += 1;
                dft = nc_cuda_mtp(&M, &o[0], 1, P);
                best[0] = o[0];
            }
            g_t_mtp += now() - t0;
        }
        fprintf(stderr, "nemochonk mtp: %ld rounds, %ld drafts kept (%.1f%%); head %.3f s, verify %.3f s\n", rounds, kept, rounds ? 100.0 * kept / rounds : 0., g_t_mtp, g_t_ver);
        goto gen_done;
    }
    if (cuda && lw > 1 && !dr) {   /* greedy with drafts: a round feeds the pending token and its drafts in one verify step */
        const int lmin = getenv("NC_LOOKUP_MIN") ? atoi(getenv("NC_LOOKUP_MIN")) : 3;
        long rounds = 0, drafted = 0, kept = 0;
        int s = 0;
        while (s < ngen && n < M.ctx) {
            ids[n++] = best[0]; s++;
            if (s >= ngen || n >= M.ctx) break;
            int dft[6], nd = lookup_drafts(ids, n, lmin, lw - 1, dft);
            if (nd > ngen - s - 1) nd = ngen - s - 1;
            if (n + nd >= M.ctx) nd = M.ctx - n - 1;
            const int fake = getenv("NC_LOOKUP_FAKE") && atoi(getenv("NC_LOOKUP_FAKE"));   /* (measurement: a verify step every token) */
            if (nd <= 0 && fake) { nd = lw - 1; if (nd > ngen - s - 1) nd = ngen - s - 1; for (int q = 0; q < nd; q++) dft[q] = best[0]; }
            if (nd <= 0) { step(cuda, best[0], lg, 1, best, bv); gen++; continue; }
            int tk[6], o[6]; float ov[6]; tk[0] = best[0]; for (int j = 0; j < nd; j++) tk[j + 1] = dft[j];
            nc_cuda_forward_t(&M, tk, nd + 1, 1, o, ov, 1);
            int j = 0; while (j < nd && o[j] == dft[j]) j++;
            nc_cuda_keep(&M, j + 1);
            rounds++; drafted += nd; kept += j; gen += j + 1;
            for (int q = 0; q < j; q++) { ids[n++] = dft[q]; s++; }
            best[0] = o[j]; bv[0] = ov[j];
        }
        fprintf(stderr, "nemochonk lookup: %ld rounds, %ld drafts, %ld kept (%.1f%%)\n", rounds, drafted, kept, drafted ? 100.0 * kept / drafted : 0.);
        goto gen_done;
    }
#endif
    for (int s = 0; s < ngen && n < M.ctx; s++) {
        printf("[%d] top:", s);
        for (int k = 0; k < K; k++) { char buf[64]; int l = tok_decode(&T, &best[k], 1, buf, sizeof buf - 1); buf[l < 0 ? 0 : l] = 0; printf(" (%d %s %.3f)", best[k], buf, bv[k]); }
        printf("\n"); fflush(stdout);
        ids[n++] = best[0];
        if (s + 1 < ngen) { step(cuda, best[0], lg, K, best, bv); gen++; MTP_DRAFT(n - 1, best[0]); }
    }
#ifdef NC_CUDA
    gen_done:;
#endif
    double t2 = now();
    if (dr) {   /* from the prompt's last position: drafts d of position t against token t + 2 + d; the run of hits */
        long cnt = 0, hit[8] = {0}, runs = 0;
        for (int t = np - 1; t + 2 < n; t++) {
            cnt++; int run = 0;
            for (int d = 0; d < mtp_depth && t + 2 + d < n; d++) { if (dr[(size_t)t * 8 + d] != ids[t + 2 + d]) break; hit[d]++; run++; }
            runs += run;
        }
        fprintf(stderr, "nemochonk mtp: %ld positions, the first d drafts all right:", cnt);
        for (int d = 0; d < mtp_depth; d++) fprintf(stderr, " %d %.1f%%", d + 1, cnt ? 100.0 * hit[d] / cnt : 0.);
        fprintf(stderr, "; tokens a verify step %.2f; drafts %.2f s\n", cnt ? 1.0 + (double)runs / cnt : 0., tm);
    }
    const int from = n - gen - 1 > 64 ? n - gen - 1 : 1;   /* a long prompt: the answer only */
    char *txt = xm(1 << 20); int l = tok_decode(&T, ids + from, n - from, txt, (1 << 20) - 1); txt[l < 0 ? 0 : l] = 0;
    printf("testo: %s\n", txt);
    fprintf(stderr, "nemochonk: prompt %d tok in %.3f s, %d steps %.2f tok/s\n", n - gen - 1, tp1 - tp0, gen, gen ? gen / (t2 - tp1) : 0.);
    if (getenv("NC_PF_PROF") || getenv("NC_PF_TIME")) fprintf(stderr, "nemochonk: the prompt, its prefill %.1f ms, its last tokens one at a time %.1f ms\n", (tpf - tp0) * 1e3, (tp1 - tpf) * 1e3);
    if (g_scr_n) fprintf(stderr, "nemochonk: screen check: %lld tokens, %lld with other picks than the whole product\n", g_scr_n, g_scr_bad);
#ifdef NC_CUDA
    if (cuda) { char st[256]; nc_cuda_stats(st, sizeof st); fprintf(stderr, "nemochonk cuda: %s\n", st); if (!getenv("NC_NO_USAGE_SAVE")) nc_cuda_save_usage(&M, usage); }
#endif
    return 0;
}
