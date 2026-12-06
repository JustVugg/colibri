/* test_cuda_hy4c.cu -- Standalone CUDA unit tests for Hy4-Flash dense chain
 * kernels (c/cuda_hy4c.cuh) and CUDA Graph capture/replay (c/hy4_cuda_chain.h).
 *
 * Verifies every kernel against exact CPU float32 references matching c/hy4_flash.c
 * (max_abs_err < 1e-5), plus CUDA Graph capture + 10 dynamic-pos replays producing
 * bit-exact outputs compared to uncaptured execution.
 */
#include "../cuda_hy4c.cuh"
#include "../hy4_cuda_chain.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        exit(1);                                                             \
    }                                                                        \
} while (0)

/* Deterministic PRNG (xorshift64*) */
static uint64_t g_rng = 0x243f6a8885a308d3ULL;
static float rand_uniform(float lo, float hi) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    float u = (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static void fill_rand(std::vector<float> &v, float lo = -1.0f, float hi = 1.0f) {
    for (float &x : v) x = rand_uniform(lo, hi);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (std::isnan(d) || d > mx) mx = d;
    }
    return mx;
}

/* ---- CPU references (exact match to c/hy4_flash.c) -------------------------- */

static inline float cpu_sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float cpu_siluf(float x)    { return x / (1.0f + expf(-x)); }

static void cpu_rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; i++) out[i] = w ? (x[i] * inv * w[i]) : (x[i] * inv);
}

static void cpu_ihc_pre(const float *x_hc, const float *fn, const float *mix_in,
                        const float *scale, const float *base,
                        float *cur_out, float *post_out,
                        int hc, int D, float rms_eps, float hc_eps, float hc_mag) {
    int n_tot = hc * D;
    std::vector<float> mix(2 * hc, 0.0f);
    if (fn) {
        std::vector<float> flat(n_tot);
        cpu_rms_norm(flat.data(), x_hc, nullptr, n_tot, rms_eps);
        for (int r = 0; r < 2 * hc; r++) {
            float acc = 0.0f;
            for (int i = 0; i < n_tot; i++) acc += flat[i] * fn[(size_t)r * n_tot + i];
            mix[r] = acc;
        }
    } else {
        for (int r = 0; r < 2 * hc; r++) mix[r] = mix_in[r];
    }
    float pre[HY4C_MAX_HC];
    for (int h = 0; h < hc; h++) {
        pre[h]      = cpu_sigmoidf(mix[h]      * scale[0] + base[h])      + hc_eps;
        post_out[h] = cpu_sigmoidf(mix[hc + h] * scale[1] + base[hc + h]) * hc_mag + hc_eps;
    }
    memset(cur_out, 0, (size_t)D * sizeof(float));
    for (int h = 0; h < hc; h++) {
        for (int d = 0; d < D; d++) cur_out[d] += x_hc[(size_t)h * D + d] * pre[h];
    }
}

static void cpu_ihc_post(float *x_hc, const float *y, const float *post, int hc, int D) {
    for (int h = 0; h < hc; h++) {
        for (int d = 0; d < D; d++) x_hc[(size_t)h * D + d] += y[d] * post[h];
    }
}

static void cpu_ihc_head(const float *x_hc, const float *fn, const float *mix_in,
                         const float *scale, const float *base, float *cur_out,
                         int hc, int D, float rms_eps, float hc_eps) {
    int n_tot = hc * D;
    std::vector<float> mix(hc, 0.0f);
    if (fn) {
        std::vector<float> flat(n_tot);
        cpu_rms_norm(flat.data(), x_hc, nullptr, n_tot, rms_eps);
        for (int r = 0; r < hc; r++) {
            float acc = 0.0f;
            for (int i = 0; i < n_tot; i++) acc += flat[i] * fn[(size_t)r * n_tot + i];
            mix[r] = acc;
        }
    } else {
        for (int r = 0; r < hc; r++) mix[r] = mix_in[r];
    }
    memset(cur_out, 0, (size_t)D * sizeof(float));
    for (int h = 0; h < hc; h++) {
        float w = cpu_sigmoidf(mix[h] * scale[0] + base[h]) + hc_eps;
        for (int d = 0; d < D; d++) cur_out[d] += x_hc[(size_t)h * D + d] * w;
    }
}

static void cpu_rope_interleaved(float *x, int rope_dim, int pos, float theta) {
    int half = rope_dim / 2;
    for (int j = 0; j < half; j++) {
        float freq = 1.0f / powf(theta, (float)(2 * j) / (float)rope_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float a = x[2 * j], b = x[2 * j + 1];
        x[2 * j]     = a * c - b * s;
        x[2 * j + 1] = a * s + b * c;
    }
}

static void cpu_mla_decode(const float *q_abs, const float *q_pe, const float *kv_cache,
                           const float *sinks, const int *sel_toks, float *o_lat,
                           int nh, int kv_lora, int qk_rope, int q_pe_stride,
                           int is_swa, int swa_window, int kv_cap, int pos, int n_sel,
                           float kq_scale) {
    int kv_stride = kv_lora + qk_rope;
    int t_start = 0, n_att = 0;
    if (sel_toks) {
        n_att = n_sel;
    } else if (is_swa) {
        t_start = pos - swa_window + 1;
        if (t_start < 0) t_start = 0;
        n_att = pos - t_start + 1;
    } else {
        t_start = 0;
        n_att = pos + 1;
    }
    std::vector<float> sc(n_att > 0 ? n_att : 1);
    for (int h = 0; h < nh; h++) {
        const float *qa = q_abs + (size_t)h * kv_lora;
        const float *qp = q_pe  + (size_t)h * q_pe_stride;
        float sink = sinks ? sinks[h] : -1e30f;
        float lmax = sinks ? sink : -1e30f;
        for (int i = 0; i < n_att; i++) {
            int t = sel_toks ? sel_toks[i] : (t_start + i);
            int ts = is_swa ? (t % kv_cap) : t;
            const float *kc = kv_cache + (size_t)ts * kv_stride;
            const float *kp = kc + kv_lora;
            float dot = 0.0f;
            for (int r = 0; r < kv_lora; r++) dot += qa[r] * kc[r];
            for (int r = 0; r < qk_rope; r++) dot += qp[r] * kp[r];
            float s = dot * kq_scale;
            sc[i] = s;
            if (s > lmax) lmax = s;
        }
        double denom = sinks ? exp((double)(sink - lmax)) : 0.0;
        for (int i = 0; i < n_att; i++) {
            float e = expf(sc[i] - lmax);
            sc[i] = e;
            denom += (double)e;
        }
        float inv_d = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
        float *oh = o_lat + (size_t)h * kv_lora;
        memset(oh, 0, (size_t)kv_lora * sizeof(float));
        for (int i = 0; i < n_att; i++) {
            float p = sc[i] * inv_d;
            int t = sel_toks ? sel_toks[i] : (t_start + i);
            int ts = is_swa ? (t % kv_cap) : t;
            const float *kc = kv_cache + (size_t)ts * kv_stride;
            for (int r = 0; r < kv_lora; r++) oh[r] += p * kc[r];
        }
    }
}

static void cpu_router_topk_sigmoid(const float *logits, const float *bias,
                                    int *top_ids, float *top_w,
                                    int n_routed, int top_k,
                                    int norm_topk_prob, float routed_scale) {
    std::vector<uint8_t> used(n_routed, 0);
    for (int k = 0; k < top_k; k++) {
        int best_e = 0;
        float best_s = -1e30f;
        for (int e = 0; e < n_routed; e++) {
            if (used[e]) continue;
            float p = cpu_sigmoidf(logits[e]);
            float s = p + (bias ? bias[e] : 0.0f);
            if (s > best_s) { best_s = s; best_e = e; }
        }
        used[best_e] = 1;
        top_ids[k] = best_e;
        top_w[k] = cpu_sigmoidf(logits[best_e]);
    }
    if (norm_topk_prob) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; k++) sum += top_w[k];
        float inv = 1.0f / (sum + 1e-20f);
        for (int k = 0; k < top_k; k++) top_w[k] *= inv;
    }
    for (int k = 0; k < top_k; k++) top_w[k] *= routed_scale;
}

/* ---- Individual Kernel Tests ------------------------------------------------ */

static int test_ihc(void) {
    const int hc = 4, D = 1024, n_tot = hc * D;
    const float rms_eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f;

    std::vector<float> h_xhc(n_tot), h_fn(2 * hc * n_tot), h_hfn(hc * n_tot);
    std::vector<float> h_scale(2), h_base(2 * hc), h_y(D);
    fill_rand(h_xhc, -1.5f, 1.5f);
    fill_rand(h_fn, -0.05f, 0.05f);
    fill_rand(h_hfn, -0.05f, 0.05f);
    h_scale[0] = 0.8f; h_scale[1] = 1.2f;
    fill_rand(h_base, -0.5f, 0.5f);
    fill_rand(h_y, -1.0f, 1.0f);

    std::vector<float> ref_cur(D), ref_post(hc), ref_head(D);
    std::vector<float> ref_xhc_post = h_xhc;

    cpu_ihc_pre(h_xhc.data(), h_fn.data(), nullptr, h_scale.data(), h_base.data(),
                ref_cur.data(), ref_post.data(), hc, D, rms_eps, hc_eps, hc_mag);
    cpu_ihc_post(ref_xhc_post.data(), h_y.data(), ref_post.data(), hc, D);
    cpu_ihc_head(ref_xhc_post.data(), h_hfn.data(), nullptr, h_scale.data(), h_base.data(),
                 ref_head.data(), hc, D, rms_eps, hc_eps);

    float *d_xhc, *d_fn, *d_hfn, *d_scale, *d_base, *d_cur, *d_post, *d_y, *d_head;
    CUDA_CHECK(cudaMalloc(&d_xhc, n_tot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fn, 2 * hc * n_tot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hfn, hc * n_tot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base, 2 * hc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cur, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post, hc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_head, D * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_xhc, h_xhc.data(), n_tot * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fn, h_fn.data(), 2 * hc * n_tot * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hfn, h_hfn.data(), hc * n_tot * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale, h_scale.data(), 2 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), 2 * hc * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(hy4c_launch_ihc_pre(d_xhc, d_fn, nullptr, d_scale, d_base,
                                   d_cur, d_post, hc, D, rms_eps, hc_eps, hc_mag, 0));
    CUDA_CHECK(hy4c_launch_ihc_post(d_xhc, d_y, d_post, hc, D, 0));
    CUDA_CHECK(hy4c_launch_ihc_head(d_xhc, d_hfn, nullptr, d_scale, d_base,
                                    d_head, hc, D, rms_eps, hc_eps, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_cur(D), got_post(hc), got_xhc(n_tot), got_head(D);
    CUDA_CHECK(cudaMemcpy(got_cur.data(), d_cur, D * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post.data(), d_post, hc * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_xhc.data(), d_xhc, n_tot * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_head.data(), d_head, D * sizeof(float), cudaMemcpyDeviceToHost));

    float err_pre  = std::max(max_abs_diff(got_cur.data(), ref_cur.data(), D),
                              max_abs_diff(got_post.data(), ref_post.data(), hc));
    float err_post = max_abs_diff(got_xhc.data(), ref_xhc_post.data(), n_tot);
    float err_head = max_abs_diff(got_head.data(), ref_head.data(), D);

    printf("[%s] hy4c_ihc_pre_k  : max_abs_err = %.3e\n", (err_pre < 1e-5f) ? "PASS" : "FAIL", err_pre);
    printf("[%s] hy4c_ihc_post_k : max_abs_err = %.3e\n", (err_post < 1e-5f) ? "PASS" : "FAIL", err_post);
    printf("[%s] hy4c_ihc_head_k : max_abs_err = %.3e\n", (err_head < 1e-5f) ? "PASS" : "FAIL", err_head);

    cudaFree(d_xhc); cudaFree(d_fn); cudaFree(d_hfn); cudaFree(d_scale);
    cudaFree(d_base); cudaFree(d_cur); cudaFree(d_post); cudaFree(d_y); cudaFree(d_head);

    return (err_pre < 1e-5f && err_post < 1e-5f && err_head < 1e-5f) ? 0 : 1;
}

static int test_rope(void) {
    const int nh = 32, qk_nope = 128, qk_rope = 64, qk_dim = qk_nope + qk_rope;
    const float thetas[2] = { 10000000.0f, 10000.0f };
    const int positions[2] = { 137, 519 };
    float worst = 0.0f;

    for (int c = 0; c < 2; c++) {
        std::vector<float> h_q(nh * qk_dim), h_k(qk_rope);
        fill_rand(h_q, -2.0f, 2.0f);
        fill_rand(h_k, -2.0f, 2.0f);

        std::vector<float> ref_q = h_q, ref_k = h_k;
        for (int h = 0; h < nh; h++)
            cpu_rope_interleaved(ref_q.data() + (size_t)h * qk_dim + qk_nope, qk_rope, positions[c], thetas[c]);
        cpu_rope_interleaved(ref_k.data(), qk_rope, positions[c], thetas[c]);

        float *d_q, *d_k;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(hy4c_launch_rope_interleaved(d_q + qk_nope, nh, qk_dim, d_k,
                                                qk_rope, positions[c], nullptr, thetas[c], 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_q(h_q.size()), got_k(h_k.size());
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_k.data(), d_k, h_k.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float eq = max_abs_diff(got_q.data(), ref_q.data(), h_q.size());
        float ek = max_abs_diff(got_k.data(), ref_k.data(), h_k.size());
        worst = std::max(worst, std::max(eq, ek));

        cudaFree(d_q); cudaFree(d_k);
    }
    printf("[%s] hy4c_rope_interleaved_k (sparse 1e7 & SWA 1e4): max_abs_err = %.3e\n",
           (worst < 1e-5f) ? "PASS" : "FAIL", worst);
    return (worst < 1e-5f) ? 0 : 1;
}

static int test_mla_decode(void) {
    const int nh = 16, kv_lora = 512, qk_nope = 128, qk_rope = 64;
    const int qk_dim = qk_nope + qk_rope;
    const int kv_stride = kv_lora + qk_rope;
    const float kq_scale = 1.0f / sqrtf((float)qk_dim);

    /* Case A: Full causal + learnable sink (pos=63, kv_cap=128)
     * Case B: SWA ring wrap-around + learnable sink (swa_window=32, kv_cap=32, pos=75)
     * Case C: DSA sparse index mask + learnable sink (n_sel=20 out of 100) */
    float worst = 0.0f;

    for (int mode = 0; mode < 3; mode++) {
        int is_swa = (mode == 1) ? 1 : 0;
        int swa_win = (mode == 1) ? 32 : 512;
        int kv_cap = (mode == 1) ? 32 : 128;
        int pos = (mode == 0) ? 63 : ((mode == 1) ? 75 : 99);

        std::vector<float> h_qa(nh * kv_lora), h_qall(nh * qk_dim);
        std::vector<float> h_kv(kv_cap * kv_stride), h_sinks(nh);
        fill_rand(h_qa, -0.5f, 0.5f);
        fill_rand(h_qall, -0.5f, 0.5f);
        fill_rand(h_kv, -0.5f, 0.5f);
        fill_rand(h_sinks, -1.0f, 2.0f);

        std::vector<int> h_sel;
        if (mode == 2) {
            int picks[20] = { 0, 1, 2, 3, 12, 13, 14, 15, 40, 41, 42, 43, 64, 65, 66, 67, 96, 97, 98, 99 };
            h_sel.assign(picks, picks + 20);
        }

        std::vector<float> ref_o(nh * kv_lora);
        cpu_mla_decode(h_qa.data(), h_qall.data() + qk_nope, h_kv.data(),
                       h_sinks.data(), h_sel.empty() ? nullptr : h_sel.data(),
                       ref_o.data(), nh, kv_lora, qk_rope, qk_dim,
                       is_swa, swa_win, kv_cap, pos, (int)h_sel.size(), kq_scale);

        float *d_qa, *d_qall, *d_kv, *d_sinks, *d_o;
        int *d_sel = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qa, h_qa.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qall, h_qall.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o, ref_o.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qall, h_qall.data(), h_qall.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (!h_sel.empty()) {
            CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(hy4c_launch_mla_decode(
            d_qa, d_qall + qk_nope, d_kv, d_sinks, d_sel, d_o,
            nh, kv_lora, qk_rope, qk_dim, is_swa, swa_win, kv_cap,
            pos, nullptr, (int)h_sel.size(), nullptr, kq_scale, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_o(ref_o.size());
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float err = max_abs_diff(got_o.data(), ref_o.data(), ref_o.size());
        worst = std::max(worst, err);

        const char *mname[3] = { "full+sink", "SWA-ring+sink", "DSA-sparse+sink" };
        printf("[%s] hy4c_mla_decode_k (%s): max_abs_err = %.3e\n",
               (err < 1e-5f) ? "PASS" : "FAIL", mname[mode], err);

        cudaFree(d_qa); cudaFree(d_qall); cudaFree(d_kv); cudaFree(d_sinks); cudaFree(d_o);
        if (d_sel) cudaFree(d_sel);
    }
    return (worst < 1e-5f) ? 0 : 1;
}

static int test_sigmoid_gate_and_swiglu(void) {
    const int n = 4096;
    std::vector<float> h_out(n), h_gate(n), h_up(n);
    fill_rand(h_out, -3.0f, 3.0f);
    fill_rand(h_gate, -25.0f, 25.0f);
    fill_rand(h_up, -25.0f, 25.0f);

    /* Sigmoid gate CPU ref */
    std::vector<float> ref_sig = h_out;
    for (int i = 0; i < n; i++) ref_sig[i] *= cpu_sigmoidf(h_gate[i]);

    /* Clamped SwiGLU CPU ref (limit=10.0f) */
    const float lim = 10.0f;
    std::vector<float> ref_swi(n);
    for (int i = 0; i < n; i++) {
        float g = h_gate[i], u = h_up[i];
        if (g >  lim) g =  lim;
        if (u >  lim) u =  lim;
        if (u < -lim) u = -lim;
        ref_swi[i] = cpu_siluf(g) * u;
    }

    float *d_out, *d_gate, *d_up, *d_swi;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_swi, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_out, h_out.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(hy4c_launch_sigmoid_gate(d_out, d_gate, n, 0));
    CUDA_CHECK(hy4c_launch_swiglu_clamped(d_swi, d_gate, d_up, n, lim, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_sig(n), got_swi(n);
    CUDA_CHECK(cudaMemcpy(got_sig.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_swi.data(), d_swi, n * sizeof(float), cudaMemcpyDeviceToHost));

    float err_sig = max_abs_diff(got_sig.data(), ref_sig.data(), n);
    float err_swi = max_abs_diff(got_swi.data(), ref_swi.data(), n);
    printf("[%s] hy4c_sigmoid_gate_k   : max_abs_err = %.3e\n", (err_sig < 1e-5f) ? "PASS" : "FAIL", err_sig);
    printf("[%s] hy4c_swiglu_clamped_k : max_abs_err = %.3e\n", (err_swi < 1e-5f) ? "PASS" : "FAIL", err_swi);

    cudaFree(d_out); cudaFree(d_gate); cudaFree(d_up); cudaFree(d_swi);
    return (err_sig < 1e-5f && err_swi < 1e-5f) ? 0 : 1;
}

static int test_router_topk(void) {
    const int n_routed = 512, top_k = 16;
    const float routed_scale = 2.5f;
    std::vector<float> h_logits(n_routed), h_bias(n_routed);
    fill_rand(h_logits, -4.0f, 4.0f);
    fill_rand(h_bias, -0.5f, 0.5f);

    std::vector<int> ref_ids(top_k);
    std::vector<float> ref_w(top_k);
    cpu_router_topk_sigmoid(h_logits.data(), h_bias.data(),
                            ref_ids.data(), ref_w.data(),
                            n_routed, top_k, 1, routed_scale);

    float *d_logits, *d_bias, *d_tw;
    int *d_ids;
    CUDA_CHECK(cudaMalloc(&d_logits, n_routed * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, n_routed * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tw, top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), n_routed * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), n_routed * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(hy4c_launch_router_topk_sigmoid(
        d_logits, d_bias, d_ids, d_tw, n_routed, top_k, 1, routed_scale, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> got_ids(top_k);
    std::vector<float> got_w(top_k);
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, top_k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_w.data(), d_tw, top_k * sizeof(float), cudaMemcpyDeviceToHost));

    int id_mismatch = 0;
    for (int k = 0; k < top_k; k++) {
        if (got_ids[k] != ref_ids[k]) id_mismatch++;
    }
    float err_w = max_abs_diff(got_w.data(), ref_w.data(), top_k);
    printf("[%s] hy4c_router_topk_sigmoid_k (K=16/512): id_mismatch=%d, max_abs_err=%.3e\n",
           (id_mismatch == 0 && err_w < 1e-5f) ? "PASS" : "FAIL", id_mismatch, err_w);

    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_tw);
    return (id_mismatch == 0 && err_w < 1e-5f) ? 0 : 1;
}

/* ---- CUDA Graph Capture + 10 Replays with Dynamic pos ----------------------- */

static int test_cuda_graph_replays(void) {
    /* Full mini decode chain exercising dynamic d_pos across 1 capture + 10 replays
     * with SWA ring wrap-around (swa_window = 6, kv_cap = 6, pos = 0..10). */
    const int hc = 4, D = 512, n_tot = hc * D;
    const int nh = 8, kv_lora = 512, qk_nope = 64, qk_rope = 64, qk_dim = qk_nope + qk_rope;
    const int kv_stride = kv_lora + qk_rope;
    const int swa_win = 6, kv_cap = 6;
    const int n_routed = 512, top_k = 16;
    const float kq_scale = 1.0f / sqrtf((float)qk_dim);
    const float rope_theta = 10000.0f;

    /* Prepare constant weights and per-step inputs */
    std::vector<float> h_xhc0(n_tot), h_fn(2 * hc * n_tot), h_scale(2), h_base(2 * hc);
    std::vector<float> h_qabs(nh * kv_lora), h_qall_init(nh * qk_dim), h_kva_init(kv_stride);
    std::vector<float> h_sinks(nh), h_gate(nh * kv_lora), h_up(nh * kv_lora);
    std::vector<float> h_rlogits(n_routed), h_rbias(n_routed);

    fill_rand(h_xhc0, -1.0f, 1.0f);
    fill_rand(h_fn, -0.05f, 0.05f);
    h_scale[0] = 0.9f; h_scale[1] = 1.1f;
    fill_rand(h_base, -0.3f, 0.3f);
    fill_rand(h_qabs, -0.5f, 0.5f);
    fill_rand(h_qall_init, -0.5f, 0.5f);
    fill_rand(h_kva_init, -0.5f, 0.5f);
    fill_rand(h_sinks, -0.5f, 1.5f);
    fill_rand(h_gate, -12.0f, 12.0f);
    fill_rand(h_up, -12.0f, 12.0f);
    fill_rand(h_rlogits, -3.0f, 3.0f);
    fill_rand(h_rbias, -0.4f, 0.4f);

    /* Allocate two identical GPU state sets: A = CUDA Graph, B = Direct (uncaptured) */
    struct GpuState {
        float *xhc, *fn, *scale, *base, *cur, *post;
        float *qabs, *qall, *kva, *kv_cache, *sinks, *olat, *gate, *up, *swi;
        float *rlogits, *rbias, *tw;
        int *tids;
    } A{}, B{};

    auto alloc_state = [&](GpuState &s) {
        CUDA_CHECK(cudaMalloc(&s.xhc, n_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.fn, 2 * hc * n_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.scale, 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.base, 2 * hc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.cur, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.post, hc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.qabs, nh * kv_lora * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.qall, nh * qk_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.kva, kv_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.kv_cache, kv_cap * kv_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.sinks, nh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.olat, nh * kv_lora * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.gate, nh * kv_lora * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.up, nh * kv_lora * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.swi, nh * kv_lora * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.rlogits, n_routed * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.rbias, n_routed * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.tids, top_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&s.tw, top_k * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(s.xhc, h_xhc0.data(), n_tot * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.fn, h_fn.data(), 2 * hc * n_tot * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.scale, h_scale.data(), 2 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.base, h_base.data(), 2 * hc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.qabs, h_qabs.data(), nh * kv_lora * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(s.kv_cache, 0, kv_cap * kv_stride * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(s.sinks, h_sinks.data(), nh * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.gate, h_gate.data(), nh * kv_lora * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.up, h_up.data(), nh * kv_lora * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.rlogits, h_rlogits.data(), n_routed * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.rbias, h_rbias.data(), n_routed * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto free_state = [&](GpuState &s) {
        cudaFree(s.xhc); cudaFree(s.fn); cudaFree(s.scale); cudaFree(s.base);
        cudaFree(s.cur); cudaFree(s.post); cudaFree(s.qabs); cudaFree(s.qall);
        cudaFree(s.kva); cudaFree(s.kv_cache); cudaFree(s.sinks); cudaFree(s.olat);
        cudaFree(s.gate); cudaFree(s.up); cudaFree(s.swi); cudaFree(s.rlogits);
        cudaFree(s.rbias); cudaFree(s.tids); cudaFree(s.tw);
    };
    alloc_state(A);
    alloc_state(B);

    Hy4CcGraph graph;
    if (hy4cc_graph_init(&graph, nullptr) != 0) {
        fprintf(stderr, "hy4cc_graph_init failed\n");
        return 1;
    }
    graph.enabled = 1; /* ensure graph capture is active for test */

    cudaStream_t direct_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&direct_stream, cudaStreamNonBlocking));

    auto enqueue_chain = [&](GpuState &s, int pos_imm, const int *d_pos, cudaStream_t st) {
        hy4c_launch_ihc_pre(s.xhc, s.fn, nullptr, s.scale, s.base,
                            s.cur, s.post, hc, D, 1e-5f, 1e-6f, 2.0f, st);
        hy4c_launch_rope_interleaved(s.qall + qk_nope, nh, qk_dim, s.kva + kv_lora,
                                     qk_rope, pos_imm, d_pos, rope_theta, st);
        hy4c_launch_kv_cache_write(s.kv_cache, s.kva, kv_stride, 1, kv_cap, pos_imm, d_pos, st);
        hy4c_launch_mla_decode(s.qabs, s.qall + qk_nope, s.kv_cache, s.sinks, nullptr, s.olat,
                               nh, kv_lora, qk_rope, qk_dim, 1, swa_win, kv_cap,
                               pos_imm, d_pos, 0, nullptr, kq_scale, st);
        hy4c_launch_sigmoid_gate(s.olat, s.gate, nh * kv_lora, st);
        hy4c_launch_ihc_post(s.xhc, s.olat, s.post, hc, D, st);
        hy4c_launch_swiglu_clamped(s.swi, s.gate, s.up, nh * kv_lora, 10.0f, st);
        hy4c_launch_router_topk_sigmoid(s.rlogits, s.rbias, s.tids, s.tw,
                                        n_routed, top_k, 1, 2.5f, st);
    };

    int total_bit_mismatches = 0;
    const uint64_t shape_key = 0x4859344752415048ULL;

    /* 1 capture (pos=0) + 10 replays (pos=1..10) = 11 steps total */
    for (int pos = 0; pos <= 10; pos++) {
        /* Vary per-step inputs before each replay (outside graph) */
        std::vector<float> step_qall = h_qall_init, step_kva = h_kva_init;
        for (size_t i = 0; i < step_qall.size(); i++) step_qall[i] += 0.03f * (float)pos;
        for (size_t i = 0; i < step_kva.size(); i++)  step_kva[i]  -= 0.02f * (float)pos;

        CUDA_CHECK(cudaMemcpyAsync(A.qall, step_qall.data(), step_qall.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, graph.stream));
        CUDA_CHECK(cudaMemcpyAsync(A.kva, step_kva.data(), step_kva.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, graph.stream));

        Hy4CcStepParams sp{};
        sp.pos = pos;
        sp.kv_len = (pos + 1 < swa_win) ? (pos + 1) : swa_win;
        sp.n_sel = 0;
        sp.token_id = 100 + pos;

        Hy4CcGraphStatus st = hy4cc_graph_begin_or_replay(&graph, shape_key, &sp);
        if (pos == 0 && st != HY4CC_GRAPH_CAPTURE) {
            fprintf(stderr, "Expected HY4CC_GRAPH_CAPTURE at pos=0, got %d\n", (int)st);
            return 1;
        }
        if (pos > 0 && st != HY4CC_GRAPH_REPLAYED) {
            fprintf(stderr, "Expected HY4CC_GRAPH_REPLAYED at pos=%d, got %d\n", pos, (int)st);
            return 1;
        }
        if (st == HY4CC_GRAPH_CAPTURE) {
            enqueue_chain(A, 0, hy4cc_graph_d_pos(&graph), graph.stream);
            if (hy4cc_graph_end(&graph) != 0) {
                fprintf(stderr, "hy4cc_graph_end failed\n");
                return 1;
            }
        }

        /* Direct uncaptured run on B with identical inputs and immediate pos */
        CUDA_CHECK(cudaMemcpyAsync(B.qall, step_qall.data(), step_qall.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, direct_stream));
        CUDA_CHECK(cudaMemcpyAsync(B.kva, step_kva.data(), step_kva.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, direct_stream));
        enqueue_chain(B, pos, nullptr, direct_stream);

        CUDA_CHECK(cudaStreamSynchronize(graph.stream));
        CUDA_CHECK(cudaStreamSynchronize(direct_stream));

        /* Verify bit-exact match on olat, xhc, swi, tids, tw */
        std::vector<float> a_olat(nh * kv_lora), b_olat(nh * kv_lora);
        std::vector<float> a_xhc(n_tot), b_xhc(n_tot);
        std::vector<float> a_swi(nh * kv_lora), b_swi(nh * kv_lora);
        std::vector<int>   a_ids(top_k), b_ids(top_k);
        std::vector<float> a_tw(top_k), b_tw(top_k);

        CUDA_CHECK(cudaMemcpy(a_olat.data(), A.olat, a_olat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_olat.data(), B.olat, b_olat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_xhc.data(),  A.xhc,  a_xhc.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_xhc.data(),  B.xhc,  b_xhc.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_swi.data(),  A.swi,  a_swi.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_swi.data(),  B.swi,  b_swi.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_ids.data(),  A.tids, a_ids.size() * sizeof(int),    cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_ids.data(),  B.tids, b_ids.size() * sizeof(int),    cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_tw.data(),   A.tw,   a_tw.size() * sizeof(float),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_tw.data(),   B.tw,   b_tw.size() * sizeof(float),   cudaMemcpyDeviceToHost));

        if (memcmp(a_olat.data(), b_olat.data(), a_olat.size() * sizeof(float)) != 0 ||
            memcmp(a_xhc.data(),  b_xhc.data(),  a_xhc.size() * sizeof(float))  != 0 ||
            memcmp(a_swi.data(),  b_swi.data(),  a_swi.size() * sizeof(float))  != 0 ||
            memcmp(a_ids.data(),  b_ids.data(),  a_ids.size() * sizeof(int))    != 0 ||
            memcmp(a_tw.data(),   b_tw.data(),   a_tw.size() * sizeof(float))   != 0) {
            fprintf(stderr, "Bit-exact mismatch at pos=%d!\n", pos);
            total_bit_mismatches++;
        }
    }

    int ok = (total_bit_mismatches == 0 && graph.captures == 1 && graph.replays == 10);
    printf("[%s] Hy4CcGraph capture + 10 dynamic-pos replays: captures=%llu replays=%llu bit_mismatches=%d\n",
           ok ? "PASS" : "FAIL",
           (unsigned long long)graph.captures,
           (unsigned long long)graph.replays,
           total_bit_mismatches);

    hy4cc_graph_free(&graph);
    cudaStreamDestroy(direct_stream);
    free_state(A);
    free_state(B);
    return ok ? 0 : 1;
}

int main(void) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Running test_cuda_hy4c on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    int fail = 0;
    fail |= test_ihc();
    fail |= test_rope();
    fail |= test_mla_decode();
    fail |= test_sigmoid_gate_and_swiglu();
    fail |= test_router_topk();
    fail |= test_cuda_graph_replays();

    if (fail == 0) {
        printf("ALL HY4C CUDA KERNEL & GRAPH TESTS PASSED!\n");
    } else {
        printf("SOME TESTS FAILED!\n");
    }
    return fail;
}
