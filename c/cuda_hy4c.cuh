/* cuda_hy4c.cuh -- Hy4-Flash (hy_v4_flash) CUDA dense chain device kernels.
 *
 * Self-contained C++17 CUDA header targeting sm_70+ (including Blackwell sm_120).
 * Every kernel matches c/hy4_flash.c's exact float32 semantics and supports
 * fixed device-pointer step parameters (d_pos / d_n_sel) for zero-recapture
 * CUDA Graph replay (Hy4CcGraph in c/hy4_cuda_chain.h).
 *
 * Kernels:
 *   - hy4c_ihc_pre_k            : 4-stream iHC pre-mix (RMSNorm + optional fn + sigmoid gate + stream mix)
 *   - hy4c_ihc_post_k           : 4-stream iHC post residual add
 *   - hy4c_ihc_head_k           : 4-stream iHC final head reduction
 *   - hy4c_rope_interleaved_k   : Standard interleaved RoPE (LLAMA_ROPE_TYPE_NORM) for q_pe & k_pe
 *   - hy4c_kv_cache_write_k     : Write latent [kv_cmpr | k_pe] into linear or SWA ring KV cache
 *   - hy4c_mla_decode_k         : Absorbed Gated-MLA / SWA / DSA decode attention with learnable sink
 *                                 and fused single-pass online softmax
 *   - hy4c_sigmoid_gate_k       : Elementwise sigmoid output gate
 *   - hy4c_swiglu_clamped_k     : Fused SwiGLU with exact swiglu_limit clamping
 *   - hy4c_router_topk_sigmoid_k: Warp-parallel sigmoid router + bias + top-K + norm + scaling
 */
#ifndef COLI_CUDA_HY4C_CUH
#define COLI_CUDA_HY4C_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>
#include <math.h>

#ifndef HY4C_MAX_HC
#define HY4C_MAX_HC 16
#endif

#ifndef HY4C_MAX_TOPK
#define HY4C_MAX_TOPK 64
#endif

#ifndef HY4C_ROUTER_MAX_EXPERTS
#define HY4C_ROUTER_MAX_EXPERTS 2048
#endif

/* ---- device helpers --------------------------------------------------------- */

__device__ __forceinline__ float hy4c_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hy4c_siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float hy4c_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ double hy4c_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

/* Block-wide sum for blockDim.x == 256 (8 warps). */
__device__ __forceinline__ float hy4c_block256_sum_f32(float v, float *smem8) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = hy4c_warp_sum_f32(v);
    if (lane == 0) smem8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? smem8[lane] : 0.0f;
        wv = hy4c_warp_sum_f32(wv);
        if (lane == 0) smem8[0] = wv;
    }
    __syncthreads();
    return smem8[0];
}

__device__ __forceinline__ double hy4c_block256_sum_f64(double v, double *smem8) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = hy4c_warp_sum_f64(v);
    if (lane == 0) smem8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < 8) ? smem8[lane] : 0.0;
        wv = hy4c_warp_sum_f64(wv);
        if (lane == 0) smem8[0] = wv;
    }
    __syncthreads();
    return smem8[0];
}

/* ---- 1. iHC (Identity Hyper-Connections) ------------------------------------ */

/* hy4c_ihc_pre_k:
 *   Launch: 1 block of 256 threads.
 *   Computes:
 *     If fn != nullptr:
 *       hc_flat = rms_norm(x_hc, NULL, hc * D, rms_norm_eps)
 *       mix[r]  = dot(fn[r, :], hc_flat)  for r in [0, 2 * hc)
 *     Else:
 *       mix[r]  = hc_mix_in[r]            (precomputed externally, e.g. quantized matmul)
 *     pre[h]      = sigmoid(mix[h]      * scale[0] + base[h])      + hc_eps
 *     post_out[h] = sigmoid(mix[hc + h] * scale[1] + base[hc + h]) * hc_magnitude + hc_eps
 *     cur_out[d]  = sum_{h=0}^{hc-1} pre[h] * x_hc[h * D + d]
 */
__global__ void hy4c_ihc_pre_k(const float *__restrict__ x_hc,
                               const float *__restrict__ fn,
                               const float *__restrict__ hc_mix_in,
                               const float *__restrict__ scale,
                               const float *__restrict__ base,
                               float *__restrict__ cur_out,
                               float *__restrict__ post_out,
                               int hc,
                               int D,
                               float rms_norm_eps,
                               float hc_eps,
                               float hc_magnitude) {
    __shared__ double smem_d[8];
    __shared__ float  smem_f[8];
    __shared__ float  s_pre[HY4C_MAX_HC];
    __shared__ float  s_mix[2 * HY4C_MAX_HC];

    const int tid = threadIdx.x;
    const int n_tot = hc * D;

    if (fn != nullptr) {
        double ss = 0.0;
        for (int i = tid; i < n_tot; i += 256) {
            double v = (double)x_hc[i];
            ss += v * v;
        }
        double total_ss = hy4c_block256_sum_f64(ss, smem_d);
        float inv_rms = (float)(1.0 / sqrt(total_ss / (double)n_tot + (double)rms_norm_eps));

        const int n_rows = 2 * hc;
        for (int r = 0; r < n_rows; r++) {
            const float *fn_row = fn + (size_t)r * (size_t)n_tot;
            float acc = 0.0f;
            for (int i = tid; i < n_tot; i += 256) {
                acc += (x_hc[i] * inv_rms) * fn_row[i];
            }
            float dot = hy4c_block256_sum_f32(acc, smem_f);
            if (tid == 0) s_mix[r] = dot;
        }
    } else {
        if (tid < 2 * hc) s_mix[tid] = hc_mix_in[tid];
    }
    __syncthreads();

    if (tid < hc) {
        float p_w = hy4c_sigmoidf(s_mix[tid] * scale[0] + base[tid]) + hc_eps;
        float q_w = hy4c_sigmoidf(s_mix[hc + tid] * scale[1] + base[hc + tid]) * hc_magnitude + hc_eps;
        s_pre[tid] = p_w;
        post_out[tid] = q_w;
    }
    __syncthreads();

    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int h = 0; h < hc; h++) {
            acc += x_hc[(size_t)h * (size_t)D + d] * s_pre[h];
        }
        cur_out[d] = acc;
    }
}

/* hy4c_ihc_post_k:
 *   Launch: grid = (D + 255) / 256, block = 256.
 *   Computes: x_hc[h * D + d] += y[d] * post[h]  for h in [0, hc), d in [0, D).
 */
__global__ void hy4c_ihc_post_k(float *__restrict__ x_hc,
                                const float *__restrict__ y,
                                const float *__restrict__ post,
                                int hc,
                                int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float yd = y[d];
    if (hc == 4) {
        x_hc[(size_t)0 * (size_t)D + d] += yd * post[0];
        x_hc[(size_t)1 * (size_t)D + d] += yd * post[1];
        x_hc[(size_t)2 * (size_t)D + d] += yd * post[2];
        x_hc[(size_t)3 * (size_t)D + d] += yd * post[3];
    } else {
        for (int h = 0; h < hc; h++) {
            x_hc[(size_t)h * (size_t)D + d] += yd * post[h];
        }
    }
}

/* hy4c_ihc_head_k:
 *   Launch: 1 block of 256 threads.
 *   Computes:
 *     If fn != nullptr:
 *       hc_flat = rms_norm(x_hc, NULL, hc * D, rms_norm_eps)
 *       mix[h]  = dot(fn[h, :], hc_flat)  for h in [0, hc)
 *     Else:
 *       mix[h]  = hc_mix_in[h]
 *     w[h]       = sigmoid(mix[h] * scale[0] + base[h]) + hc_eps
 *     cur_out[d] = sum_{h=0}^{hc-1} w[h] * x_hc[h * D + d]
 */
__global__ void hy4c_ihc_head_k(const float *__restrict__ x_hc,
                                const float *__restrict__ fn,
                                const float *__restrict__ hc_mix_in,
                                const float *__restrict__ scale,
                                const float *__restrict__ base,
                                float *__restrict__ cur_out,
                                int hc,
                                int D,
                                float rms_norm_eps,
                                float hc_eps) {
    __shared__ double smem_d[8];
    __shared__ float  smem_f[8];
    __shared__ float  s_w[HY4C_MAX_HC];
    __shared__ float  s_mix[HY4C_MAX_HC];

    const int tid = threadIdx.x;
    const int n_tot = hc * D;

    if (fn != nullptr) {
        double ss = 0.0;
        for (int i = tid; i < n_tot; i += 256) {
            double v = (double)x_hc[i];
            ss += v * v;
        }
        double total_ss = hy4c_block256_sum_f64(ss, smem_d);
        float inv_rms = (float)(1.0 / sqrt(total_ss / (double)n_tot + (double)rms_norm_eps));

        for (int r = 0; r < hc; r++) {
            const float *fn_row = fn + (size_t)r * (size_t)n_tot;
            float acc = 0.0f;
            for (int i = tid; i < n_tot; i += 256) {
                acc += (x_hc[i] * inv_rms) * fn_row[i];
            }
            float dot = hy4c_block256_sum_f32(acc, smem_f);
            if (tid == 0) s_mix[r] = dot;
        }
    } else {
        if (tid < hc) s_mix[tid] = hc_mix_in[tid];
    }
    __syncthreads();

    if (tid < hc) {
        s_w[tid] = hy4c_sigmoidf(s_mix[tid] * scale[0] + base[tid]) + hc_eps;
    }
    __syncthreads();

    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int h = 0; h < hc; h++) {
            acc += x_hc[(size_t)h * (size_t)D + d] * s_w[h];
        }
        cur_out[d] = acc;
    }
}

/* ---- 2. Standard Interleaved RoPE (LLAMA_ROPE_TYPE_NORM) -------------------- */

/* hy4c_rope_interleaved_k:
 *   Rotates adjacent pairs (2*j, 2*j + 1) for both q_pe ([nh, rope_dim] with
 *   head stride q_stride) and k_pe ([rope_dim]). Either pointer may be nullptr.
 *   If d_pos != nullptr, position is read from *d_pos (for CUDA Graph replay).
 *
 *   Launch: grid = nh + (k_pe ? 1 : 0), block = max(32, ((rope_dim/2 + 31) & ~31)).
 */
__global__ void hy4c_rope_interleaved_k(float *__restrict__ q_pe,
                                        int nh,
                                        int q_stride,
                                        float *__restrict__ k_pe,
                                        int rope_dim,
                                        int pos_imm,
                                        const int *__restrict__ d_pos,
                                        float rope_theta) {
    const int half = rope_dim >> 1;
    const int j = threadIdx.x;
    if (j >= half) return;

    const int b = blockIdx.x;
    float *vec = nullptr;
    if (q_pe != nullptr && b < nh) {
        vec = q_pe + (size_t)b * (size_t)q_stride;
    } else if (k_pe != nullptr && b == (q_pe != nullptr ? nh : 0)) {
        vec = k_pe;
    } else {
        return;
    }

    const int pos = (d_pos != nullptr) ? *d_pos : pos_imm;
    const float freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rope_dim);
    const float ang = (float)pos * freq;
    float s, c;
    sincosf(ang, &s, &c);

    const float a = vec[2 * j];
    const float bv = vec[2 * j + 1];
    vec[2 * j]     = a * c - bv * s;
    vec[2 * j + 1] = a * s + bv * c;
}

/* ---- 3. Absorbed Gated-MLA / SWA / DSA Decode Attention --------------------- */

/* hy4c_kv_cache_write_k:
 *   Copies latent [kv_cmpr | k_pe] (length kv_stride = kv_lora + qk_rope) into
 *   kv_cache[slot * kv_stride], where slot = is_swa ? (pos % kv_cap) : pos.
 *   Supports dynamic *d_pos for CUDA Graph capture/replay.
 *
 *   Launch: grid = (kv_stride + 255) / 256, block = 256.
 */
__global__ void hy4c_kv_cache_write_k(float *__restrict__ kv_cache,
                                      const float *__restrict__ kv_a,
                                      int kv_stride,
                                      int is_swa,
                                      int kv_cap,
                                      int pos_imm,
                                      const int *__restrict__ d_pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_stride) return;
    int pos = (d_pos != nullptr) ? *d_pos : pos_imm;
    int slot = is_swa ? (pos % kv_cap) : pos;
    kv_cache[(size_t)slot * (size_t)kv_stride + i] = kv_a[i];
}

/* hy4c_mla_decode_k:
 *   Absorbed Gated-MLA / SWA / DSA decode attention with learnable sink and
 *   fused single-pass online softmax.
 *
 *   Inputs:
 *     q_abs       : [nh, kv_lora]  (absorbed q_nope @ wk_b)
 *     q_pe        : [nh, qk_rope]  with head stride q_pe_stride (e.g. qk_dim or qk_rope)
 *     kv_cache    : [kv_cap, kv_lora + qk_rope]
 *     sinks       : [nh] learnable_sink_param (or nullptr if no sink)
 *     sel_toks    : [n_sel] DSA sparse token indices (or nullptr for full/SWA)
 *   Output:
 *     o_lat       : [nh, kv_lora]  (ready for wv_b projection)
 *   Step params:
 *     pos_imm / d_pos   : current decode position (d_pos overrides pos_imm if non-null)
 *     n_sel_imm / d_n_sel : number of DSA selected tokens (d_n_sel overrides n_sel_imm if non-null)
 *     is_swa            : 1 for sliding-window ring cache, 0 for sparse/full causal
 *     swa_window        : sliding window size (e.g. 512)
 *     kv_cap            : allocated cache slots (<= ctx; min(swa_window, ctx) for SWA)
 *     kq_scale          : 1.0f / sqrtf((float)(qk_nope + qk_rope))
 *
 *   Launch: grid = nh, block = 256. Supports kv_lora <= 2048, qk_rope <= 256.
 */
__global__ void hy4c_mla_decode_k(const float *__restrict__ q_abs,
                                  const float *__restrict__ q_pe,
                                  const float *__restrict__ kv_cache,
                                  const float *__restrict__ sinks,
                                  const int *__restrict__ sel_toks,
                                  float *__restrict__ o_lat,
                                  int nh,
                                  int kv_lora,
                                  int qk_rope,
                                  int q_pe_stride,
                                  int is_swa,
                                  int swa_window,
                                  int kv_cap,
                                  int pos_imm,
                                  const int *__restrict__ d_pos,
                                  int n_sel_imm,
                                  const int *__restrict__ d_n_sel,
                                  float kq_scale) {
    const int h = blockIdx.x;
    if (h >= nh) return;
    const int tid = threadIdx.x;
    const int kv_stride = kv_lora + qk_rope;

    __shared__ float smem_red[8];

    const int pos = (d_pos != nullptr) ? *d_pos : pos_imm;
    int t_start = 0;
    int n_att = 0;
    if (sel_toks != nullptr) {
        n_att = (d_n_sel != nullptr) ? *d_n_sel : n_sel_imm;
    } else if (is_swa) {
        t_start = pos - swa_window + 1;
        if (t_start < 0) t_start = 0;
        n_att = pos - t_start + 1;
    } else {
        t_start = 0;
        n_att = pos + 1;
    }

    /* Load q_abs[h, :] into registers (up to 8 floats/thread => kv_lora <= 2048). */
    const float *qa_h = q_abs + (size_t)h * (size_t)kv_lora;
    const float *qp_h = q_pe  + (size_t)h * (size_t)q_pe_stride;

    float qa_reg[8];
    float acc[8];
    const int n_chunks = (kv_lora + 255) >> 8;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = tid + (k << 8);
        qa_reg[k] = (idx < kv_lora) ? qa_h[idx] : 0.0f;
        acc[k] = 0.0f;
    }
    const float qp_reg = (tid < qk_rope) ? qp_h[tid] : 0.0f;

    /* Online softmax state initialized with learnable_sink_param. */
    const bool has_sink = (sinks != nullptr);
    float m_run = has_sink ? sinks[h] : -FLT_MAX;
    float l_run = has_sink ? 1.0f : 0.0f;

    for (int i = 0; i < n_att; i++) {
        int t = (sel_toks != nullptr) ? sel_toks[i] : (t_start + i);
        int ts = is_swa ? (t % kv_cap) : t;
        const float *kc = kv_cache + (size_t)ts * (size_t)kv_stride;
        const float *kp = kc + kv_lora;

        float kc_reg[8];
        float dot = 0.0f;
        for (int k = 0; k < n_chunks; k++) {
            int idx = tid + (k << 8);
            float v = (idx < kv_lora) ? kc[idx] : 0.0f;
            kc_reg[k] = v;
            dot += qa_reg[k] * v;
        }
        if (tid < qk_rope) {
            dot += qp_reg * kp[tid];
        }

        float total_dot = hy4c_block256_sum_f32(dot, smem_red);
        float score = total_dot * kq_scale;

        float m_new = fmaxf(m_run, score);
        float alpha = (m_run > -1e30f) ? expf(m_run - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        for (int k = 0; k < n_chunks; k++) {
            acc[k] = acc[k] * alpha + p * kc_reg[k];
        }
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float *out_h = o_lat + (size_t)h * (size_t)kv_lora;
    for (int k = 0; k < n_chunks; k++) {
        int idx = tid + (k << 8);
        if (idx < kv_lora) {
            out_h[idx] = acc[k] * inv_l;
        }
    }
}

/* ---- 4. Elementwise Sigmoid Output Gate ------------------------------------- */

/* hy4c_sigmoid_gate_k:
 *   Computes out[i] *= sigmoid(gate[i]) for i in [0, n).
 *   Launch: grid = (n + 255) / 256, block = 256.
 */
__global__ void hy4c_sigmoid_gate_k(float *__restrict__ out,
                                    const float *__restrict__ gate,
                                    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] *= hy4c_sigmoidf(gate[i]);
    }
}

/* ---- 5. Clamped SwiGLU ------------------------------------------------------ */

/* hy4c_swiglu_clamped_k:
 *   Matches c/hy4_flash.c exactly:
 *     if (swiglu_limit > 0.0f):
 *       g = min(gate[i], swiglu_limit)
 *       u = clamp(up[i], -swiglu_limit, swiglu_limit)
 *     out[i] = silu(g) * u
 *   Launch: grid = (n + 255) / 256, block = 256.
 */
__global__ void hy4c_swiglu_clamped_k(float *__restrict__ out,
                                      const float *__restrict__ gate,
                                      const float *__restrict__ up,
                                      int n,
                                      float swiglu_limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (swiglu_limit > 0.0f) {
        if (g >  swiglu_limit) g =  swiglu_limit;
        if (u >  swiglu_limit) u =  swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
    }
    out[i] = hy4c_siluf(g) * u;
}

/* ---- 6. Warp-Parallel Sigmoid Router + Bias + Top-K + Norm + Scale ---------- */

/* hy4c_router_topk_sigmoid_k:
 *   Warp-parallel (1 block of 32 threads) router for n_routed <= HY4C_ROUTER_MAX_EXPERTS
 *   (e.g. 512) and top_k <= HY4C_MAX_TOPK (e.g. 16).
 *   Matches c/hy4_flash.c:
 *     - p[e] = sigmoid(logits[e])
 *     - selection score s[e] = p[e] + (bias ? bias[e] : 0.0f)
 *     - picks top_k experts by s[e] (tie-break: lower expert id)
 *     - top_weights[k] = p[top_ids[k]] (unbiased sigmoid probability)
 *     - if norm_topk_prob: top_weights[k] /= (sum(top_weights) + 1e-20f)
 *     - top_weights[k] *= routed_scaling_factor
 *
 *   Launch: grid = 1, block = 32.
 */
__global__ void hy4c_router_topk_sigmoid_k(const float *__restrict__ logits,
                                           const float *__restrict__ bias,
                                           int *__restrict__ top_ids,
                                           float *__restrict__ top_weights,
                                           int n_routed,
                                           int top_k,
                                           int norm_topk_prob,
                                           float routed_scaling_factor) {
    __shared__ float s_prob[HY4C_ROUTER_MAX_EXPERTS];
    __shared__ float s_score[HY4C_ROUTER_MAX_EXPERTS];
    __shared__ float s_tw[HY4C_MAX_TOPK];

    const int lane = threadIdx.x;
    if (lane >= 32) return;

    const int k_act = (top_k > HY4C_MAX_TOPK) ? HY4C_MAX_TOPK : top_k;
    const int n_exp = (n_routed > HY4C_ROUTER_MAX_EXPERTS) ? HY4C_ROUTER_MAX_EXPERTS : n_routed;

    /* 1. Compute sigmoid probabilities and biased selection scores in parallel. */
    for (int e = lane; e < n_exp; e += 32) {
        float p = hy4c_sigmoidf(logits[e]);
        float s = p + (bias != nullptr ? bias[e] : 0.0f);
        s_prob[e]  = p;
        s_score[e] = s;
    }
    __syncwarp();

    /* 2. Iterative warp-parallel argmax for top_k experts. */
    for (int k = 0; k < k_act; k++) {
        float best_s = -FLT_MAX;
        int   best_e = n_exp;
        for (int e = lane; e < n_exp; e += 32) {
            float sv = s_score[e];
            if (sv > best_s || (sv == best_s && e < best_e)) {
                best_s = sv;
                best_e = e;
            }
        }
        /* Warp reduction for global (best_s, best_e) with deterministic tie-break. */
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, best_s, off, 32);
            int   oe = __shfl_xor_sync(0xffffffffu, best_e, off, 32);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            top_ids[k] = best_e;
            s_tw[k] = s_prob[best_e];
            s_score[best_e] = -FLT_MAX;
        }
        __syncwarp();
    }

    /* 3. Optional top-k probability normalization + routed_scaling_factor. */
    float sum = 0.0f;
    if (norm_topk_prob) {
        float v = (lane < k_act) ? s_tw[lane] : 0.0f;
        if (k_act > 32) {
            for (int k = lane + 32; k < k_act; k += 32) v += s_tw[k];
        }
        sum = hy4c_warp_sum_f32(v);
    }
    const float inv_sum = norm_topk_prob ? (1.0f / (sum + 1e-20f)) : 1.0f;

    for (int k = lane; k < k_act; k += 32) {
        top_weights[k] = s_tw[k] * inv_sum * routed_scaling_factor;
    }
}

/* ---- C++17 / CUDA inline launch wrappers ------------------------------------ */

static inline cudaError_t hy4c_launch_ihc_pre(
    const float *x_hc, const float *fn, const float *hc_mix_in,
    const float *scale, const float *base,
    float *cur_out, float *post_out,
    int hc, int D, float rms_norm_eps, float hc_eps, float hc_magnitude,
    cudaStream_t stream) {
    hy4c_ihc_pre_k<<<1, 256, 0, stream>>>(
        x_hc, fn, hc_mix_in, scale, base, cur_out, post_out,
        hc, D, rms_norm_eps, hc_eps, hc_magnitude);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_ihc_post(
    float *x_hc, const float *y, const float *post, int hc, int D,
    cudaStream_t stream) {
    unsigned grid = (unsigned)((D + 255) / 256);
    hy4c_ihc_post_k<<<grid, 256, 0, stream>>>(x_hc, y, post, hc, D);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_ihc_head(
    const float *x_hc, const float *fn, const float *hc_mix_in,
    const float *scale, const float *base, float *cur_out,
    int hc, int D, float rms_norm_eps, float hc_eps,
    cudaStream_t stream) {
    hy4c_ihc_head_k<<<1, 256, 0, stream>>>(
        x_hc, fn, hc_mix_in, scale, base, cur_out,
        hc, D, rms_norm_eps, hc_eps);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_rope_interleaved(
    float *q_pe, int nh, int q_stride, float *k_pe,
    int rope_dim, int pos_imm, const int *d_pos, float rope_theta,
    cudaStream_t stream) {
    unsigned grid = (unsigned)((q_pe ? nh : 0) + (k_pe ? 1 : 0));
    if (grid == 0) return cudaSuccess;
    unsigned half = (unsigned)(rope_dim >> 1);
    unsigned block = (half <= 32u) ? 32u : ((half + 31u) & ~31u);
    hy4c_rope_interleaved_k<<<grid, block, 0, stream>>>(
        q_pe, nh, q_stride, k_pe, rope_dim, pos_imm, d_pos, rope_theta);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_kv_cache_write(
    float *kv_cache, const float *kv_a, int kv_stride,
    int is_swa, int kv_cap, int pos_imm, const int *d_pos,
    cudaStream_t stream) {
    unsigned grid = (unsigned)((kv_stride + 255) / 256);
    hy4c_kv_cache_write_k<<<grid, 256, 0, stream>>>(
        kv_cache, kv_a, kv_stride, is_swa, kv_cap, pos_imm, d_pos);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_mla_decode(
    const float *q_abs, const float *q_pe, const float *kv_cache,
    const float *sinks, const int *sel_toks, float *o_lat,
    int nh, int kv_lora, int qk_rope, int q_pe_stride,
    int is_swa, int swa_window, int kv_cap,
    int pos_imm, const int *d_pos,
    int n_sel_imm, const int *d_n_sel,
    float kq_scale, cudaStream_t stream) {
    hy4c_mla_decode_k<<<(unsigned)nh, 256, 0, stream>>>(
        q_abs, q_pe, kv_cache, sinks, sel_toks, o_lat,
        nh, kv_lora, qk_rope, q_pe_stride,
        is_swa, swa_window, kv_cap,
        pos_imm, d_pos, n_sel_imm, d_n_sel, kq_scale);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_sigmoid_gate(
    float *out, const float *gate, int n, cudaStream_t stream) {
    unsigned grid = (unsigned)((n + 255) / 256);
    hy4c_sigmoid_gate_k<<<grid, 256, 0, stream>>>(out, gate, n);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_swiglu_clamped(
    float *out, const float *gate, const float *up, int n, float swiglu_limit,
    cudaStream_t stream) {
    unsigned grid = (unsigned)((n + 255) / 256);
    hy4c_swiglu_clamped_k<<<grid, 256, 0, stream>>>(out, gate, up, n, swiglu_limit);
    return cudaGetLastError();
}

static inline cudaError_t hy4c_launch_router_topk_sigmoid(
    const float *logits, const float *bias,
    int *top_ids, float *top_weights,
    int n_routed, int top_k, int norm_topk_prob, float routed_scaling_factor,
    cudaStream_t stream) {
    hy4c_router_topk_sigmoid_k<<<1, 32, 0, stream>>>(
        logits, bias, top_ids, top_weights,
        n_routed, top_k, norm_topk_prob, routed_scaling_factor);
    return cudaGetLastError();
}

#endif /* COLI_CUDA_HY4C_CUH */
