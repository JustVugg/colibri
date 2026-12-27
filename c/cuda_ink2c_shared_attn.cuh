/* Initial unpadded FP32 attention in a single 128-key tile. One warp
 * handles a query row and all three heads sharing a KV head. It sums
 * features in increasing order and reduces the 128 exponents in exactly
 * the same tree as ccg_relattn_tile_k. No previous cache entries are read. */
__global__ static void __launch_bounds__(128) ccg_ink2_short_attn_k(
        const float *__restrict__ q, float *__restrict__ out, const float *__restrict__ kvs,
        const float *__restrict__ r, const float *__restrict__ relp, const float *__restrict__ tau,
        CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int G = 3, HD = 128, RD = 16, ROWS = 4;
    __shared__ float4 kt[32][33];
    __shared__ float prob[ROWS][G][128];
    const int kvh = blockIdx.x, row0 = blockIdx.y * ROWS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int s = row0 + warp, head = kvh * G, limit = min(row0 + ROWS, p.S);
    const int n = s < p.S ? s + 1 : 0;
    const float ts = n ? tau[p.tau_off + s] : 0.f;
    float score[G][4];
#pragma unroll
    for (int h = 0; h < G; h++)
#pragma unroll
        for (int tile = 0; tile < 4; tile++) score[h][tile] = -3.e38f;
    for (int base = 0; base < limit; base += 32) {
        __syncthreads();
#pragma unroll
        for (int j = warp; j < 32; j += ROWS) {
            if (base + j < limit) {
                const float *key = kvs + p.ks_off + (base + j) * p.kv_row + kvh * HD;
                kt[j][lane] = reinterpret_cast<const float4 *>(key)[lane];
            }
        }
        __syncthreads();
        if (base + lane >= n) continue;
        float acc[G] = {};
#pragma unroll 8
        for (int d = 0; d < HD / 4; d++) {
            const float4 k = kt[lane][d];
#pragma unroll
            for (int h = 0; h < G; h++) {
                const float *qh = q + p.q_off + s * p.q_row + (head + h) * HD;
                const float4 v = reinterpret_cast<const float4 *>(qh)[d];
                acc[h] += v.x * k.x; acc[h] += v.y * k.y;
                acc[h] += v.z * k.z; acc[h] += v.w * k.w;
            }
        }
        const int dist = s - (base + lane);
#pragma unroll
        for (int h = 0; h < G; h++) {
            float bias = 0.f;
            if (dist < p.ext) {
                const float *rh = r + p.r_off + s * p.r_row + (head + h) * RD;
#pragma unroll
                for (int j = 0; j < RD; j++) bias += rh[j] * relp[p.relp_off + j * p.ext + dist];
            }
            score[h][base / 32] = ts * (acc[h] * p.scale + bias);
        }
    }
    if (!n) return;
    float inv[G];
#pragma unroll
    for (int h = 0; h < G; h++) {
        const float sink = tau[p.sink_off + s * p.H + head + h];
        float mx = -3.e38f;
#pragma unroll
        for (int i = 0; i < 4; i++) mx = fmaxf(mx, score[h][i]);
#pragma unroll
        for (int i = 16; i; i >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i));
        mx = fmaxf(sink, mx);
        float e[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            e[i] = lane + 32 * i < n ? expf(score[h][i] - mx) : 0.f;
            prob[warp][h][lane + 32 * i] = e[i];
        }
        float sum = (e[0] + e[2]) + (e[1] + e[3]);
#pragma unroll
        for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, i);
        const float denom = expf(sink - mx) + __shfl_sync(0xffffffffu, sum, 0);
        inv[h] = denom > 0.f ? 1.f / denom : 0.f;
    }
    __syncwarp();
    float4 a[G] = {};
#pragma unroll 4
    for (int j = 0; j < n; j++) {
        const float *value = kvs + p.vs_off + j * p.kv_row + kvh * HD;
        const float4 v = reinterpret_cast<const float4 *>(value)[lane];
#pragma unroll
        for (int h = 0; h < G; h++) {
            const float w = prob[warp][h][j];
            a[h].x += w * v.x; a[h].y += w * v.y; a[h].z += w * v.z; a[h].w += w * v.w;
        }
    }
#pragma unroll
    for (int h = 0; h < G; h++) {
        float *y = out + p.o_off + s * p.o_row + (head + h) * HD;
        reinterpret_cast<float4 *>(y)[lane] = make_float4(a[h].x * inv[h], a[h].y * inv[h],
                                                           a[h].z * inv[h], a[h].w * inv[h]);
    }
}
