/* NVFP4 one-row decoder for the 16x128 layout. Keep the public nv4_unit arithmetic,
 * including the order of the half2 products, the scale FMA and the final reduction. */
__device__ __forceinline__ float ink2_nv4_unit(const void *base, int r, int columns, int u, const __half2 *xh) {
    const auto *tile = static_cast<const Ink2Nvfp4MicroTile16x128 *>(base) + (r / 16) * (columns / 128) + u / 4;
    const int row = r & 15, slice = u & 3;
    const unsigned s = tile->scales[slice / 2][row] >> (16 * (u & 1));
    const uint4 q = *reinterpret_cast<const uint4 *>(&tile->quants[slice][row][0]);
    return nv4_unit_dot(s, q.x, q.y, q.z, q.w, xh);
}

/* Read 16 adjacent features together. Transposing the partials before the XORs
 * restores the same 16 lane sums per feature as moe_nv4_gu_k and moe_nv4_dn_k. */
template<bool GU>
__global__ static void __launch_bounds__(256) ink2_nv4_p16_k(const CcExpert *tab, const float *x, const int *ids,
                                                              float *hid, CcMoe p) {
    COLI_PDL_WAIT();
    constexpr int D = 2304, I = 1152, columns = GU ? D : I;
    __shared__ __align__(16) __half2 xs[D / 2];
    __shared__ float part0[16][17], part1[16][17];
    const int k = blockIdx.y, row = threadIdx.x & 15, unit = threadIdx.x >> 4;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    const CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    const int first = blockIdx.x * (GU ? 16 : 32);
    if constexpr (GU) nv4_x(x + p.x_off, D, xs);
    __syncthreads();
    const __half2 *h = GU ? xs : reinterpret_cast<const __half2 *>(hid) + k * (I / 2);
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int u = unit; u < columns / 32; u += 16) {
        a += ink2_nv4_unit(GU ? ex.g : ex.d, first + row, columns, u, h + u * 16);
        b += ink2_nv4_unit(GU ? ex.u : ex.d, first + row + (GU ? 0 : 16), columns, u, h + u * 16);
    }
    part0[row][unit] = a; part1[row][unit] = b;
    __syncthreads();
    a = part0[unit][row]; b = part1[unit][row];
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
    if (row) return;
    const int feat = first + unit;
    if constexpr (GU) {
        const float sc = moe_esc(tab, p, e).x;
        reinterpret_cast<__half *>(hid)[k * I + first + 2 * (unit & 7) + (unit >> 3)] = __float2half_rn(moe_glu(p, a * sc, b * sc));
    } else {
        float *out = hid + p.K * I + k * D;
        out[feat] = a; out[feat + 16] = b;
    }
}
