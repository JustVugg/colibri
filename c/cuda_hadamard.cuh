/* cuda_hadamard.cuh -- prism.hadamard's activation rotation on the CUDA chain (cuda_chain.h's hadamard), included once
 * by cuda_chain.cu after cuda_dflash.cuh.
 *
 * Prism ML's ternary GGUFs store each matrix in a rotated basis (qwen36.c q36_hd_row): a matrix gives W x only from
 * H (D x), D the file's signs for the input width and H a normalized Sylvester Walsh-Hadamard transform on each block
 * of B; with gdn_v_grouped the DeltaNet output projection's input goes from tiled value heads to grouped ones first.
 * One thread block a block of a row: the row's block gathered (and permuted) into shared memory times the signs,
 * then log2(B) stages of butterflies, each a + b and a - b of the same pairs in the same order as the CPU's
 * q36_fwht, then times the host's 1 / sqrt(B): the CPU's bits. */

__global__ static void cch_hadamard_k(const float *__restrict__ x, const float *__restrict__ sg, float *__restrict__ y,
                                      CcHadamard p) {
    COLI_PDL_WAIT();
    extern __shared__ float cch_sh[];
    const int r = blockIdx.y, base = blockIdx.x * p.B;
    const float *xr = x + p.x_off + (size_t)r * p.I;
    float *yr = y + p.y_off + (size_t)r * p.I;
    const float *sr = sg + p.s_off;
    const int hdim = p.rep > 1 ? p.I / (p.rep * p.nk) : 0;
    for (int t = threadIdx.x; t < p.B; t += blockDim.x) {
        const int e = base + t;
        int src = e;
        if (hdim) {   /* grouped head h = q + rep k reads tiled head k + nk q */
            const int h = e / hdim, d = e - h * hdim, k = h / p.rep, q = h - k * p.rep;
            src = (k + p.nk * q) * hdim + d;
        }
        cch_sh[t] = __fmul_rn(xr[src], sr[e]);
    }
    __syncthreads();
    for (int h = 1; h < p.B; h <<= 1) {
        for (int t = threadIdx.x; t < p.B / 2; t += blockDim.x) {
            const int i = (t / h) * (h << 1) + (t % h);
            const float a = cch_sh[i], b = cch_sh[i + h];
            cch_sh[i] = __fadd_rn(a, b); cch_sh[i + h] = __fsub_rn(a, b);
        }
        __syncthreads();
    }
    for (int t = threadIdx.x; t < p.B; t += blockDim.x) yr[base + t] = __fmul_rn(cch_sh[t], p.k);
}
static int cc_hadamard(CcBuf *x, CcBuf *sg, CcBuf *y, const CcHadamard *p) {
    CcCtx *c = live();
    if (!c || !x || !sg || !y || !p || p->n < 1 || p->B < 2 || (p->B & (p->B - 1)) || p->B > 8192 || p->I < p->B ||
        p->I % p->B || p->x_off < 0 || p->y_off < 0 || p->s_off < 0) return 0;
    if (p->rep > 1 && (x == y || p->nk < 1 || p->I % (p->rep * p->nk))) return 0;
    if (((size_t)p->x_off + (size_t)p->n * p->I) * 4 > x->bytes || ((size_t)p->y_off + (size_t)p->n * p->I) * 4 > y->bytes ||
        ((size_t)p->s_off + (size_t)p->I) * 4 > sg->bytes) return 0;
    coli_launch(cch_hadamard_k, dim3((unsigned)(p->I / p->B), (unsigned)p->n), 256, (size_t)p->B * sizeof(float), c->stream,
                fp(x), fp(sg), fpw(y), *p);
    return launched(c, "hadamard");
}
