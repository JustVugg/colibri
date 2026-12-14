/* cuda_ink2_device.cuh -- device primitives shared by the backend and the Inkling-2 chain.
 * The two 16-byte copies differ at the edge of a tile: only the predicated copy zero-fills an
 * invalid chunk. Neither implies a barrier. The caller commits and waits before reusing a stage. */
#ifndef COLI_CUDA_INK2_DEVICE_CUH
#define COLI_CUDA_INK2_DEVICE_CUH

static __device__ __forceinline__ void ink2_cp16_cg(unsigned dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#else
    *reinterpret_cast<uint4 *>(__cvta_shared_to_generic((size_t)dst)) = *reinterpret_cast<const uint4 *>(src);
#endif
}
static __device__ __forceinline__ void ink2_cp16_cg(unsigned dst, const void *src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
#else
    if (ok) *reinterpret_cast<float4 *>(__cvta_shared_to_generic((size_t)dst)) = *reinterpret_cast<const float4 *>(src);
    else *reinterpret_cast<float4 *>(__cvta_shared_to_generic((size_t)dst)) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}
/* The decode V tile and the dense IMMA pipeline also order the surrounding memory accesses
 * for the compiler. Keep this clobber on the copy, not on all 16-byte copies. */
static __device__ __forceinline__ void ink2_cp16_cg_ordered(unsigned dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
    ink2_cp16_cg(dst, src);
#endif
}
static __device__ __forceinline__ void ink2_cp_commit_ordered() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}
static __device__ __forceinline__ void ink2_cp_wait_all_ordered() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}
static __device__ __forceinline__ void ink2_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
template<int N>
static __device__ __forceinline__ void ink2_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

/* The caller owns a complete, aligned line that no later reader needs. */
static __device__ __forceinline__ void ink2_discard_128b(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
#else
    (void)p;
#endif
}

/* Round each scaled float to the nearest even integer, saturate to int8 and pack in lane order. */
static __device__ __forceinline__ uint32_t ink2_f4_s8x4(float4 u, float inv_sx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t b0, b1, b2, b3;
    const float x0 = u.x * inv_sx, x1 = u.y * inv_sx, x2 = u.z * inv_sx, x3 = u.w * inv_sx;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0) : "f"(x0));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1) : "f"(x1));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b2) : "f"(x2));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b3) : "f"(x3));
    const uint32_t p01 = __byte_perm(b0, b1, 0x1040u);
    const uint32_t p23 = __byte_perm(b2, b3, 0x1040u);
    return __byte_perm(p01, p23, 0x5410u);
#else
    (void)u; (void)inv_sx;
    return 0u;
#endif
}

#endif
