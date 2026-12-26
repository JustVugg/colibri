/* backend_cuda_ink2_layout.cuh -- the packed weights shared by the Inkling-2 tile readers and repackers.
 * Each tile covers 16 output rows and 128 input columns. A warp reads one quant slice across the rows;
 * the scales follow the quants so neither the Q8_0 nor the NVFP4 decoder has to read across a tile. */
#ifndef COLI_CUDA_INK2_LAYOUT_CUH
#define COLI_CUDA_INK2_LAYOUT_CUH

struct __align__(128) Ink2Nvfp4MicroTile16x128 {
    uint2    quants[4][16][2]; /* 32 input columns per slice, two words per half */
    uint32_t scales[2][16];    /* 64 input columns per scale word */
};
static_assert(sizeof(Ink2Nvfp4MicroTile16x128) == 1152, "exact 9x128B NVFP4 micro-tile");

struct __align__(128) Ink2Q8MicroTile16x128 {
    uint4 quants[8][16];       /* 16 input columns per slice */
    uint2 scales[16];          /* four fp16 scales per row */
};
static_assert(sizeof(Ink2Q8MicroTile16x128) == 2176, "exact 17x128B Q8_0 micro-tile");

#endif
