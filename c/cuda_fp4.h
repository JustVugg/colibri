/* The routed experts of a prompt chunk on Blackwell's FP4 tensor cores (cuda_fp4.cu): the block-scaled
 * MMA (mma.sync kind::mxf4nvf4, m16n8k64, a UE4M3 scale every 16 values) needs the arch-specific
 * sm_120a / sm_121a targets, so its kernels sit in their own translation unit, built for them where the
 * build's cards include a Blackwell RTX (Makefile: CUDA_FP4_GENCODE) and to nothing elsewhere. It
 * registers its table with the backend when it is linked in (coli_cuda_fp4_register); without it, or on
 * another card, the backend's f16 tiles take the chunk as before. */
#ifndef CUDA_FP4_H
#define CUDA_FP4_H
#include "cuda_chain.h"

#ifdef __cplusplus
extern "C" {
#endif

/* moe_sort_of's integers (backend_cuda.cu's MoeSort) the kernels read: tiles of 128 rows of one expert */
typedef struct { const int *cnt, *base, *ntile, *te, *tr, *order; int T; } CcFp4Sort;

typedef struct {
    int size;   /* sizeof(ColiCudaFp4): later entries are absent from an older table */
    /* 1 when this device runs the kernels and the call's experts are theirs: GGUF NVFP4 (CcMoe.fmt and
     * fmt_d 140), SiTU-GLU (act 1: the hidden row within act_a * act_b), widths of whole stages */
    int (*able)(const CcMoe *p);
    /* gate, up and down of a chunk's S * K slots sorted by expert (s, tiles of 128 rows): x's rows quantized
     * to FP4 (a scale a row, a UE4M3 one every 16 values), the GEMMs on the FP4 tensor cores, the hidden rows
     * requantized to FP4 between them; down's rows to hid + S * K * I at each slot's place, times down's
     * scale outside the matrix (CcMoe.esc_off), as the f16 tiles leave them for moe_rows_sum_k. hid's first
     * S * K * I floats hold the FP4 rows meanwhile. 0 on a launch error. */
    int (*moe_rows)(const CcExpert *tab, const float *x, float *hid, CcFp4Sort s, const CcMoe *p, void *stream);
} ColiCudaFp4;

void coli_cuda_fp4_register(const ColiCudaFp4 *t);

#ifdef __cplusplus
}
#endif
#endif
