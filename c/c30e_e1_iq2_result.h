#ifndef C30E_E1_IQ2_RESULT_H
#define C30E_E1_IQ2_RESULT_H

/* Private synchronous IQ2 observation ABI. Public backend_metal.h boolean
 * symbols remain unchanged. Each call writes a fresh value; it is not a
 * thread-local "last status" and must be observed on the submitting thread. */
#include "backend_metal.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    COLI_IQ2_SUBMISSION_UNKNOWN = 0,
    COLI_IQ2_NOT_SUBMITTED = 1,
    COLI_IQ2_SUBMITTED = 2
} ColiIq2Submission;
typedef enum {
    COLI_IQ2_TERMINAL_UNKNOWN = 0,
    COLI_IQ2_TERMINAL_COMPLETED = 1,
    COLI_IQ2_TERMINAL_ERROR = 2,
    COLI_IQ2_TERMINAL_OTHER = 3
} ColiIq2Terminal;
typedef enum {
    COLI_IQ2_PUBLICATION_UNKNOWN = 0,
    COLI_IQ2_PUBLISHED = 1,
    COLI_IQ2_NOT_PUBLISHED = 2
} ColiIq2Publication;
typedef enum {
    COLI_IQ2_REFUSAL_UNKNOWN = 0,
    COLI_IQ2_REFUSAL_ADMISSION,
    COLI_IQ2_REFUSAL_ARGUMENT,
    COLI_IQ2_REFUSAL_RESOLVE,
    COLI_IQ2_REFUSAL_RESOURCE,
    COLI_IQ2_REFUSAL_ENCODE,
    COLI_IQ2_REFUSAL_TEST_INJECTED
} ColiIq2Refusal;
typedef struct {
    ColiIq2Submission submission;
    ColiIq2Terminal observed_terminal, effective_terminal;
    ColiIq2Publication publication;
    ColiIq2Refusal refusal;
    unsigned injected; /* fixture-only effective Error after observed Completed */
} ColiIq2Result;

int coli_iq2_gemv_outcome(ColiMetalTensor **tensor, float *y,
                          const int8_t *xq, const float *dx,
                          const void *weights, int I, int O,
                          ColiMetalIq2Timing *timing, ColiIq2Result *result);
int coli_iq2_gemm_outcome(ColiMetalTensor **tensor, float *y,
                          const int8_t *xq, const float *dx,
                          const void *weights, int batch, int I, int O,
                          ColiIq2Result *result);
int coli_iq2_multi_outcome(const int8_t *xq, const float *dx, int batch,
                           const void *const *weights, float *const *out,
                           int count, int I, int O, ColiIq2Result *result);
#ifdef __cplusplus
}
#endif
#endif
