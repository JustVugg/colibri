#ifndef C30E_E1_IQ2_ACCOUNTING_H
#define C30E_E1_IQ2_ACCOUNTING_H

/*
 * Standalone E1 groundwork, not runtime instrumentation. Every count is in
 * output-row dot products: S activation rows × O weight-output rows × M
 * matrices. They are not tokens, dispatches or matrix/activation-row pairs.
 * One record describes one logical operation; callers own synchronization.
 * A rejected transition poisons the record until reinitialization. Callers
 * must not reinitialize an in-flight operation and must publish invalid
 * outcomes as failures. These functions do not observe execution themselves.
 */
#include <stdint.h>
#include <string.h>

typedef enum {
    E1_PHASE_PREFILL = 1, E1_PHASE_DECODE, E1_PHASE_VERIFY
} e1_phase;

typedef enum {
    E1_REASON_NONE = 0,
    E1_REASON_DISABLED, E1_REASON_FORMAT, E1_REASON_SHAPE,
    E1_REASON_UNREGISTERED, E1_REASON_BACKEND, E1_REASON_DISPATCH,
    E1_REASON_COMPLETION, E1_REASON_FAILURE_UNKNOWN
} e1_reason;

typedef enum {
    E1_NEW = 0, E1_ELIGIBLE, E1_GPU_ACTIVE, E1_CPU_REQUIRED,
    E1_DONE_GPU, E1_DONE_CPU, E1_INVALID
} e1_state;

typedef struct {
    e1_phase phase;
    e1_state state;
    e1_reason reason;
    uint64_t rows;
    /* Completed GPU work can be discarded when the whole operation falls back. */
    uint64_t gpu_completed_rows;
    uint64_t final_gpu_rows;
    uint64_t final_cpu_rows;
} e1_iq2_account;

/* Geometry conversion for same-shaped matrices; never wrap a denominator. */
static inline int e1_iq2_work_units(uint64_t matrices, uint64_t activations,
                                     uint64_t outputs, uint64_t *units) {
    if (!units) return 0;
    *units = 0;
    if (!matrices || !activations || !outputs ||
        matrices > UINT64_MAX / activations) return 0;
    uint64_t n = matrices * activations;
    if (n > UINT64_MAX / outputs) return 0;
    *units = n * outputs;
    return 1;
}

static inline int e1_iq2_invalid(e1_iq2_account *a) {
    if (a) a->state = E1_INVALID;
    return 0;
}

static inline int e1_iq2_init(e1_iq2_account *a, e1_phase phase,
                               uint64_t rows) {
    if (!a) return 0;
    memset(a, 0, sizeof(*a));
    a->state = E1_INVALID;
    if (phase < E1_PHASE_PREFILL || phase > E1_PHASE_VERIFY || !rows)
        return 0;
    a->phase = phase;
    a->rows = rows;
    a->state = E1_NEW;
    return 1;
}

/* Eligibility is an explicit decision, not inferred from a dispatch attempt. */
static inline int e1_iq2_eligibility(e1_iq2_account *a, int eligible,
                                      e1_reason reason) {
    if (!a) return 0;
    if (a->state != E1_NEW ||
        (eligible != 0 && eligible != 1) ||
        (eligible && reason != E1_REASON_NONE) ||
        (!eligible && (reason < E1_REASON_DISABLED ||
                       reason > E1_REASON_UNREGISTERED)))
        return e1_iq2_invalid(a);
    a->reason = reason;
    a->state = eligible ? E1_ELIGIBLE : E1_CPU_REQUIRED;
    return 1;
}

static inline int e1_iq2_gpu_begin(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_ELIGIBLE) return e1_iq2_invalid(a);
    a->state = E1_GPU_ACTIVE;
    return 1;
}

/* Only successfully completed work is recorded, never submitted work. */
static inline int e1_iq2_gpu_completed(e1_iq2_account *a, uint64_t rows) {
    if (!a) return 0;
    if (a->state != E1_GPU_ACTIVE || !rows ||
        a->gpu_completed_rows > a->rows ||
        rows > a->rows - a->gpu_completed_rows)
        return e1_iq2_invalid(a);
    a->gpu_completed_rows += rows;
    return 1;
}

/* Backend setup or an opaque failure can occur before begin; dispatch and
 * completion labels require direct evidence and follow begin. */
static inline int e1_iq2_gpu_failure(e1_iq2_account *a, e1_reason reason) {
    if (!a) return 0;
    if (!((a->state == E1_ELIGIBLE &&
           (reason == E1_REASON_BACKEND || reason == E1_REASON_FAILURE_UNKNOWN)) ||
           (a->state == E1_GPU_ACTIVE &&
            (reason == E1_REASON_DISPATCH || reason == E1_REASON_COMPLETION ||
             reason == E1_REASON_FAILURE_UNKNOWN))))
        return e1_iq2_invalid(a);
    a->reason = reason;
    a->state = E1_CPU_REQUIRED;
    return 1;
}

/* Aggregates are caller-synchronized; failure clears output to prevent stale use. */
static inline int e1_iq2_add_units(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return 0;
    *out = 0;
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int e1_iq2_finish_gpu(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_GPU_ACTIVE || a->gpu_completed_rows != a->rows)
        return e1_iq2_invalid(a);
    a->final_gpu_rows = a->rows;
    a->state = E1_DONE_GPU;
    return 1;
}

/* Call only AFTER successful CPU completion. Fallback recomputes the entire
 * operation, not just the uncompleted rows. CPU failure must not call this. */
static inline int e1_iq2_finish_cpu(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_CPU_REQUIRED) return e1_iq2_invalid(a);
    a->final_cpu_rows = a->rows;
    a->state = E1_DONE_CPU;
    return 1;
}

static inline int e1_iq2_valid_final(const e1_iq2_account *a) {
    if (!a || a->phase < E1_PHASE_PREFILL || a->phase > E1_PHASE_VERIFY ||
        !a->rows || a->gpu_completed_rows > a->rows) return 0;
    if (a->state == E1_DONE_GPU)
        return a->reason == E1_REASON_NONE &&
               a->gpu_completed_rows == a->rows &&
               a->final_gpu_rows == a->rows && !a->final_cpu_rows;
    if (a->state == E1_DONE_CPU)
        return a->reason >= E1_REASON_DISABLED &&
               a->reason <= E1_REASON_FAILURE_UNKNOWN &&
               (a->reason > E1_REASON_BACKEND || !a->gpu_completed_rows) &&
               !a->final_gpu_rows && a->final_cpu_rows == a->rows;
    return 0;
}

#endif
